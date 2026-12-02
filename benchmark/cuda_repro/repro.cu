#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cub/cub.cuh>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <limits>
#include <string>
#include <vector>

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e = (x);                                                       \
    if (e != cudaSuccess) {                                                    \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,                        \
              cudaGetErrorString(e));                                          \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)
constexpr float cutoff = 2.5f, alpha = .3f, sigma = .8f, epsilon = .1f;
__global__ void keys_kernel(const float4 *p, unsigned *key, unsigned *idx,
                            int n, int nc, float inv) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float4 r = p[i];
    int x = int(r.x * inv), y = int(r.y * inv), z = int(r.z * inv);
    key[i] = (z * nc + y) * nc + x;
    idx[i] = i;
  }
}
__global__ void ranges_kernel(const unsigned *keys, const unsigned *idx,
                              const float4 *p, float4 *sorted, int *start,
                              int *end, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned k = keys[i];
    sorted[i] = p[idx[i]];
    if (i == 0 || keys[i - 1] != k)
      start[k] = i;
    if (i == n - 1 || keys[i + 1] != k)
      end[k] = i + 1;
  }
}
__device__ float minimum(float d, float box) {
  return d - box * nearbyintf(d / box);
}
template <int mode>
__device__ void pair_force(float4 a, float4 b, float box, float3 &f) {
  float x = minimum(a.x - b.x, box), y = minimum(a.y - b.y, box),
        z = minimum(a.z - b.z, box);
  float r2 = x * x + y * y + z * z;
  if (r2 > 0 && r2 < cutoff * cutoff) {
    float ir = rsqrtf(r2), c = 0;
    if (mode != 2) {
      float ar = alpha / ir;
      c = a.w * b.w *
          (erfcf(ar) * ir + 1.1283791670955126f * alpha * expf(-ar * ar)) * ir *
          ir;
    }
    if (mode != 1) {
      float s2 = sigma * sigma / r2, s6 = s2 * s2 * s2;
      c += 24 * epsilon * s6 * (2 * s6 - 1) / r2;
    }
    f.x += c * x;
    f.y += c * y;
    f.z += c * z;
  }
}
__device__ int wrap(int v, int n) {
  return v < 0 ? v + n : (v >= n ? v - n : v);
}
template <int mode>
__global__ void force_kernel(const float4 *p, const unsigned *keys,
                             const int *start, const int *end, float3 *out,
                             int n, int nc, float box) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int k = keys[i], cx = k % nc, cy = (k / nc) % nc, cz = k / (nc * nc);
  float3 f = {0, 0, 0};
  float4 a = p[i];
  for (int dz = -1; dz <= 1; dz++)
    for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++) {
        int c = (wrap(cz + dz, nc) * nc + wrap(cy + dy, nc)) * nc +
                wrap(cx + dx, nc);
        int first = start[c];
        if (first >= 0)
          for (int j = first; j < end[c]; j++)
            pair_force<mode>(a, p[j], box, f);
      }
  out[i] = f;
}
__global__ void combine_kernel(const float3 *a, const float3 *b, float3 *c,
                               int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    c[i] = make_float3(a[i].x + b[i].x, a[i].y + b[i].y, a[i].z + b[i].z);
}
// One CTA owns a cell. All lanes participate in loading neighbor tiles and
// barriers.
__global__ void tiled_kernel(const float4 *p, const int *start, const int *end,
                             float3 *out, int nc, float box) {
  extern __shared__ float4 tile[];
  int cell = blockIdx.x, first = start[cell];
  if (first < 0)
    return;
  int last = end[cell], cx = cell % nc, cy = (cell / nc) % nc,
      cz = cell / (nc * nc);
  for (int base = first; base < last; base += blockDim.x) {
    int i = base + threadIdx.x;
    bool active = i < last;
    float4 a = active ? p[i] : make_float4(0, 0, 0, 0);
    float3 f = {0, 0, 0};
    for (int dz = -1; dz <= 1; dz++)
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
          int c = (wrap(cz + dz, nc) * nc + wrap(cy + dy, nc)) * nc +
                  wrap(cx + dx, nc),
              s = start[c];
          if (s < 0)
            continue;
          for (int j = s; j < end[c]; j += blockDim.x) {
            int count = min(int(blockDim.x), end[c] - j);
            if (threadIdx.x < count)
              tile[threadIdx.x] = p[j + threadIdx.x];
            __syncthreads();
            if (active)
              for (int t = 0; t < count; t++)
                pair_force<0>(a, tile[t], box, f);
            __syncthreads();
          }
        }
    if (active)
      out[i] = f;
  }
}
struct Run {
  int n, nc, cells;
  float box;
  float4 *p, *sorted;
  unsigned *key, *idx, *keyin, *idxin;
  void *temp = nullptr;
  size_t tempbytes = 0;
  int *start, *end;
  float3 *a, *b, *out;
  std::vector<float4> host;
  Run(int count, float spacing) : n(count) {
    int side = int(ceil(cbrt(double(n))));
    // Check floating-point range and cubic cell arithmetic before narrowing.
    double derived_box = double(side) * double(spacing);
    if (!std::isfinite(derived_box) ||
        derived_box > std::numeric_limits<float>::max()) {
      fprintf(stderr, "derived box exceeds finite float range\n");
      exit(2);
    }
    box = float(derived_box);
    double derived_nc = floor(double(box) / double(cutoff));
    constexpr int max_nc = 1290; // floor(cuberoot(INT_MAX))
    static_assert(1LL * max_nc * max_nc * max_nc <= INT_MAX &&
                  1LL * (max_nc + 1) * (max_nc + 1) * (max_nc + 1) > INT_MAX);
    if (!std::isfinite(derived_nc) || derived_nc > max_nc) {
      fprintf(stderr, "derived cell grid exceeds int indexing range\n");
      exit(2);
    }
    nc = int(derived_nc);
    if (nc < 3) {
      fprintf(stderr, "need at least three periodic cells per axis\n");
      exit(2);
    }
    cells = int(1LL * nc * nc * nc);
    host.resize(n);
    for (int i = 0; i < n; i++) {
      unsigned h = unsigned(i) * 1664525u + 1013904223u;
      float jitter = (int(h % 1001) - 500) * .0001f;
      host[i] = make_float4((i % side + .5f) * spacing + jitter,
                            ((i / side) % side + .5f) * spacing - jitter,
                            (i / (side * side) + .5f) * spacing + jitter,
                            (i % 2) ? -.5f : .5f);
    }
    CK(cudaMalloc(&p, n * sizeof(float4)));
    CK(cudaMalloc(&sorted, n * sizeof(float4)));
    CK(cudaMalloc(&key, n * sizeof(unsigned)));
    CK(cudaMalloc(&idx, n * sizeof(unsigned)));
    CK(cudaMalloc(&keyin, n * sizeof(unsigned)));
    CK(cudaMalloc(&idxin, n * sizeof(unsigned)));
    CK(cub::DeviceRadixSort::SortPairs(temp, tempbytes, keyin, key, idxin, idx,
                                       n));
    CK(cudaMalloc(&temp, tempbytes));
    CK(cudaMalloc(&start, cells * sizeof(int)));
    CK(cudaMalloc(&end, cells * sizeof(int)));
    CK(cudaMalloc(&a, n * sizeof(float3)));
    CK(cudaMalloc(&b, n * sizeof(float3)));
    CK(cudaMalloc(&out, n * sizeof(float3)));
    CK(cudaMemcpy(p, host.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
  }
  void build() {
    keys_kernel<<<(n + 255) / 256, 256>>>(p, keyin, idxin, n, nc, nc / box);
    CK(cub::DeviceRadixSort::SortPairs(temp, tempbytes, keyin, key, idxin, idx,
                                       n));
    CK(cudaMemset(start, 255, cells * sizeof(int)));
    CK(cudaMemset(end, 0, cells * sizeof(int)));
    ranges_kernel<<<(n + 255) / 256, 256>>>(key, idx, p, sorted, start, end, n);
  }
  void force(int mode, int bs) {
    int grid = (n + bs - 1) / bs;
    if (mode == 0) {
      force_kernel<1><<<grid, bs>>>(sorted, key, start, end, a, n, nc, box);
      force_kernel<2><<<grid, bs>>>(sorted, key, start, end, b, n, nc, box);
      combine_kernel<<<grid, bs>>>(a, b, out, n);
    } else if (mode == 1)
      force_kernel<0><<<grid, bs>>>(sorted, key, start, end, out, n, nc, box);
    else
      tiled_kernel<<<cells, bs, bs * sizeof(float4)>>>(sorted, start, end, out,
                                                       nc, box);
    CK(cudaGetLastError());
  }
  void checkscale() {
    build();
    force(0, 128);
    std::vector<float3> ref(n), f(n);
    CK(cudaMemcpy(ref.data(), out, n * sizeof(float3), cudaMemcpyDeviceToHost));
    std::vector<int> ss(cells), ee(cells);
    CK(cudaMemcpy(ss.data(), start, cells * sizeof(int),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ee.data(), end, cells * sizeof(int), cudaMemcpyDeviceToHost));
    int covered = 0, maxcell = 0, nonempty = 0;
    for (int c = 0; c < cells; c++)
      if (ss[c] >= 0) {
        covered += ee[c] - ss[c];
        maxcell = std::max(maxcell, ee[c] - ss[c]);
        nonempty++;
      }
    if (covered != n)
      exit(3);
    for (int m = 0; m < 3; m++)
      for (int bs : {64, 128, 256}) {
        force(m, bs);
        CK(cudaMemcpy(f.data(), out, n * sizeof(float3),
                      cudaMemcpyDeviceToHost));
        double err = 0, den = 0, maxabs = 0, maxref = 0;
        for (int i = 0; i < n; i++) {
          double a[] = {f[i].x, f[i].y, f[i].z},
                 b[] = {ref[i].x, ref[i].y, ref[i].z};
          for (int d = 0; d < 3; d++) {
            if (!std::isfinite(a[d]) || !std::isfinite(b[d]))
              exit(3);
            double e = a[d] - b[d];
            err += e * e;
            den += b[d] * b[d];
            maxref = std::max(maxref, fabs(b[d]));
            maxabs = std::max(maxabs, fabs(e));
          }
        }
        double nr = sqrt(err / den);
        double abs_limit = 2e-4 * std::max(1.0, maxref);
        printf("{\"type\":\"scale_check\",\"n\":%d,\"mode\":%d,\"block\":%d,"
               "\"nrmse_vs_split\":%.9g,\"max_abs\":%.9g,\"coverage\":%d,"
               "\"nonempty_cells\":%d,\"max_cell_occupancy\":%d,\"max_"
               "reference_abs\":%.9g,\"abs_limit\":%.9g}\n",
               n, m, bs, nr, maxabs, covered, nonempty, maxcell, maxref,
               abs_limit);
        if (nr > 2e-4 || maxabs > abs_limit)
          exit(3);
      }
  }
  void validate() {
    build();
    CK(cudaDeviceSynchronize());
    std::vector<unsigned> ids(n), ks(n);
    std::vector<int> ss(cells), ee(cells);
    CK(cudaMemcpy(ids.data(), idx, n * sizeof(unsigned),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ks.data(), key, n * sizeof(unsigned),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ss.data(), start, cells * sizeof(int),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ee.data(), end, cells * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<int> seen(n);
    for (int i = 0; i < n; i++) {
      if (ids[i] >= unsigned(n) || ++seen[ids[i]] != 1 ||
          ks[i] >= unsigned(cells) || (i && ks[i] < ks[i - 1]) ||
          ss[ks[i]] > i || ee[ks[i]] <= i) {
        fprintf(stderr, "index validation failed\n");
        exit(3);
      }
    }
    int covered = 0;
    for (int c = 0; c < cells; c++)
      if (ss[c] >= 0) {
        if (ee[c] <= ss[c])
          exit(3);
        covered += ee[c] - ss[c];
      }
    if (covered != n)
      exit(3);
    std::vector<double> ref(3 * n);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        double x = double(host[i].x) - host[j].x,
               y = double(host[i].y) - host[j].y,
               z = double(host[i].z) - host[j].z;
        x -= box * nearbyint(x / box);
        y -= box * nearbyint(y / box);
        z -= box * nearbyint(z / box);
        double r2 = x * x + y * y + z * z;
        if (r2 > 0 && r2 < double(cutoff) * cutoff) {
          double ir = 1 / sqrt(r2), ar = double(alpha) / ir,
                 s2 = double(sigma) * sigma / r2, s6 = s2 * s2 * s2,
                 c = double(host[i].w) * host[j].w *
                         (erfc(ar) * ir +
                          1.1283791670955126 * alpha * exp(-ar * ar)) *
                         ir * ir +
                     24 * double(epsilon) * s6 * (2 * s6 - 1) / r2;
          ref[3 * i] += c * x;
          ref[3 * i + 1] += c * y;
          ref[3 * i + 2] += c * z;
        }
      }
    for (int m = 0; m < 3; m++)
      for (int bs : {64, 128, 256}) {
        force(m, bs);
        std::vector<float3> f(n);
        CK(cudaMemcpy(f.data(), out, n * sizeof(float3),
                      cudaMemcpyDeviceToHost));
        double err = 0, den = 0, maxabs = 0, maxref = 0;
        for (int i = 0; i < n; i++) {
          double v[] = {f[i].x, f[i].y, f[i].z};
          for (int d = 0; d < 3; d++) {
            double r = ref[3 * ids[i] + d], e = v[d] - r;
            if (!std::isfinite(v[d]))
              exit(3);
            err += e * e;
            den += r * r;
            maxref = std::max(maxref, fabs(r));
            maxabs = std::max(maxabs, fabs(e));
          }
        }
        double nr = sqrt(err / den);
        double abs_limit = 2e-4 * std::max(1.0, maxref);
        printf("{\"type\":\"validation\",\"n\":%d,\"mode\":%d,\"block\":%d,"
               "\"nrmse\":%.9g,\"max_abs\":%.9g,\"coverage\":%d,\"max_"
               "reference_abs\":%.9g,\"abs_limit\":%.9g}\n",
               n, m, bs, nr, maxabs, covered, maxref, abs_limit);
        if (nr > 2e-4 || maxabs > abs_limit)
          exit(3);
      }
  }
};
template <class F>
double timing(F f, int warm, int repeats, const char *phase, int n, int mode,
              int block) {
  for (int i = 0; i < warm; i++)
    f();
  CK(cudaDeviceSynchronize());
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  std::vector<float> ms;
  for (int i = 0; i < repeats; i++) {
    CK(cudaEventRecord(a));
    f();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float t;
    CK(cudaEventElapsedTime(&t, a, b));
    ms.push_back(t);
  }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  printf("{\"type\":\"samples\",\"phase\":\"%s\",\"n\":%d,\"mode\":%d,"
         "\"block\":%d,\"ms\":[",
         phase, n, mode, block);
  for (size_t i = 0; i < ms.size(); i++)
    printf("%s%.6f", i ? "," : "", ms[i]);
  puts("]}");
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}
// Parse every numeric option before creating a CUDA context. Reject missing,
// malformed, and overflowing values rather than dereferencing argv[argc].
bool parse_integer(int argc, char **argv, int &i, int &out) {
  if (i + 1 >= argc) {
    fprintf(stderr, "missing value for %s\n", argv[i]);
    return false;
  }
  const char *text = argv[++i];
  char *end = nullptr;
  errno = 0;
  long value = strtol(text, &end, 10);
  if (errno || end == text || *end || value < INT_MIN || value > INT_MAX) {
    fprintf(stderr, "invalid integer: %s\n", text);
    return false;
  }
  out = int(value);
  return true;
}
bool parse_spacing(int argc, char **argv, int &i, float &out) {
  if (i + 1 >= argc) {
    fprintf(stderr, "missing value for %s\n", argv[i]);
    return false;
  }
  const char *text = argv[++i];
  char *end = nullptr;
  errno = 0;
  float value = strtof(text, &end);
  if (errno || end == text || *end || !std::isfinite(value) || value <= .1f) {
    fprintf(stderr, "spacing must be a finite number greater than 0.1: %s\n",
            text);
    return false;
  }
  out = value;
  return true;
}
int main(int argc, char **argv) {
  int n = 4096, repeats = 15, mode = -1, block = 128;
  float spacing = 1.25f;
  bool validate = false, profile = false, check = false;
  for (int i = 1; i < argc; i++) {
    std::string s = argv[i];
    if (s == "--n") {
      if (!parse_integer(argc, argv, i, n))
        return 2;
    } else if (s == "--repeats") {
      if (!parse_integer(argc, argv, i, repeats))
        return 2;
    } else if (s == "--mode") {
      if (!parse_integer(argc, argv, i, mode))
        return 2;
    } else if (s == "--block") {
      if (!parse_integer(argc, argv, i, block))
        return 2;
    } else if (s == "--spacing") {
      if (!parse_spacing(argc, argv, i, spacing))
        return 2;
    } else if (s == "--validate")
      validate = true;
    else if (s == "--check-scale")
      check = true;
    else if (s == "--profile")
      profile = true;
    else
      return 2;
  }
  if (n < 216 || repeats < 1 || mode > 2 || mode < -1 ||
      (block != 64 && block != 128 && block != 256))
    return 2;
  if (validate && n > 8192)
    return 2;
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  printf("{\"type\":\"device\",\"gpu\":\"%s\",\"n\":%d,\"spacing\":%.9g}\n",
         prop.name, n, spacing);
  Run r(n, spacing);
  if (check) {
    r.checkscale();
    return 0;
  }
  if (validate) {
    r.validate();
    return 0;
  }
  r.build();
  CK(cudaDeviceSynchronize());
  if (profile) {
    if (mode < 0)
      mode = 1;
    for (int i = 0; i < 5; i++)
      r.force(mode, block);
    CK(cudaDeviceSynchronize());
    CK(cudaProfilerStart());
    r.force(mode, block);
    CK(cudaDeviceSynchronize());
    CK(cudaProfilerStop());
    return 0;
  }
  double build = timing([&]() { r.build(); }, 3, repeats, "build", n, -1, 0);
  printf("{\"type\":\"build\",\"n\":%d,\"cells\":%d,\"median_ms\":%.6f,"
         "\"warmup\":3,\"repeats\":%d}\n",
         n, r.cells, build, repeats);
  for (int m = 0; m < 3; m++)
    for (int bs : {64, 128, 256}) {
      if (mode >= 0 && m != mode)
        continue;
      double f = timing([&]() { r.force(m, bs); }, 5, repeats, "force", n, m,
                        bs),
             total = timing(
                 [&]() {
                   r.build();
                   r.force(m, bs);
                 },
                 3, repeats, "build_plus_force", n, m, bs);
      printf("{\"type\":\"timing\",\"n\":%d,\"mode\":%d,\"block\":%d,\"force_"
             "median_ms\":%.6f,\"build_plus_force_median_ms\":%.6f,\"force_"
             "warmup\":5,\"total_warmup\":3,\"repeats\":%d}\n",
             n, m, bs, f, total, repeats);
      fflush(stdout);
    }
  CK(cudaDeviceSynchronize());
}
