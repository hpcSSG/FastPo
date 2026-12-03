# cuPo 预筛选复现与同边界对照

独立 CUDA 实现已在两种真实 DHFR 输入上，逐位复现 cuPo `piece_352_force` fast 路径的几何 mask 和最终保留 mask。不是只校验总数。

| 原子数 | cuPo / 自实现几何保留 | cuPo / 自实现最终保留 | mask 差异位 |
|---|---:|---:|---:|
| 1,060,110 | 208,222,247 | 162,553,592 | 0 |
| 2,120,220 | 414,338,529 | 325,103,944 | 0 |

原始完整 cuPo 启动、自实现 CUDA、提取参考 PTX 三方一致。每个输入全部 CTA fast commit，无 general/fallback；捕获前后全部 N×3 力分量完全一致。源特征编码、cutoff 整数阈值和计时用 count/hash 输出也分别零差异。

## 性能结果及边界

| 原子数 | 自实现 | cuPo 提取筛选参考重放 | 重放加速比 |
|---|---:|---:|---:|
| 1,060,110 | 0.404972 ms | 0.458641 ms | 1.133× |
| 2,120,220 | 0.805698 ms | 0.916616 ms | 1.138× |

数值是七个 CUDA-event 批次平均值的中位数，每批50次，预热20次，双方顺序交替。接受的每轮前后均未观察到该 GPU 上的外部计算进程；短于检查间隔的活动无法完全排除，时钟未锁定。此前受干扰的诊断计时不进入这张表。

**这不是原始完整 `piece_list_force` 的性能对比，也不证明整段非键力提速。** 比较边界统一为：

```text
相同的已装载源特征、目标 FP32 坐标、cell 元数据
  → 等量输入与元数据的 shared staging
  → 目标量化与特征构造
  → HMMA 几何筛选
  → 目标有效性、参数分类、所有权筛选
  → 每个目标的四个 u32：原始/最终 popcount 与两个 hash
```

双方计时都排除 cell/邻居构建、源特征生成、候选队列压缩写入、最终精确距离检查和力计算。参考是从已指纹确认的厂商 PTX 提取并重新 JIT 的区域，附加共同重放输入输出包装器，不能等同于安装库中的原始 SASS 耗时。

源特征生成另由独立 CUDA 验证并单独计时，分别为0.040835、0.078719 ms；没有对应的厂商同边界计时，不能将其单方面加入上表再声称公平比较。

## 复现内容

实现位于 [screen.cuh](screen.cuh)：

- 按原 FP32 平移/缩放、clamp、RN-even 整数化；尺度及平移来自真实捕获的 cell 元数据。
- 源 z 窗口过滤，越界/无效源的特殊负哨兵，源 norm 向下整除与 half 向上舍入。
- 用向上舍入 FMA、乘法、ceil和+2重新构造整数阈值，与捕获值逐项比较。
- 四维特征门控 `m16n8k8`；每warp八次HMMA得到32×32判定，最多11个源chunk。
- 提取结果符号位，重排成每目标的32位mask。
- 参数分类 mask：目标电荷有效时取源 charge mask，目标 LJ 有效时取源 LJ mask，再作 OR。
- 中心目标 t 只拥有 `source < centerStart` 或 `centerStart+t < source < centerEnd` 的候选；平面目标不加这一中心约束。
- 按 cuPo 的 warp 范围跳过不必计算的chunk；支持目标序号按512前进的第二轮。

真实捕获中目标数范围分别305–397、299–392，未触发第二轮；CPU契约检查覆盖736目标的索引，第二轮尚未作实际 GPU 数据验证。general/fallback不在本轮复现范围。候选队列的64位记录压缩/前缀分配尚未接入自实现。

## 并行方式与资源

| 项目 | 自实现 | 提取参考 |
|---|---:|---:|
| grid，两个输入 | 13,600 / 27,880 | 13,600 / 27,880 |
| block线程 | 512 | 512 |
| 每warp逻辑任务 | 32目标×最多352源 | 相同 |
| 动态shared | 48,640 B | 48,640 B |
| 静态shared | 256 B | 256 B |
| 实际register/thread | 52 | 60 |
| local memory/thread | 0 B | 0 B |
| 理论驻留CTA/SM（本次block/shared） | 2 | 2 |

实际测试为 H100 80GB HBM3，GPU UUID及逐轮原始样本在 `results/`。双方筛选 PTX 都经相同 CUDA13.4 compatibility driver JIT；自实现由nvcc12.8.93产生PTX8.7，厂商参考PTX9.4。参考保留 `.maxnreg64`；自实现具有512线程launch bounds，实际使用52寄存器。源码前端和PTX版本仍不同，不将较少寄存器直接认定为约12%重放耗时降低的唯一原因。

双方都搬运8064个动态shared word和38个元数据word；静态元数据的内部索引布局不同，不声称shared地址布局逐字节相同。58项CPU回归通过，见 `results/unit-tests.log`。

## 文件与重现

- `capture.py`：对指纹确认的原始 entry 加观察性状态导出；厂商 PTX 不进入 Git。
- `intercept.cpp` / `capture_case.py`：使用真实 cuPo，严格验证目标符号、grid、路径及完整力输出。
- `reference.py`：生成验证参考和编译时专用summary计时参考，去除不对称的运行时模式分支。
- `screen.cuh` / `kernels.cu`：独立CUDA及PTX编译入口。
- `replay.cu`：三方逐位核验、源编码核验、同JIT重放与外部进程检查。
- `summarize.py`：拒绝错误输入、mask差异、无效样本后生成统计。

在 `benchmark/` 下生成模块：

```bash
python -m cupo_repro.capture /private/original-entry.ptx /tmp/capture.ptx
python -m cupo_repro.reference /private/original-entry.ptx /tmp/reference.ptx
python -m cupo_repro.reference /private/original-entry.ptx /tmp/reference-summary.ptx --summary
g++ -O2 -std=c++17 -shared -fPIC -I/usr/local/cuda-12.8/include \
  cupo_repro/intercept.cpp -o /tmp/capture.so -ldl
nvcc -O3 -std=c++17 --ptx -arch=compute_90 --ftz=true --fmad=false \
  --maxrregcount=64 cupo_repro/kernels.cu -o /tmp/own.ptx
nvcc -O3 -std=c++17 -arch=sm_90 --ftz=true --fmad=false \
  --maxrregcount=64 cupo_repro/replay.cu -lcuda -o /tmp/replay
```

设置兼容driver、libcudart及已安装cuPo的Python环境后捕获：

```bash
CUPO_COUNT_PTX=/tmp/capture.ptx CUPO_COUNT_CUDART=/path/libcudart.so.13 \
LD_PRELOAD=/tmp/capture.so:/path/compat/libcuda.so.1 CUDA_VISIBLE_DEVICES=7 \
python -m cupo_repro.capture_case /data/dhfr-45.bin \
  --hook /tmp/capture.so --blocks 13600 --output /tmp/dhfr-45
```

另一个输入使用 `dhfr-90.bin`、27880 blocks。自动调优选到其他 kernel 时严格失败，不能替换成不匹配的 PTX。捕获不用于计时，功能捕获可以在共享设备上完成。

在 GPU UUID 与可见设备一致、PTX9.4 JIT库可用时运行：

```bash
CUDA_VISIBLE_DEVICES=7 FASTPO_GPU_UUID=GPU-actual-uuid \
  /tmp/replay /tmp/dhfr-45.snapshot.bin /tmp/dhfr-45.masks.bin \
  /tmp/reference.ptx /tmp/reference-summary.ptx /tmp/own.ptx /tmp/result.json
python -m cupo_repro.summarize
```

本机系统加载器与CUDA13.4 JIT库组合会在JIT时发生主机allocator错误；实际成功运行沿用 `python-cupo` 的私有glibc2.39加载器及compat/environment library path，详见 `results/provenance.json`。未修改系统驱动或安装的cuPo。

原始二进制snapshot/mask约4GB，包含未使用shared槽位，不进入Git。Git保存清单、哈希、计数、完整验证摘要和原始时序样本；重现应以有效字段及mask为准，未使用shared字节不保证跨次稳定。

完整原始证据归档保存于本机仓库外 `artifacts/cupo-repro-evidence.tar.gz`，SHA256：
`b75b0e9191d73bfeeba687e67c6e89a7f21ab7823fc46820cf195afaacf7ead6`。
设备枚举与负载检查UUID的独立核验见 `results/device-identity.json`。
