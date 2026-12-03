# OpenMM 内置 HMMA 预过滤

将独立复现的整数特征 HMMA 筛选接入 OpenMM 8.4 CUDA `computeNonbonded`，作为可选的保守预过滤。默认关闭。实现位于单周期镜像的普通邻居 tile 分支，直接消费 OpenMM 已加载的 32×32 候选坐标，不需要额外全局张量或跨 kernel 转换。

这一步替换的是该分支进入精确成对计算前的候选筛选流程。OpenMM 的邻居表生成、排除项／对角 tile、一般周期路径、singlePairs、精确 cutoff、库仑＋LJ 公式、能量和 fixed-point 力累加继续使用原实现。尚未覆盖的路径直接走原逻辑，不能称为替换整个邻居表算法。

## 接口与构建

```bash
export PYTHONPATH=$PWD/benchmark
python -m openmm_hmma.build --work /path/to/new-empty-build --cuda /usr/local/cuda-12.8
export OPENMM_PLUGIN_DIR=/path/to/new-empty-build/plugins
export FASTPO_FORCE_PREFILTER=hmma  # off | scalar | hmma | compact | compact-reduce | compact-group
```

`scalar` 与 `hmma` 使用相同的整数编码谓词，适合区分编码／掩码开销与矩阵运算开销。显式开启要求 SM80+、single/mixed、周期 cutoff 邻居表和 cutoff∈[1e-6,1e6] nm；不支持的配置报错。安装环境的库不被修改。

构建固定上游 revision `47684368dbbe4185d068be77d32a962059cfc37c`，先应用已有 `openmm_optimization/openmm.patch`，再执行 `make_patch.transform`。`prefilter.patch` 是同一转换的可审查补丁。`--clone-from` 可使用本机已有 OpenMM Git 仓库，取其指定提交，不复制工作区改动。构建清单保存插件和输入源码哈希。

## 数据流与保守性

每 warp 处理 OpenMM 的一个 32×32 tile。相对 OpenMM 原生 block center 的坐标按 `a=2^(7−ilogb(R))` 缩放并取整；每轴必须位于 [-1024,1023]，否则整个 warp 保留全部候选。无效 padded 原子使用中心占位，仍由原生排除逻辑处理。四特征 `(qx,qy,qz,norm_bias)` 使用与 cuPo 复现相同的八次 `m16n8k8` MMA 和符号位打包模式，HMMA 版每 warp 使用 256 B shared memory。

这里按 OpenMM 数据范围调整了阈值和编码范围，并非直接复用 cuPo 的候选保留数：

```
Rguard = R*(1+2^-15)
B = a*Rguard + 1.7359570264816284
K = ceil(B²)+4
```

host 中正乘加均再向上取相邻 double。编码范围使所有 half 乘积均为整数，任意顺序的部分累加绝对和小于 6,815,745 < 2^24，FP32 累加可精确表示。两端量化误差的三维界为 sqrt(3)，中心化舍入误差约不超过 sqrt(3)*2^-13；`B` 的额外余量覆盖这些误差，半径膨胀覆盖原生 float 距离／cutoff² 舍入。`+4` 留出正分数余量，避免真实近邻依赖零的符号。此论证限定于已平移的 float 坐标、二次幂尺度及原生 FP32 距离表达式；GPU 实验不能替代这些前提。

每行掩码按 `tgx` 旋转为原生循环 offset，warp 合并后跳过所有 lane 都为空的步骤。位置、参数和 B 端力的 shuffle 始终 warp 一致，累计旋转总量仍为 32，最终回到原始 lane。有效候选仍执行原生精确距离和 cutoff 判断。

## 验证与测量

```bash
nvcc -O3 -arch=sm_90 benchmark/openmm_hmma/probe.cu -o /tmp/probe
/tmp/probe 1.2
python -m openmm_hmma.validate --data-root /path/to/fixtures \
  --plugin /path/to/build/plugins/libOpenMMCUDA.so --output /path/to/validation
python -m openmm_hmma.profile --data-root /path/to/fixtures \
  --plugin /path/to/build/plugins/libOpenMMCUDA.so --gpu 7 --output /path/to/profiles
```

`validate` 检查力、能量、联合请求以及初始／平移／扰动／恢复坐标。`profile` 比较同一插件的 off、hmma、scalar，提取 Nsight Systems 中 `computeNonbonded` 实际 GPU body，不将 host Nx3 拷贝或完整 PME 算入 kernel 时间。开始、采样期间和结束检查外部 GPU 进程；检测到竞争即拒收。采样检查无法排除短于轮询周期的活动。

本次 H100、CUDA/NVRTC12.8 的结果和限制见 `results/`。未实现 cuPo 的候选队列和后续 work redistribution；预过滤成功接入并不自动意味着完整 kernel 更快。

## Pair／warp 计数

`python -m openmm_hmma.counts --data-root ... --plugin .../plugins/libOpenMMCUDA.so --output ... --gpu 2` 可运行独立诊断：有效候选、padding 槽位、精确 cutoff 内候选、fallback、预测与实际 warp 步骤分别计数。每个输入每模式重复3次，并校验完整力与关闭预过滤逐位一致。底层开关 `FASTPO_FORCE_PREFILTER_STATS=/path/to/output.jsonl` 会引入额外 oracle、原子操作和同步，不能用于计时。

DHFR45/90 实测候选 pair 分别减少63.93%／63.33%，实际 warp 步骤只减少0.372%／0.400%；完整计数与范围说明见 [计数报告](results/counts/REPORT.md)。

## 候选压缩与任务重分配实验

`FASTPO_FORCE_PREFILTER=compact` 在 singlePeriodicCopy 普通 tile 内将有效候选编码到每 warp 的 ushort 队列，再以32对一批分配给全部 lane。原有坐标和参数通过 warp shuffle 复用，A/B 力先在 warp 私有 shared 数组归约，之后沿用原生全局 fixed64 写回。256线程 force kernel 的额外队列为16 KB、力数组为6 KB，每 block；这是 tile 内的重分配，尚未实现跨 warp 的全局工作队列。

压缩会改变 float 力累加顺序，因此采用完整 Nx3 相对 L2误差≤1e-6、max_scaled≤2e-3 的约定，不承诺逐位相同；energy-only、force-only、联合请求以及坐标平移／扰动／恢复均要校验。`packed_validate` 支持保存原始数组并审计。

```bash
python -m openmm_hmma.packed_validate --data-root ... --plugin .../plugins/libOpenMMCUDA.so --output ...
python -m openmm_hmma.counts --data-root ... --plugin .../plugins/libOpenMMCUDA.so --output ... --modes hmma compact
python -m openmm_hmma.profile --data-root ... --plugin .../plugins/libOpenMMCUDA.so --output ... --modes off hmma compact
```

本轮已完成大规模GPU精度／计数及性能验证：批次有效lane比例提高到约96%，但基础版与归约优化版均未超过原生。最好观察到的A分段shared归约v1，106万／212万原子仍慢约8.8%／3.6%（单轮pilot）。完整对照、NCU分析及历史v1重现方法见 [实验报告](results/packed/README.md)。所有压缩模式保持可选、默认关闭。
