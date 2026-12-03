# 候选 pair 与实际 warp 步骤计数

2026-12-03，H100 GPU2，诊断插件独立构建，插件 SHA256 为 `b95b7217cfb793b1b54d997b72bb0c500b208294f593297f29e30c8ddb8c696e`。本报告是计数结果，不采用带原子计数和额外 cutoff oracle 的 kernel 耗时。

每个输入、每种模式重复 3 次完整 force-only 调用；计数逐项稳定，HMMA 与 scalar 计数完全一致，全部 Nx3 输出与同插件 off 逐位相等。GPU 返回的实际循环迭代数与掩码推算的非空步骤数一致。

## 每次完整调用的计数

下面的 pair 是普通邻居 tile 中两个原子 ID 均有效的候选计算次数，已剔除 padding，不表示经过全局去重的无序物理 pair。精确有效近邻另列。一个 warp 步骤对应原生 32 次循环中的一次，最多容纳 32 个 lane 的候选。

| 指标 | DHFR45：1,060,110 原子 | DHFR90：2,120,220 原子 |
|---|---:|---:|
| 筛选前有效候选 pair | 362,761,146 | 718,956,048 |
| 筛选后有效候选 pair | 130,834,219 | 263,660,631 |
| 候选 pair 减少 | **63.9338%** | **63.3273%** |
| 原生 warp 步骤数 | 11,836,736 | 23,464,160 |
| 筛选后实际执行步骤数 | 11,792,711 | 23,370,415 |
| 整步为空而跳过的步骤数 | 44,025 | 93,745 |
| 整步为空比例／步骤减少比例 | **0.3719%** | **0.3995%** |
| 仍需执行的步骤比例 | 99.6281% | 99.6005% |
| 执行步骤中有效候选 lane 比例 | 34.6703% | 35.2557% |
| 每个执行步骤平均有效候选数（最多32） | 11.0945 | 11.2818 |
| 精确 cutoff 内 pair，筛选前 | 127,679,376 | 257,350,664 |
| 精确 cutoff 内 pair，筛选后 | 127,679,376 | 257,350,664 |
| 有效近邻误删 | 0 | 0 |

这里“整步为空”是指 **32 个 lane 的预过滤掩码全部为零**，不只是这一轮碰巧没有精确 cutoff 内的贡献。实际计数器在筛选后的真实循环体入口递增，不仅根据保留 pair 数估算。

## 覆盖范围与 padding

| 指标 | DHFR45 | DHFR90 |
|---|---:|---:|
| 普通邻居 tile 数 | 369,898 | 733,255 |
| 进入 singlePeriodicCopy 预过滤的 tile | 369,898（100%） | 733,255（100%） |
| 完全空的 tile | 2 | 0 |
| 编码不安全而全保留的 fallback tile | 29（0.00784%） | 45（0.00614%） |
| 包含 padding 的原始候选槽位 | 378,775,552 | 750,853,120 |
| 包含 padding 的掩码保留槽位 | 146,744,359 | 295,438,025 |

排除项／对角 tile 和 singlePairs 路径未计入这些 pair／步骤分母，继续使用原生流程。100% 是普通邻居 tile 的覆盖率，不能推广为整个 kernel 的覆盖率。含 padding 的保留槽位用于说明实际掩码分支活跃度；它高于有效原子候选数，因为无效原子仍由原生 isExcluded 屏蔽。

## 对性能负结果的解释

这组计数支持此前的 SIMT 判断：约 63% 的候选被筛掉，但它们主要是尚有其他活跃 lane 的步骤中的空洞。约 99.6% 的 warp 步骤仍需进入力计算体，保留下来的工作没有压缩到满载 warp；仅替换预过滤不足以按 pair 减少比例缩短执行时间。

筛选后保留的有效候选只比精确 cutoff 内候选多约 2.5%，说明当前保守阈值本身已较紧。fallback 比例也很低。本次普通 tile 覆盖不足或大量 fallback 均不能解释主要差距。

新增编码／HMMA／掩码工作，而大部分 warp 步骤保留，与此前约慢 2.5% 的独立计时结果方向一致。但本次没有采集 instruction/stall/SM utilization，不能把全部耗时差精确归因于某一项。下一步应优先验证压缩后重新分配 pair 的收益。

## 复现

```bash
export PYTHONPATH=$PWD/benchmark
# 使用新的空构建目录，避免改变旧实验插件
python -m openmm_hmma.build --work /path/to/new-count-build --cuda /usr/local/cuda-12.8
python -m openmm_hmma.counts --data-root /path/to/fixtures \
  --plugin /path/to/new-count-build/plugins/libOpenMMCUDA.so \
  --gpu 2 --output /path/to/counts --calls 3 --scales 45 90
```

底层诊断开关是 `FASTPO_FORCE_PREFILTER_STATS=/absolute/path/counts.jsonl`，必须在创建启用 scalar/HMMA 的 kernel 前设置。每次原生 computeNonbonded launch 在同一 stream 上清零 device counter，执行后同步读取，并输出 force/energy 标志与14项 uint64计数。默认未设置时 shader instrumentation 由预处理去除。不要用诊断开关下的时间评价性能。

`summary.json` 保存原始计数、输入及插件哈希、逐次完整力校验；四份 JSONL 各保存3次原生 launch 的原始计数。70项回归通过，独立代码审查未发现阻塞问题。仓库外归档清单见 `evidence.json`。
