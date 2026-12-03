# cuPo 实际候选队列计数

这是 `piece_352_force::piece_list_force<CaEwald, Ortho,0,64>` 的诊断插桩，
不是性能 benchmark。安装的 libcupo 不变；只在启用期间，用相同参数启动独立 PTX 模块。
`instrument.py` 生成插桩，`intercept.cpp` 拦截启动，`case.py` 驱动真实输入并验证所有力分量。
供应商 PTX 不随仓库分发；生成器只接受已记录 SHA256 的原始 entry。

## 实测结果

DHFR 周期复制输入，cutoff 约 0.9 nm，H100 80GB，cuPo 0.3.5。
相同坐标及物理参数对应 `screening/results/summary.json` 的 45/90 倍体系。

| 计数位置 | 1,060,110 原子 | 2,120,220 原子 |
|---|---:|---:|
| 原始几何 mask，尚未施加所有权 mask | 208,222,247 | 414,338,529 |
| 几何 mask 加所有权约束 | 162,553,592 | 325,103,944 |
| 实际提交到压缩队列的候选 | 162,553,592 | 325,103,944 |
| zero-reserve 类 | 96,339,843 | 192,751,455 |
| LJ-reserve 类 | 66,213,749 | 132,352,489 |
| 通过后续真实距离检查 `r² < cutoff²` | 161,873,179 | 323,746,511 |
| 队列候选中未通过真实距离检查 | 680,413 | 1,357,433 |
| 非空压缩记录 | 16,547,720 | 33,014,645 |
| CTA 数 | 13,600 | 27,880 |

这两个输入全走 fast 路径，无 fallback 或 general batch。
参数分类在这两个输入上没有进一步减少所有权筛选后的候选数。
两类 reserve 的标签沿用 PTX 变量名，不代表 zero-reserve 内的总力为零。
真实距离通过数也不等于非零力对数；物理例外修正由完整 backend 另行处理。

三次重复计数一致。原始 PTX 对照、插桩执行和恢复原始执行均与原始 cuPo 的
全部 `N×3` float64 力输出逐分量一致。每次 force 恰好拦截一个目标启动。
Nsight Systems 的单次 force 捕获也只有一个 piece kernel（见 coverage CSV）。
插桩包含原子计数和同步，CSV 中时间不能用于性能比较。

## 与此前自己实现的筛选是否一样

**当前不能宣称一样。** 此前 `hmma-prescreen-only` 的有向、含 self 候选数分别为
453,480,968 和 906,675,767；cuPo 实际队列采用所有权约束，不能直接拿原始计数相除。

若按每个无向非 self 对只存一次的口径，把 cuPo 候选暂换算为 `2*C+N`，得到
326,167,294 和 652,328,108，仍明显不同于此前 HMMA 保留数。
这只是口径换算估计，不是已验证的逐对集合对应。
旧筛选的候选表是自建公共 cell list，保守距离表达式也不是恢复出来的 cuPo 完整表达式，
所以相同坐标不意味着筛选输入、padding、所有权和阈值完全相同。

作为交叉校验，旧 exact-cutoff 的有向含 self 数为 324,806,528 和 649,613,100。
对 cuPo **真实距离通过数** 作 `2*P+N` 换算得到 324,806,468 和 649,613,022，
仍分别少 60 和 78。尚未输出 pair ID 定位这些边界差异，不能归因于特定舍入操作，
也不能声称逐对等价或没有漏对。完整力输出一致仅证明插桩未改变原始 cuPo 行为。

## 重现

需要 Linux CUDA 头文件、支持 PTX 9.4 的驱动、原有 DHFR fixture/backend 依赖。
本次私有环境用 CUDA 13.4 compatibility driver；CUDA 12.8 的头文件用于编译拦截器。

```bash
cd benchmark
python -m cupo_counts.instrument /path/to/original-entry.ptx /tmp/count.ptx
python -m cupo_counts.instrument /path/to/original-entry.ptx /tmp/plain.ptx --plain
g++ -O2 -std=c++17 -shared -fPIC -I/usr/local/cuda-12.8/include \
  cupo_counts/intercept.cpp -o /tmp/count.so -ldl
CUPO_COUNT_PTX=/tmp/count.ptx CUPO_COUNT_CUDART=/path/to/libcudart.so.13 \
LD_PRELOAD=/tmp/count.so:/path/to/compatible/libcuda.so.1 \
CUDA_VISIBLE_DEVICES=2 python -m cupo_counts.case /path/to/dhfr-45.bin \
  --hook /tmp/count.so --output /tmp/count-45.json --calls 3
```

先将 PTX 换成 plain 并加 `--plain` 做对照，再运行插桩。
`--profile` 用 cudaProfilerStart/Stop 标记首个测量 force，可配合
`nsys profile --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi`。
实际 kernel 来自独立 direct-only 自动调优；小规模可能选择 piece_416 等不同变体。
该情况会因目标未命中而失败，不会把零计数接受为结果。
拦截器不支持 CUDA Graph 节点替换；覆盖验证不可省略。

`results/` 保存原始 JSON、PTX 生成元数据和覆盖 CSV；包含 fixture、库、PTX、hook 哈希。
当前仅验证了 fast 路径；general/fallback 插桩位置已实现，但未作为已验证的运行结果报告。

55 项 CPU 回归在远程 Python 3.12/OpenMM 环境全部通过（`results/unit-tests.log`）。
实测 PTX 是 Windows 文本模式生成的 CRLF 文件；生成器在 Linux 复现的 LF 文本
经换行归一化后完全一致。元数据分别记录实测文件和归一化文本的 SHA256。
原始证据归档保存在本机仓库外 `artifacts/cupo-count-evidence.tar.gz`，SHA256：
`a0e8f93c37196a608820ad80ea8d4c02a1242833cee2fc0d8a5d1a2331ca0a67`。
