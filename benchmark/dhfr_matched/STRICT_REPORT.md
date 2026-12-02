# 完整短程力：统一输入输出的严格比较

2026-12-02，H10080GB物理GPU3，同一份DHFR二进制输入。此次比较的是完整direct-space算子，不再仅比较 `computeNonbonded` 与 `piece_list_force`。

## 统一契约

- 输入：同一份驻留GPU的float32坐标/电荷/sigma/epsilon，逻辑形状N×6；相同例外表E条，每条i/j/qprod/sigma/epsilon；相同cutoff、Ewald alpha策略和正交周期盒。所有数据指纹沿用原公共fixture。
- 输出：每次重新计算的主机float64矩阵 **N×3**，原始原子顺序，单位kJ/mol/nm。
- 计算包含：cutoff内Ewald短程库仑+LJ、周期minimum-image倒空间排除抵消、按原始未包裹坐标计算的非周期物理1–4替换、邻居数据维护、力清零与累加、排序恢复、下载和主机输出转换。
- 不包含：FFT/倒空间网格力、能量、积分、Context/计划创建、驻留设备缓冲区的初始化分配和初始参数上传。每次调用产生的主机输出分配与转换包含在计时内。固定快照、不积分；每次调用仍保留实现所需的邻居维护。cuPo每次明确调用cell-list refresh，OpenMM执行其原生邻居检查/维护，不强制两种算法采用相同内部重建策略。

OpenMM使用原生NonbondedForce PME，direct group0、reciprocal group1，只请求group0。cuPo使用**标准Ewald C API**的cell-list、dspace prepare/execute/finish和tuples物理例外接口；没有改成自定义表达式，也没有运行网格。库缺少插件级独立direct group，因此本结果是 **OpenMM原生direct接口 vs cuPo独立C API direct接口**，不是原插件完整PME路径的原封不动分拆。cuPo采用独立direct调优、boxSafety1.0，可能与集成插件并发长程路径的调优选择不同；本次trace仍为 `ca_piece_352_force::piece_list_force<CaEwald,…,64>`。

## 端到端同维度结果

以下为**无profiler**的API wall time：预热60次、计时60次，包含下载、Python绑定/主机处理及float64输出转换。它表示相同输入输出契约下接口实现的性能，不是纯CUDA计算延迟。

测试在同一空闲GPU3上顺序执行；节点其他GPU仍有任务，未锁定时钟或隔离主机CPU。因此这里报告60次样本的中位数和p95，不声称独占机器下的置信区间或跨平台固定加速比。

| 原子数 | 两端输出shape/dtype | OpenMM median ms | cuPo C API median ms | OpenMM/cuPo | OpenMM p95 ms | cuPo p95 ms |
|---:|---|---:|---:|---:|---:|---:|
| 1,060,110 | (1,060,110,3) float64 | 21.564567 | 11.178719 | **1.93×** | 23.650204 | 13.185176 |
| 2,120,220 | (2,120,220,3) float64 | 43.418345 | 23.203082 | **1.87×** | 47.903518 | 25.883596 |

输出逻辑字节数分别为25,442,640B和50,885,280B，两端一致。API内部的数据布局、对齐、固定点中间表示、绑定开销以及实际传输仍可不同，这是实现差异，不声称所有内部操作等量。

## 完整GPU kernel工作量诊断

另起进程预热60次后，用Nsight Systems捕获5次完整短程调用。逐项核对不存在FFT、spread或interpolate；每个主核恰好5次。以下为所有相关kernel duration之和/5，**不是GPU elapsed latency**，不含memset/memcpy活动或主机处理；不可代替上面的统一输出端到端计时。

| 原子数 | OpenMM完整短程kernel累计 ms/次 | cuPo完整短程kernel累计 ms/次 | 累计工作时间比 |
|---:|---:|---:|---:|
| 1,060,110 | 2.503107 | 1.212659 | 2.06× |
| 2,120,220 | 6.744063 | 2.438359 | 2.77× |

以212万原子为例，完整短程kernel组成如下（平均ms/调用）：

| OpenMM | ms | cuPo C API | ms |
|---|---:|---|---:|
| computeNonbonded | 6.222721 | piece_list_force<CaEwald> | 2.092034 |
| computeBondedForces：非键例外 | 0.229763 | exclusion_cancel_windows | 0.153368 |
| 邻居检查/排序、清零等其余kernel | 0.291579 | grouped_bonded：物理替换 | 0.020089 |
| | | matrix_rowsort | 0.083788 |
| | | matrix_migrate | 0.032863 |
| | | unsort_force_to_fixed64 | 0.056217 |

cuPo输出固定点buffer的cudaMemset也在API计时和原始trace中，只是不属于kernel表。OpenMM的buffer清零由kernel执行。这再次说明不能将kernel计数或kernel时间和直接当作严格端到端延迟。

## 输出正确性及可复核性

两边实际保存的NumPy输出逐项验证shape、float64 dtype和finite；全部3N分量比较，不抽样。精度阈值在计时前固定为NRMSE≤1e-4，不要求跨实现逐位相等。

| 原子数 | cuPo输出对OpenMM输出NRMSE | cuPo对参考最大绝对分量误差 kJ/mol/nm | OpenMM对导出direct参考NRMSE |
|---:|---:|---:|---:|
| 1,060,110 | 5.782666e-6 | 0.333817 | 0 |
| 2,120,220 | 7.529247e-6 | 0.334402 | 0 |

最大 `abs(error)/max(1,abs(reference))` 分别为0.03817和0.04334，原始记录完整保留。全局NRMSE较小不等于每个接近零的力分量都有相同相对精度；本次验证没有声称跨实现逐位一致或长期轨迹一致。

输入SHA256：106万 `ee7251a8e602f29918d3cb1a86f92cfa3e7b229df549f832118317b3794a538d`；212万 `0ce1be260b86f73bd677f7a943cc8389950d7e43d188fed833ac8b36c44df843`。两边同规模指纹一致。cuPo库SHA256 `471726f73edf597face70d314ad4d702a4d2de004110abe7ba9c89dfd282dd3e`，pair ABI6/direct ABI9；Python wrapper只做API调用和输出转换，不嵌入厂商实现。

原始60次样本、5次trace逐核归约及精度记录见 [strict/strict-summary.json](strict/strict-summary.json)。机器上的完整输出/trace在 `/public-data/malixian/npt-benchmark/dhfr-matched/final/strict/`。四组Nsight报告与SQLite归档 `dhfr-strict-direct-traces.tar.gz`，SHA256 `27e13c3b2984a64bdc31397251f7c58fdf3f93e54884af998262fc54f899c50e`，已取回本机artifacts。

复现：从benchmark目录运行 `python -m dhfr_matched.strict_capture --root /path/to/final --gpu 3 --python /path/to/python --nsys /path/to/nsys`，再运行 `python -m dhfr_matched.strict_summary /path/to/final/strict`。基础23558原子只做正确性检查，不纳入性能表。
