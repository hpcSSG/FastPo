# cuPotential 非键热点与 CUDA 复现实验

日期：2026-12-02。**短程成对遍历是第一大项，邻居结构更新不是第二大项。**
本次四场景、两种有效规模中，按语义组第二名是倒空间计算；按单核第二名是力插值。

## 1. 全窗口耗时与调用统计

使用8份已校验的 Nsight Systems 窗口，范围约106万–226万原子，每份150个积分步。
窗口包括批次能量同步和 NPT 压控额外计算。分母是已归类为 nonbonded 的 GPU kernel
**累计时长**；并发 kernel 可以重叠，这不是 wall-time 百分比。

| 场景 | 原子数 | 成对遍历 % | 倒空间 % | cell/matrix 更新 % |
|---|---:|---:|---:|---:|
| 1AKI | 1,130,895 | 68.44 | 18.93 | 5.05 |
| 1AKI | 2,261,790 | 68.55 | 18.89 | 5.29 |
| BACE | 1,119,728 | 67.92 | 18.58 | 5.24 |
| BACE | 2,239,456 | 68.01 | 18.33 | 5.70 |
| DHFR | 1,060,110 | 69.56 | 18.01 | 4.70 |
| DHFR | 2,120,220 | 69.60 | 17.84 | 5.14 |
| APOA1 | 1,106,688 | 68.34 | 19.14 | 4.62 |
| APOA1 | 2,213,376 | 68.56 | 19.10 | 4.69 |

成对遍历组包含 `piece_list_force` 和 `piece_list_energy`，不含单列的 exclusion
correction。更新组为 `cuda_matrix_rowsort` + `cuda_matrix_migrate`。它们是 cuPotential
的 cell/matrix 更新链，不能直接等同于传统 Verlet 邻居对列表的整表重建。
未知非键工作保留为 other，不强行归入上述组。

### DHFR 1,060,110 原子的单核明细

| 内核 | 调用次数 | 均值 µs/调用 | 中位数 µs | P95 µs | 非键累计时长 % |
|---|---:|---:|---:|---:|---:|
| piece_list_force | 144 | 1040.89 | 1040.86 | 1050.23 | 61.69 |
| force_interpolate | 156 | 154.67 | 154.59 | 158.05 | 9.93 |
| piece_list_energy [bool=1] | 12 | 1153.50 | 1153.16 | 1163.38 | 5.70 |
| charge2grid | 162 | 72.14 | 71.84 | 73.92 | 4.81 |
| exclusion_cancel | 144 | 79.94 | 79.87 | 81.28 | 4.74 |
| matrix_rowsort | 162 | 45.48 | 45.15 | 50.37 | 3.03 |
| unsort_force_to_fixed64 | 156 | 35.91 | 35.87 | 37.25 | 2.31 |
| piece_list_energy [bool=0] | 6 | 881.83 | 882.97 | 890.87 | 2.18 |
| matrix_migrate | 162 | 25.00 | 23.81 | 41.60 | 1.67 |

P95 来自实际 SQLite kernel 事件，使用 nearest-rank，不由总时长虚构分布。
162次更新对应1.08次/积分步，是此捕获协议的调用率，不是所有生产轨迹的固定频率。
语义组的 calls 是组内各 kernel launch 之和，不代表完整力计算次数。

完整名称、每步时间、调用率、全部场景、原始与LF规范化 CSV 校验值见
[kernel-ranking.csv](timing/kernel-ranking.csv)、[group-ranking.csv](timing/group-ranking.csv)
和 [hotspots.json](timing/hotspots.json)。公开精简历史报告没有 SQLite；重新计算分布
需要保留原始 trace 数据库。没有 SQLite 时分析工具仅给出均值，不编造中位数/P95。

![非键累计工作占比](figures/nonbonded-shares.png)

## 2. 厂商内核 NCU 实测

H100 GPU7，NCU2025.1.1，OpenMM8.4/cuPotential0.3.5/CUDA13.4。
50步预热后进入 profiler API 窗口；每类内核跳过2次匹配调用，再采3次。
使用 `SpeedOfLight`、`LaunchStats`、`Occupancy`；CUDA Graph按node捕获，kernel replay，
默认cache flush，`--clock-control none`。未修改驱动、计数器权限或GPU时钟。
共享节点其他GPU仍在运行；没有绝对时钟稳定或节点独占保证。
下表为3次中位数，不是置信区间。

| 原子数 | 内核 | SM % | Memory % | DRAM % | Occupancy % | grid | block | regs/thread | static/dynamic shared B |
|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| 1,060,110 | pair | 69.91 | 75.29 | 1.41 | 49.18 | (20631,1,1) | (512,1,1) | 64 | 240/48640 |
| 1,060,110 | interpolate | 50.33 | 41.57 | 13.93 | 48.91 | (528,1,1) | (256,1,1) | 64 | 20/0 |
| 1,060,110 | rowsort | 32.52 | 52.77 | 37.25 | 85.98 | (2772,1,1) | (96,1,1) | 32 | 528/6144 |
| 1,060,110 | migrate | 19.63 | 54.44 | 39.70 | 44.58 | (264,1,1) | (512,1,1) | 32 | 64/0 |
| 1,060,110 | spread | 67.55 | 65.87 | 11.66 | 46.11 | (20631,1,1) | (128,1,1) | 64 | 4320/0 |
| 2,120,220 | pair | 69.84 | 75.20 | 1.49 | 49.17 | (42159,1,1) | (512,1,1) | 64 | 240/48640 |
| 2,120,220 | interpolate | 50.65 | 32.70 | 14.91 | 49.15 | (528,1,1) | (256,1,1) | 64 | 20/0 |
| 2,120,220 | rowsort | 29.83 | 49.82 | 40.95 | 86.53 | (2772,1,1) | (96,1,1) | 32 | 528/6016 |
| 2,120,220 | migrate | 18.24 | 55.09 | 50.13 | 45.54 | (264,1,1) | (512,1,1) | 32 | 64/0 |
| 2,120,220 | spread | 69.01 | 64.36 | 13.11 | 45.86 | (42159,1,1) | (128,1,1) | 64 | 4320/0 |

Memory 是 `gpu__compute_memory_throughput...`，DRAM 是 `gpu__dram_throughput...`。
前者反映存储层级/数据通路，不能混同于 HBM 带宽或显存容量。
SM throughput 与 active-warp occupancy 也不是同一指标。
精确指标名、30个样本及原始CSV见 [metrics.json](vendor-ncu/metrics.json) 与同目录文件。

pair 的实际 CTA 是512线程；模板名中的64不是 blockDim。每线程64寄存器使 NCU
报告的寄存器 block 上限为2，而 shared-memory 上限为4；理论 occupancy 约50%，
实测约49%。动态 shared48,640B，static240B，另有driver开销和分配取整，
allocated shared49,920B。

pair 的 DRAM 仅约1.4%–1.5%，SM约70%，Memory约75%，没有证据表明它受 HBM
带宽饱和限制；应进一步观察 SM/片上数据通路。仅凭这些指标不能认定具体银行冲突、
指令依赖或唯一瓶颈。rowsort occupancy约86%；migrate的grid固定264个CTA，
可作为负载映射/访存研究线索，但不能据此断言增大grid必然有收益。

NCU 会序列化和重放、改变缓存状态。日志中的整步wall time含剖析开销，**未用于排名
或加速比**。排名使用独立 Nsight 窗口。NCU下autotune可能选择不同compact/cuFFT
组合，日志保留实际选择；本次仅分析指定节点，不外推完整并发NPT性能。

## 3. 融合与基本优化方向

标准非键pair接口同时携带电荷和LJ参数；trace只有共同的短程pair launch，没有分开的
短程库仑/LJ launch，支持 **launch级融合** 判断。具体内部指令与线程/pair映射不能
仅由名字和grid反推。轨迹还包含 `fusedLangevinMiddleStep`、`grouped_bonded` 和
compact卷积节点，但这些不算短程pair内部融合的证据。

可实验的方向是共享几何计算/粒子加载、减少重复遍历与中间force合并、缩短寄存器
live range并检查spill、按cell实际占用选CTA大小、复用邻居结构workspace和合并访存。
降低寄存器上限并不自动提高性能；厂商pair已融合，独立原型相对分离baseline的收益
不能当作cuPotential尚未获得的收益。

只看累计GPU工作，更新链约5%，即使消除也只减去约5%的此口径工作；真实wall-time
收益还取决于并发关键路径。因此优先研究pair和倒空间插值更有依据。

## 4. 独立 CUDA 复现与验证

源码、公式、原始21次event样本、block扫描、NCU结果和全部验证日志见
[cuda_repro](../../cuda_repro/README.md)。实现 CUDA12.8/CUB cell键生成、预分配radix
sort、排序坐标/cell range，以及分离库仑/LJ+combine、融合atom-thread、shared-tile
cell-CTA三种force版本，测试block64/128/256。

原型使用合成周期粒子、Ewald短程库仑+LJ、双向遍历和float force；**不是** vendor
Prolate、work packing、fixed64累加或完整MD拓扑的精确数值复刻，不能声称超过cuPotential。

默认稀疏fixture每cell最多8粒子：100万粒子split约1.50ms、fused约0.91ms，
200万约2.91/1.76ms，force融合约1.65×。包括每次完整cell重建，收益约1.58–1.60×。
shared-tile在稀疏fixture明显更慢：多数lane不产出force、CTA和同步开销过大。

补测较密fixture（100万粒子、每cell64粒子）后，split11.324ms、fused6.964ms、
shared-tile7.012ms。tile与最快fused只差约0.7%，不能把稀疏fixture的失败推广为
shared memory无效。NCU与非剖析CUDA-event计时分别记录，不混用。

执行了4096粒子独立CPU-double O(N²)检查、全部block/variant组合、稀疏/较密fixture。
百万级检查算法间一致性、有限值、ID排列和cell覆盖，没有百万级CPU O(N²)金标准。
稀疏最坏NRMSE约4.1e-6，较密约2.2e-6。较密force尺度较大，同时报告绝对误差、
参考最大force与scale-aware误差界，不隐去误差变化。具体阈值及所有样本见原型文档。

## 5. 验证与复现

原conda环境的完整 Python 回归36项通过，日志见 [unit-tests.log](unit-tests.log)。
CUDA原型另执行26个非法CLI参数检查、CPU参考/规模检查、27组计时和5份最终源码的
NCU捕获。源码/编译参数/二进制哈希见原型的 provenance.json。独立代码审查未发现
未处理的重大问题；另补充了NCU基本单位校验和超大box/cell推导的整数边界检查。

```bash
cd benchmark
python analyze_hotspots.py reports/h100-2026-12-01/final-benchmark \
  reports/h100-2026-12-01/final-benchmark-gpu7 \
  reports/h100-2026-12-01/final-apoa1 --output hotspot-results
python profile_hotspots.py --ncu /path/to/ncu --python /path/to/python-cupo \
  --data data-prepared --gpu 0 --scenario dhfr --cells 45 90 \
  --targets pair interpolate rowsort migrate spread --launches 3 --launch-skip 2 \
  --tmpdir /path/to/shared-owned-ncu-tmp --output ncu-results
```

私有glibc环境的NCU注入出现ASCII字符集问题，通过同版本sysroot的 `GCONV_PATH`
和UTF-8解决。公共NCU锁不可写时使用本用户拥有的共享TMPDIR，保留多个NCU间序列化，
不修改其他用户锁。采集脚本自动识别给定Python环境中的gconv目录。
大型 `.ncu-rep` 和历史SQLite保留在原测试归档，不入Git；公开CSV/JSON/log保留数值，
机器home路径规范化为占位符。

参考：[NCU profiling/replay/metrics](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)、
[NCU CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)、
[cuPotential C API](https://docs.nvidia.com/cuda/cupotential/c-api/reference)、
[Prolate splitting](https://docs.nvidia.com/cuda/cupotential/theory/splitting)。
命令以本次安装版本帮助和成功采集为准。
