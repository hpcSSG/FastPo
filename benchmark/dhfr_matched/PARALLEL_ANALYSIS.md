# OpenMM/cuPo PME 短程主核并行与访存对照

后续 [SASS分析](SASS_ANALYSIS.md) 已确认目标sm_90函数包含HMMA候选筛选、shared整数力累加及global归约路径，细化了下文仅基于grid/block提出的假设；仍未证明64目标×8线程映射。

2026-12-02，在相同物理GPU3（H10080GB）上，对同一份2,120,220原子DHFR公共输入补测各3次NCU样本。两者均为PME，非Prolate。输入SHA256为 `0ce1be260b86f73bd677f7a943cc8389950d7e43d188fed833ac8b36c44df843`。原始CSV和日志、三次样本与中位数见 [ncu-pair/metrics.json](ncu-pair/metrics.json)。

## 实测对照

| 指标（3次中位数） | OpenMM computeNonbonded | cuPo piece_list_force<CaEwald> |
|---|---:|---:|
| Grid / block | 528 / 256 | 42,159 / 512 |
| SM throughput % | 33.56 | 69.83 |
| Memory throughput % | 23.35 | 74.53 |
| DRAM throughput % | 18.24 | 1.49 |
| L2 throughput % | 22.41 | 7.36 |
| Active-warp occupancy % | 45.43 | 49.17 |
| 寄存器/线程 | 56 | 64 |
| static/dynamic shared B | 1,024 / 0 | 240 / 48,640 |
| DRAM read GB/主核 | 2.449465 | 0.084542 |
| DRAM write GB/主核 | 0.953448 | 0.020933 |
| L2 traffic GB/主核 | 6.697609 | 1.125984 |
| NCU waves/SM | 1 | 159.69 |

GB按10^9字节。DRAM总读写约3.402913GB和0.105476GB，相差32.26倍；L2流量约相差5.95倍。这些是相同NCU冷缓存/重放条件下的硬件计数，不代表稳态生产运行必然保持相同比例。Memory采用 `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`，不是显存容量，也不等于DRAM带宽；SM throughput也不是单纯FLOPS利用率。cuPo高Memory、低DRAM并不矛盾：L1/shared等片上数据通路的活动也属于分析范围。不能据此直接认定具体bank conflict或唯一瓶颈。

NCU设置：kernel replay、cache-control all、clock-control none，profile-from-start off，由profiler API开启；跳过2个匹配launch，采集后续3个，SpeedOfLight/LaunchStats/Occupancy加DRAM读写及L2字节指标。共6份launch记录均匹配目标核。NCU改变串并发、缓存和时序；日志中的API wall time包含剖析开销，不能用于性能比值。独立Nsight Systems稳态主核平均耗时仍为OpenMM6.466441ms/cuPo2.129317ms。

测试GPU空闲后顺序采集；共享节点其他GPU仍有工作，未锁定时钟，三次中位数不构成置信区间。两份原始NCU报告归档 `dhfr-pme-ncu-pair.tar.gz`，SHA256 `340922b5fc58e7fc88d22b4ea81d1b578464aaf88a34cb11311cfb943a209490`，保留于测试根目录及本机工作区artifacts；采集脚本见 [ncu-pair/capture.py](ncu-pair/capture.py)。

## 根据grid/block可以提出的并行假设

OpenMM源码已确认warp协作遍历32×32原子块对，交换数据并累计双端力，CTA循环处理多个tile，最终通过64位定点原子加法累加力。528CTA等于H100132个SM的4倍；256线程即8warps/CTA，共4224个warp。Grid不需要等于原子或邻居任务数。

cuPo的证据是42159CTA、512线程即16warps/CTA、约47.5KiB动态shared，grid与同次charge2grid的grid一致。N/grid=50.29原子；106万原子旧记录N/grid=51.38，体系扩大时grid也近似线性扩大。

据此，较合理的候选是“按空间cell/piece分组的细粒度CTA，协作处理一组目标粒子及其邻域”，而不是OpenMM的固定少量CTA循环遍历全局tile列表。若模板64代表目标粒子容量，则平均有效填充约78.6%，512/64=8，可以构造每个目标粒子8线程协作、先归约再输出的模型。这一8线程映射只是可实验假设：64的精确语义、目标/邻居分工、shared布局、是否利用牛顿第三定律、每对算一次还是两次，现有trace不能证明。shared也可能同时用于位置参数缓存、力归约、临时索引等，不应全部解释为邻居坐标缓存。

## 输入与工作量是否相同

物理层面相同：坐标、电荷、逐原子LJ参数、cutoff、周期盒、排除/例外参数完全一致；PME普通非排除对的目标公式相同。若只将xyz/q/sigma/epsilon各存为一个float32，基础粒子字段为N×24B=50.88528MB。这只是逻辑输入估算，不包括索引、排除表、力缓冲等，也不是任一实现的实际读入字节数。

工程层面不同：排序后的布局、对齐和预变换参数、cell/piece或tile邻居结构、候选对数量、无效lane、缓存重用、双端力归约与写回，以及主核内外排除项划分均可能不同。因此不能假设相同候选pair数、相同指令/FLOP数、相同实际访存量。DRAM和L2计数已经直接显示两者流量不同。原生OpenMM主核和cuPo主核的融合范围也不完全相同，严格端到端算法对照需包含对应排除/例外修正。

因此可将两者作为“相同物理输入下的短程库仑+LJ实现”比较；不能当作“相同字节数、相同操作次数的同一个kernel”来解释利用率或速度差。当前证据支持cuPo具有更高SM活动、更低外部存储流量，且收益并非主要来自更高occupancy；但尚不能将优势唯一归因于某一种缓存或8线程映射。

参考：[OpenMM8.4并行实现](https://github.com/openmm/openmm/blob/8.4.0/platforms/cuda/src/kernels/nonbonded.cu)、[cuPo direct-space接口](https://docs.nvidia.com/cuda/cupotential/c-api/reference)。
