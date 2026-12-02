# 根据cuPo特征尝试优化OpenMM短程力（2026-12-03）

**同构建OpenMM主核在106万/212万原子下，耗时分别降低约11.8%/6.6%；完整接口未观察到稳定提升。** 512线程块＋优先L1请求是本轮最快的已测配置。另一项保留每tile定点舍入的目标端力聚合没有带来额外主核收益，默认关闭。所有改动均为显式开关，不替换现有环境，也不自动改变上游默认值。

## 1. cuPo分析与优化假设

此前相同DHFR PME输入的主核NCU对照给出了以下线索（这是修改前的预编译OpenMM对照，不是本轮优化后指标）：

| 指标 | OpenMM | cuPo PME |
|---|---:|---:|
| SM throughput | 33.56% | 69.83% |
| Memory throughput | 23.35% | 74.53% |
| DRAM throughput | 18.24% | 1.49% |
| Active-warp occupancy | 45.43% | 49.17% |
| DRAM read/write GB每主核 | 2.449 / 0.953 | 0.0845 / 0.0209 |

原始依据见 [此前同输入NCU分析](../dhfr_matched/PARALLEL_ANALYSIS.md)。Memory不是HBM带宽利用率，SM throughput不是单纯FLOPS利用率，DRAM字节也不是粒子逻辑输入大小。不同主核的中间输出和修正边界不同，上表不能被解释为完整短程流水线总访存量相差32倍。

已确认OpenMM采用warp协作32×32原子块对、shuffle交换粒子数据、逐tile向fixed64力缓冲区原子累加。cuPo则有随N增加的大量CTA、512线程/CTA及约47.5KiB动态shared。按cell/piece分组并协作复用数据是合理推测；“64目标粒子、每粒子8线程”仍没有实现层证据。本轮没有照抄这一未证实映射。

选择了两类可验证改动：

1. **调度/缓存：** 比较128/256/512线程、不同CTA数、L1/equal偏好和已有邻居块策略。原生context偏好shared，而短程主核实际只用少量shared，故测试每kernel优先L1请求。第6节的NCU已确认实际shared carveout变化，不是仅凭配置名判断。
2. **写回合并：** 连续ordinary neighbor tiles共享目标原子时，保持各tile原有float→fixed64转换，再在3个unsigned64寄存器中合并，目标变化/循环结束时写回。邻居端原子写、排除tile、single pairs、公式和能量不变。它属于kernel内部写回聚合，不是新增kernel融合。

## 2. 同工具链与相同输入输出

官方OpenMM8.4.0 revision `47684368dbbe4185d068be77d32a962059cfc37c`。独立源码构建用G++11.4/CMake3.22.1/CUDA12.8；已安装wheel CUDA后端用NVRTC13.4。**下表的源码默认与优化版使用完全相同的插件文件和工具链，仅运行开关不同**；不将更换编译器的差异算作优化收益。[实际构建身份](build-metadata.json)

最终同卡比较在H10080GB物理GPU2、UUID `GPU-3a6d868b-775e-3236-988f-2772678876f2` 上进行。使用相同DHFR驻留输入：N×6 float32粒子字段、相同例外表、周期盒、cutoff和Ewald策略；输出均为原始原子顺序 **N×3 float64，kJ/mol/nm**。包含完整direct短程力、排除/物理例外、邻居维护、力恢复、下载与转换，不含FFT/网格长程力。cuPo使用标准Ewald C API独立direct调优，不是Prolate。

源码默认：4CTAs/SM、256线程、上游缓存偏好、large-neighbor-block自动策略。优化版只设置：

```bash
FASTPO_FORCE_BLOCK_SIZE=512
FASTPO_FORCE_CACHE_CONFIG=l1
```

实际grid仍为528，block从256变为512；每CTA从8个warp增至16个。上游context仍有6CTAs/SM的grid上限，不声称已经改成cuPo的细粒度piece架构。

## 3. 最终主核与完整GPU算子工作量

独立Nsight采集，每项预热30次、捕获30次；主核列为30次中位数。每次主核调用恰好1次，trace中没有FFT、spread或interpolate。

| 原子数 | 同构建OpenMM默认主核 ms | OpenMM优化主核 ms | 主核耗时降低 | cuPo PME主核 ms |
|---:|---:|---:|---:|---:|
| 1,060,110 | 2.229199 | 1.965079 | **11.8%** | 1.040075 |
| 2,120,220 | 5.590811 | 5.219655 | **6.6%** | 2.091327 |

优化后主核耗时仍为cuPo的约1.89倍/2.50倍。这个倍率只描述主核，不是严格等价完整短程接口的倍率。

| 原子数 | 默认完整短程kernel累计 ms/次 | 优化版累计 ms/次 | cuPo累计 ms/次 |
|---:|---:|---:|---:|
| 1,060,110 | 2.510932 | 2.246338 | 1.212720 |
| 2,120,220 | 6.107422 | 5.737883 | 2.436468 |

累计值是全部kernel duration之和/30，不是GPU elapsed或端到端延迟；不含memcpy/memset。尤其cuPo有2次非kernel清零，不能把跨后端累计值当作严格完整流水线延迟。OpenMM默认/优化的kernel集合和计算范围保持一致。

## 4. 相同N×3输出的端到端接口

以下来自单独无profiler运行：预热60次、计时60次，中位ms/次。包含主机输出分配/处理、下载、原子顺序恢复和float64转换。

| 原子数 | 同构建OpenMM默认 | OpenMM优化 | cuPo C API |
|---:|---:|---:|---:|
| 1,060,110 | 20.555993 | 20.445950 | 7.612105 |
| 2,120,220 | 44.049441 | 44.425752 | 23.276647 |

完整接口变化约为−0.5%/+0.9%，**未观察到稳定收益**。主核节省约0.26/0.37ms，远小于该接口的主机、输出和传输总开销，不能把主核11.8%/6.6%直接套到端到端上。本轮没有调整主机线程池；未显式设置OPENMM_CPU_THREADS，节点报告192逻辑CPU。共享主机CPU未隔离，时钟未锁定，不将这些小幅API变化解释为显著改善或退化。

安装wheel的同期API中位耗时分别为21.279535/42.651391ms，仅作部署参考，不与新构建直接相除来声称CUDA源码优化收益。

## 5. 写回聚合的负结果与消融

另在GPU3对212万原子做了7组通过前后外部进程检查的同构建探索，每项30次主核采样：

| 配置 | 主核中位ms | 寄存器/线程 |
|---|---:|---:|
| 默认256线程 | 6.205718 | 56 |
| 仅512线程 | 5.918105 | 56 |
| 512线程＋L1请求 | **5.772766** | 56 |
| 目标端fixed64聚合，256线程 | 6.186674 | 64 |
| 聚合＋L1，256线程 | 6.079350 | 64 |
| 聚合＋L1，512线程 | 5.774966 | 64 |
| 聚合＋L1，128线程/6CTA每SM | 6.113369 | 64 |

写回聚合与同设置无聚合版本基本持平，没有额外收益。寄存器从56升到64，但第6节显示occupancy并未明显下降，因此不能把无收益简单归因于occupancy或spill。该实验确实减少了归约事务和L2流量，却没有降低DRAM流量，说明减少目标端写回还没有触及全部关键成本。

这组探索的绝对时间不能与最终GPU2表混合；优化收益使用各自同卡对照。[7组有效探索](results/controlled-sweep.json)

## 6. 同构建优化前后NCU

212万原子，同一GPU2、同一输入与插件，每组3个force-only主核样本取中位数。kernel replay、cache-control all、clock-control none；仅目标进程加载兼容驱动，工具本身保留系统库。完整原始CSV、策略和单位见 [ncu_results/metrics.json](ncu_results/metrics.json)。本表是重放诊断，不用于API或稳态延迟排名。

| 指标 | 默认256线程 | 512线程＋L1 | 再加fixed64聚合 |
|---|---:|---:|---:|
| SM throughput % | 33.48 | 35.58 | 36.21 |
| Memory throughput % | 23.30 | 24.70 | 24.73 |
| DRAM throughput % | 17.97 | 16.77 | 16.67 |
| Active-warp occupancy % | 45.42 | 45.66 | 45.55 |
| 寄存器/线程 | 56 | 56 | 64 |
| shared carveout KiB/SM | 228 | **16** | 16 |
| static shared B/CTA | 1,024 | 2,048 | 2,048 |
| DRAM read GB | 2.399771 | 2.087563 | 2.107163 |
| DRAM write GB | 0.937635 | 0.806657 | 0.814445 |
| DRAM读写累计 GB | 3.337406 | **2.894220** | 2.921608 |
| L2 traffic GB | 6.672437 | 6.048119 | **5.407590** |
| global RED sectors，百万 | 73.611242 | 73.613356 | **60.344538** |

shared carveout来自 `launch__shared_mem_config_size`，不是CTA实际使用量；本轮确实从228KiB降到16KiB。占用率基本相同，优化收益不能归因于提高occupancy。默认→优化的DRAM读写累计降低约13.3%，L2流量降低约9.4%，global RED sectors基本不变；这与缓存和访问时序改善相符，但不能单独分解block size与cache preference的贡献。

再加力聚合后，相对512＋L1的global RED sectors降低约18.0%、L2流量降低约10.6%，但DRAM读写累计反而约高0.9%，没有额外性能收益。目标端通常连续，邻居端可能散乱，去掉部分已缓存目标写回而保留邻居更新，是与数据一致的解释；尚未用分侧地址/指令/stall计数证明唯一原因。

本机这些无返回值atomicAdd被计入global reduction/RED路径；`global_atomic_sectors`为0不代表没有原子更新。SM与Memory百分比升高也不自动代表更快：聚合版SM throughput更高，性能却没有改善。

本次没有把OpenMM改成cuPo的piece数据结构、共享内存分块或未经证实的8线程/粒子模式；也没有减少两者都已融合的库仑＋LJ kernel调用数。两者仍有显著差距，需要进一步的数据布局与工作划分研究，不能用这次launch/cache调优声称已复现cuPo架构。

## 7. 正确性

- 原始快照、整体平移 `[0.2,-0.15,0.17]` nm、逐原子1e-4nm随机微扰、恢复原始位置，覆盖位置更新与邻居维护情形。
- 两种原子数上，默认、调优、聚合版本的force-only结果对wheel均为 **NRMSE=0、最大绝对差=0**，全部3N分量检查，不抽样。
- 同时请求力与能量也通过：force相对force-only参考的NRMSE≤7.4e-8，wheel自身亦有相同量级差异；能量最大相对差低于7e-16。
- cuPo完整短程输出对wheel的NRMSE为5.782666e-6/7.529247e-6；输入输出维度一致不意味着跨实现逐位相等。
- 补丁默认关闭时，8组预处理组合与原源码token一致；开启但不适用的6组组合也一致。模64位算术模型及warp边界分割各10000例通过。[验证记录](cpu-verification.json)

[逐快照正确性记录](validation/)中的validation-only运行不包含计时样本，不参与任何性能排名。[最终原始样本和逐核统计](results/final-summary.json)含全部60次API和30次主核样本。

## 8. 资源、可复现性与剩余限制

初始GPU2扫描期间有新外部任务出现；后续GPU3补充配置也捕捉到竞争，均未用于最终优化排名。最终流程只接纳前后未观察到外部计算进程、指纹/维度/构建一致且有完成标记的步骤。它不能证明期间绝无短暂任务；未设置独占模式、未停止外部作业、未修改驱动或GPU时钟。资源竞争出现时拒绝记录并按步骤重试。

最终端到端、独立Nsight和三组NCU已取得通过检查的数据。此前OpenMM/cuPo的主核利用率只作为实验动机；优化前后利用率与流量的结论来自第6节的同构建新采样。仍不声称在完整NPT、其他体系或其他精度上普遍提速。

运行方法、补丁边界和隔离构建说明见 [README](README.md)、[PATCH_NOTES](PATCH_NOTES.md)、[ACCUM_NOTES](ACCUM_NOTES.md)。测试机器原始数据根目录 `/public-data/malixian/npt-benchmark/openmm-opt/`。所有源码库位于独立build目录，现有conda环境库未被覆盖；实验默认保持上游行为。

有效原始trace归档为该目录的 `openmm-optimization-raw.tar.gz`（4,875,728字节），SHA256 `40d3f6ca35858959f69914c6717308115d18fc46fa2df5835737968fbf58cdb1`；本机副本保存于工作区 `artifacts/`。包含13组有效Nsight trace、3组NCU报告及元数据，逐文件校验见 [raw-manifest.json](results/raw-manifest.json)。大体积力数组保留在测试机，不进入Git；被拒绝的竞争运行不进入归档。
