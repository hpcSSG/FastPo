# DHFR 同输入短程成对力实测（2026-12-02）

**当前 CUDA 实现在真实 DHFR 上明显慢于 OpenMM 和 cuPo。之前稀疏合成输入的优势不能推广到真实体系。** 以下均在同一张 NVIDIA H100 80GB HBM3（物理 GPU3，UUID `GPU-af44a7bc-24c0-45be-df6e-03f4c445c78d`）顺序测试；驱动 570.211.01，OpenMM 8.4，cuPo 插件 0.3.5，自定义核由 nvcc 12.8.93 编译。

## 成对力主核

单位 ms/次，均为中位数。厂商数据来自 Nsight Systems 的60次实际 kernel 调用，CUDA 数据来自21次 CUDA-event 样本。所有规模保持相同蛋白/溶剂密度，按完整周期盒复制。

| DHFR 原子数 | 当前 CUDA | OpenMM PME `computeNonbonded` | cuPo PME `piece_list_force<CaEwald>` | cuPo 默认 Prolate `piece_list_force<CaProlate>` | 当前/OpenMM | 当前/cuPo PME |
|---:|---:|---:|---:|---:|---:|---:|
| 23,558 | 1.749280 | 0.038656 | 0.033600 | 0.033361 | 45.25× | 52.06× |
| 1,060,110 | 14.884224 | 2.426392 | 1.066345 | 1.040936 | 6.13× | 13.96× |
| 2,120,220 | 28.663391 | 6.461472 | 2.129455 | 2.088493 | 4.44× | 13.46× |

表中倍数为主核耗时比，越大表示当前实现越慢；不能解释为整步 NPT 或完整非键阶段的减速倍数。CUDA 配置在六个实测版本中按完整 direct 力中位耗时选择：基础体系 shared128、106万原子 global64、212万原子 global256。全局版本每线程负责一个目标原子，定向遍历周围27个 cell；共享版本每 CTA 遍历一个 cell 的目标原子块并分块加载邻居。

三个主核融合范围并非完全一致：当前 CUDA 普通循环跳过排除对，再单独修正；OpenMM 还使用 `computeBondedForces` 处理非键例外（本测试系统已删除所有真正的 bonded forces）；cuPo 还有 exclusion cancellation 以及输出 unsort。严谨的同公式对照是 **PME 三列**；Prolate 使用另一种短程/倒空间拆分，仅作 cuPo 默认实现的同输入参考。

## 完整 direct 力与额外操作

当前实现的完整 direct 力包含成对力、倒空间排除修正、物理1–4例外及输出恢复，不含 PME mesh。邻居构建单列，不计入稳态 force 时间。

| 原子数 | CUDA pair | CUDA 例外修正+scatter | CUDA 完整 direct 力 | CUDA 首次 cell 构建 | OpenMM 例外 kernel | cuPo PME exclusion kernel | cuPo PME unsort |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 23,558 | 1.749280 | 0.025216 | 1.774432 | 0.232800 | 0.005472 | 0.007888 | 0.001776 |
| 1,060,110 | 14.884224 | 0.091456 | 14.975584 | 0.240384 | 0.121937 | 0.082289 | 0.032177 |
| 2,120,220 | 28.663391 | 0.157632 | 28.821760 | 0.531936 | 0.239666 | 0.156881 | 0.062961 |

各列独立取中位数，因此不要求其和严格等于 complete 的中位数。cuPo unsort 服务于合并后的非键力，不能全部算作纯 direct 开销；cuPo 不提供单独导出 direct force group 的接口，因此没有把以上 kernel 时间强行相加并宣称为严格等价的完整 direct 延迟。多个 CUDA 流可能重叠，所有 kernel duration 的和也不等于 GPU elapsed latency。

当前实现106万/212万原子的完整 direct 中，成对力分别约占99.39%/99.45%。例外修正不是当前主要差距；主要优化目标仍是成对遍历与计算。这里只根据实际耗时定位，没有将未经本次 NCU 验证的原因当作结论。旧合成核的固定参数、稀疏候选和缺少真实排除结构使其不能代表本结果。

## 相同输入与数值检查

三个实现使用同一 DHFR 快照的坐标、电荷、逐原子 sigma/epsilon、Lorentz–Berthelot 混合、1–2/1–3排除、物理1–4参数、周期盒、0.9 nm cutoff 和5e-4 PME容差。导出之前统一为 float32；实际 cutoff 为其精确 float32 值，PME alpha 为2.9202899494484487 nm⁻¹（CUDA 使用其 float32 表示）。所有比较固定快照，不积分、不改变坐标。周期复制45份为 `[3,3,5]`，90份为 `[3,5,6]`。

CUDA 的**完整 direct 力**对 OpenMM 原生 direct force group 的全部3N分量检查；cuPo PME 的**完整非键力**对 OpenMM 完整非键力检查。两种 NRMSE 的分母/计算范围不同，不能直接比较大小来判断哪个实现更精确。

| 原子数 | CUDA direct NRMSE | CUDA 最大绝对分量误差 (kJ/mol/nm) | CUDA 最大 `abs(error)/max(1,abs(ref))` | cuPo PME 完整非键力 NRMSE | cuPo Prolate 完整非键力 NRMSE |
|---:|---:|---:|---:|---:|---:|
| 23,558 | 1.239056e-6 | 0.018332 | 0.002751 | 2.109832e-6 | 8.619454e-4 |
| 1,060,110 | 2.525562e-6 | 0.333178 | 0.014578 | 7.245640e-6 | 8.925883e-4 |
| 2,120,220 | 2.952376e-6 | 0.333741 | 0.021273 | 9.333365e-6 | 8.943033e-4 |

所有CUDA版本均覆盖全部原始ID、无重复/遗漏、非有限分量为0；六个配置在每种规模得到相同力。OpenMM 重载输入的 direct reference NRMSE 为0。cuPo Graph启用前后力的 NRMSE 为0；该检查在 profiler stop 后执行，或由同指纹且至少60次调用的独立 postgraph 验证运行提供。Prolate 数值包含不同拆分/近似带来的差异，不当作与原生 PME 相同的直接空间算子。

## 复现与证据

模块化运行方法见 [README](README.md)，CUDA 实现与编译说明见 [CUDA_README](CUDA_README.md)。原始计时样本见 `cuda-dhfr-{1,45,90}.json`、各厂商 JSON，全部 kernel 分布见 [vendor-summary.json](vendor-summary.json)。厂商预热10次、采集60次；`--cuda-graph-trace=node` 确保 cuPo Graph 重放中的主核也完整统计，归约器对每项检查60次调用。

最终输入及 Nsight 原件保存在测试机器 `/public-data/malixian/npt-benchmark/dhfr-matched/final/`。公共输入 SHA256：

| cells | SHA256 |
|---:|---|
| 1 | `f19dc3f19e29089d570f46b1a7f913728caf1a07aa737d4297ce0cf8be891769` |
| 45 | `ee7251a8e602f29918d3cb1a86f92cfa3e7b229df549f832118317b3794a538d` |
| 90 | `0ce1be260b86f73bd677f7a943cc8389950d7e43d188fed833ac8b36c44df843` |

九份 Nsight报告及九份SQLite已归档为 `dhfr-matched-raw-traces.tar.gz`，SHA256 `dcf0d054c2a6b1fb59b6af20b36e59d1821ee2e69df23ad361187b37f542c257`，本机副本在工作区 `artifacts/`。CUDA 最终源文件 SHA256 `bab815a240ab17683c2a9ea15ddfb8809ce6bab2f4f0075239b8150e75a793bf`。39项 Python 回归通过；独立双精度公式小例（非性能输入）NRMSE约3.17e-7，compute-sanitizer memcheck 0 errors。
