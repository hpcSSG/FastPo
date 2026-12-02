# 真实 DHFR 同输入短程成对力比较

最新[并行方式与实际访存分析](PARALLEL_ANALYSIS.md)包含相同PME输入下OpenMM/cuPo各3次NCU样本，区分已测事实与线程映射假设。

[严格完整短程比较](STRICT_REPORT.md)统一为相同输入到原始顺序N×3 float64力输出，包含排除/例外修正、输出恢复及下载；使用原生OpenMM direct group和cuPo标准Ewald C API，分别记录无剖析接口耗时和独立GPU kernel统计。

入口按职责拆分：`export_fixture.py` 导出公共输入与 OpenMM direct-space 力；`fixture.py` 定义二进制协议；`vendor_bench.py` 提供 OpenMM、cuPo PME、cuPo Prolate 的统一调用入口；`capture.py` 顺序采集 Nsight Systems；`summarize.py` 校验输入指纹、调用次数并统计 kernel；`dhfr_pair.cu` 实现 CUDA 直接空间力。CUDA 编译及数值细节见 `CUDA_README.md`。测量结果见 `REPORT.md`。

从 `benchmark/` 运行，准备好的 DHFR 输入沿用原 benchmark 的 `data-prepared/dhfr/input.pdb.gz`：

```bash
CUDA_VISIBLE_DEVICES=3 python -m dhfr_matched.export_fixture --data data-prepared --cells 45 --output /results/dhfr-45.bin
CUDA_VISIBLE_DEVICES=3 python -m dhfr_matched.vendor_bench /results/dhfr-45.bin --engine cupo-pme --output /results/cupo-pme-45.json
```

`--engine` 接受 `openmm`、`cupo-pme`、`cupo-prolate`。导出 cells=1、45、90 后，可统一采集并归约：

```bash
python -m dhfr_matched.capture --root /results --gpu 3 --python /path/to/python --nsys /path/to/nsys
python -m dhfr_matched.summarize /results
```

所有输入固定不积分，保持蛋白、溶剂与力场拓扑，按周期盒复制扩大原子数。导出前共同量化坐标、电荷、sigma/epsilon、例外项参数、cutoff 与正交周期盒为 float32，避免三个实现使用不同输入。OpenMM 默认混合精度、CUDA 自定义核 float32。PME alpha/mesh 由相同 cutoff 和 5e-4 容差派生；CUDA 使用 alpha 的 float32 表示。粒子参数原样传递并使用 Lorentz–Berthelot 混合，包含 1–2/1–3 排除与物理 1–4 例外。

cuPo 默认 Prolate 与 native PME 的直接空间拆分公式不同，因此严格公式对照使用显式 `cupo-pme`。cuPo 没有单独导出 direct force group 的接口，采用完整非键力对 OpenMM 完整非键力验证，再从 trace 提取 `piece_list_force<CaEwald>`。主核的融合范围和排除项处理不同，主核时间不能称为完整阶段等价时间。完整 CUDA direct 力独立对 OpenMM direct group 验证。

采集前预热10次，统计60次 `getForces`；启用 CUDA Graph 节点追踪并验证主核调用数确实为60。API wall time 包含力下载和主机开销，不能和 CUDA-event 主核时间混用。多个流的 kernel duration 总和也不等于 GPU elapsed latency。邻居构建单独统计，固定快照的稳态结果不代表每步运动、重排和重建的 NPT 吞吐。

二进制布局为 little-endian：32字节 `<III5f`（magic 0x44484652、N、例外数、cutoff、alpha、Lx/Ly/Lz）；N条 `<6f`（xyz/q/sigma/epsilon）；例外数条 `<ii3f`（i/j/qprod/sigma/epsilon）；N条 `<3d` OpenMM direct 参考力。原始坐标保留未包裹形式；普通成对力及倒空间排除修正使用 minimum image，物理例外按照共同配置使用非周期原始距离。

原始二进制、NumPy 力数组、SQLite 和 Nsight 报告保留在测试机器，仓库保留原始计时样本、输入 SHA256、归约结果和复现代码。合成小输入只用于独立公式及 memcheck 验证，不列入实际 DHFR 性能表。
