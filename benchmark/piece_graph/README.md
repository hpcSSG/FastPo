# cuPO PME 单节点对照

这里的 L2 是 OpenMM 混合精度下的完整非键力请求。所有路径使用 cuPotential 0.3.5 的 PME 模式，截断半径 0.9 nm、Ewald 容差 5e-4、Amber14 与 TIP3P。只测试静态坐标，不含积分、温压控制和完整 MD 步进。

## 同图切换

每个体系用一个进程、一个 OpenMM Context。等待 cuPO 完成内部调优后，node.cpp 记录第一个包含正交 CaEwald 力节点的正式非键力图。在每个计时块之前调用 cuGraphExecKernelNodeSetParams，只设置该节点使用的函数及动态共享内存。原图、图实例、连边、网格、线程数、全部输入输出指针、长程 PME、邻居列表、例外对、回写和其余节点都保留。测试结束切回原生函数复核力。该方法仅在独立测试进程内生效。

| 路径 | 内容 |
| --- | --- |
| cupo | 执行原始图中的 piece_list_force |
| lib | 静态编译 FastPo 通用 piece_force，队列容量 2048 |
| lib_opt | 静态编译，要求每个 SM 的寄存器能容纳两个 512 线程块，展开七个单元的读取，对 416 布局把队列扩为 2304 |
| jit | 通过 NVRTC 在原生九参数接口下生成候选，固化当前 cutoff、alpha、flags。复用 FastPo 共享内存布局、HMMA、队列、Worker 以及 JIT 的有理式 Ewald 计算，另保留标准 Ewald 候选 |

原有 OpenMM JIT 插件会重排 OHH、另建混合列表并分别发射 water_force 和 mixed_force。这次 JIT 使用新的单节点适配，直接处理 cuPO 排序后的粒子。在该接口内按照有无 LJ 处理相互作用，不假设粒子按水、蛋白或离子连续排列。当前实现面向 H100 单卡、352 或 416 布局、固定盒子与输入，未验证轨迹变化和其他力场。

## 计时和核查

- 初始化、编译和调参不计入稳态。每个 JIT 候选先检查力和能量，再用 5 轮每轮 100 次完整 F 请求的中位数选择，正式比较独立计时。
- 各实现轮换顺序。每次切换后预热 20 次，再计时 200 次，比较 12 轮每轮墙钟均值的中位数。每批末端回读一次力。F 只求力。split 是先运行未修改的 cuPO 仅能量图，再运行 F 图，三条替换路径与 cuPO 均用同一拆分。原生融合 F+E 调用 piece_list_energy，超出这次替换范围。
- CUPTI 在墙钟测试后启用。每种实现在 3 个各 100 次 F 请求的独立窗口中核对图 ID、目标节点 ID、其他 kernel 名称及节点调用次数，取各窗口目标 kernel 均值的中位数。多流重叠使算子时间不能直接加减还原墙钟时间。
- 力误差使用相对二范数，阈值 1e-4。能量差阈值为 0.1 kJ/mol 与参照绝对值的 1e-5 两者中的较大者。检查各候选的有效配对计数，核对所有计时块的力图重放次数。调试计数仅在单独的核查请求开启。

## 复现

在 FastPo 根目录下，使用 CUDA 12.8、CUPTI、OpenMM 8.4 和安装 cuPotential 0.3.5 的 Python 环境。提前设置 CUDA_VISIBLE_DEVICES 和 OPENMM_PREFIX。Python 默认使用 OPENMM_PREFIX 下的 bin/python-cupo，也可通过 PYTHON_CUPO 指定解释器。首次运行通过原生 OpenMM 生成约束后的参考帧，后续运行会核对输入摘要并复用已有文件。

```bash
export DATA="$PWD/benchmark/data-prepared" REFERENCE="$PWD/tmp/piece_graph_reference"
source benchmark/piece_graph/env.sh
for case in dhfr 1aki bace apoa1; do
    if [ ! -f "$REFERENCE/$case.npz" ]; then
        "$py" "$dir/run.py" "$case" --prepare
    fi
done
build
export OUT=round2
mkdir -p "$OUT"
for case in dhfr 1aki bace apoa1; do
    bench "$case" > "$OUT/$case.log" 2>&1
done
tar -czf "$OUT.tgz" "$OUT"/*.json "$OUT"/*.log "$OUT"/*events.csv
"$py" benchmark/piece_graph/summarize.py "$OUT.tgz"
```

输出 summary.csv 为分项和墙钟耗时，audit.csv 为数值和同图核查，candidates.csv 为调参记录，batches.csv 为逐轮时间。汇总脚本会重新读取归档中的 CUPTI 事件逐窗校验。
