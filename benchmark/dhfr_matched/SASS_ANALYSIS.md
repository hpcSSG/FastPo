# cuPo piece_list_force SASS分析

后续 [HMMA数据流闭合追踪](../hmma_trace/REPORT.md) 已恢复整数范数偏置、定向half舍入、K8门控与符号位mask，独立GPU验证通过；同时确认176处静态HMMA分属两套88处代码区，不能据此推断一次64×352矩阵。下文保留初次静态分析的证据范围。

2026-12-03，只读分析此前H100/2,120,220原子DHFR标准Ewald测试所用库及NCU报告，没有新增GPU性能测量。

## 身份与提取

库cuPotential0.3.5，SHA256 `471726f73edf597face70d314ad4d702a4d2de004110abe7ba9c89dfd282dd3e`。
精确符号：

```text
_ZN18ca_piece_352_force16piece_list_forceI7CaEwald6DsGeomIN4cupo12OrthoLatticeEELi0ELi64EEEviPKfPK6float4PKN13CaPieceTraitsIT_E6SourceENSC_5SplitEPKjPNSD_5ForceEbi
```

现有NCU报告 `dhfr-matched/final/ncu-pair/cupo-pme.ncu-rep` 明确标注CC9.0、grid42159/block512。NCU2025.1.1导出source/SASS，与CUDA12.8 cuobjdump对sm_90、精确mangled symbol的独立反汇编，均得到7840条指令位置，opcode序列完全相同。不是对其他模板或其他架构的猜测。

```bash
ncu --import cupo-pme.ncu-rep --page source --print-source sass
cuobjdump --dump-sass --gpu-architecture sm_90 --function "$symbol" libcupo.so.0.3
```

函数名必须传精确符号；只传piece_list_force不匹配。库含多个cubin，其他cubin的“function not found”警告不代表目标提取失败，应检查实际Function与指令数量。

## 最重要的新证据：Tensor Core用于候选筛选

函数包含176个 `HMMA.1688.F32` 静态指令位置，以及FP32→FP16打包。可见流程是：

1. shared中读取float4坐标，平移/缩放；可见路径将三个分量截限到0..4095，转整数、减2048，再打包为FP16；同时构造平方和相关量。
2. SHFL重新分配寄存器片段，shared读取另一侧打包数据，执行成批HMMA。
3. HMMA输出紧接移位、拼位、SHFL、PRMT、LOP3；形成掩码，随后POPC和前缀和样式SHFL参与压缩工作记录。
4. 记录写入shared，例如基址偏移0x7e00、8字节步长；后续读取记录，用POPC/BREV/FLO等枚举位，再回到float4坐标计算真实距离。

代表指令（相对PC，省略机器码）：

```text
/*30b0*/ F2FP.F16.F32.PACK_AB R6, R6, R3
/*34e0*/ HMMA.1688.F32 R12, R32.reuse, R7, R8
/*3510*/ HMMA.1688.F32 R16, R32, R3, R8
/*3520*/ SHF.L.W.U32.HI R13, R13, 0x1, RZ
```

这些数据流强烈支持“Tensor Core几何预筛选→位掩码/候选记录→常规CUDA核内精算”。常见可行模型是用点积构造距离界，但此处还没有完整还原HMMA矩阵各元素的含义、保守误差界及掩码编码，不能断言就是某个固定距离公式，也不能宣称全部LJ/Ewald力都在Tensor Core上计算。176是静态指令位置数，不是每个pair、CTA或一次launch的动态执行次数；旧报告没有本次所需逐PC动态计数。

## 精算仍使用FP32、SFU与融合多项式

在可见力路径，重新从shared读取FP32坐标，做三维差、平方和和cutoff比较，之后才计算力：

- `MUFU.RSQ`：倒平方根，构造1/r及其幂。
- `MUFU.EX2`与系数-1.442695：通过2次幂实现指数因子。
- `MUFU.RCP`与FFMA链：可见0.3275911、1.0614054、-1.4531521、1.4214138、-0.2844967、0.2548296等erf/erfc近似系数。
- LJ路径用乘法链构造幂，出现 `12*s-6` 形态，再与Ewald径向项用FFMA组合；没有通用pow/erfc调用。

指令使用FTZ标记；不能把这种快数学路径解释为与OpenMM逐位等价。此前完整输出验证的NRMSE仍是有效的跨实现精度证据。

## 两级整数力累加，而非每个pair直接写global fixed64

可见融合力路径在相对PC0x1c290附近，将径向系数乘2097152（2^21），再乘dx/dy/dz并 `F2I.FTZ.NTZ` 转整数。随后：

```text
/*1c310*/ ATOMS.ADD RZ, [R27], R26
/*1c330*/ ATOMS.ADD RZ, [R27+0xb80], R11
/*1c340*/ ATOMS.ADD RZ, [R27+0x1700], R8
/*1c350*/ IMAD.IADD R21, R21, 0x1, -R8
```

三分量按0xb80字节间隔写shared整数累加区。相反符号的整数还累加到寄存器，随后也写shared；至少这些路径明确更新双端贡献，不能继续笼统说完全不知道是否利用作用反作用。

CTA同步后读取shared，按4字节元素步长向global执行：

```text
/*16b90*/ REDG.E.ADD.STRONG.GPU desc[UR12][R6.64], R19
```

这是可见的32位整数无返回值原子加/归约路径；`R6.64`表示64位地址，不表示被累加数据是64位。该kernel内没有普通STG写回，最终设备fixed64[3,N]输出仍由后面的finish/unsort阶段产生。仅凭这段代码不能推导所有路径的定点尺度、溢出界、内部Force结构完整布局或最终尺度转换细节。

这比此前“shared暂存+归约”的推测具体得多：已确认shared整数原子累加与较后global归约分离，可能减少外部力更新流量；不能仅由静态位置数量给出减少倍数。

## shared布局的容量线索（推断）

以下相对偏移在读写中出现；以连续工作区解释时，与48640B动态shared完全相容，但缓冲别名和各侧语义仍需验证。

| 偏移区间 | 字节数 | 与指令吻合的候选用途 |
|---|---:|---|
| 0..0x2e00 | 11776 | 736个16B坐标/粒子槽 |
| 0x2e00..0x4500 | 5888 | 736个8B参数/Source槽 |
| 0x4500..0x5080 | 2944 | 736个4B索引/元数据槽 |
| 0x5080..0x7300 | 8832 | 三组736个int32力累加槽，步长0xb80 |
| 0x7300..0x7e00 | 2816 | 352个8B打包项，HMMA片段来源之一 |
| 0x7e00..0xbe00 | 16384 | 最多2048个8B候选记录的工作区模型 |

0xbe00=48640；736=2×352+32，且函数命名352、循环中有0x160=352，支持分批/双侧暂存带padding的候选模型。不能据此认定352就是目标piece原子数、64就是每CTA目标数。此前“64目标×8线程”只能保留为未证实假设；实际存在HMMA warp fragment映射、候选压缩和随后不同的精算任务分配。

## 静态指令统计与未观察到的机制

| 指令组 | 静态位置数 |
|---|---:|
| HMMA.1688.F32 | 176 |
| SHFL.UP / SHFL.IDX | 86 / 89 |
| LDS / STS，含64/128位变体 | 374 / 111 |
| ATOMS.ADD / global REDG.ADD | 91 / 57 |
| MUFU.RSQ / EX2 / RCP | 11 / 10 / 24 |
| LDG，含64/128位变体 | 17 |
| LDL，含LU / STL | 20 / 7 |
| BAR.SYNC.DEFER_BLOCKING | 10 |

有local load/store和CALL，不能据此将全部local操作认定为寄存器spill或性能瓶颈。未观察到LDGSTS/cp.async、TMA、WGMMA/HGMMA、LDSM或传统FP64力算术；可见的是普通global读取→寄存器→shared，以及寄存器fragment HMMA。没有这些指令不等于库内其他kernel或其他架构也没有。

SASS不能单独量化哪条路径在当前输入最热、Tensor Core贡献多少时间，或证明它是cuPo领先的唯一原因。已有低DRAM流量与这种片上筛选/累加组织相符，因果分解仍需动态指令计数和受控复现。

## 原始证据

本机工作区artifacts保存 `cupo-piece-source.txt`（NCU导出）与 `cupo-piece-sm90.sass`（带机器码反汇编）；测试机保存于 `/public-data/malixian/npt-benchmark/cupo-sass/`。身份、文件SHA及静态计数见 [sass-static.json](sass-static.json)。不将完整厂商反汇编嵌入开源源码补丁。

指令名称参考 [NVIDIA CUDA Binary Utilities指令参考](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#instruction-set-reference)；本报告关于算法用途的判断来自上述实际数据流，而不是单独由指令名称推断。
