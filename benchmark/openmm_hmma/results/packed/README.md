# 候选压缩与任务重分配：实测结果

2026-12-03，H100，OpenMM8.4、CUDA/NVRTC12.8。完整精度、计数、性能及离线证据审计已完成。压缩能将计算批次的有效lane比例提高到约96%，但所有实现仍未超过原生性能，默认关闭。SSH中断后已恢复并取回结果。

## 数据流与范围

HMMA保守筛选 → 去padding → 行计数和prefix-sum → 每warp shared ushort队列 → 每批32对重新分配给lane → shuffle原始A/B坐标和参数 → 原生精确cutoff、库仑＋LJ → tile力归约 → 原生全局fixed64写回。

仅覆盖singlePeriodicCopy普通邻居tile；其余路径保留原生流程。这是tile内重分配，没有全局跨warp队列。队列容量1024对，覆盖整个32×32 tile，不存在静默溢出。

## 计算批次确实减少

| 指标 | 1,060,110 原子 | 2,120,220 原子 |
|---|---:|---:|
| 有效候选pair，前→后 | 362,761,146 → 130,834,219 | 718,956,048 → 263,660,631 |
| 原生warp步骤数 | 11,836,736 | 23,464,160 |
| 仅HMMA掩码，实际步骤数 | 11,792,711 | 23,370,415 |
| 压缩后实际计算批次数 | **4,267,983** | **8,595,719** |
| 压缩批次的有效lane比例 | **95.7963%** | **95.8546%** |
| 精确cutoff内pair，前后不变 | 127,679,376 | 257,350,664 |
| 假阴性 | 0 | 0 |

pair已去padding，表示候选计算次数，不是全局去重的无序物理pair。普通tile均100%进入预过滤，这不代表整个kernel100%工作被覆盖。每模式3次计数稳定，压缩与HMMA的有效候选和近邻数一致。任务已重排，因此批次数减少不能称作原始循环步骤整步为空。

## 实际GPU body耗时

各组在同插件、同GPU上与off配对，单位ms。基础版和owner版为3轮独立进程、各30次，取轮中位数的中位数；其余为1轮30次pilot。

| 实现 | 106万：off → 实验 | 212万：off → 实验 | 轮数 |
|---|---:|---:|---:|
| 基础压缩，A/B shared原子归约 | 2.249963 → 5.621884 | 5.619849 → 10.939431 | 3 |
| A分段归约，仍写shared（v1） | **2.239950 → 2.436188** | **5.641833 → 5.844533** | 1 |
| A owner寄存器累加 | 2.253845 → 2.967330 | 5.617081 → 6.110313 | 3 |
| A owner + B subgroup合并 | 2.252093 → 3.937038 | 5.631935 → 7.945819 | 1 |

最好观察到的v1仍慢约8.8%／3.6%，未宣称加速。历史v1源码保存在 `shared-reduce-v1.patch`，可由统一builder选择，避免当前owner变体覆盖该实现。

CachePreferShared对基础版无明显改善：2.264973→5.576220、5.639260→10.901010。owner版block128为2.317096→2.877210、5.789940→5.958996，仍慢于配对off。这两组也仅单轮；block128在GPU4，其余在GPU7，不能跨组混合样本排序。

所有计时关闭诊断计数，取Nsight Systems中实际computeNonbonded body，包含原生其他路径，不含host Nx3拷贝和PME reciprocal。检查了capture前／期间轮询／capture后的外部进程；不能排除短于轮询周期的活动。所有JSON与实际SQLite、输入／插件／GPU身份和调用覆盖已审计一致，见 `audited-aggregates.json`、`audit-final.log`。

## 新增成本的证据

基础版56 registers/thread、25,600 B shared/block；owner版68 registers/thread、22,528 B；B合并版78 registers/thread、22,528 B；block256。原生56 registers/thread、1024 B shared/block。

基础压缩版DHFR45的单launch NCU诊断（17 passes，不锁时钟，不用于计时排名）：SM吞吐44.18%，DRAM吞吐5.42%，L1/TEX吞吐75.92%；achieved occupancy44.80%、theoretical50%，shared配置233.47 KB。不能简单归因为HBM打满或shared carveout不足。

short-scoreboard等待约占指令间隔49.0%，与片上内存／特殊运算依赖有关。全kernel平均active threads18.37、not-predicated-off17.91，低于仅计算批次的约30.6个有效lane：筛选、队列整理、归约等阶段仍有大量低利用率工作。A分段归约的大幅改善支持shared力归约是重要新增成本，但未证明全部差距只由shared atomic或bank冲突造成。owner／B合并又增加shuffle、控制及寄存器成本。

## 精度和复现

所有变体验证初始／平移／扰动／恢复坐标，以及force-only、energy-only、combined请求。归约顺序改变，不要求bitwise：要求有限float64 Nx3、NRMSE≤1e-6、max_scaled≤2e-3、能量相对差≤1e-5。实际力NRMSE约1e-7、能量差约1e-15，原始数组重新审计通过。

当前generator提供compact（基础）、compact-reduce（owner）、compact-group（B合并）。历史v1重现：

```bash
export PYTHONPATH=$PWD/benchmark
python -m openmm_hmma.build --work /path/to/new-build \
  --kernel-patch benchmark/openmm_hmma/shared-reduce-v1.patch
python -m openmm_hmma.packed_validate --data-root ... --plugin .../plugins/libOpenMMCUDA.so \
  --output ... --modes off compact-reduce
python -m openmm_hmma.profile --data-root ... --plugin .../plugins/libOpenMMCUDA.so \
  --output ... --modes off compact-reduce --rounds 3
```

`audit_packed.py`可重新审计保存的SQLite、JSONL、Nx3数组。77项完整回归通过；独立审查覆盖队列、owner映射及subgroup collective合法性。历史v1补丁已在干净上游源码上应用，并逐字节比对实际被测CUDA/C++源码（`patch-verify.log`）。仓库外证据包括各版源码／插件／Nsight／NCU和最终group变体原始力数组，见 `evidence.json`。

后续更值得验证的是摊薄每步打包成本（结合邻居表重建周期）及保持参数复用、减少B端scatter归约的布局。复用候选必须使用skin及位移失效条件，不能跨坐标更新直接缓存当前精确cutoff掩码。这些尚未实现，不计入当前收益。
