# 独立几何筛选：OpenMM式warp与cuPo启发的HMMA

仅比较距离/cutoff筛选，不计算库仑、LJ、力、能量或积分。[结果报告](REPORT.md)。

## 文件

| 文件 | 用途 |
|---|---|
| `prepare.py` | 从相同真实DHFR坐标生成公共周期cell/piece候选，输入格式和SHA记录 |
| `screen.cu` | 独立CUDA事件计时、OpenMM式warp32×32、shared-FP32和HMMA变体、完整掩码验证 |
| `tensor.cuh` | 原创m16n8k8片段映射、保守几何掩码 |
| `run.py` | 两种大规模、同卡三次进程重复、资源检查与完成标记 |
| `summary.py` | 校验输入/构建/输出契约，汇总各次中位数 |
| `validate.py` | cutoff/PBC/尺度/空满队列GPU边界验证，结果不参与性能排名 |

## 契约与并行

公共输入包含float32 `xyz[N,4]`、int32 `targets[M,64]`、邻居CSR索引与offset、周期盒和cutoff。每个周期cell按最多64目标拆piece，候选为周围27个去重cell的所有原子。真实cell宽度为box/floor(box/cutoff)，不小于cutoff，确保覆盖跨周期有效对。

精确输出是同一个uint32向量，按piece/目标行/32邻居组组织；每个位表示原FP32最小镜像距离平方是否严格小于cutoff²。包括有向/self几何对，不执行排除表。公共输入不等于cuPo私有piece list或OpenMM原生优化邻居表；OpenMM baseline是提取几何谓词与warp32×32遍历的独立实现，非安装库中另一个可直接调用的筛选kernel。

cuPo启发版本匹配已观测的512线程CTA、约47.5KiB动态shared、warp HMMA、位掩码和压缩机制。64目标、352邻居批是复现选择/反汇编线索，尚非已证实的cuPo张量维度；不能宣称逐线程私有调度完全一致。`piece-hmma-pair-workers`还实现前缀计数、按pair rank二分定位记录及POPC选位。shared预打包版采用增广向量：

```text
A=[x,y,z,normA,1,0,0,0]
B=[-2x,-2y,-2z,1,normB,0,0,0]
HMMA(A,B) = 近似距离平方
```

归一化坐标每分量≤4、box各轴≥16×cutoff、绝对坐标/anchor≤1024×cutoff时使用保守筛选，否则保留全部候选交给原FP32谓词。半精度点积误差≤.093773，增广norm误差≤.03125，加保守FP32/PBC归一化预算后仍<.152；只在估计距离平方>1.25时剔除。精确版本随后重新检查原FP32距离，因此最终mask必须逐字一致。cutoff支持[1e-6,1e6]nm。

`scalar-prescreen-only` / `hmma-prescreen-only`只输出保守候选mask，允许多保留；汇总明确区分这种契约，不把它们冒充精确筛选加速。

## 构建与运行

在benchmark目录执行，CUDA12.8、H100/SM90、Python3.12/NumPy；GPU运行器使用已有benchmark资源检查模块。

```bash
nvcc -arch=sm_90 -O3 --use_fast_math -Xptxas=-v screening/screen.cu -o /path/to/screen
python -m screening.prepare --input /path/to/dhfr-45.bin --output /path/to/data/dhfr-45-screen.bin
python -m screening.prepare --input /path/to/dhfr-90.bin --output /path/to/data/dhfr-90-screen.bin
python -m screening.run --binary /path/to/screen --data-root /path/to/data \
  --output /path/to/results --driver /path/to/compat/libcuda.so.1 --gpu 2
python -m screening.summary /path/to/results
python -m screening.validate --binary /path/to/screen --output /path/to/validation \
  --driver /path/to/compat/libcuda.so.1 --gpu 2
python -m unittest discover -s tests -v
```

原DHFR fixture生成和指纹说明见 [dhfr_matched](../dhfr_matched/README.md)。run默认每方法30次预热、100次CUDA事件计时、三次独立进程重复。事件窗口只含kernel，不含输入上传、主机下载、输出比对、分配；输出mask构造及写回属于kernel。前后进程检查不代表强制独占，未锁时钟。

几何/warp遍历依据 [OpenMM8.4 nonbonded.cu](https://github.com/openmm/openmm/blob/8.4.0/platforms/cuda/src/kernels/nonbonded.cu)；HMMA片段依据 [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-1688)。厂商SASS线索见 [此前分析](../dhfr_matched/SASS_ANALYSIS.md)，未嵌入厂商实现。
