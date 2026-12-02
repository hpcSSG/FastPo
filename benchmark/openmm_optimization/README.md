# OpenMM短程库仑＋LJ优化实验

本目录交付官方OpenMM8.4.0源码补丁、同输入完整短程接口测试、性能原始样本和正确性证据。结论见 [REPORT.md](REPORT.md)。默认行为不变；实验配置必须显式启用。

## 改动

- `openmm.patch`：控制force CTA/SM、block size、每kernel cache preference和原有large-neighbor-block策略。最优实测配置为512线程＋优先L1请求；不修改势函数、cutoff、排除项、物理例外或输出维度。
- `target_accum.patch`：独立实验，连续邻居tile共享目标原子时，将每tile已转换的fixed64力在寄存器中合并后写回。每tile转换不变；不是把多个tile浮点求和后再舍入。该实验未观察到额外收益，默认关闭。
- `case.py`：使用已有NativeDirect/CupoDirect，返回原始顺序N×3 float64，校验力、能量、同时请求力能量，以及平移/微扰/恢复位置。
- `sweep.py`/`summarize.py`：有界配置实验，核对实际launch及同构建/输入；只有完成标记的数据参与排名。
- `campaign.py`/`retry.py`：原版wheel、同构建默认、调优版和cuPo连续比较；外部GPU进程出现后拒绝采集，严格匹配输入/GPU/库指纹后才复用已完成步骤。
- `reservation.py`：只保留自身空闲上下文和1MiB分配，不启动计算kernel、不设置独占模式、不停止任何外部任务。它只向协作式调度器表明使用意图，并不能强制其他程序避让。
- `validate.py`：明确不计性能的正确性检查。
- `ncu.py`：优化前后原子/归约访存、DRAM/L2流量和SM/存储利用率诊断；重放数据不用于端到端性能排名。

## 隔离构建

需要与实验一致的OpenMM8.4.0（revision `47684368dbbe4185d068be77d32a962059cfc37c`）环境、CMake/G++和CUDA Toolkit。以下从benchmark目录执行，只写入新工作目录，不安装或替换现有环境库：

```bash
python -m openmm_optimization.build --work /path/to/new-empty-workdir --cuda /usr/local/cuda-12.8 --with-accum
```

实际构建使用G++11.4、CMake3.22.1、CUDA12.8/NVRTC12.8；已安装CUDA后端使用NVRTC13.4。因此优化收益以**同一个新构建、仅切换运行配置**为主要比较，不能把更换工具链的差异全部算为优化。

```bash
export OPENMM_PLUGIN_DIR=/path/to/new-empty-workdir/plugins
export FASTPO_FORCE_BLOCK_SIZE=512
export FASTPO_FORCE_CACHE_CONFIG=l1
# FASTPO_FORCE_ACCUMULATE_TARGET保持未设置或0
```

本机另有用户态CUDA兼容驱动。新插件若加载系统用户态驱动会崩溃，需让测试进程使用与原环境相同的 `libcuda.so.1`。运行器的 `--driver` 参数只改变自身/目标进程加载路径，不修改系统驱动。Nsight Compute工具本身不能全局预加载此兼容库；`ncu.py`仅在目标进程中设置它，并保留剖析器注入环境。

## 重现比较

准备相同DHFR二进制输入，沿用 [dhfr_matched](../dhfr_matched/README.md)：

```bash
python -m openmm_optimization.sweep --experiment accum \
  --data-root /path/to/final --output /path/to/sweep \
  --plugin /path/to/work/plugins/libOpenMMCUDA.so \
  --driver /path/to/compat/libcuda.so.1 --gpu 2 --nsys /path/to/nsys
python -m openmm_optimization.summarize /path/to/sweep

python -m openmm_optimization.campaign \
  --data-root /path/to/final --output /path/to/final-comparison \
  --plugin /path/to/work/plugins/libOpenMMCUDA.so \
  --driver /path/to/compat/libcuda.so.1 --gpu 2 --nsys /path/to/nsys
python -m openmm_optimization.final_summary /path/to/final-comparison --data-root /path/to/final
```

私有glibc启动器环境可通过 `--python /path/to/python-cupo` 指定目标Python。GPU参数是本机nvidia-smi序号，运行前应核对CUDA可见序号的UUID对应关系。进程前后检查不能证明期间没有短暂外部任务；本实验未锁定时钟或隔离主机CPU。

补丁独立验证：`python -m openmm_optimization.verify_patch --source-root /path/to/official-checkout --patched-root /path/to/patched-checkout`。源代码对应关系、预处理不变性和模64位算术模型均不替代GPU数值测试。

实验开关与真实grid上限见 [PATCH_NOTES.md](PATCH_NOTES.md)，力聚合边界见 [ACCUM_NOTES.md](ACCUM_NOTES.md)。目前只验证H100、mixed精度、DHFR的106万/212万原子，不声称对其他体系、精度、移动轨迹或完整NPT都能提速。
