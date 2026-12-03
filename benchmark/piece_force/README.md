# 完整原生 piece_list_force 复现

后续已基于cuPo SASS优化候选消费，当前默认worker为stream1：106万／212万原子分别为1.328412／2.668093 ms，完整力仍与cuPo相同，约比原自实现快2倍。详见 [汇编数据流与最新实测](WORKER_SASS.md)。下表保留上一阶段baseline（cursor2）结果。

在 `cupo_repro` 的预筛选基础上，接通了完整的独立 CUDA force kernel。直接接收原始 cuPo 的九个参数，读取真实 cell-list 输出，不依赖上一轮捕获的shared快照，也不包含厂商设备指令体。

```text
native cell ranges + sorted positions/parameters
  → 周期镜像平移、源/平面候选装载
  → 源特征编码、目标量化、HMMA预筛选
  → 有效性、参数分类、所有权mask
  → 两端压缩队列、前缀与候选对数均衡分配
  → 真实cutoff、Ewald短程库仑＋LJ
  → 双端shared32累加、native global32梯度写回
```

以上步骤在一个512线程kernel中融合。公共cell-list构建、prepare、finish及物理例外修正仍调用原库；这些公共步骤保留在完整力输出验证中，**不计入下面的单kernel耗时**。

## 验证与性能

| DHFR 原子数 | cuPo完整piece | 自实现完整piece | 自实现/cuPo耗时 | 不同力分量数 |
|---|---:|---:|---:|---:|
| 1,060,110 | 1.047701 ms | 2.679380 ms | 2.557× | 0 |
| 2,120,220 | 2.091562 ms | 5.312890 ms | 2.540× | 0 |

自实现已完成正确性闭合，**性能仍慢于cuPo，尚未追平**。这里比较的是安装库实际执行的完整kernel，不是上轮提取预筛选代码的重放计时，不能与上轮0.4/0.8ms表混用。

每个规模、每个实现各3次独立Nsight Systems采集，每次30次force调用。统计为每轮kernel时长中位数的中位数。双方同一H100 80GB、同一输入、同一grid/block、同一原始参数ABI。仅接受准确命中 `ca_piece_352_force`、实际kernel调用数等于30且通过完整N×3输出验证的记录。拒绝自动调优到其他变体的运行。

对测量区间执行GPU进程检查；初始化与正确性检查可以共享GPU，计时区间必须通过前/中/后采样检查。早期已接受记录采用更严格的全进程检查，亦保留。采样不能排除短于检查间隔的活动；时钟未锁定。

两种规模全部force分量与原始cuPo**数值相同**，NRMSE=0；与OpenMM direct参考的NRMSE分别为5.783e-6、7.529e-6，与原始cuPo一致。

| 阶段计数 | 1,060,110 原子 | 2,120,220 原子 |
|---|---:|---:|
| 原始几何保留 | 208,222,247 | 414,338,529 |
| 最终入队 | 162,553,592 | 325,103,944 |
| 严格cutoff通过 | 161,873,179 | 323,746,511 |
| 非空压缩记录 | 16,547,720 | 33,014,645 |
| 单CTA最大记录数 | 1,641 | 1,580 |

计数与此前实测cuPo一致。正常运行没有触发容量回退；另将 `FASTPO_QUEUE_LIMIT=1`，强制所有13600/27880个CTA走独立直接消费回退，两种规模仍全部force分量相同。此为功能验证，不列入性能表。

## 实现要点

- 原始ABI：`stride, box, float4 positions, float2 parameters, Split{cutoff,alpha}, uint cellRanges, uint force, bool halfSplit, int flags`。位置与参数是原生cell排序数据；force采用三个分量平面，跨度直接使用传入stride。
- 原生参数已包含库的缩放约定；数学核使用 `a.w*b.w` 电荷乘积、`sa.x*sb.x` LJ乘积和 `sa.y+sb.y` size，不重复乘物理单位转换系数。
- 真实距离按 `fma(dx,dx,fma(dy,dy,dz*dz))`，严格 `r²<cutoff²`；使用与原路径一致的FP32倒平方根、指数和erfc近似。
- 每对分量按原生梯度符号缩放2^21并RN-even转换为int32。shared/global均使用uint32模加，避免C++有符号溢出。该原生缓冲与finish后的2^-32、N×3 float64接口不同。
- 零LJ与LJ任务分别压缩到2048记录队列的两端；按候选对数分配线程，不按记录数分配。每类仅做一次初始前缀查找，再顺序消费；目标坐标/参数保存在寄存器中，初始mask rank用固定深度popcount选择。
- 每512目标批次统一做容量判断后才写队列，避免溢出导致两端写冲突。容量不足时重新计算mask直接消费，不读取部分队列。
- 调试计数可关闭；不支持的状态错误计数始终保留，不能因关闭调试而漏报。

资源：双方block=512、grid=13600/27880、register/thread=64、dynamic shared=48640B。原始static shared=240B，自实现288B。已经尝试目标缓存、连续消费与类别专用循环；剩余性能差距需继续做完整力计算路径的指令/访存剖析，不能把预筛选加速直接套到整核。

## 当前支持范围

对应cuPo 0.3.5、正交盒、CaEwald、force-only的piece_352配置。source最多352、有效plane最多384；source/plane一般路径超限、general请求标志或每轴cell数小于3会设置错误标志，由测试接口拒绝。没有实现Prolate、能量或virial。目标第二个512批次已实现，但本次真实输入未超过512目标；不将其称为已实际GPU覆盖。

## 文件与运行

- `staging.cuh`：原生cell元数据解释、周期装载、特征和分类mask。
- `pair_math.cuh`：Ewald/LJ、定点与双端符号。
- `kernel.cu`：融合调度、队列、回退、写回；默认 `FASTPO_QUEUE_CURSOR=2`，保留0/1作为实验消费策略。
- `prepare.py`：将独立PTX入口绑定到精确原生符号，保留原九参数ABI。
- `intercept.cpp`：仅替换目标启动，安装库保持原样。
- `case.py`：完整输出和阶段计数校验。
- `profile_case.py` / `run_profiles.py` / `trace.py` / `summarize.py`：测量区间、负载检查、实际GPU时间、指纹及统计。

在 `benchmark/` 下编译：

```bash
nvcc -O3 -std=c++17 --ptx -arch=compute_90 --ftz=true --fmad=false \
  --maxrregcount=64 piece_force/kernel.cu -o /tmp/piece-raw.ptx
python -m piece_force.prepare /tmp/piece-raw.ptx /tmp/piece.ptx
g++ -O2 -std=c++17 -shared -fPIC -I/usr/local/cuda-12.8/include \
  piece_force/intercept.cpp -o /tmp/piece.so -ldl
```

使用装有cuPo的Python及兼容driver/runtime：

```bash
CUPO_COUNT_PTX=/tmp/piece.ptx CUPO_COUNT_CUDART=/path/libcudart.so.13 \
LD_PRELOAD=/tmp/piece.so:/path/compat/libcuda.so.1 CUDA_VISIBLE_DEVICES=GPU-uuid \
python -m piece_force.case /data/dhfr-45.bin --hook /tmp/piece.so --output /tmp/check.json

CUPO_COUNT_CUDART=/path/libcudart.so.13 python -m piece_force.run_profiles \
  --root /tmp/piece-results --data-root /data --hook /tmp/piece.so --ptx /tmp/piece.ptx \
  --driver /path/compat/libcuda.so.1 --gpu 7 --nsys /path/nsys --rounds 3 --calls 30
python -m piece_force.summarize /tmp/piece-results --output /tmp/summary.json
```

重现本次实验需相同cuPo库和DHFR fixture，哈希保存在 `results/`。本次使用nvcc12.8.93、PTX8.7、CUDA13.4 compatibility driver及原有私有glibc/Python环境。完整SQLite、Nsight报告、生成模块及构建指纹保存在原始证据归档中，Git保存可复算的原始时间样本和验证清单。

63项CPU回归通过，日志见 `results/unit-tests.log`。独立审查发现并修复了PID文件发布竞态及异常子进程清理问题；未发现阻塞kernel正确性的问题。

本机原始证据归档位于仓库外 `artifacts/piece-force-evidence-v2.tar.gz`，SHA256：
`b8562bc926fe85b0cb9039f5207ac70a2e73869b61603a0d8508c3de0797c470`。
