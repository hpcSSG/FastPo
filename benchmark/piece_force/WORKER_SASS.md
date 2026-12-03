# 从 cuPo 汇编恢复的候选消费方式与优化

本轮只依据cuPo `piece_list_force` 的SASS/PTX数据流，沿用已恢复的cell预排序输入、源特征及HMMA mask。未改变单对力公式、精度、队列格式或原生9参数ABI。**当前默认worker为单路流式消费，完整kernel比原自实现约快2倍，仍比原始cuPo慢约28%。**

## 完整kernel三轮结果

同一H100 GPU4，UUID `GPU-e707ab0b-2342-526f-0993-e9e3af19dc14`。每实现3轮独立进程，每轮30次Nsight实际GPU body，取轮中位数的中位数：

| 原子数 | 原自实现baseline | 默认stream1 | 原始cuPo（stream1配对） | 自实现改善 |
|---:|---:|---:|---:|---:|
| 1,060,110 | 2.697933 ms | **1.328412 ms** | 1.039789 ms | **2.031×** |
| 2,120,220 | 5.315453 ms | **2.668093 ms** | 2.091357 ms | **1.992×** |

所有完整N×3力分量与安装库cuPo相同，NRMSE=0。候选、严格cutoff通过数和非空记录数不变。计时覆盖gather、源编码、HMMA、队列、精确距离／Ewald+LJ、shared/global梯度写回；不含上游cell排序、prepare/finish和物理例外处理。完整输出校验保留这些公共步骤。

三轮原始JSON和完成标记在 `results/worker-stream/confirm/`；汇总为 `confirm-summary.json`。诊断计数在计时前关闭，测量区间检查外部GPU进程；采样不能排除短于轮询间隔的活动，时钟未锁定。pilot使用GPU7，不能与GPU4样本合并当作同卡重复。

## 已确认的原生数据流

原始库为cuPotential0.3.5，库SHA256 `471726f73edf597face70d314ad4d702a4d2de004110abe7ba9c89dfd282dd3e`；匹配CaEwald、OrthoLattice、piece352 fast entry。PTX指纹和SASS指纹见 `results/worker-stream/source-proof.json`，下列PC为相对entry起点。

| SASS位置 | 确认行为 |
|---|---|
| 0x8df0、0x8f10–0x9130 | pair计数和record计数打包、两类warp前缀扫描 |
| 0x9190／0x9280、0x92c0–0x92f0 | 总容量预约，检查旧总量＋本warp请求是否超过容量 |
| 0x9300–0x9650 | 零LJ／含LJ分别预约，空类不做预约 |
| 0x9a70–0xa020 | 向shared0x7e00写8字节record，LJ端反向增长 |
| 0x2bd0、0xa080 | 整段producer前／后的CTA同步；producer内部仅warp同步 |
| 0x12b30–0x12ba0 | 每线程区间 `begin=(totalPairs*tid)>>9`，end用tid+1 |
| 0x13190–0x13520 | 首次record定位及mask rank选择 |
| 0x135e0–0x136a0 | target变化才flush整数A梯度并重载A坐标 |
| 0x13540、0x13b90、0x140c0 | 双路主循环、第二个pair及奇数尾项 |
| 0x139c0附近 | B端native shared uint32原子累加 |

因此，可恢复的高层流程为：

```text
cell排序坐标／参数 → piece共享装载 → HMMA几何mask
  → 参数／有效性／所有权过滤
  → {target10, chunk4, pairPrefix18, mask32} 两端record队列
  → 按pair数给512线程连续区间
  → 初始rank定位一次 → 保留剩余mask并流式消费
  → A在寄存器中累加整数梯度，B写shared整数梯度
  → CTA同步 → native global uint32 SoA写回
```

不是给每个pair写一个完整索引记录。一个8字节record包含同一target、同一32源chunk的整个位图；当前输入平均每record承载约9.8个候选。每对梯度先按原生2^21和RN规则转int32，再用uint32模加，允许改变任务分配而保持最终力逐位相同。

## 实现改动及消融

`worker_stream.cuh` 只在起点做前缀查找和rank选择，后续mask耗尽时直接读取下一record；保留target坐标／参数及整数A累加器。计时路径使用 `Count=false` 编译期专用版本，移除无效的候选通过数统计；诊断路径仍完整计数。

`FASTPO_QUEUE_CURSOR=3` 为默认单路流式循环，4为双路＋奇数尾项，2保留原baseline。首轮stream2为1.350940／2.695190 ms，与stream1没有额外收益，因此不能把约2倍改善归因于双路展开。收益来自上述流式状态机和无诊断路径的一组改动，尚未隔离各自百分比。

另复现了原生总容量预约及warp独立producer：接受容量后才预约类空间并写队列，移除每批CTA屏障，最终统一同步；完整overflow则丢弃部分队列并走原有直接消费回退。安全性由总accepted record数界保证，与两类原子预约的先后顺序无关。

该pipeline实验没有提升当前代码：三轮stream1-pipeline为1.354351／2.722189 ms，默认仍关闭。额外warp-class分流也未提速。原生具备流水重叠机会，并不证明逐项照搬到不同编译结果中必然更快。

两种规模的普通pipeline验证及强制容量1的回退均全部force分量相同；强制回退覆盖13600／27880个CTA，完整候选和cutoff计数仍正确。结果保存在 `pipeline-validation/`、`pipeline-fallback-validation/`。

## 资源与证据边界

实际driver-JIT查询显示baseline、stream1、stream2均64 registers/thread、288 B static shared、48 B local/thread，512线程和48640 B dynamic shared时理论驻留2 CTA/SM。没有occupancy提升可解释约2倍收益。

两份自实现PTX的44字节显式local区域来自回退路径的11个mask，按48字节对齐；不能仅凭local分配量声称热路径发生或消除了spill。需要真实JIT SASS／动态指标才能进一步定位剩余差距。源码前端及PTX版本也与厂商不同，不宣称还原了厂商C++源码。

默认无宏编译模块与三轮实测stream1模块逐字节相同，见 `default-equivalence.json`。所有native原始力、候选和timing记录将由审计工具核对，原始Nsight／独立PTX及源码另存仓库外证据归档。

## 复现

```bash
export PYTHONPATH=$PWD/benchmark
python -m piece_force.worker_build --output /path/to/new-build --variants baseline default
python -m piece_force.worker_validate --build /path/to/new-build --data-root /path/to/fixtures \
  --output /path/to/validation --driver /path/to/compat/libcuda.so.1 --cudart /path/to/libcudart.so.13
python -m piece_force.worker_profiles --build /path/to/new-build --data-root /path/to/fixtures \
  --output /path/to/profiles --driver /path/to/compat/libcuda.so.1 --cudart /path/to/libcudart.so.13 \
  --gpu 4 --rounds 3
```

范围仍为当前原生ABI的Ortho/CaEwald fast force-only路径；不增加general、能量或virial支持。未包含厂商设备指令体。
