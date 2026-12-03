# OpenMM HMMA 预过滤接入结果

2026-12-03，服务器 `10.18.133.70`，H100，OpenMM8.4 源码插件，NVRTC12.8.93。相同插件的 `off/scalar/hmma` 比较；其余 FASTPO 调优变量清空。插件 SHA256：`6709700dbeae443a93f3ada49428d7603215fb29847eb868618ced4afd9a4926`。

## 正确性

- 7 个 cutoff、58,720,256 个候选位：标量／HMMA 掩码一致，无 cutoff 内真实候选被误删。覆盖边界、远中心、NaN/Inf、编码越界 fallback、padding。
- DHFR45：1,060,110 原子；DHFR90：2,120,220 原子。初始／平移／扰动／恢复四组坐标，scalar 和 HMMA 的全部 Nx3 力分量均与同插件 off 逐位一致。
- 能量单独请求与联合力／能量请求通过；HMMA 的各快照能量相对差最大约 `8.13e-16`。能量归约的加法顺序可以变化，不要求逐位相同。
- 67 项 CPU 回归通过。Windows 本机缺少 OpenMM，完整回归在上述已配置 conda 环境运行；本机仅完整运行新增模块测试。
- 审查后补充了逐位一致的强制断言、相邻 float 差异拒绝测试、配置／输入／插件指纹核对及异常子进程组清理。`audit.log` 是使用更新后的严格校验对已保存原始力数组重新审计的记录。

## GPU body 耗时

同一 H100 GPU7，原生 `computeNonbonded`，每模式一次独立进程采样、30 次调用的中位数：

| 原子数 | off | scalar | HMMA | HMMA / off |
|---:|---:|---:|---:|---:|
| 1,060,110 | 2.233020 ms | 2.231932 ms | 2.287818 ms | 1.0245× |
| 2,120,220 | 5.623668 ms | 5.715008 ms | 5.762710 ms | 1.0247× |

这是一轮 pilot，尚非三轮独立重复的最终排名。GPU3 上另一次 DHFR90 对照为 off `5.668929`、HMMA `5.768855`、scalar `5.774767` ms，方向相同，不能与 GPU7 样本合并当成同卡重复。

Nsight Systems 原始 trace 显示：grid528、block256；off / HMMA / scalar 的 register 为 56 / 60 / 71 个每线程，static shared 为 1024 / 3072 / 1024 B 每 block。没有改动 grid/block/cache 控制。采样前、capture 边界、capture 期间轮询和采样后均检查外部进程；竞争尝试被拒收。采样式检查不能排除短于轮询周期的外部活动。前几条 GPU7 记录产生于加入逐条 GPU identity 字段之前，GPU7 身份由原始启动命令和 `gpu-inventory.csv` 对应。

时间是 `computeNonbonded` 的 GPU kernel body，包含原生 tile／single-pair 各路径，不包含完整 PME reciprocal 阶段或 host Nx3 拷贝。所有原始 launch 样本见 `profile-gpu7.json`；另卡对照见 `profile-gpu3-confirmation.json`。

## 结论与限制

可以接入 OpenMM，并在已测输入上保持完整输出；当前直接接入版没有显示加速，因此默认关闭。增加的编码、HMMA、掩码以及资源占用，与省去的计算之间尚未形成收益。寄存器／shared 增长是观察到的事实，但这轮没有测 SM/memory utilization，不能据此断言唯一瓶颈。

此实现仅覆盖普通邻居 tile 的 singlePeriodicCopy 路径，不替换整个邻居表。它没有 cuPo 的候选队列、压缩后任务重分配或力 kernel 的整体调度；要获得 cuPo 式端到端收益，需要进一步联合设计后续计算流程。

复算使用 README 命令及保存的输入／插件哈希。完整 Nsight、SQLite、力数组、插件及修改源码另存仓库外证据归档，见 `evidence.json`。
