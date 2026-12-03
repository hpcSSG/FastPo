# Tile 内候选压缩：实验检查点

状态：GPU 构建、小规模及两种大规模精度验证、两种大规模计数已完成；完整原始证据和最终性能对照尚未取回。2026-12-03 本机到 `10.18.133.70:34322` 的 SSH 在性能采样期间 reset，随后连续 connect timeout；此前也授权的同网段 .72 同样 timeout。不要将下面的计算批次数改善解释成已测得的时间加速。

## 已观察且完成的验证

- `packed_validate --scales 1` 返回0；小DHFR四个坐标快照力NRMSE约9.6e-8，最大能量相对差1.14e-15。
- `packed_validate --scales 45 90` 返回0，包含 same-plugin off/HMMA/compact、四个坐标快照、force-only/energy-only/combined。完整力接受条件为有限float64 Nx3、NRMSE≤1e-6、max_scaled≤2e-3。末尾已观察的DHFR90快照NRMSE约9.7e-8；该体系最大能量相对差5.81e-16。
- `counts --scales 45 90 --modes hmma compact --calls 3` 返回0。每输入每模式重复三次，计数相同，保留有效候选与HMMA一致，无假阴性；压缩模式使用相同精度阈值，归约顺序改变所以不要求bitwise force。
- 独立静态审查未发现queue边界、lane/参数映射、force符号或同步的阻塞问题。审查后额外添加有限误差指标的显式拒绝条件及NaN/Inf测试；`force_metrics`本身此前已拒绝非有限力数组。

## 已观察的 DHFR90 计数

从远端日志读取到的完整尾部counter记录：

| 指标 | 数量 |
|---|---:|
| 原子数 | 2,120,220 |
| 普通tile／进入预过滤tile | 733,255／733,255 |
| 有效候选 pair，筛选前→后 | 718,956,048 → 263,660,631 |
| 原生32步tile循环的warp步骤数 | 23,464,160 |
| compact实际计算批次数 | **8,595,719** |
| 批次数减少 | **63.3666%** |
| 执行批次的有效lane比例 | **95.8546%** |
| 精确cutoff内pair，前→后 | 257,350,664 → 257,350,664 |
| 完全空tile／fallback tile | 114／45 |
| 假阴性 | 0 |

计数范围仅为singlePeriodicCopy普通邻居tile，未计排除项/对角tile及singlePairs。每个实际compact循环批次最多32对；尾批可不满。这里“批次数减少”与旧筛选版的“整步为空比例”含义不同：任务被重新排列了，不能说原先有63%的原生循环步骤整步为空。

## 待取回的远端文件

根目录 `/public-data/malixian/npt-benchmark/openmm-packed`：

- `plugin/build-metadata.json`、`build.log`：隔离插件和来源指纹。
- `validation/summary.json`、JSON和`.npy`：完整大规模精度证据。
- `counts/summary.json`、JSONL：完整两规模的原始计数。
- `profiles/summary.json`、SQLite、Nsight报告和`profiles.log`：同插件off/HMMA/compact，3轮各30次；连接中断时尚未读取完整结果，完成状态待确认。

small smoke记录中的插件SHA256为 `2178340426902def8b95ca111f919d38d6ba45b468b71265e6aaab51a3e216c5`。当前添加的有限指标检查只改变Python验证门槛，不改变生成的CUDA/C++计算表达式；恢复连接后需对原始已保存数组重新audit，并核对构建指纹。

当前代码保留了完整复现接口、原始结果目录和性能资源检查。恢复连接后先读取现有产物和进程状态，避免重复已有工作；检查完整kernel计时后，才能判断shared queue整理及共享力原子归约是否抵消了批次数收益。
