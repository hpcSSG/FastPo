# cuPo HMMA数据流追踪与独立验证

[完整推导](REPORT.md)。本目录只验证恢复出的量化分数、warp fragment门控及符号位/候选记录编码，不含厂商kernel主体，不运行新性能对比。

- `verify_score.cu`：原创CUDA重建，按恢复出的A/B/C片段执行真实HMMA和符号拼接；与CPU double分数判定比对。
- `model.py`：shared source swizzle、MMA坐标到逻辑pair、符号位拼接、64位候选记录的CPU模型。
- `results/probe.json`：H100上8192个32×32块，即8,388,608个mask位的实际验证结果。
- `results/provenance.json`：目标二进制、精确符号、PTX/SASS原始证据和验证器指纹。

```bash
cd benchmark
nvcc -arch=sm_90 -O3 hmma_trace/verify_score.cu -o /path/to/verify_score
CUDA_VISIBLE_DEVICES=2 /path/to/verify_score
python -m unittest discover -s tests -p test_hmma_trace.py -v
```

测试直接输入[-2048,2047]量化整数，不覆盖厂商全部空间装载/PBC/截限分支。输出零差异说明恢复的核心公式与真实HMMA/位拼接相符，不代表已复现完整cuPo或证明全域数值误差界。原始厂商PTX/SASS只留在测试机及本机artifacts，Git中保留推导、少量PC定位与独立验证器。
