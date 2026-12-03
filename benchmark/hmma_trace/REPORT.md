# cuPo HMMA输入、分数与输出位编码：闭合的数据流

2026-12-03。**已还原快速筛选路径：整数坐标＋非对称范数编码→门控HMMA四项分数→直接提取符号位→32位邻居mask→带前缀的64位候选记录。** 独立CUDA验证8,388,608个mask位零差异。本轮只追踪与验证，不发布新性能结果。

## 证据身份与范围

目标是此前同一cuPotential0.3.5、sm_90、标准Ewald/正交盒 `ca_piece_352_force::piece_list_force<CaEwald,...,0,64>`；库SHA256 `471726f73edf597face70d314ad4d702a4d2de004110abe7ba9c89dfd282dd3e`。精确符号沿用 [SASS分析](../dhfr_matched/SASS_ANALYSIS.md)。

从同一库抽取精确entry的PTX（11,089行），与已验证的sm_90 SASS交叉定位。PTX明确给出coordinate RN整数转换、half RN/RP转换、m16n8k8及shf语义，消除了只凭SASS猜舍入方式的不确定性。完整厂商转储不进入Git。[证据指纹](results/provenance.json)

## 1. 量化与放大阈值

对于当前空间装载路径提供的坐标p，逐轴执行FP32平移/缩放、clamp到[0,4095]、nearest ties-even整数舍入，最后减2048：

```text
q = RN_integer(clamp(RN_float(RN_float(p+shift)*a), 0, 4095)) - 2048
```

因此q在[-2048,2047]，每个整数都能被FP16精确表示。注意不是对坐标做截断；PTX明确是 `cvt.rni.ftz.s32.f32`。对应SASS源侧0x1e80..0x1f90，目标侧0x2f20..0x3120。

尺度a来自cell宽度：n轴由RN(L轴/R)截断为整数，d轴由近似除法L轴/n轴得到，然后a=RN(4095/RN(3*max(d轴)))。这里保留实现中的近似除法，而非声称与精确实数L/floor(L/R)相同。R来自Split首个float，其平方也用于后面的精确cutoff拒绝，可识别为cutoff。

整数阈值按上舍入构造：

```text
c = 1.735957026481628418 = float32(sqrt(3)) + 1/256
u = FMA_RP(a, R, c)
K = ceil(MUL_RP(u,u)) + 2
```

SASS 0x0630..0x0690，PTX94..99。sqrt3形态与三维最近整数化的两点误差预算相符；仅识别常数还不能替代完整PBC/截限误差证明。

## 2. 恢复出的四维特征和C偏置

令目标量化坐标为t=(xt,yt,zt)，源坐标为s=(xs,ys,zs)，St=||t||²，Ss=||s||²。平方和由整数IMAD完成，避免先把大norm近似为half。

目标侧：

```text
At = (xt, yt, zt, 2048)                 //全部half精确表示
Ct = -floor(St/2) - 1                  //精确FP32整数偏置
```

源侧：

```text
Hs = -floor((Ss-K)/2)                  //有符号算术右移，奇负数向下取整
ws = RP_half(Hs/2048)                  //向正无穷舍入，不是RN
Bs = (xs, ys, zs, ws)
```

源侧SASS0x2000..0x2180，目标0x3030..0x3120；PTX435..478、743..764。0x6800是half常量2048，不是另一个坐标索引。

有效片段的分数是：

\[
D(t,s)=xt\,xs+yt\,ys+zt\,zs+2048w_s-\lfloor St/2\rfloor-1.
\]

写成距离关系，在精确实数算术下：

\[
D=(K-\|t-s\|^2+p_t+p_s)/2-1+E_s,
\]

其中pt=St mod2，ps=(Ss-K) mod2（均为0或1），Es=2048ws+floor((Ss-K)/2)≥0。**因此它计算的是带保守上偏置的“阈值减距离平方”分数，而不是先产生普通距离，再额外比较cutoff。** 实际累加仍遵循HMMA的FP32语义。

RP half只会把源侧分数向更易保留的方向推。K的+2与目标C的-1/奇偶项有关。完整空间装载还含z窗口、无效索引和负sentinel分支，本推导不将它们全部套入有效坐标公式。

## 3. K=8如何容纳四维特征

标准m16n8k8布局下，lane的g=lane>>2、t=lane&3。A矩阵每行把两个不同目标的四维特征并排放进K：

```text
A[row,0:4] = feature(target row)
A[row,4:8] = feature(target row+16)
```

B把另一半置零：对原始MMA列c，只有K半区floor(c/4)保留源特征。C也选择相同目标的Ct。所以一次MMA每个输出只计算一个四维分数，并没有把两个原子的分数相加：

```text
raw D[row,c] → target = row + 16*floor(c/4)
```

这来自PTX671..675、782..793、818..822及对应SASS0x32b0..0x34e0，而非从期望公式反推。独立CUDA验证器按该门控布置A/B/C。

## 4. shared源数据swizzle与32×32逻辑块

对源索引i，xy的32位word槽为：

```text
w(i)=64*floor(i/32)+(i&16)+8*(i&1)+((i>>1)&7)
zw位于 w(i)+32
```

352个源的两种half2恰好覆盖704个word，无冲突。每个32源chunk内，八次HMMA按j=0..7依次访问：

```text
source = 16*floor((c&3)/2) + 2*(7-j) + (c&1)
```

即j=0先取14/15/30/31，随后12/13/28/29，直至j=7取0/1/16/17。B的K半区门控使c的两个半区复用相同四个源。

因此**八次HMMA共同形成逻辑32目标×32源的1024个判定**。最多11个源chunk对应每warp32×352。warp目标基址为tid&~31，后续按512增加。

必须修正此前的维度猜测：函数176处静态HMMA分成两套各88处的筛选区（PTX822..3437与5034..7509；后者位于general/fallback控制流）。每套88=11×8，不能把176×128直接解释成一次64×352矩阵。PTX还显式给出 `.maxnreg 64`；符号中的64不能据此当作每CTA64目标的证明。

这段已追踪路径没有将距离写成全局大矩阵：局部分数随即转为位掩码。

## 5. 输出直接取符号位

SASS `SHF.L.W.U32.HI d,a,1,h` 对应：

```text
d = (h<<1) | (a>>31)
```

这里a是HMMA FP32结果的原始位表示，所以取的是**符号位31**，不是尾数LSB。每次HMMA按d1、d0顺序累计低行符号，按d3、d2累计高行符号。八次后合并两组16bit，经过两次indexed shuffle与PRMT，再整体取反。

对最终lane l、mask位b，闭合映射为：

```text
j = 7 - floor((b mod16)/2)
row = l mod16
c = 4*floor(l/16) + 2*floor(b/16) + (b mod2)
mask[l].bit[b] = NOT signbit(D_j[row,c])
              = NOT signbit(score(target l, source b))
```

所以正常有限分数≥0保留，<0拒绝。位运算严格区分+0与-0：+0保留、-0拒绝；NaN也只按符号取位，不能将它概括为通用浮点比较。后面还要应用有效源范围、电荷/LJ分类等mask，本验证只闭合原始几何mask。

## 6. 64位候选记录

对非空mask，POPC与前缀扫描得到候选前缀C和非空记录前缀N。8字节记录位于shared base+0x7e00+8*slot，slot可从N向前或2047-N向后填充，区分任务类别：

```text
record = { header, mask }
header = (C<<14) | (chunk<<10) | atomIndex
```

| header位段 | 含义 |
|---|---|
| 0..9 | 当前查询原子在shared中的索引 |
| 10..13 | 32邻居chunk编号，当前最多0..10 |
| 14..31 | exclusive候选数量前缀 |

消费端用header&0x3ff取查询索引，从chunk得到32*chunk，再通过BREV/FLO/清最低置位枚举 `neighbor=32*chunk+b`。对应SASS0x97a0..0x9ab0及0x13480之后；CPU模型检查字段往返与位定位。

## 验证、结论与剩余边界

- H100实际HMMA：8192个32×32块、8,388,608个输出位，与独立CPU double分数符号模型**零差异**。
- 262,144个源norm half向上舍入检查全部通过；包含644个恰好零分数判定。[实际结果](results/probe.json)
- CPU穷举所有1024个单候选位，验证shuffle/PRMT最终位序；source swizzle704槽全双射；记录字段与整数分数恒等式验证通过。
- 两个独立分析分别追踪输入和输出，闭合后交叉核对。
- 完整53项CPU回归通过。[日志](results/regression.log)

这是比此前通用“归一化浮点norm＋1.25阈值”模型更具体的实现：整数norm偏置、2048缩放、定向half舍入、K8半区门控、直接符号拼接都已恢复。旧筛选基准没有实现这些编码，其性能不能当作此新恢复方法的性能。

仍未覆盖厂商全部PBC/装载/裁剪/sentinel/general分支，也没有直接抓取厂商运行时寄存器或证明所有原始坐标的全域保守误差界。CUDA实验验证的是恢复的核心公式与实际HMMA/位布局相符；不是完整vendor kernel逐步仿真，也不是新的提速证明。

指令语义依据 [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，尤其m16n8k8 fragment、cvt舍入和shf。提取、验证方法见 [README](README.md)。

原始证据归档 `hmma-trace-evidence.tar.gz`（393,366B），SHA256 `b6701334e7b2c1b7fde00c7c8c6cfeba06e0eb1a1cfb429c46c94f01448feb30`，保存在测试目录 `/public-data/malixian/npt-benchmark/hmma-trace/` 与本机工作区artifacts；包含精确entry PTX、独立验证源码/二进制/SASS、结果及回归日志。
