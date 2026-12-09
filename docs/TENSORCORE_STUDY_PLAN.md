# Tensor Core 学习计划

> 目标：**清楚 Tensor Core 是什么，能用 `nvcuda::wmma` 在 Volta/Ampere 上写出正确的 Tensor Core GEMM，并说得清 WMMA API 底下每一条指令在做什么。**
>
> 前提假设：已完成本仓库 SGEMM 1–12 号 kernel 的学习（SMEM blocking、register tiling、向量化、bank conflict、warp tiling、double buffering）。这些概念在 Tensor Core 上全部复用，只是"计算单元"从 CUDA Core 换成了 MMA 单元。
>
> 参考节奏：兼职学习（每天 1–2 小时 + 周末整块时间），全程约 **3–4 周**。

---

## 你的硬件档案：GeForce Blackwell（sm_120）

已确认学习用卡为 Blackwell 架构（GeForce/RTX PRO 系，sm_120）。这决定了整个计划的路径：

| 能力 | 你的卡 | 影响 |
|---|---|---|
| WMMA API（mma.sync 路径） | ✅ 原生支持 | 阶段 2–5 按原计划进行——这就是你卡的原生路径，不是兼容模式 |
| ldmatrix（LDSM） | ✅ 支持 | 阶段 4 可完整实践 |
| cp.async / TMA | ✅ 支持 | 阶段 5 double buffering 可做；TMA 是纯数据搬运特性，sm_120 有（CUTLASS SM120 kernel 就是 TMA + mma.sync） |
| TF32 / BF16 / INT8 mma.sync | ✅ 支持 | 阶段 2 shape 实验可全做 |
| FP4 / FP6 窄精度 mma.sync 扩展 | ✅ **你卡的独有 Blackwell 特性** | 阶段 6 加餐：sm_120 用扩展的 `mma` 指令暴露窄精度，而非 tcgen05 |
| wgmma（Hopper） | ❌ 不存在（sm_90 专属） | 阶段 6 纯认知 |
| tcgen05 / TMEM（数据中心 Blackwell） | ❌ 不存在（sm_100a/101a 专属） | 阶段 6 纯认知 |
| CUDA Toolkit | 需 **12.8+**（sm_120 支持起点） | 开工前 `nvcc --version` 确认 |

关键结论：**"第 5 代 Tensor Core"在数据中心（B200，sm_100a）和 GeForce（sm_120）上是两套不同的东西**——前者换了编程模型（tcgen05 + TMEM），后者沿用 mma.sync 编程模型、靠窄精度（FP4/FP6）拉高吞吐。你的主战场（WMMA/mma.sync）恰好是 sm_120 的原生路径；阶段 6 讲的 wgmma/tcgen05 恰好都是你卡上跑不了的——认知目标不变，实战范围以本表为准。

（依据：[CUTLASS Blackwell Functionality 文档](https://docs.nvidia.com/cutlass/4.8.0/media/docs/cpp/blackwell_functionality.html)明确 SM120 走扩展的 `mma` 指令族；[Modular issue #5707](https://github.com/modular/modular/issues/5707) 的编译报错确认 tcgen05 仅存在于 sm_100a/101a。）

---

## 阶段总览

| 阶段 | 主题 | 时间 | 验收标准 |
|---|---|---|---|
| 0 | 环境盘点 + 数值格式前置 | 0.5–1 天 | 知道自己的卡能跑哪些特性；能画出 FP16/BF16/TF32 位宽图 |
| 1 | 硬件原理与演进 | 1–2 天 | 能从 4×4×4 单元推导出 V100 的 125 TFLOPS；能填演进表格 |
| 2 | WMMA API：最小 GEMM | 2–3 天 | 单 warp 16×16×K GEMM 结果正确，理解 fragment 生命周期 |
| 3 | 完整分块 WMMA GEMM | 3–5 天 | 大矩阵（≥2048）正确，且明显快于本仓库 kernel 6 |
| 4 | 机理深入：fragment / ldmatrix / mma.sync / SASS | 3–4 天 | 能画出线程↔寄存器映射图；反汇编报告数出 HMMA/LDSM |
| 5 | 性能工程：ncu/nsys 调优 | 2–3 天 | 一份瓶颈分析报告 + 达到 cuBLAS HGEMM 合理比例 |
| 6 | 展望：Hopper/Blackwell/CUTLASS（选读） | 1–2 天 | 能对比四代编程模型的差异 |

---

## 阶段 0：环境盘点 + 数值格式前置

### 知识点

- [ * ] **确认硬件**（已知 Blackwell sm_120，此步只剩两件事）：
- `nvcc --version`：确认 CUDA ≥ 12.8（sm_120 支持起点），编译目标用 `-arch=sm_120`（需解锁 FP4/FP6 窄精度指令族时用 `-arch=sm_120a`）
- `nvidia-smi` 记下具体型号 → 从 [RTX Blackwell 白皮书](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) / TechPowerUp 抄下 FP32 与 FP16 Tensor 峰值（**dense、FP32 累加**口径），阶段 1 推导要用
- 各代架构速查（阶段 6 讨论演进时的对照基准）：sm_70 V100（无 ldmatrix）→ sm_75 Turing（+ldmatrix/INT8）→ sm_80/86 Ampere（+TF32/cp.async）→ sm_90 Hopper（wgmma/TMA）→ sm_100a B200（tcgen05/TMEM）→ **sm_120 你的卡（mma.sync + FP4/FP6）**
- WSL2 注意：Ncu/Nsight 部分指标受限，SASS 反汇编（cuobjdump）不受影响
- [ * ] **浮点格式位宽图**（手画一遍，后面所有"混合精度"讨论的基础）：
- FP32：1 符号 + 8 指数 + 23 尾数
- FP16：1 + 5 + 10（范围 ±65504，深度学习溢出的常客）
- BF16：1 + 8 + 7（指数位同 FP32，范围大、精度低，Ampere 起原生支持）
- TF32：1 + 8 + 10（指数位同 FP32，尾数同 FP16；"FP32 的范围 + FP16 的精度"）
- [ * ] **为什么混合精度可行**：输入用低精度（省带宽、TC 吞吐高），累加用 FP32（K 很长时防止累加误差爆炸）。这一条贯穿所有后续内容。
- [ * ] 算一笔账：同样是 A100，FP32 CUDA Core 19.5 TFLOPS vs FP16 TC 312 TFLOPS（dense），差 16 倍——这是整个学习计划的动机。

### 实战

- [ * ] 把上面 4 种格式画成一张位宽对照图（这张图在阶段 2 还会回来补充"累加器为什么是 FP32"）

---

## 阶段 1：Tensor Core 是什么——硬件原理与演进

### 知识点

- [ * ] **硬件单元**：一个 Tensor Core = 一个专用的矩阵乘加单元。Volta 上每个 TC 每周期完成一次 4×4×4 的 `D = A·B + C`（A: 4×4, B: 4×4，即 64 次 MAC/周期/TC）。
- [ * ] **吞吐推导**（一定要自己算一遍）：V100 = 80 SM × 8 TC × 64 MAC × 2 FLOP/MAC × 1.53 GHz ≈ **125 TFLOPS**。对上官方数字，说明你理解了"4×4×4"是真实硬件粒度，不是营销话术。
- [ * ] **MMA 与 CUDA Core 的本质区别**：CUDA Core 的 FFMA 一次算 1 个标量 MAC，且操作数必须已在寄存器；MMA 单元一条指令吃掉整块寄存器操作数，用专用数据通路做小矩阵乘。指令条数/能耗/面积效率完全不同。
- [ * ] **四代演进表**（自己填空，别只看文章）：

| 代际 | 架构 | 代表卡 | 指令（PTX） | API/抽象 | 关键新增 |
|---|---|---|---|---|---|
| 1 | Volta (sm_70) | V100 | HMMA（隐含于 wmma） | WMMA | FP16 输入 FP32 累加 |
| 2 | Turing (sm_75) | T4/20 系 | mma.sync（暴露）+ ldmatrix | WMMA / inline PTX | INT8/INT4、结构化稀疏雏形 |
| 3 | Ampere (sm_80) | A100/30 系 | mma.sync + cp.async | WMMA / CUTLASS | TF32、BF16、2:4 稀疏、异步拷贝 |
| 4 | Hopper (sm_90a) | H100 | wgmma.mma_async + TMA | CUTLASS | warpgroup 粒度、异步、A 直接读 SMEM |
| 5a | Blackwell 数据中心 (sm_100a/101a) | B200/GB200 | tcgen05.mma（UMMA） | CUTLASS | TMEM（累加器搬出寄存器）、CTA-pair、block-scaled FP4/FP6/FP8 |
| 5b | Blackwell GeForce (sm_120) | **RTX 50 系（你的卡）** | 扩展的 mma.sync（+FP4/FP6/block-scale） | WMMA / mma.sync / CUTLASS | 编程模型同 Ampere；窄精度 + block scaling 是新意；无 TMEM/wgmma |

- [ * ] **软件栈分层**（学任何一层都要知道自己在哪一层）：
`cuBLAS → CUTLASS → WMMA API（本计划主战场）→ PTX mma.sync → SASS HMMA/LDSM`
- [ * ] **2:4 结构化稀疏**（认知即可）：每 4 个权重剪掉 2 个（50% 稀疏），硬件用 metadata 跳零加速，Ampere+ 支持。GEMM 结果与非稀疏一致（只是存法特殊）。

### 自测

1. 从 4×4×4 单元出发，把 V100 的 125 TFLOPS 推出来。A100 每 SM 的 TC 数量变化了，你能在不知道内部结构的情况下反推它每周期做多少 MAC 吗？
2. 为什么"FP16 输入 + FP32 累加"比"纯 FP16"和"纯 FP32"都更适合 GEMM？
3. WMMA API、mma.sync、HMMA 是什么关系？（提示：一层编译到下一层）

### 参考资料

- NVIDIA Blog：[Programming Tensor Cores in CUDA 9](https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/) —— 阶段 2、4 也会反复回来，这篇有最经典的 fragment 线程映射图
- SemiAnalysis：[NVIDIA Tensor Core Evolution: From Volta to Blackwell](https://newsletter.semianalysis.com/p/nvidia-tensor-core-evolution-from-volta-to-blackwell) —— 演进主线看这篇
- 各代 Whitepaper（搜 "V100/A100/H100 whitepaper PDF"）：核对表里的数字

---

## 阶段 2：WMMA API——写出第一个正确的 Tensor Core GEMM

### 知识点

- [] **三类 fragment 与模板参数**：
```cpp
wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
```
- `use`：a / b / accumulator，三者角色不同，不能混用
- `m, n, k`：shape，编译期常量
- A/B 的 `layout`：**内存布局**（row_major / col_major），不是数学上的转置
- [ * ] **三个核心函数**：
- `load_matrix_sync(frag, p, ldm)`：ldm = leading dimension（一行/一列有多少元素）。A/B 可从 global 或 shared 加载；**accumulator 也可 load**（用于 beta≠0 或分块累加）
- `store_matrix_sync(p, frag, ldm, layout)`：写回时布局是运行期参数（`mem_row_major`/`mem_col_major`），所以 store 比 load 灵活
- `mma_sync(d, a, b, c)`：一条指令完成 `d = a·b + c`
- [ * ] **支持的 shape**（记这三个 + 一个）：
- FP16：`m16n16k16`、`m8n32k16`、`m32n8k16`（三选一，都是 16×16×16 的等价重排）
- TF32（sm_80+）：`m16n16k8`
- 实际硬件"原子"shape 是 PTX 的 `m16n8k16` 等，WMMA 的 16×16×16 在部分架构上拆成多条——阶段 4 用 SASS 验证
- [ * ] **数据布局要求（第一次接触，阶段 4 深挖）**：
- `A row_major + B col_major` 是经典组合：A 沿 K 行连续、B 沿 K 列连续，global 访存天然合并
- `load_matrix_sync` 有对齐要求（ldm 和首地址，具体倍数见 Programming Guide "Warp Matrix Functions"）
- [ * ] **累加器精度**：`fragment<accumulator, m, n, k, float>` = FP16 输入 FP32 累加；如果填 `__half` 则 FP16 累加（精度差，仅特殊场景用）。理解这就是"混合精度 GEMM"的最小实现。
- [ * ] **WMMA 没有边界检查**：`load_matrix_sync` 总是加载完整 tile，M/N/K 必须是 16 的倍数，否则越界。阶段 3 处理。

### 实战

- [ * ] **实战 2.1**：单 warp 计算 16×16×16 的 C = A·B。流程：global → `load_matrix_sync`×3 → `mma_sync` → `store_matrix_sync`，CPU 验证结果。（`src/tensor_core/wmma_01.cu`，PASS，max err 4.8e-07）
- [ * ] **实战 2.2**：扩展到 16×16×K（K = 16 的倍数）：K 循环里反复 load a/b frag，**acc_frag 只清零一次**，跨迭代累加。观察：fragment 就是寄存器里的数组，`mma_sync` 的加法语义就是它的累加器。（同上，K=64 PASS，max err 2.1e-06。顺带实测：sm_120 上 a/b frag 每线程 32B=16 个 half，不是 Volta 文档的 8 个——阶段 4 反汇编核对）
- [ * ] **实战 2.3（基线对比）**：拿本仓库 kernel 6（或 kernel 5）做同尺寸 FP32 基线，对比 TFLOPS——此时 WMMA 版没分块、每个 warp 只算一小块，预期不会快多少，甚至更慢。**留着这个基线**，阶段 3 结束后你会看到 10 倍以上的差距。（`src/tensor_core/wmma_02_bench.cu`，基线为 mm_03 同款 SMEM tiling：2048³ 1.98 TF vs 无分块 WMMA 11.66 TF，x5.9——"不快甚至更慢"没发生，L2 把无分块的重复读全吸收了，详见该文件头注释）

### 自测

1. 为什么 acc_frag 不需要 layout 模板参数，而 store 的布局是运行期参数？
2. `load_matrix_sync` 从 global 和从 shared 加载，接口完全一样。编译器怎么区分？（阶段 4 从 SASS 找答案）
3. K 循环累加时，如果把 `acc_frag` 的清零放进循环内，结果会怎样？

### 参考资料

- CUDA C++ Programming Guide → "Warp Matrix Functions"（https://docs.nvidia.com/cuda/cuda-c-programming-guide/，WMMA 的权威定义，shape/精度/对齐约束都在这）
- CUDA Samples 仓库（GitHub: NVIDIA/CUDA-samples）中的 `cudaTensorCoreGemm`：官方最小完整示例，实战 2.1 卡住时参考
- 本仓库 `src/kernels.cuh` 的注册方式：把你的 WMMA kernel 作为 `13_kernel_wmma.cuh` 加进 benchmark 流程（见文末"工程组织建议"）

---

## 阶段 3：完整分块 WMMA GEMM——把 CUDA Core 的功夫迁移过来

> 这是与已学内容衔接最紧的阶段：**架构照抄本仓库 kernel 5/6/10，只把内积循环换成 MMA。**

### 知识点

- [ * ] **映射关系**（先想清楚再写码）：

| 已学概念（kernel 5/6/10） | Tensor Core 版对应物 |
|---|---|
| `threadResults[TM*TN]` 寄存器分块 | `accumulator fragment` |
| `regM[TM]/regN[TN]` 显式搬运 | `load_matrix_sync` 到 a/b fragment |
| 内积 dotIdx 循环 | `mma_sync` 一条指令搞定一个 BK=16 的 k-块 |
| warp tiling（kernel 10） | warp-level MMA 分块：**WMMA 是 warp 粒度（32 线程协作），一个 warp 负责 ≥16×16 的输出子块** |
| BK 循环 + `__syncthreads` | 原样保留 |

- [ * ] **Block/warp 两级分块**：block 算 BM×BN（如 128×128），内部 4×4 个 warp，每个 warp 算 32×32（4 个 16×16 fragment，或 1 个更大的 fragment 排布）。（实际采用：128×128 block、8 warp 排 2×4、warp tile 64×32 = 4×2 个 fragment——每 warp 4 个 a_frag + 2 个 b_frag + 8 个 acc frag）
- [ * ] **SMEM staging**：A/B tile 先进 SMEM，再 `load_matrix_sync` 进 fragment。你已知道要用 float4 向量化装载（kernel 6 经验），SMEM 布局要服务 fragment 加载的合并性。（uint4 = 每线程 16B/8 个 half；sA[m][k] 配 row_major、sB[n][k] 配 col_major，物理布局与模板参数互为表里）
- [ * ] **边界处理三选一**（WMMA 无 predicated load，必须选一种）：
1. benchmark 专用：M/N/K 全对齐到 16 的倍数（最简单，先跑通）
2. SMEM tile 补零：加载时把 tile 内越界处置 0（结果正确：0 贡献）
3. 分尺寸 launch：kernel 6 的 `if (M >= 128)` 思路
- [ * ] beta ≠ 0：用 `load_matrix_sync` 把 C 的子块载入 acc_frag 再 `mma_sync`。（已在 wmmaTiled 落地并在门禁用 beta=2 验证 PASS）

### 实战

- [ * ] **实战 3.1**：写 `13_kernel_wmma.cuh`：BM=BN=128, BK=16，grid/block 布局参考 kernel 5/6，K 循环内每 warp 做 4×4 次 mma_sync（或 32×32 warp tile）。要求：4096×4096×4096 结果正确。（`src/tensor_core/wmma_03_tiled.cu`，2×4 warp 排布 warp tile 64×32：每 K-块每 warp 4+2 次 load、8 次 mma，全 block 48 load / 64 mma；256³ 四实现 + beta 路径 vs CPU ref 全 PASS，4096³ 全数组交叉验证 AGREE）
- [ * ] **实战 3.2**：跑 benchmark，对比 kernel 6 和 cuBLAS FP16（`cublasGemmEx`，compute type 用 `CUBLAS_COMPUTE_32F` 才会走 TC）。记录三方 TFLOPS，这张表是阶段 5 的起点。（4096³：sgemmTiled 1.77 / wmmaGlobal 10.82 / wmmaTiled 38.77 / cuBLAS 44.02 TFLOPS，wmmaTiled = cuBLAS 的 88%；三者 TC 实现 bit 级一致，详见 wmma_03_tiled.cu 头注释）
- [ * ] **常见 bug 清单**（都撞过一遍才算学过）：
- SMEM 里 A/B 的布局和 fragment 的 row/col_major 模板参数不匹配 → 结果错乱但系数是"对的错的"（很难肉眼发现，用 0/1 单位矩阵逐项排查）
- K 循环内 acc_frag 被重复清零
- ldm 传成了字节数而不是元素数
- `__syncthreads()` 少一个：下一 tile 的 SMEM 写覆盖了还没读完的 frag 数据

  （备注：#1 在阶段 2 bench 设计时真踩到——B 需要两份物理拷贝（col-major 给 b_frag、row-major 给 FP32 基线），写完自查发现；#2/#3/#4 未实际触发，已在 wmma_03_tiled.cu 里以注释逐条防御。想看真实症状，可在加练时故意破坏一条再观察输出。）

### 自测

1. 画数据流图：GMEM →(float4)→ SMEM →(load_matrix_sync)→ fragment →(mma_sync)→ acc →(store)→ C。每个箭头标出"谁在读谁在写、合并性如何"。
2. BM=128, BN=128, BK=16，block 8 warp：每 K-块需要几次 load_matrix_sync？几次 mma_sync？（答案应是 32 次 a/b frag 加载、16 次 mma_sync/warp-tile 布局——自己算一遍你的版本）

---

## 阶段 4：机理深入——fragment、ldmatrix、mma.sync PTX 与 SASS

> 目标：回答"WMMA 底下到底发生了什么"。这一阶段之后，ncu 里的每个指标你都能落到具体指令。

### 知识点

- [ ] **fragment 的物理本质：寄存器数组**（m16n16k16, FP16→FP32）：
- A/B fragment：每线程 **8 个 half，占 4 个 32 位寄存器**（每寄存器打包 2 个 half）
- accumulator：每线程 **8 个 float，占 8 个寄存器**
- 一个 warp 的 fragment 合起来"覆盖"整个 16×16×16 tile，但**元素到线程的映射是固定的、跨 warp 一致的**——硬件要求所有 32 线程把"正确"的元素放在"正确"的寄存器里，MMA 单元才知道往哪路由
- [ ] **线程映射**：官方只在博客/编程指南给了 Volta 的映射示意图（a0–a7 / b0–b7 / c0–c7 的分布图），且声明"具体布局是实现细节、不要依赖"。知道 8+8+8 的结构即可，不必背具体下标。
- [ ] **ldmatrix 指令**（sm_75+）：
- 功能：从 SMEM 加载 8×8 个 b16 元素的小 tile 到寄存器，**且分布方式正好满足 mma.sync 的 fragment 要求**——这就是它存在的意义（普通的 `ld.shared` 打不出这个线程-元素分布）
- `.x1/.x2/.x4`：一次搬 1/2/4 个 8×8 tile（.x4 = 16×16 = 正好一个 A/B fragment）
- 每线程提供一个 16 字节的行地址（.x4 时 32 线程各供一行）
- `.trans`：加载时转置（处理 col-major A / row-major B）
- SASS 名：LDSM。**Volta 没有**，这也是 Volta 上 WMMA 性能受限的原因之一
- [ ] **mma.sync PTX 完整格式**：
```
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {d0..d3}, {a0..a3}, {b0..b1}, {c0..c3};
```
- 逐段读：`.aligned` = 32 线程同一条指令；`m16n8k16` = 原子 shape；`.row.col` = A 行主/B 列主；`.f32.f16.f16.f32` = D/A/B/C 类型（D=C 时后两段同）
- PTX 的"原子"shape 是 m16n8k16（A 4 寄存器 / B 2 / C-D 4）；**WMMA 的 m16n16k16 在 Volta 是一条 `HMMA.16816`，在后来的架构上可能拆成 2 条 m16n8k16**——用 SASS 验证你的卡
- [ ] **SASS 反汇编**：`cuobjdump --dump-sass`（或 nvdisasm）：
- FP16 MMA：`HMMA.16816.F32`（16816 = m16n16k16；Turing INT8 是 QGMMA，Ampere INT8 是 IMMA）
- SMEM fragment 加载（sm_75+）：`LDSM`
- 编译时加 `-lineinfo` 可把 SASS 对回源码行
- [ ] **为什么需要特定 layout**（本阶段的灵魂问题，能脱稿讲出来）：
- 硬件层：MMA 单元的寄存器路由是硬连线的 → 线程↔元素的映射必须固定 → fragment 布局不能随便换
- 内存层：内存布局（row/col major）决定哪些访问能合并、能否用 ldmatrix、bank conflict 概率
- 这两层正交，但互为约束——WMMA 的 layout 模板参数就是这两层的协议接口

### 实战

- [ ] **实战 4.1（经验式探明映射）**：写一个 debug kernel：32 线程，每线程往自己 a_frag 的某个元素塞 `threadIdx.x`，store 出来看分布 → 亲手画出你这代硬件的线程↔元素映射图。
- [ ] **实战 4.2（反汇编报告）**：`nvcc -arch=<你的架构> -lineinfo` 编译实战 3.1 的 kernel，`cuobjdump --dump-sass` 后统计：
- K-循环体内 `HMMA` 条数 vs 理论值（每 warp 每 BK=16 块 1 条 mma_sync → 16816；数对不上就去查内层展开）
- `LDSM` 出现没有？没有的话 fragment 加载退化成了什么（普通 LDS？）
- 每线程寄存器数（SASS 顶部 R: 的值）vs 理论（A 4 + B 4 + acc 8 + 地址/循环变量……）
- [ ] **实战 4.3（可选，进阶）**：用 inline PTX 写一个 m16n8k16 的 `mma.sync`（+ `ldmatrix` 加载），跳过 WMMA API 直接驱动 MMA 单元。做完这个，你对"WMMA 只是薄封装"就有了肌肉记忆。

### 自测

1. ldmatrix 为什么要求"每线程提供一个地址"而不是"每线程提供自己的元素地址"？
2. 你的卡上，WMMA 的 `load_matrix_sync` 从 SMEM 加载，SASS 里是什么指令？（自己验证，别背答案）
3. 一个 BM=128/BN=128/BK=16 的 kernel，理论上每 K-迭代 SMEM→寄存器的数据量是多少字节？MMA 需要的 operand 数据量是多少？（两个数应该相等——不等说明你在多搬）

### 参考资料

- PTX ISA 文档（https://docs.nvidia.com/cuda/parallel-thread-execution/）：搜 `ldmatrix`、`mma.sync`、`wgmma.mma_async`——寄存器布局的唯一权威出处
- [Programming Tensor Cores in CUDA 9](https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/)：Volta fragment 映射图在这篇

---

## 阶段 5：性能工程——ncu/nsys 定位瓶颈并调优

### 知识点

- [ ] **ncu 优先看的四类指标**：
- Speed of Light：SM % vs Memory %（判断 compute/memory bound 的第一依据）+ Tensor pipe 利用率（MMA 单元是不是在干活——TC GEMM 优化就是把这个推满）
- Memory Workload Analysis：SMEM bank conflicts（`..._pipe_lsu_mem_shared_op_ld/st`）、SMEM 带宽
- Occupancy：寄存器压力——TC kernel 的 fragment 很吃寄存器（acc 8 个起步，双缓冲还要翻倍），occupancy 掉没掉
- Scheduler stats：发呆的 warp 比例（同步开销 / 长延迟依赖）
- [ ] **nsys**：看 kernel 时长占比、对比多次实验、确认没有隐式同步（如 `cudaMemcpy` 的 device sync）混进 benchmark。
- [ ] **TC GEMM 的典型瓶颈排序**（拿到数据后按这个顺序怀疑）：GMEM/SMEM 带宽（K 大时每字节只复用很少次）→ SMEM bank conflict → 同步/流水线气泡 → 寄存器溢出。
- [ ] **Double buffering + cp.async**（sm_80+）：本仓库 kernel 11 的思想直接迁移——上一 tile 计算时预取下一 tile。Ampere 的 `cp.async` 让 GMEM→SMEM 不再经过寄存器，配合 `__pipeline_commit/wait`（或 cuda::memcpy_async）。
- [ ] benchmark 卫生：warmup、多次迭代取中位数、固定频率（锁 `nvidia-smi -lgc` 或至少注意 DVFS 偏差）、`-lineinfo` 不影响性能但让 ncu 能对行号。

### 实战

- [ ] **实战 5.1（性能报告，本计划的结业作品）**：对实战 3.1 的 kernel 用 `ncu --set full` 采样 3–5 个关键尺寸，写一页分析报告：瓶颈是什么、依据是哪些指标、你改了什么、前后对比数据。
- [ ] **实战 5.2**：至少完成一项调优并量化收益，候选：
- SMEM padding 消 bank conflict（kernel 7/8 的功夫）
- cp.async + double buffering 消 K-循环气泡（kernel 11 的功夫）
- BK 16→32 或 warp tile 重排，扫一组配置取最优（kernel 9 autotune 的功夫）
- [ ] **实战 5.3（结业对比）**：最终表格：kernel 6（CUDA Core FP32）、你的 WMMA 最终版、cuBLAS HGEMM，各占 cuBLAS 的百分比。**A100/30 系上认真调优的 WMMA GEMM 达到 cuBLAS 的 60–90% 都是合理结果**；剩下差距来自 WGMMA/TMA/流水线深度这些后面几代硬件才解决的结构问题——这个"差距清单"就是阶段 6 的预习材料。
**GeForce Blackwell 口径警告**：你卡上 FP16+FP32 累加的峰值只有 FP16 累加的一半（如 5090：209.5 vs 419 TFLOPS）——cuBLAS 默认走 FP32 累加，算"达成率 %"时分母必须用 FP32 累加口径的峰值，否则会算出"超过理论峰值"的笑话。

### 自测

1. 你的 kernel 是 compute-bound 还是 memory-bound？用哪个指标下结论？TC 利用率低而 SMEM 带宽满，说明什么？
2. 为什么 double buffering 对 TC GEMM 收益比 CUDA Core 版更大？（提示：MMA 单元延迟更深，喂不饱就空转）

### 参考资料

- Nsight Compute 文档（https://docs.nvidia.com/nsight-compute/）：指标定义
- 本仓库 kernel 7–12：调优手段的 CUDA Core 版原型

---

## 阶段 6：展望——Hopper / Blackwell / CUTLASS（选读，认知层）

> 目标不是会写（那是 CUTLASS/CUDA 12 的世界），而是知道每代解决了前一代的什么痛——这样回看自己 WMMA GEMM 与 cuBLAS 的差距清单，能一一对应上。

### 知识点

- [ ] **WGMMA（Hopper, sm_90a）**：warpgroup 粒度（128 线程 = 4 warp 协作）、**异步**（`wgmma.fence/commit_group/wait_group`）、A 操作数可**直接从 SMEM** 读（不再需要 ldmatrix 中转寄存器）。读一下 PTX 文档的 wgmma 章节感受指令形态即可。
- [ ] **TMA**：基于 tensor descriptor 的批量异步搬运（GMEM→SMEM 不占 warp 指令流），WGMMA 的搭档。你阶段 5 手写的 float4 加载循环，在这代硬件上是一条指令的事。
- [ ] **tcgen05.mma / TMEM / UMMA（Blackwell 数据中心, sm_100a/101a）**：累加器从寄存器文件搬进专用的 **Tensor Memory**——回看阶段 4 你数的那些寄存器占用，这就是为什么。CTA-pair 协作进一步放大 tile。**注意：这些在你 sm_120 的卡上不存在（连 wgmma 都没有），本节全部纯认知**——正因为跑不了，读文档时带着问题读："tcgen05 替 mma.sync 解决了什么？"
- [ ] **你卡的 Blackwell 特性（sm_120 加餐）**：窄精度 FP4/FP6 与 block-scaled（mx/nv 格式）通过**扩展的 mma.sync** 暴露（PTX `mma` 指令新增 kind），CUTLASS 对应 `examples/79_blackwell_geforce_gemm/`。做 CUTLASS 教程时顺手跑一个 FP4/FP8 例子——这是数据中心之外唯一能亲手摸到的 Blackwell 窄精度栈。
- [ ] **CUTLASS 抽象层**（Colfax 系列教程）：跟着教程用 CUTLASS 的 device-level API 写一个 GEMM，感受"层次化模板如何把上面所有原语组织起来"。看懂 `TileShape`/`Stage` 这些参数时，你会发现每个都能对应回本计划阶段 3–5 的某个决定。
- [ ] 结构化稀疏回顾：结合阶段 1 的 2:4 概念，看 CUTLASS/`cublasGemmEx` 的 sparse 接口（`CUBLAS_GEMM_SPARSE`... 具体 flag 查 cuBLAS 文档）。

### 自测

1. 四代编程模型一句话对比：WMMA（同步、warp、寄存器）→ mma.sync（同上但可控）→ WGMMA（异步、warpgroup、A 可直读 SMEM）→ tcgen05（异步、CTA 级、累加器在 TMEM）。
2. 你在阶段 5 的差距清单里每一项，对应哪代硬件/哪个新指令？

### 参考资料

- Colfax Research CUTLASS 系列教程（https://research.colfaxcorp.com/，搜 CUTLASS Tutorial）
- SemiAnalysis 演进文（二刷，此时看 wgmma/TMEM 章节会有完全不同的理解）

---

## 工程组织建议

延续本仓库的结构，实战代码就写在这里：

```
src/kernels/
13_kernel_wmma.cuh          # 阶段 2/3：单 warp 最小版 → 分块完整版
14_kernel_wmma_tuned.cuh    # 阶段 5：调优版（cp.async / padding / sweep）
src/runner.cu                 # 注册 runSgemmWmma / runSgemmWmmaTuned，接进现有 benchmark
```

- **精度切换**：现有 runner 是 FP32 benchmark。TC 版本需要 `__half` 输入路径（生成 half 矩阵、CPU 验证时先转回 float 或写 half 参考实现），benchmark 输出统一换算成 TFLOPS 才可比。
- 每阶段的自测答案不用写下来，但**实战产出的两份文档（阶段 4 反汇编报告、阶段 5 性能报告）值得留在仓库里**，它们是"学过"的证据。

## 附录 A：资料汇总

| 资料 | 用途 | 用在阶段 |
|---|---|---|
| [Programming Tensor Cores in CUDA 9](https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/) (NVIDIA Blog) | WMMA 入门 + Volta fragment 映射图 | 1, 2, 4 |
| CUDA C++ Programming Guide → Warp Matrix Functions | WMMA 权威定义：shape/精度/对齐 | 2, 3 |
| [CUDA Samples: cudaTensorCoreGemm](https://github.com/NVIDIA/CUDA-samples) | 官方最小完整示例 | 2, 3 |
| PTX ISA 文档 → ldmatrix / mma.sync / wgmma | 指令格式与寄存器布局唯一权威 | 4, 6 |
| [SemiAnalysis: Tensor Core Evolution](https://newsletter.semianalysis.com/p/nvidia-tensor-core-evolution-from-volta-to-blackwell) | 演进主线、Hopper/Blackwell 细节 | 1, 6 |
| 各代 GPU Whitepaper | 核对硬件数字 | 1 |
| Colfax CUTLASS 系列教程（https://research.colfaxcorp.com/） | CUTLASS 抽象层 | 6 |
| Nsight Compute / Nsight Systems 文档 | 指标定义 | 5 |
| 本仓库 kernel 5–11 | 迁移原型的 CUDA Core 版 | 3, 5 |

## 附录 B：命令速查

```bash
# 确认硬件架构
nvidia-smi --query-gpu=name,compute_cap --format=csv

# 编译（带行号信息，ncu 需要）
nvcc -arch=sm_XX -lineinfo -O3 wmma_gemm.cu -o wmma_gemm

# SASS 反汇编：数 HMMA / LDSM
cuobjdump --dump-sass wmma_gemm.cu | grep -c "HMMA"
cuobjdump --dump-sass wmma_gemm.cu | grep -c "LDSM"
# 或从 cubin: cuobjdump --dump-sass wmma_gemm.cubin

# ncu 全量采样（注意 --launch-skip 跳过 warmup）
ncu --set full --launch-skip 3 --launch-count 1 ./wmma_gemm

# nsys 时间线
nsys profile -o wmma_report ./wmma_gemm && nsys stats wamma_report.nsys-rep

# WSL2 提示：若 ncu 报无法访问性能计数器，检查驱动版本；SASS 路线不依赖运行，任何机器都能做
```

## 附录 C：术语表

| 术语 | 含义 |
|---|---|
| TC / MAC / FMA | Tensor Core / Multiply-ACcumulate / Fused Multiply-Add（1 MAC = 2 FLOP） |
| fragment | WMMA 的"寄存器 tile"抽象：每线程持有一小撮元素，全 warp 合起来覆盖矩阵 tile |
| ldmatrix (LDSM) | sm_75+ 的 SMEM→寄存器加载指令，产出 MMA 兼容的 fragment 布局，.x1/.x2/.x4/.trans |
| mma.sync | warp 级同步 MMA 指令（PTX），原子 shape m16n8k16 等 |
| HMMA / QGMMA / IMMA | SASS 里 FP16/INT8(Turing)/INT8(Ampere) MMA 指令名 |
| warpgroup | 4 个连续 warp（128 线程），WGMMA 的执行粒度 |
| wgmma.mma_async | Hopper 异步 warpgroup MMA，A 可直读 SMEM（仅 sm_90） |
| TMA / TMEM | Tensor Memory Accelerator（descriptor 批量搬运，sm_90+ 含你的 sm_120）/ Tensor Memory（Blackwell 专用累加器存储，仅数据中心） |
| tcgen05.mma / UMMA | Blackwell 数据中心（sm_100a/101a）的 CTA 级 MMA 指令族 / Unified MMA；**sm_120 不支持** |
| sm_120 | GeForce Blackwell 的 compute capability：沿用 mma.sync 编程模型 + FP4/FP6/block-scale 扩展，无 wgmma/tcgen05/TMEM |
| 2:4 sparsity | 每组 4 权重留 2 个 0 的结构化稀疏，Ampere+ 硬件加速 |
| TF32 | FP32 的范围 + FP16 的尾数精度的 19 位格式，Ampere+ TC 原生支持 |
