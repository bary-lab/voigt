# Voigt `v3.6.2`

[English](./README.md) | **简体中文** | [竞品分析](./COMPETITOR_ANALYSIS.md) | [性能基准报告](./BENCHMARK_REPORT.md) | [本地迭代日志](./ITERATION_LOG.md)

**仅 `962 KB`（`0.94 MB`）的 `#![forbid(unsafe_code)]` 纯 Rust 零生产 `unwrap`、支持 `wasm32-unknown-unknown`、单依赖（`flate2`）AI 原生无头 3D 有限元（FEA）多物理场与非线性仿真引擎——完整支持 ISO 10303-21 STEP AP242 曲面 CAD 原生导入（平面/圆柱/圆锥/球面/圆环面）、真多材料装配体（双金属热膨胀失配应力）、各向同性与真 3D 正交各向异性复合材料静力学（Tsai-Wu）、共享刚度矩阵多工况包络分析、Total Lagrangian 几何非线性大变形、非线性 J2 弹塑性、仅受压单边接触、ZZ 闭环自适应网格加密（AMR）、轴承孔余弦载荷/螺栓预紧/高速离心体积力/静水压力载荷、按边界锚点 6 自由度支反力与支反力矩审计、隐式 Newmark-$\beta$ 瞬态结构动力学、航天级随机振动 PSD（NASA GEVS / MIL-STD-810 + Miles 方程 + Steinberg 三频段疲劳）、模态叠加谐响应（Harmonic FRF）、高周疲劳寿命（Basquin S-N + Goodman/Soderberg）、稳态/瞬态热传导与热力耦合、模态/屈曲、3D SIMP 拓扑优化与零 CDN 交互式 HTML5 3D 云图查看器。**

> 专为 3D 打印功能件、航空 5 轴 CNC 机械零件、精密散热器、无人机与机器人结构验证而生，以单个 `< 1 MB` 二进制替代动辄 20–50 GB 的 Ansys / COMSOL 与脆弱的 Fortran/LAPACK 工具链，一站式打通 **STL / OBJ / `bary.scene.v1` / 参数化 CSG → 2D 流形光顺共形 3D 体网格 → 真稀疏矩阵多线程 AMG-PCG 求解 → 影视级 2.5K QHD（2400×1440，2×2 SSAA + SSAO）工程云图 + ParaView `.vtu` + AI 定量工程审计** 全链路。

---

## 核心特性

- **极致轻量化单二进制（`release-lite` 962 KB / `release` 1.41 MB）+ WASM32 库级编译**：编译期强制 **`#![forbid(unsafe_code)]`**，生产代码 **0 `.unwrap()/.expect()`**，唯一外部依赖 `flate2`，**零 Fortran、零 C++、零 BLAS/LAPACK/MKL/PETSc/JVM 系统依赖**，全平台（macOS arm64 / Linux x86_64 / Windows x86_64）毫秒级启动，且库目标直接通过 **`wasm32-unknown-unknown`** 无警告编译（可运行于浏览器与边缘沙盒）。
- **原生 ISO 10303-21 STEP AP242 曲面 CAD 解析导入（`geometry: step("part.stp")`）与真多材料装配体（`region(box=[...], material=...)`）**：纯 Rust 零新增依赖解析 **平面（`PLANE`）、圆柱（`CYLINDRICAL_SURFACE`）、圆锥（`CONICAL_SURFACE`）、球面（`SPHERICAL_SURFACE`）与圆环面（`TOROIDAL_SURFACE`）** 五类解析 B-Rep 实体，覆盖 95% 以上工业 CNC STEP 模型，水密缝合并自动检出螺栓孔锚点；同时支持按单元分配多材料属性，全求解器通用。
- **严谨有限元数学与物理内核**：
  - 支持 **HEX8 C3D8I**（Wilson-Taylor-Beresford 非协调模态单元级静态凝聚，彻底消除弯曲剪切锁死并通过 3D 斑块测试）、**HEX8 $\bar{B}$**（选择性缩减体积积分消除不可压缩塑性体积锁死）、**TET4** 与二阶 **TET10**（`C3D10`，4 点精确刚度积分 / 11 点一致质量 / HRZ 正定集中质量）。
  - 内置 **14 种工程材料库**，完整支持**真 3D 正交各向异性弹性本构与 3D Tsai-Wu 复合材料失效准则**：包含单向 `CFRP`（$E_1=135\text{ GPa}, E_2=10\text{ GPa}$）、编织 `CFRP_Woven`、各向异性 3D 打印 `PLA_FDM` / `PETG_FDM`（真实建模层间 Z 向弱刚度与弱层间强度），支持任意 3D 纤维/铺层角度旋转（$C_{\text{global}} = T_\varepsilon^T C_{\text{local}} T_\varepsilon$）。
  - **直接稀疏图并行组装 + 多层块状 Gauss-Seidel 代数多重网格预条件共轭梯度（AMG-PCG）** + `IC(0)` + `RCM Skyline LDL^T` 精确直解 + BFS 非连通体与刚体欠约束奇异检测。
- **全套非线性与多物理场求解能力**：
  - **3D 线弹性、正交各向异性与多工况包络静力学**：Von Mises 等效应力、主应力、**3D Tsai-Wu 失效指数与强度比（FoS）**、**Zienkiewicz-Zhu（ZZ）离散误差估计 $\eta\%$**、**闭环自适应网格加密（`adaptive(target_error=5%, max_iters=2)`）**、**多工况包络分析（`loadcase "cruise" { ... }` 一次组装 $\mathbf{K}$ 并复用 AMG/IC0/LDLT 求解全工况自动定位最危险主导工况）**、**余弦分布圆柱轴承孔载荷（`bearing_load`）**、**螺栓轴向预紧力（`bolt_preload`）**、**一致离心旋转体积载荷（`spin`）**、**线性变化静水压力载荷（`hydrostatic(face="...", density=1000, surface=0.5m)`）** 与 **按边界锚点 6 自由度支反力与力矩审计（`[Fx, Fy, Fz, Mx, My, Mz]`）**。
  - **Total Lagrangian 几何非线性大变形静力学求解器（`solve: nonlinear_static(steps=10)`）**：精确变形梯度 $\mathbf{F}=\mathbf{I}+\nabla_0\mathbf{u}$、Green-Lagrange 应变 $\mathbf{E}=\frac{1}{2}(\mathbf{F}^T\mathbf{F}-\mathbf{I})$、Saint Venant-Kirchhoff 第二 Piola-Kirchhoff 应力 $\mathbf{S}=\mathbf{C}:\mathbf{E}$（兼容各向同性与 3D 正交各向异性）、真实 Cauchy 应力 $\boldsymbol{\sigma}=\frac{1}{J}\mathbf{F}\mathbf{S}\mathbf{F}^T$ 与精确切线刚度 $\mathbf{K}_T=\mathbf{K}_0+\mathbf{K}_L+\mathbf{K}_\sigma$。
  - **非线性 J2 弹塑性静力学求解器（`solve: plastic(steps=10, hardening=0.05)`）**：增量加载步 + 自动步长二分回退、精确 3D 径向回归塑性映射、各向同性线性强化（$H$ / $E_t/E$）、一致算法弹塑性切线模量 $C^{\text{ep}}$，输出等效塑性应变 $\varepsilon_p$ 至 JSON / VTU / 2.5K PNG 与 AI 工程审计。
  - **仅受压单边接触支座（`support(face="...", mode="compression_only")`）**：主动集 Signorini 罚函数迭代接触——受压节点承担支反力、受拉节点自由脱开，专为螺栓底座与搁置支架设计。
  - **稳态/瞬态热传导与热-力耦合**：固定温度、总功率/热通量、精确一致面积分对流 Robin 边界、Backward Euler / Crank-Nicolson 瞬态步进，以及热膨胀应力单向耦合。
  - **固有频率模态、隐式 Newmark-$\beta$ 瞬态动力学（`solve: transient_dynamic(...)`）、航天随机振动 PSD（`solve: random_vibration(...)`）、谐响应 FRF（`solve: harmonic(...)`）与线性屈曲**：$M$-范数归一化 Bathe 逆子空间迭代、**无条件稳定隐式 Newmark-$\beta$ 瞬态动力学**（Rayleigh 阻尼 + 预分解 $\mathbf{K}_{\text{eff}}$ + HTML5 时程曲线）、**NASA GEVS / MIL-STD-810 模态叠加随机振动 PSD**（双对数分段基础加速度谱、精确模态参与因子 $\Gamma_k$、跨模态精确 1σ/3σ 位移/$G_{\text{rms}}$/多轴 Von Mises RMS 应力、**Steinberg 三频段随机疲劳损伤** 1σ 68.3% / 2σ 27.1% / 3σ 4.33% 与 HTML5 双对数 PSD 曲线）、谐响应扫频与欧拉线性屈曲。
  - **高周疲劳寿命与安全系数审计（`fatigue(cycles=1e6, R=-1)`）**：内置 14 种材料耐久极限 $S_e$、Basquin S-N 寿命预测 $N_f$ 与 **Modified Goodman / Soderberg** 疲劳安全系数。
  - **3D SIMP 拓扑优化**：Bourdin 密度过滤 + Wang-Lazarov-Sigmund Heaviside $\beta$-延拓 0/1 投影 + OC 二分体积约束 + 传力路径连通性保障提取 + 镂空实体真物理复算与 `.stl` 导出。
- **内置纯 Rust 2.5K QHD 影视级 3D 渲染、零 CDN 单文件 HTML5 3D 交互查看器（`--out-html`）与 ParaView 导出**：**2×2 超采样抗锯齿（SSAA）**、折痕感知平滑顶点 Phong 着色、Fresnel 边缘光、多线程 **16-Tap Vogel-Disk 屏幕空间环境光遮蔽（SSAO）**、像素级科学色标（**Turbo / Viridis / Bright-Floor Inferno / Jet**），并支持一键导出离线交互式单文件 HTML5 3D 浏览器（鼠标拖拽旋转/滚轮缩放/色标切换/变形放大滑块/网格线框/热点定位与 FoS/ZZ HUD），同时支持标准 `.vtu` / `.json` / `.stl` 导出。
- **AI 原生闭环**：紧凑 `.vgt` 声明式仿真 DSL（支持语义面/螺栓孔锚点如 `fix(face="left")`、`fix(face="bolt_holes")`、`heat_power(face="cpu_die", power=125W)`、`load(face="top_hole", force=[0, -2400N, 0])`）、确定性 `eval` 结构工程审计器（定量壁厚增量、圆角半径、散热增益、避频加高与免改模换材对比表），以及 **Slim 5 工具 JSON-RPC 2.0 MCP 服务器**（`voigt mcp`）。

---

## 四大超精细 2.5K QHD 真实工程案例（均为 Voigt 纯 Rust 实时求解与渲染原图）

### 1. 航空 5 轴 CNC 6061-T6 伺服电机支架（49,760 HEX8 / 176,394 DOFs，5 级 AMG-PCG 7.48 s 收敛，附侧视变形小窗）
![航空 5 轴 CNC 伺服电机支架应力云图与变形对比](./examples/out/01_cnc_servo_bracket.png)

### 2. L 型承重角码高精度 3D SIMP 仿生拓扑优化（12,800 → 7,041 单元，减重 45.4%，2D 流形有机光顺 + 真 FEA 复算 FoS 3.09x）
![L 型承重角码仿生拓扑优化减重 45.4% 前后对比](./examples/out/02_l_bracket_topopt.png)

### 3. 11 翅片穹顶螺栓 CPU 散热器稳态热传导 + 热膨胀应力耦合（33,836 HEX8 / 144,252 DOFs，12.1 s，125 W 闭合 + 底面芯片视窗）
![11 翅片穹顶 CPU 散热器热传导与热应力耦合云图](./examples/out/03_finned_heatsink_thermal.png)

### 4. 三桁架碳纤维无人机机臂共振模态图谱（22,332 DOFs 仅 1.97 s 求解前 4 阶，精准检出 180 Hz 巡航共振风险与 Mode 4 扭转）
![三桁架碳纤维无人机机臂四阶模态振型图谱](./examples/out/04_drone_arm_modal.png)

---

## 黄金解析解精度与大规模压测结果

全部解析解与非线性基准固化于 `tests/analytical_benchmarks.rs`，混沌边界测试固化于 `tests/chaos_hardening.rs`（**60/60 全绿**）：

| 规模档位（HEX8 C3D8I 悬臂梁） | 单元数 | 自由度（DOFs） | 并行组装 | AMG-PCG 求解 | 迭代步 | OS 峰值内存 | Timoshenko 误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10k DOF** | 2,592 | 9,990 | **38.0 ms** | **0.63 s** | 107 | 83 MB | **1.232%** |
| **50k DOF** | 14,400 | 49,920 | **139.0 ms** | **2.69 s** | 155 | 386 MB | **1.009%** |
| **200k DOF** | 62,500 | 204,828 | **472.4 ms** | **11.63 s** | 191 | 1,587 MB | **0.925%** |

详细对比与全部 24 项 NAFEMS/解析解/非线性/多材料/瞬态动力学/随机振动/谐响应/疲劳/STEP 曲面误差数据请参阅 [BENCHMARK_REPORT.md](./BENCHMARK_REPORT.md)。

---

## 快速上手

```bash
# 编译单二进制（release-lite 仅 962 KB，release 仅 1.41 MB）或 WASM32 库
cargo build --profile release-lite
cargo build --release
cargo check --lib --target wasm32-unknown-unknown

# 一键运行紧凑仿真 DSL 并导出高清 PNG + 交互式 HTML5 3D 查看器 + ParaView VTU + JSON + STL
./target/release/voigt run examples/01_cnc_servo_bracket.vgt \
  --out-png bracket.png --out-html bracket.html --out-vtu bracket.vtu --out-json bracket.json

# 运行 AI 工程结构审计与定量改型建议
./target/release/voigt eval examples/01_cnc_servo_bracket.vgt

# 运行 10k / 50k / 200k DOF 大规模性能与精度基准测试
./target/release/voigt bench all

# 启动 Slim 5 工具 JSON-RPC 2.0 MCP 服务器（供 AI Agent 直接调用）
./target/release/voigt mcp
```

---

## 开源协议

MIT
