# Voigt `v2.5.0`

[English](./README.md) | **简体中文** | [竞品分析](./COMPETITOR_ANALYSIS.md) | [性能基准报告](./BENCHMARK_REPORT.md) | [本地迭代日志](./ITERATION_LOG.md)

**仅 `719 KB`（`0.70 MB`）的纯 Rust 零依赖 AI 原生无头 3D 有限元（FEA）多物理场仿真引擎——覆盖 3D 线弹性结构应力、稳态/瞬态热传导、热-力耦合、固有频率模态、线性屈曲与 3D SIMP 拓扑优化。**

> 专为 3D 打印功能件、CNC 机械零件、散热器、无人机与机器人结构验证而生，以单个 `< 1 MB` 二进制替代动辄 20–50 GB 的 Ansys / COMSOL 与脆弱的 Fortran/LAPACK 工具链，一站式打通 **STL / OBJ / `bary.scene.v1` / 参数化 CSG → 共形 3D 体网格 → 真稀疏矩阵多线程 AMG-PCG 求解 → 出版级高清 PNG 工程云图 + ParaView `.vtu` + AI 定量工程审计** 全链路。

---

## 核心特性

- **极致轻量化单二进制（`release-lite` 719 KB / `release` 975 KB）**：100% 纯 Rust 实现，**零 Fortran、零 C++、零 BLAS/LAPACK/MKL/PETSc/JVM 系统依赖**，毫秒级启动。
- **严谨有限元数学与物理内核**：
  - 支持 **HEX8 C3D8I**（Wilson-Taylor-Beresford 非协调模态单元级静态凝聚，彻底消除弯曲剪切锁死并通过 3D 斑块测试）、**TET4** 与二阶 **TET10**（`C3D10`，4 点精确刚度积分 / 11 点一致质量 / HRZ 正定集中质量）。
  - 内置 **11 种工程材料库**（`Al6061_T6`、`Al7075_T6`、`Steel_304`、`Steel_4140`、`Ti_6Al_4V`、`Copper_C110`、`CFRP`、`PLA`、`PETG`、`ABS`、`Nylon_PA12`）。
  - **直接稀疏图并行组装 + 多层块状 Gauss-Seidel 代数多重网格预条件共轭梯度（AMG-PCG）** + `IC(0)` + `RCM Skyline LDL^T` 精确直解 + BFS 非连通体与刚体欠约束奇异检测。
- **全套多物理场求解能力**：
  - **3D 线弹性静力学**：Von Mises 等效应力、主应力、最小安全系数、面力/压强/重力/螺栓孔加载。
  - **稳态/瞬态热传导与热-力耦合**：固定温度、总功率/热通量、精确一致面积分对流 Robin 边界、Backward Euler / Crank-Nicolson 瞬态步进，以及热膨胀应力单向耦合。
  - **固有频率模态与线性屈曲**：$M$-范数归一化 Bathe 逆子空间迭代（支持末端附加集中质量如无人机电机）、自动扭转/弯曲振型识别器、以及欧拉几何刚度线性屈曲。
  - **3D SIMP 拓扑优化**：Bourdin 密度过滤 + Wang-Lazarov-Sigmund Heaviside $\beta$-延拓 0/1 投影 + OC 二分体积约束 + 传力路径连通性保障提取 + 镂空实体真物理复算与 `.stl` 导出。
- **内置纯 Rust 3D 科学渲染与 ParaView 导出**：像素级科学色标（**Turbo / Viridis / Inferno / Jet**）、双光源 Phong 着色、N 倍放大变形与变形前幽灵线框对比、抗锯齿 CAD 矢量工程字体、带屈服限标记色标与 3D 精准投影最大应力标注箭头，同时支持标准 `.vtu` / `.json` / `.stl` 导出。
- **AI 原生闭环**：紧凑 `.vgt` 声明式仿真 DSL（支持语义面/螺栓孔锚点如 `fix(face="left")`、`load(face="top_hole", force=[0, -500N, 0])`）、确定性 `eval` 结构工程审计器（定量壁厚增量、圆角半径、散热增益、避频加高与免改模换材对比表），以及 **Slim 5 工具 JSON-RPC 2.0 MCP 服务器**（`voigt mcp`）。

---

## 四大真实工程案例（均为 Voigt 纯 Rust 实时求解与渲染原图）

### 1. CNC 6061-T6 伺服电机悬臂支架（22,284 DOF，3 级 AMG-PCG 仅 1.90 s 收敛）
![CNC 伺服电机悬臂支架应力云图与变形对比](./examples/out/01_cnc_servo_bracket.png)

### 2. L 型承重角码 3D SIMP 拓扑优化（自主减重 44.9%，镂空复算安全系数 6.26x）
![L 型承重角码拓扑优化减重 45% 前后对比](./examples/out/02_l_bracket_topopt.png)

### 3. 7 翅片铝合金散热器稳态热传导 + 热膨胀应力耦合（54,219 DOF，85.0 W 能量闭合）
![7 翅片铝合金散热器热传导与热应力耦合云图](./examples/out/03_finned_heatsink_thermal.png)

### 4. 四轴碳纤维无人机机臂共振模态图谱（755 ms 求解前 4 阶，检出 180 Hz 巡航共振风险与 Mode 4 扭转）
![四轴碳纤维无人机机臂四阶模态振型图谱](./examples/out/04_drone_arm_modal.png)

---

## 黄金解析解精度与大规模压测结果

全部解析解基准固化于 `tests/analytical_benchmarks.rs`，混沌边界测试固化于 `tests/chaos_hardening.rs`（39/39 全绿）：

| 规模档位（HEX8 C3D8I 悬臂梁） | 单元数 | 自由度（DOFs） | 并行组装 | AMG-PCG 求解 | 迭代步 | OS 峰值内存 | Timoshenko 误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10k DOF** | 2,592 | 9,990 | **38.0 ms** | **0.63 s** | 107 | 83 MB | **1.232%** |
| **50k DOF** | 14,400 | 49,920 | **139.0 ms** | **2.69 s** | 155 | 386 MB | **1.009%** |
| **200k DOF** | 62,500 | 204,828 | **472.4 ms** | **11.63 s** | 191 | 1,587 MB | **0.925%** |

详细对比与全部 10 项 NAFEMS/解析解误差数据请参阅 [BENCHMARK_REPORT.md](./BENCHMARK_REPORT.md)。

---

## 快速上手

```bash
# 编译单二进制（release-lite 仅 719 KB，release 仅 975 KB）
cargo build --profile release-lite
cargo build --release

# 一键运行紧凑仿真 DSL 并导出高清 PNG + ParaView VTU + JSON + STL
./target/release/voigt run examples/01_cnc_servo_bracket.vgt \
  --out-png bracket.png --out-vtu bracket.vtu --out-json bracket.json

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
