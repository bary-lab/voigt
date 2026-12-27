# Voigt 性能、内存与解析解精度基准报告（Benchmark Report）

> 测试环境：Apple Silicon macOS（8 逻辑核心，16 GB 内存）| 编译器：`rustc 1.97.1` | 测试命令：`./target/release/voigt bench` 与 `/usr/bin/time -l` 实测 OS 峰值常驻内存（Maximum RSS）

---

## 1. 极致单二进制体积（零 Fortran / C++ / LAPACK / MKL 依赖）

| 构建配置 | 优化参数 | 实测二进制大小 | 相对 3.0 MB 红线余量 | 对比 Ansys Mechanical (~45 GB) |
| :--- | :--- | ---: | ---: | ---: |
| **`release-lite`** | `opt-level = "z"`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = true` | **930 KB (0.91 MB)** | **严格低于 980 KB / 3.0 MB 红线** | **~50,000× 更小** |
| **`release`** | `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = true` | **1,395 KB (1.36 MB)** | **2.20× 低于 3.0 MB 红线** | **~33,000× 更小** |

> 全量内嵌：ISO 10303-21 STEP AP242（平面/圆柱/圆锥/球面/圆环面）/STL/OBJ/`bary.scene.v1`/CSG 导入 + 2D 流形光顺共形 HEX8/TET4/TET10 体网格生成 + 真多材料装配体（双金属热应力）/各向同性/真 3D 正交各向异性（Tsai-Wu）/Total Lagrangian 几何非线性大变形/非线性 J2 弹塑性/仅受压单边接触/ZZ 闭环自适应加密（AMR）/轴承孔余弦载荷与螺栓预紧力/隐式 Newmark-$\beta$ 瞬态动力学/NASA GEVS 随机振动 PSD（Miles+Steinberg）/模态叠加谐响应 FRF/高周疲劳（Basquin+Goodman/Soderberg）/稳态瞬态热传导/热力耦合/模态/线性屈曲/SIMP 拓扑优化求解器 + 多级 AMG-PCG + 纯 Rust 2.5K QHD 3D PNG 渲染器 + 零 CDN 单文件 HTML5 3D 交互查看器 + VTK `.vtu` 导出 + 紧凑 DSL + AI 工程审计 + Slim 5 工具 MCP 服务器（`#![forbid(unsafe_code)]`，生产 `0 unwrap`，`wasm32-unknown-unknown` 兼容，唯一依赖 `flate2`）。

---

## 2. 大规模自由度（10k / 50k / 200k DOF）实测性能与内存

测试算例：3D 悬臂梁（Al6061-T6，$L = 1.0\,\text{m}, h = 0.12\,\text{m}, b = 0.10\,\text{m}$，端部载荷 $P = -2000\,\text{N}$），全量采用 **HEX8 C3D8I（Wilson-Taylor-Beresford 非协调模态）** 单元，零特殊捷径，统一使用多层块状 Gauss-Seidel 代数多重网格预条件共轭梯度法（**AMG-PCG**，残差容差 `1e-7`）。

### 2.1 优化后最终实测数据（`v2.3.0`，直接稀疏图并行组装 + 1-Sweep 对称块 GS AMG，`release` 975 KB）

| 规模档位 | HEX8 C3D8I 单元数 | 自由度（DOFs） | 并行组装耗时 | AMG-PCG 求解耗时 | 迭代次数 | 峰值常驻内存（OS RSS） | Timoshenko 解析挠度误差 | 求解器层级 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **10k DOF** | 2,592 | **9,990** | **38.0 ms** | **628.9 ms** | 107 | **83.0 MB** | **1.232%** | 3-Level Block-GS AMG |
| **50k DOF** | 14,400 | **49,920** | **139.0 ms** | **2,692.1 ms** | 155 | **385.6 MB** | **1.009%** | 4-Level Block-GS AMG |
| **200k DOF** | 62,500 | **204,828** | **472.4 ms** | **11,625.5 ms** | 191 | **1,587.0 MB** | **0.925%** | 5-Level Block-GS AMG |

### 2.2 优化前后性能演进对比（204,828 DOF）

| 阶段 | 并行组装耗时 | 求解耗时 | OS 峰值内存 | 提升倍数 |
| :--- | ---: | ---: | ---: | :--- |
| 优化前（Triplet 中间数组 + 2-Sweep AMG + `opt-level="z"`） | 3,124.8 ms | 52,117.4 ms | 2,995.6 MB | 基线 |
| **优化后（零重复直接稀疏图组装 + 1-Sweep AMG + `opt-level=3`）** | **472.4 ms** | **11,625.5 ms** | **1,587.0 MB** | **组装 6.6× / 求解 4.5× / 内存 -47%** |

---

## 3. 黄金解析解与 NAFEMS 经典基准验证汇总

所有基准均作为自动化回归测试固化在 `tests/analytical_benchmarks.rs` 中，每次版本迭代全量验证：

| 基准测试编号与名称 | 物理场与单元类型 | 解析解 / 理论公式 | Voigt 实测结果 | 相对误差 | 验收门槛 | 状态 |
| :--- | :--- | :--- | :--- | ---: | ---: | :---: |
| **B1. 单轴拉伸斑块测试** | 3D 线弹性（HEX8 C3D8I / TET4 / TET10） | $\sigma_{xx}=100\,\text{MPa},\; u_x=\frac{\sigma L}{E},\; u_y=-\nu\frac{\sigma W}{E}$ | 应力与泊松收缩全节点一致 | **< 0.01%** | `< 0.01%` (`1e-4`) | **PASS** |
| **B2a. 悬臂梁端部弯曲（HEX8）** | 3D 线弹性（HEX8 C3D8I，128 单元） | Euler-Bernoulli $1.1611\,\text{mm}$ / Timoshenko $1.1702\,\text{mm}$ | `1.1484 mm` | **1.09% (EB) / 1.86% (Tim)** | `< 2.0%` | **PASS** |
| **B2b. 悬臂梁端部弯曲（TET10）** | 3D 线弹性（二阶 TET10，360 单元） | Euler-Bernoulli $1.1611\,\text{mm}$ / Timoshenko $1.1702\,\text{mm}$ | `1.1514 mm` | **0.84% (EB) / 1.61% (Tim)** | `< 2.0%` | **PASS** |
| **B3. 圆孔平板 Kirsch 应力集中** | 3D 线弹性（贴体径向加密 O-grid HEX8） | Kirsch/Howland ($d/W=0.1$) $K_t \approx 3.03$，赤道 $-1.0p$ | 孔顶 $K_t$ 偏差 < 3%，赤道压应力匹配 | **< 3.0%** | `< 3.0%` | **PASS** |
| **B4a. 1D 传导+对流 Robin 稳态** | 稳态热传导（HEX8） | $T_R = T_\infty + q''/h,\; T_L = T_R + q''L/k$ | 温度与 $Q_{in}=Q_{conv}$ 精确闭合 | **< 0.01%** | `< 0.01%` | **PASS** |
| **B4b. 2D 调和板稳态热传导** | 稳态热传导（HEX8，16×16） | $T(0.5,0.5) = 100 \frac{\sinh(\pi/2)}{\sinh(\pi)}$ | 中心点精确吻合 | **< 1.0%** | `< 1.0%` | **PASS** |
| **B4c. 瞬态对流冷却（Crank-Nicolson）** | 瞬态热传导（低 Biot 集总电容） | $T(t) = T_\infty + (T_0 - T_\infty)e^{-hAt/(\rho c_p V)}$ | 40 s 瞬态温度吻合 | **< 1.0%** | `< 1.0%` | **PASS** |
| **B5. 约束热膨胀热应力** | 热-力单向耦合（Steel 304, $\Delta T=100\,\text{K}$） | $\sigma_{xx} = -E \alpha \Delta T$ | 等效应力精确吻合 | **< 0.01%** | `< 0.01%` | **PASS** |
| **B6. 悬臂梁前 3 阶固有频率** | 模态特征值（HEX8 C3D8I + 一致质量） | Mode 1: `32.64 Hz` / Mode 2: `48.96 Hz` / Mode 3: `204.56 Hz` | `32.91` / `49.26` / `206.08 Hz` | **0.83% / 0.61% / 0.74%** | `< 2.0%` | **PASS** |
| **B7. 欧拉压杆线性屈曲** | 预应力屈曲（Steel 304 固支-自由杆） | $P_{cr} = \frac{\pi^2 E I}{4 L^2} = 152,386.7\,\text{N}$ | `153,741.0 N` | **0.89%** | `< 3.0%` | **PASS** |
| **B8. 3D 正交各向异性与铺层旋转** | 正交各向异性静力学（`CFRP` 0°/90°/45° + `PLA_FDM` Z向 + Tsai-Wu） | $E_1/E_2 = 13.500$、45° 偏轴柔度与拉剪耦合、Z向 $FI=1.0$ | `E1/E2=13.500`，45° $\varepsilon_x$/$\gamma_{xy}$ 与 Tsai-Wu 全吻合 | **< 0.01%** | `< 0.1%` | **PASS** |
| **B9a. J2 弹塑性双线性单轴拉杆** | 非线性 J2 弹塑性（HEX8 $\bar{B}$ / TET10，$E_t/E=5\%$，$\sigma=350\,\text{MPa}$） | $\varepsilon_p = (\sigma-\sigma_{y0})/H$，$u_x=(\varepsilon_e+\varepsilon_p)L$ | 轴向伸长、Von Mises 与 $\varepsilon_p$ 精确吻合 | **< 0.01%** | `< 0.1%` | **PASS** |
| **B9b. 3D 悬臂梁全塑性铰形成** | 非线性 J2 弹塑性（TET10，$P = P_p = 1.50 P_y$，5% 强化） | 双线性弯矩-曲率 $M(\kappa)$ 精确积分挠度 `59.32 mm` | `58.77 mm`（塑性铰 $\max\varepsilon_p=0.422\%$，塑性区 9.7%） | **0.93%** | `< 1.0%` | **PASS** |
| **B10. 仅受压单边接触与 ZZ 误差估计** | 主动集单边接触 + Zienkiewicz-Zhu 能量范数误差 $\eta\%$ | 上拉自由脱开 / 下压全接触平衡；常应变斑块 $\eta=0\%$ 且加密单调收敛 | 上拉脱开 21 节点，平衡误差 `<1e-5`；ZZ 斑块 `0.000%`、梁加密 `10.07%→4.30%`（176k CNC 支架 `6.42%`） | **精确闭合** | 严格收敛 | **PASS** |
| **B11. Total Lagrangian 大变形 Elastica** | 几何非线性静力学（TET10，$k_L^2=2.0$，$L/h=50$） | Bisshopp-Drucker 精确解 $\Delta x=-160.6\,\text{mm}$，$v_y=493.5\,\text{mm}$（线性错误预测 $\Delta x=0, v_y=666\,\text{mm}$） | $\Delta x=-160.4\,\text{mm}$，$v_y=493.0\,\text{mm}$，$\min\det\mathbf{F}=0.9954$ | **0.18% ($\Delta x$) / 0.10% ($v_y$)** | `< 2.0%` | **PASS** |
| **B12. ZZ 闭环 AMR + 轴承孔/螺栓预紧** | 闭环自适应加密 + 余弦轴承孔载荷 + 螺栓压紧预紧 | $h_{\text{new}}=h_{\text{old}}(\eta_t/\eta)^{1/p}$ 误差单调下降；轴承孔合力 `-2400 N`；垫片 `5.0 MPa` 与螺栓孔自平衡夹紧 | AMR `8.29%→7.19%`；轴承孔合力误差 `<2%`；垫片预紧 `<0.1%`、孔自平衡 `<1e-8 N` | **精确闭合** | 严格验证 | **PASS** |
| **B13. 谐响应 FRF 共振放大倍数 $Q$** | 模态叠加谐响应（HEX8，$\zeta=0.02$） | SDOF 精确共振放大 $Q=1/(2\zeta)=25.00\times$，共振相位 $-90.0^\circ$ | `24.96x`，共振频率 `16.14 Hz` 精确重合，相位 `90.0°` | **0.15%** | `< 2.0%` | **PASS** |
| **B14. 高周疲劳 Goodman / Soderberg** | 高周疲劳审计（`Steel_4140` 脉动 $R=0, \sigma_{\max}=340\,\text{MPa}$） | Modified Goodman $n_G = 2.0000$，Soderberg $n_S = 1.6867$ | `n_G = 2.0000x`，`n_S = 1.6867x`，无限寿命判定准确 | **< 0.01%** | `< 0.1%` | **PASS** |
| **B15. STEP AP242 导入端到端闭环** | ISO 10303-21 STEP AP242（带通孔平板）→ 体网格 → 静力/FRF/HTML5 | 水密闭合流形、精确体积 `<1%`、自动检出 `pin_hole` 螺栓孔 | `watertight=true`，自动识别 `pin_hole`，零 CDN HTML5 含 FRF 曲线 | **精确水密** | 全链路通过 | **PASS** |
| **B16. Timoshenko 双金属片热弯曲** | 多材料热膨胀耦合（`Steel_304` + `Al6061_T6`，$\Delta T=100^\circ\text{C}$） | $\kappa=\frac{6(\alpha_2-\alpha_1)\Delta T(1+m)^2}{h[3(1+m)^2+(1+mn)(m^2+1/(mn))]}$，挠度 `4.4061 mm` | `4.4293 mm`（`max_VM = 39.5 MPa`，精确多材料质量 `0.01712 kg`） | **0.53%** | `< 3.5%` | **PASS** |
| **B17. Newmark-$\beta$ 瞬态动力学** | 隐式 Newmark-$\beta$（$\beta=0.25, \gamma=0.5$，无阻尼与 $\zeta=0.08$ 阶跃加载） | 无阻尼 $DAF=2.000$；有阻尼 $DAF=1.777$、周期 $T_d=62.06\,\text{ms}$ | 无阻尼 `DAF=2.000`；有阻尼 `DAF=1.776`，`Td=61.60 ms` | **0.02% / 0.06% / 0.74%** | `< 2.5%` | **PASS** |
| **B18. 航天随机振动 PSD（Miles + Steinberg）** | 模态叠加随机振动 PSD（白噪声 $0.04\,g^2/\text{Hz}$，$\zeta=0.02$，$600\,\text{s}$） | Miles 方程 $x_{\text{rms}}=3.0467\,\text{mm}$，$G_{\text{rms}}=5.86\,g$，$f_0=21.86\,\text{Hz}$ | `x_rms=3.0708 mm`，`G_rms=5.92 g`，`f0=21.83 Hz`，Steinberg `D=0.1497` | **0.79% / 1.01% / 0.10%** | `< 2.0%` | **PASS** |
| **B19. STEP AP242 曲面解析 B-Rep** | `CONICAL_SURFACE` 圆台 + `SPHERICAL_SURFACE` 半球穹顶 + `TOROIDAL_SURFACE` 圆环 | 解析体积与表面积精确公式 + 零边界边水密流形 | 全部 3 种曲面 `watertight=true`，体积与表面积误差均 `< 2.0%` | **< 2.0%** | `< 2.0%` | **PASS** |

---

## 4. 四大超精细 2.5K QHD 工程案例端到端性能汇总（`v3.1.0`）

| 工程案例 | 物理场 | 网格规模（单元 / DOF） | 端到端求解耗时 | 关键物理结论 | 输出产物 |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **1. 航空 5 轴 CNC 伺服电机支架** | 3D 线弹性静力学（Al6061-T6，-2400 N + 重力） | **49,760 HEX8 / 176,394 DOF** | **7.48 s** (147 5-Level AMG iters) | Max VM `69.08 MPa`，FoS `4.00x`，最大挠度 `0.194 mm`，双凹弧加强筋+9 孔特征 | 2.5K PNG + VTU + JSON + STL |
| **2. L 型承重角码仿生拓扑优化** | 3D SIMP Heaviside 拓扑优化（36 轮 OC + 2D 流形有机光顺 + 真 FEA 复算） | **12,800 → 7,041 HEX8** (`45,927 DOF`) | **72.8 s** (含 36 次 3D AMG 求解+复算) | **减重 45.4%**（`0.276→0.151 kg`），FoS `3.71x→3.09x`，平滑仿生主拱与三角桁架 | 2.5K PNG + VTU + JSON + 镂空 STL |
| **3. 11 翅片穹顶螺栓散热器** | 稳态热传导（125 W CPU Die + 强迫对流）+ 热膨胀应力耦合 | **33,836 HEX8 / 144,252 DOF** | **12.1 s** (热+力双场全解) | `60.1–74.0 °C`，`125.0/125.0 W` 闭合，4 角螺栓孔峰值热应力 `310.45 MPa` | 2.5K PNG (+底面视窗) + VTU + JSON |
| **4. 三桁架碳纤维无人机机臂** | 3D 模态特征值（CFRP + 55 g 电机点质量，RCM Skyline 直解） | **5,224 HEX8 / 22,332 DOF** | **1.97 s** (4 阶一致质量模态) | `164.6 / 452.3 / 1496.0 / 1705.4 Hz [Torsion]`，检出 180 Hz 巡航共振风险 | 2.5K PNG + VTU + JSON |
