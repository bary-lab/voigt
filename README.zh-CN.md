# Voigt `v3.6.28`

[English](./README.md) | **简体中文** | [竞品分析](./COMPETITOR_ANALYSIS.md) | [性能基准报告](./BENCHMARK_REPORT.md) | [本地迭代日志](./ITERATION_LOG.md)

**仅 `1,124 KB`（`1.10 MiB`）的 `#![forbid(unsafe_code)]` 纯 Rust 零生产 `unwrap`、零 `HashMap`/`hashbrown`、支持 `wasm32-unknown-unknown`（内置零文件 I/O `wasm_api`）、单依赖（`flate2`）AI 原生无头 3D 有限元（FEA）多物理场与非线性仿真引擎——完整支持 ISO 10303-21 STEP AP242 曲面 CAD 原生导入（平面/圆柱/圆锥/球面/圆环面）、真 3D 多材料分区实体耦合（`material_region(box=[...], material=...)`，含逐单元各自屈服强度安全系数、各区体积/质量/峰值应力审计、双金属热膨胀失配应力与 VTU `MaterialId` 导出）、经典层合板理论（CLT）ABD 复合材料铺层均质化与逐层 Tsai-Wu 首层失效（FPF）审计、各向同性与真 3D 正交各向异性复合材料静力学、6 自由度接口超单元等效柔度与刚度矩阵提取（$\mathbf{C}_{6\times 6}, \mathbf{K}_{6\times 6}$ / `solve: stiffness`）、共享刚度矩阵多工况包络分析、非零强制位移边界条件（`disp()`）、3D FEA 切割边界子模型分析（`submodel()`）、螺栓孔承压与双面剪切撕裂余量审计（`bolt_joints`）、经典赫兹弹性接触力学与次表面最大剪应力点蚀/屈服审计（`hertz(type=sphere|cylinder|pin_in_hole)`）、ASME VIII 3D 应力线性化（SCL）、线弹性断裂力学（LEFM $K_I / K_{Ic}$ 与自适应 RK4 Paris 疲劳裂纹扩展损伤容限审计）、Total Lagrangian 几何非线性大变形与 3D 可压缩 Neo-Hookean / 两参数 Mooney-Rivlin 超弹性橡胶有限变形求解器（`solve: hyperelastic(model=mooney_rivlin, c10=..., c01=...)`）、非线性 J2 弹塑性、高温 3D Arrhenius-Norton 幂律蠕变与应力松弛及 Larson-Miller 持久断裂寿命审计（`creep()`）、三场耦合 3D 电-热-结构焦耳热多物理场（`voltage()`/`current()`/`solve: joule_heating`）、3D 压电力-电全双向耦合有限元（`PZT_5H`/`PZT_4`/`PVDF`、`electrode()`、`solve: piezo(poling=z)`——逆压电致动自由行程与阻挡力、正压电浮空电极开路传感电压 $V_{\text{oc}}$、电容、$k_{\text{eff}}$ 与退极化预警 `PIEZO_DEPOLING_RISK`）、3D 声学亥姆霍兹腔体共振模态（`pressure_release()`/`solve: acoustic`）、3D 多孔介质达西渗流与 Terzaghi 管涌安全审计（`fluid_pressure()`/`flow_rate()`/`solve: darcy`）、3D Biot 多孔弹性流-固耦合与 Terzaghi 瞬态固结沉降（`solve: poroelastic(biot_alpha=0.8, ...)`，精确区分 Terzaghi 有效骨架应力 $\boldsymbol{\sigma}'$ 与总 Cauchy 应力 $\boldsymbol{\sigma}'-\alpha_B p\mathbf{I}$ 并输出精确固结度曲线 $U(T_v)$）、3D Fick 物质扩散与化学膨胀/锂电池嵌锂扩散应力耦合求解器（`concentration()`/`species_flux()`/`solve: diffusion(...)`，精确恒流质量守恒、Prussin 自由板与侧限电极 DIS 及 `DIFFUSION_STRESS_RISK` 审计）、3D 非线性无摩擦增广拉格朗日单边接触力学求解器（`contact_plane(point=..., normal=..., gap=...)` / `contact_plane(face=..., gap=...)` + `solve: contact(...)`，严格满足 Signorini-Kuhn-Tucker 互补条件 $g_i\ge 0, \lambda_i\le 0, \lambda_i g_i=0$、残余穿透 $10^{-19}\text{ m}$、局部接触自动分离零粘附与 `CONTACT_PENETRATION_RISK`/`CONTACT_STRESS_RISK` 审计）、仅受压单边支座、Winkler 弹性地基/表面弹簧支座、ZZ 闭环自适应网格加密（AMR）、轴承孔余弦载荷/螺栓预紧/高速离心体积力/静水压力载荷、按边界锚点 6 自由度支反力与力矩审计、预应力/应力刚化模态分析与三轴有效模态质量 90% 充分性审计、3D 旋转机械转子动力学坎贝尔图与 1X/2X 临界转速求解器（`solve: campbell(...)`，精确计入离心应力刚化 $\mathbf{K}_G(\Omega)$ 与 3D 旋转软化 $-\Omega^2\mathbf{M}_\perp$、API 617 $\pm 15\%$ `CRITICAL_SPEED_PROXIMITY` 隔离裕度审计与内联 Campbell 图 SVG）、抗震/航天冲击响应谱分析（SRSS 与 Der Kiureghian CQC）、隐式 Newmark-$\beta$ 瞬态结构动力学、航天/军工随机振动 PSD 与频域疲劳寿命求解器（NASA GEVS / MIL-STD-810H + Miles 方程 + 谱矩 $m_0..m_4$ + Steinberg 三带法 / 窄带 Rayleigh / Dirlik 1985 宽带雨流疲劳）、模态叠加谐响应（Harmonic FRF）、高周疲劳寿命（Basquin S-N + Goodman/Soderberg）、稳态/瞬态与真 3D 正交各向异性导热（`kx, ky, kz`）+ 非线性 Stefan-Boltzmann 热辐射（Newton-Raphson）、稳态热-力耦合与 3D 瞬态热冲击热-结构耦合求解器（`solve: thermal_shock(...)`、毕渥数/热梯度/热冲击放大倍数与 `THERMAL_SHOCK_RISK` 审计）、模态/屈曲、3D SIMP 拓扑优化、CNC 参数化尺寸自动寻优（`param` + `solve: optimize(...)` 可行性优先最小质量优化）、毫秒级 `.vgt` 模型预检（`voigt inspect <file.vgt>`）、语义设计版本对比（`voigt diff`）与零 CDN 交互式 HTML5 3D 云图查看器。**

> 专为 3D 打印功能件、航空 5 轴 CNC 机械零件、精密散热器、无人机与机器人结构验证而生，以单个 `< 1 MB` 二进制替代动辄 20–50 GB 的 Ansys / COMSOL 与脆弱的 Fortran/LAPACK 工具链，一站式打通 **STL / OBJ / `bary.scene.v1` / 参数化 CSG → 2D 流形光顺共形 3D 体网格 → 真稀疏矩阵多线程 AMG-PCG 求解 → 影视级 2.5K QHD（2400×1440，2×2 SSAA + SSAO）工程云图 + ParaView `.vtu` + AI 定量工程审计** 全链路。

---

## 核心特性

- **极致轻量化单二进制（`release-lite` 1,124 KB / `release` 1.65 MiB）+ 浏览器 WASM32 零 I/O 内存 API（`src/wasm_api.rs`）**：编译期强制 **`#![forbid(unsafe_code)]`**，生产代码 **0 `.unwrap()/.expect()`**，全库 **0 `HashMap`/`HashSet`/`hashbrown`/`SipHash`**，唯一外部依赖 `flate2`，**零 Fortran、零 C++、零 BLAS/LAPACK/MKL/PETSc/JVM 系统依赖**，全平台毫秒级启动；并暴露纯内存零文件 I/O 公共接口（`inspect_dsl_json` / `solve_dsl_json` / `eval_dsl_json` / `diff_dsl_json` / `export_html_viewer` / `list_materials_json`），原生与 **`wasm32-unknown-unknown`** 双目标 0 警告编译通过。
- **原生 ISO 10303-21 STEP AP242 曲面 CAD 解析导入（`geometry: step("part.stp")`）与真 3D 多材料分区实体耦合（`material_region(box=[...], material=...)`）**：纯 Rust 零新增依赖解析 **平面（`PLANE`）、圆柱（`CYLINDRICAL_SURFACE`）、圆锥（`CONICAL_SURFACE`）、球面（`SPHERICAL_SURFACE`）与圆环面（`TOROIDAL_SURFACE`）** 五类解析 B-Rep 实体，覆盖 95% 以上工业 CNC STEP 模型，水密缝合并自动检出螺栓孔锚点；同时支持按单元多材料分区静力/传热/热-力/模态耦合，精确按各材料自身屈服强度独立评定安全系数，输出各区体积/质量/峰值应力/最低安全系数（`material_regions`）与 ParaView `MaterialId` 场。
- **严谨有限元数学与物理内核**：
  - 支持 **HEX8 C3D8I**（Wilson-Taylor-Beresford 非协调模态单元级静态凝聚，彻底消除弯曲剪切锁死并通过 3D 斑块测试）、**HEX8 $\bar{B}$**（选择性缩减体积积分消除不可压缩塑性体积锁死）、**TET4** 与二阶 **TET10**（`C3D10`，4 点精确刚度积分 / 11 点一致质量 / HRZ 正定集中质量）。
  - 内置 **21 种工程材料库**（含镍基高温合金 `Inconel_718`、超弹性体 `Silicone_60A` / `Natural_Rubber` / `Neoprene_70A` 及压电陶瓷/聚合物 `PZT_5H` / `PZT_4` / `PVDF`），完整支持**真 3D 正交各向异性弹性本构、经典层合板理论（CLT）ABD 铺层均质化（`laminate(base=CFRP_T300, angles=[0, 45, -45, 90], symmetric=true, ply_thickness=0.125)`）与逐层 Tsai-Wu / Max-Stress 首层失效（FPF）审计**：包含单向 `CFRP`/`CFRP_T300`（$E_1=135\text{ GPa}, E_2=10\text{ GPa}$）、编织 `CFRP_Woven`、各向异性 3D 打印 `PLA_FDM` / `PETG_FDM`，精确计算 $\mathbf{A}, \mathbf{B}, \mathbf{D}$ 刚度矩阵、等效面内模量 $(E_x, E_y, G_{xy}, \nu_{xy})$、对称/平衡性校核、3D 实体均质化刚度及逐层纤维/基体/剪切主失效模式与 Reserve Factor 审计。
  - **直接稀疏图并行组装 + 多层块状 Gauss-Seidel 代数多重网格预条件共轭梯度（AMG-PCG）** + `IC(0)` + `RCM Skyline LDL^T` 精确直解 + BFS 非连通体与刚体欠约束奇异检测。
- **全套非线性与多物理场求解能力**：
  - **3D 线弹性、正交各向异性、6 自由度接口超单元矩阵（`solve: stiffness(face="...")`）、多工况包络、非零强制位移（`disp()`）与 3D 切割边界子模型（`submodel(box=[...], size=...)`）**：Von Mises 等效应力、主应力、**变分 RBE3 6×6 接口等效柔度/刚度矩阵提取（单次预分解 $\mathbf{K}$、$\mathbf{C}_{6\times 6}, \mathbf{K}_{6\times 6}=\mathbf{C}^{-1}$、`N/mm` 与 `N·m/deg` 直读、Maxwell-Betti 互等对称误差 $\sim 10^{-15}$）**、**非齐次 Dirichlet 强制位移**、**精确等参切割边界位移传递子模型分析（`solve_submodel`）**、**螺栓孔承压与双面剪切撕裂余量自动审计**、**ASME VIII-2 3D 应力线性化（`scl`）**、**3D Tsai-Wu 复合材料失效准则**、**ZZ 离散误差估计与闭环自适应加密**、**共享 $\mathbf{K}$ 多工况包络（`loadcase`）**、轴承孔余弦载荷/螺栓预紧/高速离心体积力/静水压力载荷与 6 自由度支反力审计。
  - **Total Lagrangian 几何非线性大变形（`solve: nonlinear_static(...)`）与 3D 可压缩 Neo-Hookean / 两参数 Mooney-Rivlin 超弹性橡胶有限变形求解器（`solve: hyperelastic(model=mooney_rivlin, c10=..., c01=..., lambda=...)`）**：精确变形梯度 $\mathbf{F}=\mathbf{I}+\nabla_0\mathbf{u}$、Green-Lagrange 应变、Saint Venant-Kirchhoff、Neo-Hookean 与两参数 Mooney-Rivlin 应变能 $W(\mathbf{F})=C_{10}(I_1-3-2\ln J)+C_{01}(I_2-3-4\ln J)+\frac{\lambda_{\text{eff}}}{2}(\ln J)^2$、精确一致算法材料切线张量 $\mathbb{C}_{IJKL}=2\partial S_{IJ}/\partial C_{KL}$（大应变单步 Newton-Raphson 严格二次收敛）、真实 Cauchy 应力、主伸长比 $\lambda_{\max}$、体积比 $J$ 与对数真实应变。
  - **非线性 J2 弹塑性（`solve: plastic(...)`）与高温 3D Arrhenius-Norton 幂律蠕变/应力松弛及 Larson-Miller 持久寿命审计（`creep(duration_h=1000, temp=650, steps=20, max_strain_pct=1.0)`）**：增量加载步 + 径向回归塑性 + 一致切线模量 $C^{\text{ep}}$，叠加自适应子步隐式中点（Crank-Nicolson）3D Norton 偏应力蠕变积分（$\dot{\varepsilon}_c = A\sigma_{\text{vm}}^n e^{-Q/(RT)}$）与等效蠕变载荷 $\mathbf{F}_c = \int \mathbf{B}^T\mathbf{D}\boldsymbol{\varepsilon}_c\,dV$，兼容非零 `disp()` 应力松弛与温度场热-蠕变耦合，内置 Larson-Miller 持久断裂寿命校核与 `CREEP_STRAIN_EXCEEDED` / `CREEP_RUPTURE_RISK` 审计。
  - **3D 无摩擦增广拉格朗日单边接触（`contact_plane(...)` + `solve: contact(...)`）、仅受压单边支座与 Winkler 弹性地基/表面弹簧（`foundation(face="...", k=1e8, kt=2e7)`）**：基于内层主动集半光滑牛顿 + 外层 Uzawa 乘子更新 $\lambda_i^{(k+1)}=\min(0,\lambda_i^{(k)}+k_p g_i)$，严格满足 Signorini-Kuhn-Tucker 互补条件（$g_i\ge 0, \lambda_i\le 0, \lambda_i g_i=0$），支持 `HEX8`/`TET4`/`TET10` 与多接触刚性平面/初始间隙、双线性刚度拐点与偏心受弯自动局部脱开（零粘附拉力，残余穿透 $\sim 10^{-19}\text{ m}$），输出 `ContactPressure_MPa` VTU 场与 `CONTACT_PENETRATION_RISK`/`CONTACT_STRESS_RISK` 审计；叠加精确高斯积分 Winkler 表面弹簧地基，全求解器通用。
  - **稳态/瞬态与真 3D 正交各向异性导热（`kx, ky, kz`）+ 非线性热辐射 + 稳态热-力与 3D 瞬态热冲击热-结构耦合（`solve: thermal_shock(...)`）+ 三场电-热-结构焦耳热（`solve: joule_heating`）+ 3D 压电力-电全双向耦合（`solve: piezo(poling=z)`, `electrode()`）+ 3D 达西渗流（`solve: darcy`）、Biot 多孔弹性 / Terzaghi 瞬态固结（`solve: poroelastic(...)`）与 3D Fick 物质扩散/化学膨胀耦合应力（`solve: diffusion(...)`）**：完整支持 3D 正交各向异性导热、辐射/瞬态热冲击、三场焦耳热、3D 压电全双向耦合、异质达西渗流与 Biot/Terzaghi 固结，以及 **3D Fick 物质扩散与嵌锂/吸湿化学膨胀应力**（$\partial_t c - \nabla\cdot(D\nabla c)=0$、`concentration()`/`species_flux()`、$\boldsymbol{\varepsilon}_{\text{chem}}=\beta_c(c-c_{\text{ref}})\mathbf{I}$ 单次预分解 `PreparedLinearSolver` 瞬态回代、恒流质量守恒与 `DIFFUSION_STRESS_RISK` 审计）。
  - **固有频率模态（三轴 90% 有效模态质量充分性审计）、预应力模态（`prestressed_modal`）、3D 旋转机械转子动力学坎贝尔图与临界转速（`solve: campbell(...)`）、3D 声学亥姆霍兹腔体共振模态（`solve: acoustic`、`pressure_release()`）、抗震/冲击响应谱（`spectrum(method=cqc|srss)`）、隐式 Newmark-$\beta$ 瞬态动力学、航天/军工随机振动 PSD 与频域疲劳寿命（`psd(..., duration_h=3.0)`）、谐响应 FRF 与线性屈曲**：$M$-范数归一化 Bathe 逆子空间迭代（含全质量矩阵 $\Gamma_{k,d}$ 与 90% 有效模态质量检查）、**3D 转子动力学坎贝尔图求解器（$\bigl(\mathbf{K}+\mathbf{K}_G(\Omega)-\Omega^2\mathbf{M}_\perp\bigr)\boldsymbol{\phi}_k=\omega_k^2\mathbf{M}\boldsymbol{\phi}_k$，一次参考离心求解全转速扫描、精确 Southwell 二次 1X/2X 临界转速求交、API 617 $\pm 15\%$ `CRITICAL_SPEED_PROXIMITY` 隔离裕度审计与内联 HTML5 Campbell SVG）**、**3D 声学亥姆霍兹特征值求解（封闭刚壁移频跳过 $f_0=0$ 常压模态、开口泄压 $p=0$ 边界、`air`/`water`/`helium` 介质预设）**、响应谱 SRSS/CQC、预应力模态、瞬态动力学、**MIL-STD-810H / NASA GEVS 随机振动 PSD 与频域疲劳寿命**（精确谱矩 $m_0,m_1,m_2,m_4$、零穿越频率 $f_0$、峰值频率 $f_p$、带宽不规则因子 $\gamma$、**Steinberg 三带法**、**窄带 Rayleigh 精确法**与 **Dirlik 1985 宽带雨流谱疲劳**及 `PSD_FATIGUE_RISK` 自动审计）、谐响应与欧拉线性屈曲。
  - **高周疲劳寿命（`fatigue(cycles=1e6, R=-1)`）、赫兹弹性接触与次表面剪应力点蚀审计（`hertz(type=sphere|cylinder|pin_in_hole, r1=..., r2=..., length=..., force=..., mat2=...)`）与线弹性断裂力学 LEFM / Paris 裂纹扩展审计（`fracture(type=through|edge|surface, a0=0.5, width=..., r_ratio=0.1)`）**：覆盖耐久极限 $S_e$、Basquin S-N 与 Modified Goodman/Soderberg；支持球-面/球-球点接触、平行圆柱/齿轮线接触与内孔销轴负曲率接触（精确求解 $E^*, R^*, a/b, p_0, \delta$ 及次表面最大主剪应力 $\tau_{\max}$ 与深度 $z_\tau$，支持 3D FEA 支反力自动驱动与 `HERTZ_YIELD_RISK` / `HERTZ_SPALLING_RISK` 改型建议）；以及 LEFM $K_I / K_{Ic}$、临界裂纹长度 $a_c$ 与自适应 RK4 Paris 扩展寿命及无损检测周期 $N_{\text{prop}}/2$。
  - **3D SIMP 拓扑优化与 CNC 参数化尺寸自动优化（`param` + `solve: optimize(vars=[h: 8..40, b: 8..30], objective=min_mass, min_fos=2.0, max_disp=0.5mm)`）**：Bourdin 密度过滤 + Wang-Lazarov-Sigmund Heaviside $\beta$-延拓 0/1 投影 + OC 二分体积约束 + 传力路径连通性保障提取 + 镂空实体真物理复算与 `.stl` 导出；同时内置面向 CNC 可制造零件的**确定性可行性优先（Deb 准则）参数化尺寸寻优引擎**（1D 单调二分/黄金分割 + 2–4 维 Hooke-Jeeves 模式搜索与活跃约束脊线滑移），支持安全系数（`min_fos`）、最大位移（`max_disp`）与模态基频（`min_freq`）多约束下最小质量寻优与完整 3D FEA 复核。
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

全部解析解与非线性基准固化于 `tests/analytical_benchmarks.rs`，混沌边界测试固化于 `tests/chaos_hardening.rs`（**87/87 全绿，含 48 项黄金解析基准**）：

| 规模档位（HEX8 C3D8I 悬臂梁） | 单元数 | 自由度（DOFs） | 并行组装 | AMG-PCG 求解 | 迭代步 | OS 峰值内存 | Timoshenko 误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10k DOF** | 2,592 | 9,990 | **38.0 ms** | **0.63 s** | 107 | 83 MB | **1.232%** |
| **50k DOF** | 14,400 | 49,920 | **139.0 ms** | **2.69 s** | 155 | 386 MB | **1.009%** |
| **200k DOF** | 62,500 | 204,828 | **472.4 ms** | **11.63 s** | 191 | 1,587 MB | **0.925%** |

详细对比与全部 48 项 NAFEMS/解析解/非线性/3D 增广拉格朗日单边接触（Signorini-Kuhn-Tucker 间隙碰撞/悬臂梁限位挡块/偏心局部脱开）/3D Fick 物质扩散与嵌锂化学膨胀应力（Prussin 自由板与侧限电极）/3D 转子动力学坎贝尔图与 1X/2X 临界转速（离心刚化与旋转软化）/3D Biot 多孔弹性与 Terzaghi 瞬态固结沉降/3D 多材料分区实体耦合（Timoshenko 双金属热弯曲与串联双材料杆）/3D 压电力-电全双向耦合（致动器与传感器）/3D 瞬态热冲击与正交各向异性导热/Mooney-Rivlin 两参数超弹性/MIL-STD-810H 随机振动频域疲劳（Steinberg/Rayleigh/Dirlik）/CNC 参数化尺寸优化/赫兹弹性接触/3D 达西多孔渗流/6自由度超单元柔度与刚度矩阵/3D 声学亥姆霍兹腔体模态/Neo-Hookean 超弹性大应变/三场电-热-结构焦耳热/高温 Norton 蠕变与应力松弛/瞬态结构 DAF 与能量守恒/LEFM 断裂力学/响应谱 CQC/CLT 层合板/子模型/螺栓审计/强制位移/热辐射/多材料/随机振动/谐响应/疲劳/STEP 曲面误差数据请参阅 [BENCHMARK_REPORT.md](./BENCHMARK_REPORT.md)。

---

## 快速上手

```bash
# 编译单二进制（release-lite 仅 1,124 KB，release 仅 1.65 MiB）或 WASM32 库
cargo build --profile release-lite
cargo build --release
cargo check --lib --target wasm32-unknown-unknown

# 毫秒级预检 .vgt 模型（无需运行求解器即可输出几何/网格/预估自由度与内存/约束载荷与 token 数）
./target/release/voigt inspect examples/01_cnc_servo_bracket.vgt --json

# 一键运行紧凑仿真 DSL 并导出高清 PNG + 交互式 HTML5 3D 查看器 + ParaView VTU + JSON + STL
./target/release/voigt run examples/01_cnc_servo_bracket.vgt \
  --out-png bracket.png --out-html bracket.html --out-vtu bracket.vtu --out-json bracket.json

# 运行 AI 工程结构审计与定量改型建议
./target/release/voigt eval examples/01_cnc_servo_bracket.vgt

# 对比两个 .vgt 设计版本（输出质量/应力/FoS/变形/ZZ 增量与 IMPROVED/REGRESSED/UNCHANGED CI 门禁状态）
./target/release/voigt diff rev_a.vgt rev_b.vgt --json

# 运行 10k / 50k / 200k DOF 大规模性能与精度基准测试
./target/release/voigt bench all

# 启动 Slim 5 工具 JSON-RPC 2.0 MCP 服务器（供 AI Agent 直接调用）
./target/release/voigt mcp
```

---

## 开源协议

MIT
