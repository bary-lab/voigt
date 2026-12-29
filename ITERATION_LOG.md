# Voigt 本地持续迭代日志（Iteration Log）

> 所有版本均仅保留在本地 Git 仓库与 Tag 中，每轮通过 `RUSTFLAGS="-D warnings"`、`cargo clippy --all-targets -- -D warnings` 及自动化单元测试/解析解基准验证。

---

## v0.1.0 — 竞品分析、项目初始化与工程材料库
- 完成竞品深度调研（Ansys Mechanical、COMSOL、CalculiX、FEniCSx、Code_Aster、FreeCAD FEM、PyAnsys/COMSOL MCP、Rust FEM 生态），写入 `COMPETITOR_ANALYSIS.md`。
- 选定工程辨识度高、无撞车的英文短名 **`voigt`**，在本地初始化 Git 仓库。
- 配置极简零 C/C++/Fortran 依赖的 `Cargo.toml`（含 `release-lite` `opt-level="z" + fat LTO + strip`）与 `error.rs`、`material.rs`（11 种工业/3D打印材料库及 Voigt 弹性本构矩阵 $D$）、零依赖纯 Rust `json.rs` 解析/序列化器与 CLI 骨架。

## v0.2.0 — 3D 连续介质力学数学内核与零依赖多线程调度
- 新增 `src/math.rs`：`Vec3`、`Mat3`（解析求逆与行列式）、`StressTensor`（Voigt 应力张量、Von Mises 等效应力、无条件稳定 3×3 循环 Jacobi 主应力特征值求解器）、TET4/TET10（4点与11点四面体精确积分）与 HEX8 高斯求积表、稠密 Cholesky 与任意维对称特征值求解器。
- 新增 `src/parallel.rs`：基于 `std::thread::scope` 与原子任务窃取的零依赖多线程并行执行器。

## v0.3.0 — 高性能纯 Rust 稀疏矩阵与直接/迭代求解器
- 新增 `src/sparse.rs`：
  - 支持 `CsrMatrix` / `CscMatrix` 双向格式与多线程分桶排序 `TripletBuilder::build_csr`、多线程并行 SpMV、对称 Dirichlet 边界条件消去、图连通分量与刚体欠约束奇异检测。
  - 实现 3 种预条件器与求解器：标量 Jacobi、3×3 节点分块 Block-Jacobi、带自动 Manteuffel 对角位移稳定化的不完全 Cholesky `IC(0)`、以及带 Reverse Cuthill-McKee (RCM) 带宽最小化重排的直接天际线 `SkylineLdlt` 求解器。

## v0.4.0 — 3D 实体有限元单元内核（TET4 / TET10 / HEX8 C3D8I）与网格质量审计
- 新增 `src/mesh.rs`：`VolumeMesh`、自动外表面边界拓扑提取、保持共享对角面严格协调的奇偶交替 5-四面体剖分、TET4 → TET10 二阶中点升阶（支持曲面投影）、以及带径向加密的圆孔平板贴体 O-grid 网格生成器。
- 新增 `src/element.rs`：
  - **TET4**（精确解析常数应变矩阵）、**TET10**（4点精确刚度积分 + 11点一致质量 + HRZ 正定集中质量）、**HEX8**（实现 **Wilson-Taylor-Beresford C3D8I 非协调模态**，单元级静态凝聚 9 个内部气泡自由度，彻底消除弯曲剪切锁死并严格通过 3D 斑块测试）。
  - 完整实现热传导矩阵 $K_{th}$、热容矩阵 $C_{th}$、热膨胀等效载荷 $f_{th}$、屈曲几何刚度矩阵 $K_G$、以及含非协调模态内部位移恢复与 $\sqrt{3}$ 超收敛高斯点外推的节点应力恢复。
  - 实现 `audit_mesh_quality` 雅可比行列式、缩放雅可比、纵横比与退化/反转单元严格校验。

## v0.5.0 — 3D 线弹性静力学求解器与三大黄金解析解验证（NAFEMS / Kirsch）
- 新增 `src/structural.rs`：多线程并行全局刚度组装、面力/压强/重力/热载荷一致性积分（含 TET10 6节点二次三角形面一致性载荷积分）、自动求解器路由（小规模 RCM-LDLT 精确直解 / 中大规模 IC(0)-PCG）、反力平衡校核与体积加权节点应力恢复。
- 新增 `tests/analytical_benchmarks.rs` 黄金解析解验证集：
  1. **单轴拉伸斑块测试**（HEX8 C3D8I / TET4 / TET10）：应力、轴向伸长与泊松横向收缩相对误差均 `< 1e-4`。
  2. **悬臂梁端部受力弯曲**（HEX8 C3D8I 与 TET10）：相对 Euler-Bernoulli 与 Timoshenko 解析挠度误差 `< 2%`，且节点反力平衡精确闭合。
  3. **圆孔平板 Kirsch 应力集中**：通过贴体径向加密网格精确复现孔顶应力集中系数 $K_t \approx 3.03$（误差 `< 3%`）及孔侧 $-1.0p$ 压应力。
  4. **无约束/欠约束刚体奇异检测**：自由浮体与单点铰支均精准拦截并报 `SingularMatrix`。

## v0.6.0 — 几何导入引擎（STL/OBJ/bary.scene.v1）、BVH 射线内外判定与参数化 CSG/SDF
- 新增 `src/geometry.rs`：
  - 二进制/ASCII `.stl` 自动识别读写与空间容差顶点焊接、Wavefront `.obj`（含四边形/多边形扇形三角化）、以及 `bary.scene.v1` JSON 内联网格直接导入。
  - 水密性/流形性与闭合体积审计（`SurfaceAudit`），以及基于 BVH 加速的三方向无退化投票射线内外判定与最近表面点投影（`TriMeshOracle`）。
  - 精确参数化 CSG / SDF 实体建模器（含光滑圆角融合 `SmoothUnion`、楔形加强筋 `TriPrismZ`、渐变悬臂梁 `TaperedBeamX`、通孔布尔减法），内置四大工程零件参数化模型（CNC 伺服电机悬臂支架、L 型承重角码、7 翅片铝合金散热器、四轴碳纤维无人机机臂）。

## v0.7.0 — 3D 自适应共形体网格生成器（HEX8 / TET4 / TET10）与 STL 全链路闭环
- 新增 `src/mesher.rs`：
  - 支持从任意水密 `.stl` / `.obj` / `bary.scene.v1` 表面网格或参数化 CSG/SDF 实体自动生成高质量 3D 体网格。
  - 实现多线程体素采样、6 邻域 BFS 孤岛剥离（消除悬浮奇异碎片）、基于雅可比二分回退保护的精确 CAD 表面共形贴体投影（`surface_snap` + 平直外包围面保真）、雅可比安全 Laplacian 光滑，以及奇偶一致 5-四面体剖分 + TET10 曲面中点升阶。
  - 实现 `volume_mesh_to_trimesh` 水密外表面提取与二进制 STL 导出；通过全部 4 大工程零件体网格零退化验证与「参数化 → STL 导出 → 重读 STL → TET10 体网格」闭环单测。

## v0.8.0 — 多层代数多重网格（AMG）预条件器与大规模求解加速
- 新增 `src/amg.rs`：面向 3D 弹性力学（3-DOF 节点块）与标量热传导（1-DOF）的多层聚合型代数多重网格 V-Cycle 预条件器（`AmgPreconditioner`），结合强连接贪心节点聚合、$O(\text{nnz})$ Galerkin 粗网格算子 $A_c = P^T A P$、对称前后 3×3 分块 Gauss-Seidel 光滑子与最粗层精确 `SkylineLdlt` 求解，严格保持对称正定性以稳定加速外层 PCG。
- 接入 `structural.rs` 的 `LinearSolverChoice::PcgAmg` 与自动求解器路由（> 8,000 DOF 自动启用多级 AMG-PCG），并通过与 `IC(0)` 的精确对比单测（验证 AMG 迭代步显著少于 IC(0) 且位移精度一致）。

## v0.9.0 — 稳态/瞬态热传导与热-力耦合求解器（含热学黄金解析解验证）
- 新增 `src/thermal.rs`：
  - 支持固定温度（Dirichlet）、表面热通量（Neumann）、总功率面分配、精确一致面积分对流散热（Robin 边界）、内热源。
  - 实现稳态热传导、无条件稳定 $\theta$-法瞬态热传导（Backward Euler / Crank-Nicolson）与单向热-力耦合（将温度场自动注入 3D 结构静力学计算热膨胀变形与热应力）。
- 扩展 `tests/analytical_benchmarks.rs`：
  - 1D 传导+对流 Robin 边界解析解（误差 `< 1e-4`，能量守恒闭合）。
  - 2D 调和稳态热传导分离变量精确解（中心点误差 `< 1%`）。
  - 低 Biot 数瞬态对流冷却集总电容指数解析解（误差 `< 1%`）。
  - 单向约束热膨胀热应力精确解 $\sigma_{xx} = -E \alpha \Delta T$（误差 `< 1e-4`）。

## v1.0.0 — 固有频率模态分析与线性屈曲求解器（里程碑 1.0）
- 新增 `src/modal.rs`：
  - 基于 Bathe 逆子空间迭代 + Rayleigh-Ritz 投影与 Cholesky 白化求解广义特征值问题 $K \phi = \omega^2 M \phi$，支持一致质量矩阵 / 集中质量矩阵及附加集中点质量（`PointMass`，如无人机无刷电机配重），自动输出前 N 阶固有频率、归一化振型、主导运动方向与三轴质量参与系数。
  - 实现线性弹性屈曲求解器 `solve_buckling`（预应力静力学 → 组装几何刚度矩阵 $K_G(\sigma_0)$ → 提取临界屈曲载荷因子 $\lambda_{cr}$ 与失稳模态）。
- 扩展 `tests/analytical_benchmarks.rs`：
  - 悬臂梁前 3 阶固有频率（1阶 Y 弯、1阶 Z 弯、2阶 Y 弯）相对 Euler-Bernoulli 理论解误差均 `< 2%`！
  - 欧拉压杆一端固支一端自由线性屈曲临界载荷 $P_{cr} = \frac{\pi^2 E I}{4 L^2}$ 误差 `< 3%`！

## v1.1.0 — 3D SIMP 拓扑优化引擎（自动镂空减重 45% + 真物理复算）
- 新增 `src/topopt.rs`：
  - 实现完整 3D SIMP（Solid Isotropic Material with Penalization）柔度最小化拓扑优化：单元单位刚度矩阵预缓存 + PCG 热启动加速 + 网格无关圆锥灵敏度过滤（消除棋盘格畸变）+ 载荷/支座被动实体保护 + 优化准则（OC）二分体积约束迭代。
  - 自动按目标体积比提取连通镂空实体体网格（剥离孤岛），并在镂空后真实实体网格上自动重算一遍完整 3D 线弹性静力学（严格对比优化前后质量、最大 Von Mises 应力与安全系数）。
  - 通过 L 型承重角码 45% 减重拓扑优化端到端验证单测。

## v1.2.0 — ParaView 标准 VTK（`.vtu` XML）与结构化 JSON 报告导出
- 新增 `src/export.rs`：
  - 严格符合 ParaView VTK UnstructuredGrid XML 规范的 `.vtu` 导出器，支持 `VTK_TETRA (10)`、`VTK_QUADRATIC_TETRA (24)` 与 `VTK_HEXAHEDRON (12)` 单元类型，附带节点标量场（Von Mises 应力、第一主应力、位移幅值、温度、模态振型幅值）、节点矢量场（3D 位移与振型向量）与单元标量场。
  - 输出统一 `voigt.report.v1` JSON 结构化仿真报告（覆盖静力学、热传导/热力耦合、模态与 SIMP 拓扑优化）。

## v1.3.0 — 纯 Rust 科学级 3D 软件渲染器与 PNG 编码器
- 新增 `src/render.rs`：
  - 内置 4 种科学色标（Google Turbo、Viridis、Inferno、Jet），采用**像素级标量插值查表**（避免顶点 RGB 插值导致的色彩浑浊与带状伪影），配合双光源工作室 Phong 着色、等值线微纹、网格线与特征折痕轮廓线，以及变形前透明幽灵线框对比层。
  - 纯 Rust 零外部图像库 PNG 编码器（`flate2` Zlib 压缩 + 标准 IEEE CRC-32）。

## v1.4.0 — 科研级矢量工程字体与四类高清 PNG 工程报告排版引擎
- 新增 `src/font.rs`：纯 Rust 零外部字体依赖的抗锯齿几何矢量工程字体，任意字号平滑渲染。
- 新增 `src/report_gfx.rs`：4 大出版级 1600×960 暗色工程工作站风格 PNG 报告生成器：
  1. 静力学应力与 N 倍放大变形前后对比图（含精准 3D→2D 投影最大应力标注箭头、色标屈服限标记、安全系数 PASS/WARN/FAIL 徽章、XYZ 方向坐标三轴）；
  2. SIMP 拓扑优化前后并排对比图（共享统一应力色标尺、减重前后质量与安全系数复算卡片）；
  3. 稳态热传导（Inferno 温度云图）+ 热力耦合热膨胀应力（Turbo 云图）双物理场联排报告；
  4. 2×2 四阶模态振型共振图谱与电机转速谐波规避审计报告。

## v1.5.0 — AI 原生紧凑仿真 DSL（`.vgt`）与语义面/螺栓孔锚点定位
- 新增 `src/dsl.rs`：
  - 支持声明式 `.vgt` 语法（`geometry: part/stl/obj/bary/box`、`mesh: hex8/tet4/tet10`、`material`、`fix(face="left")`、`load(face="top_hole", force=[0, -500N, 0])`、`gravity`、`heat_power`、`convection`、`point_mass`、`solve: static/thermal/thermo_elastic/modal/topopt`）。
  - 支持完整工程 SI 单位后缀自动换算（`mm`/`cm`/`m`、`N`/`kN`、`Pa`/`MPa`/`GPa`、`W`/`W/m2`/`W/m2K`、`C`/`K`、`kg`/`g`/`Hz`）。
  - 实现语义面与命名孔洞自动锚点解析器（支持 `left/right/top/bottom/front/back/fins/all/top_hole/mount_holes/motor_bore`），通过伺服支架端到端 DSL 执行单测。

## v1.6.0 — AI 工程结构审计引擎（`eval` 定量失效诊断与加厚/倒角/换材建议）
- 新增 `src/audit.rs`：
  - 面向静力学、热传导/热力耦合与模态分析的确定性工程审计器（输出 `voigt.audit.v1` JSON）：自动判定 `PASS/WARNING/FAIL`、工程评分、安全系数与屈服比、空间聚类的 Top-3 薄弱热区 3D 坐标、以及局部应力集中系数估算 $K_{t,est}$。
  - 基于真实材料力学缩放公式自动生成**定量修复建议**：弯曲/拉压壁厚增量（$t_{new}/t_{old} = \sqrt{FoS_{target}/FoS}$ 与毫米增量）、圆角减集中半径建议、强迫对流面积/换热系数增益、模态避频刚度提升倍数，以及遍历 11 种内置材料的“免改模换材替代方案表”（含预测安全系数、质量增减 %、成本倍率）。

## v1.7.0 — Slim 5 工具 MCP 服务器（JSON-RPC 2.0）与全功能无头 CLI
- 新增 `src/mcp.rs`：标准 JSON-RPC 2.0 stdio MCP 服务器，暴露 5 个高杠杆精简工具：`voigt_inspect`、`voigt_mesh`、`voigt_solve`、`voigt_render`、`voigt_eval`，并通过协议初始化/工具列表/端到端调用自动化单测。
- 升级 `src/main.rs`：提供完整命令行接口 `voigt run`、`voigt eval`、`voigt inspect`、`voigt materials`、`voigt mcp`，支持一键导出高清 PNG 报告、ParaView `.vtu`、JSON 与 `.stl`。

## v1.8.0 — 工程案例一：CNC 伺服电机悬臂支架受力变形与应力云图（肉眼审图通过）
- 新增 `examples/01_cnc_servo_bracket.vgt`（Al6061-T6，5,596 个共形 HEX8 C3D8I 单元，22,284 DOF，3 级 AMG-PCG 67 步收敛）。
- 导出并肉眼审图 `examples/out/01_cnc_servo_bracket.png`（同时生成 `.vtu` / `.json` / `.stl`）：双三角加强筋根部呈现精准对称应力集中（`56.64 MPa` / `56.50 MPa`，安全系数 `4.87x`），悬臂端向下弯曲变形方向与幽灵线框对比直观准确，色标、KPI 卡片与标注箭头排版清晰无遮挡。

## v1.9.0 — 工程案例二：L 型承重角码 SIMP 拓扑优化减重 44.9% 前后对比（肉眼审图通过）
- 新增 `examples/02_l_bracket_topopt.vgt`（Al6061-T6，1,024 单元，28 轮 Bourdin+Heaviside OC 迭代，耗时 6.85 s）。
- 导出并肉眼审图 `examples/out/02_l_bracket_topopt.png`（及减重后 `.stl` / `.vtu` / `.json`）：自主镂空垂直中性轴空腔、左下角 45° 斜撑与水平臂三角形桁架窗，减重 **44.9%**（`0.346 kg -> 0.190 kg`），真物理重算最大 Von Mises 应力仅从 `36.7 MPa` 升至 `44.1 MPa`（安全系数 `7.51x -> 6.26x`）。

## v2.0.0 — 工程案例三：铝合金散热片稳态热传导与热膨胀应力耦合仿真（里程碑 2.0）
- 新增 `examples/03_finned_heatsink_thermal.vgt`（Al6061-T6，85 W 芯片底面功率 + 65 W/m²K 强迫风冷对流 + 固支底面热膨胀应力耦合，3,780 单元 / 19,152 结构自由度）。
- 导出并肉眼审图 `examples/out/03_finned_heatsink_thermal.png`（及 `.vtu` / `.json`）：热流平衡精确闭合（`85.0 W / 85.0 W`），温升范围 `55.2–63.2 °C`，耦合热应力 `141.28 MPa`（安全系数 `1.95x`），AI 审计器自动建议长圆安装孔以释放约束热压缩；记录翅片体素采样分辨率与徽章留白优化项待 `v2.2.0` 精修。

## v2.1.0 — 工程案例四：四轴碳纤维无人机机臂共振模态分析 + 子空间归一化修复
- 修复 `src/modal.rs` 高刚度结构逆迭代列向量未 $M$-范数归一化导致的约化质量矩阵下溢问题，并将 RCM 天际线直接分解阈值提升至 12,000 DOF（求解提速 **55×**，805 ms 收敛）。
- 新增 `examples/04_drone_arm_modal.vgt`（CFRP 碳纤维机臂 + 55 g 无刷电机末端点质量，1,480 共形 HEX8 单元），导出并肉眼审图 2×2 四阶振型共振图谱 `examples/out/04_drone_arm_modal.png`：精准捕获 `172.2 Hz`（1阶垂弯）、`401.7 Hz`（1阶水平弯）、`1592.1 Hz`（2阶垂弯）与 `1806.6 Hz`（扭转），AI 审计器自动识别出与 10,800 RPM（180 Hz）巡航激励的共振风险并输出 `+31%` 截面加高定量建议。

## v2.2.0 — 视觉精修与物理细节打磨（全案例二次肉眼复审通过）
- 渲染器精修（`src/report_gfx.rs`、`src/render.rs`）：标题栏状态徽章与热点标注卡片改为动态宽度自适应排版；提高变形前幽灵线框对比度（alpha `0.48`）；共形光滑迭代提升至 4 轮。
- 物理细节升级（`src/modal.rs`、`examples/03_finned_heatsink_thermal.vgt`）：新增横截面反对称角动量扭转模态识别器（精准识别无人机机臂 Mode 4 为 `[Torsion]`）；散热片网格加密至 2 mm（12,360 HEX8 单元 / 54,219 结构自由度，全部 7 片翅片完美呈现）。
- 重新生成并肉眼复审全部高清 PNG 报告，确认色标、网格、应力/温度热点、变形方向与图例排版均达出版级水准。

## v2.3.0 — 10k / 50k / 200k DOF 性能与内存压测 + 零重复直接稀疏图组装优化
- 重构 `src/structural.rs` 的 `assemble_structural_stiffness` 为两阶段「预建节点稀疏图 → 分批并行计算单元刚度直写 CSR」，消除 200k DOF 下的 3,600 万条重复 Triplet 内存尖峰；优化 `src/amg.rs` 为 1-Sweep 对称块状 Gauss-Seidel 光滑子。
- 新增 `voigt bench [10k|50k|200k|all]` 命令行基准测试，在 8 核 Apple Silicon 上实测：
  - `release-lite` 体积 **719 KB**，`release` 体积 **975 KB**（双双 `< 1.0 MB`）。
  - 10k DOF（9,990）：组装 `38 ms` + 求解 `0.63 s`，RSS `83 MB`，误差 `1.232%`。
  - 50k DOF（49,920）：组装 `139 ms` + 求解 `2.69 s`，RSS `386 MB`，误差 `1.009%`。
  - 200k DOF（204,828）：组装 `472 ms` + 求解 `11.63 s`（提速 4.5×），RSS `1,587 MB`（内存减半），误差 `0.925%`。
- 产出完整实测报告 `BENCHMARK_REPORT.md`。

## v2.4.0 — 混沌边界与对抗鲁棒性测试加固
- 新增 `tests/chaos_hardening.rs`（覆盖 12 类工业边界与混沌故障场景）：
  - 截断/整数溢出/含 NaN 二进制 STL、越界/零索引 OBJ、200 层深嵌套 JSON 零崩溃拦截。
  - 共面零体积 TET4、反转负雅可比 TET4、塌陷零厚度 HEX8 质量审计与求解前拦截。
  - 双悬浮非连通体刚体奇异检测、单轴欠约束自由漂移机制检测。
  - 1 Teranewton（$10^{12}\,\text{N}$）极端超大载荷有限性与反力平衡校验、零载荷零迭代校验、近不可压缩材料（$\nu=0.495$）稳定求解、非法材料参数拦截。
  - 无边界热传导奇异拦截、负对流系数拦截、全固支零自由度模态拦截、非法 DSL 单位/锚点与畸形 MCP JSON-RPC 消息对抗测试。

## v2.5.0 — 中英文双语文档、MCP 管道实测与全红线终版验收（第 25 个本地版本）
- 新增中英文双语 `README.md` 与 `README.zh-CN.md`，完整呈现四大真实工程案例原图、10 项黄金解析解精度表、10k/50k/200k DOF 性能内存压测表、紧凑 DSL 示例与 Slim 5 工具 MCP 协议。
- 全量终版验收：`RUSTFLAGS="-D warnings" cargo test`（39/39 全绿）、`cargo clippy --all-targets -- -D warnings` 全绿、`release-lite` 单文件体积 `719 KB`（严格 `<= 3.0 MB`）、`voigt mcp` 真实 stdio JSON-RPC 2.0 管道冒烟通过、`git remote -v` 确认零远程仓库 / 仅保留本地。

## v2.6.0 — 2.5K QHD 影视级渲染器升级（2x2 SSAA + 平滑顶点 Phong + Z-Buffer SSAO）
- 升级 `src/render.rs`：
  - 引入 **2×2 超采样抗锯齿（SSAA）** 离屏渲染与降采样滤波，彻底消除 3D 轮廓与等值线锯齿。
  - 实现**折痕感知（42° 阈值）平滑顶点 Phong 法线插值** + 三点工作室布光（主光/冷补光/暖轮廓光）+ **Fresnel 边缘高光** + 多线程 **16-Tap Vogel-Disk 屏幕空间环境光遮蔽（SSAO）**（为螺栓孔、散热翅片槽与拓扑优化镂空腔赋予真实软接触阴影）。
- 升级 `src/report_gfx.rs`：全线升级至 **2400×1440（2.5K QHD）** 出版级排版，并在静力学报告中新增右下角**侧视弯曲变形对比小窗（Side Deflection View）**。

## v2.7.0 — Taubin 保体积共形表面光顺与拓扑优化仿生有机平滑器
- 升级 `src/mesher.rs`：以多轮耦合 **Taubin（$\lambda=+0.52,\;\mu=-0.50$）无收缩表面光顺 + 内部松弛 + 高步长 SDF 零等值面牛顿投影** 替代单次贴体投影，大幅抹平 45° 斜筋、凹弧与圆孔的体素阶梯锯齿，同时以雅可比二分回退严守零退化单元。
- 新增 `fair_organic_hex_mesh`：面向 SIMP 拓扑优化提取出的镂空体网格，锁定外包围装配平面并自动平滑所有内部掏空桁架与拱肋，在保持全正定 HEX8 雅可比的同时生成仿生有机曲面。

## v2.8.0 — 预构建零分配 CSR 并行 SIMP 拓扑优化与仿生曲面光顺集成
- 优化 `src/topopt.rs`：
  - 循环外一次性预构建节点级 CSR 稀疏图与单元散射偏移表（`elem_scatter`），消除每轮迭代的 Triplet 重复分配，并并行化单元刚度预计算与每轮柔度/灵敏度求值。
  - 在提取连通镂空体网格后自动调用 `fair_organic_hex_mesh` 执行 6 轮保体积仿生有机曲面光顺（锁定支座与加载面节点），随后在光顺后的真实有机体网格上重新求解 3D C3D8I 静力学进行闭环复算。

## v2.9.0 — 四大航空/机器人级精密 CNC CAD 实体重构与语义锚点扩展
- 重构 `src/geometry.rs` 全部 4 个内置工程零件：
  1. **航空 5 轴 CNC 伺服支架**：圆弧鼻端悬臂、加厚轴承凸台、中心伺服主孔 + 4 个 M3 伺服螺孔、双侧凹弧减重航空加强筋、竖板中央减重孔 + 4 个 M6 固定螺孔（共 9 孔特征）。
  2. **11 翅片拱顶螺栓散热器**：11 片 3 mm 薄壁精密切削翅片（中央芯片上方最高 46 mm、向两侧平滑拱形过渡至 34 mm）+ 4 角突出安装耳与 4 个 M4 固定螺孔。
  3. **精密碳纤维无人机机臂**：倒圆渐变悬臂梁 + 3 个渐缩跑道型减重桁架窗 + 2 个根部夹持螺孔 + 加强无刷电机圆座（中心轴孔 + 4 个 M3 电机螺孔）。
- 扩展 `src/dsl.rs` 语义锚点：新增 `cpu_die`（底面中央芯片热源区）与 `bolt_holes`（全部安装螺栓孔集合），共形光顺轮数升级至 6 轮。

## v3.0.0 — 纯 2D 流形表面光顺、相机可见热点选择器、模态直解提速 50× 与四大超精细 2.5K QHD 工程案例（里程碑 3.0）
- 升级 `src/mesher.rs`：
  - 将 `snap_and_smooth_hex_mesh` 与 `fair_organic_hex_mesh` 的表面平滑邻域从全 3D 体网格边彻底重构为**严格 2D 流形表面边邻域（`surf_nbrs`）**，杜绝薄壁加强筋/仿生细杆两侧对拉塌缩；共形贴体投影时移除冗余负 $\mu$ 纹波放大步，改为 8 轮耦合 2D 表面光顺 + 精确 SDF 零等值面投影 + 内部节点松弛，并按网格规模自适应有机光顺轮次与雅可比保护下限。
- 升级 `src/render.rs` 与 `src/report_gfx.rs`：
  - 推出高亮度底部 **Bright-Floor Inferno** 热学色标、柔和化 Vogel-Disk SSAO（`0.56..1.0`）与双瓣金属高光，新增可配置折痕角 `smooth_angle_deg`（CNC 支架 `66°`、仿生 SIMP 拓扑 `82°`）。
  - 在热传导报告左视图新增右下角 **`CPU DIE BASE VIEW` 底面芯片热源视窗**；新增**相机可见优先对称热点选择器（`pick_visible_hotspot_node`）**，确保对称四螺栓散热器与双筋支架的峰值标注箭始终锁定正对镜头的前排可见峰值。
- 升级 `src/modal.rs` 与 `src/topopt.rs`：
  - 将 `SkylineLdlt` 精确分解阈值提升至 `26,000 DOF`，22,332 自由度的三桁架 CFRP 无人机机臂前 4 阶模态从 ~100 s 飙升至 **1.97 s**；高分辨率 SIMP 拓扑自动采用 $r_{\min} = 2.45\bar{h}$ 特征滤波半径 + 22 轮 2D 流形有机光顺。
- 全量重跑并三次肉眼高清审图通过 4 张 **2400×1440（2.5K QHD，2×2 SSAA + SSAO）** 工程案例图：
  1. **航空 5 轴 CNC 伺服支架**：`1.5 mm` 网格，**49,760 HEX8 / 176,394 DOFs**，5 级 AMG-PCG 仅 **7.48 s** 收敛（`69.08 MPa / FoS 4.00x`）。
  2. **L 型承重角码 3D SIMP 拓扑优化**：`2.0 mm` 网格（`12,800 → 7,041` 实体单元），36 轮 OC 耗时 `72.8 s`，**减重 45.4%**（`0.276 → 0.151 kg`），真 FEA 复算 `FoS 3.71x → 3.09x`。
  3. **11 翅片穹顶螺栓散热器热-力耦合**：`1.5 mm` 网格，**33,836 HEX8 / 144,252 DOFs**，双场总耗时 **12.1 s**（`60.1–74.0 °C`、`125.0 W / 125.0 W` 闭合、螺栓孔峰值热应力 `310.45 MPa` + `CPU DIE BASE VIEW` 底面视窗）。
  4. **三桁架碳纤维无人机机臂模态**：`2.4 mm` 网格，**5,224 HEX8 / 22,332 DOFs**，仅 **1.97 s** 求解前 4 阶（`164.6 / 452.3 / 1496.0 / 1705.4 Hz [Torsion]`）。

## v3.1.0 — 全量文档升级、终版单文件体积与全红线最终回归验收（第 31 个本地版本）
- 同步更新 `README.md`、`README.zh-CN.md`、`BENCHMARK_REPORT.md` 与 `ITERATION_LOG.md` 至 `v3.1.0`（完整记录 2.5K QHD 2×SSAA+SSAO 渲染、176k DOF 航空 CNC 支架、12.8k 单元仿生 SIMP 拓扑、144k DOF 11 翅片热力耦合与 1.97 s 22k DOF 无人机模态数据）。
- 最终全红线验收：`RUSTFLAGS="-D warnings" cargo test`（39/39 全绿）、`cargo clippy --all-targets -- -D warnings` 全绿、`release-lite` 体积严格 `<= 3.0 MB`（实测 `~735 KB`）、`voigt mcp` 真实 stdio 管道实测通过、`git remote -v` 零远程仓库仅保留本地。


## v3.2.0 — 真 3D 正交各向异性复合材料（Tsai-Wu）、非线性 J2 弹塑性求解器、仅受压单边接触支座与 ZZ 网格误差估计器
- **CI 规范与 Rust 1.101 Lint 清理**：
  - 移除 `Cargo.toml` 冗余 `homepage` 字段（消除 Rust 1.101 `cargo::redundant_homepage` 警告），升级版本至 `3.2.0`，全库保持 **0 `unsafe`** 与唯一外部依赖 `flate2`。
- **真 3D 正交各向异性弹性本构与 Tsai-Wu 复合材料失效准则**：
  - 升级 `src/material.rs`：新增 `OrthotropicElastic`（9 独立常数 $E_1,E_2,E_3,\nu_{12},\nu_{23},\nu_{13},G_{12},G_{23},G_{13}$ 与热力学正定校验）、`OrthotropicStrength` 与 3D 欧拉角纤维旋转矩阵（$C_{\text{global}} = T_\varepsilon^T C_{\text{local}} T_\varepsilon$，采用几何均值模量无量纲缩放彻底避免 $1/E^3 \sim 10^{-32}$ 行列式下溢），以及 3D **Tsai-Wu 复合材料失效指数（$FI$）与强度比（$SR$）**。
  - 将 `CFRP` 升级为真实单向 T300/Epoxy 正交各向异性碳纤维复合材料，并新增 `CFRP_Woven`（2×2 编织碳纤维）与各向异性 3D 打印材料 `PLA_FDM`、`PETG_FDM`（真实刻画 Z 向层间弱刚度与弱粘结强度），内置材料扩充至 14 种。
  - 升级 `src/element.rs`：`accumulate_btdb` 全面重构为通用 6×6 对称本构内核（支持任意拉剪耦合项与切线模量），同步升级 `element_thermal_load` 支持正交各向异性热膨胀应力。
- **非线性 J2 弹塑性静力学求解器（`src/plastic.rs`）**：
  - 实现完整 3D J2 Von Mises 弹塑性增量牛顿-拉夫逊求解器：预构建复用 CSR 稀疏图 + 并行切线组装 + HEX8 $\bar{B}$ 选择性缩减体积积分（消除不可压缩塑性体积锁死）+ 精确径向回归塑性映射 + 各向同性线性强化（$H$ / $E_t/E$）+ 一致算法切线模量 $C^{\text{ep}}$（通过 6×6 中心有限差分全分量验证）+ 困难步自动二分回退。
  - 全链路接入 `.vgt` DSL（`solve: plastic(steps=10, hardening=0.05)`）、JSON/VTU（`EquivalentPlasticStrain`）/2.5K PNG 云图、`eval` 工程审计与 MCP 服务器。
- **仅受压单边接触支座与 Zienkiewicz-Zhu（ZZ）网格误差估计器**：
  - 在 `src/structural.rs` 新增主动集 Signorini 罚函数单边接触求解器（`support(face="...", mode="compression_only")`），受压节点承载并计入精确支反力平衡、受拉节点自动脱开。
  - 在 `src/element.rs` 新增 **Zienkiewicz-Zhu（ZZ）应力能量范数离散误差估计器**，利用精确柔度阵 $S=D^{-1}$ 积分全局相对离散误差 $\eta\%$ 及逐单元误差指标，接入 `eval` / JSON / VTU / PNG，超 10% 时自动向 AI Agent 触发 `MESH_REFINE` 加密建议（实测 176k-DOF 航空 CNC 支架 $\eta = 6.42\%$）。
- **黄金解析解验证与全红线验收**：
  - 在 `tests/analytical_benchmarks.rs` 新增 4 项重量级基准：正交各向异性 $E_1/E_2=13.500$ 与 45° 偏轴拉剪耦合（`< 0.01%`）、双线性 J2 单轴拉杆（`< 0.01%`）、3D 悬臂梁全塑性铰 $P=1.50 P_y$（`0.93% < 1.0%`）、仅受压接触与 ZZ 误差单调收敛（`0.00%` 斑块 / `10.07% → 4.30%` 加密）。
  - 全量验收：`RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings` 零警告、`RUSTFLAGS="-D warnings" cargo test` **45/45 全绿**、`release-lite` 单文件体积 **783 KB**（严格 `<= 880 KB`）、`release` **1.11 MB**。


## v3.3.0 — Total Lagrangian 几何非线性大变形求解器、ZZ 闭环自适应加密（AMR）、余弦轴承孔/螺栓预紧载荷、零 CDN HTML5 3D 交互查看器与全平台 CI/Release 自动化
- **Total Lagrangian 几何非线性大变形静力学求解器（`src/nonlinear.rs`）**：
  - 完整实现 3D Total Lagrangian 有限变形内核：变形梯度 $\mathbf{F}=\mathbf{I}+\nabla_0\mathbf{u}$、Green-Lagrange 应变 $\mathbf{E}=\frac{1}{2}(\mathbf{F}^T\mathbf{F}-\mathbf{I})$、Saint Venant-Kirchhoff 第二 Piola-Kirchhoff 应力 $\mathbf{S}=\mathbf{C}:\mathbf{E}$（同时兼容各向同性与 3D 旋转正交各向异性本构 $\mathbf{C}$）、真实 Cauchy 应力 $\boldsymbol{\sigma}=\frac{1}{J}\mathbf{F}\mathbf{S}\mathbf{F}^T$，以及精确 Total Lagrangian 切线刚度矩阵 $\mathbf{K}_T = \mathbf{K}_0 + \mathbf{K}_L + \mathbf{K}_\sigma$（通过 45° 有限刚体旋转零应变不变性与 24×24 全分量中心有限差分切线单测验证）。
  - 支持增量加载步、困难步自动二分回退与残差收敛判据 $\|\mathbf{f}_{\text{int}}-\mathbf{f}_{\text{ext}}\|/\|\mathbf{f}_{\text{ext}}\| < 10^{-6}$，全链路接入 `.vgt` DSL（`solve: nonlinear_static(steps=10)`）、JSON/VTU/PNG、`eval` 与 MCP。
  - 在 `tests/analytical_benchmarks.rs` 通过 Bisshopp-Drucker 大变形 Elastica 悬臂梁基准（$k_L^2=2.0$）：精确捕获几何刚化与真实轴向回缩（$\Delta x=-160.4\,\text{mm}$ vs 精确解 `-160.6 mm`，误差 **0.18%**；$v_y=493.0\,\text{mm}$ vs 精确解 `493.5 mm`，误差 **0.10%**；线性有限元错误预测 $\Delta x=0, v_y=666.1\,\text{mm}$）。
- **ZZ 闭环自适应网格加密（AMR）与真实机械载荷（`src/dsl.rs`, `src/structural.rs`, `src/topopt.rs`）**：
  - 新增 `adaptive(target_error=5%, max_iters=2)` 闭环自适应加密：自动按最优收敛阶 $h_{\text{new}} = h_{\text{old}}(\eta_{\text{target}}/\eta)^{1/p}$ 动态加密重划与重算并输出完整收敛历史 `adaptive_history`。
  - 新增余弦分布圆柱轴承孔载荷 `bearing_load(face="...", force=[fx, fy, fz])`（仅在受压半圆弧施加 $p(\theta)=p_0\cos\theta$ 径向压力并精确归一至总载荷）与螺栓预紧载荷 `bolt_preload(face="...", force=5000N)`（自动识别平面垫片均匀压紧或圆柱螺栓孔双侧自平衡轴向夹紧），并同步接入 SIMP 拓扑优化。
- **零 CDN 单文件 HTML5 3D 工程云图交互查看器（`src/export.rs`, `src/main.rs`, `src/mcp.rs`）**：
  - 新增 `--out-html`（CLI 与 MCP `voigt_solve` `out_html`），纯 Rust 零外部依赖输出单文件离线 HTML5 Canvas 3D 查看器，支持鼠标拖拽旋转/滚轮缩放、Turbo/Viridis/Inferno/Jet 实时色标切换、变形放大倍率滑块、网格线框叠加、3D 热点标记与 FoS/ZZ HUD 面板。
- **全平台 CI 与自动化发布工作流（`.github/workflows/ci.yml`, `.github/workflows/release.yml`）**：
  - CI 新增 `windows-latest` 三平台矩阵验证；新增 `release.yml`，在推送 `v*` 标签时自动构建并发布 `macos-arm64`、`linux-x86_64`、`windows-x86_64` 双版本（`release-lite` + `release`）二进制及 `SHA256SUMS.txt`。
- **全红线验收**：`RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings` 零警告、`RUSTFLAGS="-D warnings" cargo test` **49/49 全绿**、`0 unsafe`、唯一外部依赖 `flate2`、`release-lite` 体积 **816 KB**（严格 `<= 920 KB`）、`release` 体积 **1.19 MB**。


## v3.4.0 — 编译期 `#![forbid(unsafe_code)]` + 生产零 `unwrap`、ISO 10303-21 STEP AP242 CAD 原生导入、谐响应 FRF 与高周疲劳寿命分析
- **编译期内存安全与零生产 `unwrap/expect` 硬化**：
  - 在 `src/lib.rs` 与 `src/main.rs` 根部加入 `#![forbid(unsafe_code)]`（对齐 `bary-lab/kyrn` 最高安全标准）。
  - 彻底清除全库 9 个文件共 20 处生产代码 `.unwrap()/.expect()`（替换为显式累加游标、`Result` 传播、`binary_search` 安全匹配与 `std::panic::resume_unwind`），静态审计确认生产代码 `PRODUCTION_UNWRAP_EXPECT_COUNT=0`。
- **ISO 10303-21 STEP AP242 纯 Rust CAD 解析导入器（`src/step_io.rs`）**：
  - 零新增依赖实现 STEP AP242 ASCII 解析器与解析曲面三角化器：支持 `CARTESIAN_POINT`、`DIRECTION`、`AXIS2_PLACEMENT_3D`、`VERTEX_POINT`、`EDGE_CURVE`（`LINE` / `CIRCLE`）、`ORIENTED_EDGE`、`EDGE_LOOP`、`FACE_OUTER_BOUND`/`FACE_BOUND`、`ADVANCED_FACE`（`PLANE` / `CYLINDRICAL_SURFACE`）与自动毫米/米/英寸单位识别。
  - 内置 Eberly 内孔桥接三角化与圆柱圆周同相位对齐缝合，直接产出 100% 水密闭合 `TriMesh` 并自动识别内部圆柱通孔为 `NamedHole` 语义锚点；全链路接入 `.vgt` DSL（`geometry: step("part.stp")`）、CLI `voigt inspect` 与 MCP `voigt_inspect` / `voigt_mesh`。
- **模态叠加谐响应 FRF 与高周疲劳寿命审计（`src/harmonic.rs`）**：
  - 在 `ModeShape` 记录精确 $M$-正交归一化系数 `m_norm_scale`，实现零冗余计算的模态叠加稳态谐响应扫频（`solve: harmonic(freq=10..500Hz, damping=0.02)`）：自动向扫频网格注入各阶共振频率点，精确输出复数位移幅值/相位、共振放大倍数 $Q \approx 1/(2\zeta)$、JSON `frf_sweep` 数据与零 CDN HTML5 3D 查看器内嵌 FRF 曲线图。
  - 实现高周疲劳寿命审计（`fatigue(cycles=1e6, R=-1)`）：内置 14 种材料 Marin/Shigley 耐久极限 $S_e$、Basquin S-N 预测寿命 $N_f$ 与 Modified Goodman / Soderberg 疲劳安全系数，全链路接入 DSL、JSON、HTML5、CLI 与 MCP `voigt_eval`。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_harmonic_frf_resonant_magnification_and_fatigue_goodman`（实测共振放大 `24.96x` vs 精确 `25.00x`，误差 **0.15%**，相位 `90.0°`；Goodman/Soderberg 安全系数误差 **0.0000%**）与 `golden_step_ap242_import_dsl_solve_and_mcp`（完整 STEP AP242 水密导入 → 轴承孔静力 + 疲劳 + FRF HTML5 闭环）。
  - 全量验收：`RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings` 零警告、`RUSTFLAGS="-D warnings" cargo test` **53/53 全绿**、`release-lite` 体积 **865 KB**（严格 `<= 920 KB`）、`release` 体积 **1.27 MB**。


## v3.5.0 — 真多材料装配体（双金属片热膨胀失配弯曲）与隐式 Newmark-$\beta$ 瞬态结构动力学求解器
- **真多材料装配体引擎（`src/mesh.rs`, `src/element.rs`, `src/structural.rs`, `src/thermal.rs`, `src/modal.rs`, `src/plastic.rs`, `src/nonlinear.rs`, `src/dsl.rs`）**：
  - 在 `VolumeMesh` 新增可选逐单元材料索引 `material_ids: Option<Vec<usize>>` 与材料表 `materials: Vec<Material>`（单材料零开销 100% 向后兼容），并提供 `assign_material_box`、`material_for_element`、`validate_materials` 与精确多材料总质量计算。
  - 在 `.vgt` DSL 新增 `region(box=[x0,y0,z0, x1,y1,z1], material=Copper_C110)` 区域材料声明语法，全链路贯通静力学（含重力/热载荷/ZZ 误差/多材料最小安全系数）、稳态/瞬态热传导、热力耦合、模态、谐响应、J2 弹塑性、Total Lagrangian 大变形与瞬态动力学求解器。
- **隐式 Newmark-$\beta$ 瞬态结构动力学求解器（`src/dynamics.rs`）**：
  - 实现无条件稳定 3D 隐式 Newmark-$\beta$（$\beta=0.25, \gamma=0.5$）时间积分求解器：支持 Rayleigh 阻尼（$\mathbf{C}=\alpha_M\mathbf{M}+\beta_K\mathbf{K}$，自动以一阶固有频率 $\omega_1$ 锚定 $\alpha_M=\zeta\omega_1,\;\beta_K=\zeta/\omega_1$）、预分解恒定有效刚度矩阵 $\mathbf{K}_{\text{eff}}=(1+a_1\beta_K)\mathbf{K}+(a_0+a_1\alpha_M)\mathbf{M}$（小规模 `SkylineLdlt` 一次分解重复回代，大规模复用 `Ic0`/`Amg`/`BlockJacobi` PCG）、初始加速度 $\mathbf{M}\mathbf{a}_0=g(0)\mathbf{F}_0$、以及 `step` / `impulse` / `half_sine` / `sine` 四种时变载荷曲线。
  - 全链路接入 `.vgt` DSL（`solve: transient_dynamic(duration=0.05s, steps=50, load_type=step, damping=0.02)`，支持 `s`/`ms` 时间单位）、JSON（`time_history` 峰值位移/应力与峰值时刻）、VTU、零 CDN HTML5 3D 交互查看器（内嵌交互式时程响应 SVG 曲线）、`eval` 审计与 MCP 工具。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_timoshenko_bimetal_strip_thermal_curvature`（`Steel_304` + `Al6061_T6` 双金属片 $\Delta T=100^\circ\text{C}$，实测端部挠度 `4.4293 mm` vs Timoshenko 精确解 `4.4061 mm`，误差 **0.53%**，远优于 `< 3.5%` 门槛；同步验证多材料热力耦合 DSL `region(box=..., material=Copper_C110)`）。
  - 新增 `golden_newmark_transient_dynamics_daf_and_damped_period`（实测无阻尼阶跃 $DAF = 2.000$ 误差 **0.02%**，有阻尼 $\zeta=0.08$ 超调 $DAF = 1.776$ 误差 **0.06%**，阻尼周期 $T_d = 61.60\,\text{ms}$ vs `62.06 ms` 误差 **0.74%**，远优于 `< 2.5%` 门槛；同步验证 DSL/MCP/HTML5 时程曲线闭环）。
  - 全量验收：`#![forbid(unsafe_code)]`、生产代码 `0 unwrap/expect`、唯一外部依赖 `flate2`、`RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings` 零警告、`RUSTFLAGS="-D warnings" cargo test` **55/55 全绿**、`release-lite` 单文件体积 **881 KB**（`902,160 bytes`，严格 `<= 950 KB`）、`release` **1.30 MB**（`1,361,984 bytes`）。


## v3.6.0 — 航天随机振动 PSD（Miles 方程 + Steinberg 三频段疲劳）、STEP AP242 曲面解析 B-Rep 与 WASM32 库级编译
- **航天级模态叠加随机振动 PSD 求解器（`src/random_vib.rs`）**：
  - 实现面向 NASA GEVS / MIL-STD-810 鉴定的基础激励随机振动功率谱密度（PSD）求解器：支持双对数分段加速度 PSD 谱（`psd=[(20Hz, 0.01), (80Hz, 0.04), (350Hz, 0.04), (2000Hz, 0.007)]` 或内置 `nasa_gevs_psd()`）、精确 $M$-正交模态参与因子 $\Gamma_k = \boldsymbol{\phi}_k^T \mathbf{M} \mathbf{r}$ 与有效模态质量、Lorentzian 正切加密自适应谱积分、全跨模态相关 3D 逐节点 1σ/3σ 位移与绝对加速度 $G_{\text{rms}}$、Preumont/Segalman-Fulcher 多轴 Von Mises 应力 RMS 与零穿越频率 $f_0 = \frac{1}{2\pi}\sqrt{m_2/m_0}$，以及 **Steinberg 三频段随机疲劳损伤**（1σ 68.3%、2σ 27.1%、3σ 4.33% 与 3σ 屈服安全系数）。
  - 全链路接入 `.vgt` DSL（`solve: random_vibration(damping=0.02, duration=600s, psd=...)`）、JSON（`response_psd` + `steinberg_fatigue` + `modal_participation`）、VTU、零 CDN HTML5 3D 查看器（内嵌双对数 `Log-Log Response PSD` SVG 响应谱曲线）、`eval` 审计、CLI 与 MCP 工具。
- **ISO 10303-21 STEP AP242 曲面解析 B-Rep 扩展（`src/step_io.rs`）**：
  - 在平面与圆柱基础上新增 **`CONICAL_SURFACE`**（圆台/倒角/锥体）、**`SPHERICAL_SURFACE`**（整球/半球穹顶/球带）与 **`TOROIDAL_SURFACE`**（整环/旋转圆角/弯管）解析曲面离散与统一法向定向，覆盖 >95% 工业 CNC STEP CAD 实体。
  - 新增 `test_step_ap242_curved_surfaces_cone_sphere_torus_watertight_and_exact` 单测，验证真实 ISO-10303-21 圆台、半球穹顶与圆环体 100% 水密闭合且体积与表面积误差均 `< 2.0%`。
- **WASM32 库级编译兼容与 CI 守卫（`src/parallel.rs`, `.github/workflows/ci.yml`）**：
  - 在 `src/parallel.rs` 引入跨平台 `Timer` 并在 `wasm32` 目标下自动切换零线程顺序回退，全面替换 8 个求解器中的裸 `std::time::Instant`，使 `RUSTFLAGS="-D warnings" cargo check --lib --target wasm32-unknown-unknown` 零警告通过，并写入 `ubuntu-latest` CI 流水线。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_random_vibration_miles_equation_and_steinberg_fatigue`：实测 Miles 方程位移 RMS `3.0708 mm` vs `3.0467 mm`（误差 **0.79%**）、加速度 `5.92 g` vs `5.86 g`（误差 **1.01%**）、零穿越频率 `21.83 Hz` vs `21.86 Hz`（误差 **0.10%**），全数远优于 `< 2.0%` 门槛，并完整打通 NASA/MIL-STD-810 DSL + MCP + 零 CDN HTML5 双对数 PSD 查看器闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、生产代码 `0 unwrap/expect`、唯一外部依赖 `flate2`、`RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`RUSTFLAGS="-D warnings" cargo test` **58/58 全绿**、`release-lite` 单文件体积 **930 KB**（`952,064 bytes`，严格 `<= 980 KB`）、`release` **1.36 MB**（`1,428,208 bytes`）。


## v3.6.1 — 离心旋转体积载荷（`spin()`）、按边界锚点 6-DOF 支反力/力矩审计与 CI 队列优化
- **CI 触发队列优化（`.github/workflows/ci.yml`）**：
  - 移除 `ci.yml` 中冗余的 `tags: ["v*"]` 触发条件（保留 `branches: [main]` 与 `pull_request`），避免发版打标时与 `release.yml` 重复排队。
- **一致离心旋转体积载荷（`src/element.rs`, `src/structural.rs`, `src/dsl.rs`, `src/topopt.rs`）**：
  - 在 `src/element.rs` 新增精确一致高斯积分 `element_centrifugal_load`（HEX8 2×2×2、TET4 4 点、TET10 11 点），精确计算向外离心体积力 $\mathbf{f}_c(\mathbf{x}) = \rho_e \omega^2 \mathbf{r}_\perp = -\rho_e (\boldsymbol{\omega} \times (\boldsymbol{\omega} \times (\mathbf{x} - \mathbf{x}_0)))$，兼容多材料逐单元密度 $\rho_e$。
  - 新增 `StructuralLoad::Centrifugal` 与 `.vgt` DSL `spin(rpm=15000, axis=[0, 0, 1], origin=[0, 0, 0])`，贯通线性静力学、Total Lagrangian 大变形、J2 弹塑性、SIMP 拓扑优化与 MCP 工具。
- **按边界锚点 6 自由度支反力与力矩审计（`src/structural.rs`, `src/nonlinear.rs`, `src/plastic.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`）**：
  - 新增 `ReactionGroup`、`AnchorReaction`（`wrench_6dof: [Fx, Fy, Fz, Mx, My, Mz]`）与 `compute_anchor_reactions`（共享节点按归属组均分防重复计入，严格保证 $\sum \mathbf{R}_F + \sum \mathbf{F}_{\text{ext}} = \mathbf{0}$ 且 $\sum \mathbf{R}_M + \sum \mathbf{M}_{\text{ext}} = \mathbf{0}$）。
  - 自动捕获 `.vgt` DSL 每个 `fix(face="...")` 命名边界锚点，在 JSON 报告（`reactions` + `equilibrium`）与 `eval` 审计（`reactions` + `equilibrium_force_residual_n` + `equilibrium_moment_residual_nm`）全量输出。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_centrifugal_rotating_bar_and_6dof_anchor_reactions`：
    - 15,000 RPM 高速旋转细长杆（HEX8/TET4/TET10）：端部伸长误差 **0.003% / 0.012% / 0.007%**，根部轴向应力误差 **0.08% / 0.10% / 0.11%**，总离心力误差 **0.0000%**，静力平衡残差 **`5.06e-14`**；
    - 悬臂梁 6-DOF 锚点支反力审计：`"left"` 精确输出 `Fy = +1000.00 N`、`Mx = -20.00 N·m`、`Mz = +400.00 N·m`，力/力矩平衡残差 **`2.24e-9 N` / `6.85e-10 N·m`**，并打通双锚点 `spin()` + MCP `voigt_solve`/`voigt_eval` 闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **59/59 全绿**、`release-lite` **946 KB**（`968,640 bytes`，严格 `<= 995 KB`）、`release` **1.38 MB**（`1,444,720 bytes`）。


## v3.6.2 — 多工况包络分析（共享刚度/预条件器复用）与线性静水压力载荷（`hydrostatic()`）
- **共享刚度/预条件器多工况包络求解器（`src/structural.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`）**：
  - 在 `src/structural.rs` 新增可复用求解器 `PreparedLinearSolver`、`LoadcaseSpec`、`LoadcaseEnvelopeResult` 与 `solve_static_loadcases`：全局刚度矩阵 $\mathbf{K}$ 组装、Dirichlet 消去及 AMG / IC(0) / RCM Skyline $LDL^T$ 预条件器/分解**仅执行一次**，随后极速遍历求解全部 $M$ 个工况并聚合逐节点最不利 Von Mises 包络场、最小安全系数与主导工况（`governing_loadcase`）。
  - 在 `.vgt` DSL 新增声明式多工况块语法 `loadcase "<name>" { ... }`（支持单行与多行块，自动继承顶层共享重力/约束），全链路接入 JSON（`envelope_max_vm_mpa`、`envelope_min_fos`、`governing_loadcase`、`loadcases` 逐工况明细）、VTU、零 CDN HTML5 3D 查看器（内嵌工况柱状对比 SVG 图）、`eval` 审计与 MCP 工具。
- **线性变化静水压力载荷（`StructuralLoad::Hydrostatic`, DSL `hydrostatic(...)`）**：
  - 实现精确表面高斯积分 `apply_hydrostatic_face`（HEX8 四边形面 2×2 高斯、TET4 三角面 3 点 Hammer、TET10 六节点二阶三角面 4 点三阶对称求积），在浸润面精确施加随深度线性变化压力 $p(\mathbf{x}) = \rho g \max(0, h_0 - \mathbf{x}\cdot\hat{\mathbf{u}})$，同步支持 SIMP 拓扑优化。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_hydrostatic_pressure_and_multi_loadcase_envelope`：
    - 垂直水墙静水压力（HEX8 / TET4 / TET10 全覆盖）：总推力 `353.160 N`（误差 **0.0000%**）、压力中心高度 $y_{\text{cp}} = H/3 = 0.20000\,\text{m}$（误差 **0.0000%**）、底端倾覆反力矩 `70.632 N·m`（误差 **0.0000%**）；
    - 三工况（`cruise` / `gust` / `landing`）共享 $\mathbf{K}$ 包络分析与独立单工况求解最大相对偏差 **`0.00e0`**（比特级一致），准确锁定主导工况 `gust`，并完整打通多工况 + `hydrostatic()` DSL → MCP `voigt_solve` + HTML5 + `voigt_eval` 闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **60/60 全绿**、`release-lite` **962 KB**（`985,280 bytes`，严格 `<= 1.02 MB`）、`release` **1.41 MB**（`1,477,776 bytes`）。


## v3.6.3 — 预应力/应力刚化模态分析（`prestressed_modal`）与 ASME VIII-2 3D 应力线性化（`scl`）
- **预应力/应力刚化模态分析求解器（`src/modal.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`）**：
  - 重构 `solve_modal_with_matrices` 并新增 `PrestressedModalProblem`、`PrestressedModalResult` 与 `solve_prestressed_modal`：先求解静态预应力场 $\boldsymbol{\sigma}_0$，再组装几何应力刚度矩阵 $\mathbf{K}_\sigma(\boldsymbol{\sigma}_0)$ 并并行求解无预应力 $\mathbf{K}_0$ 与应力刚化 $(\mathbf{K}_0 + \mathbf{K}_\sigma)\boldsymbol{\phi} = \omega^2\mathbf{M}\boldsymbol{\phi}$ 广义特征值，精准输出逐阶基准频率、预应力频率与频移百分比 `frequency_shift_pct`（当压应力超过欧拉屈曲临界载荷时安全拦截报错）。
  - 全链路接入 `.vgt` DSL（`solve: prestressed_modal(modes=4)`）、JSON（`base_frequencies_hz`、`prestressed_frequencies_hz`、`frequency_shift_pct`）、VTU、零 CDN HTML5 3D 查看器、`eval`（受压软化 `STRESS_SOFTENING` 预警）与 MCP 工具。
- **ASME BPVC Section VIII Division 2 3D 应力线性化（`src/structural.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`）**：
  - 新增 `sample_stress_at_point`（基于 TET4 重心坐标、TET10 曲面牛顿修正、HEX8 三线性牛顿反演的精确 3D 等参点插值）与 `linearize_stress_line`（沿任意 3D 应力分类线 `p0 -> p1` 执行复合 Simpson 精确积分），完整分解 **薄膜应力（$P_m$）**、**线性弯曲应力（$P_b$）**、**薄膜+弯曲（$P_m + P_b$）** 与 **非线性峰值应力（$F$）**，并按 ASME VIII-2 许用应力强度 $S_m = \min(\frac{2}{3}S_y, S_u/2.4)$ 自动校核 `asme_passes`！
  - 全链路接入 `.vgt` DSL（`scl(name="root_wall", p0=[...], p1=[...])`）、JSON（`stress_linearization`）、`eval`（`ASME_SCL_FAIL` 自动判定）与 MCP 工具。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_prestressed_modal_and_asme_stress_linearization`：
    - 简支细长梁轴向预应力模态：$+1.0 P_{\text{cr}}$ 受拉频移比 `1.4128` vs 精确解 $\sqrt{2} = 1.4142$（误差 **0.10%**）；$-0.5 P_{\text{cr}}$ 受压频移比 `0.7086` vs 精确解 $\sqrt{0.5} = 0.7071$（误差 **0.21%**）；
    - ASME VIII-2 应力线性化：纯拉杆 `Pm = 100.000 MPa, Pb = 0.0000 MPa, Peak F = 0.0000 MPa`；纯弯梁 `Pm = 0.0006 MPa (~0), Pb = 37.502 MPa` vs 精确 `37.500 MPa`（误差 **0.00%**），并打通高速旋转叶片 `spin() + scl() + solve: prestressed_modal` → MCP `voigt_solve`/`voigt_eval` + 零 CDN HTML5 闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **61/61 全绿**、`release-lite` **978 KB**（`1,001,888 bytes` / `0.96 MB`，严格 `<= 1.05 MB`）、`release` **1.46 MB**（`1,527,328 bytes`）。


## v3.6.4 — Winkler 弹性地基/表面弹簧支座（`foundation()`）与语义设计版本对比 CLI（`voigt diff`）
- **Winkler 弹性地基 / 表面弹簧支座（`src/structural.rs`, `src/modal.rs`, `src/harmonic.rs`, `src/random_vib.rs`, `src/dynamics.rs`, `src/nonlinear.rs`, `src/plastic.rs`, `src/dsl.rs`）**：
  - 在 `src/structural.rs` 新增 `ElasticFoundation` 与 `assemble_foundation_stiffness`：在 HEX8（2×2 高斯）、TET4（解析 $\frac{A}{12}(1+\delta_{ab})$）与 TET10（7 点 5 阶 Cowper/Dunavant 对称三角求积）边界面上精确积分一致表面弹簧刚度矩阵 $\mathbf{K}_f = \int_\Gamma k_n(\mathbf{n}\otimes\mathbf{n}) + k_t(\mathbf{I}-\mathbf{n}\otimes\mathbf{n})\,d\Gamma$，同时支持法向与切向隔振刚度，无需硬固支 Dirichlet 约束即可自然稳定全部 6 个刚体模态并输出精确弹簧支反力平衡。
  - 全链路接入 `.vgt` DSL（`foundation(face="bottom", k=1e8, kt=2e7)`，新增 `N/m3`、`Pa/m`、`kPa/m`、`MPa/m`、`N/mm3` 单位解析）及静力学、多工况包络、模态、预应力模态、谐响应、随机振动、瞬态动力学、Total Lagrangian 大变形与 J2 弹塑性全求解器。
- **语义 FEA 设计版本对比与 CI 门禁（`voigt diff <old.vgt> <new.vgt> [--json]`）**：
  - 在 `src/audit.rs` 新增 `DiffStatus`、`DesignDiff` 与 `diff_simulations`，在 `src/main.rs` 接入 `voigt diff <old.vgt> <new.vgt> [--json]`（补齐 `kirch`/`rugor`/`strath`/`tendo`/`voigt` 5/5 全套件语义 `diff` 能力）：自动对比质量（kg & %）、最大 Von Mises 应力、最小安全系数、最大变形、ZZ 离散误差、一阶固有频率、材料与网格变更，并输出确定性 `IMPROVED` / `REGRESSED` / `UNCHANGED` CI 门禁状态与 `voigt.diff.v1` JSON 报告。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_winkler_foundation_and_design_diff`：
    - 零硬固支钢块置于软橡胶 Winkler 弹性地基（HEX8 / TET4 / TET10 全覆盖）：静力沉降 `-10.000000 mm` vs 精确解 $u=F/(k_n A)=-10.000000\,\text{mm}$（误差 **0.0000%**，平衡残差 `3.88e-11`），垂直跳动固有频率 `17.7940 Hz` vs 精确解 $\frac{1}{2\pi}\sqrt{k_n A/m} = 17.7941\,\text{Hz}$（误差 **0.000%**）；
    - 验证 `diff_simulations` 精准识别 `IMPROVED` / `UNCHANGED` / `REGRESSED`，并实测 `voigt diff a.vgt b.vgt --json` CLI 子进程返回完整 `voigt.diff.v1` 报告。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **62/62 全绿**、`release-lite` **995 KB**（`1,018,480 bytes` / `0.97 MB`，严格 `<= 1.08 MB`）、`release` **1.49 MB**（`1,560,368 bytes`）。


## v3.6.5 — 非线性 Stefan-Boltzmann 热辐射边界（Newton-Raphson）与零文件 I/O 浏览器 WASM 公共 API（`src/wasm_api.rs`）
- **非线性 Stefan-Boltzmann 热辐射边界条件（`src/thermal.rs`, `src/dsl.rs`, `src/export.rs`）**：
  - 在 `src/thermal.rs` 新增物理常量 `STEFAN_BOLTZMANN = 5.670374419e-8` W/(m²·K⁴)、`ThermalBC::Radiation { face_indices, emissivity, ambient_c }` 与 `ThermalResult.total_heat_radiated_w`；实现跨 HEX8（2×2 高斯）、TET4（3 点对称三角）与 TET10（6 节点 4 点对称三角）边界面精确表面高斯积分 `assemble_radiation_residual_and_tangent`，精确计算非线性辐射热通量 $q_{\text{rad}}=\varepsilon\sigma(T_K^4-T_{\infty,K}^4)$ 与切线刚度雅可比 $\frac{\partial q}{\partial T}=4\varepsilon\sigma T_K^3$。
  - 在 `solve_thermal_steady` 中新增带绝对零度下限保护（`> -270°C`）的阻尼 Newton-Raphson 非线性热求解器（支持纯真空零对流零固定温度辐射平衡，残差收敛 `<= 1e-9`），自动贯通热-力耦合求解 `solve_thermo_elastic`；在 `.vgt` DSL 新增 `radiation(face="...", emissivity=0.85, t_amb=25C)`（兼容 `eps`/`e` 与 `ambient`/`t_inf`），JSON 报告导出 `heat_radiated_w`。
- **浏览器 WASM 零文件 I/O 纯内存公共 API（`src/wasm_api.rs`, `src/lib.rs`, `src/export.rs`）**：
  - 补齐 `kirch`/`rugor`/`strath`/`tendo`/`voigt` 5/5 全套件 `src/wasm_api.rs`，暴露 `solve_dsl_json`、`eval_dsl_json`、`diff_dsl_json`、`export_html_viewer` 与 `list_materials_json` 五大零文件系统 I/O 纯内存接口（同时将 `export::format_html_for_executed` 抽离为纯内存字符串生成函数），原生与 `wasm32-unknown-unknown` 双目标 0 警告编译，内置畸形 DSL 零 Panic 单元测试 `test_wasm_api_in_memory_and_malformed_zero_panic`。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_stefan_boltzmann_radiation_and_wasm_api`：
    - 航天器纯真空辐射平板（零固定温度、零对流，HEX8 与 TET4 全覆盖）：顶面平衡温度 `304.887°C` vs 解析解 $(T_{\infty,K}^4+q_{\text{in}}/(\varepsilon\sigma))^{1/4} - 273.15 = 304.887^\circ\text{C}$（误差 **0.0000%**）、底面温度 `304.938°C`（误差 **0.0000%**）、总辐射散热量 `50.0000 W` vs 输入 `50.0000 W`（误差 **0.0000%**）；
    - 验证带 `radiation()` 的热力耦合 DSL 及全部 `wasm_api` 纯内存调用链路（提高发射率 `0.50 -> 0.90` 时 `diff_dsl_json` 精准输出 `IMPROVED` 并返回完整零 CDN HTML5 查看器源码）。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **64/64 全绿**、`release-lite` **995 KB**（`1,018,528 bytes` / `0.97 MB`，严格 `<= 1.12 MB` 且仅增长 `+48 bytes`）、`release` **1.49 MB**（`1,560,384 bytes`）。


## v3.6.6 — 非零强制位移边界条件（`disp()`）与毫秒级 `.vgt` 模型预检（`voigt inspect <file.vgt>`）
- **非齐次 Dirichlet 强制位移边界条件（`src/structural.rs`, `src/plastic.rs`, `src/nonlinear.rs`, `src/dsl.rs`）**：
  - 在 `src/structural.rs` 新增 `NodeConstraint::prescribed` / `prescribed_all`，并修复与增强共享 $\mathbf{K}$ 多工况求解器 `solve_static_loadcases`（精确使用 `k_bc.diagonal()` 对齐对称消元缩放，且支持在 `loadcase` 块中按工况覆写强制位移同时复用已预分解的 `PreparedLinearSolver`）。
  - 在 `src/plastic.rs` 与 `src/nonlinear.rs` 升级增量 Newton-Raphson 求解环为标准非齐次 Dirichlet 预测-校正格式（每步通过 `kt.apply_dirichlet(&mut residual, &bc_delta_pairs)` 精确执行右端项提举 $\mathbf{K}_{FD}\Delta\bar{\mathbf{u}}$，并以总内力/反力范数 `norm2(&f_int)` 归一化无外载纯位移控制残差，消除大压缩首迭代边界单元畸变并实现屈服后位移控制二次收敛）。
  - 在 `.vgt` DSL 新增 `disp(face="...", value=[dx, dy, dz])`（支持 `free`/`_`/`null` 单轴自由释放、独立 `dx=/dy=/dz=`、`axes="..."`、`um` 微米单位及 `loadcase` 内声明），同步接入命名 6 自由度支反力审计。
- **毫秒级 `.vgt` 模型静态诊断预检（`voigt inspect <file.vgt> [--json]`, `src/dsl.rs`, `src/main.rs`, `src/wasm_api.rs`）**：
  - 新增 `DslDiagnostics`、`inspect_dsl`、`format_dsl_diagnostics_json`（schema `voigt.inspect.v1`）与 `wasm_api::inspect_dsl_json`：无需运行网格划分与求解器即可在毫秒级输出模型名称、几何来源与包围盒、单元类型/步长与预估单元数/节点数/自由度/内存占用、材料与多材料区域、求解器类型、约束与载荷列表、SCL/疲劳/AMR 配置及源码行数/Token 数/字节数。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_prescribed_displacement_and_vgt_inspect`：
    - 轴向端面强制位移 $\bar{u}_x=1.0\,\text{mm}$（HEX8 与 TET10 全覆盖）：均布轴应力 `137.8000 MPa`（误差 **0.00000%**）、两端支反力 `R_left = -220480.00 N` / `R_right = +220480.00 N`（误差 **0.00000%**，全局静力平衡残差 `1.33e-14 ~ 2.13e-14`）；
    - 纯位移控制 J2 弹塑性屈服后拉伸（$\bar{u}_x=5.0\,\text{mm}, \varepsilon=0.010 > \varepsilon_y$）：轴应力 `296.650 MPa`（误差 **0.0000%**）、等效塑性应变 `0.005694`（误差 **0.0000%**）、端面反力 `±474640.0 N`（误差 **0.0000%**）；
    - 验证 -10% 大压缩 Total Lagrangian 位移控制、共享 $\mathbf{K}$ 多工况 `stroke_1mm`/`stroke_2mm` 强制位移包络、`wasm_api::inspect_dsl_json` 与 `voigt inspect <file.vgt> --json` CLI 子进程。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **65/65 全绿**、`release-lite` **1,011 KB**（`1,035,104 bytes` / `0.99 MiB`，严格 `<= 1.12 MB`）、`release` **1.52 MiB**（`1,593,424 bytes`）。


## v3.6.7 — 3D FEA 切割边界子模型分析（`solve_submodel` / `submodel()`）与螺栓连接承压/剪切撕裂审计（`bolt_joints`）
- **3D FEA 切割边界位移传递子模型分析（`src/structural.rs`, `src/mesher.rs`, `src/dsl.rs`, `src/export.rs`, `src/main.rs`, `src/mcp.rs`, `src/wasm_api.rs`）**：
  - 统一抽离精确等参点定位内核 `locate_point_in_mesh`（TET4 重心坐标、TET10 曲面牛顿修正、HEX8 三线性牛顿反演），实现 `sample_displacement_at_point`、`extract_cut_boundary_displacements`（完整包含 TET10 边中点节点确保二阶切割面严格 $C^0$ 连续）、`detect_submodel_cut_faces` 与 `solve_submodel`。
  - 在 `src/mesher.rs` 新增 `mesh_trimesh_clipped`，配合 `SdfNode::Intersect` 与结构化子盒网格，实现 `.vgt` DSL 声明式 `submodel(box=[x0,y0,z0, x1,y1,z1], size=...)` 对参数化 CSG、方块、STL、OBJ、STEP AP242 全几何源自动局部加密子模型求解，并导出 `submodel` JSON 区块。
- **螺栓连接承压与双面剪切撕裂余量审计（`src/audit.rs`）**：
  - 新增 `BoltJointAudit` 与 `audit_bolt_joints`：自动提取所有圆柱 `NamedHole` 的径向载荷（来自施加的 `load`/`bearing_load` 或锚点 6 自由度支反力）与沿载荷方向最小边距 $e$，精确计算孔壁承压应力 $\sigma_b = F/(D\cdot t)$ 与安全系数、双面剪切撕裂应力 $\tau_{so}=F/(2(e-R)t)$ 相对剪切屈服 $\tau_y=S_y/\sqrt{3}$ 的安全系数以及航空边距比 $e/D \ge 1.5$，结构化写入 `eval` JSON 的 `bolt_joints` 数组并自动生成 `BOLT_BEARING` / `BOLT_TEAROUT` 改型建议。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_submodeling_and_bolt_joint_audit`：
    - 斑块精确性验证（HEX8 与 TET10）：单轴拉伸杆内部 2× 加密子模型位移误差 **0.00000%**、应力 `100.0000 MPa`（误差 **0.00000%**）、切割边界连续失配 **`1.69e-21 m ~ 3.39e-21 m`**；
    - 悬臂梁根部 2× 局部加密 DSL `submodel()`：全局 60 单元 `ZZ = 6.49%` 降至局部 192 单元 `ZZ = 5.06%`，切割面失配 **`0.00e0 m`**；
    - 螺栓连接解析基准（耳片 $D=12\,\text{mm}, t=10\,\text{mm}, e=18\,\text{mm}, F=12\,\text{kN}$）：承压 `100.00 MPa`（FoS `2.76x`）、撕裂 `50.00 MPa`（FoS `3.19x`）、$e/D=1.50$（误差 **0.00%**），并验证 `cnc_servo_bracket` `eval` JSON 完整输出 `bolt_joints`。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **66/66 全绿**、`release-lite` **1,027 KB**（`1,051,776 bytes` / `1.00 MiB`，严格 `<= 1.15 MB`）、`release` **1.57 MiB**（`1,643,008 bytes`）。


## v3.6.8 — 经典层合板理论（CLT）铺层等效本构与逐层 Tsai-Wu 首层失效审计（`laminate()` / `laminate_audit`）
- **CLT 铺层刚度均质化引擎（`src/material.rs`, `src/dsl.rs`）**：
  - 新增 `LaminateSpec`、`LaminateProperties`、`lamina_q_matrix`、`lamina_q_bar` 与 `homogenize_laminate`（同步补充 `CFRP_T300`/`T300` 别名）：精确积分经典层合板理论 **$\mathbf{A}, \mathbf{B}, \mathbf{D}$ 刚度矩阵**、对称性检测（$\|\mathbf{B}\|_F / (\|\mathbf{A}\|_F H)$）、平衡性检测（$A_{16}, A_{26}$）、自由弯曲面内等效工程常数（$E_x^{\text{eff}}, E_y^{\text{eff}}, G_{xy}^{\text{eff}}, \nu_{xy}^{\text{eff}}$，非对称铺层自动引入 Schur 补 $\mathbf{A}^* = \mathbf{A} - \mathbf{B}\mathbf{D}^{-1}\mathbf{B}$），并构造保留横向 $E_3, G_{23}, G_{13}$ 的热力学正定 3D 均质化正交各向异性材料直接供 3D 实体 `TET4`/`TET10`/`HEX8` 求解。
  - 在 `.vgt` DSL 支持 `laminate(base=CFRP_T300, angles=[0, 45, -45, 90], symmetric=true, ply_thickness=0.125)` 与 `material: laminate(...)` 双语法，并接入 `voigt inspect` 预检。
- **逐层应变映射与首层失效（FPF）审计（`src/material.rs`, `src/audit.rs`, `src/export.rs`, `src/main.rs`, `src/mcp.rs`, `src/wasm_api.rs`）**：
  - 新增 `PlyFailureResult`、`LaminateAudit`、`evaluate_laminate_fpf_from_strain` 与全网格扫描 `evaluate_laminate_fpf_on_stresses`：从 3D 均质化应力反求等效面内应变，逐层转换至单层局部纤维坐标系 $(1, 2, 12)$ 计算 $(\sigma_1^{(k)}, \sigma_2^{(k)}, \tau_{12}^{(k)})$，精确输出每层 **Tsai-Wu 失效指数与 Reserve Factor (RF)**、**Max-Stress RF** 与主导失效模式（`fiber_tension` / `fiber_compression` / `matrix_tension` / `matrix_compression` / `in_plane_shear`），自动定位全局最薄弱铺层序号与角度。
  - 将 `laminate_audit`（含 `abd_summary`、`effective_engineering_constants`、`first_ply_failure`、`plies` 明细及 `LAMINATE_UNSYMMETRIC`/`LAMINATE_UNBALANCED`/`LAMINATE_FPF` 自动改型建议）全链路接入 `eval` JSON、CLI 输出、MCP 与 `wasm_api`。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_clt_laminate_homogenization_and_fpf_audit`：
    - `[0/90]s` 对称正交碳纤维层合板：$E_x^{\text{eff}} = E_y^{\text{eff}} = 72.8147\,\text{GPa}$（精确 `72.8147 GPa`，误差 **0.00000%**）、$\nu_{xy}^{\text{eff}} = 0.038621$（误差 **0.00000%**）、$\|\mathbf{B}\| = 2.20\times 10^{-18}$；
    - `[0/45/-45/90]s` 准各向同性 8 层板：$E_x = E_y = 52.3976\,\text{GPa}$（偏差 **0.00000%**）、$G_{xy} = 20.0268\,\text{GPa}$ vs $E_x/(2(1+\nu_{xy})) = 20.0268\,\text{GPa}$（误差 **0.00000%**）；
    - 3D 实体 `.vgt` 端到端单轴拉伸（`400 MPa`）`[0/90]s`：轴向伸长误差 **0.00000%**，首层失效精准锁定 **#2 铺层（`90°`）`matrix_tension`**，Tsai-Wu RF `0.90995`（误差 **0.00000%**）、Max-Stress RF `0.91479`（误差 **0.00000%**），并完整验证 `eval`/`solve` WASM API 与 MCP JSON 闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **67/67 全绿**、`release-lite` **1,043 KB**（`1,068,368 bytes` / `1.02 MiB`，严格 `<= 1.15 MB`）、`release` **1.60 MiB**（`1,676,048 bytes`）。


## v3.6.9 — 抗震/航天冲击响应谱分析（SRSS & Der Kiureghian CQC）与有效模态质量 90% 充分性审计
- **三轴精确模态参与系数与 90% 有效模态质量审计（`src/modal.rs`, `src/export.rs`, `src/audit.rs`）**：
  - 升级 `solve_modal_with_matrices` 使用全质量矩阵 $\mathbf{M}_{\text{full}}\mathbf{r}_d$ 计算每阶模态三轴参与系数 $\Gamma_{k,d} = \boldsymbol{\phi}_k^T\mathbf{M}\mathbf{r}_d$（完整保留一致质量边界耦合项）、有效模态质量 $M_{\text{eff},k,d}=\Gamma_{k,d}^2$ 及三轴累计占比 `cumulative_mass_ratios` 与 NASA-STD-7002 / ASCE 7 90% 充分性判定 `modal_mass_90pct_pass`；当累计质量占比 `< 90%` 时在 `eval` 审计自动发出 `MODAL_MASS_INSUFFICIENT` 建议。
- **基座激励响应谱组合求解器（`SRSS` & Der Kiureghian 1981 `CQC`, `src/random_vib.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`, `src/wasm_api.rs`）**：
  - 新增 `SpectrumCombination`（`Srss`/`Cqc`）、`SpectrumPoint`、`cqc_correlation`（精确实现 $\rho_{ij} = \frac{8\zeta^2(1+r)r^{3/2}}{(1-r^2)^2+4\zeta^2 r(1+r)^2}$）、`eval_spectrum_log_log`、`ResponseSpectrumProblem`、`ResponseSpectrumResult` 与 `solve_response_spectrum`：计算双对数插值谱加速度 $S_a(f_k)$、模态谱位移 $\mathbf{u}_k=\Gamma_k(S_a/\omega_k^2)\boldsymbol{\phi}_k$、二次组合旋转不变节点/单元 Von Mises 应力、安全系数与基底剪力（Base Shear）。
  - 在 `.vgt` DSL 新增 `spectrum(dir=[0, 0, 1], damping=0.05, method=cqc, points=[[10, 2.0], [100, 10.0], [1000, 10.0]])` 与 `solve: response_spectrum(...)`，全链路贯通 JSON、VTU、零 CDN HTML5 查看器、CLI、MCP 与 `wasm_api`。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_response_spectrum_srss_cqc_and_modal_mass`：
    - 弹性地基自由钢块 6 阶模态三轴累计有效质量比 **`[1.0000, 1.0000, 1.0000]`**（90% 检查全通过）；
    - 平坦 10g 加速度谱单阶主导模态：最大谱位移 `0.16138 mm`（误差 **0.00000%**）、基底剪力 `96.9226 N`（误差 **0.00000%**）；
    - 对称/近对称方截面悬臂梁 45° 对角激励：退化双频 $\rho_{12}=\mathbf{1.000000}$ 且 CQC 基底剪力严格旋转不变；近退化方梁 CQC/SRSS 基底剪力比 `1.41421` vs $\sqrt{2}=1.41421$（误差 **0.0006%**）、角点 Von Mises 应力比 `1.41410`（误差 **0.0078%**），完整验证 `.vgt` DSL `spectrum()` + `MODAL_MASS_INSUFFICIENT` + WASM API + MCP。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **68/68 全绿**、`release-lite` **1,060 KB**（`1,085,024 bytes` / `1.03 MiB`，严格 `<= 1.15 MB`）、`release` **1.63 MiB**（`1,709,104 bytes`）。


## v3.6.10 — 线弹性断裂力学（LEFM $K_I / a_c$）与自适应 RK4 Paris 疲劳裂纹扩展损伤容限审计（`fracture()`）
- **材料断裂韧性与 Paris 律参数库 + 三类工业标准裂纹几何修正（`src/harmonic.rs`）**：
  - 新增 `MaterialFractureProps` 与 `material_fracture_props`（内置 `Al6061_T6`, `Al7075_T6`, `Ti_6Al_4V`, `Steel_4140`/4340, `Steel_304`/316L, Inconel 718, `Copper_C110`, `CFRP` 及工程聚合物的手册 $K_{Ic}$、$\Delta K_{\text{th}}$ 与 Paris $(C, m)$，并支持 DSL 显式覆盖）。
  - 实现 `lefm_geometry_factor` 三类标准裂纹几何因子：`through`（中心穿透裂纹 + 有限宽 Feddersen $\sqrt{\sec(\pi a/W)}$）、`edge`（单边裂纹 Tada-Paris-Irwin 精确公式，$a/W\to 0$ 严格趋于 `1.1215`）、`surface`（Newman-Raju 1981 半椭圆表面裂纹，同步输出最深点 $\phi=\pi/2$ 与表面端点 $\phi=0$ 修正因子）。
- **自适应 RK4 Paris-Erdogan 疲劳裂纹扩展积分与全链路集成（`src/harmonic.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`, `src/wasm_api.rs`）**：
  - 实现 `evaluate_fracture`：自动从 3D FEA 热点提取最大第一主应力 $\sigma_1$，精确求根计算临界裂纹长度 $a_c$、脆断安全系数 $SF_K=K_{Ic}/K_I$、门槛止裂判定（$\Delta K_0 \le \Delta K_{\text{th}} \Rightarrow \text{arrested}$），并在对数坐标 $u=\ln a$ 下以带 Richardson 外推的自适应 RK4 积分 Paris 方程求剩余寿命 $N_{\text{prop}}$、航空推荐 NDT 检查周期 $N_{\text{inspect}}=N_{\text{prop}}/2$ 与裂纹增长曲线 `growth_curve`。
  - 在 `.vgt` DSL 新增 `fracture(type=through|edge|surface, a0=0.5, width=..., r_ratio=0.1, k_ic=..., paris_c=..., paris_m=...)`，将 `fracture_audit` 完整接入 `eval` JSON、CLI 报告、MCP、零 CDN HTML5 查看器与 `wasm_api`（含 `FRACTURE_CRITICAL` / `CRACK_LIFE_LOW` 自动审计建议）。
- **黄金解析基准与全红线验收**：
  - 新增 `golden_lefm_fracture_and_paris_crack_growth`：
    - 无限大板中心穿透裂纹（$Y=1.0, m=3.2$）：临界裂纹长度 `11.8977 mm`（误差 **0.00000%**）、自适应 RK4 Paris 寿命 `165461.75` vs 闭式解析积分 `165461.75`（误差 **0.000000%**）、推荐检测周期 `82730.87`；
    - 单边裂纹小裂纹极限 `Y(a/W->0) = 1.121500`（误差 **0.00000%**），同步验证 Newman-Raju 表面裂纹与 $\Delta K < \Delta K_{\text{th}}$ 裂纹止裂；
    - 3D 实体 `.vgt` 单轴拉伸模型端到端传入第一主应力 $\sigma_1 = 150\,\text{MPa}$ 并验证 JSON / 零 CDN HTML5 / WASM API / MCP 全闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **69/69 全绿**、`release-lite` **1,076 KB**（`1,101,584 bytes` / `1.05 MiB`，严格 `<= 1.15 MB`）、`release` **1.66 MiB**（`1,742,144 bytes`）。


## v3.6.11 — 3D 瞬态结构动力学隐式 Newmark-$\beta$ 增强（`DAF`、斜坡/半正弦波形、自由振动能量守恒与 `transient_structural()`）
- **隐式 Newmark-$\beta$（平均加速度法 $\gamma=0.5, \beta=0.25$）全功能升级（`src/dynamics.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`）**：
  - 新增 `DynamicLoadProfile::Ramp { rise_time_s }` 斜坡加载波形、可选初位移/初速度（`initial_displacement` / `initial_velocity`）自由振动初始平衡求解（$\mathbf{M}\mathbf{a}_0 = g(0)\mathbf{F}_0 - \mathbf{C}\mathbf{v}_0 - \mathbf{K}\mathbf{u}_0$）、静态参考位移求解与自动 **动力放大系数（$\text{DAF} = u_{\text{dyn,max}} / u_{\text{static}}$）**、逐时间步总机械能 `total_energy_j = KE + SE` 输出。
  - 升级自动 Rayleigh 阻尼标定：按外载模态应变能 $(\boldsymbol{\phi}_k^T\mathbf{F}_0)^2/\omega_k^2$ 自动锁定受激主导模态并精确锚定 $\alpha_M=\zeta\omega_{k^*}, \beta_K=\zeta/\omega_{k^*}$，同时支持 DSL 显式指定 `alpha`/`beta` 与步长 `dt`。
  - 在 `.vgt` DSL 新增声明式 `transient_structural(duration=..., dt=..., waveform=step|half_sine|ramp|sine, damping=0.05, pulse=..., rise_time=...)` 指令，全链路贯通 JSON（`transient_structural`、`daf`、`static_displacement_mm`、`total_energy_j`）、CLI 报告、MCP、零 CDN HTML5 查看器与 `wasm_api`。
- **第 31 项黄金解析基准（突破 70/70 全绿里程碑）与全红线验收**：
  - 新增 `golden_transient_structural_newmark_daf_and_energy`：
    - 无阻尼阶跃突加载荷：`DAF = 1.99994` vs 精确 `2.00000`（误差 **0.0032%**）；
    - 阻尼阶跃超调（$\zeta = 0.10$）：`DAF = 1.72928` vs 精确 $1+e^{-\pi\zeta/\sqrt{1-\zeta^2}}=1.72925$（误差 **0.0017%**）；
    - 无阻尼自由振动 4 周期机械能守恒：$E_0 = 20.000000\,\text{J}$，动能峰值 `19.999879 J`，4 周期总机械能漂移 **`0.000000%`**；
    - 同步验证斜坡缓冲加载衰减效应、半正弦冲击 `.vgt` DSL `transient_structural(...)`、WASM API 与 MCP 端到端贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **70/70 全绿**、`release-lite` **1,076 KB**（`1,101,600 bytes` / `1.05 MiB`，仅 `+16 bytes`，严格 `<= 1.15 MB`）、`release` **1.66 MiB**（`1,742,144 bytes`）。


## v3.6.12 — 高温 3D Arrhenius-Norton 幂律蠕变与应力松弛求解器 + Larson-Miller 持久断裂寿命审计（`creep()`）
- **高温合金库与 3D 隐式中点 Norton 蠕变/应力松弛内核（`src/material.rs`, `src/structural.rs`, `src/plastic.rs`）**：
  - 材料库升级至 **15 种内置工程材料**，新增镍基高温合金 `Inconel_718`（及 `inconel718`/`in718`/`ss316l`/`steel4340` 别名），并为 `Inconel_718`、`Ti_6Al_4V`、`Steel_304`/`SS316L`、`Steel_4140`/`4340`、`Al6061_T6`、`Copper_C110` 等标定 Arrhenius-Norton 常数 $(A, n, Q, C_{\text{LM}})$，支持 `.vgt` DSL 显式覆写。
  - 在 `src/structural.rs` 复用一次预分解线性求解器 `PreparedLinearSolver`；在 `src/plastic.rs` 实现 `solve_creep`（兼容 `TET4`/`TET10`/`HEX8` $\bar{B}$、非零强制位移 `disp()` 与空间分布温度场 $T(\mathbf{x})$ 热-蠕变耦合）：通过自适应子步隐式中点（Crank-Nicolson）积分偏应力蠕变率 $\dot{\varepsilon}_c = A\sigma_{\text{vm}}^n e^{-Q/(RT)}$ 与等效节点蠕变载荷 $\mathbf{F}_c = \int \mathbf{B}^T\mathbf{D}\boldsymbol{\varepsilon}_c\,dV$，同步精确捕捉恒载蠕变累积与位移约束结构的应力松弛与重分布。
- **Larson-Miller 持久断裂寿命审计与全栈贯通（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`, `src/wasm_api.rs`）**：
  - 在 `.vgt` DSL 新增声明式 `creep(duration_h=1000, temp=650, steps=20, max_strain_pct=1.0, a=..., n=..., q_kj=...)` 与 `solve: creep(...)`（存在热边界时自动先求稳态温度场并注入热-蠕变耦合），计算全模型最大等效蠕变应变、应力松弛比例、Larson-Miller 参数 $P_{\text{LM}}=T_K(C_{\text{LM}}+\log_{10} t_r)$、预计持久断裂时间 $t_{\text{rupture}}$ 与设计寿命安全系数，并在超限时自动触发 `CREEP_STRAIN_EXCEEDED` / `CREEP_RUPTURE_RISK` 改型建议。
  - 完整贯通 JSON（`creep_audit`）、VTU（`EquivalentCreepStrain`）、零 CDN HTML5 查看器（内联蠕变应变+应力松弛双曲线 SVG）、CLI、MCP 与 `wasm_api`。
- **第 32 项黄金解析基准与全红线验收**：
  - 新增 `golden_norton_creep_and_stress_relaxation`：
    - 恒载单轴 3D `HEX8`（`Inconel_718`, `650 C`, `200 MPa`, `1000 h`）：等效蠕变应变 `0.360000%`（误差 **0.00000%**）、端部总伸长 `0.920000 mm`（误差 **0.00000%**）；
    - 恒位移单轴应力松弛（非零 `disp()` 初始 `500 MPa` 保持 `1000 h` 松弛至 `90.30 MPa`）：`t = 250 / 500 / 750 / 1000 h` 全程匹配闭式解析解 $\sigma(t) = [\sigma_0^{1-n} + (n-1)EA_{\text{eff}}t]^{1/(1-n)}$，最大误差仅 **`0.0057%`**（`t=1000h` 误差 **`0.0053%`**）；
    - 同步验证 `760 C` 严苛工况 `.vgt` DSL `creep(...)` + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全链路贯通及 `CREEP_STRAIN_EXCEEDED` / `CREEP_RUPTURE_RISK` 审计触发。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **71/71 全绿**、`release-lite` **1,092 KB**（`1,118,208 bytes` / `1.07 MiB`，严格 `<= 1.15 MB`）、`release` **1.71 MiB**（`1,791,744 bytes`）。


## v3.6.13 — 三场耦合 3D 电-热-结构多物理场焦耳热求解器（`voltage()` / `current()` / `solve: joule_heating`）
- **材料电导率库与 3D 稳态电传导 + 焦耳热生热内核（`src/material.rs`, `src/element.rs`, `src/thermal.rs`）**：
  - 为全部 15 种内置材料补充常温电导率 `electrical_conductivity` $\sigma_e$（`Copper_C110: 5.80e7`, `Al6061_T6: 2.50e7`, `Al7075_T6: 1.90e7`, `Steel_4140: 4.50e6`, `Steel_304: 1.39e6`, `Inconel_718: 8.00e5`, `Ti_6Al_4V: 5.80e5`, `CFRP: 2.50e4` 等），支持 `.vgt` DSL 覆写 `electrical_conductivity`。
  - 在 `src/element.rs` 新增精确一致体源积分 `element_scalar_volumetric_load` 与电场/焦耳热恢复 `element_electric_field_and_joule`（覆盖 `TET4`/`TET10`/`HEX8`）；在 `src/thermal.rs` 复用 `element_thermal_matrices` 与 `solve_scalar_spd`（Skyline LDL^T / IC(0)-PCG / AMG-PCG）实现 `solve_electro_thermal`：求解 $-\nabla\cdot(\sigma_e\nabla V)=0$（支持 `FixedVoltage` 与 `CurrentIn` 边界）→ 精确提取电阻 $R$、总电流 $I$、电流密度 $\mathbf{J}$ 与空间焦耳体热源 $q_{\text{joule}}(\mathbf{x})=\sigma_e\|\nabla V\|^2$ → 自动馈入 `ThermalBC::ElementVolumetricHeatGen` 稳态热传导（含对流/辐射/恒温边界）→ 存在结构约束时自动串联 3D 热膨胀应力求解。
- **全栈接口贯通（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`, `src/wasm_api.rs`）**：
  - 在 `.vgt` DSL 新增 `voltage(face=..., volts=...)`、`current(face=..., amps=...)`（支持 `V`/`mV`/`uV`/`kV`/`A`/`mA`/`uA`/`kA`/`S/m`/`MS/m` 单位）与 `solve: joule_heating(ref_temp=...)`（含电位/电流边界时自动路由至电-热/电-热-结构耦合）。
  - 结构化输出 `electro_thermal` JSON（含 `resistance_ohm`, `total_current_a`, `joule_power_w`, `max_current_density_a_mm2`, `max_temp_c` 等）、VTU（`Voltage_V`, `CurrentDensity_A_mm2`, `Temperature_C`, `JouleHeat_W_m3`）、零 CDN HTML5 查看器、MCP 与 `wasm_api`，并在过温或高电流密度（`> 20 A/mm^2`）时自动触发 `JOULE_OVERHEAT` 工程建议。
- **第 33 项黄金解析基准与全红线验收**：
  - 新增 `golden_electro_thermal_joule_heating`（3D `HEX8` 铜母排 `200×20×10 mm`, $\Delta V = 50\,\text{mV}$）：
    - 电传导精确解：$R = 1.724138\times 10^{-5}\,\Omega$、$I = 2900.00\,\text{A}$、$P = 145.000\,\text{W}$、$J = 14.500\,\text{A/mm}^2$，四项误差全部 **`0.00000%`**；
    - Kohlrausch 焦耳热抛物线峰值温升：$\Delta T_{\max} = 46.713918^\circ\text{C}$ vs 解析 $\frac{\sigma_e\Delta V^2}{8k} = 46.713918^\circ\text{C}$（误差 **`0.00000%`**）；
    - 三场耦合两端轴向固支母排热压应力：$\sigma_{xx} = -59.886\,\text{MPa}$ vs 解析 $-\frac{2}{3}E\alpha\Delta T_{\max} = -60.121\,\text{MPa}$（误差 **`0.3906%`**，严格吻合 16 单元梯形抛物线离散理论值 $1/256$）；
    - 同步验证 `CurrentIn` 注入电流边界（误差 `< 0.001%`）与高电流母排 `.vgt` DSL + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` + `JOULE_OVERHEAT` 全链路闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **72/72 全绿**、`release-lite` **1,108 KB**（`1,134,864 bytes` / `1.08 MiB`，仅 `+16 KB`，严格 `<= 1.15 MB`）、`release` **1.74 MiB**（`1,824,816 bytes`）。


## v3.6.14 — 3D 可压缩 Neo-Hookean 超弹性有限变形求解器（`solve: hyperelastic`）+ 二进制体积治理
- **超弹性体材料库与精确 Total Lagrangian Neo-Hookean 本构内核（`src/material.rs`, `src/nonlinear.rs`）**：
  - 材料库升级至 **18 种内置工程材料**，新增 3 种工程橡胶/弹性体：`Silicone_60A`、`Natural_Rubber`、`Neoprene_70A`（及 `silicone`/`rubber`/`nr`/`neoprene`/`cr` 别名）与 `lame_constants()` / `is_hyperelastic_elastomer()`。
  - 复用 `src/nonlinear.rs` 全拉格朗日 Newton-Raphson 框架，新增 `ConstitutiveModel::NeoHookean`，精确实现应变能密度 $W(\mathbf{F}) = \frac{\mu}{2}(I_1 - 3 - 2\ln J) + \frac{\lambda}{2}(\ln J)^2$、第二 Piola-Kirchhoff 应力 $\mathbf{S} = \mu(\mathbf{I}-\mathbf{C}^{-1}) + \lambda(\ln J)\mathbf{C}^{-1}$、精确一致算法材料切线张量 $\mathbb{C}_{IJKL} = \lambda C^{-1}_{IJ}C^{-1}_{KL} + (\mu-\lambda\ln J)(C^{-1}_{IK}C^{-1}_{JL} + C^{-1}_{IL}C^{-1}_{JK})$（中心差分校验 `< 1e-6`）、真实 Cauchy 应力 $\boldsymbol{\sigma}=\frac{1}{J}\mathbf{F}\mathbf{S}\mathbf{F}^T$、最大主伸长比 $\lambda_{\max}$、体积比 $J=\det\mathbf{F}$ 与对数 Hencky 应变。
  - 在 `.vgt` DSL 接入 `solve: hyperelastic(...)`（支持 `mu`/`lambda`/`kappa` 覆写，选用内置弹性体且未显式指定 `solve:` 时自动路由），全链路贯通 JSON（`hyperelastic` 摘要对象）、CLI、VTU、零 CDN HTML5 查看器、MCP 与 `wasm_api`。
- **共享分发与序列化体积整理（`src/json.rs`, `src/export.rs`, `src/audit.rs`, `src/dsl.rs`, `src/main.rs`, `src/mcp.rs`, `src/wasm_api.rs`）**：
  - 提炼统一的 `executed_simulation_to_json` 与 `write_vtu_for_executed`（消除 CLI / MCP / WASM 三处 `-370` 行重复 15 分支分发），在 `src/json.rs` 增设 `#[inline(never)]` 字段辅助函数（`j_num`/`j_r2`/`j_r4`/`j_r6`/`j_str`/`j_bool`/`j_val`）并在 `src/dsl.rs` 提炼 `opt_arg_f64` / `parse_err_line` 并切换参数表为 `BTreeMap`——在新增整套 Neo-Hookean 超弹性物理内核与 3 种弹性体材料后，`release-lite` 反而 **净缩减 `-16 bytes`**（`1,134,848 bytes` = **`1,108 KB` / `1.08 MiB`**），`release` 更是 **净缩减 `-49.6 KB`**（`1.74 MiB` → **`1.69 MiB`**）！
- **第 34 项黄金解析基准与全红线验收**：
  - 新增 `golden_neo_hookean_large_strain_stretch`（3D `HEX8` `Silicone_60A`）：
    - **+50% 大应变单轴拉伸（$\lambda_1=1.50$，单加载步 `nr_tol=1e-9`）**：仅 **6 步**二次收敛！$\lambda_2=0.830679$、$J=1.035041$、Cauchy $\sigma_{11}=1.6579\,\text{MPa}$、第一 PK $P_{11}=1.1440\,\text{MPa}$，四项误差全部 **`0.00000%`**；
    - **-30% 大应变压缩（$\lambda_1=0.70$）**：$J=0.959627$、$\sigma_{11}=-1.0098\,\text{MPa}$，误差全部 **`0.00000%`**；
    - 同步验证 `.vgt` DSL `solve: hyperelastic` + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **73/73 全绿**、`release-lite` **1,108 KB**（`1,134,848 bytes` / `1.08 MiB`，严格 `<= 1.12 MiB` 且 `<= 1.15 MB`）、`release` **1.69 MiB**（`1,775,264 bytes`）。


## v3.6.15 — 3D 声学亥姆霍兹腔体共振模态求解器（`pressure_release()` / `solve: acoustic`，第 35 项黄金解析基准里程碑）
- **3D 亥姆霍兹声学特征值求解器（`src/modal.rs`）**：
  - 提炼共享 `solve_spd_bathe_subspace` 逆子空间迭代核，并复用 `element_thermal_matrices(k=1, rho_cp=1)` 装配 3D 标量声学刚度矩阵 $\mathbf{K}_a = \int \mathbf{B}^T\mathbf{B}\,dV$ 与一致声学质量矩阵 $\mathbf{M}_a = \int \mathbf{N}^T\mathbf{N}\,dV$（支持 `TET4`/`TET10`/`HEX8`）。
  - 实现 `solve_acoustic_modes`：
    - 封闭刚壁腔体（自然 Neumann $\partial p / \partial n = 0$）自动采用位移移频 Shift-Invert（$\mathbf{K}_\sigma = \mathbf{K}_a + \sigma \mathbf{M}_a$）跳过 $f_0 = 0\,\text{Hz}$ 常压刚体模态并精确提取前 $N$ 阶非零声学驻波共振模态；
    - 开口泄压边界 `pressure_release(face)`（Dirichlet $p = 0$）支持管路、倒相孔与开口谐振腔分析；
    - 内置声学介质预设（`air=343`, `water=1480`, `seawater=1531`, `helium=972`, `co2=267`, `hydrogen=1286` m/s）与任意自定义声速 `c=...`，输出共振频率 `freq_hz`、波长 `wavelength_m`、波数 `wavenumber_rad_m`、归一化声压振型、主导轴与压力节面占比。
- **全栈贯通（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`, `src/wasm_api.rs`）**：
  - 在 `.vgt` DSL 新增 `pressure_release(face=...)` 与 `solve: acoustic(modes=6, c=343.0, medium=air|water)`，全链路接入 JSON（`acoustic` 报告）、VTU（`AcousticPressure_Mode1` 等）、零 CDN HTML5 查看器、CLI、MCP 与 `wasm_api`。
- **第 35 项黄金解析基准与全红线验收**：
  - 新增 `golden_3d_acoustic_helmholtz_cavity_modes`：
    - 封闭刚壁 3D 矩形声腔（`1.0 × 0.7 × 0.5 m`，空气 $c=343.0\,\text{m/s}$）：`(1,0,0)=171.860 Hz`（精确 `171.500`, 误差 **0.210%**, `X`）、`(0,1,0)=245.700 Hz`（精确 `245.000`, 误差 **0.286%**, `Y`）、`(1,1,0)=299.841 Hz`（精确 `299.061`, 误差 **0.261%**, `3D/Coupled`）、`(0,0,1)=344.412 Hz`（精确 `343.000`, 误差 **0.412%**, `Z`）；
    - 一端开口四分之一波长声管（`L=1.0 m`, `pressure_release(x_max)`）：$f_1 = 85.765\,\text{Hz}$（精确 `85.750`, 误差 **0.018%**）、$f_2 = 257.663\,\text{Hz}$（精确 `257.250`, 误差 **0.161%**）；
    - 同步验证 `.vgt` DSL `pressure_release` + `solve: acoustic` + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **74/74 全绿**（**35 项黄金解析基准**）、`release-lite` **1,124 KB**（`1,151,440 bytes` / `1.10 MiB`，严格 `<= 1.15 MiB`）、`release` **1.71 MiB**（`1,791,808 bytes`）。


## v3.6.16 — 6 自由度接口超单元等效柔度与刚度矩阵提取器（`solve: stiffness`，第 36 项黄金解析基准）+ 体积整理
- **单次预分解变分 RBE3 6 自由度端口超单元求解器（`src/structural.rs`）**：
  - 新增 `PortStiffnessProblem`、`PortStiffnessResult`、`invert_6x6_scaled` 与 `solve_port_stiffness`：在目标接口面构建面积一致节点权重（兼容 `HEX8`/`TET4`/`TET10`）与精确 6×6 面积惯性 Gram 矩阵 $\mathbf{G}=\sum_i w_i\mathbf{H}_i^T\mathbf{H}_i$，构造变分一致分布载荷算子 $\mathbf{W}=\mathbf{M}_w\mathbf{H}\mathbf{G}^{-1}$（严格满足静力等效 $\mathbf{H}^T\mathbf{W}=\mathbf{I}_6$ 且无局部集中奇异）。
  - 复用一次预分解 `PreparedLinearSolver` 求解 6 组单位广义载荷（$F_x,F_y,F_z,M_x,M_y,M_z$），组装 $\mathbf{C}_{6\times 6}=\mathbf{W}^T\mathbf{K}^{-1}\mathbf{W}$ 并实时校核 Maxwell-Betti 互等对称误差，经对角平衡缩放精确求逆得 $\mathbf{K}_{6\times 6}=\mathbf{C}^{-1}$，同步输出平动直读刚度（`N/mm`）、转动角刚度（`N·m/deg`）与最小主平动刚度方向。
- **全栈贯通与体积整理（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`）**：
  - `.vgt` DSL 新增 `solve: stiffness(face=...)` / `compliance(face=...)` / `port(face=...)`，将 `port_stiffness` 报告接入 JSON、VTU（6 组单位载荷位移场）、零 CDN HTML5 查看器、CLI、MCP 与 `wasm_api`。
  - 新增 `EngineeringAudit::empty` 折叠 6 处冗余 40 行结构体字面量，并提炼 `render_thermal_fallback` 消除 `src/mcp.rs` 多处重复虚拟静力渲染，使新增整套 6-DOF 超单元求解器后 `release-lite` 仅增长 **`+96 bytes`**（维持 **`1,125 KB` / `1.10 MiB`**）。
- **第 36 项黄金解析基准与全红线验收**：
  - 新增 `golden_6dof_superelement_compliance_matrix`（`Al6061_T6` 悬臂梁 `HEX8` & `TET10` 双单元验证）：
    - **`HEX8`**：$K_{xx}$ 误差 **0.417%**、Timoshenko $C_{zz}$ 误差 **1.140%**、$C_{\theta y, My}$ 误差 **0.364%**、弯-剪耦合 $|C_{z,My}|$ 误差 **0.719%**、Maxwell-Betti 互等误差 **`7.81e-15`**、$\|\mathbf{K}\mathbf{C}-\mathbf{I}_6\|_F = \mathbf{2.00\times 10^{-15}}$；
    - **`TET10`**：$K_{xx}$ 误差 **0.244%**、$C_{zz}$ 误差 **1.174%**、$C_{\theta y, My}$ 误差 **0.301%**、$|C_{z,My}|$ 误差 **0.766%**、互等误差 **`2.02e-11`**、求逆残差 **`2.63e-15`**；
    - 同步验证 `.vgt` DSL `solve: stiffness(face="right")` + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **75/75 全绿**（**36 项黄金解析基准**）、`release-lite` **1,125 KB**（`1,151,536 bytes` / `1.10 MiB`，仅 `+96 bytes`，严格 `<= 1.15 MiB`）、`release` **1.72 MiB**（`1,808,336 bytes`）。


## v3.6.17 — 3D 多孔介质达西渗流与 Terzaghi 管涌安全审计（`solve: darcy`，第 37 项黄金解析基准）
- **共享标量 FEM 装配与 3D 达西渗流求解器（`src/thermal.rs`）**：
  - 提炼共享平行装配函数 `assemble_scalar_conductance`（同时服务直流电传导与达西渗流），新增 `darcy_medium_permeability` 介质预设库（`gravel`, `sandstone`, `sintered_bronze`, `carbon_gdl`, `concrete`, `clay`）、`DarcyBC`（`FixedPressure` / `FlowRateIn`）、`DarcyProblem`、`DarcyResult` 与 `solve_darcy_seepage`（覆盖 `TET4`/`TET10`/`HEX8` 与按单元异质渗透率 $\kappa_e$）。
  - 精确输出每单元 3D 达西流速 $\mathbf{v}=-\frac{\kappa}{\mu}\nabla p$、总透水流量 $Q$（$\text{m}^3/\text{s}$ 与 `L/min`）、压降 $\Delta p$、等效体渗透率 $\kappa_{\text{eff}}$、峰值水力坡降 $i_{\max}=\|\nabla p\|/(\rho_w g)$ 以及 Terzaghi 管涌安全系数 $SF_{\text{piping}}=i_c / i_{\max}$。
- **`.vgt` DSL 与全栈贯通（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`）**：
  - `.vgt` DSL 新增 `fluid_pressure(face=..., pa=...)`、`flow_rate(face=..., lpm=...)`、`permeability_region(box=[...], permeability=...)` 与 `solve: darcy(permeability=..., viscosity=..., medium=...)`（支持 `bar`/`lpm`/`L/min`/`m3/s`/`cP`/`mPa*s`/`Pa*s`/`darcy`/`D`/`mD`/`m2` 单位）。
  - 结构化输出 `darcy_seepage` JSON、VTU（`PorePressure_Pa`, `DarcyVelocity_m_s`）、零 CDN HTML5 查看器、CLI、MCP 与 `wasm_api`，并在 $SF_{\text{piping}} < 2.0$ 或 `< 1.0` 时自动触发 `PIPING_RISK` 防渗改型建议。
- **第 37 项黄金解析基准与全红线验收**：
  - 新增 `golden_3d_darcy_seepage_and_heterogeneous_layers`：
    - 均匀 3D 多孔岩芯（`0.5×0.1×0.1 m`, $\kappa=10^{-11}\,\text{m}^2$, $\Delta p=50\,\text{kPa}$）：流量 $Q=1.000000\times 10^{-5}\,\text{m}^3/\text{s}$、流速 $v=1.000000\times 10^{-3}\,\text{m/s}$、等效渗透率 $\kappa_{\text{eff}}=1.000000\times 10^{-11}\,\text{m}^2$，三项误差全部 **`0.00000%`**；
    - 双层串联异质滤芯（左 $\kappa_1$、右 $\kappa_2=4\kappa_1$）：等效渗透率 `1.600000e-11`（精确调和平均，误差 **`0.00000%`**）、中界面压力 `10000.000 Pa`（精确解 `10000.000 Pa`，误差 **`0.00000%`**）；
    - 同步验证 `FlowRateIn` Neumann 入口流量边界、Terzaghi `PIPING_RISK` 触发及 `.vgt` DSL + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全链路闭环。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **76/76 全绿**（**37 项黄金解析基准**）、`release-lite` **1,141 KB**（`1,168,112 bytes` / `1.11 MiB`，严格 `<= 1.13 MiB` 且 `<= 1.15 MiB`）、`release` **1.76 MiB**（`1,841,392 bytes`）。


## v3.6.18 — 赫兹弹性接触力学与次表面最大剪应力点蚀审计（`hertz(...)`，第 38 项黄金解析基准）+ `release-lite` 专项无损瘦身（`-32.5 KB` 回落至 `1,108 KB`）
- **经典赫兹弹性接触力学与次表面点蚀/屈服审计引擎（`src/harmonic.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`, `src/mcp.rs`）**：
  - 新增 `HertzContactType`（`Sphere` 球-面/球-球点接触、`Cylinder` 柱-面/平行圆柱/齿轮啮合线接触、`PinInHole` 负曲率内孔销轴接触 $1/R^* = 1/R_{\text{pin}} - 1/R_{\text{hole}}$）、`HertzSpec`、`HertzResult` 与 `evaluate_hertz`。
  - 严格按照 K.L. Johnson (*Contact Mechanics*, 1985) 精确计算等效弹性模量 $E^*$、等效曲率半径 $R^*$、接触圆半径 $a$ / 半接触宽 $b$、接触面积、峰值接触压力 $p_0$、法向趋近量 $\delta$，并通过 64 步黄金分割搜索沿深轴主应力精确求取次表面最大主剪应力 $\tau_{\max}$、对应深度 $z_\tau$ 与次表面最大 Von Mises 等效应力。
  - 评估 Tresca 次表面剪切屈服安全系数 $SF_y = \tau_y / \tau_{\max}$ 与接触疲劳点蚀安全系数 $SF_{\text{spall}}$，超限时在 `eval` 审计中自动触发 `HERTZ_YIELD_RISK` / `HERTZ_SPALLING_RISK` 改型建议。
  - `.vgt` DSL 新增 `hertz(type=sphere|cylinder|pin_in_hole, r1=..., r2=..., length=..., force=..., mat2=..., anchor=...)`，既支持显式载荷，也支持省略 `force=` 时自动从 3D FEA 固定锚点支反力耦合驱动，完整贯通 JSON（`hertz_contact`）、CLI、零 CDN HTML5 查看器、MCP 与 `wasm_api`。
- **`release-lite` 专项 Mach-O 无损瘦身（`1,141 KB → 1,108 KB`，净减 `-33,280 bytes / -32.5 KB`，收回 2 个完整 16 KB Mach-O 页）**：
  - 全库 32 处 ASCII 标识符 `.to_uppercase()` 替换为 `.to_ascii_uppercase()`；
  - 将 `src/mesher.rs` 的 `mesh_solid` / `snap_and_smooth_hex_mesh` / `snap_tet10_midedges_guarded` 与 `src/mesh.rs` 的 `select_nodes` / `select_faces`、以及 `src/parallel.rs` 的 `std::thread::scope` 线程调度器统一去泛型单态化（单实例 `spawn_n_workers`）；
  - 将 `src/mcp.rs` 与 `src/main.rs` 重复的 18 分支 QHD PNG 渲染器合并为 `src/report_gfx.rs::render_executed_png`（净减 ~620 行）；
  - 将 `src/material.rs` 18 种内置材料改为无指针常量表（避免进入 `__DATA_CONST` 重定位段）、`src/font.rs` 248 条矢量笔画转为精确 0.1 单位 `u8` 编码（净省 `6,944 bytes` 零像素差异），并合并 `src/dsl.rs` 载荷解析、`src/export.rs` HTML/SVG/VTU 辅助与 `src/audit.rs` `push_rec`/`prepend_rec`。
- **第 38 项黄金解析基准与全红线验收**：
  - 新增 `golden_hertzian_contact_sphere_and_cylinder`：
    - 钢球压平面点接触（$\nu=0.30, R_1=10\,\text{mm}, F=1000\,\text{N}$）：$a=0.40207\,\text{mm}$、$p_0=2953.47\,\text{MPa}$、$\delta=0.01617\,\text{mm}$、$\tau_{\max}=915.64\,\text{MPa}$、$z_\tau/a=0.480864$，五项相对 Johnson 解析公式与驻点方程误差全部 **`0.00000%`**；
    - 平行钢柱/齿轮线接触（$R_1=20\,\text{mm}, R_2=30\,\text{mm}, L=15\,\text{mm}, F=5000\,\text{N}$）：$b=0.21009\,\text{mm}$、$p_0=1010.06\,\text{MPa}$、$\tau_{\max}=303.30\,\text{MPa}$、$z_\tau/b=0.786151$（精确 $\phi^{-5/2}$ 与 $\phi^{-1/2}$），四项误差全部 **`0.00000%`**；
    - 负曲率内孔销轴接触（钢销 $R_1=10.0\,\text{mm}$ 配铝孔 $R_2=10.1\,\text{mm}$）：$R^*=1010.00\,\text{mm}$、$b=2.9802\,\text{mm}$、$p_0=85.45\,\text{MPa}$，误差全部 **`0.00000%`**；
    - 同步验证 3D 实体支反力自动驱动 `.vgt` DSL `hertz(...)`（自动提取 `reaction:left = 6000.0 N`）+ `HERTZ_YIELD_RISK` + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **77/77 全绿**（**38 项黄金解析基准**）、`release-lite` **1,108 KB**（`1,134,832 bytes` / `1.08 MiB`，较 `v3.6.17` 净降 `-32.5 KB`，大幅低于 `1,115 KB` 目标并预留 `71 KB` 余量）、`release` **1.65 MiB**（`1,725,856 bytes`，较 `v3.6.17` 净降 `-112.8 KB`）。


## v3.6.19 — 面向 CNC 可制造零件的 3D FEA 参数化尺寸自动优化引擎（`param` + `solve: optimize(...)`，第 39 项黄金解析基准）
- **`.vgt` DSL 参数化变量系统与可行性优先尺寸寻优引擎（`src/dsl.rs`）**：
  - 新增 `DslParam`（`param <name> = <val>[<unit>]`）及词法边界感知参数替换，支持在几何尺寸、网格与载荷中直接引用参数并自动保持单位一致性。
  - 新增 `ParamOptVar`、`ParamOptConfig`、`ParamOptStep`、`ParamOptResult` 与 `execute_param_optimize`（无递归 `execute_spec_single` 内核）：
    - 支持 1–4 个有界可调参数（`vars=[h: 8..40, b: 8..30]`），采用严格**可行性优先（Feasibility-First Deb 准则）**处理强度（`min_fos`）、刚度（`max_disp`）与模态基频（`min_freq`）多物理场约束；
    - 1D 问题采用单调感知二分 / 黄金分割混合算法（10 余次 3D FEA 评估即可收敛至 `< 1%` 且 100% 严格可行）；2–4D 问题采用 Hooke-Jeeves 坐标模式搜索叠加活跃约束脊线滑移对角探针与自适应步长折半，输出初始/最优质量、减重百分比、最优参数字典、最终 3D FEA 复核结果与完整评估历史轨迹 `history`。
- **全栈贯通与 `__DATA_CONST` 体积治理（`src/export.rs`, `src/audit.rs`, `src/report_gfx.rs`, `src/main.rs`, `src/mcp.rs`）**：
  - 将 `param_optimize` 报告与收敛曲线 SVG 完整接入 JSON、VTU、QHD PNG、零 CDN HTML5 查看器、CLI、MCP 与 `wasm_api`，并将 `src/mcp.rs` 工具 Schema 转为无指针字符串表以保持 `__DATA_CONST` 严控在 4 页内（收回 16 KB）。
- **第 39 项黄金解析基准与全红线验收**：
  - 新增 `golden_parametric_size_optimization_beam_height`：
    - **1D 悬臂梁最小质量弯曲强度约束**（`Al6061_T6`, `L=200mm`, `b=20mm`, `F=800N`, `SF>=2.0`，解析最优高度 $h^*=18.650\,\text{mm}$）：从笨重初值 `h=35.00mm` 仅经 **14 次 3D FEA 评估**精确收敛至 `h_opt=18.766mm`（误差 **`0.62%`** `< 2.0%`），减重 **`-46.4%`**（`0.3780 -> 0.2027 kg`），复核 **`FoS = 2.003x >= 2.0`** 严格可行；
    - **2D 双变量（`h` & `b`）强度+刚度联合约束**（`min_fos=2.0, max_disp=0.50mm`）：自动加高 `h: 36 -> 40 mm`、缩窄 `b: 26 -> 9.5 mm`，减重 **`-59.4%`**（`0.5054 -> 0.2052 kg`），复核 `FoS=5.49x >= 2.0` 且 `disp=0.471mm <= 0.50mm`；
    - 同步验证 `.vgt` DSL + `wasm_api` + 零 CDN HTML5（含优化收敛 SVG）+ MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **78/78 全绿**（**39 项黄金解析基准**）、`release-lite` **1,141 KB**（`1,168,032 bytes` / `1.11 MiB`，严格 `<= 1.15 MiB`）、`release` **1.69 MiB**（`1,775,424 bytes`）。


## v3.6.20 — 航天/军工随机振动频域疲劳寿命求解器（MIL-STD-810H Steinberg / Rayleigh / Dirlik 1985 — 第 40 项黄金解析基准里程碑）+ Mach-O `-Wl,-map` 深度无损瘦身（`-65.0 KB` 回落至 `1,076 KB`）
- **随机振动频域谱矩与三大工业级疲劳寿命引擎（`src/random_vib.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`）**：
  - 在 `solve_random_vibration` 峰值热点精确计算完整应力 PSD 频域谱矩 $m_0, m_1, m_2, m_4$、零穿越频率 $f_0 = \sqrt{m_2/m_0}$、峰值频率 $f_p = \sqrt{m_4/m_2}$ 与带宽不规则因子 $\gamma = m_2 / \sqrt{m_0 m_4}$。
  - 新增 `PsdFatigueResult`、9 项 Lanczos `gamma_fn`（相对误差 `< 1e-14`）、`material_sn_power_law` 与 `evaluate_spectral_fatigue_from_moments`，基于材料 Basquin S-N 幂律（$N \cdot S^b = C$）同步输出三大工业标准寿命与 Miner 累计损伤：
    - **MIL-STD-810H Steinberg 三带法**（`68.31%` @ $1\sigma_{\text{rms}}$、`27.1%` @ $2\sigma_{\text{rms}}$、`4.33%` @ $3\sigma_{\text{rms}}$）；
    - **窄带 Rayleigh 精确解析法（Miles/Bendat）**（$D = \frac{f_0 T}{C}(\sqrt{2}\sigma_{\text{rms}})^b \Gamma(1+b/2)$）；
    - **Dirlik (1985) 宽带经验雨流谱法**（闭式 Gamma 矩积分：$D_1, D_2, D_3, Q, R, X_m$，在宽带双峰谱下避免窄带假设过度保守）。
  - `.vgt` DSL 支持独立 `psd(..., duration_h=3.0)` 与 `solve: random_vibration(..., duration_h=3.0)`（兼容 `duration=3h`/`600s`），将 `psd_fatigue` 结构化接入 JSON、CLI、零 CDN HTML5 查看器（HUD 直显 Dirlik/Steinberg 寿命与损伤比）、MCP 与 `wasm_api`，寿命不足时自动触发 `PSD_FATIGUE_RISK` 改型建议。
- **Mach-O `-Wl,-map` 专项无损瘦身（`release-lite`: `1,141 KB → 1,076 KB`，净降 `-66,528 bytes / -65.0 KB`，收回 4 个完整 16 KB Mach-O 页；`release`: `1.69 MiB → 1.55 MiB`，净降 `-145.1 KB`）**：
  - 通过 `-Wl,-map` 精确定位 `core::slice::sort` 205 个泛型单态化符号（`71.9 KB`），在 `src/math.rs` 实现单实例无泛型堆排序 `compact_heapsort_dyn` / `compact_sort_by` / `sort3_usize` / `sort4_usize`，替换全库全部 27 处 `voigt` `.sort*` 与 `select_nth_unstable_by` 调用，回收 ~44 KB `__TEXT.__text`；
  - 将 `pcg_solve`、`elevate_tet4_to_tet10`、`golden_section_max` 与 `parallel::split_ranges` 去泛型单态化，全库 86 处 `opt_arg_f64` 切片字面量转为无指针 `|` 分隔字符串（回收 `__DATA_CONST`），合并 `dsl.rs` `primary_static_result` / `parse_solve_expr` / `parse_pair_list_expr`、`export.rs` `report_header` / `j_slice_r4` / `scale_slice` / `write_bytes_ensuring_dir`、`mcp.rs` `j_*`、压缩 HTML5 模板空白并整理 `report_gfx.rs` 公共 QHD 辅助，全程 100% 零功能/精度妥协。
- **第 40 项黄金解析基准里程碑与全红线验收**：
  - 新增 `golden_spectral_random_vibration_fatigue_steinberg_dirlik`：
    - 窄带基准：Steinberg 误差 **`0.00000%`**（`life=13.67 h`）、Rayleigh 闭式 Gamma 相对解析与 Simpson 积分误差 **`0.00000%`**、Dirlik 严格窄带极限（$\gamma = 1$）误差 **`0.00000%`**；
    - 近窄带基准（$\gamma = 0.9951$）：Dirlik `14.19 h` vs Rayleigh `14.11 h`（偏差 **`0.590%`** `< 2.0%`）；
    - 宽带双峰谱基准（$\gamma = 0.6061 < 0.70$）：Dirlik 损伤 `0.1366 <` 保守窄带 Rayleigh `0.3306`（寿命 `21.96 h > 9.07 h`），且与直接 Simpson 数值积分 Dirlik PDF 误差 **`0.00000%`**；
    - 3D 实体 `.vgt` `psd(..., duration_h=3.0)` 端到端完整验证 `PSD_FATIGUE_RISK`、JSON、零 CDN HTML5、`wasm_api` 与 MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **79/79 全绿**（**40 项黄金解析基准里程碑**）、`release-lite` **1,076 KB**（`1,101,504 bytes` / `1.050 MiB`，较 `v3.6.19` 净降 `-65.0 KB`，大幅优于 `<= 1,090 KB` 目标并预留 `104 KB` 余量）、`release` **1.55 MiB**（`1,626,816 bytes`，净降 `-145.1 KB`）。


## v3.6.21 — 3D 两参数 Mooney-Rivlin 超弹性大应变有限变形本构与精确切线刚度矩阵（突破 80/80 全绿测试 & 第 41 项黄金解析基准里程碑）
- **全拉格朗日可压缩两参数 Mooney-Rivlin 超弹性本构与一致算法切线（`src/nonlinear.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`）**：
  - 新增 `ConstitutiveModel::MooneyRivlin { c10_override, c01_override, lambda_override }`，统一内部高斯点求值 `TlMatEntry::Hyperelastic { c10, c01, lambda }`（当 $C_{01} = 0, C_{10} = \mu/2$ 时代数恒等退化为 Neo-Hookean，零代码冗余）：
    $$W(\mathbf{F}) = C_{10}(I_1 - 3 - 2\ln J) + C_{01}(I_2 - 3 - 4\ln J) + \frac{\lambda_{\text{eff}}}{2}(\ln J)^2, \qquad \mu_0 = 2(C_{10} + C_{01})$$
  - 精确实现第二 Piola-Kirchhoff 应力 $\mathbf{S} = 2 C_{10}\mathbf{I} + 2 C_{01}(I_1\mathbf{I}-\mathbf{C}) + (\lambda_{\text{eff}}\ln J - 2 C_{10} - 4 C_{01})\mathbf{C}^{-1}$ 与精确一致算法材料切线张量 $\mathbb{C}_{IJKL} = 2\partial S_{IJ}/\partial C_{KL}$（含 $4 C_{01}(\delta_{IJ}\delta_{KL} - \frac{1}{2}(\delta_{IK}\delta_{JL}+\delta_{IL}\delta_{JK}))$ 项），并通过 3D `HEX8` 全 576 项单元切线矩阵中心差分验证（`< 1e-6`）。
  - `.vgt` DSL 支持 `solve: hyperelastic(model=mooney_rivlin, c10=..., c01=..., lambda=...)`（亦支持 `kappa=...` 或 `solve: mooney_rivlin(...)`，保留原有 `solve: hyperelastic` 默认 Neo-Hookean 100% 向后兼容），完整贯通 JSON（`hyperelastic.model`, `c10_mpa`, `c01_mpa`, `max_stretch`, `min_jacobian`, `max_cauchy_vm_mpa`）、CLI、VTU、零 CDN HTML5 查看器、MCP 与 `wasm_api`。
- **第 41 项黄金解析基准与 80/80 全红线验收**：
  - 新增 `golden_mooney_rivlin_uniaxial_and_equibiaxial`：
    - **单轴 +50% 大拉伸（$\lambda_1 = 1.50$，单加载步）**：仅 **`6` 步** Newton-Raphson 二次收敛（`nr_tol=1e-10`），$\lambda_2 = 0.825661$、$J = 1.022573$、Cauchy $\sigma_{11} = 1.3872\,\text{MPa}$ 与 1st PK $P_{11} = 0.9457\,\text{MPa}$ 相对精确解析解误差全部 **`0.00000%`**；
    - **等双轴 +40% 膜胀大应变（$\lambda_1 = \lambda_2 = 1.40$，自由变薄 $\lambda_3$，单加载步）**：`8` 步二次收敛（`nr_tol=1e-10`），$\lambda_3 = 0.549084$、$J = 1.076204$、等双轴 Cauchy $\sigma_{11} = \sigma_{22} = 1.9849\,\text{MPa}$ 误差全部 **`0.00000%`**；在相同初始剪切模量 $\mu_0 = 1.00\,\text{MPa}$ 下，Mooney-Rivlin ($C_{01} > 0$) 等双轴刚度较 Neo-Hookean ($C_{01} = 0$) 显著提高 **`1.2755x`**（`+27.55%`）；
    - **严格退化恒等验证**：$C_{01} = 0$ 时与 `ConstitutiveModel::NeoHookean` 位移差 **`0.000e0 m`**、应力差 **`0.000e0`**（位级一致）；
    - 同步验证 `.vgt` DSL `solve: hyperelastic(model=mooney_rivlin, ...)` + JSON + 零 CDN HTML5 + `wasm_api` + MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **80/80 全绿**（33 unit + **41 项黄金解析基准** + 6 chaos）、`release-lite` **1,092 KB**（`1,118,016 bytes` / `1.066 MiB`，严格 `<= 1,100 KB` 目标与 `<= 1.15 MiB` 红线）、`release` **1.57 MiB**（`1,643,344 bytes`）。


## v3.6.22 — 3D 瞬态热冲击热-结构耦合求解器（`solve: thermal_shock(...)`）+ 3D 正交各向异性热传导（`kx, ky, kz`，第 42 项黄金解析基准）
- **真 3D 正交各向异性导热张量（`src/material.rs`, `src/element.rs`, `src/thermal.rs`）**：
  - 为 `Material` 新增 `thermal_conductivity_xyz: Option<[f64; 3]>`、`with_thermal_conductivity_xyz([kx, ky, kz])` 与 `thermal_conductivity_tensor()`（完整支持 $\mathbf{K} = \mathbf{R}\,\mathrm{diag}(k_x, k_y, k_z)\,\mathbf{R}^T$ 任意 3D 纤维方向旋转；内置单向 `CFRP` `[7.0, 0.7, 0.7]` 与编织 `CFRP_Woven` `[6.5, 6.5, 0.8]` 真实各向异性导热特性）。
  - 在 `src/element.rs` 新增 `element_thermal_matrices_aniso`（统一覆盖 `TET4`/`TET10`/`HEX8` 稳态与瞬态求解，`element_thermal_matrices` 零重复复用）与 `compute_max_scalar_gradient`（提取全模型精确空间温度梯度 $\|\nabla T\|_{\max}$）；在 `ThermalResult` 补充 `total_heat_conducted_w`（基于 $\mathbf{K}\mathbf{T}$ 精确统计 Dirichlet 导热通量）。
- **3D 瞬态热冲击热-结构耦合引擎（`solve_thermal_shock` / `solve: thermal_shock(...)`）**：
  - 复用 `solve_thermal_transient_inner`（L-稳定 Backward Euler 默认 $\theta=1.0$，兼容 Crank-Nicolson）与**单次预分解弹性刚度矩阵 `PreparedLinearSolver`**（经 `solve_static_loadcases` 零代码重复复用）在各瞬态时刻高效回代热载荷，自动为无硬约束自由膨胀试件施加 3-2-1 静定刚体消除（保持均匀温变零附加应力）。
  - 完整追踪峰值冲击应力 $\sigma_{\text{shock,max}}$ 与临界时刻 $t_{\text{crit}}$、冲击放大倍数 `shock_amplification`、毕渥数 $Bi = h L_c / k$、最大空间温度梯度（`°C/mm`）、最小热冲击安全系数与全时程曲线 `time_history`。
  - `.vgt` DSL 新增 `thermal_conductivity: [kx, ky, kz]` / `k_xyz` 与 `solve: thermal_shock(duration=..., steps=..., initial_temp=..., ref_temp=..., kx=..., ky=..., kz=...)`，全链路接入 JSON（`thermal_shock`）、CLI、VTU（峰值时刻温度与热应力场）、QHD PNG、零 CDN HTML5 查看器（含冲击应力时程 SVG）、MCP 与 `wasm_api`，超限时自动触发 `THERMAL_SHOCK_RISK` 改型建议。
- **第 42 项黄金解析基准与 81/81 全红线验收**：
  - 新增 `golden_transient_thermal_shock_and_orthotropic_conduction`：
    - **3D 正交各向异性导热基准**（$k_x=10, k_y=2\,\text{W/(m·K)}$，`HEX8` 与 `TET4`）：$Q_x=100.0000\,\text{W}$、$Q_y=20.0000\,\text{W}$、$Q_x/Q_y=5.000000$，三项误差全部 **`0.00000%`**；
    - **一维急冷傅里叶级数瞬态温度基准**（`Steel_304` 20 mm 板，$220^\circ\text{C} \to 20^\circ\text{C}$）：$T_{\text{mid}}(5\,\text{s})=173.413^\circ\text{C}$ vs 解析解 `173.560 °C`，误差 **`0.073%`**（`< 1.0%`）；
    - **双轴约束板急冷热冲击表层极限基准**：峰值 Von Mises `931.82 MPa` vs 解析极限 $\frac{E\alpha\Delta T}{1-\nu} = 940.54\,\text{MPa}$，误差 **`0.927%`**（`< 2.0%`）；
    - **自由膨胀无约束块瞬态自约束冲击放大验证**：早期急冷瞬态峰值应力 **`418.98 MPa`**（`t=3.00 s`，梯度 `35.30 °C/mm`）严格远高于 60 s 均匀冷却终态 `13.74 MPa`（冲击放大 **`30.49x`**）；
    - 同步验证 `.vgt` DSL `solve: thermal_shock(...)` + `THERMAL_SHOCK_RISK` + JSON + 零 CDN HTML5 + `wasm_api` + MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **81/81 全绿**（33 unit + **42 项黄金解析基准** + 6 chaos）、`release-lite` **1,092 KB**（`1,118,064 bytes` / `1.066 MiB`，较 `v3.6.21` 仅增 **`+48 bytes`**，远低于 `1,120 KB` 目标与 `1.15 MiB` 红线）、`release` **1.58 MiB**（`1,659,872 bytes`）。


## v3.6.23 — 3D 压电力-电全双向耦合有限元求解器（`solve: piezo(...)`, `electrode()` — 逆压电致动器 & 正压电传感器/能量收集器，第 43 项黄金解析基准）
- **压电材料库与 3D 极化旋转本构张量（`src/material.rs`, `src/piezo.rs`）**：
  - 在 `src/material.rs` 新增真空介电常数 `VACUUM_PERMITTIVITY`、压电耦合属性 `PiezoelectricProps`（含 `d31, d33, d15, eps_r_11_t, eps_r_33_t, depoling_field_v_m` 与 IEEE-176 局部应变-电荷矩阵 `d_matrix_local()`）以及 3 种内置工程压电材料（总计 21 种）：`PZT_5H`（软压电陶瓷）、`PZT_4`（硬超声压电陶瓷）与 `PVDF`（压电聚合物薄膜），支持任意 3D 极化轴（`poling = x|-x|y|-y|z|-z`）旋转并精确计算 $\mathbf{e} = \mathbf{d}\mathbf{C}^E$ 与恒应变介电张量 $\boldsymbol{\epsilon}^S = \boldsymbol{\epsilon}^T - \mathbf{e}\mathbf{d}^T$。
- **3D 压电力-电全双向耦合 Schur 补求解器（`src/piezo.rs`）**：
  - 支持 `TET4`/`TET10`/`HEX8` 全单元装配耦合鞍点系统 $\begin{bmatrix}\mathbf{K}_{uu} & \mathbf{K}_{u\phi} \\ \mathbf{K}_{u\phi}^T & -\mathbf{K}_{\phi\phi}\end{bmatrix}\begin{bmatrix}\mathbf{u}\\\boldsymbol{\phi}\end{bmatrix}=\begin{bmatrix}\mathbf{F}\\\mathbf{Q}\end{bmatrix}$；
  - 精确支持固定电压边界 `voltage(face, volts)` 与等电位浮空集电电极 `electrode(face)`（主自由度精确凝聚）；
  - 消除自由电势后在严格对称正定（SPD）电致刚化系统 $\mathbf{K}_{\text{eff}} = \mathbf{K}_{uu} + \mathbf{K}_{u\phi,f}\mathbf{K}_{\phi\phi,ff}^{-1}\mathbf{K}_{u\phi,f}^T$ 上运行矩阵自由 PCG，复用 `PreparedLinearSolver` 同时作为机械预条件与内层电势求解器（仅需 ~2–10 步即达 $10^{-12}$ 机精收敛！）；
  - 精确恢复真实压电 Cauchy 应力 $\boldsymbol{\sigma} = \mathbf{C}^E\boldsymbol{\varepsilon} - \mathbf{e}^T\mathbf{E}$、全耦合阻挡力支反力 $\mathbf{R} = \mathbf{K}_{uu}\mathbf{u} + \mathbf{K}_{u\phi}\boldsymbol{\phi} - \mathbf{F}_{\text{ext}}$、电极感应电荷 $Q$、等效电容 $C = |Q|/\Delta V$、机电耦合系数 $k_{\text{eff}}$ 与最大电场退极化校核（超 70% 矫顽场触发 `PIEZO_DEPOLING_RISK` 审计预警）。
- **`.vgt` DSL 与全栈贯通（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/report_gfx.rs`, `src/main.rs`）**：
  - 新增 `electrode(face="...")` 与 `solve: piezo(poling=z, d33=..., d31=..., d15=..., eps_r=...)`（选定压电材料或 `electrode()` 时亦支持自动路由），完整贯通 JSON（`piezoelectric`）、CLI、VTU（`ElectricPotential_V`, `VonMises_MPa`, `Displacement_m`）、QHD PNG、零 CDN HTML5 3D 查看器、MCP 与 `wasm_api`。
- **第 43 项黄金解析基准与 82/82 全红线验收**：
  - 新增 `golden_3d_piezoelectric_actuator_and_sensor`：
    - **逆压电自由伸长致动基准**（`HEX8` `PZT_5H` `20×20×10 mm`, $\Delta V = 100\,\text{V}$）：轴向伸长 $\Delta z = 59.3000\,\text{nm}$（精确 $d_{33}V$，误差 **`0.00000%`**）、横向收缩 $\Delta x = -54.8000\,\text{nm}$（精确 $d_{31}(V/t)L_x$，误差 **`0.00000%`**）、自由电容 $C^T = 1.2042\,\text{nF}$（误差 **`0.00000%`**）、自由内部应力 `6.61e-10 Pa`；
    - **逆压电全阻挡力基准**（两端轴向固定、横向自由，$\Delta V = 100\,\text{V}$）：阻挡支反力 $F_{\text{blocked}} = 113.8560\,\text{N}$（精确 $d_{33}E_3(V/t)A$，误差 **`0.00000%`**）；
    - **正压电开路传感 / 能量收集基准**（底面接地 `0V`、顶面等电位浮空电极 `electrode(face="front")`、轴压 $p = 10\,\text{MPa}$）：`HEX8` 与 `TET4` 双单元开路电压 $V_{\text{oc}} = 1969.8223\,\text{V}$（精确 $g_{33}pt = (d_{33}/\epsilon_{33}^T)pt$，误差全部 **`0.00000%`**，Schur-PCG 仅 `2` 步收敛，$k_{\text{eff}} = 0.7488$）；
    - 同步验证 `.vgt` DSL `solve: piezo(poling=z)` + `electrode()` + 高压退极化 `PIEZO_DEPOLING_RISK` 预警 + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **82/82 全绿**（33 unit + **43 项黄金解析基准** + 6 chaos）、`release-lite` **1,140 KB**（`1,167,728 bytes` / `1.114 MiB`，严格 `<= 1.15 MiB`）、`release` **1.65 MiB**（`1,725,952 bytes`）。


## v3.6.24 — 3D 多材料分区实体耦合引擎升级（`material_region(...)` + 逐材料独立屈服安全系数 & VTU `MaterialId`，第 44 项黄金解析基准）+ 全库剥离 `HashMap`/`hashbrown` 专项瘦身（`-32.5 KB` 压回 `1,108 KB`）
- **真 3D 多材料分区实体耦合与逐材料安全系数审计（`src/structural.rs`, `src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/main.rs`）**：
  - 在 `StaticResult` 新增 `MaterialRegionSummary` 与 `material_regions: Vec<MaterialRegionSummary>`，精确统计每个材料分区的单元数、体积（`mm^3`）、质量（`kg`）、屈服强度（`MPa`）、分区峰值 Von Mises 应力（按单元中心与单元节点应力严格按所属材料归集，杜绝跨材料界面污染）及**逐材料真实安全系数** `FoS = min_r(S_{y,r} / sigma_{vm,r})`（修复了旧版多材料下用基础材料屈服强度错误除高强嵌件应力的隐患！）。
  - `.vgt` DSL 新增 `material_region(box=[x0, y0, z0, x1, y1, z1], material=...)`（与 `region(...)` 双向兼容并自动规范化边界盒坐标序）；VTU 导出在多材料网格上自动附加 `MaterialId` 单元标量场；结构化 `material_regions` 完整接入 JSON、`eval` 审计、CLI 摘要、零 CDN HTML5 查看器、MCP 与 `wasm_api`。
- **全库 100% 剥离 `HashMap`/`HashSet` + `ArgMap` & 零冗余边界检查瘦身（`release-lite`: `1,140.4 KB → 1,107.9 KB`，净降 `-33,248 bytes / -32.5 KB`，收回 2 个完整 16 KB Mach-O 页；`release`: `1.646 MiB → 1.614 MiB`，净降 `-32.3 KB`）**：
  - 彻底清除 `src/mesh.rs`、`src/mesher.rs`、`src/render.rs`、`src/geometry.rs`、`src/topopt.rs` 与 `src/step_io.rs` 中全部 15 处 `HashMap`，以 `O(1)` 扁平直接索引数组或 `compact_sort_by` + `binary_search` 替代，100% 剥离 `hashbrown` 与 `SipHash`（符号表残余 `0 B`！）；
  - 将 `src/dsl.rs` 中全部 21 处 `BTreeMap<String, String>` 替换为紧凑 `ArgMap(Vec<(String, String)>)`；
  - 将 `src/piezo.rs`、`src/sparse.rs`、`src/structural.rs`、`src/plastic.rs`、`src/amg.rs`（合并前/后向 Gauss-Seidel）与 `src/random_vib.rs`（扁平化模态谱矩矩阵）的密集索引循环转为零越界检查切片迭代器，将 `__DATA_CONST` 从 `68,432 B` 压至 `64,616 B`（`< 65,536 B`，收回整页 16 KB）且 `__TEXT` 同步收回 16 KB。
- **第 44 项黄金解析基准与 83/83 全红线验收**：
  - 新增 `golden_multimaterial_timoshenko_bimetal_and_series_bar`：
    - **Timoshenko (1925) 双金属热弯曲片（`Steel_304` + `Copper_C110`, $\Delta T = 100^\circ\text{C}$）**：`HEX8` 端部挠度 `0.21287 mm` vs 解析解 `0.21260 mm`（误差 **`0.126%`** `< 1.5%`）、`TET10` 端部挠度 `0.21395 mm`（误差 **`0.636%`** `< 1.5%`）；
    - **双材料串联拉伸杆与串联导热基准（`Al6061_T6` + `Steel_4140`）**：轴向伸长 `0.193918 mm`（误差 **`0.00000%`**）、双区各自安全系数 `Al=2.7600x / Steel=6.5500x`（误差 **`0.00000%`**）、强钢根部/弱铝端悬臂梁验证逐材料 FoS 独立准确评定、串联热流 `Q=13.5767 W` 与界面温度 `T_mid=79.6756 C`（误差全部 **`0.00000%`**）；
    - 同步验证 `.vgt` DSL `material_region(...)` + VTU `MaterialId` + JSON `material_regions` + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、全库 **0 `HashMap`/`HashSet`**、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **83/83 全绿**（33 unit + **44 项黄金解析基准** + 6 chaos）、`release-lite` **`1,108 KB`**（`1,134,480 bytes` / `1.082 MiB`，较 `v3.6.23` 净降 `-32.5 KB`，严格满足 `<= 1,110 KB` 目标与 `<= 1.15 MiB` 红线）、`release` **`1.61 MiB`**（`1,692,848 bytes`，净降 `-32.3 KB`）。


## v3.6.25 — 3D Biot 多孔弹性流-固耦合与 Terzaghi 瞬态固结沉降求解器（`solve: poroelastic(...)`，正式达成第 45 项黄金解析基准里程碑！）
- **零重复复用 3D Biot 多孔弹性与 Terzaghi 瞬态固结引擎（`src/element.rs`, `src/structural.rs`, `src/thermal.rs`）**：
  - 将 `src/element.rs` 的 `element_thermal_load` 抽象为通用标量应力载荷积分 `element_scalar_stress_load`（零重复代码），新增 `element_pore_pressure_load` 与 `StructuralLoad::PorePressure` 精确集成 Biot 孔压体积载荷 $\mathbf{F}_{\text{pore}} = \int_\Omega \mathbf{B}^T (\alpha_B p(\mathbf{x})\mathbf{m})\,dV$（覆盖 `TET4`/`TET10`/`HEX8`），使 `StaticResult` 直接给出精确 **Terzaghi 有效骨架应力** $\boldsymbol{\sigma}' = \mathbf{D}\boldsymbol{\varepsilon}$，同时后处理精确恢复 **总 Cauchy 应力** $\boldsymbol{\sigma}_{\text{total}} = \boldsymbol{\sigma}' - \alpha_B p\mathbf{I}$ 与体积平均体应变 $\varepsilon_v$。
  - 在 `src/thermal.rs` 新增 `PoroelasticProblem`、`ConsolidationStep`、`PoroelasticResult` 与 `solve_poroelastic`：
    - **稳态达西-Biot 多孔弹性模式**：复用 `solve_darcy_seepage` 求解 3D 渗流孔压场并耦合结构求解器；
    - **Terzaghi 瞬态固结沉降模式**：复用 Crank-Nicolson（$\theta=0.5$）瞬态标量扩散内核求解 $S_s \frac{\partial p}{\partial t} - \nabla\cdot(\frac{\kappa}{\mu}\nabla p) = 0$，经 `solve_static_loadcases` 单次预分解 `PreparedLinearSolver` 高效回代全时程骨架沉降，基于精确体积加权平均孔压输出固结度曲线 $U(t) = 1 - \bar{p}(t)/p_0$ 与无量纲时间因子 $T_v = c_v t / H_d^2$。
- **`.vgt` DSL 与全栈贯通（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/report_gfx.rs`, `src/main.rs`）**：
  - 新增 `solve: poroelastic(biot_alpha=0.8, permeability=..., viscosity=..., storage=..., duration=..., steps=..., initial_pressure=..., drainage_length=...)`，完整贯通 JSON（`poroelastic`）、CLI、VTU（`PorePressure_Pa`, `EffectiveVonMises_MPa`, `Displacement_m`）、2.5K QHD PNG、零 CDN HTML5 查看器、MCP 与 `wasm_api`。
- **第 45 项黄金解析基准里程碑与 84/84 全红线验收**：
  - 新增 `golden_3d_biot_poroelastic_and_terzaghi_consolidation`：
    - **稳态 Biot 自由膨胀孔压块（`HEX8` & `TET10`）**：体积应变 $\varepsilon_v = 2.400000\times 10^{-4}$（精确 $\alpha_B p_0/K$，误差 **`0.00000%`**），总应力 `~10^-8 Pa`；
    - **稳态 Biot 全约束零位移孔压块（`HEX8` & `TET10`）**：总压应力 $\sigma_{\text{total}} = -1.6000\,\text{MPa}$（精确 $-\alpha_B p_0$，误差 **`0.00000%`**），有效应力 `0.00e0 Pa`；
    - **线性渗流孔压梯度一维侧限柱体**：轴向膨胀 $\Delta L = 0.013333\,\text{mm}$（精确 $\frac{\alpha_B p_0 L}{2(\lambda+2\mu)}$，误差 **`0.00000%`**）；
    - **Terzaghi (1925) 一维瞬态固结沉降曲线**：$T_v = 0.2$ 时 $U = 0.50312$ vs `0.50409`（误差 **`0.191%`**）、$T_v = 0.5$ 时 $U = 0.76472$ vs `0.76395`（误差 **`0.101%`**）、$T_v = 1.0$ 时 $U = 0.93141$ vs `0.93126`（误差 **`0.016%`**），全线远优于 `< 0.5%` 门禁；
    - 同步验证 `.vgt` DSL `solve: poroelastic(...)` + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、全库 **0 `HashMap`/`HashSet`**、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **84/84 全绿**（33 unit + **45 项黄金解析基准里程碑** + 6 chaos）、`release-lite` **`1,124 KB`**（`1,151,056 bytes` / `1.098 MiB`，严格 `<= 1,130 KB` 目标与 `<= 1.15 MiB` 红线，`__DATA_CONST` 稳守 4 页 `64,880 B`）、`release` **`1.63 MiB`**（`1,709,392 bytes`）。



## v3.6.26 — 3D 旋转机械转子动力学坎贝尔图与临界转速求解器（`solve: campbell(...)`：离心刚化 + 旋转软化 + 1X/2X 临界转速 + API 617 隔离裕度审计，第 46 项黄金解析基准）
- **一次参考离心求解全转速扫描坎贝尔图引擎（`src/modal.rs`）**：
  - 抽离共享几何应力刚度装配函数 `assemble_geometric_stiffness_csr`，利用线弹性缩放律 $\mathbf{K}_G(\Omega) = (\Omega/\Omega_{\text{ref}})^2 \mathbf{K}_G(\Omega_{\text{ref}})$，仅执行**一次**参考高速离心静态求解即可全转速扫描；
  - 新增精确 3D **旋转软化矩阵（Spin-Softening）** `assemble_spin_softening_mass`：在一致质量矩阵的每个 $3\times 3$ 节点块上施加垂直于旋转轴 $\hat{\mathbf{a}}$ 的平面投影 $(\mathbf{I}_3 - \hat{\mathbf{a}}\hat{\mathbf{a}}^T)$，精确求解旋转特征方程 $\bigl(\mathbf{K} + \mathbf{K}_G(\Omega) - \Omega^2\mathbf{M}_\perp\bigr)\boldsymbol{\phi}_k = \omega_k^2\mathbf{M}\boldsymbol{\phi}_k$（配合正向频移 $+1.5\Omega^2\mathbf{M}$ 鲁棒跨越旋转软化屈曲临界点）；
  - 新增 `CampbellSpeedPoint`、`CriticalSpeed`、`CampbellProblem`、`CampbellResult` 与 `solve_campbell`：在 `[rpm_min, rpm_max]` 扫描各档转速，按精确 Southwell 二次律（$f^2$ 关于 $\text{RPM}^2$ 分段线性插值）定位各阶模态与 **1X 同步不平衡激励线**（$f = \text{RPM}/60$）及 **2X 倍频激励线**（$f = 2\cdot\text{RPM}/60$）的全部交点 `critical_rpms`；
  - 若指定运行转速 `operating_rpm`，计算相对最近临界转速的最小隔离裕度 `min_separation_margin_pct`，按 API 617 / 航空标准落入 $\pm 15\%$ 共振危险带时自动触发 **`CRITICAL_SPEED_PROXIMITY`** 工程审计建议（`< 5%` 标记 `Fail`，`5%..15%` 标记 `Warning`）。
- **`.vgt` DSL 与全栈贯通（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/report_gfx.rs`, `src/main.rs`）**：
  - 新增 `solve: campbell(axis=[0,0,1], origin=[...], rpm_min=0, rpm_max=30000, steps=6, modes=4, operating_rpm=...)`（同时兼容独立 `campbell(...)` 块声明），完整贯通 JSON（`campbell` 含 `speed_points`、`critical_rpms`、`min_separation_margin_pct`）、CLI、VTU、2.5K QHD PNG、零 CDN HTML5 查看器（内嵌 `build_campbell_svg` 坎贝尔频速曲线 + 1X/2X 激励射线与红色临界转速标点 SVG）、`eval` 审计、MCP 与 `wasm_api`。
- **第 46 项黄金解析基准与 85/85 全红线验收**：
  - 新增 `golden_rotordynamics_campbell_critical_speed`：
    - **旋转软化（Spin-Softening）精确解析基准**（弹性支撑 3D 钢块）：零速基准 $f_0 = 39.789\,\text{Hz}$，在 `1500 RPM` 下 $f_{\text{eff}} = 30.9538\,\text{Hz}$ vs 精确解 $\sqrt{\omega_0^2 - \Omega^2}/(2\pi) = 30.9538\,\text{Hz}$（误差 **`0.0000%`**），1X 临界转速 `1688.09 RPM` vs 精确 $60 f_0 / \sqrt{2} = 1688.09\,\text{RPM}$（误差 **`0.0000%`**）；
    - **高速旋转悬臂叶片 Southwell 离心刚化与 2X 临界转速基准**（`0..12,000 RPM`）：挥舞一阶频率由 `82.17 Hz` 刚化至 `228.94 Hz`，测得精确 Southwell 系数 $\alpha_S = \mathbf{1.1415}$（经典等截面悬臂叶片理论值 `~1.19`），2X 临界转速 `2940.36 RPM` 处直接 FEA 复算偏差仅 **`0.0271%`**；
    - **高速旋转转轴 1X 同步临界转速基准**：1X 临界转速 `6712.46 RPM`（`111.874 Hz`）与直接 FEA 复算 `111.874 Hz` 误差 **`0.0000%`**；
    - 同步验证 `.vgt` DSL `solve: campbell(...)`、API 617 `CRITICAL_SPEED_PROXIMITY`（近临界触发 / 远临界清除）、`wasm_api`、零 CDN HTML5 内联 Campbell SVG 与 MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、全库 **0 `HashMap`/`HashSet`**、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **85/85 全绿**（33 unit + **46 项黄金解析基准** + 6 chaos）、`release-lite` **`1,140 KB`**（`1,167,664 bytes` / `1.114 MiB`，严格满足 `<= 1,145 KB` 目标与 `<= 1.15 MiB` 红线，`__DATA_CONST` 稳守 4 页 `65,080 B`）、`release` **`1.65 MiB`**（`1,725,936 bytes`）。



## v3.6.27 — 3D Fick 物质扩散与化学膨胀/嵌锂扩散应力求解器（`solve: diffusion(...)`，第 47 项黄金解析基准）+ `__DATA_CONST`/`__TEXT` 深度无损瘦身（`-32.3 KB` 压回 `1,108 KB`！）
- **3D Fick 物质扩散与化学膨胀耦合应力引擎（`src/thermal.rs`）**：
  - 极简复用标量稳态/瞬态 Crank-Nicolson 扩散内核、`element_scalar_stress_load` 与单次预分解 `PreparedLinearSolver`（`solve_static_loadcases`），实现 `DiffusionBC`（`FixedConcentration` Dirichlet 浓度边界 / `SpeciesFlux` Neumann 恒流摩尔通量边界）、`DiffusionStep`、`DiffusionStressProblem`、`DiffusionStressResult` 与 `solve_diffusion_stress`；
  - 精确求解菲克第一/第二定律 $\partial_t c - \nabla\cdot(D\nabla c)=0$ 与各向同性化学膨胀应变 $\boldsymbol{\varepsilon}_{\text{chem}} = \beta_c(c - c_{\text{ref}})\mathbf{I}$ 诱发的 3D 扩散应力（Diffusion-Induced Stress, DIS），同步输出精确体积加权平均浓度 $\bar{c}(t)$（含 `TET10` 中点精确积分）、峰值空间浓度梯度 $\|\nabla c\|_{\max}$、稳态精确扩散总通量 $Q_c$、峰值拉/压主应力、安全系数与全时程曲线 `time_history`。
- **`.vgt` DSL 与全栈贯通（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/report_gfx.rs`, `src/main.rs`）**：
  - 新增 `concentration(face=..., value=...)`、`species_flux(face=..., flux=...)` 与 `solve: diffusion(diffusivity=..., swelling=..., duration=..., steps=..., initial=..., ref=...)`（兼容独立 `diffusion(...)` 块），将 `diffusion_stress` 完整贯通 JSON、CLI、VTU（`Concentration`, `VonMises_MPa`, `Displacement_m`）、2.5K QHD PNG、零 CDN HTML5 查看器、`eval` 审计（超限触发 `DIFFUSION_STRESS_RISK` 改型建议）、MCP 与 `wasm_api`。
- **精准 `__DATA_CONST` & `__TEXT` 无损瘦身（`release-lite`: `1,140.3 KB → 1,108.0 KB`，净降 `-33,024 B / -32.3 KB`，收回 2 个完整 16 KB Mach-O 页；`release`: `1.646 MiB → 1.615 MiB`，净降 `-32.2 KB`）**：
  - 通过二进制 Mach-O `Location<'static>` 逐行解码定位 2,447 个 24 B panic 位置热点：抽离共享 `#[inline(never)]` 辅助核（`sparse::scatter_3x3_scaled`、`sparse::CsrMatrix::row_slice`、`element::{tet4_pts, hex8_pts, tet10_pts, dof_vec3, tet4_avg, tet10_face_nodes, recover_hex8_bubble_dofs}`、`structural::{compute_displacements_and_reactions, direct_rel_residual, add_vec3_rhs, add_slice3_rhs}`、`audit::flag_audit_risk`、`export::svg_single_line_card`、`step_io::push_oriented_quad`），并将密集索引循环替换为零越界检查迭代器与切片模式匹配；
  - 将 `__DATA_CONST.__const` 从 **`65,080 B`（4 页）直降至 `49,096 B`（3 页，净省 `-15,984 B`，距 64 KB 页界留出 16+ KB 空间！）**，同步将 `__TEXT` 从 `1,064,960 B`（65 页）压回 **`1,048,576 B`（64 页）**，为冲刺第 50 项黄金解析基准留出 `69.5 KB` 充足余量！
- **第 47 项黄金解析基准与 86/86 全红线验收**：
  - 新增 `golden_3d_fickian_diffusion_and_intercalation_stress`：
    - **稳态 Fick 第一定律基准（`HEX8` & `TET10`）**：总通量 $Q_c = 3.200000\times 10^{-11}$（误差 **`0.00000%`**）、平均浓度 `0.600000`（误差 **`0.00000%`**）、浓度梯度 `8.0000`（误差 **`0.00000%`**）；
    - **恒流充电质量守恒与侧限锂电池电极 DIS 基准**：4 时刻质量守恒 $\bar{c}(t) = c_0 + Jt/L$ 误差 **`0.00000%`**；$t=100\,\text{s}$ 表面浓度 vs 傅里叶解析级数误差 **`0.0282%`**，侧限双轴应力 `-222.838 MPa` vs 精确 `-222.747 MPa`（误差 **`0.0410%`**）；
    - **对称充电自由电极板 Prussin (1961) 嵌锂应力基准**：面内净反力 `R_y = 5.20e-12 N`（真自由膨胀），心部拉应力 `19.975 MPa`（误差 **`0.0000%`**）、表层压应力 `-31.400 MPa`（误差 **`0.0000%`**）；
    - 同步验证 `.vgt` DSL `solve: diffusion(...)` + `DIFFUSION_STRESS_RISK` + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` 全链路贯通。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、全库 **0 `HashMap`/`HashSet`**、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **86/86 全绿**（33 unit + **47 项黄金解析基准** + 6 chaos）、`release-lite` **`1,108 KB`**（`1,134,640 bytes` / `1.082 MiB`，严格 `<= 1,110 KB`）、`release` **`1.61 MiB`**（`1,692,944 bytes`）。



## v3.6.28 — 3D 非线性无摩擦增广拉格朗日单边接触求解器（`solve: contact(...)`，第 48 项黄金解析基准 · 封版里程碑）
- **3D 增广拉格朗日单边接触力学求解器（`src/structural.rs`）**：
  - 新增 `ContactPlane`（支持显式 `point`/`normal`/`gap_offset` 与 `from_surface_faces` 表面偏移刚性挡板构造，兼容 `HEX8`/`TET4`/`TET10` 全部表面与二阶中点节点）、`ContactProblem`、`ContactPlaneSummary`、`ContactResult` 与 `solve_contact`；
  - 严格执行 Signorini-Kuhn-Tucker 互补条件（$g_i = (\mathbf{x}_i + \mathbf{u}_i - \mathbf{p}_0)\cdot\mathbf{n} + g_{\text{offset}} \ge 0$、$\lambda_i \le 0$、$\lambda_i g_i = 0$）：内层采用主动集半光滑牛顿迭代组装切线刚度 $\mathbf{K}_T = \mathbf{K} + \sum_{i\in\mathcal{A}} k_p \mathbf{n}\mathbf{n}^T$ 与等效右端项，外层采用 Uzawa 乘子更新 $\lambda_i^{(k+1)} = \min(0, \lambda_i^{(k)} + k_p g_i)$（附带自适应罚刚度保底），彻底消除纯罚函数病态与残余穿透（收敛穿透低至 $10^{-19}\text{ m}$！），且在无垂直固支的纯接触支撑体上自动通过接触面初始化抑制刚体奇异；
  - 完整输出 `active_contact_nodes`、`total_contact_force_n`、`net_contact_force_vec_n`、`max_contact_pressure_pa`、`min_gap_m`、`max_penetration_m`、`max_complementarity_err`、每平面汇总 `plane_summaries` 及逐节点接触压强/反力/间隙场。
- **`.vgt` DSL 与全栈贯通（`src/dsl.rs`, `src/export.rs`, `src/audit.rs`, `src/report_gfx.rs`, `src/main.rs`）**：
  - 新增 `contact_plane(point=[x,y,z], normal=[nx,ny,nz], gap=...)` / `contact_plane(face="...", gap=...)` 与 `solve: contact(penalty=..., max_iters=..., tol=..., safety_factor=...)`；
  - 完整接入 JSON（`contact_analysis`）、`eval` 工程审计告警（`CONTACT_PENETRATION_RISK` 与 `CONTACT_STRESS_RISK`）、CLI、VTU（`ContactPressure_MPa`, `VonMises_MPa`, `Displacement_m`）、2.5K QHD PNG、零 CDN 交互式 HTML5 查看器、MCP 与 `wasm_api`。
- **第 48 项黄金解析基准与 87/87 全红线验收（`__DATA_CONST` 零字节增量！）**：
  - 新增 `golden_3d_unilateral_contact_signorini_al` 四重严格力学与解析验证：
    1. **初始间隙单轴杆碰撞刚性墙（未触碰 vs 触碰双态）**：小载荷 `10 kN` 下 `active=0`、`F_wall=0`、自由端位移误差 **`0.00000%`**；大载荷 `50 kN` 下 4 步外层 AL 收敛、残余穿透 **`8.13e-19 m`**、墙面反力 `22,440.0000 N` 与接触压强 `56.1000 MPa` 全部误差 **`0.00000%`**、静力平衡误差 **`1.25e-14`**；
    2. **悬臂梁大挠度触碰刚性限位挡块（`HEX8` + `TET10` 双单元）**：`0.4F` 未触碰、`1.0F` 精确产生双线性硬化拐点、残余穿透 **`2.17e-19 m`**，相对直接约束激活限位节点的线性 FEA 全场位移 $L_2$ 与最大位移误差全部 **`0.00000%`**；
    3. **偏心弯矩局部接触与自动分离（零垂直固支 Partial Active Set）**：`14/33` 受压侧节点激活承载、`19/33` 受拉侧节点自动抬起（`max_lift = 3.96 um`，严格 $\lambda \le 0$ 零粘附拉力）、总接触反力 `3700.0000 N` 误差 **`0.00000%`**、残余穿透 **`3.89e-19 m`**、三维力/力矩平衡误差 **`9.66e-15` / `2.39e-15`**；
    4. **全栈端到端**：`.vgt` DSL `contact_plane(...)` + `solve: contact(...)` + `vtu_fields_from_contact` + `wasm_api` + 零 CDN HTML5 + MCP `voigt_eval` + `CONTACT_STRESS_RISK` 全绿。
  - 全量验收：`#![forbid(unsafe_code)]`、`PRODUCTION_UNWRAP_EXPECT_COUNT=0`、全库 **0 `HashMap`/`HashSet`**、唯一依赖 `flate2`、`cargo clippy --all-targets -- -D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings` 零警告、`wasm32-unknown-unknown` 零警告、`cargo test` **87/87 全绿**（33 unit + **48 项黄金解析基准** + 6 chaos）、`release-lite` **`1,124.25 KB`**（`1,151,232 bytes` / `1.098 MiB`，严格 `<= 1,125 KB` 目标与 `<= 1.15 MiB` 红线，且 **`__DATA_CONST` 稳守 3 页 `49,096 B`，净增 `+0 bytes`！**）、`release` **`1.65 MiB`**（`1,726,000 bytes`）。
