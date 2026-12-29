# Voigt `v3.6.28`

**English** | [简体中文](./README.zh-CN.md) | [Competitor Analysis](./COMPETITOR_ANALYSIS.md) | [Benchmark Report](./BENCHMARK_REPORT.md) | [Iteration Log](./ITERATION_LOG.md)

**A `1.10 MiB` (`1,124 KB`) `#![forbid(unsafe_code)]` pure-Rust, zero-production-unwrap, zero-HashMap/hashbrown, WASM32-compatible (with zero-I/O `wasm_api`), single-dependency (`flate2`), AI-native headless 3D Finite Element Analysis (FEA) engine — featuring ISO 10303-21 STEP AP242 B-Rep CAD import (planes, cylinders, cones, spheres & tori), true 3D multi-material region assemblies (`material_region(box=[...], material=...)` with per-element yield-strength FoS, per-region mass/volume/stress audit, bi-metal CTE mismatch thermal stress & VTU `MaterialId`), Classical Laminate Theory (CLT) ABD composite layup homogenization & ply-by-ply Tsai-Wu First-Ply Failure (FPF) audit, isotropic & 3D orthotropic composite statics, 6-DOF superelement interface compliance & stiffness matrix extraction ($\mathbf{C}_{6\times 6}, \mathbf{K}_{6\times 6}$ via `solve: stiffness`), multi-loadcase envelope analysis with shared $\mathbf{K}$/preconditioner reuse, non-zero prescribed displacement BCs (`disp()`), 3D FEA cut-boundary submodeling (`submodel()`), bolt-joint bearing & shear tear-out margin audit, classical Hertzian elastic contact mechanics & subsurface shear spalling/yield audit (`hertz(type=sphere|cylinder|pin_in_hole)`), ASME Section VIII Div 2 3D stress linearization (SCL), Linear Elastic Fracture Mechanics (LEFM $K_I$ / $K_{Ic}$ & adaptive RK4 Paris-Erdogan fatigue crack growth damage-tolerance audit), Total Lagrangian large-deformation nonlinear statics & 3D compressible Neo-Hookean / 2-parameter Mooney-Rivlin hyperelastic rubber/elastomer finite-strain analysis (`solve: hyperelastic(model=mooney_rivlin, c10=..., c01=...)`), nonlinear J2 elasto-plasticity, high-temperature 3D Arrhenius-Norton power-law creep & stress relaxation with Larson-Miller rupture life audit (`creep()`), three-field coupled 3D Electro-Thermal-Mechanical Joule Heating (`voltage()`, `current()`, `solve: joule_heating`), 3D bidirectional Piezoelectric electro-mechanical coupled FEA (`PZT_5H` / `PZT_4` / `PVDF`, `electrode()`, `solve: piezo(poling=z)` — inverse actuator free stroke & blocked force, direct open-circuit sensor/energy harvester $V_{\text{oc}}$, capacitance, $k_{\text{eff}}$ & `PIEZO_DEPOLING_RISK` audit), 3D Acoustic Helmholtz cavity eigenmodes (`pressure_release()`, `solve: acoustic`), 3D Darcy porous media seepage & Terzaghi piping safety audit (`fluid_pressure()`, `flow_rate()`, `solve: darcy`), 3D Biot poroelasticity & Terzaghi transient consolidation settlement (`solve: poroelastic(biot_alpha=0.8, ...)` with Terzaghi effective stress $\boldsymbol{\sigma}'$ vs total Cauchy stress $\boldsymbol{\sigma}'-\alpha_B p\mathbf{I}$ and exact consolidation curve $U(T_v)$), 3D Fickian mass diffusion & chemical swelling / Li-ion intercalation stress (`concentration()`, `species_flux()`, `solve: diffusion(...)` with exact galvanostatic mass conservation, Prussin free-plate & clamped electrode DIS and `DIFFUSION_STRESS_RISK` audit), 3D Frictionless Unilateral Augmented Lagrangian Contact (`contact_plane(point=..., normal=..., gap=...)` / `contact_plane(face=..., gap=...)` + `solve: contact(...)` enforcing exact Signorini-Kuhn-Tucker complementarity $g_i \ge 0, \lambda_i \le 0, \lambda_i g_i = 0$ with sub-femtometer penetration, partial lift-off & `CONTACT_PENETRATION_RISK`/`CONTACT_STRESS_RISK` audit), compression-only unilateral support, Winkler elastic foundations/spring supports, ZZ closed-loop adaptive mesh refinement, bearing/bolt-preload/centrifugal-spin/hydrostatic-pressure mechanics, per-anchor 6-DOF reaction force & moment audit, pre-stressed/stress-stiffened modal analysis with 3-axis effective modal mass 90% audit, 3D Rotordynamics Campbell Diagram & 1X/2X Critical Speeds (`solve: campbell(...)` with centrifugal stress-stiffening $\mathbf{K}_G(\Omega)$ + exact 3D spin-softening $-\Omega^2\mathbf{M}_\perp$, API 617 $\pm 15\%$ `CRITICAL_SPEED_PROXIMITY` audit & inline Campbell SVG), seismic/shock Response Spectrum Analysis (SRSS & Der Kiureghian CQC), implicit Newmark-$\beta$ transient structural dynamics, NASA GEVS / MIL-STD-810H random vibration PSD & spectral fatigue life (Miles' equation + spectral moments $m_0..m_4$ + Steinberg 3-band, Narrow-Band Rayleigh & Dirlik 1985 wideband rainflow fatigue), modal-superposition Harmonic FRF, high-cycle fatigue life (Basquin S-N + Modified Goodman/Soderberg), steady/transient & 3D orthotropic (`kx, ky, kz`) heat transfer with nonlinear Stefan-Boltzmann thermal radiation (Newton-Raphson), steady thermo-elastic & 3D transient thermal shock thermo-elastic coupling (`solve: thermal_shock(...)`, Biot number, spatial gradient & shock amplification audit), modal & linear buckling, 3D SIMP topology optimization, CNC parametric size optimization (`param` + `solve: optimize(...)` with feasibility-first Deb constraint handling), instant pre-solve `voigt inspect <file.vgt>`, semantic `voigt diff` CI revision gating, and zero-CDN interactive HTML5 3D result viewing.**

> Replace 30–50 GB Ansys/COMSOL installations and fragile Fortran/LAPACK toolchains for 3D-printed parts, aerospace CNC mechanical brackets, skived heatsinks, drones, and robotics with a single `< 1 MB` binary that goes from **STL / OBJ / `bary.scene.v1` / Parametric CSG → 2D-Manifold-Faired Conformal 3D Volume Mesh → Real Multi-Threaded AMG-PCG Sparse Solve → Cinema-Grade 2.5K QHD (`2400×1440`, 2×2 SSAA + SSAO) PNG Reports + ParaView `.vtu` + Deterministic AI Structural Audit**.

---

## Key Highlights

- **Ultra-Compact Single Binary (`1,124 KB` / `1.10 MiB` `release-lite` / `1.65 MiB` `release`) & Browser WASM32 In-Memory API (`src/wasm_api.rs`)**: Compiler-enforced **`#![forbid(unsafe_code)]`**, **0 production `.unwrap()/.expect()`**, **0 `HashMap`/`HashSet`/`hashbrown`/`SipHash`**, sole external dependency `flate2` — **zero Fortran, zero C++, zero BLAS/LAPACK/MKL/PETSc/JVM**. Ships natively across macOS arm64, Linux x86_64, Windows x86_64, AND exposes a zero-file-I/O in-memory Rust/WASM API (`inspect_dsl_json`, `solve_dsl_json`, `eval_dsl_json`, `diff_dsl_json`, `export_html_viewer`, `list_materials_json`) compiling with 0 warnings on **`wasm32-unknown-unknown`**.
- **Native ISO 10303-21 STEP AP242 CAD Importer (`geometry: step("part.stp")`) & True 3D Multi-Material Region Assemblies (`material_region(box=[...], material=...)`)**: Zero-dependency ASCII STEP parser & analytic B-Rep tessellator supporting **`PLANE`**, **`CYLINDRICAL_SURFACE`**, **`CONICAL_SURFACE`** (tapers/chamfers), **`SPHERICAL_SURFACE`** (domes/ball joints), and **`TOROIDAL_SURFACE`** (fillets/elbows/rings) with watertight stitching and automatic bolt-hole detection, plus true per-element multi-material regions across static, thermal, thermo-elastic & modal solvers with independent per-material yield-strength FoS (`min_e(S_{y,e}/\sigma_{\text{vm},e})`), per-region mass/volume/stress summaries (`material_regions`), and ParaView `MaterialId` VTU export.
- **Rigorous 3D Finite Element Math Kernel**:
  - **HEX8 C3D8I** (Wilson-Taylor-Beresford incompatible modes statically condensed at the element level — eliminates bending shear locking while passing the 3D constant-strain patch test), **HEX8 $\bar{B}$** (selective reduced volumetric integration for incompressible J2 plasticity), **TET4**, and quadratic **TET10** (`C3D10`, 4-pt stiffness / 11-pt consistent mass / HRZ positive lumped mass).
  - **21 Built-in Engineering Materials (SI)** including `Inconel_718` superalloy, hyperelastic elastomers (`Silicone_60A`, `Natural_Rubber`, `Neoprene_70A`), piezoelectric ceramics/polymers (`PZT_5H`, `PZT_4`, `PVDF`), and **True 3D Orthotropic Elasticity, Classical Laminate Theory (CLT) ABD Layup Homogenization (`laminate(base=CFRP_T300, angles=[0, 45, -45, 90], symmetric=true, ply_thickness=0.125)`) & Ply-by-Ply Tsai-Wu / Max-Stress First-Ply Failure (FPF) Audit**: `Al6061_T6`, `Al7075_T6`, `Steel_304`, `Steel_4140`, `Ti_6Al_4V`, `Inconel_718`, `Copper_C110`, unidirectional `CFRP` / `CFRP_T300` ($E_1=135\text{ GPa}, E_2=10\text{ GPa}$), `CFRP_Woven`, anisotropic 3D-printed `PLA_FDM` & `PETG_FDM`, isotropic `PLA`, `PETG`, `ABS`, `Nylon_PA12`, hyperelastic `Silicone_60A`, `Natural_Rubber`, `Neoprene_70A`, plus piezoelectric `PZT_5H`, `PZT_4`, `PVDF`. Computes exact $\mathbf{A}, \mathbf{B}, \mathbf{D}$ matrices, effective $(E_x, E_y, G_{xy}, \nu_{xy})$, symmetry/balance checks, 3D homogenized orthotropic stiffness for solid elements, and ply-by-ply FPF Reserve Factor + mode classification (`fiber_tension`/`fiber_compression`/`matrix_tension`/`matrix_compression`/`in_plane_shear`).
  - **Direct-CSR Parallel Assembly + Multi-Level Block-GS AMG-PCG** + `IC(0)` + `RCM Skyline LDL^T` exact solver + BFS disconnected-body & rigid-body singularity guard.
- **Full Nonlinear & Multiphysics Suite**:
  - **3D Linear, Orthotropic, Multi-Loadcase Envelope & 6-DOF Superelement Port Stiffness (`solve: stiffness(face="...")`) + Non-Zero Prescribed Displacements (`disp()`) + 3D FEA Cut-Boundary Submodeling (`submodel(box=[...], size=...)`)**: Von Mises, principal stresses ($\sigma_1, \sigma_2, \sigma_3$), **variational RBE3 6-DOF superelement compliance/stiffness matrix extraction ($\mathbf{C}_{6\times 6}, \mathbf{K}_{6\times 6}=\mathbf{C}^{-1}$, `N/mm`, `N·m/deg`, Maxwell-Betti reciprocity $\sim 10^{-15}$ using ONE pre-factored $\mathbf{K}$)**, **inhomogeneous Dirichlet prescribed displacements**, **exact isoparametric cut-boundary displacement transfer (`TET4`/`TET10`/`HEX8`) for high-resolution local submodeling (`solve_submodel`)**, **automated cylindrical bolt-joint bearing ($\sigma_b=F/(Dt)$) & double-plane shear tear-out ($\tau_{so}=F/(2(e-R)t)$) margin audit in `eval`**, **ASME BPVC Section VIII Div 2 3D Stress Linearization (`scl`)**, **3D Tsai-Wu Composite Failure**, **ZZ Error Estimator & Closed-Loop AMR**, **Multi-Loadcase Envelope (`loadcase`)**, **Cosine Bearing Load (`bearing_load`)**, **Bolt Preload (`bolt_preload`)**, **Consistent Centrifugal Spin (`spin`)**, **Hydrostatic Pressure (`hydrostatic`)**, and **Per-Anchor 6-DOF Reaction Audit (`[Fx..Mz]`)**.
  - **Total Lagrangian Geometrically Nonlinear Large-Deformation (`solve: nonlinear_static(...)`) & 3D Compressible Neo-Hookean / 2-Parameter Mooney-Rivlin Hyperelastic Elastomer Solver (`solve: hyperelastic(model=mooney_rivlin, c10=..., c01=..., lambda=...)`)**: Full finite-strain deformation gradient $\mathbf{F} = \mathbf{I} + \nabla_0\mathbf{u}$, Green-Lagrange strain $\mathbf{E} = \frac{1}{2}(\mathbf{F}^T\mathbf{F}-\mathbf{I})$, Saint Venant-Kirchhoff (isotropic & 3D orthotropic), compressible Neo-Hookean, AND 2-parameter Mooney-Rivlin strain energy $W(\mathbf{F}) = C_{10}(I_1-3-2\ln J)+C_{01}(I_2-3-4\ln J)+\frac{\lambda_{\text{eff}}}{2}(\ln J)^2$ with exact consistent algorithmic material tangent $\mathbb{C}_{IJKL} = 2\partial S_{IJ}/\partial C_{KL}$ for quadratic Newton-Raphson convergence, true Cauchy stress $\boldsymbol{\sigma}=\frac{1}{J}\mathbf{F}\mathbf{S}\mathbf{F}^T$, principal stretch $\lambda_{\max}$, volume ratio $J$, and logarithmic Hencky strain.
  - **Nonlinear J2 Von Mises Elasto-Plastic Solver (`solve: plastic(...)`) & High-Temperature 3D Arrhenius-Norton Creep / Stress Relaxation (`creep(duration_h=1000, temp=650, steps=20, max_strain_pct=1.0)`)**: Incremental load stepping with adaptive sub-step bisection, exact 3D radial-return plasticity mapping, linear isotropic hardening ($H$ / $E_t/E$), consistent algorithmic elastoplastic tangent modulus $C^{\text{ep}}$, PLUS adaptive sub-stepped implicit midpoint (Crank-Nicolson) 3D Norton deviatoric creep ($\dot{\varepsilon}_c = A\sigma_{\text{vm}}^n e^{-Q/(RT)}$) with equivalent creep load $\mathbf{F}_c = \int \mathbf{B}^T\mathbf{D}\boldsymbol{\varepsilon}_c\,dV$, non-zero `disp()` stress relaxation, thermo-creep coupling, and **Larson-Miller creep-rupture life audit** ($P_{\text{LM}} = T_K(C_{\text{LM}}+\log_{10}t_r)$) with `CREEP_STRAIN_EXCEEDED` / `CREEP_RUPTURE_RISK` recommendations.
  - **3D Frictionless Unilateral Augmented Lagrangian Contact (`contact_plane(...)` + `solve: contact(...)`), Compression-Only Support & Winkler Elastic Foundations (`foundation(face="...", k=1e8, kt=2e7)`)**: Exact Signorini-Kuhn-Tucker complementarity ($g_i=(\mathbf{x}_i+\mathbf{u}_i-\mathbf{p}_0)\cdot\mathbf{n}+g_{\text{offset}}\ge 0$, $\lambda_i\le 0$, $\lambda_i g_i=0$) via inner active-set semi-smooth Newton + outer Uzawa multiplier update $\lambda_i^{(k+1)}=\min(0,\lambda_i^{(k)}+k_p g_i)$ across `HEX8`/`TET4`/`TET10` and multi-plane rigid obstacles (eliminating pure-penalty penetration down to $\sim 10^{-19}\,\text{m}$, supporting initial gaps, bilinear stiffening kinks, partial lift-off with strictly zero adhesive tension, `ContactPressure_MPa` VTU export & `CONTACT_PENETRATION_RISK`/`CONTACT_STRESS_RISK` audits), plus exact Gauss-integrated Winkler surface spring foundations.
  - **Steady, Transient & 3D Orthotropic (`kx, ky, kz`) Heat Transfer + Nonlinear Stefan-Boltzmann Radiation (`radiation(...)`) + Steady Thermo-Elastic & Transient Thermal Shock Stress (`solve: thermal_shock(...)`) + Three-Field Electro-Thermal-Mechanical Joule Heating (`solve: joule_heating`) + 3D Bidirectional Piezoelectric Coupled FEA (`solve: piezo(poling=z)`, `electrode()`) + 3D Darcy Seepage (`solve: darcy`), Biot Poroelasticity / Terzaghi Consolidation (`solve: poroelastic(...)`) & 3D Fickian Mass Diffusion / Chemical Swelling Stress (`solve: diffusion(...)`)**: Full 3D orthotropic/rotated conductivity tensor $\mathbf{K}=\mathbf{R}\,\mathrm{diag}(k_x,k_y,k_z)\,\mathbf{R}^T$ (`CFRP` 10:1 fiber-to-transverse conduction + custom `kx`/`ky`/`kz`), Dirichlet temperature, heat power/flux, consistent Robin convection, nonlinear Stefan-Boltzmann radiation, Backward Euler/Crank-Nicolson transient heat transfer, **3D Transient Thermal Shock thermo-elastic coupling** reusing a single pre-factored `PreparedLinearSolver`, 3D steady DC Joule heating, **3D Bidirectional Piezoelectric Electro-Mechanical Coupled FEA**, heterogeneous 3D Darcy seepage with Terzaghi piping safety audit, **3D Biot Poroelasticity & Terzaghi Transient Consolidation**, AND **3D Fickian Mass Diffusion & Intercalation / Chemical Swelling Stress** ($\partial_t c - \nabla\cdot(D\nabla c)=0$, `concentration()`, `species_flux()`, $\boldsymbol{\varepsilon}_{\text{chem}}=\beta_c(c-c_{\text{ref}})\mathbf{I}$ via shared-$\mathbf{K}$ `PreparedLinearSolver`, exact galvanostatic mass conservation $\bar{c}(t)=c_0+Jt/L$, Prussin free-plate & clamped electrode DIS, and `DIFFUSION_STRESS_RISK` audit).
  - **Modal, Pre-Stressed Modal (`prestressed_modal`), 3D Rotordynamics Campbell Diagram & Critical Speeds (`solve: campbell(...)`), 3D Acoustic Helmholtz Cavity Modes (`solve: acoustic`, `pressure_release()`), Seismic/Shock Response Spectrum (`spectrum(method=cqc|srss)` + 90% Effective Modal Mass Audit), Implicit Newmark-$\beta$ Transient Dynamics, Aerospace Random Vibration PSD & Spectral Fatigue (`psd(..., duration_h=3.0)`), Harmonic FRF & Linear Buckling**: Bathe inverse subspace iteration with exact 3-axis $\Gamma_{k,d}$ & NASA-STD-7002 / ASCE 7 90% effective modal mass audit, **3D Rotordynamics Campbell Diagram** ($\bigl(\mathbf{K}+\mathbf{K}_G(\Omega)-\Omega^2\mathbf{M}_\perp\bigr)\boldsymbol{\phi}_k=\omega_k^2\mathbf{M}\boldsymbol{\phi}_k$ reusing ONE reference centrifugal solve, exact Southwell-quadratic 1X/2X critical speed crossings, API 617 $\pm 15\%$ `CRITICAL_SPEED_PROXIMITY` audit & inline HTML5 Campbell SVG), **3D Acoustic Helmholtz Cavity Eigenmodes** ($\mathbf{K}_a\mathbf{p}_k=\lambda_k\mathbf{M}_a\mathbf{p}_k$ with shift-invert rigid-wall $f_0=0$ filtering, `pressure_release` open-port $p=0$ BCs, and `air`/`water`/`helium` presets), **Seismic/Shock Response Spectrum Analysis (`SRSS` & Der Kiureghian 1981 `CQC`)**, **Pre-Stressed Modal**, **Newmark-$\beta$ transient dynamics**, **NASA GEVS / MIL-STD-810H Random Vibration PSD & Spectral Fatigue** (full stress PSD moments $m_0, m_1, m_2, m_4$, zero-crossing $f_0$, peak rate $f_p$, irregularity factor $\gamma$, MIL-STD-810H **Steinberg 3-Band**, exact **Narrow-Band Rayleigh**, and **Dirlik 1985** wideband rainflow fatigue life with `PSD_FATIGUE_RISK` audit), **Harmonic FRF**, and Euler linear buckling.
  - **High-Cycle Fatigue (`fatigue(cycles=1e6, R=-1)`), Hertzian Elastic Contact (`hertz(type=sphere|cylinder|pin_in_hole, r1=..., r2=..., length=..., force=..., mat2=...)`) & LEFM Fracture / Paris-Erdogan Crack Growth Damage-Tolerance Auditor (`fracture(type=through|edge|surface, a0=0.5, width=..., r_ratio=0.1)`)**: Marin/Shigley endurance limit $S_e$, Basquin $S$-$N$ life $N_f$, **Modified Goodman** & **Soderberg** safety factors; exact Johnson **Hertzian point/line/conforming internal pin-in-hole contact** ($E^*, R^*, a/b, p_0, \delta$, exact subsurface maximum principal shear stress $\tau_{\max}$ & depth $z_\tau$, 3D FEA anchor-reaction coupling, and `HERTZ_YIELD_RISK` / `HERTZ_SPALLING_RISK` audit); PLUS exact **LEFM stress intensity factor $K_I$** (Feddersen finite-width `through`, Tada-Paris-Irwin `edge`, Newman-Raju 1981 `surface` cracks), brittle fracture safety factor $SF_K = K_{Ic}/K_I$, exact critical crack length $a_c$, threshold arrest $\Delta K \le \Delta K_{\text{th}}$, and adaptive RK4 **Paris-Erdogan** fatigue crack growth integration ($da/dN = C(\Delta K)^m$) with aerospace NDT inspection interval $N_{\text{prop}}/2$.
  - **3D SIMP Topology Optimization & CNC Parametric Size Optimization (`param` + `solve: optimize(vars=[h: 8..40, b: 8..30], objective=min_mass, min_fos=2.0, max_disp=0.5mm)`)**: Bourdin density filter + Wang-Lazarov-Sigmund Heaviside $\beta$-continuation + Optimality Criteria bisection + connectivity-guaranteed solid extraction + full FEA re-verification + hollowed `.stl` export; PLUS deterministic feasibility-first (Deb criterion) **1D monotone bisection/golden-section & multi-dimensional (up to 4 vars) Hooke-Jeeves pattern search with active-constraint ridge-slide probes** for minimum-mass CNC sizing under strength (`min_fos`), stiffness (`max_disp`), and fundamental frequency (`min_freq`) constraints!
- **Built-In Cinema-Grade Pure-Rust 3D Renderer (`2400×1440` 2.5K QHD), Zero-CDN Interactive HTML5 3D Viewer (`--out-html`) & ParaView Export**: **2×2 SSAA** supersampling, crease-aware smooth vertex Phong shading, Fresnel rim light, multi-threaded **16-tap Vogel-disk Z-buffer SSAO**, per-pixel scientific colormaps (**Turbo**, **Viridis**, **Bright-Floor Inferno**, **Jet**), magnified deformed vs undeformed ghost overlay, side-deflection & underside CPU die inset views, camera-visible symmetric hotspot callouts, **self-contained offline HTML5 Canvas 3D orbit/zoom/colormap/deform/wireframe viewer**, plus `.vtu` / `.json` / `.stl` export.
- **AI-Native Closed Loop**: Compact `.vgt` simulation DSL with semantic face/hole anchors (`fix(face="left")`, `fix(face="bolt_holes")`, `heat_power(face="cpu_die", power=125W)`, `load(face="top_hole", force=[0, -2400N, 0])`), quantitative `eval` structural auditor (thickness delta, fillet radius, cooling boost, modal stiffening, drop-in material swap table), and **Slim 5-Tool JSON-RPC 2.0 MCP Server** (`voigt mcp`).

---

## Ultra-Fine 2.5K QHD Engineering Showcases (Solved & Rendered Directly by Voigt)

### 1. Aerospace 5-Axis CNC 6061-T6 Servo Bracket (`49,760 HEX8 / 176,394 DOFs`, 5-Level AMG-PCG in `7.48 s`, Side Deflection Inset)
![Aerospace CNC Servo Bracket Von Mises & Deformed Comparison](./examples/out/01_cnc_servo_bracket.png)

### 2. High-Resolution L-Bracket Organic 3D SIMP Topology Optimization (`12,800 → 7,041 HEX8`, `-45.4% Mass`, Re-Solved `FoS = 3.09x`)
![L-Bracket Organic SIMP Topology Optimization Before vs After](./examples/out/02_l_bracket_topopt.png)

### 3. 11-Fin Domed Bolted CPU Heatsink Thermal + Thermal Stress (`33,836 HEX8 / 144,252 DOFs`, `12.1 s`, `125 W` Closed + CPU Die Base View)
![11-Fin Domed CPU Heatsink Thermal & Coupled Thermal Stress](./examples/out/03_finned_heatsink_thermal.png)

### 4. Precision 3-Truss CFRP Quadcopter Arm 4-Mode Gallery (`22,332 DOFs` in `1.97 s`, Catches `180 Hz` Cruise Resonance + Mode 4 Torsion)
![3-Truss CFRP Drone Arm Modal Resonance Gallery](./examples/out/04_drone_arm_modal.png)

---

## Analytical Verification & Scaling Benchmarks

All analytical, nonlinear, dynamic, random-vibration, fatigue, multi-material, and NAFEMS benchmarks are enforced automatically via `cargo test --test analytical_benchmarks` (**87/87** total unit + **48 golden analytical** + chaos tests passing):

| Verification Benchmark | Exact / Analytical Reference | Voigt Error | Status |
| :--- | :--- | ---: | :---: |
| Uniaxial Tension Patch Test (`HEX8 / TET4 / TET10`) | $\sigma_{xx}=100\,\text{MPa}$, Poisson lateral strain | **< 0.01%** | PASS |
| Cantilever Beam Tip Deflection (`HEX8 C3D8I` / `TET10`) | Euler-Bernoulli & Timoshenko theory | **1.09% / 0.84%** | PASS |
| Plate with Circular Hole (`Kirsch / Howland`) | $K_t \approx 3.03$ at hole crown, $-1.0p$ at equator | **< 3.0%** | PASS |
| 1D Conduction+Convection / 2D Harmonic / Transient Thermal | Exact Robin, $\sinh(\pi y)/\sinh(\pi)$, exponential cooling | **< 0.01% – < 1.0%** | PASS |
| Constrained Thermo-Elastic Bar | $\sigma_{xx} = -E \alpha \Delta T$ | **< 0.01%** | PASS |
| Cantilever Beam Natural Frequencies (Modes 1–3) | Exact Euler-Bernoulli $f_1, f_2, f_3$ | **0.83% / 0.61% / 0.74%** | PASS |
| Euler Column Linear Buckling | $P_{cr} = \pi^2 E I / (4 L^2)$ | **0.89%** | PASS |
| 3D Orthotropic `CFRP` & `PLA_FDM` (0°/90°/45° + Tsai-Wu) | Exact $E_1/E_2=13.50$, 45° shear-extension coupling & $FI=1.0$ | **< 0.01%** | PASS |
| J2 Elasto-Plastic Bilinear Uniaxial Bar (`HEX8 / TET10`) | Exact $\sigma = \sigma_{y0} + H\varepsilon_p$, $E_t/E=5\%$ | **< 0.01%** | PASS |
| J2 Elasto-Plastic Cantilever Plastic Hinge ($P = 1.50 P_y$) | Exact bilinear $M(\kappa)$ deflection `59.32 mm` vs `58.77 mm` | **0.93%** | PASS |
| Compression-Only Contact & ZZ Energy-Norm Error Estimator | Active-set detachment/equilibrium + ZZ patch `0.00%`, mesh conv `10.07%→4.30%` | **Exact / Monotonic** | PASS |
| Total Lagrangian Large-Deflection Elastica ($k_L^2=2.0$) | Exact Bisshopp-Drucker $\Delta x=-160.6\,\text{mm}$, $v_y=493.5\,\text{mm}$ | **0.18% ($\Delta x$) / 0.10% ($v_y$)** | PASS |
| Closed-Loop ZZ AMR + Cosine Bearing Load + Bolt Preload | Monotonic ZZ drop (`8.29%→7.19%`), resultant `Fy=-2400N`, self-equilibrated bore preload | **< 0.1% – < 2.0%** | PASS |
| Harmonic FRF Resonant Magnification ($\zeta=0.02$) | Exact $Q = 1/(2\zeta) = 25.00\times$ at $f_1$ with $-90^\circ$ phase lag | **0.15%** (`24.96x`) | PASS |
| High-Cycle Fatigue (Modified Goodman / Soderberg / Basquin) | Exact `Steel_4140` pulsating $R=0$: $n_G = 2.0000$, $n_S = 1.6867$ | **< 0.01%** | PASS |
| ISO 10303-21 STEP AP242 Import → Mesh → Solve → FRF HTML5 | Watertight B-Rep volume `<1%`, auto `pin_hole` bore anchor, zero-CDN HTML5 FRF | **Exact / Watertight** | PASS |
| Timoshenko Bi-Metal Strip Thermal Curvature (`Steel_304` + `Al6061_T6`) | Exact $\Delta T=100^\circ\text{C}$ analytical tip deflection `4.4061 mm` vs `4.4293 mm` | **0.53%** | PASS |
| Implicit Newmark-$\beta$ Transient Dynamics (Undamped & $\zeta=0.08$) | Exact undamped $DAF=2.000$, damped $DAF=1.777$, damped period $T_d=62.06\,\text{ms}$ | **0.02% / 0.06% / 0.74%** | PASS |
| Aerospace Random Vibration PSD (Miles' Equation + Steinberg) | Exact $x_{\text{rms}}$ (`3.0467 mm`), $G_{\text{rms}}$ (`5.86 g`), $f_0$ (`21.86 Hz`) & 3-band $D$ | **0.79% ($x_{\text{rms}}$) / 1.01% ($G_{\text{rms}}$) / 0.10% ($f_0$)** | PASS |
| Curved STEP AP242 Surfaces (Cone + Spherical Dome + Torus) | Exact analytical volume & surface area + watertight manifold stitching | **< 2.0% / Watertight** | PASS |
| Centrifugal Rotating Bar (`HEX8/TET4/TET10`, 15k RPM) + 6-DOF Reactions | Exact $u(L)=\frac{\rho\omega^2 L^3}{3E}$, $\sigma(0)=\frac{1}{2}\rho\omega^2 L^2$, 6-DOF `[Fx..Mz]` equilibrium | **0.003% ($u$) / 0.08% ($\sigma$) / $10^{-10}$ eq** | PASS |
| Hydrostatic Pressure (`HEX8/TET4/TET10`) + Multi-Loadcase Envelope | Exact $F=\frac{1}{2}\rho g H^2 W$, $y_{\text{cp}}=H/3$, shared-$\mathbf{K}$ 3-case envelope vs single-case | **0.0000% ($F, y_{\text{cp}}, M_z$) / `0.00e0` diff** | PASS |
| Pre-Stressed Modal ($\pm P_{\text{cr}}$) + ASME VIII-2 3D Stress Linearization | Exact $f_1(T)/f_1(0)=\sqrt{1+T/P_{\text{cr}}}$; pure tension $P_m$ & pure bending $P_b$ | **0.10% / 0.21% ($f_1$); 0.00% ($P_m, P_b$)** | PASS |
| Winkler Elastic Foundation (`HEX8/TET4/TET10`, 0 clamps) + `voigt diff` | Exact settlement $u=F/(kA)$ & bounce $f=\frac{1}{2\pi}\sqrt{kA/m}$; CI `IMPROVED/REGRESSED/UNCHANGED` | **0.0000% ($u$) / 0.000% ($f$)** | PASS |
| Nonlinear Stefan-Boltzmann Thermal Radiation (`HEX8/TET4`) + `wasm_api` | Exact vacuum radiative equilibrium $T_K=(T_{\infty,K}^4+q_{\text{in}}/(\varepsilon\sigma))^{1/4}$ & $Q_{\text{rad}}=Q_{\text{in}}$ | **0.0000% ($T_{\text{top}}, T_{\text{bot}}, Q_{\text{rad}}$)** | PASS |
| Prescribed Displacement (`disp()`) Linear + J2 Plastic + Multi-Loadcase + `inspect .vgt` | Exact $\sigma=E\bar{u}/L$, $R_x=\pm EA\bar{u}/L$, post-yield $\sigma=\sigma_{y0}+E_t(\varepsilon-\varepsilon_y)$ & $\varepsilon_p$ | **0.00000% (linear) / 0.0000% (J2 plastic)** | PASS |
| 3D FEA Cut-Boundary Submodeling (`HEX8/TET10`) + Bolt Joint Bearing/Tear-Out Audit | Exact patch transfer ($10^{-21}\text{ m}$ mismatch), root ZZ `6.49%→5.06%`, exact $\sigma_b$/$\tau_{so}$ | **0.00000% (patch) / 0.00% (bolt lug)** | PASS |
| CLT Composite Laminates (`[0/90]s`, `[0/45/-45/90]s`) + 3D Ply-by-Ply Tsai-Wu FPF | Exact CLT $E_x, \nu_{xy}$, quasi-isotropic $G_{xy}=E_x/(2(1+\nu_{xy}))$, 90° ply `matrix_tension` RF | **0.00000% (CLT & 3D FPF RF)** | PASS |
| Response Spectrum (`SRSS` & Der Kiureghian `CQC`) + 3-Axis Modal Mass Conservation | 3-axis mass `1.0000`, flat $10g$ $u_1$/$V_b$, 45° degenerate $\rho_{12}=1.00000$ & CQC/SRSS $=\sqrt{2}$ | **0.00000% (1-mode) / 0.0006% (CQC/SRSS)** | PASS |
| LEFM Fracture ($K_I / a_c$) & Adaptive RK4 Paris Crack Growth (`through`/`edge`/`surface`) | Exact $a_c=(K_{Ic}/\sigma)^2/\pi$, closed-form Paris $N_{\text{exact}}$, edge $Y(0)=1.1215$, $\Delta K_{\text{th}}$ arrest | **0.00000% ($a_c$, $Y(0)$) / 0.000000% ($N_{\text{prop}}$)** | PASS |
| Transient Structural Newmark-$\beta$ (`DAF`, Damped $\zeta=0.10$, 4-Cycle Energy Conservation) | Exact undamped $\text{DAF}=2.000$, damped $1+e^{-\pi\zeta/\sqrt{1-\zeta^2}}=1.72925$, $E(t)=\text{const}$ | **0.0032% / 0.0017% (DAF) / 0.000000% (Energy)** | PASS |
| 3D Arrhenius-Norton Creep & Constant-Disp Stress Relaxation + Larson-Miller | Exact $\varepsilon_c=A\sigma^n e^{-Q/(RT)}t$, $u_x$, & closed-form $\sigma(t)=[\sigma_0^{1-n}+(n-1)EA_{\text{eff}}t]^{1/(1-n)}$ | **0.00000% ($\varepsilon_c, u_x$) / 0.0057% ($\sigma(t)$)** | PASS |
| 3-Field Electro-Thermal-Mechanical Joule Heating (`Copper_C110` Busbar + Kohlrausch) | Exact $R=L/(\sigma_e A)$, $I$, $P$, $J$, Kohlrausch $\Delta T_{\max}=\sigma_e\Delta V^2/(8k)$, clamped $\sigma_{xx}=-\frac{2}{3}E\alpha\Delta T_{\max}$ | **0.00000% ($R,I,P,J,\Delta T_{\max}$) / 0.39% ($\sigma_{xx}$)** | PASS |
| 3D Compressible Neo-Hookean Hyperelasticity (+50% Stretch & -30% Comp, `Silicone_60A`) | Exact $\lambda_2$, $J$, Cauchy $\sigma_{11}$, 1st PK $P_{11}$ & single-step quadratic NR (6 iters) | **0.00000% ($\lambda_2, J, \sigma_{11}, P_{11}$)** | PASS |
| 3D Acoustic Helmholtz Cavity Modes (Closed `1×0.7×0.5m` & Quarter-Wave Duct) | Exact $f_{l,m,n}=\frac{c}{2}\sqrt{(l/L_x)^2+(m/L_y)^2+(n/L_z)^2}$; duct $f_1=c/(4L), f_2=3c/(4L)$ | **0.21%–0.41% (cavity) / 0.018% (duct $f_1$)** | PASS |
| 6-DOF Superelement Compliance/Stiffness Matrix (`HEX8` & `TET10` Timoshenko Beam) | Exact $EA/L$, Timoshenko $C_{zz}$, $L/(EI)$, $L^2/(2EI)$, Maxwell-Betti & $\mathbf{K}\mathbf{C}=\mathbf{I}_6$ | **0.24%–1.17% / recip $10^{-15}$ / inv $10^{-15}$** | PASS |
| 3D Darcy Porous Media Seepage (Uniform Core & 2-Layer Series Filter + Piping Audit) | Exact $Q=\frac{\kappa A\Delta p}{\mu L}$, $v$, harmonic $\kappa_{\text{eff}}=\frac{2\kappa_1\kappa_2}{\kappa_1+\kappa_2}$, interface $p_{\text{mid}}$ | **0.00000% ($Q, v, \kappa_{\text{eff}}, p_{\text{mid}}$)** | PASS |
| Hertzian Elastic Contact (`Sphere`, `Cylinder`, `PinInHole`) + Subsurface Shear Spalling | Exact Johnson $a/b, p_0, \delta, \tau_{\max}, z_\tau$ & 3D FEA anchor-reaction coupling | **0.00000% (all 12 contact metrics)** | PASS |
| CNC Parametric Size Optimization (`1D` Beam Height & `2D` Strength+Stiffness) | Exact $h^*=\sqrt{6FL\cdot SF/(b S_y)}$ (`14` FEA evals, `-46.4%` / `-59.4%` mass) | **0.62% ($h^*$)**, `FoS=2.003x` | PASS |
| MIL-STD-810H Spectral Random Vibration Fatigue (Steinberg, Rayleigh & Dirlik 1985) | Exact Steinberg, Rayleigh Gamma vs Simpson, Dirlik $\gamma\to 1$ & wideband bimodal | **0.00000% (Steinberg/Rayleigh/Simpson) / 0.59% (Dirlik $\gamma\approx 1$)** | PASS |
| 3D 2-Parameter Mooney-Rivlin Hyperelasticity (+50% Uniaxial & +40% Equibiaxial) | Exact $\lambda_2/\lambda_3$, $J$, Cauchy $\sigma_{11}=\sigma_{22}$, $P_{11}$, MR/NH `1.2755x` & $C_{01}=0$ limit | **0.00000% (uniaxial & equibiaxial) / `0.00e0` ($C_{01}=0$)** | PASS |
| 3D Orthotropic Conduction (`kx/ky=5`) + Transient Thermal Shock Quench (`Steel_304`) | Exact $Q_x/Q_y=5$, 1D Fourier $T(L/2,t)$, biaxial $\frac{E\alpha\Delta T}{1-\nu}$ & free shock amp `30.5x` | **0.00000% ($Q_x/Q_y$) / 0.073% ($T$) / 0.927% ($\sigma_{\text{shock}}$)** | PASS |
| 3D Bidirectional Piezoelectric Coupled FEA (`PZT_5H` Actuator & Sensor, `HEX8/TET4`) | Exact $\Delta z=d_{33}V$, $\Delta x=d_{31}(V/t)L_x$, $F_{\text{blk}}=d_{33}E_3(V/t)A$, $V_{\text{oc}}=g_{33}pt$, $C^T$ | **0.00000% ($\Delta z, \Delta x, C^T, F_{\text{blk}}, V_{\text{oc}}$)** | PASS |
| 3D Multi-Material Regions: Timoshenko `Steel_304+Copper_C110` (`HEX8/TET10`) & Series Bar | Exact Timoshenko $\delta=L^2/(2\rho)$, series $\delta$, series thermal $Q/T_{\text{mid}}$ & per-material FoS | **0.126% / 0.636% (Bi-Metal) / 0.00000% (Series)** | PASS |
| 3D Biot Poroelasticity (`HEX8/TET10`) & Terzaghi Transient Consolidation ($T_v=0.2, 0.5, 1.0$) | Exact $\varepsilon_v=\alpha_B p_0/K$, $\sigma_{\text{tot}}=-\alpha_B p_0$, $\Delta L=\frac{\alpha_B p_0 L}{2(\lambda+2\mu)}$ & Terzaghi $U(T_v)$ | **0.00000% (Biot) / 0.191%–0.016% ($U(T_v)$)** | PASS |
| 3D Rotordynamics Campbell Diagram (Spin-Softening, Southwell Blade & 1X/2X Criticals) | Exact $\omega_{\text{eff}}=\sqrt{\omega_0^2-\Omega^2}$, $\text{RPM}_c=60f_0/\sqrt{2}$, Southwell $\alpha_S=1.14$, 1X/2X crossings | **0.0000% (Softening & 1X) / 0.027% (Blade 2X)** | PASS |
| 3D Fickian Diffusion & Li-ion Intercalation Stress (`HEX8/TET10`, Prussin & Clamped) | Exact $Q_c=DA\Delta c/L$, $\bar{c}(t)=c_0+Jt/L$, Fourier $c(L,t)$, clamped $-\frac{E\beta_c c}{1-\nu}$ & Prussin $\frac{E\beta_c(\bar{c}-c)}{1-\nu}$ | **0.00000% ($Q_c, \bar{c}$, Prussin) / 0.041% (Clamped)** | PASS |
| 3D Unilateral Augmented Lagrangian Contact (`HEX8/TET10`, Signorini SKT + Partial Lift-Off) | Exact gap bar $F_{\text{wall}}=F-\frac{EA}{L}g_0$, cantilever stop kink, partial lift-off zero adhesion & 3D eq | **0.00000% (all 4 regimes) / $10^{-19}\text{ m}$ pen / $10^{-15}$ eq** | PASS |

### Real Scale & OS Memory Benchmarks (`release`, `975 KB`, 8-Core Apple Silicon)

| Scale | HEX8 C3D8I Elements | DOFs | Parallel Assembly | AMG-PCG Solve | Iterations | Peak OS RSS | Timoshenko Error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10k DOF** | 2,592 | 9,990 | **38.0 ms** | **0.63 s** | 107 | 83 MB | 1.232% |
| **50k DOF** | 14,400 | 49,920 | **139.0 ms** | **2.69 s** | 155 | 386 MB | 1.009% |
| **200k DOF** | 62,500 | 204,828 | **472.4 ms** | **11.63 s** | 191 | 1,587 MB | 0.925% |

---

## Quick Start

```bash
# Build ultra-compact single binary (1,124 KB release-lite or 1.65 MiB release)
cargo build --profile release-lite
cargo build --release

# Instant pre-solve .vgt model diagnostics (DOF/RAM estimate, BCs, loads, tokens) without running solver
./target/release/voigt inspect examples/01_cnc_servo_bracket.vgt --json

# Run a compact .vgt simulation DSL and export PNG + Interactive HTML5 3D Viewer + VTU + JSON + STL
./target/release/voigt run examples/01_cnc_servo_bracket.vgt \
  --out-png bracket.png --out-html bracket.html --out-vtu bracket.vtu --out-json bracket.json

# Run deterministic AI structural engineering audit & redesign advisor
./target/release/voigt eval examples/01_cnc_servo_bracket.vgt

# Semantic FEA revision diff for CI sign-off gates (IMPROVED / REGRESSED / UNCHANGED)
./target/release/voigt diff rev_a.vgt rev_b.vgt --json

# Run 10k / 50k / 200k DOF benchmarks
./target/release/voigt bench all

# Start Slim 5-Tool JSON-RPC 2.0 MCP server for AI agents
./target/release/voigt mcp
```

### Compact `.vgt` DSL Example

```text
model "cnc_servo_bracket" {
  geometry: step("part.stp")            // or part("cnc_servo_bracket") / stl(...) / obj(...) / bary(...)
  mesh: hex8(size=3.0mm, snap=true)     // hex8 (C3D8I), tet4, or tet10
  material: CFRP(angle=45deg)           // or Al6061_T6, PLA_FDM, PETG_FDM, CFRP_Woven...
  region(box=[0, 0, 0, 100mm, 5mm, 20mm], material=Copper_C110) // multi-material assemblies
  adaptive(target_error=5%, max_iters=2)
  fatigue(cycles=1e6, R=-1)
  fix(face="left")
  support(face="bottom", mode="compression_only")
  bearing_load(face="top_hole", force=[0, -2400N, 0])
  bolt_preload(hole="top_hole", force=5000N)
  loadcase "cruise" { load(face="top_hole", force=[0, -1200N, 0]); spin(rpm=15000, axis=[0, 0, 1], origin=[0, 0, 0]) }
  loadcase "hydro_surge" { hydrostatic(face="left", density=1000, surface=0.5m) }
  scl(name="root_wall", p0=[30mm, 0mm, 15mm], p1=[30mm, 12mm, 15mm])
  radiation(face="top", emissivity=0.85, t_amb=25C)
  gravity: [0, -9.81, 0]
  solve: prestressed_modal(modes=4) // or static / nonlinear_static / plastic / transient_dynamic / random_vibration / harmonic / thermal / modal / topopt
}
```

### Slim 5-Tool MCP Server (`voigt mcp`)

| Tool | Purpose |
| :--- | :--- |
| `voigt_inspect` | Inspect STL/OBJ/bary/parametric geometry, watertightness, semantic faces & named holes |
| `voigt_mesh` | Generate & Jacobian-audit conformal 3D `hex8` / `tet4` / `tet10` volume meshes |
| `voigt_solve` | Run static, thermal, thermo-elastic, modal, or SIMP topopt from DSL; export `.vtu`/`.stl` |
| `voigt_render` | Render 2400×1440 (2.5K QHD, 2×2 SSAA + SSAO) PNG engineering contour report with colorbar & hotspot callout arrows |
| `voigt_eval` | Deterministic engineering audit: FoS, yield ratio, hotspot 3D coords, thicken/fillet/material-swap advice |

---

## License

MIT
