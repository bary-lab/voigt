# Voigt `v2.5.0`

**English** | [简体中文](./README.zh-CN.md) | [Competitor Analysis](./COMPETITOR_ANALYSIS.md) | [Benchmark Report](./BENCHMARK_REPORT.md) | [Iteration Log](./ITERATION_LOG.md)

**A `719 KB` (`0.70 MB`) pure-Rust, zero-dependency, AI-native headless 3D Finite Element Analysis (FEA) engine for linear static structural stress, steady/transient heat transfer, thermo-elastic coupling, modal resonance, linear buckling, and 3D SIMP topology optimization.**

> Replace 30–50 GB Ansys/COMSOL installations and fragile Fortran/LAPACK toolchains for 3D-printed parts, CNC mechanical brackets, heatsinks, drones, and robotics with a single `< 1 MB` binary that goes from **STL / OBJ / `bary.scene.v1` / Parametric CSG → Conformal 3D Volume Mesh → Real Multi-Threaded AMG-PCG Sparse Solve → Publication-Grade PNG Stress/Temp/Mode Reports + ParaView `.vtu` + Deterministic AI Structural Audit**.

---

## Key Highlights

- **Ultra-Compact Single Binary (`719 KB` `release-lite` / `975 KB` `release`)**: Pure Rust with **zero Fortran, zero C++, zero BLAS/LAPACK/MKL/PETSc/JVM**. Ships anywhere, runs instantly in headless CI or AI agent sandboxes.
- **Rigorous 3D Finite Element Math Kernel**:
  - **HEX8 C3D8I** (Wilson-Taylor-Beresford incompatible modes statically condensed at the element level — eliminates bending shear locking while passing the 3D constant-strain patch test), **TET4**, and quadratic **TET10** (`C3D10`, 4-pt stiffness / 11-pt consistent mass / HRZ positive lumped mass).
  - **11 Built-in Engineering Materials (SI)**: `Al6061_T6`, `Al7075_T6`, `Steel_304`, `Steel_4140`, `Ti_6Al_4V`, `Copper_C110`, `CFRP`, `PLA`, `PETG`, `ABS`, `Nylon_PA12`.
  - **Direct-CSR Parallel Assembly + Multi-Level Block-GS AMG-PCG** + `IC(0)` + `RCM Skyline LDL^T` exact solver + BFS disconnected-body & rigid-body singularity guard.
- **Full Multiphysics Suite**:
  - **3D Linear Static Structural**: Von Mises, principal stresses ($\sigma_1, \sigma_2, \sigma_3$), Factor of Safety, gravity, face traction/pressure, bolt-hole loads.
  - **Steady & Transient Heat Transfer + Thermo-Elastic Coupling**: Dirichlet temperature, heat power/flux, consistent surface-integrated Robin convection, Backward Euler / Crank-Nicolson transient stepping, and thermal expansion stress.
  - **Modal Eigenvalue & Linear Buckling**: Bathe inverse subspace iteration with $M$-norm column scaling, consistent mass + lumped payload point masses, automatic Torsion/Bending mode classifier, and Euler geometric-stiffness buckling.
  - **3D SIMP Topology Optimization**: Bourdin density filter + Wang-Lazarov-Sigmund Heaviside $\beta$-continuation + Optimality Criteria bisection + connectivity-guaranteed solid extraction + full FEA re-verification + hollowed `.stl` export.
- **Built-In Pure-Rust 3D Contour Renderer & ParaView Export**: Per-pixel scientific colormaps (**Turbo**, **Viridis**, **Inferno**, **Jet**), studio Phong shading, magnified deformed vs undeformed ghost overlay, anti-aliased CAD vector typography, colorbar legends with yield markers, 3D-projected hotspot callout arrows, plus `.vtu` / `.json` / `.stl` export.
- **AI-Native Closed Loop**: Compact `.vgt` simulation DSL with semantic face/hole anchors (`fix(face="left")`, `load(face="top_hole", force=[0, -500N, 0])`), quantitative `eval` structural auditor (thickness delta, fillet radius, cooling boost, modal stiffening, drop-in material swap table), and **Slim 5-Tool JSON-RPC 2.0 MCP Server** (`voigt mcp`).

---

## Verified Engineering Showcases (Rendered Directly by Voigt)

### 1. CNC 6061-T6 Servo Motor Cantilever Bracket (`22,284 DOFs`, 3-Level AMG-PCG in `1.90 s`)
![CNC Servo Motor Cantilever Bracket Von Mises & Deformed Comparison](./examples/out/01_cnc_servo_bracket.png)

### 2. L-Bracket 3D SIMP Topology Optimization (`-44.9% Mass`, Re-Solved `FoS = 6.26x` in `6.85 s`)
![L-Bracket SIMP Topology Optimization Before vs After](./examples/out/02_l_bracket_topopt.png)

### 3. 7-Fin Aluminum Heatsink Steady Conduction + Convection + Thermal Stress (`54,219 DOFs`, `85.0 W / 85.0 W` Energy Closure)
![Finned Aluminum Heatsink Thermal & Coupled Thermal Stress](./examples/out/03_finned_heatsink_thermal.png)

### 4. Quadcopter CFRP Drone Arm 4-Mode Resonance Gallery (`755 ms`, Catches `180 Hz` Cruise Resonance + Mode 4 Torsion)
![Quadcopter CFRP Drone Arm Modal Resonance Gallery](./examples/out/04_drone_arm_modal.png)

---

## Analytical Verification & Scaling Benchmarks

All 10 analytical / NAFEMS benchmarks are enforced automatically via `cargo test --test analytical_benchmarks`:

| Verification Benchmark | Exact / Analytical Reference | Voigt Error | Status |
| :--- | :--- | ---: | :---: |
| Uniaxial Tension Patch Test (`HEX8 / TET4 / TET10`) | $\sigma_{xx}=100\,\text{MPa}$, Poisson lateral strain | **< 0.01%** | PASS |
| Cantilever Beam Tip Deflection (`HEX8 C3D8I` / `TET10`) | Euler-Bernoulli & Timoshenko theory | **1.09% / 0.84%** | PASS |
| Plate with Circular Hole (`Kirsch / Howland`) | $K_t \approx 3.03$ at hole crown, $-1.0p$ at equator | **< 3.0%** | PASS |
| 1D Conduction+Convection / 2D Harmonic / Transient Thermal | Exact Robin, $\sinh(\pi y)/\sinh(\pi)$, exponential cooling | **< 0.01% – < 1.0%** | PASS |
| Constrained Thermo-Elastic Bar | $\sigma_{xx} = -E \alpha \Delta T$ | **< 0.01%** | PASS |
| Cantilever Beam Natural Frequencies (Modes 1–3) | Exact Euler-Bernoulli $f_1, f_2, f_3$ | **0.83% / 0.61% / 0.74%** | PASS |
| Euler Column Linear Buckling | $P_{cr} = \pi^2 E I / (4 L^2)$ | **0.89%** | PASS |

### Real Scale & OS Memory Benchmarks (`release`, `975 KB`, 8-Core Apple Silicon)

| Scale | HEX8 C3D8I Elements | DOFs | Parallel Assembly | AMG-PCG Solve | Iterations | Peak OS RSS | Timoshenko Error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10k DOF** | 2,592 | 9,990 | **38.0 ms** | **0.63 s** | 107 | 83 MB | 1.232% |
| **50k DOF** | 14,400 | 49,920 | **139.0 ms** | **2.69 s** | 155 | 386 MB | 1.009% |
| **200k DOF** | 62,500 | 204,828 | **472.4 ms** | **11.63 s** | 191 | 1,587 MB | 0.925% |

---

## Quick Start

```bash
# Build ultra-compact single binary (719 KB release-lite or 975 KB release)
cargo build --profile release-lite
cargo build --release

# Run a compact .vgt simulation DSL and export PNG + ParaView VTU + JSON + STL
./target/release/voigt run examples/01_cnc_servo_bracket.vgt \
  --out-png bracket.png --out-vtu bracket.vtu --out-json bracket.json

# Run deterministic AI structural engineering audit & redesign advisor
./target/release/voigt eval examples/01_cnc_servo_bracket.vgt

# Run 10k / 50k / 200k DOF benchmarks
./target/release/voigt bench all

# Start Slim 5-Tool JSON-RPC 2.0 MCP server for AI agents
./target/release/voigt mcp
```

### Compact `.vgt` DSL Example

```text
model "cnc_servo_bracket" {
  geometry: part("cnc_servo_bracket")   // or stl("part.stl") / obj("part.obj") / bary("scene.json")
  mesh: hex8(size=3.0mm, snap=true)     // hex8 (C3D8I), tet4, or tet10
  material: Al6061_T6
  fix(face="left")
  load(face="top_hole", force=[0, -1800N, 0])
  gravity: [0, -9.81, 0]
  solve: static(safety_factor=2.0)      // static / thermal / thermo_elastic / modal / topopt
}
```

### Slim 5-Tool MCP Server (`voigt mcp`)

| Tool | Purpose |
| :--- | :--- |
| `voigt_inspect` | Inspect STL/OBJ/bary/parametric geometry, watertightness, semantic faces & named holes |
| `voigt_mesh` | Generate & Jacobian-audit conformal 3D `hex8` / `tet4` / `tet10` volume meshes |
| `voigt_solve` | Run static, thermal, thermo-elastic, modal, or SIMP topopt from DSL; export `.vtu`/`.stl` |
| `voigt_render` | Render 1600×960 PNG engineering contour report with colorbar & hotspot callout arrows |
| `voigt_eval` | Deterministic engineering audit: FoS, yield ratio, hotspot 3D coords, thicken/fillet/material-swap advice |

---

## License

MIT
