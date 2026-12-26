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
