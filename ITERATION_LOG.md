# Voigt 本地持续迭代日志（Iteration Log）

> 所有版本均仅保留在本地 Git 仓库与 Tag 中，每轮通过 `RUSTFLAGS="-D warnings"`、`cargo clippy --all-targets -- -D warnings` 及自动化单元测试/解析解基准验证。

---

## v0.1.0 — 竞品分析、项目初始化与工程材料库
- 完成竞品深度调研（Ansys Mechanical、COMSOL、CalculiX、FEniCSx、Code_Aster、FreeCAD FEM、PyAnsys/COMSOL MCP、Rust FEM 生态），写入 `COMPETITOR_ANALYSIS.md`。
- 选定工程辨识度高、无撞车的英文短名 **`voigt`**，在本地初始化 Git 仓库。
- 配置极简零 C/C++/Fortran 依赖的 `Cargo.toml`（含 `release-lite` `opt-level="z" + fat LTO + strip`）与 `error.rs`、`material.rs`（11 种工业/3D打印材料库及 Voigt 弹性本构矩阵 $D$）、零依赖纯 Rust `json.rs` 解析/序列化器与 CLI 骨架。
