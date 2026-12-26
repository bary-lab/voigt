# Voigt 竞品深度调研与市场空白分析（Competitor Analysis）

> 调研日期：2026-12-27 | 目标定位：**世界级 AI 原生无头纯 Rust 单文件 3D 有限元（FEA）结构应力、热传导、模态与拓扑优化仿真引擎**

---

## 1. 老牌工业/开源 FEA 引擎横向解剖

| 引擎 / 平台 | 许可与定位 | 安装包与运行体积 | 核心依赖栈 | 自动化 / AI 友好度 | 典型痛点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ansys Mechanical** | 商业闭源（工业霸主） | **30–150 GB**（单 Mechanical 模块 40–50 GB） | Windows/企业 Linux、FlexNet 授权服务器、专有 GUI、内置 Python、建议 32–128 GB RAM + 专业 GPU | 依赖庞大的 PyAnsys/MAPDL 会话服务与昂贵商业 License | 无法在轻量 CI/边缘/本地 Agent 沙盒内秒级启动；单席位年费数万美元 |
| **COMSOL Multiphysics** | 商业闭源（多物理场标杆） | **5–25 GB** | 自带 JVM 运行时、PARDISO/MUMPS 求解器、Java API、许可证服务器 | 缺乏官方纯 Python 原生接口，依赖 `mph` 桥接 JVM | JVM + 商业授权沉重，部署链路复杂，难以作为轻量工具内嵌 |
| **CalculiX (`ccx`/`cgx`)** | 开源 GPL（Abaqus 语法兼容） | 二进制 < 20 MB，但完整工具链需数百 MB | **Fortran 运行时 (`libgfortran`)**、BLAS/LAPACK、ARPACK、SPOOLES/PARDISO、外接 Gmsh/Netgen | 输入为历史悠久的 `.inp` 卡片文本，需外部独立网格划分器与后处理软件 | 跨平台静态分发困难（Fortran+LAPACK 依赖链脆弱）；无内置体网格生成与高清云图渲染；无结构审计语义 |
| **FEniCSx (`DOLFINx`)** | 开源 LGPL（学术 PDE 自动化） | **1–3 GB**（含科学计算栈与 Docker/Conda） | C++20、CMake、**PETSc / SLEPc**、MPI、ParMETIS/PT-SCOTCH、NumPy/SciPy | 偏弱形式偏微分方程科研代码，非面向机械零件端到端工程工作流 | 依赖地狱（macOS/Windows 常需 Docker/WSL）；面向数学建模而非开箱即用的工程应力/安全系数审计 |
| **Code_Aster** | 开源 GPL（EDF 核电/土木重器） | **5–15 GB**（Salome-Meca 3–6 GB） | GCC/GFortran、Python、MED/HDF5、MUMPS、PETSc、BLAS/LAPACK、MFront | Linux 原生为主，命令文件繁复 | 体积庞大、上手门槛极高、macOS 支持弱 |
| **FreeCAD FEM** | 开源 LGPL（桌面 CAD 前后处理） | **1–2 GB**（含 FreeCAD + Gmsh + CalculiX） | Qt GUI、OpenCASCADE、Python、外挂 CalculiX/Elmer/Gmsh | 强绑定桌面 GUI 与外挂二进制调度 | 并非原生求解器；无头自动化易碎且多进程拼接延迟高 |

---

## 2. 现有 AI-FEA MCP 生态与 Rust FEM 库现状

### 2.1 GitHub 上的 PyAnsys / COMSOL MCP 套壳层
近年来涌现了一批面向大模型的 FEA MCP 仓库：
- **Ansys 官方系**：`ansys/pymapdl-mcp`、`ansys/pymechanical-mcp`、`ansys/ansys-fluent-mcp`、`ansys/pyansys-common-mcp`。
- **COMSOL 社区系**：`wjc9011/COMSOL_Multiphysics_MCP`、`cfs-energy/comsol-support`、`lesong521-cell/COMSOL-MCP`、`777gegewu/comsol-mcp`。

**核心局限（本质仍是“重型商业软件的远程遥控套壳”）**：
1. **前提苛刻**：用户本地或服务器必须先安装 20–50 GB 的 Ansys/COMSOL 并持有有效商业许可证，普通个人开发者、开源硬件团队、3D 打印/无人机创客和云端 AI Coding Agent 根本跑不起来。
2. **启动延迟高、反馈链路断裂**：拉起 MAPDL / COMSOL Java 会话动辄十余秒至数十秒，且多数只返回原始日志或临时脚本，缺乏“几何自动体网格 → 多物理场求解 → 科研级云图自检 → 定量工程修改建议（加厚/倒角/换材）”的紧凑零依赖闭环。

### 2.2 现有 Rust FEM 开源生态
- **`fenris` / `fenris-solid`**：优秀的高阶有限元学术研究库，偏重计算机图形学与可组合弱形式抽象，但 API 处于实验演进阶段，不包含端到端 CAD/STL 体网格划分、工程边界条件 DSL、科研级云图渲染或 MCP 接口。
- **`faer` / `nalgebra` / `sprs` / `russell_lab`**：优秀的通用线性代数/稀疏矩阵底层库，属于“零部件”而非开箱即用的工程 FEA 求解器。
- **`femr` / `fe-engine` / `RustFEA` / `pmsim` / `vcad-kernel-fea`**：处于早期社区探索阶段，普遍缺少 **单文件 <= 3 MB 极速分发 + 内置自适应体网格生成 + 多物理场（静力学/热传导/热力耦合/模态/SIMP 拓扑优化）+ 内置高清云图工程报告渲染 + AI 原生 DSL/MCP/工程审计闭环** 的完整产品形态。

---

## 3. Voigt 锚定的巨大市场空白

在 **3D 打印功能件、CNC 铝合金/钛合金机械零件、无人机机臂、机器人关节支架** 等高频工程验证场景中，80% 以上的设计师与 AI Agent 需要的并不是 50 GB 的全套核电站级仿真工作站，而是：

1. **极致便携的单二进制（<= 3.0 MB）**：纯 Rust 编写，零 Fortran、零 C++、零 BLAS/LAPACK/MKL/PETSc/JVM 依赖，拷贝即跑，毫秒至秒级出结果。
2. **一站式无头全链路**：原生读入 `.stl` / `.obj` / `.bary` / 参数化 CSG 实体 → 内置体网格生成器（HEX8 / TET4 / TET10，雅可比正定性严格自检）→ 真稀疏矩阵多线程并行组装与 AMG/IC-PCG 求解 → 内置 3D 渲染器直接输出带色标图例与最大应力标注箭头的高清 PNG 报告 + ParaView `.vtu` + JSON。
3. **严格可验证的物理内核**：通过经典解析解与 NAFEMS 基准测试（单轴拉伸、悬臂梁弯曲、Kirsch 圆孔应力集中、稳态/瞬态热传导、悬臂梁固有频率模态），绝不伪造云图。
4. **AI 原生闭环（DSL + Slim 5-Tool MCP + `eval` 工程审计）**：用 10 行声明式 DSL 描述语义面锚点（如 `fix(face="left")`、`load(face="top_hole", force=[0, -500N, 0])`），通过 5 个精简 MCP 工具让 AI Agent 自动完成“建模 → 网格 → 求解 → 审图 → 定量加厚/倒角/换材优化”的闭环。

---

## 4. 命名决策：`voigt`

- **名称**：**Voigt**（命令行与 crate 名：`voigt`）
- **渊源**：致敬德国物理学家 Woldemar Voigt 提出的 **Voigt 记号（Voigt Notation）**——连续介质力学与 3D 有限元中将对称二阶应力/应变张量压缩为 6 维工程向量、构建 $B^T D B$ 单元刚度矩阵的基石。
- **辨识度**：5 个字母，简短响亮、无撞车（crates.io 与本地工作区均无同名 FEA 引擎），专业工程气质鲜明。
