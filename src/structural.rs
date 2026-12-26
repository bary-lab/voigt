use std::time::Instant;

use crate::amg::AmgPreconditioner;
use crate::element::{
    element_stress_recovery, element_structural_stiffness, element_thermal_load,
};
use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::{StressTensor, Vec3};
use crate::mesh::{Element, VolumeMesh};
use crate::parallel::parallel_range_map;
use crate::sparse::{
    BlockJacobi3Preconditioner, CsrMatrix, Ic0Preconditioner, PcgConfig, SkylineLdlt,
    TripletBuilder, pcg_solve,
};

/// Dirichlet displacement constraint on a node.
#[derive(Debug, Clone, Copy)]
pub struct NodeConstraint {
    pub node: usize,
    /// Which axes [x, y, z] are fixed.
    pub mask: [bool; 3],
    /// Prescribed displacement values [m] for constrained axes.
    pub values: [f64; 3],
}

impl NodeConstraint {
    pub fn fixed_all(node: usize) -> Self {
        Self {
            node,
            mask: [true, true, true],
            values: [0.0, 0.0, 0.0],
        }
    }

    pub fn roller_x(node: usize) -> Self {
        Self {
            node,
            mask: [true, false, false],
            values: [0.0, 0.0, 0.0],
        }
    }

    pub fn roller_y(node: usize) -> Self {
        Self {
            node,
            mask: [false, true, false],
            values: [0.0, 0.0, 0.0],
        }
    }

    pub fn roller_z(node: usize) -> Self {
        Self {
            node,
            mask: [false, false, true],
            values: [0.0, 0.0, 0.0],
        }
    }
}

/// Structural load definitions.
#[derive(Debug, Clone)]
pub enum StructuralLoad {
    /// Concentrated nodal force [N].
    PointForce { node: usize, force: Vec3 },
    /// Uniform traction vector [Pa = N/m^2] applied on listed surface faces.
    SurfaceTraction {
        face_indices: Vec<usize>,
        traction: Vec3,
    },
    /// Total force vector [N] distributed uniformly by area across listed surface faces.
    TotalFaceForce {
        face_indices: Vec<usize>,
        total_force: Vec3,
    },
    /// Normal pressure [Pa] on listed surface faces (positive = inward compression along -normal).
    SurfacePressure {
        face_indices: Vec<usize>,
        pressure: f64,
    },
    /// Uniform gravitational / inertial acceleration [m/s^2], e.g. (0, -9.81, 0).
    Gravity(Vec3),
    /// Nodal temperature field [degC] relative to stress-free reference temperature [degC].
    ThermalField {
        nodal_temp_c: Vec<f64>,
        ref_temp_c: f64,
    },
}

/// Linear solver backend preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearSolverChoice {
    Auto,
    DirectLdlt,
    PcgIc0,
    PcgBlockJacobi,
    PcgAmg,
}

/// Complete specification for a 3D linear static structural simulation.
#[derive(Debug, Clone)]
pub struct StaticProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub loads: Vec<StructuralLoad>,
    /// Enable Wilson-Taylor-Beresford C3D8I incompatible modes for HEX8 elements (default: true).
    pub incompatible_modes: bool,
    pub solver: LinearSolverChoice,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
    /// Optional per-element stiffness multiplier (e.g. SIMP rho^p) during topology optimization.
    pub element_stiffness_scale: Option<Vec<f64>>,
    /// Optional initial displacement guess for warm-starting PCG.
    pub initial_guess: Option<Vec<f64>>,
}

impl StaticProblem {
    pub fn new(material: Material) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            loads: Vec::new(),
            incompatible_modes: true,
            solver: LinearSolverChoice::Auto,
            pcg_tol: 1e-8,
            pcg_max_iters: 12_000,
            element_stiffness_scale: None,
            initial_guess: None,
        }
    }

    pub fn fix_nodes(&mut self, nodes: &[usize]) {
        for &n in nodes {
            self.constraints.push(NodeConstraint::fixed_all(n));
        }
    }
}

/// Complete post-processed results of a 3D linear static structural solve.
#[derive(Debug, Clone)]
pub struct StaticResult {
    pub displacements: Vec<Vec3>,
    pub raw_u: Vec<f64>,
    pub nodal_stresses: Vec<StressTensor>,
    pub nodal_von_mises: Vec<f64>,
    pub element_stresses: Vec<StressTensor>,
    pub element_von_mises: Vec<f64>,
    pub max_displacement: f64,
    pub max_displacement_node: usize,
    pub max_von_mises: f64,
    pub max_von_mises_node: usize,
    pub max_von_mises_pos: Vec3,
    pub max_principal_stress: f64,
    pub min_principal_stress: f64,
    pub min_safety_factor: f64,
    pub yield_ratio: f64,
    pub compliance: f64,
    pub total_volume: f64,
    pub total_mass_kg: f64,
    pub applied_force_sum: Vec3,
    pub reaction_force_sum: Vec3,
    pub assembly_time_ms: f64,
    pub solve_time_ms: f64,
    pub iterations: usize,
    pub relative_residual: f64,
    pub solver_name: String,
}

/// Assemble global structural stiffness matrix K (in CSR) and element volumes in parallel.
pub fn assemble_structural_stiffness(
    mesh: &VolumeMesh,
    mat: &Material,
    incompatible_modes: bool,
    scale_per_elem: Option<&[f64]>,
) -> Result<(CsrMatrix, f64)> {
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    let d_mat = mat.elasticity_matrix_voigt();
    let n_elem = mesh.num_elements();
    if n_elem == 0 || n_nodes == 0 {
        return Err(VoigtError::Mesh("Cannot assemble stiffness for empty mesh".into()));
    }

    type AsmChunk = Result<(Vec<(usize, usize, f64)>, f64)>;
    let partials: Vec<AsmChunk> = parallel_range_map(n_elem, 64, |lo, hi| {
        let mut triplets = Vec::with_capacity((hi - lo) * 256);
        let mut vol_sum = 0.0;
        for ei in lo..hi {
            let elem = &mesh.elements[ei];
            let scale = scale_per_elem.map(|s| s[ei]).unwrap_or(1.0);
            let est = element_structural_stiffness(elem, &mesh.nodes, &d_mat, incompatible_modes)?;
            vol_sum += est.volume;
            let enodes = elem.nodes();
            let dim = est.dim;
            for (a, &na) in enodes.iter().enumerate() {
                let ga = 3 * na;
                for (b, &nb) in enodes.iter().enumerate() {
                    let gb = 3 * nb;
                    for ia in 0..3 {
                        let row = ga + ia;
                        let lr = 3 * a + ia;
                        for ib in 0..3 {
                            let val = est.ke[lr * dim + (3 * b + ib)] * scale;
                            if val != 0.0 {
                                triplets.push((row, gb + ib, val));
                            }
                        }
                    }
                }
            }
        }
        Ok((triplets, vol_sum))
    });

    let mut total_triplets = 0usize;
    let mut total_vol = 0.0;
    let mut unwrapped = Vec::with_capacity(partials.len());
    for part in partials {
        let (t, v) = part?;
        total_triplets += t.len();
        total_vol += v;
        unwrapped.push(t);
    }

    let mut builder = TripletBuilder::with_capacity(n_dof, n_dof, total_triplets);
    for t in unwrapped {
        builder.extend_from(t);
    }
    Ok((builder.build_csr(), total_vol))
}

/// Assemble the global external structural load vector F [N] and optional nodal delta-T [K].
pub fn assemble_structural_rhs(
    mesh: &VolumeMesh,
    mat: &Material,
    loads: &[StructuralLoad],
    scale_per_elem: Option<&[f64]>,
) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
    let n_nodes = mesh.num_nodes();
    let mut rhs = vec![0.0; 3 * n_nodes];
    let mut nodal_dt: Option<Vec<f64>> = None;

    for load in loads {
        match load {
            StructuralLoad::PointForce { node, force } => {
                if *node >= n_nodes {
                    return Err(VoigtError::InvalidInput(format!(
                        "PointForce node {node} out of range (num_nodes={n_nodes})"
                    )));
                }
                rhs[3 * node] += force.x;
                rhs[3 * node + 1] += force.y;
                rhs[3 * node + 2] += force.z;
            }
            StructuralLoad::SurfaceTraction {
                face_indices,
                traction,
            } => {
                apply_face_traction(mesh, face_indices, *traction, &mut rhs)?;
            }
            StructuralLoad::TotalFaceForce {
                face_indices,
                total_force,
            } => {
                let mut total_area = 0.0;
                for &fi in face_indices {
                    let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                        VoigtError::InvalidInput(format!("Surface face index {fi} out of range"))
                    })?;
                    total_area += face.area;
                }
                if total_area <= 1e-20 {
                    return Err(VoigtError::InvalidInput(
                        "TotalFaceForce applied to zero-area face selection".into(),
                    ));
                }
                let traction = *total_force * (1.0 / total_area);
                apply_face_traction(mesh, face_indices, traction, &mut rhs)?;
            }
            StructuralLoad::SurfacePressure {
                face_indices,
                pressure,
            } => {
                for &fi in face_indices {
                    let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                        VoigtError::InvalidInput(format!("Surface face index {fi} out of range"))
                    })?;
                    let traction = face.normal * (-*pressure);
                    distribute_single_face_traction(mesh, face, traction, &mut rhs);
                }
            }
            StructuralLoad::Gravity(g) => {
                for (ei, elem) in mesh.elements.iter().enumerate() {
                    let density_scale = scale_per_elem.map(|s| s[ei]).unwrap_or(1.0);
                    let (diag_mass, _vol) = crate::element::element_structural_mass(
                        elem,
                        &mesh.nodes,
                        mat.density * density_scale,
                        true,
                    )?;
                    for (local_i, &ni) in elem.nodes().iter().enumerate() {
                        let m_i = diag_mass[3 * local_i];
                        rhs[3 * ni] += m_i * g.x;
                        rhs[3 * ni + 1] += m_i * g.y;
                        rhs[3 * ni + 2] += m_i * g.z;
                    }
                }
            }
            StructuralLoad::ThermalField {
                nodal_temp_c,
                ref_temp_c,
            } => {
                if nodal_temp_c.len() != n_nodes {
                    return Err(VoigtError::InvalidInput(format!(
                        "ThermalField length {} != num_nodes {}",
                        nodal_temp_c.len(),
                        n_nodes
                    )));
                }
                let dt: Vec<f64> = nodal_temp_c.iter().map(|&t| t - *ref_temp_c).collect();
                for (ei, elem) in mesh.elements.iter().enumerate() {
                    let scale = scale_per_elem.map(|s| s[ei]).unwrap_or(1.0);
                    let f_th = element_thermal_load(elem, &mesh.nodes, mat, &dt)?;
                    for (local_i, &ni) in elem.nodes().iter().enumerate() {
                        rhs[3 * ni] += f_th[3 * local_i] * scale;
                        rhs[3 * ni + 1] += f_th[3 * local_i + 1] * scale;
                        rhs[3 * ni + 2] += f_th[3 * local_i + 2] * scale;
                    }
                }
                nodal_dt = Some(dt);
            }
        }
    }

    Ok((rhs, nodal_dt))
}

fn apply_face_traction(
    mesh: &VolumeMesh,
    face_indices: &[usize],
    traction: Vec3,
    rhs: &mut [f64],
) -> Result<()> {
    for &fi in face_indices {
        let face = mesh.surface_faces.get(fi).ok_or_else(|| {
            VoigtError::InvalidInput(format!("Surface face index {fi} out of range"))
        })?;
        distribute_single_face_traction(mesh, face, traction, rhs);
    }
    Ok(())
}

/// Consistent surface traction distribution for linear tri/quad AND quadratic TET10 faces!
/// For a 6-node quadratic triangle (TET10 face), consistent integration of uniform traction assigns
/// 0 to the 3 corner nodes and 1/3 of face force to each of the 3 mid-edge nodes!
fn distribute_single_face_traction(
    mesh: &VolumeMesh,
    face: &crate::mesh::SurfaceFace,
    traction: Vec3,
    rhs: &mut [f64],
) {
    let total_f = traction * face.area;
    if let Element::Tet10(en) = mesh.elements[face.element_idx] {
        // Find the 3 mid-edge nodes belonging to this triangular face
        let corners = &face.nodes;
        if corners.len() == 3 {
            let edges = [(0usize, 1usize, 4usize), (1, 2, 5), (2, 0, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9)];
            let mut mid_nodes = [0usize; 3];
            let mut found = 0;
            for (ea, eb, mid_slot) in edges {
                let na = en[ea];
                let nb = en[eb];
                if corners.contains(&na) && corners.contains(&nb) && found < 3 {
                    mid_nodes[found] = en[mid_slot];
                    found += 1;
                }
            }
            if found == 3 {
                // Exact consistent integral of N_i over a 6-node quadratic triangle:
                // corners = 0, mid-edges = Area/3
                let w = 1.0 / 3.0;
                for &m in &mid_nodes {
                    rhs[3 * m] += total_f.x * w;
                    rhs[3 * m + 1] += total_f.y * w;
                    rhs[3 * m + 2] += total_f.z * w;
                }
                return;
            }
        }
    }
    let k = face.nodes.len() as f64;
    let f_node = total_f * (1.0 / k);
    for &ni in &face.nodes {
        rhs[3 * ni] += f_node.x;
        rhs[3 * ni + 1] += f_node.y;
        rhs[3 * ni + 2] += f_node.z;
    }
}

/// Solve a 3D linear static structural problem end-to-end.
pub fn solve_static(mesh: &VolumeMesh, problem: &StaticProblem) -> Result<StaticResult> {
    problem.material.validate()?;
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;

    let t_asm = Instant::now();
    let (k_orig, total_volume) = assemble_structural_stiffness(
        mesh,
        &problem.material,
        problem.incompatible_modes,
        problem.element_stiffness_scale.as_deref(),
    )?;
    let (f_orig, nodal_dt) = assemble_structural_rhs(
        mesh,
        &problem.material,
        &problem.loads,
        problem.element_stiffness_scale.as_deref(),
    )?;

    // Build Dirichlet fixed DOF list (deduplicated)
    let mut fixed_map = vec![None::<f64>; n_dof];
    for c in &problem.constraints {
        if c.node >= n_nodes {
            return Err(VoigtError::InvalidInput(format!(
                "Constraint node {} out of range (num_nodes={n_nodes})",
                c.node
            )));
        }
        for axis in 0..3 {
            if c.mask[axis] {
                fixed_map[3 * c.node + axis] = Some(c.values[axis]);
            }
        }
    }
    let mut fixed_pairs = Vec::new();
    let mut fixed_dofs = Vec::new();
    for (dof, val) in fixed_map.iter().enumerate() {
        if let Some(v) = *val {
            fixed_pairs.push((dof, v));
            fixed_dofs.push(dof);
        }
    }

    // Singularity & rigid-body constraint check BEFORE solving!
    k_orig.check_constraint_sufficiency(3, &fixed_dofs)?;

    let mut k = k_orig.clone();
    let mut rhs = f_orig.clone();
    k.apply_dirichlet(&mut rhs, &fixed_pairs);
    let assembly_time_ms = t_asm.elapsed().as_secs_f64() * 1e3;

    // Solve linear system K * u = rhs
    let t_solve = Instant::now();
    let mut u = problem
        .initial_guess
        .clone()
        .filter(|g| g.len() == n_dof)
        .unwrap_or_else(|| vec![0.0; n_dof]);
    // Ensure initial guess satisfies Dirichlet values
    for &(dof, val) in &fixed_pairs {
        u[dof] = val;
    }

    let chosen = match problem.solver {
        LinearSolverChoice::Auto => {
            if n_dof <= 1800 {
                LinearSolverChoice::DirectLdlt
            } else if n_dof <= 8000 {
                LinearSolverChoice::PcgIc0
            } else {
                LinearSolverChoice::PcgAmg
            }
        }
        other => other,
    };

    let (iterations, relative_residual, solver_name) = match chosen {
        LinearSolverChoice::DirectLdlt => {
            let factor = SkylineLdlt::factorize(&k)?;
            u = factor.solve(&rhs);
            let res_vec = k.mul_vec(&u);
            let mut r_sq = 0.0;
            let mut b_sq = 0.0;
            for i in 0..n_dof {
                let diff = rhs[i] - res_vec[i];
                r_sq += diff * diff;
                b_sq += rhs[i] * rhs[i];
            }
            let rel = if b_sq > 1e-30 {
                (r_sq / b_sq).sqrt()
            } else {
                0.0
            };
            (1, rel, "Direct RCM Skyline LDLT".to_string())
        }
        LinearSolverChoice::PcgIc0 => {
            let cfg = PcgConfig {
                tol: problem.pcg_tol,
                max_iters: problem.pcg_max_iters,
            };
            if let Some(ic0) = Ic0Preconditioner::build(&k) {
                let stats = pcg_solve(&k, &rhs, &mut u, &ic0, cfg)?;
                (
                    stats.iterations,
                    stats.relative_residual,
                    "PCG + IC(0)".to_string(),
                )
            } else {
                let bj = BlockJacobi3Preconditioner::build(&k);
                let stats = pcg_solve(&k, &rhs, &mut u, &bj, cfg)?;
                (
                    stats.iterations,
                    stats.relative_residual,
                    "PCG + Block-Jacobi(3x3) fallback".to_string(),
                )
            }
        }
        LinearSolverChoice::PcgBlockJacobi => {
            let cfg = PcgConfig {
                tol: problem.pcg_tol,
                max_iters: problem.pcg_max_iters,
            };
            let bj = BlockJacobi3Preconditioner::build(&k);
            let stats = pcg_solve(&k, &rhs, &mut u, &bj, cfg)?;
            (
                stats.iterations,
                stats.relative_residual,
                "PCG + Block-Jacobi(3x3)".to_string(),
            )
        }
        LinearSolverChoice::PcgAmg => {
            let cfg = PcgConfig {
                tol: problem.pcg_tol,
                max_iters: problem.pcg_max_iters,
            };
            let amg = AmgPreconditioner::build(&k, 3);
            let n_lvls = amg.num_levels();
            let stats = pcg_solve(&k, &rhs, &mut u, &amg, cfg)?;
            (
                stats.iterations,
                stats.relative_residual,
                format!("PCG + AMG({n_lvls}-level Block-GS)"),
            )
        }
        LinearSolverChoice::Auto => unreachable!(),
    };
    let solve_time_ms = t_solve.elapsed().as_secs_f64() * 1e3;

    // Post-process displacements, reactions, compliance, and stresses
    let mut displacements = Vec::with_capacity(n_nodes);
    let mut max_disp = 0.0;
    let mut max_disp_node = 0usize;
    for i in 0..n_nodes {
        let d = Vec3::new(u[3 * i], u[3 * i + 1], u[3 * i + 2]);
        let mag = d.norm();
        if mag > max_disp {
            max_disp = mag;
            max_disp_node = i;
        }
        displacements.push(d);
    }

    // Equilibrium & reaction forces R = K_orig * u - F_orig at fixed DOFs
    let ku = k_orig.mul_vec(&u);
    let mut applied_sum = Vec3::ZERO;
    let mut reaction_sum = Vec3::ZERO;
    let mut compliance = 0.0;
    for i in 0..n_nodes {
        applied_sum.x += f_orig[3 * i];
        applied_sum.y += f_orig[3 * i + 1];
        applied_sum.z += f_orig[3 * i + 2];
        for axis in 0..3 {
            let dof = 3 * i + axis;
            compliance += u[dof] * f_orig[dof];
            if fixed_map[dof].is_some() {
                let r = ku[dof] - f_orig[dof];
                match axis {
                    0 => reaction_sum.x += r,
                    1 => reaction_sum.y += r,
                    _ => reaction_sum.z += r,
                }
            }
        }
    }

    // Stress recovery with volume-weighted nodal averaging
    let d_mat = problem.material.elasticity_matrix_voigt();
    let n_elem = mesh.num_elements();
    let mut elem_stresses = Vec::with_capacity(n_elem);
    let mut elem_vm = Vec::with_capacity(n_elem);
    let mut nodal_acc = vec![[0.0; 6]; n_nodes];
    let mut nodal_wt = vec![0.0; n_nodes];

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let scale = problem
            .element_stiffness_scale
            .as_ref()
            .map(|s| s[ei])
            .unwrap_or(1.0);
        let (center_s, node_s_list, vol) = element_stress_recovery(
            elem,
            &mesh.nodes,
            &problem.material,
            &d_mat,
            &u,
            nodal_dt.as_deref(),
            problem.incompatible_modes,
        )?;
        let scaled_center = StressTensor::from_voigt(center_s.voigt.map(|v| v * scale));
        elem_vm.push(scaled_center.von_mises());
        elem_stresses.push(scaled_center);

        let w = vol.max(1e-24);
        for (&ni, ns) in elem.nodes().iter().zip(node_s_list.iter()) {
            for (acc, &sv) in nodal_acc[ni].iter_mut().zip(ns.voigt.iter()) {
                *acc += sv * scale * w;
            }
            nodal_wt[ni] += w;
        }
    }

    let mut nodal_stresses = Vec::with_capacity(n_nodes);
    let mut nodal_vm = Vec::with_capacity(n_nodes);
    let mut max_vm = 0.0;
    let mut max_vm_node = 0usize;
    let mut max_p1 = f64::NEG_INFINITY;
    let mut min_p3 = f64::INFINITY;

    for i in 0..n_nodes {
        let inv_w = if nodal_wt[i] > 1e-30 {
            1.0 / nodal_wt[i]
        } else {
            0.0
        };
        let v = nodal_acc[i].map(|x| x * inv_w);
        let st = StressTensor::from_voigt(v);
        let vm = st.von_mises();
        let [p1, _, p3] = st.principal_stresses();
        if vm > max_vm {
            max_vm = vm;
            max_vm_node = i;
        }
        max_p1 = max_p1.max(p1);
        min_p3 = min_p3.min(p3);
        nodal_stresses.push(st);
        nodal_vm.push(vm);
    }

    let yield_s = problem.material.yield_strength;
    let min_safety_factor = if max_vm > 1e-6 {
        yield_s / max_vm
    } else {
        999.0
    };
    let yield_ratio = max_vm / yield_s;

    let effective_mass = if let Some(scales) = &problem.element_stiffness_scale {
        let avg_scale = scales.iter().sum::<f64>() / scales.len().max(1) as f64;
        total_volume * problem.material.density * avg_scale
    } else {
        total_volume * problem.material.density
    };

    Ok(StaticResult {
        displacements,
        raw_u: u,
        nodal_stresses,
        nodal_von_mises: nodal_vm,
        element_stresses: elem_stresses,
        element_von_mises: elem_vm,
        max_displacement: max_disp,
        max_displacement_node: max_disp_node,
        max_von_mises: max_vm,
        max_von_mises_node: max_vm_node,
        max_von_mises_pos: mesh.nodes[max_vm_node],
        max_principal_stress: max_p1,
        min_principal_stress: min_p3,
        min_safety_factor,
        yield_ratio,
        compliance,
        total_volume,
        total_mass_kg: effective_mass,
        applied_force_sum: applied_sum,
        reaction_force_sum: reaction_sum,
        assembly_time_ms,
        solve_time_ms,
        iterations,
        relative_residual,
        solver_name,
    })
}
