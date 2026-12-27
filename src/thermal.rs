use std::time::Instant;

use crate::amg::AmgPreconditioner;
use crate::element::element_thermal_matrices;
use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::Vec3;
use crate::mesh::VolumeMesh;
use crate::parallel::parallel_range_map;
use crate::sparse::{
    CsrMatrix, Ic0Preconditioner, JacobiPreconditioner, PcgConfig, SkylineLdlt, TripletBuilder,
    pcg_solve,
};
use crate::structural::{StaticProblem, StaticResult, StructuralLoad, solve_static};

/// Thermal boundary conditions and loads.
#[derive(Debug, Clone)]
pub enum ThermalBC {
    /// Fixed Dirichlet temperature [deg C] on listed nodes.
    FixedTemp { nodes: Vec<usize>, temp_c: f64 },
    /// Prescribed inward surface heat flux q'' [W/m^2] on listed faces.
    HeatFlux {
        face_indices: Vec<usize>,
        flux_w_m2: f64,
    },
    /// Total thermal power [W] distributed uniformly over listed surface faces.
    TotalPower {
        face_indices: Vec<usize>,
        power_w: f64,
    },
    /// Convective heat transfer (Robin BC): q = h * (T_ambient - T) on listed faces.
    Convection {
        face_indices: Vec<usize>,
        h_w_m2k: f64,
        ambient_c: f64,
    },
    /// Uniform internal volumetric heat generation [W/m^3].
    VolumetricHeatGen { watts_per_m3: f64 },
}

#[derive(Debug, Clone)]
pub struct ThermalProblem {
    pub material: Material,
    pub bcs: Vec<ThermalBC>,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
}

impl ThermalProblem {
    pub fn new(material: Material) -> Self {
        Self {
            material,
            bcs: Vec::new(),
            pcg_tol: 1e-9,
            pcg_max_iters: 8000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ThermalResult {
    pub temperatures_c: Vec<f64>,
    pub min_temp_c: f64,
    pub max_temp_c: f64,
    pub avg_temp_c: f64,
    pub max_temp_node: usize,
    pub max_temp_pos: Vec3,
    pub total_heat_in_w: f64,
    pub total_heat_convected_w: f64,
    pub assembly_time_ms: f64,
    pub solve_time_ms: f64,
    pub iterations: usize,
    pub relative_residual: f64,
}

#[derive(Debug, Clone)]
pub struct TransientStepSummary {
    pub time_s: f64,
    pub min_temp_c: f64,
    pub max_temp_c: f64,
    pub avg_temp_c: f64,
}

#[derive(Debug, Clone)]
pub struct TransientThermalResult {
    pub final_result: ThermalResult,
    pub history: Vec<TransientStepSummary>,
}

struct AssembledThermal {
    k: CsrMatrix,
    c: CsrMatrix,
    rhs: Vec<f64>,
    fixed_pairs: Vec<(usize, f64)>,
    has_convection: bool,
    total_heat_in: f64,
}

struct ThermalSolveMeta {
    total_heat_in: f64,
    assembly_time_ms: f64,
    solve_time_ms: f64,
    iterations: usize,
    relative_residual: f64,
}

/// Assemble global thermal conductivity K_th (with convection Robin terms), capacitance C_th, and load vector Q.
fn assemble_thermal_system(
    mesh: &VolumeMesh,
    problem: &ThermalProblem,
) -> Result<AssembledThermal> {
    mesh.validate_materials(&problem.material)?;
    let n = mesh.num_nodes();
    let n_elem = mesh.num_elements();
    if n == 0 || n_elem == 0 {
        return Err(VoigtError::Mesh("Cannot solve thermal on empty mesh".into()));
    }

    type ThChunk = Result<(Vec<(usize, usize, f64)>, Vec<(usize, usize, f64)>, Vec<f64>)>;
    let chunks: Vec<ThChunk> = parallel_range_map(n_elem, 128, |lo, hi| {
        let mut kt = Vec::with_capacity((hi - lo) * 64);
        let mut ct = Vec::with_capacity((hi - lo) * 64);
        let mut vol_per_elem = Vec::with_capacity(hi - lo);
        for ei in lo..hi {
            let elem = &mesh.elements[ei];
            let mat_e = mesh.material_for_element(ei, &problem.material);
            let k_cond = mat_e.thermal_conductivity;
            let rho_cp = mat_e.density * mat_e.specific_heat;
            let (ke, ce, vol) = element_thermal_matrices(elem, &mesh.nodes, k_cond, rho_cp)?;
            vol_per_elem.push(vol);
            let en = elem.nodes();
            let m = en.len();
            for (a, &na) in en.iter().enumerate() {
                for (b, &nb) in en.iter().enumerate() {
                    let kv = ke[a * m + b];
                    if kv != 0.0 {
                        kt.push((na, nb, kv));
                    }
                    let cv = ce[a * m + b];
                    if cv != 0.0 {
                        ct.push((na, nb, cv));
                    }
                }
            }
        }
        Ok((kt, ct, vol_per_elem))
    });

    let mut k_builder = TripletBuilder::with_capacity(n, n, n_elem * 64);
    let mut c_builder = TripletBuilder::with_capacity(n, n, n_elem * 64);
    let mut elem_vols = Vec::with_capacity(n_elem);
    for ch in chunks {
        let (kt, ct, vs) = ch?;
        k_builder.extend_from(kt);
        c_builder.extend_from(ct);
        elem_vols.extend(vs);
    }

    let mut rhs = vec![0.0; n];
    let mut fixed_map: Vec<Option<f64>> = vec![None; n];
    let mut has_convection = false;
    let mut total_heat_in = 0.0;

    for bc in &problem.bcs {
        match bc {
            ThermalBC::FixedTemp { nodes, temp_c } => {
                if !temp_c.is_finite() {
                    return Err(VoigtError::InvalidInput("Non-finite fixed temperature".into()));
                }
                for &ni in nodes {
                    if ni >= n {
                        return Err(VoigtError::InvalidInput(format!(
                            "FixedTemp node {ni} out of range"
                        )));
                    }
                    fixed_map[ni] = Some(*temp_c);
                }
            }
            ThermalBC::HeatFlux {
                face_indices,
                flux_w_m2,
            } => {
                if !flux_w_m2.is_finite() {
                    return Err(VoigtError::InvalidInput("Non-finite heat flux".into()));
                }
                for &fi in face_indices {
                    let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                        VoigtError::InvalidInput(format!("Thermal face {fi} out of range"))
                    })?;
                    let q_face = *flux_w_m2 * face.area;
                    total_heat_in += q_face;
                    let w = q_face / face.nodes.len() as f64;
                    for &ni in &face.nodes {
                        rhs[ni] += w;
                    }
                }
            }
            ThermalBC::TotalPower {
                face_indices,
                power_w,
            } => {
                if !power_w.is_finite() {
                    return Err(VoigtError::InvalidInput("Non-finite thermal power".into()));
                }
                let area_sum: f64 = face_indices
                    .iter()
                    .filter_map(|&fi| mesh.surface_faces.get(fi))
                    .map(|f| f.area)
                    .sum();
                if area_sum <= 1e-20 {
                    return Err(VoigtError::InvalidInput(
                        "TotalPower applied to zero-area face selection".into(),
                    ));
                }
                let flux = *power_w / area_sum;
                total_heat_in += *power_w;
                for &fi in face_indices {
                    let face = &mesh.surface_faces[fi];
                    let w = flux * face.area / face.nodes.len() as f64;
                    for &ni in &face.nodes {
                        rhs[ni] += w;
                    }
                }
            }
            ThermalBC::Convection {
                face_indices,
                h_w_m2k,
                ambient_c,
            } => {
                if !h_w_m2k.is_finite() || *h_w_m2k < 0.0 || !ambient_c.is_finite() {
                    return Err(VoigtError::InvalidInput(format!(
                        "Invalid convection parameters h={h_w_m2k}, ambient={ambient_c}"
                    )));
                }
                if *h_w_m2k > 0.0 && !face_indices.is_empty() {
                    has_convection = true;
                }
                for &fi in face_indices {
                    let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                        VoigtError::InvalidInput(format!("Convection face {fi} out of range"))
                    })?;
                    let a = face.area;
                    let h = *h_w_m2k;
                    let fnodes = &face.nodes;
                    if fnodes.len() == 3 {
                        // Exact consistent linear triangle surface integral: h*A/12 * (1 + delta_ij)
                        for (i, &ni) in fnodes.iter().enumerate() {
                            rhs[ni] += h * a * ambient_c / 3.0;
                            for (j, &nj) in fnodes.iter().enumerate() {
                                let factor = if i == j { 2.0 } else { 1.0 };
                                k_builder.add(ni, nj, h * a * factor / 12.0);
                            }
                        }
                    } else if fnodes.len() == 4 {
                        // Exact consistent bilinear quad surface integral: h*A/36 * [4,2,1,2]
                        let qmat = [
                            [4.0, 2.0, 1.0, 2.0],
                            [2.0, 4.0, 2.0, 1.0],
                            [1.0, 2.0, 4.0, 2.0],
                            [2.0, 1.0, 2.0, 4.0],
                        ];
                        for (i, &ni) in fnodes.iter().enumerate() {
                            rhs[ni] += h * a * ambient_c * 0.25;
                            for (j, &nj) in fnodes.iter().enumerate() {
                                k_builder.add(ni, nj, h * a * qmat[i][j] / 36.0);
                            }
                        }
                    }
                }
            }
            ThermalBC::VolumetricHeatGen { watts_per_m3 } => {
                if !watts_per_m3.is_finite() {
                    return Err(VoigtError::InvalidInput("Non-finite volumetric heat".into()));
                }
                for (ei, elem) in mesh.elements.iter().enumerate() {
                    let q_elem = *watts_per_m3 * elem_vols[ei];
                    total_heat_in += q_elem;
                    let en = elem.nodes();
                    let w = q_elem / en.len() as f64;
                    for &ni in en {
                        rhs[ni] += w;
                    }
                }
            }
        }
    }

    let mut fixed_pairs = Vec::new();
    for (i, val) in fixed_map.into_iter().enumerate() {
        if let Some(t) = val {
            fixed_pairs.push((i, t));
        }
    }

    Ok(AssembledThermal {
        k: k_builder.build_csr(),
        c: c_builder.build_csr(),
        rhs,
        fixed_pairs,
        has_convection,
        total_heat_in,
    })
}

fn solve_scalar_spd(
    a: &CsrMatrix,
    rhs: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iters: usize,
) -> Result<(usize, f64)> {
    let n = a.nrows;
    if n <= 1600 {
        let factor = SkylineLdlt::factorize(a)?;
        let sol = factor.solve(rhs);
        x.copy_from_slice(&sol);
        return Ok((1, 0.0));
    }
    let cfg = PcgConfig { tol, max_iters };
    if n > 6000 {
        let amg = AmgPreconditioner::build(a, 1);
        let st = pcg_solve(a, rhs, x, &amg, cfg)?;
        return Ok((st.iterations, st.relative_residual));
    }
    if let Some(ic0) = Ic0Preconditioner::build(a) {
        let st = pcg_solve(a, rhs, x, &ic0, cfg)?;
        Ok((st.iterations, st.relative_residual))
    } else {
        let jac = JacobiPreconditioner::build(a);
        let st = pcg_solve(a, rhs, x, &jac, cfg)?;
        Ok((st.iterations, st.relative_residual))
    }
}

fn build_thermal_result(
    mesh: &VolumeMesh,
    problem: &ThermalProblem,
    temps: Vec<f64>,
    meta: ThermalSolveMeta,
) -> ThermalResult {
    let mut min_t = f64::INFINITY;
    let mut max_t = f64::NEG_INFINITY;
    let mut max_node = 0usize;
    let mut sum_t = 0.0;
    for (i, &t) in temps.iter().enumerate() {
        if t < min_t {
            min_t = t;
        }
        if t > max_t {
            max_t = t;
            max_node = i;
        }
        sum_t += t;
    }
    let avg_t = sum_t / temps.len().max(1) as f64;

    // Compute total heat convected out over all convection faces for energy balance audit
    let mut q_conv = 0.0;
    for bc in &problem.bcs {
        if let ThermalBC::Convection {
            face_indices,
            h_w_m2k,
            ambient_c,
        } = bc
        {
            for &fi in face_indices {
                if let Some(face) = mesh.surface_faces.get(fi) {
                    let t_face: f64 = face.nodes.iter().map(|&ni| temps[ni]).sum::<f64>()
                        / face.nodes.len() as f64;
                    q_conv += h_w_m2k * face.area * (t_face - ambient_c);
                }
            }
        }
    }

    ThermalResult {
        temperatures_c: temps,
        min_temp_c: min_t,
        max_temp_c: max_t,
        avg_temp_c: avg_t,
        max_temp_node: max_node,
        max_temp_pos: mesh.nodes[max_node],
        total_heat_in_w: meta.total_heat_in,
        total_heat_convected_w: q_conv,
        assembly_time_ms: meta.assembly_time_ms,
        solve_time_ms: meta.solve_time_ms,
        iterations: meta.iterations,
        relative_residual: meta.relative_residual,
    }
}

/// Solve 3D steady-state heat conduction with Dirichlet, flux, power, convection, and heat generation BCs.
pub fn solve_thermal_steady(
    mesh: &VolumeMesh,
    problem: &ThermalProblem,
) -> Result<ThermalResult> {
    let t0 = Instant::now();
    let AssembledThermal {
        mut k,
        c: _c,
        mut rhs,
        fixed_pairs,
        has_convection: has_conv,
        total_heat_in,
    } = assemble_thermal_system(mesh, problem)?;
    if fixed_pairs.is_empty() && !has_conv {
        return Err(VoigtError::SingularMatrix(
            "Steady-state thermal problem has neither FixedTemp nor Convection boundary conditions"
                .into(),
        ));
    }
    if !has_conv {
        let fixed_dofs: Vec<usize> = fixed_pairs.iter().map(|&(d, _)| d).collect();
        k.check_constraint_sufficiency(1, &fixed_dofs)?;
    }
    k.apply_dirichlet(&mut rhs, &fixed_pairs);
    let assembly_time_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let mut temps = vec![0.0; mesh.num_nodes()];
    for &(dof, val) in &fixed_pairs {
        temps[dof] = val;
    }
    let (iters, rel_res) = solve_scalar_spd(
        &k,
        &rhs,
        &mut temps,
        problem.pcg_tol,
        problem.pcg_max_iters,
    )?;
    let solve_time_ms = t1.elapsed().as_secs_f64() * 1e3;

    Ok(build_thermal_result(
        mesh,
        problem,
        temps,
        ThermalSolveMeta {
            total_heat_in,
            assembly_time_ms,
            solve_time_ms,
            iterations: iters,
            relative_residual: rel_res,
        },
    ))
}

/// Solve 3D transient heat conduction using unconditionally stable theta-method
/// (`theta = 1.0` Backward Euler, `theta = 0.5` Crank-Nicolson).
pub fn solve_thermal_transient(
    mesh: &VolumeMesh,
    problem: &ThermalProblem,
    initial_temp_c: f64,
    dt_s: f64,
    num_steps: usize,
    theta: f64,
) -> Result<TransientThermalResult> {
    if !(dt_s.is_finite() && dt_s > 0.0) || num_steps == 0 {
        return Err(VoigtError::InvalidInput(
            "Transient thermal requires dt_s > 0 and num_steps >= 1".into(),
        ));
    }
    let theta = theta.clamp(0.5, 1.0);
    let t0 = Instant::now();
    let AssembledThermal {
        k,
        c,
        rhs: q_rhs,
        fixed_pairs,
        has_convection: _has_conv,
        total_heat_in,
    } = assemble_thermal_system(mesh, problem)?;

    // Effective LHS: A = (1/dt) * C + theta * K
    let mut a_eff = c.add_scaled(1.0 / dt_s, &k, theta);
    // RHS matrix: B = (1/dt) * C - (1 - theta) * K
    let b_mat = c.add_scaled(1.0 / dt_s, &k, -(1.0 - theta));
    let mut dummy_rhs = vec![0.0; mesh.num_nodes()];
    a_eff.apply_dirichlet(&mut dummy_rhs, &fixed_pairs);
    let assembly_time_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let mut temps = vec![initial_temp_c; mesh.num_nodes()];
    for &(dof, val) in &fixed_pairs {
        temps[dof] = val;
    }

    // Pre-factorize A_eff once if small, otherwise reuse IC(0)/AMG preconditioner across all time steps!
    let direct_factor = if mesh.num_nodes() <= 1600 {
        Some(SkylineLdlt::factorize(&a_eff)?)
    } else {
        None
    };
    let ic0_pre = if direct_factor.is_none() {
        Ic0Preconditioner::build(&a_eff)
    } else {
        None
    };
    let jac_pre = if direct_factor.is_none() && ic0_pre.is_none() {
        Some(JacobiPreconditioner::build(&a_eff))
    } else {
        None
    };

    let mut history = Vec::with_capacity(num_steps + 1);
    history.push(TransientStepSummary {
        time_s: 0.0,
        min_temp_c: initial_temp_c,
        max_temp_c: initial_temp_c,
        avg_temp_c: initial_temp_c,
    });

    let mut total_iters = 0usize;
    let mut last_res = 0.0;
    let mut b_t = vec![0.0; mesh.num_nodes()];
    let mut step_rhs = vec![0.0; mesh.num_nodes()];
    let mut a_orig_fixed_col_rhs = vec![0.0; mesh.num_nodes()];
    // Recompute exact Dirichlet RHS adjustment cleanly using fresh copy only on fixed nodes
    let a_raw = c.add_scaled(1.0 / dt_s, &k, theta);
    let mut is_fixed = vec![false; mesh.num_nodes()];
    let mut fixed_val = vec![0.0; mesh.num_nodes()];
    for &(dof, val) in &fixed_pairs {
        is_fixed[dof] = true;
        fixed_val[dof] = val;
    }
    let diag = a_eff.diagonal();
    for r in 0..a_raw.nrows {
        if is_fixed[r] {
            a_orig_fixed_col_rhs[r] = diag[r] * fixed_val[r];
        } else {
            let mut sub = 0.0;
            for idx in a_raw.row_ptr[r]..a_raw.row_ptr[r + 1] {
                let col = a_raw.col_idx[idx];
                if is_fixed[col] {
                    sub += a_raw.values[idx] * fixed_val[col];
                }
            }
            a_orig_fixed_col_rhs[r] = -sub;
        }
    }

    for step in 1..=num_steps {
        b_mat.spmv(&temps, &mut b_t);
        for i in 0..mesh.num_nodes() {
            if is_fixed[i] {
                step_rhs[i] = a_orig_fixed_col_rhs[i];
            } else {
                step_rhs[i] = b_t[i] + q_rhs[i] + a_orig_fixed_col_rhs[i];
            }
        }
        if let Some(ref fac) = direct_factor {
            temps = fac.solve(&step_rhs);
            total_iters += 1;
        } else if let Some(ref pre) = ic0_pre {
            let st = pcg_solve(
                &a_eff,
                &step_rhs,
                &mut temps,
                pre,
                PcgConfig {
                    tol: problem.pcg_tol,
                    max_iters: problem.pcg_max_iters,
                },
            )?;
            total_iters += st.iterations;
            last_res = st.relative_residual;
        } else if let Some(ref pre) = jac_pre {
            let st = pcg_solve(
                &a_eff,
                &step_rhs,
                &mut temps,
                pre,
                PcgConfig {
                    tol: problem.pcg_tol,
                    max_iters: problem.pcg_max_iters,
                },
            )?;
            total_iters += st.iterations;
            last_res = st.relative_residual;
        }

        let mut min_t = f64::INFINITY;
        let mut max_t = f64::NEG_INFINITY;
        let mut sum_t = 0.0;
        for &t in &temps {
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            sum_t += t;
        }
        history.push(TransientStepSummary {
            time_s: step as f64 * dt_s,
            min_temp_c: min_t,
            max_temp_c: max_t,
            avg_temp_c: sum_t / temps.len().max(1) as f64,
        });
    }
    let solve_time_ms = t1.elapsed().as_secs_f64() * 1e3;

    let final_result = build_thermal_result(
        mesh,
        problem,
        temps,
        ThermalSolveMeta {
            total_heat_in,
            assembly_time_ms,
            solve_time_ms,
            iterations: total_iters,
            relative_residual: last_res,
        },
    );
    Ok(TransientThermalResult {
        final_result,
        history,
    })
}

/// One-way coupled Thermo-Elastic simulation:
/// Solves steady-state heat transfer first, then feeds nodal temperature field into 3D structural FEA!
pub fn solve_thermo_elastic(
    mesh: &VolumeMesh,
    thermal_problem: &ThermalProblem,
    mut structural_problem: StaticProblem,
    ref_temp_c: f64,
) -> Result<(ThermalResult, StaticResult)> {
    let thermal_res = solve_thermal_steady(mesh, thermal_problem)?;
    structural_problem.loads.push(StructuralLoad::ThermalField {
        nodal_temp_c: thermal_res.temperatures_c.clone(),
        ref_temp_c,
    });
    let static_res = solve_static(mesh, &structural_problem)?;
    Ok((thermal_res, static_res))
}
