use crate::parallel::Timer;

use crate::amg::AmgPreconditioner;
use crate::element::{
    compute_max_scalar_gradient, element_electric_field_and_joule, element_scalar_volumetric_load,
    element_thermal_matrices, element_thermal_matrices_aniso,
};
use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::{GAUSS_2_PTS, Vec3};
use crate::mesh::{Element, VolumeMesh};
use crate::parallel::parallel_range_map;
use crate::sparse::{
    CsrMatrix, Ic0Preconditioner, JacobiPreconditioner, PcgConfig, SkylineLdlt, TripletBuilder,
    pcg_solve,
};
use crate::structural::{
    LoadcaseSpec, NodeConstraint, StaticProblem, StaticResult, StructuralLoad, solve_static,
    solve_static_loadcases,
};

/// Stefan-Boltzmann physical constant sigma [W / (m^2 * K^4)].
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
/// Celsius-to-Kelvin offset [K].
pub const KELVIN_OFFSET: f64 = 273.15;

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
    /// Nonlinear Stefan-Boltzmann thermal radiation BC:
    /// `q_rad = emissivity * sigma * (T_K^4 - T_amb_K^4)` solved via Newton-Raphson.
    Radiation {
        face_indices: Vec<usize>,
        emissivity: f64,
        ambient_c: f64,
    },
    /// Uniform internal volumetric heat generation [W/m^3].
    VolumetricHeatGen { watts_per_m3: f64 },
    /// Spatially varying per-element volumetric heat generation [W/m^3] (e.g. Joule heating).
    ElementVolumetricHeatGen { watts_per_m3_per_elem: Vec<f64> },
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
    /// Exact total heat conducted through the solid (sum of positive nodal thermal reactions K*T) [W].
    pub total_heat_conducted_w: f64,
    pub total_heat_convected_w: f64,
    pub total_heat_radiated_w: f64,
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
    has_radiation: bool,
    total_heat_in: f64,
}

struct ThermalSolveMeta {
    total_heat_in: f64,
    total_heat_conducted: f64,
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
        return Err(VoigtError::mesh("Cannot solve thermal on empty mesh"));
    }

    type ThChunk = Result<(Vec<(usize, usize, f64)>, Vec<(usize, usize, f64)>, Vec<f64>)>;
    let chunks: Vec<ThChunk> = parallel_range_map(n_elem, 128, |lo, hi| {
        let mut kt = Vec::with_capacity((hi - lo) * 64);
        let mut ct = Vec::with_capacity((hi - lo) * 64);
        let mut vol_per_elem = Vec::with_capacity(hi - lo);
        for ei in lo..hi {
            let elem = &mesh.elements[ei];
            let mat_e = mesh.material_for_element(ei, &problem.material);
            let k_tensor = mat_e.thermal_conductivity_tensor();
            let rho_cp = mat_e.density * mat_e.specific_heat;
            let (ke, ce, vol) = element_thermal_matrices_aniso(elem, &mesh.nodes, &k_tensor, rho_cp)?;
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
    for ch in chunks {
        let (kt, ct, _vs) = ch?;
        k_builder.extend_from(kt);
        c_builder.extend_from(ct);
    }

    let mut rhs = vec![0.0; n];
    let mut fixed_map: Vec<Option<f64>> = vec![None; n];
    let mut has_convection = false;
    let mut has_radiation = false;
    let mut total_heat_in = 0.0;

    for bc in &problem.bcs {
        match bc {
            ThermalBC::FixedTemp { nodes, temp_c } => {
                if !temp_c.is_finite() {
                    return Err(VoigtError::inv("Non-finite fixed temperature"));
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
                    return Err(VoigtError::inv("Non-finite heat flux"));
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
                    return Err(VoigtError::inv("Non-finite thermal power"));
                }
                let area_sum: f64 = face_indices
                    .iter()
                    .filter_map(|&fi| mesh.surface_faces.get(fi))
                    .map(|f| f.area)
                    .sum();
                if area_sum <= 1e-20 {
                    return Err(VoigtError::inv("TotalPower applied to zero-area face selection"));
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
            ThermalBC::Radiation {
                face_indices,
                emissivity,
                ambient_c,
            } => {
                if !emissivity.is_finite()
                    || *emissivity <= 0.0
                    || *emissivity > 1.0
                    || !ambient_c.is_finite()
                    || *ambient_c + KELVIN_OFFSET <= 0.0
                {
                    return Err(VoigtError::InvalidInput(format!(
                        "Invalid radiation parameters emissivity={emissivity} (must be in (0, 1]), ambient_c={ambient_c}"
                    )));
                }
                for &fi in face_indices {
                    if fi >= mesh.surface_faces.len() {
                        return Err(VoigtError::InvalidInput(format!(
                            "Radiation face {fi} out of range"
                        )));
                    }
                }
                if !face_indices.is_empty() {
                    has_radiation = true;
                }
            }
            ThermalBC::VolumetricHeatGen { watts_per_m3 } => {
                if !watts_per_m3.is_finite() {
                    return Err(VoigtError::inv("Non-finite volumetric heat"));
                }
                for (ei, elem) in mesh.elements.iter().enumerate() {
                    let (q_loc, vol) = element_scalar_volumetric_load(elem, &mesh.nodes, *watts_per_m3)?;
                    total_heat_in += *watts_per_m3 * vol;
                    for (&ni, &qv) in elem.nodes().iter().zip(q_loc.iter()) {
                        rhs[ni] += qv;
                    }
                    let _ = ei;
                }
            }
            ThermalBC::ElementVolumetricHeatGen {
                watts_per_m3_per_elem,
            } => {
                if watts_per_m3_per_elem.len() != mesh.num_elements() {
                    return Err(VoigtError::InvalidInput(format!(
                        "ElementVolumetricHeatGen length {} != num_elements {}",
                        watts_per_m3_per_elem.len(),
                        mesh.num_elements()
                    )));
                }
                for (elem, &q_e) in mesh.elements.iter().zip(watts_per_m3_per_elem.iter()) {
                    if !q_e.is_finite() {
                        return Err(VoigtError::inv("Non-finite element volumetric heat"));
                    }
                    if q_e == 0.0 {
                        continue;
                    }
                    let (q_loc, vol) = element_scalar_volumetric_load(elem, &mesh.nodes, q_e)?;
                    total_heat_in += q_e * vol;
                    for (&ni, &qv) in elem.nodes().iter().zip(q_loc.iter()) {
                        rhs[ni] += qv;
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
        has_radiation,
        total_heat_in,
    })
}

/// Assemble nonlinear Stefan-Boltzmann radiative outward nodal flux `r_rad(T)` [W],
/// exact symmetric positive-definite tangent Jacobian `K_rad(T)` [W/K], and total radiated heat [W]
/// via consistent surface Gauss quadrature across HEX8, TET4, and TET10 boundary faces.
fn assemble_radiation_residual_and_tangent(
    mesh: &VolumeMesh,
    bcs: &[ThermalBC],
    temps_c: &[f64],
) -> (Vec<f64>, CsrMatrix, f64) {
    let n = mesh.num_nodes();
    let mut r_rad = vec![0.0; n];
    let mut k_builder = TripletBuilder::with_capacity(n, n, 256);
    let mut total_q_rad = 0.0;

    for bc in bcs {
        let ThermalBC::Radiation {
            face_indices,
            emissivity,
            ambient_c,
        } = bc
        else {
            continue;
        };
        let eps_sig = emissivity * STEFAN_BOLTZMANN;
        let t_amb_k = (*ambient_c + KELVIN_OFFSET).max(1.0);
        let t_amb_k4 = t_amb_k.powi(4);

        for &fi in face_indices {
            let Some(face) = mesh.surface_faces.get(fi) else {
                continue;
            };
            if let &[n0, n1, n2, n3] = face.nodes.as_slice() {
                let fnodes = [n0, n1, n2, n3];
                let pts = crate::element::tet4_pts(&mesh.nodes, fnodes);
                let t_loc: [f64; 4] = std::array::from_fn(|i| temps_c[fnodes[i]]);
                const QUAD_CORNERS: [[f64; 2]; 4] =
                    [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
                for &xi in &GAUSS_2_PTS {
                    for &eta in &GAUSS_2_PTS {
                        let mut sf = [0.0; 4];
                        let mut dx_dxi = Vec3::ZERO;
                        let mut dx_deta = Vec3::ZERO;
                        let mut t_gp = 0.0;
                        for (a, &[si, ei]) in QUAD_CORNERS.iter().enumerate() {
                            let s = 0.25 * (1.0 + si * xi) * (1.0 + ei * eta);
                            sf[a] = s;
                            t_gp += s * t_loc[a];
                            dx_dxi += pts[a] * (0.25 * si * (1.0 + ei * eta));
                            dx_deta += pts[a] * (0.25 * (1.0 + si * xi) * ei);
                        }
                        let da = dx_dxi.cross(dx_deta).norm();
                        let tk = (t_gp + KELVIN_OFFSET).max(1.0);
                        let q_flux = eps_sig * (tk.powi(4) - t_amb_k4);
                        let dq_dt = 4.0 * eps_sig * tk.powi(3);
                        total_q_rad += q_flux * da;
                        for (a, &na) in fnodes.iter().enumerate() {
                            r_rad[na] += sf[a] * q_flux * da;
                            for (b, &nb) in fnodes.iter().enumerate() {
                                k_builder.add(na, nb, sf[a] * sf[b] * dq_dt * da);
                            }
                        }
                    }
                }
            } else if let &[c0, c1, c2] = face.nodes.as_slice() {
                let area = face.area;

                if let Element::Tet10(en) = mesh.elements[face.element_idx] {
                    if let Some(n6) = crate::element::tet10_face_nodes(en, [c0, c1, c2]) {
                        const TRI_4: [([f64; 3], f64); 4] = [
                            ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], -27.0 / 48.0),
                            ([0.6, 0.2, 0.2], 25.0 / 48.0),
                            ([0.2, 0.6, 0.2], 25.0 / 48.0),
                            ([0.2, 0.2, 0.6], 25.0 / 48.0),
                        ];
                        for ([l0, l1, l2], w) in TRI_4 {
                            let sf6 = [
                                l0 * (2.0 * l0 - 1.0),
                                l1 * (2.0 * l1 - 1.0),
                                l2 * (2.0 * l2 - 1.0),
                                4.0 * l0 * l1,
                                4.0 * l1 * l2,
                                4.0 * l2 * l0,
                            ];
                            let mut t_gp = 0.0;
                            for (&ni, &s) in n6.iter().zip(sf6.iter()) {
                                t_gp += s * temps_c[ni];
                            }
                            let da = area * w;
                            let tk = (t_gp + KELVIN_OFFSET).max(1.0);
                            let q_flux = eps_sig * (tk.powi(4) - t_amb_k4);
                            let dq_dt = 4.0 * eps_sig * tk.powi(3);
                            total_q_rad += q_flux * da;
                            for (a, &na) in n6.iter().enumerate() {
                                r_rad[na] += sf6[a] * q_flux * da;
                                for (b, &nb) in n6.iter().enumerate() {
                                    k_builder.add(na, nb, sf6[a] * sf6[b] * dq_dt * da);
                                }
                            }
                        }
                        continue;
                    }
                }

                // 3-node linear triangle: 3-point degree-2 quadrature
                const TRI_3: [[f64; 3]; 3] = [
                    [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
                    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
                    [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
                ];
                let tri = [c0, c1, c2];
                for [l0, l1, l2] in TRI_3 {
                    let sf = [l0, l1, l2];
                    let t_gp = l0 * temps_c[c0] + l1 * temps_c[c1] + l2 * temps_c[c2];
                    let da = area / 3.0;
                    let tk = (t_gp + KELVIN_OFFSET).max(1.0);
                    let q_flux = eps_sig * (tk.powi(4) - t_amb_k4);
                    let dq_dt = 4.0 * eps_sig * tk.powi(3);
                    total_q_rad += q_flux * da;
                    for (a, &na) in tri.iter().enumerate() {
                        r_rad[na] += sf[a] * q_flux * da;
                        for (b, &nb) in tri.iter().enumerate() {
                            k_builder.add(na, nb, sf[a] * sf[b] * dq_dt * da);
                        }
                    }
                }
            }
        }
    }

    (r_rad, k_builder.build_csr(), total_q_rad)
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

    let (_, _, q_rad) = assemble_radiation_residual_and_tangent(mesh, &problem.bcs, &temps);

    ThermalResult {
        temperatures_c: temps,
        min_temp_c: min_t,
        max_temp_c: max_t,
        avg_temp_c: avg_t,
        max_temp_node: max_node,
        max_temp_pos: mesh.nodes[max_node],
        total_heat_in_w: meta.total_heat_in,
        total_heat_conducted_w: meta.total_heat_conducted,
        total_heat_convected_w: q_conv,
        total_heat_radiated_w: q_rad,
        assembly_time_ms: meta.assembly_time_ms,
        solve_time_ms: meta.solve_time_ms,
        iterations: meta.iterations,
        relative_residual: meta.relative_residual,
    }
}

/// Solve 3D steady-state heat conduction with Dirichlet, flux, power, convection,
/// nonlinear Stefan-Boltzmann radiation (Newton-Raphson), and heat generation BCs.
pub fn solve_thermal_steady(
    mesh: &VolumeMesh,
    problem: &ThermalProblem,
) -> Result<ThermalResult> {
    let t0 = Timer::now();
    let AssembledThermal {
        mut k,
        c: _c,
        mut rhs,
        fixed_pairs,
        has_convection: has_conv,
        has_radiation: has_rad,
        total_heat_in,
    } = assemble_thermal_system(mesh, problem)?;
    if fixed_pairs.is_empty() && !has_conv && !has_rad {
        return Err(VoigtError::SingularMatrix(
            "Steady-state thermal problem has neither FixedTemp, Convection, nor Radiation boundary conditions"
                .into(),
        ));
    }
    if !has_conv && !has_rad {
        let fixed_dofs: Vec<usize> = fixed_pairs.iter().map(|&(d, _)| d).collect();
        k.check_constraint_sufficiency(1, &fixed_dofs)?;
    }

    if !has_rad {
        let k_orig = k.clone();
        k.apply_dirichlet(&mut rhs, &fixed_pairs);
        let assembly_time_ms = t0.elapsed_ms();

        let t1 = Timer::now();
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
        let solve_time_ms = t1.elapsed_ms();
        let q_nodal = k_orig.mul_vec(&temps);
        let total_heat_conducted: f64 = q_nodal.iter().copied().filter(|&v| v > 0.0).sum();

        return Ok(build_thermal_result(
            mesh,
            problem,
            temps,
            ThermalSolveMeta {
                total_heat_in,
                total_heat_conducted,
                assembly_time_ms,
                solve_time_ms,
                iterations: iters,
                relative_residual: rel_res,
            },
        ));
    }

    // Nonlinear Stefan-Boltzmann Newton-Raphson solver:
    //   Residual: R(T) = f_ext - K_lin * T - r_rad(T) = 0
    //   Tangent:  (K_lin + K_rad(T)) * dT = R(T), where K_rad = 4*eps*sigma*T_K^3 (SPD!)
    let assembly_time_ms = t0.elapsed_ms();
    let t1 = Timer::now();
    let n = mesh.num_nodes();
    let mut is_fixed = vec![false; n];
    let mut zero_fixed = Vec::with_capacity(fixed_pairs.len());
    for &(dof, _) in &fixed_pairs {
        is_fixed[dof] = true;
        zero_fixed.push((dof, 0.0));
    }

    // Reasonable positive-Kelvin initial guess from radiation/convection ambient or fixed temperatures
    let mut amb_sum = 0.0;
    let mut amb_cnt = 0usize;
    for bc in &problem.bcs {
        match bc {
            ThermalBC::Radiation { ambient_c, .. } | ThermalBC::Convection { ambient_c, .. } => {
                amb_sum += *ambient_c;
                amb_cnt += 1;
            }
            ThermalBC::FixedTemp { temp_c, .. } => {
                amb_sum += *temp_c;
                amb_cnt += 1;
            }
            _ => {}
        }
    }
    let init_t = if amb_cnt > 0 {
        (amb_sum / amb_cnt as f64).max(-200.0)
    } else {
        25.0
    };
    let mut temps = vec![init_t; n];
    for &(dof, val) in &fixed_pairs {
        temps[dof] = val;
    }

    let f_norm_ref = rhs
        .iter()
        .enumerate()
        .filter(|&(i, _)| !is_fixed[i])
        .map(|(_, &v)| v * v)
        .sum::<f64>()
        .sqrt()
        .max(1e-12);

    let mut total_iters = 0usize;
    let mut rel_res = 1.0;

    for _nr in 0..35 {
        let kt_t = k.mul_vec(&temps);
        let (r_rad, k_rad, _) = assemble_radiation_residual_and_tangent(mesh, &problem.bcs, &temps);
        let mut res = vec![0.0; n];
        let mut r_sq = 0.0;
        let mut int_sq = 0.0;
        for ((((res_i, &fix), &kt), &rr), &rh) in res
            .iter_mut()
            .zip(is_fixed.iter())
            .zip(kt_t.iter())
            .zip(r_rad.iter())
            .zip(rhs.iter())
        {
            if !fix {
                let int_i = kt + rr;
                let ri = rh - int_i;
                *res_i = ri;
                r_sq += ri * ri;
                int_sq += int_i * int_i;
            }
        }
        let denom = f_norm_ref.max(int_sq.sqrt()).max(1e-12);
        rel_res = r_sq.sqrt() / denom;
        if rel_res <= 1e-9 {
            break;
        }

        let mut k_tan = k.add_scaled(1.0, &k_rad, 1.0);
        k_tan.apply_dirichlet(&mut res, &zero_fixed);
        let mut dt = vec![0.0; n];
        let (lin_iters, _) = solve_scalar_spd(
            &k_tan,
            &res,
            &mut dt,
            problem.pcg_tol,
            problem.pcg_max_iters,
        )?;
        total_iters += lin_iters;

        // Damped step ensuring every node stays physically above absolute zero (> -270 C)
        let mut alpha = 1.0_f64;
        for ((&fix, &ti), &d) in is_fixed.iter().zip(temps.iter()).zip(dt.iter()) {
            if !fix && ti + alpha * d < -270.0 {
                let safe = ((-270.0 - ti) / d).clamp(0.05, 1.0);
                alpha = alpha.min(safe * 0.5);
            }
        }
        let mut max_step = 0.0_f64;
        for ((ti, &fix), &d) in temps.iter_mut().zip(is_fixed.iter()).zip(dt.iter()) {
            if !fix {
                let step = alpha * d;
                *ti += step;
                max_step = max_step.max(step.abs());
            }
        }
        if max_step < 1e-10 {
            break;
        }
    }
    let solve_time_ms = t1.elapsed_ms();

    let q_nodal = k.mul_vec(&temps);
    let total_heat_conducted: f64 = q_nodal.iter().copied().filter(|&v| v > 0.0).sum();
    Ok(build_thermal_result(
        mesh,
        problem,
        temps,
        ThermalSolveMeta {
            total_heat_in,
            total_heat_conducted,
            assembly_time_ms,
            solve_time_ms,
            iterations: total_iters,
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
    let (res, _) = solve_thermal_transient_inner(mesh, problem, initial_temp_c, dt_s, num_steps, theta, false)?;
    Ok(res)
}

#[inline(never)]
fn solve_thermal_transient_inner(
    mesh: &VolumeMesh,
    problem: &ThermalProblem,
    initial_temp_c: f64,
    dt_s: f64,
    num_steps: usize,
    theta: f64,
    capture_snapshots: bool,
) -> Result<(TransientThermalResult, Vec<Vec<f64>>)> {
    if !(dt_s.is_finite() && dt_s > 0.0) || num_steps == 0 {
        return Err(VoigtError::inv("Transient thermal requires dt_s > 0 and num_steps >= 1"));
    }
    let theta = theta.clamp(0.5, 1.0);
    let t0 = Timer::now();
    let AssembledThermal {
        k,
        c,
        rhs: q_rhs,
        fixed_pairs,
        has_convection: _has_conv,
        has_radiation: _has_rad,
        total_heat_in,
    } = assemble_thermal_system(mesh, problem)?;

    // Effective LHS: A = (1/dt) * C + theta * K
    let mut a_eff = c.add_scaled(1.0 / dt_s, &k, theta);
    // RHS matrix: B = (1/dt) * C - (1 - theta) * K
    let b_mat = c.add_scaled(1.0 / dt_s, &k, -(1.0 - theta));
    let mut dummy_rhs = vec![0.0; mesh.num_nodes()];
    a_eff.apply_dirichlet(&mut dummy_rhs, &fixed_pairs);
    let assembly_time_ms = t0.elapsed_ms();

    let t1 = Timer::now();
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
    let mut snapshots = if capture_snapshots {
        Vec::with_capacity(num_steps)
    } else {
        Vec::new()
    };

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
    for ((((slot, &fix), &fv), &dg), w) in a_orig_fixed_col_rhs
        .iter_mut()
        .zip(is_fixed.iter())
        .zip(fixed_val.iter())
        .zip(diag.iter())
        .zip(a_raw.row_ptr.windows(2))
    {
        if fix {
            *slot = dg * fv;
        } else {
            let mut sub = 0.0;
            for (&col, &val) in a_raw.col_idx[w[0]..w[1]]
                .iter()
                .zip(a_raw.values[w[0]..w[1]].iter())
            {
                if is_fixed[col] {
                    sub += val * fixed_val[col];
                }
            }
            *slot = -sub;
        }
    }

    for step in 1..=num_steps {
        b_mat.spmv(&temps, &mut b_t);
        for ((((dst, &fix), &bt), &qr), &adj) in step_rhs
            .iter_mut()
            .zip(is_fixed.iter())
            .zip(b_t.iter())
            .zip(q_rhs.iter())
            .zip(a_orig_fixed_col_rhs.iter())
        {
            *dst = if fix { adj } else { bt + qr + adj };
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
        if capture_snapshots {
            snapshots.push(temps.clone());
        }
    }
    let solve_time_ms = t1.elapsed_ms();
    let q_nodal = k.mul_vec(&temps);
    let total_heat_conducted: f64 = q_nodal.iter().copied().filter(|&v| v > 0.0).sum();

    let final_result = build_thermal_result(
        mesh,
        problem,
        temps,
        ThermalSolveMeta {
            total_heat_in,
            total_heat_conducted,
            assembly_time_ms,
            solve_time_ms,
            iterations: total_iters,
            relative_residual: last_res,
        },
    );
    Ok((
        TransientThermalResult {
            final_result,
            history,
        },
        snapshots,
    ))
}

/// Per-time-step summary of a 3D Transient Thermal Shock coupled simulation.
#[derive(Debug, Clone)]
pub struct ThermalShockStep {
    pub time_s: f64,
    pub min_temp_c: f64,
    pub max_temp_c: f64,
    pub max_temp_grad_c_per_mm: f64,
    pub max_von_mises_pa: f64,
    pub max_principal_pa: f64,
    pub max_disp_m: f64,
}

/// Complete specification for 3D Transient Thermal Shock thermo-elastic coupling.
#[derive(Debug, Clone)]
pub struct ThermalShockProblem {
    pub thermal: ThermalProblem,
    pub structural: StaticProblem,
    pub initial_temp_c: f64,
    pub ref_temp_c: f64,
    pub duration_s: f64,
    pub num_steps: usize,
    /// Theta-method time integration parameter (`1.0` = L-stable Backward Euler default, `0.5` = Crank-Nicolson).
    pub theta: f64,
}

impl ThermalShockProblem {
    pub fn new(
        material: Material,
        initial_temp_c: f64,
        ref_temp_c: f64,
        duration_s: f64,
        num_steps: usize,
    ) -> Self {
        Self {
            thermal: ThermalProblem::new(material.clone()),
            structural: StaticProblem::new(material),
            initial_temp_c,
            ref_temp_c,
            duration_s,
            num_steps: num_steps.max(1),
            theta: 1.0,
        }
    }
}

/// Complete results of a 3D Transient Thermal Shock thermo-elastic analysis.
#[derive(Debug, Clone)]
pub struct ThermalShockResult {
    pub peak_thermal: ThermalResult,
    pub peak_static: StaticResult,
    pub final_thermal: ThermalResult,
    pub final_static: StaticResult,
    pub initial_temp_c: f64,
    pub ref_temp_c: f64,
    pub duration_s: f64,
    pub critical_time_s: f64,
    pub critical_step: usize,
    pub peak_von_mises_pa: f64,
    pub final_von_mises_pa: f64,
    pub shock_amplification: f64,
    pub max_temp_gradient_c_per_mm: f64,
    pub biot_number: f64,
    pub min_safety_factor: f64,
    pub time_history: Vec<ThermalShockStep>,
    pub total_time_ms: f64,
}

/// Build 6-DOF isostatic 3-2-1 rigid-body pinning on three non-collinear nodes so an otherwise
/// unconstrained solid can expand freely with zero artificial thermal stress while staying SPD.
pub(crate) fn add_isostatic_321_pins(mesh: &VolumeMesh, constraints: &mut Vec<NodeConstraint>) {
    if mesh.num_nodes() < 3 {
        return;
    }
    let n0 = 0usize;
    let p0 = mesh.nodes[n0];
    let mut n1 = 1usize;
    let mut best_d2 = -1.0_f64;
    for (i, &p) in mesh.nodes.iter().enumerate() {
        let d2 = (p - p0).norm_sq();
        if d2 > best_d2 {
            best_d2 = d2;
            n1 = i;
        }
    }
    let v1 = mesh.nodes[n1] - p0;
    let a1 = if v1.x.abs() >= v1.y.abs() && v1.x.abs() >= v1.z.abs() {
        0usize
    } else if v1.y.abs() >= v1.z.abs() {
        1usize
    } else {
        2usize
    };
    let rem = [(a1 + 1) % 3, (a1 + 2) % 3];
    let mut n2 = 0usize;
    let mut best_area2 = -1.0_f64;
    for (i, &p) in mesh.nodes.iter().enumerate() {
        let cr = v1.cross(p - p0);
        let a2 = cr.norm_sq();
        if a2 > best_area2 {
            best_area2 = a2;
            n2 = i;
        }
    }
    let v2 = mesh.nodes[n2] - p0;
    let v2_arr = v2.to_array();
    let pin2_axis = if v2_arr[rem[0]].abs() >= v2_arr[rem[1]].abs() {
        rem[1]
    } else {
        rem[0]
    };
    let mut m1 = [false; 3];
    m1[rem[0]] = true;
    m1[rem[1]] = true;
    let mut m2 = [false; 3];
    m2[pin2_axis] = true;
    constraints.push(NodeConstraint::fixed_all(n0));
    constraints.push(NodeConstraint {
        node: n1,
        mask: m1,
        values: [0.0; 3],
    });
    constraints.push(NodeConstraint {
        node: n2,
        mask: m2,
        values: [0.0; 3],
    });
}

/// Solve 3D Transient Thermal Shock thermo-elastic coupling:
/// 1. Advances 3D transient heat conduction `T(x, t_k)` with orthotropic `k_xyz` support.
/// 2. Reuses a SINGLE pre-factored elastic stiffness solver (`PreparedLinearSolver` via `solve_static_loadcases`)
///    to evaluate full 3D thermal stress at every transient time step.
/// 3. Tracks peak shock stress, critical instant `t_crit`, shock amplification factor, max spatial
///    temperature gradient `||grad T||` [degC/mm], and Biot number `Bi = h * L_c / k`.
#[inline(never)]
pub fn solve_thermal_shock(
    mesh: &VolumeMesh,
    problem: &ThermalShockProblem,
) -> Result<ThermalShockResult> {
    if !(problem.duration_s.is_finite() && problem.duration_s > 0.0) || problem.num_steps == 0 {
        return Err(VoigtError::inv(
            "Thermal shock requires duration_s > 0 and num_steps >= 1",
        ));
    }
    let t_start = Timer::now();
    let dt_s = problem.duration_s / problem.num_steps as f64;
    let (tr_res, snapshots) = solve_thermal_transient_inner(
        mesh,
        &problem.thermal,
        problem.initial_temp_c,
        dt_s,
        problem.num_steps,
        problem.theta,
        true,
    )?;

    let mut st_prob = problem.structural.clone();
    if st_prob.constraints.is_empty() && st_prob.foundations.is_empty() {
        add_isostatic_321_pins(mesh, &mut st_prob.constraints);
    }

    let step_loadcases: Vec<LoadcaseSpec> = snapshots
        .iter()
        .enumerate()
        .map(|(i, temps)| LoadcaseSpec {
            name: format!("step_{}", i + 1),
            loads: vec![StructuralLoad::ThermalField {
                nodal_temp_c: temps.clone(),
                ref_temp_c: problem.ref_temp_c,
            }],
            prescribed_displacements: Vec::new(),
        })
        .collect();

    let env = solve_static_loadcases(mesh, &st_prob, &step_loadcases)?;
    let n_steps = env.cases.len();
    let mut time_history = Vec::with_capacity(n_steps);
    let mut max_grad_all = 0.0_f64;

    for (i, (case, temps)) in env.cases.iter().zip(snapshots.iter()).enumerate() {
        let h = &tr_res.history[i + 1];
        let grad_mm = compute_max_scalar_gradient(mesh, temps) * 1e-3;
        max_grad_all = max_grad_all.max(grad_mm);
        time_history.push(ThermalShockStep {
            time_s: h.time_s,
            min_temp_c: h.min_temp_c,
            max_temp_c: h.max_temp_c,
            max_temp_grad_c_per_mm: grad_mm,
            max_von_mises_pa: case.result.max_von_mises,
            max_principal_pa: case.result.max_principal_stress,
            max_disp_m: case.result.max_displacement,
        });
    }

    let crit_idx = env.governing_loadcase_idx.min(n_steps.saturating_sub(1));
    let peak_static = env.cases[crit_idx].result.clone();
    let final_static = env.cases[n_steps - 1].result.clone();
    let peak_temps = snapshots[crit_idx].clone();
    let peak_thermal = build_thermal_result(
        mesh,
        &problem.thermal,
        peak_temps,
        ThermalSolveMeta {
            total_heat_in: tr_res.final_result.total_heat_in_w,
            total_heat_conducted: tr_res.final_result.total_heat_conducted_w,
            assembly_time_ms: tr_res.final_result.assembly_time_ms,
            solve_time_ms: tr_res.final_result.solve_time_ms,
            iterations: tr_res.final_result.iterations,
            relative_residual: tr_res.final_result.relative_residual,
        },
    );

    // Compute Biot number Bi = h * L_c / k with L_c = V / A_conv (or V / A_surf)
    let mut h_max = 0.0_f64;
    let mut conv_area = 0.0_f64;
    for bc in &problem.thermal.bcs {
        if let ThermalBC::Convection {
            face_indices,
            h_w_m2k,
            ..
        } = bc
        {
            if *h_w_m2k > 0.0 && !face_indices.is_empty() {
                h_max = h_max.max(*h_w_m2k);
                for &fi in face_indices {
                    if let Some(f) = mesh.surface_faces.get(fi) {
                        conv_area += f.area;
                    }
                }
            }
        }
    }
    let total_surf_area: f64 = mesh.surface_faces.iter().map(|f| f.area).sum();
    let lc = peak_static.total_volume
        / (if conv_area > 1e-18 {
            conv_area
        } else {
            total_surf_area.max(1e-18)
        });
    let k_min = problem
        .thermal
        .material
        .thermal_conductivity_xyz
        .map(|k| k[0].min(k[1]).min(k[2]))
        .unwrap_or(problem.thermal.material.thermal_conductivity)
        .max(1e-9);
    let biot_number = if h_max > 0.0 {
        h_max * lc / k_min
    } else {
        1.0e4
    };

    let peak_vm = peak_static.max_von_mises;
    let final_vm = final_static.max_von_mises;
    let shock_amplification = if final_vm > 1.0 {
        (peak_vm / final_vm).min(999.0)
    } else if peak_vm > 1.0 {
        999.0
    } else {
        1.0
    };

    Ok(ThermalShockResult {
        peak_thermal,
        min_safety_factor: peak_static.min_safety_factor,
        peak_static,
        final_thermal: tr_res.final_result,
        final_static,
        initial_temp_c: problem.initial_temp_c,
        ref_temp_c: problem.ref_temp_c,
        duration_s: problem.duration_s,
        critical_time_s: time_history[crit_idx].time_s,
        critical_step: crit_idx + 1,
        peak_von_mises_pa: peak_vm,
        final_von_mises_pa: final_vm,
        shock_amplification,
        max_temp_gradient_c_per_mm: max_grad_all,
        biot_number,
        time_history,
        total_time_ms: t_start.elapsed_ms(),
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

/// Electrical boundary conditions for 3D steady DC conduction `-div(sigma_e * grad(V)) = 0`.
#[derive(Debug, Clone)]
pub enum ElectricalBC {
    /// Prescribed Dirichlet electric potential V [Volts] on listed nodes.
    FixedVoltage { nodes: Vec<usize>, volts: f64 },
    /// Prescribed inward total electric current I [Amperes] uniformly distributed on listed faces.
    CurrentIn { face_indices: Vec<usize>, amps: f64 },
}

/// Complete specification for 3D Electro-Thermal or Electro-Thermal-Mechanical Joule Heating.
#[derive(Debug, Clone)]
pub struct ElectroThermalProblem {
    pub material: Material,
    pub electrical_bcs: Vec<ElectricalBC>,
    pub thermal_bcs: Vec<ThermalBC>,
    /// Optional 3D structural subproblem for full 3-field electro-thermal-mechanical coupling.
    pub structural_problem: Option<StaticProblem>,
    pub ref_temp_c: f64,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
}

impl ElectroThermalProblem {
    pub fn new(material: Material) -> Self {
        Self {
            material,
            electrical_bcs: Vec::new(),
            thermal_bcs: Vec::new(),
            structural_problem: None,
            ref_temp_c: 22.0,
            pcg_tol: 1e-10,
            pcg_max_iters: 8000,
        }
    }
}

/// Complete results of 3D Electro-Thermal / Electro-Thermal-Mechanical Joule Heating solve.
#[derive(Debug, Clone)]
pub struct ElectroThermalResult {
    pub voltages_v: Vec<f64>,
    pub element_current_density_a_m2: Vec<f64>,
    pub nodal_current_density_a_m2: Vec<f64>,
    pub element_joule_heat_w_m3: Vec<f64>,
    pub min_voltage_v: f64,
    pub max_voltage_v: f64,
    pub voltage_drop_v: f64,
    pub total_current_a: f64,
    pub resistance_ohm: f64,
    pub joule_power_w: f64,
    pub max_current_density_a_mm2: f64,
    pub thermal_result: ThermalResult,
    pub static_result: Option<StaticResult>,
    pub electrical_solve_time_ms: f64,
    pub total_time_ms: f64,
}

/// Shared parallel 3D scalar conductance assembly `K = int grad(N)^T c_e grad(N) dV`
/// reused by both DC electrical conduction (`c_e = sigma_e`) and Darcy seepage (`c_e = kappa_e / mu`).
fn assemble_scalar_conductance(mesh: &VolumeMesh, elem_coeff: &[f64]) -> Result<CsrMatrix> {
    let n = mesh.num_nodes();
    let n_elem = mesh.num_elements();
    type Chunk = Result<Vec<(usize, usize, f64)>>;
    let chunks: Vec<Chunk> = parallel_range_map(n_elem, 128, |lo, hi| {
        let mut kt = Vec::with_capacity((hi - lo) * 64);
        for (ei, &coeff) in elem_coeff.iter().enumerate().take(hi).skip(lo) {
            if !(coeff.is_finite() && coeff > 0.0) {
                return Err(VoigtError::InvalidInput(format!(
                    "Element {ei} scalar conductivity/mobility must be positive finite, got {coeff}"
                )));
            }
            let elem = &mesh.elements[ei];
            let (ke, _, _) = element_thermal_matrices(elem, &mesh.nodes, coeff, 0.0)?;
            let en = elem.nodes();
            let m = en.len();
            for (a, &na) in en.iter().enumerate() {
                for (b, &nb) in en.iter().enumerate() {
                    let kv = ke[a * m + b];
                    if kv != 0.0 {
                        kt.push((na, nb, kv));
                    }
                }
            }
        }
        Ok(kt)
    });
    let mut k_builder = TripletBuilder::with_capacity(n, n, n_elem * 64);
    for ch in chunks {
        k_builder.extend_from(ch?);
    }
    Ok(k_builder.build_csr())
}

/// Solve 3D steady DC electrical conduction -> exact volumetric Joule heat `q = sigma_e ||grad V||^2`
/// -> steady 3D heat transfer (convection/radiation/Dirichlet) -> optional 3D thermo-elastic stress!
pub fn solve_electro_thermal(
    mesh: &VolumeMesh,
    problem: &ElectroThermalProblem,
) -> Result<ElectroThermalResult> {
    mesh.validate_materials(&problem.material)?;
    let t_total = Timer::now();
    let n = mesh.num_nodes();
    let n_elem = mesh.num_elements();
    if n == 0 || n_elem == 0 {
        return Err(VoigtError::mesh("Cannot solve electro-thermal on empty mesh"));
    }

    // 1. Assemble 3D electrical conductance matrix K_e = int grad(N)^T sigma_e grad(N) dV
    let t_elec = Timer::now();
    let elem_sigma: Vec<f64> = (0..n_elem)
        .map(|ei| mesh.material_for_element(ei, &problem.material).electrical_conductivity)
        .collect();
    let k_orig = assemble_scalar_conductance(mesh, &elem_sigma)?;

    let mut rhs = vec![0.0; n];
    let mut fixed_map = vec![None::<f64>; n];
    for bc in &problem.electrical_bcs {
        match bc {
            ElectricalBC::FixedVoltage { nodes, volts } => {
                if !volts.is_finite() {
                    return Err(VoigtError::inv("Non-finite fixed voltage"));
                }
                for &ni in nodes {
                    if ni >= n {
                        return Err(VoigtError::InvalidInput(format!(
                            "FixedVoltage node {ni} out of range"
                        )));
                    }
                    fixed_map[ni] = Some(*volts);
                }
            }
            ElectricalBC::CurrentIn { face_indices, amps } => {
                if !amps.is_finite() {
                    return Err(VoigtError::inv("Non-finite injected current"));
                }
                let area_sum: f64 = face_indices
                    .iter()
                    .filter_map(|&fi| mesh.surface_faces.get(fi))
                    .map(|f| f.area)
                    .sum();
                if area_sum <= 1e-20 {
                    return Err(VoigtError::inv("CurrentIn applied to zero-area face selection"));
                }
                let j_in = *amps / area_sum;
                for &fi in face_indices {
                    let face = &mesh.surface_faces[fi];
                    let w = j_in * face.area / face.nodes.len() as f64;
                    for &ni in &face.nodes {
                        rhs[ni] += w;
                    }
                }
            }
        }
    }

    let mut fixed_pairs = Vec::new();
    let mut fixed_dofs = Vec::new();
    for (ni, v) in fixed_map.into_iter().enumerate() {
        if let Some(volts) = v {
            fixed_pairs.push((ni, volts));
            fixed_dofs.push(ni);
        }
    }
    if fixed_pairs.is_empty() {
        return Err(VoigtError::SingularMatrix(
            "Electrical conduction requires at least one fixed voltage (ground/reference) boundary"
                .into(),
        ));
    }
    k_orig.check_constraint_sufficiency(1, &fixed_dofs)?;

    let mut k_bc = k_orig.clone();
    k_bc.apply_dirichlet(&mut rhs, &fixed_pairs);
    let mut voltages = vec![0.0; n];
    for &(dof, val) in &fixed_pairs {
        voltages[dof] = val;
    }
    let _ = solve_scalar_spd(&k_bc, &rhs, &mut voltages, problem.pcg_tol, problem.pcg_max_iters)?;

    // Exact nodal net current vector r_I = K_orig * V: sum of positive entries equals total terminal current!
    let mut nodal_curr = vec![0.0; n];
    k_orig.spmv(&voltages, &mut nodal_curr);
    let total_current_a: f64 = nodal_curr.iter().copied().filter(|&v| v > 0.0).sum();

    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in &voltages {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let voltage_drop_v = (max_v - min_v).max(0.0);

    // 2. Recover per-element electric field E = -grad(V), J = sigma_e * E, and exact Joule heat q_e [W/m^3]
    let mut elem_j = vec![0.0; n_elem];
    let mut elem_q = vec![0.0; n_elem];
    let mut nodal_j_num = vec![0.0; n];
    let mut nodal_j_den = vec![0.0; n];
    let mut joule_power_w = 0.0;
    let mut max_j = 0.0_f64;

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let mat_e = mesh.material_for_element(ei, &problem.material);
        let sigma_e = mat_e.electrical_conductivity;
        let (e_vec, p_e, vol_e) =
            element_electric_field_and_joule(elem, &mesh.nodes, &voltages, sigma_e)?;
        let j_mag = sigma_e * e_vec.norm();
        let q_e = p_e / vol_e.max(1e-30);
        elem_j[ei] = j_mag;
        elem_q[ei] = q_e;
        joule_power_w += p_e;
        max_j = max_j.max(j_mag);
        for &ni in elem.nodes() {
            nodal_j_num[ni] += j_mag * vol_e;
            nodal_j_den[ni] += vol_e;
        }
    }
    let nodal_j: Vec<f64> = nodal_j_num
        .iter()
        .zip(nodal_j_den.iter())
        .map(|(&num, &den)| if den > 1e-30 { num / den } else { 0.0 })
        .collect();

    let resistance_ohm = if total_current_a > 1e-18 {
        if voltage_drop_v > 0.0 {
            voltage_drop_v / total_current_a
        } else {
            joule_power_w / (total_current_a * total_current_a)
        }
    } else {
        0.0
    };
    let electrical_solve_time_ms = t_elec.elapsed_ms();

    // 3. Couple Joule volumetric heat generation into steady 3D thermal solver
    let mut th_prob = ThermalProblem::new(problem.material.clone());
    th_prob.pcg_tol = problem.pcg_tol;
    th_prob.pcg_max_iters = problem.pcg_max_iters;
    th_prob.bcs = problem.thermal_bcs.clone();
    th_prob.bcs.push(ThermalBC::ElementVolumetricHeatGen {
        watts_per_m3_per_elem: elem_q.clone(),
    });
    let thermal_result = solve_thermal_steady(mesh, &th_prob)?;

    // 4. Optional 3rd field: Thermo-Elastic mechanical stress driven by Joule temperature rise!
    let static_result = if let Some(mut sp) = problem.structural_problem.clone() {
        sp.loads.push(StructuralLoad::ThermalField {
            nodal_temp_c: thermal_result.temperatures_c.clone(),
            ref_temp_c: problem.ref_temp_c,
        });
        Some(solve_static(mesh, &sp)?)
    } else {
        None
    };

    Ok(ElectroThermalResult {
        voltages_v: voltages,
        element_current_density_a_m2: elem_j,
        nodal_current_density_a_m2: nodal_j,
        element_joule_heat_w_m3: elem_q,
        min_voltage_v: min_v,
        max_voltage_v: max_v,
        voltage_drop_v,
        total_current_a,
        resistance_ohm,
        joule_power_w,
        max_current_density_a_mm2: max_j * 1e-6,
        thermal_result,
        static_result,
        electrical_solve_time_ms,
        total_time_ms: t_total.elapsed_ms(),
    })
}

/// Built-in porous media intrinsic permeability presets `kappa` [m^2].
pub fn darcy_medium_permeability(medium: &str) -> Option<(f64, &'static str)> {
    match medium.trim().to_ascii_lowercase().as_str() {
        "gravel" => Some((1.0e-8, "gravel")),
        "sandstone" | "sand" => Some((1.0e-12, "sandstone")),
        "sintered_bronze" | "filter" | "bronze_filter" => Some((2.5e-11, "sintered_bronze")),
        "carbon_gdl" | "gdl" | "fuel_cell" => Some((1.2e-11, "carbon_gdl")),
        "concrete" => Some((1.0e-17, "concrete")),
        "clay" | "cutoff_wall" => Some((1.0e-15, "clay")),
        _ => None,
    }
}

/// Boundary conditions for 3D steady Darcy porous media seepage `-div((kappa/mu) * grad(p)) = 0`.
#[derive(Debug, Clone)]
pub enum DarcyBC {
    /// Fixed pore/fluid pressure `p = p_0` [Pa] on listed nodes.
    FixedPressure { nodes: Vec<usize>, pressure_pa: f64 },
    /// Prescribed inward volumetric flow rate `Q_in` [m^3/s] distributed uniformly on listed faces.
    FlowRateIn { face_indices: Vec<usize>, flow_m3_s: f64 },
}

/// Complete specification for 3D Darcy Porous Media Seepage & Piping Safety analysis.
#[derive(Debug, Clone)]
pub struct DarcyProblem {
    /// Default intrinsic permeability `kappa` [m^2] (e.g. `1e-12 m^2` for sandstone).
    pub permeability_m2: f64,
    /// Optional per-element heterogeneous permeability [m^2] (multi-layer filters, cutoff walls).
    pub element_permeability_m2: Option<Vec<f64>>,
    /// Fluid dynamic viscosity `mu` [Pa*s] (default: `1.002e-3` for 20 C water).
    pub viscosity_pa_s: f64,
    pub medium_name: String,
    /// Fluid unit weight `rho * g` [Pa/m] for hydraulic gradient `i = ||grad p|| / (rho * g)` (default: `9806.65` water).
    pub fluid_unit_weight_pa_m: f64,
    /// Terzaghi critical hydraulic gradient `i_c` for piping safety factor `SF = i_c / i_max` (default: `1.0`).
    pub critical_hydraulic_gradient: f64,
    pub bcs: Vec<DarcyBC>,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
}

impl DarcyProblem {
    pub fn new(permeability_m2: f64, viscosity_pa_s: f64) -> Self {
        Self {
            permeability_m2,
            element_permeability_m2: None,
            viscosity_pa_s,
            medium_name: "custom".into(),
            fluid_unit_weight_pa_m: 9806.65,
            critical_hydraulic_gradient: 1.0,
            bcs: Vec::new(),
            pcg_tol: 1e-10,
            pcg_max_iters: 8000,
        }
    }
}

/// Complete results of a 3D Darcy Porous Media Seepage & Terzaghi Piping Safety solve.
#[derive(Debug, Clone)]
pub struct DarcyResult {
    pub pressures_pa: Vec<f64>,
    pub element_velocities_m_s: Vec<Vec3>,
    pub nodal_velocities_m_s: Vec<Vec3>,
    pub min_pressure_pa: f64,
    pub max_pressure_pa: f64,
    pub pressure_drop_pa: f64,
    pub total_flow_m3_s: f64,
    pub total_flow_lpm: f64,
    pub max_darcy_velocity_m_s: f64,
    pub effective_permeability_m2: f64,
    pub max_hydraulic_gradient: f64,
    pub critical_hydraulic_gradient: f64,
    pub piping_safety_factor: f64,
    pub piping_passes: bool,
    pub medium: String,
    pub viscosity_pa_s: f64,
    pub total_volume_m3: f64,
    pub solve_time_ms: f64,
}

/// Solve 3D steady Darcy porous media seepage `-div((kappa(x)/mu) * grad(p)) = 0`
/// across `TET4`, `TET10`, and `HEX8` with optional heterogeneous per-element permeability
/// and Terzaghi hydraulic-gradient piping safety audit.
pub fn solve_darcy_seepage(mesh: &VolumeMesh, problem: &DarcyProblem) -> Result<DarcyResult> {
    let t0 = Timer::now();
    let n = mesh.num_nodes();
    let n_elem = mesh.num_elements();
    if n == 0 || n_elem == 0 {
        return Err(VoigtError::mesh("Cannot solve Darcy seepage on empty mesh"));
    }
    if !(problem.viscosity_pa_s.is_finite() && problem.viscosity_pa_s > 0.0) {
        return Err(VoigtError::InvalidInput(format!(
            "Darcy viscosity must be positive finite, got {}",
            problem.viscosity_pa_s
        )));
    }
    let elem_perm: Vec<f64> = if let Some(ref ep) = problem.element_permeability_m2 {
        if ep.len() != n_elem {
            return Err(VoigtError::InvalidInput(format!(
                "element_permeability_m2 length {} != num_elements {n_elem}",
                ep.len()
            )));
        }
        ep.clone()
    } else {
        vec![problem.permeability_m2; n_elem]
    };
    let elem_mob: Vec<f64> = elem_perm
        .iter()
        .map(|&k| k / problem.viscosity_pa_s)
        .collect();
    let k_orig = assemble_scalar_conductance(mesh, &elem_mob)?;

    let mut rhs = vec![0.0; n];
    let mut fixed_map = vec![None::<f64>; n];
    for bc in &problem.bcs {
        match bc {
            DarcyBC::FixedPressure { nodes, pressure_pa } => {
                if !pressure_pa.is_finite() {
                    return Err(VoigtError::inv("Non-finite fixed fluid pressure"));
                }
                for &ni in nodes {
                    if ni >= n {
                        return Err(VoigtError::InvalidInput(format!(
                            "FixedPressure node {ni} out of range"
                        )));
                    }
                    fixed_map[ni] = Some(*pressure_pa);
                }
            }
            DarcyBC::FlowRateIn {
                face_indices,
                flow_m3_s,
            } => {
                if !flow_m3_s.is_finite() {
                    return Err(VoigtError::inv("Non-finite Darcy flow rate"));
                }
                let area_sum: f64 = face_indices
                    .iter()
                    .filter_map(|&fi| mesh.surface_faces.get(fi))
                    .map(|f| f.area)
                    .sum();
                if area_sum <= 1e-20 {
                    return Err(VoigtError::inv("FlowRateIn applied to zero-area face selection"));
                }
                let v_in = *flow_m3_s / area_sum;
                for &fi in face_indices {
                    let face = &mesh.surface_faces[fi];
                    let w = v_in * face.area / face.nodes.len() as f64;
                    for &ni in &face.nodes {
                        rhs[ni] += w;
                    }
                }
            }
        }
    }

    let mut fixed_pairs = Vec::new();
    let mut fixed_dofs = Vec::new();
    for (ni, p) in fixed_map.into_iter().enumerate() {
        if let Some(pv) = p {
            fixed_pairs.push((ni, pv));
            fixed_dofs.push(ni);
        }
    }
    if fixed_pairs.is_empty() {
        return Err(VoigtError::sing("Darcy seepage requires at least one fixed fluid_pressure reference boundary"));
    }
    k_orig.check_constraint_sufficiency(1, &fixed_dofs)?;

    let mut k_bc = k_orig.clone();
    k_bc.apply_dirichlet(&mut rhs, &fixed_pairs);
    let mut pressures = vec![0.0; n];
    for &(dof, val) in &fixed_pairs {
        pressures[dof] = val;
    }
    let _ = solve_scalar_spd(&k_bc, &rhs, &mut pressures, problem.pcg_tol, problem.pcg_max_iters)?;

    // Exact total volumetric flow rate Q = sum_{r_i > 0} (K_orig * p)_i [m^3/s]
    let mut nodal_q = vec![0.0; n];
    k_orig.spmv(&pressures, &mut nodal_q);
    let total_flow_m3_s: f64 = nodal_q.iter().copied().filter(|&v| v > 0.0).sum();
    let total_flow_lpm = total_flow_m3_s * 60_000.0;

    let mut min_p = f64::INFINITY;
    let mut max_p = f64::NEG_INFINITY;
    for &p in &pressures {
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    let pressure_drop_pa = (max_p - min_p).max(0.0);

    // Recover per-element 3D Darcy velocity v = -(kappa/mu)*grad(p) & hydraulic gradient i = ||grad p||/(rho*g)
    let mut elem_vels = Vec::with_capacity(n_elem);
    let mut nodal_v_num = vec![Vec3::ZERO; n];
    let mut nodal_v_den = vec![0.0; n];
    let mut max_v = 0.0_f64;
    let mut max_grad_p = 0.0_f64;
    let mut flow_dir_sum = Vec3::ZERO;
    let mut total_vol = 0.0;

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let mob = elem_mob[ei];
        let (neg_grad_p, _diss, vol_e) =
            element_electric_field_and_joule(elem, &mesh.nodes, &pressures, mob)?;
        let vel = neg_grad_p * mob;
        elem_vels.push(vel);
        total_vol += vol_e;
        flow_dir_sum += vel * vol_e;
        max_v = max_v.max(vel.norm());
        max_grad_p = max_grad_p.max(neg_grad_p.norm());
        for &ni in elem.nodes() {
            nodal_v_num[ni] += vel * vol_e;
            nodal_v_den[ni] += vol_e;
        }
    }
    let nodal_vels: Vec<Vec3> = nodal_v_num
        .iter()
        .zip(nodal_v_den.iter())
        .map(|(&v, &w)| if w > 1e-30 { v * (1.0 / w) } else { Vec3::ZERO })
        .collect();

    // Effective bulk permeability along dominant macroscopic flow direction:
    // k_eff = Q * mu * L_flow / (A_eff * dP), where A_eff = V_total / L_flow.
    let bb = mesh.bbox();
    let span = bb.max - bb.min;
    let d_hat = flow_dir_sum.normalized();
    let l_flow = if d_hat.norm() > 0.5 {
        (span.x * d_hat.x.abs() + span.y * d_hat.y.abs() + span.z * d_hat.z.abs()).max(1e-9)
    } else {
        span.x.max(span.y).max(span.z).max(1e-9)
    };
    let a_eff = (total_vol / l_flow).max(1e-18);
    let effective_permeability_m2 = if pressure_drop_pa > 1e-12 && total_flow_m3_s > 0.0 {
        total_flow_m3_s * problem.viscosity_pa_s * l_flow / (a_eff * pressure_drop_pa)
    } else {
        problem.permeability_m2
    };

    let unit_wt = problem.fluid_unit_weight_pa_m.max(1.0);
    let max_hydraulic_gradient = max_grad_p / unit_wt;
    let i_c = problem.critical_hydraulic_gradient.max(1e-6);
    let piping_safety_factor = if max_hydraulic_gradient > 1e-12 {
        (i_c / max_hydraulic_gradient).min(999.0)
    } else {
        999.0
    };
    let piping_passes = piping_safety_factor >= 2.0;

    Ok(DarcyResult {
        pressures_pa: pressures,
        element_velocities_m_s: elem_vels,
        nodal_velocities_m_s: nodal_vels,
        min_pressure_pa: min_p,
        max_pressure_pa: max_p,
        pressure_drop_pa,
        total_flow_m3_s,
        total_flow_lpm,
        max_darcy_velocity_m_s: max_v,
        effective_permeability_m2,
        max_hydraulic_gradient,
        critical_hydraulic_gradient: i_c,
        piping_safety_factor,
        piping_passes,
        medium: problem.medium_name.clone(),
        viscosity_pa_s: problem.viscosity_pa_s,
        total_volume_m3: total_vol,
        solve_time_ms: t0.elapsed_ms(),
    })
}

/// One time step record in a 3D Terzaghi transient consolidation simulation.
#[derive(Debug, Clone)]
pub struct ConsolidationStep {
    pub step: usize,
    pub time_s: f64,
    pub time_factor_tv: f64,
    pub avg_pressure_pa: f64,
    pub consolidation_degree: f64,
    pub max_disp_mm: f64,
    pub max_eff_vm_mpa: f64,
}

/// Problem specification for 3D Biot Poroelasticity & Terzaghi Transient Consolidation.
#[derive(Debug, Clone)]
pub struct PoroelasticProblem {
    pub darcy: DarcyProblem,
    pub structural: StaticProblem,
    /// Biot-Willis effective stress coefficient alpha_B in (0, 1] (default 0.8).
    pub biot_alpha: f64,
    /// Specific storage S_s = 1/M [1/Pa]. `None` derives 1D drained S_s = alpha_B^2 / (lambda + 2*mu).
    pub storage_1_pa: Option<f64>,
    /// Optional consolidation duration [s]. `None` runs steady-state Darcy-Biot poroelasticity.
    pub duration_s: Option<f64>,
    /// Number of transient time steps when `duration_s` is set.
    pub num_steps: usize,
    /// Initial excess pore pressure p_0 [Pa] for Terzaghi consolidation.
    pub initial_pressure_pa: Option<f64>,
    /// Optional drainage path length H_d [m] for dimensionless time factor T_v = c_v * t / H_d^2.
    pub drainage_length_m: Option<f64>,
}

impl PoroelasticProblem {
    pub fn new(material: Material, permeability_m2: f64, viscosity_pa_s: f64, biot_alpha: f64) -> Self {
        Self {
            darcy: DarcyProblem::new(permeability_m2, viscosity_pa_s),
            structural: StaticProblem::new(material),
            biot_alpha,
            storage_1_pa: None,
            duration_s: None,
            num_steps: 24,
            initial_pressure_pa: None,
            drainage_length_m: None,
        }
    }
}

/// Complete output of a 3D Biot Poroelastic (steady or Terzaghi transient consolidation) solve.
#[derive(Debug, Clone)]
pub struct PoroelasticResult {
    pub is_transient: bool,
    pub biot_alpha: f64,
    pub specific_storage_1_pa: f64,
    pub consolidation_coeff_m2_s: f64,
    pub drainage_length_m: f64,
    pub darcy_result: DarcyResult,
    /// Skeleton displacement & Terzaghi effective stress (sigma' = D * eps).
    pub static_result: StaticResult,
    /// Total Cauchy stress at each node: sigma_total = sigma' - alpha_B * p * I.
    pub nodal_total_stresses: Vec<crate::math::StressTensor>,
    /// Most compressive total normal/principal stress [Pa] (equals -alpha_B * p_0 when clamped).
    pub min_total_principal_pa: f64,
    /// Peak Von Mises stress of total Cauchy stress tensor [Pa].
    pub max_total_vm_pa: f64,
    /// Volume-averaged skeleton volumetric strain eps_v = trace(eps).
    pub volumetric_strain_avg: f64,
    pub initial_pressure_pa: f64,
    pub final_consolidation_degree: f64,
    pub final_time_factor_tv: f64,
    pub consolidation_history: Vec<ConsolidationStep>,
    pub total_time_ms: f64,
}

#[inline(never)]
fn volume_weighted_scalar_avg(mesh: &VolumeMesh, elem_vols: &[f64], vals: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (elem, &v) in mesh.elements.iter().zip(elem_vols.iter()) {
        let en = elem.nodes();
        // Exact integral average of nodal field over element:
        // HEX8/TET4 -> arithmetic mean of all nodes; TET10 -> arithmetic mean of 6 mid-edge nodes!
        let avg_e = if en.len() == 10 {
            en[4..10].iter().map(|&ni| vals[ni]).sum::<f64>() / 6.0
        } else {
            en.iter().map(|&ni| vals[ni]).sum::<f64>() / en.len().max(1) as f64
        };
        num += avg_e * v;
        den += v;
    }
    if den > 1e-30 { num / den } else { 0.0 }
}

/// Solve 3D Biot Poroelasticity (steady Darcy-coupled) or Terzaghi Transient Consolidation
/// reusing existing Darcy seepage, Crank-Nicolson scalar diffusion, and shared-K `solve_static_loadcases`.
#[inline(never)]
pub fn solve_poroelastic(
    mesh: &VolumeMesh,
    problem: &PoroelasticProblem,
) -> Result<PoroelasticResult> {
    if !(problem.biot_alpha.is_finite() && problem.biot_alpha > 0.0 && problem.biot_alpha <= 1.0) {
        return Err(VoigtError::inv(
            "Biot coefficient biot_alpha must be in (0, 1]",
        ));
    }
    problem.structural.material.validate()?;
    let t_total = Timer::now();
    let mat = &problem.structural.material;
    let m_constrained = mat.lame_lambda() + 2.0 * mat.shear_modulus();
    let specific_storage = problem
        .storage_1_pa
        .unwrap_or_else(|| (problem.biot_alpha * problem.biot_alpha) / m_constrained.max(1.0));
    if !(specific_storage.is_finite() && specific_storage > 0.0) {
        return Err(VoigtError::inv("Specific storage S_s must be positive finite"));
    }
    let mobility = problem.darcy.permeability_m2 / problem.darcy.viscosity_pa_s.max(1e-18);
    let c_v = mobility / specific_storage;

    // Infer drainage length H_d from drained fixed-pressure nodes to furthest mesh point if unset
    let bb = mesh.bbox();
    let span = bb.size();
    let drainage_length_m = problem.drainage_length_m.unwrap_or_else(|| {
        let mut drained = Vec::new();
        for bc in &problem.darcy.bcs {
            if let DarcyBC::FixedPressure { nodes, .. } = bc {
                drained.extend_from_slice(nodes);
            }
        }
        if drained.is_empty() {
            span.x.max(span.y).max(span.z).max(1e-6)
        } else {
            let mut max_min_d = 0.0_f64;
            for &p in &mesh.nodes {
                let mut dmin = f64::INFINITY;
                for &dn in &drained {
                    dmin = dmin.min((p - mesh.nodes[dn]).norm());
                }
                max_min_d = max_min_d.max(dmin);
            }
            if max_min_d > 1e-9 {
                max_min_d
            } else {
                span.x.max(span.y).max(span.z).max(1e-6)
            }
        }
    });

    // Ensure non-singular mechanics if completely unconstrained (e.g. free-expanding pore-pressure cube)
    let mut base_struct = problem.structural.clone();
    if base_struct.constraints.is_empty() && base_struct.foundations.is_empty() {
        add_isostatic_321_pins(mesh, &mut base_struct.constraints);
    }

    let (is_transient, darcy_res, static_res, p0_pa, final_u, final_tv, history) =
        if let Some(dur) = problem.duration_s {
            if !(dur.is_finite() && dur > 0.0) {
                return Err(VoigtError::inv("Consolidation duration must be positive finite"));
            }
            let p0 = problem.initial_pressure_pa.unwrap_or(100_000.0);
            if !(p0.is_finite() && p0 > 0.0) {
                return Err(VoigtError::inv(
                    "Transient consolidation requires positive initial_pressure_pa",
                ));
            }
            let n_steps = problem.num_steps.max(4);
            // Map S_s * dp/dt - div((kappa/mu)*grad(p)) = 0 onto existing transient thermal diffusion engine!
            let mut diff_mat = mat.clone();
            diff_mat.thermal_conductivity = mobility;
            diff_mat.thermal_conductivity_xyz = None;
            diff_mat.density = 1.0;
            diff_mat.specific_heat = specific_storage;
            let mut diff_prob = ThermalProblem::new(diff_mat);
            for bc in &problem.darcy.bcs {
                match bc {
                    DarcyBC::FixedPressure { nodes, pressure_pa } => {
                        diff_prob.bcs.push(ThermalBC::FixedTemp {
                            nodes: nodes.clone(),
                            temp_c: *pressure_pa,
                        });
                    }
                    DarcyBC::FlowRateIn {
                        face_indices,
                        flow_m3_s,
                    } => {
                        diff_prob.bcs.push(ThermalBC::TotalPower {
                            face_indices: face_indices.clone(),
                            power_w: *flow_m3_s,
                        });
                    }
                }
            }
            let dt_s = dur / n_steps as f64;
            // Crank-Nicolson (theta=0.5) gives O(dt^2) accuracy on Terzaghi Fourier consolidation U(Tv)!
            let (_, snapshots) =
                solve_thermal_transient_inner(mesh, &diff_prob, p0, dt_s, n_steps, 0.5, true)?;

            // Element volumes for exact volume-weighted mean pore pressure p_bar(t)
            let mut elem_vols = Vec::with_capacity(mesh.num_elements());
            for elem in &mesh.elements {
                let (_, _, v) =
                    element_electric_field_and_joule(elem, &mesh.nodes, &snapshots[0], 1.0)?;
                elem_vols.push(v);
            }

            // Select up to 16 evenly-spaced snapshots (always including final step) for shared-K mechanical solve
            let stride = (n_steps / 16).max(1);
            let mut mech_steps: Vec<usize> = (1..=n_steps)
                .filter(|&s| s % stride == 0 || s == n_steps)
                .collect();
            mech_steps.dedup();
            let mut lc_specs = Vec::with_capacity(mech_steps.len());
            for &s in &mech_steps {
                let mut loads = base_struct.loads.clone();
                loads.push(StructuralLoad::PorePressure {
                    nodal_pressure_pa: snapshots[s - 1].clone(),
                    biot_alpha: problem.biot_alpha,
                });
                lc_specs.push(LoadcaseSpec {
                    name: format!("step_{s}"),
                    loads,
                    prescribed_displacements: Vec::new(),
                });
            }
            let mut shared_base = base_struct.clone();
            shared_base.loads.clear();
            let env = solve_static_loadcases(mesh, &shared_base, &lc_specs)?;

            let hd2 = (drainage_length_m * drainage_length_m).max(1e-18);
            let mut hist = Vec::with_capacity(n_steps);
            let mut last_disp_mm = 0.0;
            let mut last_vm_mpa = 0.0;
            let mut m_ptr = 0usize;
            for (idx, snap) in snapshots.iter().enumerate() {
                let step = idx + 1;
                let t_s = step as f64 * dt_s;
                let tv = c_v * t_s / hd2;
                let p_avg = volume_weighted_scalar_avg(mesh, &elem_vols, snap);
                let u_deg = (1.0 - p_avg / p0).clamp(0.0, 1.0);
                if m_ptr < mech_steps.len() && mech_steps[m_ptr] == step {
                    let sr = &env.cases[m_ptr].result;
                    last_disp_mm = sr.max_displacement * 1e3;
                    last_vm_mpa = sr.max_von_mises * 1e-6;
                    m_ptr += 1;
                }
                hist.push(ConsolidationStep {
                    step,
                    time_s: t_s,
                    time_factor_tv: tv,
                    avg_pressure_pa: p_avg,
                    consolidation_degree: u_deg,
                    max_disp_mm: last_disp_mm,
                    max_eff_vm_mpa: last_vm_mpa,
                });
            }

            let final_p = snapshots.last().cloned().unwrap_or_else(|| vec![0.0; mesh.num_nodes()]);
            let min_p = final_p.iter().copied().fold(f64::INFINITY, f64::min);
            let max_p = final_p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total_vol: f64 = elem_vols.iter().sum();
            let d_res = DarcyResult {
                pressures_pa: final_p,
                element_velocities_m_s: vec![Vec3::ZERO; mesh.num_elements()],
                nodal_velocities_m_s: vec![Vec3::ZERO; mesh.num_nodes()],
                min_pressure_pa: min_p,
                max_pressure_pa: max_p,
                pressure_drop_pa: (max_p - min_p).max(0.0),
                total_flow_m3_s: 0.0,
                total_flow_lpm: 0.0,
                max_darcy_velocity_m_s: 0.0,
                effective_permeability_m2: problem.darcy.permeability_m2,
                max_hydraulic_gradient: 0.0,
                critical_hydraulic_gradient: problem.darcy.critical_hydraulic_gradient,
                piping_safety_factor: 999.0,
                piping_passes: true,
                medium: problem.darcy.medium_name.clone(),
                viscosity_pa_s: problem.darcy.viscosity_pa_s,
                total_volume_m3: total_vol,
                solve_time_ms: 0.0,
            };
            let final_st = env
                .cases
                .into_iter()
                .last()
                .map(|c| c.result)
                .ok_or_else(|| VoigtError::inv("Consolidation produced no mechanical steps"))?;
            let (fu, ftv) = hist
                .last()
                .map(|h| (h.consolidation_degree, h.time_factor_tv))
                .unwrap_or((0.0, 0.0));
            (true, d_res, final_st, p0, fu, ftv, hist)
        } else {
            let d_res = solve_darcy_seepage(mesh, &problem.darcy)?;
            let mut st_prob = base_struct;
            st_prob.loads.push(StructuralLoad::PorePressure {
                nodal_pressure_pa: d_res.pressures_pa.clone(),
                biot_alpha: problem.biot_alpha,
            });
            let st_res = solve_static(mesh, &st_prob)?;
            let p_max = d_res.max_pressure_pa;
            (false, d_res, st_res, p_max, 1.0, 0.0, Vec::new())
        };

    // Recover exact total Cauchy stress sigma_total = sigma' - alpha_B * p * I
    let mut nodal_total_stresses = Vec::with_capacity(mesh.num_nodes());
    let mut min_total_principal_pa = f64::INFINITY;
    let mut max_total_vm_pa = 0.0_f64;
    for (se, &p) in static_res
        .nodal_stresses
        .iter()
        .zip(darcy_res.pressures_pa.iter())
    {
        let mut v = se.voigt;
        let bp = problem.biot_alpha * p;
        v[0] -= bp;
        v[1] -= bp;
        v[2] -= bp;
        let stot = crate::math::StressTensor::from_voigt(v);
        let ps = stot.principal_stresses();
        min_total_principal_pa = min_total_principal_pa.min(ps[2]);
        max_total_vm_pa = max_total_vm_pa.max(stot.von_mises());
        nodal_total_stresses.push(stot);
    }

    // Exact volume-averaged volumetric strain eps_v = trace(sigma') / (3*K) per element
    let mut vol_eps_num = 0.0;
    let mut vol_den = 0.0;
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let (_, _, vol_e) =
            element_electric_field_and_joule(elem, &mesh.nodes, &darcy_res.pressures_pa, 1.0)?;
        let mat_e = mesh.material_for_element(ei, mat);
        let s_e = &static_res.element_stresses[ei].voigt;
        let eps_v_e = (s_e[0] + s_e[1] + s_e[2]) / (3.0 * mat_e.bulk_modulus());
        vol_eps_num += eps_v_e * vol_e;
        vol_den += vol_e;
    }
    let volumetric_strain_avg = if vol_den > 1e-30 {
        vol_eps_num / vol_den
    } else {
        0.0
    };

    Ok(PoroelasticResult {
        is_transient,
        biot_alpha: problem.biot_alpha,
        specific_storage_1_pa: specific_storage,
        consolidation_coeff_m2_s: c_v,
        drainage_length_m,
        darcy_result: darcy_res,
        static_result: static_res,
        nodal_total_stresses,
        min_total_principal_pa,
        max_total_vm_pa,
        volumetric_strain_avg,
        initial_pressure_pa: p0_pa,
        final_consolidation_degree: final_u,
        final_time_factor_tv: final_tv,
        consolidation_history: history,
        total_time_ms: t_total.elapsed_ms(),
    })
}

/// Boundary conditions for 3D Fickian mass diffusion (`dc/dt - div(D * grad(c)) = 0`).
#[derive(Debug, Clone)]
pub enum DiffusionBC {
    /// Prescribed Dirichlet species concentration c = value on listed nodes.
    FixedConcentration { nodes: Vec<usize>, value: f64 },
    /// Prescribed inward species/molar flux J = -D * grad(c) . n on listed surface faces.
    SpeciesFlux { face_indices: Vec<usize>, flux: f64 },
}

/// One time step summary in transient 3D Fickian diffusion-induced stress simulation.
#[derive(Debug, Clone)]
pub struct DiffusionStep {
    pub step: usize,
    pub time_s: f64,
    pub min_conc: f64,
    pub max_conc: f64,
    pub avg_conc: f64,
    pub max_grad: f64,
    pub max_vm_mpa: f64,
    pub max_tensile_mpa: f64,
    pub min_compressive_mpa: f64,
    pub max_disp_mm: f64,
}

/// Problem specification for 3D Fickian Mass Diffusion & Chemical Swelling / Intercalation Stress.
#[derive(Debug, Clone)]
pub struct DiffusionStressProblem {
    pub structural: StaticProblem,
    /// Isotropic mass diffusivity D [m^2/s] (> 0).
    pub diffusivity_m2_s: f64,
    /// Chemical expansion / swelling coefficient beta_c (eps_chem = beta_c * (c - c_ref) * I).
    pub swelling_coeff: f64,
    /// Stress-free reference concentration c_ref (default 0.0).
    pub ref_conc: f64,
    /// Initial uniform concentration c_0 for transient diffusion (default 0.0).
    pub initial_conc: f64,
    /// Optional transient duration [s]. `None` runs steady-state Fick's First Law + swelling stress.
    pub duration_s: Option<f64>,
    /// Number of Crank-Nicolson transient steps (default 20).
    pub num_steps: usize,
    pub bcs: Vec<DiffusionBC>,
}

impl DiffusionStressProblem {
    pub fn new(material: Material, diffusivity_m2_s: f64, swelling_coeff: f64) -> Self {
        Self {
            structural: StaticProblem::new(material),
            diffusivity_m2_s,
            swelling_coeff,
            ref_conc: 0.0,
            initial_conc: 0.0,
            duration_s: None,
            num_steps: 20,
            bcs: Vec::new(),
        }
    }
}

/// Complete output of 3D Fickian Mass Diffusion & Chemical Swelling / Intercalation Stress solve.
#[derive(Debug, Clone)]
pub struct DiffusionStressResult {
    pub is_transient: bool,
    pub diffusivity_m2_s: f64,
    pub swelling_coeff: f64,
    pub ref_conc: f64,
    pub initial_conc: f64,
    pub duration_s: f64,
    pub concentrations: Vec<f64>,
    pub min_conc: f64,
    pub max_conc: f64,
    pub avg_conc: f64,
    pub total_flux: f64,
    pub max_grad: f64,
    pub peak_static: StaticResult,
    pub final_static: StaticResult,
    pub critical_time_s: f64,
    pub peak_von_mises_pa: f64,
    pub max_tensile_principal_pa: f64,
    pub min_compressive_principal_pa: f64,
    pub min_safety_factor: f64,
    pub time_history: Vec<DiffusionStep>,
    pub total_time_ms: f64,
}

#[inline(never)]
fn principal_extrema_pa(st: &StaticResult) -> (f64, f64) {
    let mut max_t = f64::NEG_INFINITY;
    let mut min_c = f64::INFINITY;
    for s in &st.nodal_stresses {
        let p = s.principal_stresses();
        max_t = max_t.max(p[0]);
        min_c = min_c.min(p[2]);
    }
    if !max_t.is_finite() {
        (0.0, 0.0)
    } else {
        (max_t, min_c)
    }
}

/// Solve 3D Fickian Mass Diffusion (`dc/dt - div(D grad c) = 0`) coupled to chemical swelling /
/// intercalation stress (`eps_chem = beta_c * (c - c_ref) * I`), reusing existing scalar FEM and
/// shared-K `solve_static_loadcases`.
#[inline(never)]
pub fn solve_diffusion_stress(
    mesh: &VolumeMesh,
    problem: &DiffusionStressProblem,
) -> Result<DiffusionStressResult> {
    if !(problem.diffusivity_m2_s.is_finite() && problem.diffusivity_m2_s > 0.0) {
        return Err(VoigtError::inv("Diffusivity D must be positive finite"));
    }
    if !(problem.swelling_coeff.is_finite()
        && problem.ref_conc.is_finite()
        && problem.initial_conc.is_finite())
    {
        return Err(VoigtError::inv(
            "Diffusion swelling_coeff, ref_conc, and initial_conc must be finite",
        ));
    }
    problem.structural.material.validate()?;
    let t_total = Timer::now();

    // Map Fickian diffusion onto existing scalar thermal engine: k = D, rho = 1, cp = 1
    let mut diff_mat = problem.structural.material.clone();
    diff_mat.thermal_conductivity = problem.diffusivity_m2_s;
    diff_mat.thermal_conductivity_xyz = None;
    diff_mat.density = 1.0;
    diff_mat.specific_heat = 1.0;
    let mut diff_prob = ThermalProblem::new(diff_mat);
    for bc in &problem.bcs {
        match bc {
            DiffusionBC::FixedConcentration { nodes, value } => {
                diff_prob.bcs.push(ThermalBC::FixedTemp {
                    nodes: nodes.clone(),
                    temp_c: *value,
                });
            }
            DiffusionBC::SpeciesFlux { face_indices, flux } => {
                diff_prob.bcs.push(ThermalBC::HeatFlux {
                    face_indices: face_indices.clone(),
                    flux_w_m2: *flux,
                });
            }
        }
    }

    // Prepare mechanical mesh & material with chemical expansion coefficient beta_c
    let mut base_struct = problem.structural.clone();
    base_struct.material.thermal_expansion = problem.swelling_coeff;
    if base_struct.constraints.is_empty() && base_struct.foundations.is_empty() {
        add_isostatic_321_pins(mesh, &mut base_struct.constraints);
    }
    let mesh_override: Option<VolumeMesh> = if mesh.material_ids.is_some() {
        let mut m2 = mesh.clone();
        for m in &mut m2.materials {
            m.thermal_conductivity = problem.diffusivity_m2_s;
            m.thermal_conductivity_xyz = None;
            m.density = 1.0;
            m.specific_heat = 1.0;
            m.thermal_expansion = problem.swelling_coeff;
        }
        Some(m2)
    } else {
        None
    };
    let work_mesh = mesh_override.as_ref().unwrap_or(mesh);

    let elem_vols: Vec<f64> = {
        let zeros = vec![0.0; work_mesh.num_nodes()];
        let mut vs = Vec::with_capacity(work_mesh.num_elements());
        for elem in &work_mesh.elements {
            let (_, _, v) = element_electric_field_and_joule(elem, &work_mesh.nodes, &zeros, 1.0)?;
            vs.push(v);
        }
        vs
    };

    if let Some(dur) = problem.duration_s {
        if !(dur.is_finite() && dur > 0.0) {
            return Err(VoigtError::inv("Diffusion duration must be positive finite"));
        }
        let n_steps = problem.num_steps.max(4);
        let dt_s = dur / n_steps as f64;
        let (_, snapshots) = solve_thermal_transient_inner(
            work_mesh,
            &diff_prob,
            problem.initial_conc,
            dt_s,
            n_steps,
            0.5,
            true,
        )?;

        let stride = (n_steps / 16).max(1);
        let mut mech_steps: Vec<usize> = (1..=n_steps)
            .filter(|&s| s == 1 || s % stride == 0 || s == n_steps)
            .collect();
        mech_steps.dedup();

        let mut lc_specs = Vec::with_capacity(mech_steps.len());
        for &s in &mech_steps {
            let mut loads = base_struct.loads.clone();
            loads.push(StructuralLoad::ThermalField {
                nodal_temp_c: snapshots[s - 1].clone(),
                ref_temp_c: problem.ref_conc,
            });
            lc_specs.push(LoadcaseSpec {
                name: format!("step_{s}"),
                loads,
                prescribed_displacements: Vec::new(),
            });
        }
        let mut shared_base = base_struct;
        shared_base.loads.clear();
        let env = solve_static_loadcases(work_mesh, &shared_base, &lc_specs)?;

        let mut history = Vec::with_capacity(n_steps);
        let mut max_grad_all = 0.0_f64;
        let mut crit_case_idx = 0usize;
        let mut peak_vm = -1.0_f64;
        let mut m_ptr = 0usize;
        let (mut last_vm, mut last_t, mut last_c, mut last_d) = (0.0, 0.0, 0.0, 0.0);

        for (idx, snap) in snapshots.iter().enumerate() {
            let step = idx + 1;
            let t_s = step as f64 * dt_s;
            let min_c = snap.iter().copied().fold(f64::INFINITY, f64::min);
            let max_c = snap.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let avg_c = volume_weighted_scalar_avg(work_mesh, &elem_vols, snap);
            let mut step_grad = 0.0_f64;
            for elem in &work_mesh.elements {
                let (g, _, _) = element_electric_field_and_joule(elem, &work_mesh.nodes, snap, 1.0)?;
                step_grad = step_grad.max(g.norm());
            }
            max_grad_all = max_grad_all.max(step_grad);
            if m_ptr < mech_steps.len() && mech_steps[m_ptr] == step {
                let sr = &env.cases[m_ptr].result;
                let (mt, mc) = principal_extrema_pa(sr);
                last_vm = sr.max_von_mises * 1e-6;
                last_t = mt * 1e-6;
                last_c = mc * 1e-6;
                last_d = sr.max_displacement * 1e3;
                if sr.max_von_mises > peak_vm {
                    peak_vm = sr.max_von_mises;
                    crit_case_idx = m_ptr;
                }
                m_ptr += 1;
            }
            history.push(DiffusionStep {
                step,
                time_s: t_s,
                min_conc: min_c,
                max_conc: max_c,
                avg_conc: avg_c,
                max_grad: step_grad,
                max_vm_mpa: last_vm,
                max_tensile_mpa: last_t,
                min_compressive_mpa: last_c,
                max_disp_mm: last_d,
            });
        }

        let crit_time_s = mech_steps[crit_case_idx] as f64 * dt_s;
        let peak_static = env.cases[crit_case_idx].result.clone();
        let final_static = env
            .cases
            .last()
            .map(|c| c.result.clone())
            .unwrap_or_else(|| peak_static.clone());
        let (max_t, min_c) = principal_extrema_pa(&peak_static);
        let final_conc = snapshots
            .last()
            .cloned()
            .unwrap_or_else(|| vec![problem.initial_conc; work_mesh.num_nodes()]);
        let (f_min, f_max, f_avg) = history
            .last()
            .map(|h| (h.min_conc, h.max_conc, h.avg_conc))
            .unwrap_or((problem.initial_conc, problem.initial_conc, problem.initial_conc));

        Ok(DiffusionStressResult {
            is_transient: true,
            diffusivity_m2_s: problem.diffusivity_m2_s,
            swelling_coeff: problem.swelling_coeff,
            ref_conc: problem.ref_conc,
            initial_conc: problem.initial_conc,
            duration_s: dur,
            concentrations: final_conc,
            min_conc: f_min,
            max_conc: f_max,
            avg_conc: f_avg,
            total_flux: 0.0,
            max_grad: max_grad_all,
            min_safety_factor: peak_static.min_safety_factor,
            peak_von_mises_pa: peak_static.max_von_mises,
            max_tensile_principal_pa: max_t,
            min_compressive_principal_pa: min_c,
            peak_static,
            final_static,
            critical_time_s: crit_time_s,
            time_history: history,
            total_time_ms: t_total.elapsed_ms(),
        })
    } else {
        let th_res = solve_thermal_steady(work_mesh, &diff_prob)?;
        let conc = th_res.temperatures_c;
        let avg_c = volume_weighted_scalar_avg(work_mesh, &elem_vols, &conc);
        let mut max_grad = 0.0_f64;
        for elem in &work_mesh.elements {
            let (g, _, _) = element_electric_field_and_joule(elem, &work_mesh.nodes, &conc, 1.0)?;
            max_grad = max_grad.max(g.norm());
        }
        base_struct.loads.push(StructuralLoad::ThermalField {
            nodal_temp_c: conc.clone(),
            ref_temp_c: problem.ref_conc,
        });
        let st_res = solve_static(work_mesh, &base_struct)?;
        let (max_t, min_c) = principal_extrema_pa(&st_res);
        Ok(DiffusionStressResult {
            is_transient: false,
            diffusivity_m2_s: problem.diffusivity_m2_s,
            swelling_coeff: problem.swelling_coeff,
            ref_conc: problem.ref_conc,
            initial_conc: problem.initial_conc,
            duration_s: 0.0,
            concentrations: conc,
            min_conc: th_res.min_temp_c,
            max_conc: th_res.max_temp_c,
            avg_conc: avg_c,
            total_flux: th_res.total_heat_conducted_w,
            max_grad,
            min_safety_factor: st_res.min_safety_factor,
            peak_von_mises_pa: st_res.max_von_mises,
            max_tensile_principal_pa: max_t,
            min_compressive_principal_pa: min_c,
            final_static: st_res.clone(),
            peak_static: st_res,
            critical_time_s: 0.0,
            time_history: Vec::new(),
            total_time_ms: t_total.elapsed_ms(),
        })
    }
}
