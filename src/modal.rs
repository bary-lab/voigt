use crate::parallel::Timer;

use crate::amg::AmgPreconditioner;
use crate::element::{
    element_geometric_stiffness, element_structural_mass, element_thermal_matrices,
};
use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::{Vec3, dense_symmetric_eigen};
use crate::mesh::VolumeMesh;
use crate::parallel::parallel_range_map;
use crate::sparse::{CsrMatrix, PcgConfig, SkylineLdlt, TripletBuilder, pcg_solve};
use crate::structural::{
    CompressionSupport, ElasticFoundation, NodeConstraint, StaticProblem, StaticResult,
    StructuralLoad, assemble_foundation_stiffness, assemble_structural_stiffness, solve_static,
};

/// Optional lumped point mass attached to a node (e.g., drone brushless motor, sensor payload).
#[derive(Debug, Clone, Copy)]
pub struct PointMass {
    pub node: usize,
    pub mass_kg: f64,
}

#[derive(Debug, Clone)]
pub struct ModalProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub foundations: Vec<ElasticFoundation>,
    pub point_masses: Vec<PointMass>,
    pub num_modes: usize,
    pub incompatible_modes: bool,
    pub lumped_mass: bool,
    pub tol: f64,
    pub max_iters: usize,
}

impl ModalProblem {
    pub fn new(material: Material, num_modes: usize) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            foundations: Vec::new(),
            point_masses: Vec::new(),
            num_modes: num_modes.max(1),
            incompatible_modes: true,
            lumped_mass: false,
            tol: 1e-6,
            max_iters: 40,
        }
    }

    pub fn fix_nodes(&mut self, nodes: &[usize]) {
        for &n in nodes {
            self.constraints.push(NodeConstraint::fixed_all(n));
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModeShape {
    pub mode_index: usize,
    /// Natural frequency f [Hz].
    pub frequency_hz: f64,
    /// Circular frequency omega [rad/s].
    pub omega_rad_s: f64,
    /// Eigenvalue lambda = omega^2.
    pub eigenvalue: f64,
    /// Normalized nodal displacement mode shape (max magnitude = 1.0).
    pub displacements: Vec<Vec3>,
    /// Scale factor such that `displacements * m_norm_scale` is exact M-orthonormal (phi^T M phi = 1).
    pub m_norm_scale: f64,
    /// Dominant motion axis ("X", "Y", "Z", or "Torsion/Coupled").
    pub dominant_axis: String,
    /// Exact 3-axis modal participation factors [Gamma_x, Gamma_y, Gamma_z] [sqrt(kg)].
    pub participation_factors: [f64; 3],
    /// Exact 3-axis effective modal mass [M_eff_x, M_eff_y, M_eff_z] [kg].
    pub effective_mass_kg: [f64; 3],
    /// Modal effective mass participation ratios [rx, ry, rz] (fraction of total mass).
    pub participation_ratios: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct ModalResult {
    pub modes: Vec<ModeShape>,
    pub total_mass_kg: f64,
    /// Cumulative 3-axis effective modal mass summed across extracted modes [kg].
    pub cumulative_effective_mass_kg: [f64; 3],
    /// Cumulative 3-axis effective modal mass ratio (sum M_eff / M_total).
    pub cumulative_mass_ratios: [f64; 3],
    /// NASA-STD-7002 / ASCE 7 90% cumulative modal mass sufficiency check per axis.
    pub modal_mass_90pct_pass: [bool; 3],
    pub assembly_time_ms: f64,
    pub solve_time_ms: f64,
    pub subspace_iters: usize,
}

#[derive(Debug, Clone)]
pub struct BucklingMode {
    pub mode_index: usize,
    /// Critical load multiplier lambda_cr (buckling occurs at lambda_cr * applied_load).
    pub load_factor: f64,
    pub displacements: Vec<Vec3>,
}

#[derive(Debug, Clone)]
pub struct BucklingResult {
    pub modes: Vec<BucklingMode>,
    pub solve_time_ms: f64,
}

/// Extract the reduced free-DOF submatrix A_ff from full CSR matrix A.
fn extract_free_submatrix(a: &CsrMatrix, dof_to_free: &[Option<usize>], n_free: usize) -> CsrMatrix {
    let mut tb = TripletBuilder::with_capacity(n_free, n_free, a.nnz());
    for (r, slot_r) in dof_to_free.iter().enumerate() {
        let Some(fr) = *slot_r else { continue };
        for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
            let c = a.col_idx[idx];
            if let Some(fc) = dof_to_free[c] {
                let v = a.values[idx];
                if v != 0.0 {
                    tb.add(fr, fc, v);
                }
            }
        }
    }
    tb.build_csr()
}

/// Assemble global structural mass matrix M (consistent or lumped) plus optional point masses.
pub fn assemble_structural_mass(
    mesh: &VolumeMesh,
    mat: &Material,
    lumped: bool,
    point_masses: &[PointMass],
) -> Result<(CsrMatrix, f64)> {
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    let n_elem = mesh.num_elements();

    type MassChunk = Result<(Vec<(usize, usize, f64)>, f64)>;
    let chunks: Vec<MassChunk> = parallel_range_map(n_elem, 64, |lo, hi| {
        let mut triplets = Vec::with_capacity((hi - lo) * if lumped { 30 } else { 192 });
        let mut mass_sum = 0.0;
        for ei in lo..hi {
            let elem = &mesh.elements[ei];
            let mat_e = mesh.material_for_element(ei, mat);
            let (me, vol) = element_structural_mass(elem, &mesh.nodes, mat_e.density, lumped)?;
            mass_sum += mat_e.density * vol;
            let en = elem.nodes();
            let m = en.len();
            if lumped {
                for (a, &na) in en.iter().enumerate() {
                    let val = me[3 * a];
                    if val != 0.0 {
                        triplets.push((3 * na, 3 * na, val));
                        triplets.push((3 * na + 1, 3 * na + 1, val));
                        triplets.push((3 * na + 2, 3 * na + 2, val));
                    }
                }
            } else {
                let dim = 3 * m;
                for (a, &na) in en.iter().enumerate() {
                    for (b, &nb) in en.iter().enumerate() {
                        let val = me[(3 * a) * dim + (3 * b)];
                        if val != 0.0 {
                            triplets.push((3 * na, 3 * nb, val));
                            triplets.push((3 * na + 1, 3 * nb + 1, val));
                            triplets.push((3 * na + 2, 3 * nb + 2, val));
                        }
                    }
                }
            }
        }
        Ok((triplets, mass_sum))
    });

    let mut builder = TripletBuilder::with_capacity(n_dof, n_dof, n_elem * 64);
    let mut total_elem_mass = 0.0;
    for ch in chunks {
        let (t, m_val) = ch?;
        total_elem_mass += m_val;
        builder.extend_from(t);
    }
    let mut extra_mass = 0.0;
    for pm in point_masses {
        if pm.node >= n_nodes || !pm.mass_kg.is_finite() || pm.mass_kg < 0.0 {
            return Err(VoigtError::InvalidInput(format!(
                "Invalid point mass at node {} ({} kg)",
                pm.node, pm.mass_kg
            )));
        }
        extra_mass += pm.mass_kg;
        for d in 0..3 {
            builder.add(3 * pm.node + d, 3 * pm.node + d, pm.mass_kg);
        }
    }
    let total_mass = total_elem_mass + extra_mass;
    Ok((builder.build_csr(), total_mass))
}

/// Reusable solver operator for K_ff^{-1} * y during subspace iteration.
enum LinearOperator {
    Direct(SkylineLdlt),
    AmgPcg(CsrMatrix, Box<AmgPreconditioner>),
}

impl LinearOperator {
    fn build(k_ff: &CsrMatrix) -> Result<Self> {
        if k_ff.nrows <= 26_000 {
            Ok(Self::Direct(SkylineLdlt::factorize(k_ff)?))
        } else {
            let amg = AmgPreconditioner::build(k_ff, 1);
            Ok(Self::AmgPcg(k_ff.clone(), Box::new(amg)))
        }
    }

    fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        match self {
            LinearOperator::Direct(fac) => Ok(fac.solve(rhs)),
            LinearOperator::AmgPcg(k, pre) => {
                let mut x = vec![0.0; k.nrows];
                pcg_solve(
                    k,
                    rhs,
                    &mut x,
                    pre.as_ref(),
                    PcgConfig {
                        tol: 1e-10,
                        max_iters: 4000,
                    },
                )?;
                Ok(x)
            }
        }
    }
}

/// Solve small p x p SPD generalized eigenproblem K_sub * Z = M_sub * Z * Lambda.
/// Returns eigenvalues sorted ascending and M_sub-orthonormal eigenvectors (col-major flat p x p).
fn solve_reduced_spd_eigen(p: usize, k_sub: &[f64], m_sub: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    // Cholesky factorize M_sub = L * L^T (with tiny Tikhonov guard if subspace is near-dependent)
    let mut l = vec![0.0; p * p];
    let mut reg = 0.0;
    for attempt in 0..5 {
        l.fill(0.0);
        let mut ok = true;
        for i in 0..p {
            for j in 0..=i {
                let mut sum = m_sub[i * p + j];
                if i == j {
                    sum += reg;
                }
                for k in 0..j {
                    sum -= l[i * p + k] * l[j * p + k];
                }
                if i == j {
                    if sum <= 1e-22 || !sum.is_finite() {
                        ok = false;
                        break;
                    }
                    l[i * p + j] = sum.sqrt();
                } else {
                    l[i * p + j] = sum / l[j * p + j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            break;
        }
        reg = if attempt == 0 { 1e-14 } else { reg * 100.0 };
        if attempt == 4 {
            return Err(VoigtError::sing("Reduced mass matrix became singular during modal subspace iteration"));
        }
    }

    // Compute L^{-1} (lower triangular)
    let mut l_inv = vec![0.0; p * p];
    for col in 0..p {
        for row in col..p {
            let mut sum = if row == col { 1.0 } else { 0.0 };
            for k in col..row {
                sum -= l[row * p + k] * l_inv[k * p + col];
            }
            l_inv[row * p + col] = sum / l[row * p + row];
        }
    }

    // Standard symmetric matrix S = L^{-1} * K_sub * L^{-T}
    let mut tmp = vec![0.0; p * p];
    for (i, (li_row, tmp_row)) in l_inv.chunks_exact(p).zip(tmp.chunks_exact_mut(p)).enumerate() {
        for (j, slot) in tmp_row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (k, &lik) in li_row.iter().enumerate().take(i + 1) {
                sum += lik * k_sub[k * p + j];
            }
            *slot = sum;
        }
    }
    let mut s = vec![0.0; p * p];
    for (i, tmp_row) in tmp.chunks_exact(p).enumerate() {
        for (j, lj_row) in l_inv.chunks_exact(p).enumerate().skip(i) {
            let sum: f64 = tmp_row
                .iter()
                .zip(lj_row.iter())
                .take(j + 1)
                .map(|(&a, &b)| a * b)
                .sum();
            s[i * p + j] = sum;
            s[j * p + i] = sum;
        }
    }

    let (evals, w_vecs) = dense_symmetric_eigen(p, s);
    // Back-transform Z = L^{-T} * W
    let mut z = vec![0.0; p * p];
    for (row, z_row) in z.chunks_exact_mut(p).enumerate() {
        for (col, slot) in z_row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (li_k, w_k) in l_inv.chunks_exact(p).zip(w_vecs.chunks_exact(p)).skip(row) {
                sum += li_k[row] * w_k[col];
            }
            *slot = sum;
        }
    }
    Ok((evals, z))
}

/// Deterministic LCG pseudo-random subspace initializer (reproducible across runs).
fn init_subspace_vectors(n_free: usize, p: usize, m_diag: &[f64]) -> Vec<Vec<f64>> {
    let mut state: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_f64 = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 / ((1u64 << 53) as f64);
        bits * 2.0 - 1.0
    };

    let mut q = Vec::with_capacity(p);
    for col in 0..p {
        let mut v = vec![0.0; n_free];
        for (i, slot) in v.iter_mut().enumerate() {
            let scale = if m_diag[i] > 1e-24 {
                1.0 / m_diag[i].sqrt()
            } else {
                1.0
            };
            // Mix low-frequency trigonometric waves + deterministic random perturbation
            let wave = if col < 6 {
                let phase = std::f64::consts::PI * ((col + 1) as f64) * (i as f64 + 1.0)
                    / (n_free as f64 + 1.0);
                phase.sin()
            } else {
                0.0
            };
            *slot = (wave + 0.35 * next_f64()) * scale;
        }
        // Normalize L2
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
        for x in &mut v {
            *x /= norm;
        }
        q.push(v);
    }
    q
}

/// Specification for Pre-Stressed / Stress-Stiffened Modal Analysis:
/// `(K_0 + K_sigma(sigma_0)) * phi = omega^2 * M * phi`.
#[derive(Debug, Clone)]
pub struct PrestressedModalProblem {
    pub modal: ModalProblem,
    pub preload_loads: Vec<StructuralLoad>,
    pub compression_supports: Vec<CompressionSupport>,
}

/// Complete output of a Pre-Stressed / Stress-Stiffened Modal solve comparing base vs loaded frequencies.
#[derive(Debug, Clone)]
pub struct PrestressedModalResult {
    pub preload_static: StaticResult,
    pub base_modal: ModalResult,
    pub prestressed_modal: ModalResult,
    pub base_frequencies_hz: Vec<f64>,
    pub prestressed_frequencies_hz: Vec<f64>,
    pub frequency_shift_pct: Vec<f64>,
    pub total_time_ms: f64,
}

/// Solve 3D Modal Eigenvalue problem K * phi = omega^2 * M * phi using Bathe's Inverse Subspace Iteration.
pub fn solve_modal(mesh: &VolumeMesh, problem: &ModalProblem) -> Result<ModalResult> {
    mesh.validate_materials(&problem.material)?;
    let t0 = Timer::now();
    let (k_struct, _vol) =
        assemble_structural_stiffness(mesh, &problem.material, problem.incompatible_modes, None)?;
    let (k_found, found_dofs, _) = assemble_foundation_stiffness(mesh, &problem.foundations)?;
    let k_full = if problem.foundations.is_empty() {
        k_struct
    } else {
        k_struct.add_scaled(1.0, &k_found, 1.0)
    };
    let (m_full, total_mass) = assemble_structural_mass(
        mesh,
        &problem.material,
        problem.lumped_mass,
        &problem.point_masses,
    )?;
    solve_modal_with_matrices(
        mesh,
        problem,
        &k_full,
        &m_full,
        &found_dofs,
        total_mass,
        t0.elapsed_ms(),
    )
}

/// One speed slice in a 3D Rotordynamics Campbell Diagram sweep.
#[derive(Debug, Clone)]
pub struct CampbellSpeedPoint {
    pub rpm: f64,
    pub omega_rad_s: f64,
    pub frequencies_hz: Vec<f64>,
}

/// Detected 1X or 2X synchronous critical speed intersection on the Campbell Diagram.
#[derive(Debug, Clone)]
pub struct CriticalSpeed {
    pub mode_index: usize,
    pub engine_order: u8,
    pub critical_rpm: f64,
    pub frequency_hz: f64,
}

/// Problem specification for 3D Rotordynamics Campbell Diagram & Critical Speed Analysis.
#[derive(Debug, Clone)]
pub struct CampbellProblem {
    pub modal: ModalProblem,
    pub axis: Vec3,
    pub origin: Vec3,
    pub rpm_min: f64,
    pub rpm_max: f64,
    pub steps: usize,
    pub operating_rpm: Option<f64>,
    pub include_stress_stiffening: bool,
    pub include_spin_softening: bool,
    pub preload_loads: Vec<StructuralLoad>,
}

impl CampbellProblem {
    pub fn new(material: Material, num_modes: usize, axis: Vec3, rpm_max: f64) -> Self {
        Self {
            modal: ModalProblem::new(material, num_modes),
            axis,
            origin: Vec3::ZERO,
            rpm_min: 0.0,
            rpm_max,
            steps: 6,
            operating_rpm: None,
            include_stress_stiffening: true,
            include_spin_softening: true,
            preload_loads: Vec::new(),
        }
    }
}

/// Complete 3D Rotordynamics Campbell Diagram & Critical Speed Separation Margin Report.
#[derive(Debug, Clone)]
pub struct CampbellResult {
    pub axis: Vec3,
    pub origin: Vec3,
    pub rpm_min: f64,
    pub rpm_max: f64,
    pub operating_rpm: Option<f64>,
    pub speed_points: Vec<CampbellSpeedPoint>,
    pub critical_speeds: Vec<CriticalSpeed>,
    pub min_separation_margin_pct: Option<f64>,
    pub nearest_critical_rpm: Option<f64>,
    pub nearest_critical_order: Option<u8>,
    pub critical_speed_risk: bool,
    pub base_modal: ModalResult,
    pub total_mass_kg: f64,
    pub total_time_ms: f64,
}

#[inline(never)]
fn assemble_geometric_stiffness_csr(
    mesh: &VolumeMesh,
    elem_stresses: &[crate::math::StressTensor],
) -> Result<CsrMatrix> {
    let n_dof = 3 * mesh.num_nodes();
    let mut kg_builder = TripletBuilder::with_capacity(n_dof, n_dof, mesh.num_elements() * 128);
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let kg = element_geometric_stiffness(elem, &mesh.nodes, &elem_stresses[ei])?;
        let en = elem.nodes();
        let dim = 3 * en.len();
        for (a, &na) in en.iter().enumerate() {
            for (b, &nb) in en.iter().enumerate() {
                for ia in 0..3 {
                    for ib in 0..3 {
                        let v = kg[(3 * a + ia) * dim + (3 * b + ib)];
                        if v != 0.0 {
                            kg_builder.add(3 * na + ia, 3 * nb + ib, v);
                        }
                    }
                }
            }
        }
    }
    Ok(kg_builder.build_csr())
}

/// Build exact 3D spin-softening matrix M_perp from scalar-block mass matrix M and unit spin axis a:
///   (M_perp)_{ab} = m_{ab} * (I_3 - a * a^T)
#[inline(never)]
fn assemble_spin_softening_mass(m_full: &CsrMatrix, axis_unit: Vec3) -> CsrMatrix {
    let n_dof = m_full.nrows;
    let a = axis_unit.to_array();
    let mut p_perp = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            p_perp[i][j] = (if i == j { 1.0 } else { 0.0 }) - a[i] * a[j];
        }
    }
    let mut bld = TripletBuilder::with_capacity(n_dof, n_dof, m_full.nnz());
    for node_a in 0..(n_dof / 3) {
        let r0 = 3 * node_a;
        let rng = m_full.row_ptr[r0]..m_full.row_ptr[r0 + 1];
        for (&col, &m_ab) in m_full.col_idx[rng.clone()]
            .iter()
            .zip(m_full.values[rng].iter())
        {
            if col % 3 != 0 || m_ab == 0.0 {
                continue;
            }
            let c0 = col;
            for (i, row_p) in p_perp.iter().enumerate() {
                for (j, &pij) in row_p.iter().enumerate() {
                    let v = m_ab * pij;
                    if v.abs() > 1e-30 {
                        bld.add(r0 + i, c0 + j, v);
                    }
                }
            }
        }
    }
    bld.build_csr()
}

/// Solve 3D Rotordynamics Campbell Diagram `(K_0 + (Omega/Omega_ref)^2 K_G - Omega^2 M_perp) phi = omega^2 M phi`
/// with ONE reference centrifugal prestress solve, exact Southwell-quadratic 1X/2X critical speed crossings,
/// and API 617 +-15% separation margin auditing.
#[inline(never)]
pub fn solve_campbell(mesh: &VolumeMesh, problem: &CampbellProblem) -> Result<CampbellResult> {
    mesh.validate_materials(&problem.modal.material)?;
    if !(problem.rpm_min.is_finite()
        && problem.rpm_max.is_finite()
        && problem.rpm_min >= 0.0
        && problem.rpm_max > problem.rpm_min)
    {
        return Err(VoigtError::inv(
            "Campbell diagram requires finite 0 <= rpm_min < rpm_max",
        ));
    }
    let axis_unit = problem.axis.normalized();
    if axis_unit.norm() < 0.5 {
        return Err(VoigtError::inv("Campbell spin axis cannot be zero"));
    }

    let t_total = Timer::now();
    let t_asm = Timer::now();
    let (k_struct, _vol) = assemble_structural_stiffness(
        mesh,
        &problem.modal.material,
        problem.modal.incompatible_modes,
        None,
    )?;
    let (k_found, found_dofs, _) = assemble_foundation_stiffness(mesh, &problem.modal.foundations)?;
    let k0_full = if problem.modal.foundations.is_empty() {
        k_struct
    } else {
        k_struct.add_scaled(1.0, &k_found, 1.0)
    };
    let (m_full, total_mass) = assemble_structural_mass(
        mesh,
        &problem.modal.material,
        problem.modal.lumped_mass,
        &problem.modal.point_masses,
    )?;

    // ONE reference centrifugal static solve at omega_ref to obtain K_G(omega_ref)!
    let omega_ref = (problem.rpm_max * std::f64::consts::TAU / 60.0).max(100.0);
    let kg_ref_opt = if problem.include_stress_stiffening {
        let mut st_prob = StaticProblem::new(problem.modal.material.clone());
        st_prob.constraints = problem.modal.constraints.clone();
        st_prob.foundations = problem.modal.foundations.clone();
        st_prob.loads = problem.preload_loads.clone();
        st_prob.loads.push(StructuralLoad::Centrifugal {
            omega_rad_s: omega_ref,
            axis: axis_unit,
            origin: problem.origin,
        });
        st_prob.incompatible_modes = problem.modal.incompatible_modes;
        let ref_static = solve_static(mesh, &st_prob)?;
        Some(assemble_geometric_stiffness_csr(
            mesh,
            &ref_static.element_stresses,
        )?)
    } else {
        None
    };

    let m_perp_opt = if problem.include_spin_softening {
        Some(assemble_spin_softening_mass(&m_full, axis_unit))
    } else {
        None
    };
    let asm_ms = t_asm.elapsed_ms();

    // Free-DOF index map for fast shifted eigen-solves across all speed points
    let n_dof = 3 * mesh.num_nodes();
    let mut is_fixed = vec![false; n_dof];
    for c in &problem.modal.constraints {
        for ax in 0..3 {
            if c.mask[ax] {
                is_fixed[3 * c.node + ax] = true;
            }
        }
    }
    let mut dof_to_free = vec![None; n_dof];
    let mut n_free = 0usize;
    for (dof, &fix) in is_fixed.iter().enumerate() {
        if !fix {
            dof_to_free[dof] = Some(n_free);
            n_free += 1;
        }
    }
    if n_free == 0 {
        return Err(VoigtError::inv("Campbell analysis has 0 free DOFs"));
    }
    let req_modes = problem.modal.num_modes.min(n_free).max(1);
    let m_ff = extract_free_submatrix(&m_full, &dof_to_free, n_free);

    let n_steps = problem.steps.max(2);
    let mut speed_points = Vec::with_capacity(n_steps + 1);
    let mut base_modal_opt = None;

    for s_idx in 0..=n_steps {
        let frac = s_idx as f64 / n_steps as f64;
        let rpm = problem.rpm_min + frac * (problem.rpm_max - problem.rpm_min);
        let omega = rpm * std::f64::consts::TAU / 60.0;
        let omega2 = omega * omega;

        let mut k_eff = k0_full.clone();
        if let Some(ref kg_ref) = kg_ref_opt {
            let scale = (omega / omega_ref) * (omega / omega_ref);
            if scale > 0.0 {
                k_eff = k_eff.add_scaled(1.0, kg_ref, scale);
            }
        }
        if let Some(ref mp) = m_perp_opt {
            if omega2 > 0.0 {
                k_eff = k_eff.add_scaled(1.0, mp, -omega2);
            }
        }

        if s_idx == 0 {
            let bm = solve_modal_with_matrices(
                mesh,
                &problem.modal,
                &k_eff,
                &m_full,
                &found_dofs,
                total_mass,
                asm_ms,
            )?;
            let freqs: Vec<f64> = bm.modes.iter().map(|m| m.frequency_hz).collect();
            speed_points.push(CampbellSpeedPoint {
                rpm,
                omega_rad_s: omega,
                frequencies_hz: freqs,
            });
            base_modal_opt = Some(bm);
        } else {
            // Positive spectral shift guarantees SPD K_shifted even near/past spin-softening divergence!
            let shift = if problem.include_spin_softening && omega2 > 0.0 {
                1.5 * omega2
            } else {
                0.0
            };
            let k_shifted_full = if shift > 0.0 {
                k_eff.add_scaled(1.0, &m_full, shift)
            } else {
                k_eff
            };
            let k_ff = extract_free_submatrix(&k_shifted_full, &dof_to_free, n_free);
            let (evals_shifted, _, _) = solve_spd_bathe_subspace(
                &k_ff,
                &m_ff,
                req_modes,
                problem.modal.tol,
                problem.modal.max_iters,
            )?;
            let freqs: Vec<f64> = evals_shifted
                .iter()
                .take(req_modes)
                .map(|&lam| (lam - shift).max(0.0).sqrt() / std::f64::consts::TAU)
                .collect();
            speed_points.push(CampbellSpeedPoint {
                rpm,
                omega_rad_s: omega,
                frequencies_hz: freqs,
            });
        }
    }

    // Exact Southwell-quadratic intersection with 1X (f = RPM/60) & 2X (f = 2*RPM/60) excitation rays
    let mut critical_speeds = Vec::new();
    for mode_k in 0..req_modes {
        for &order in &[1u8, 2u8] {
            let slope = order as f64 / 60.0;
            let slope2 = slope * slope;
            for w in speed_points.windows(2) {
                let (ra, rb) = (w[0].rpm, w[1].rpm);
                let (fa, fb) = (
                    w[0].frequencies_hz.get(mode_k).copied().unwrap_or(0.0),
                    w[1].frequencies_hz.get(mode_k).copied().unwrap_or(0.0),
                );
                let ga = fa - slope * ra;
                let gb = fb - slope * rb;
                if ga.abs() < 1e-12 && ra > 0.0 {
                    critical_speeds.push(CriticalSpeed {
                        mode_index: mode_k + 1,
                        engine_order: order,
                        critical_rpm: ra,
                        frequency_hz: fa,
                    });
                    break;
                }
                if ga * gb <= 0.0 && (ga - gb).abs() > 1e-12 {
                    // Exact Southwell f^2(r^2) linear interpolation: exact when omega^2 = omega0^2 + c*Omega^2!
                    let dr2 = rb * rb - ra * ra;
                    let s_quad = if dr2 > 1e-12 {
                        (fb * fb - fa * fa) / dr2
                    } else {
                        0.0
                    };
                    let denom = slope2 - s_quad;
                    let rpm_c = if denom.abs() > 1e-18 {
                        let r2 = (fa * fa - s_quad * ra * ra) / denom;
                        if r2 >= ra * ra - 1e-6 && r2 <= rb * rb + 1e-6 {
                            r2.max(0.0).sqrt().clamp(ra, rb)
                        } else {
                            ra + (ga / (ga - gb)) * (rb - ra)
                        }
                    } else {
                        ra + (ga / (ga - gb)) * (rb - ra)
                    };
                    if rpm_c > 1e-6 {
                        critical_speeds.push(CriticalSpeed {
                            mode_index: mode_k + 1,
                            engine_order: order,
                            critical_rpm: rpm_c,
                            frequency_hz: slope * rpm_c,
                        });
                        break;
                    }
                }
            }
        }
    }
    crate::math::compact_sort_by(&mut critical_speeds, |a, b| {
        a.critical_rpm.total_cmp(&b.critical_rpm)
    });

    let (min_separation_margin_pct, nearest_critical_rpm, nearest_critical_order, critical_speed_risk) =
        if let Some(op_rpm) = problem.operating_rpm.filter(|&r| r > 1e-6) {
            let mut best_margin = f64::INFINITY;
            let mut best_rpm = None;
            let mut best_ord = None;
            for cs in &critical_speeds {
                let m = ((op_rpm - cs.critical_rpm).abs() / op_rpm) * 100.0;
                if m < best_margin {
                    best_margin = m;
                    best_rpm = Some(cs.critical_rpm);
                    best_ord = Some(cs.engine_order);
                }
            }
            if best_rpm.is_some() {
                (Some(best_margin), best_rpm, best_ord, best_margin < 15.0)
            } else {
                (None, None, None, false)
            }
        } else {
            (None, None, None, false)
        };

    let base_modal = base_modal_opt
        .ok_or_else(|| VoigtError::inv("Campbell sweep produced no base modal result"))?;

    Ok(CampbellResult {
        axis: axis_unit,
        origin: problem.origin,
        rpm_min: problem.rpm_min,
        rpm_max: problem.rpm_max,
        operating_rpm: problem.operating_rpm,
        speed_points,
        critical_speeds,
        min_separation_margin_pct,
        nearest_critical_rpm,
        nearest_critical_order,
        critical_speed_risk,
        base_modal,
        total_mass_kg: total_mass,
        total_time_ms: t_total.elapsed_ms(),
    })
}

/// Solve 3D Pre-Stressed / Stress-Stiffened Modal Analysis:
/// 1) Solve static preload -> stress field `sigma_0`;
/// 2) Assemble geometric stress-stiffness `K_sigma(sigma_0)`;
/// 3) Solve BOTH unstressed (`K_0`) and stress-stiffened (`K_0 + K_sigma`) natural frequencies!
pub fn solve_prestressed_modal(
    mesh: &VolumeMesh,
    problem: &PrestressedModalProblem,
) -> Result<PrestressedModalResult> {
    mesh.validate_materials(&problem.modal.material)?;
    let t_total = Timer::now();
    // 1. Solve static preload state
    let mut static_prob = StaticProblem::new(problem.modal.material.clone());
    static_prob.constraints = problem.modal.constraints.clone();
    static_prob.foundations = problem.modal.foundations.clone();
    static_prob.compression_supports = problem.compression_supports.clone();
    static_prob.loads = problem.preload_loads.clone();
    static_prob.incompatible_modes = problem.modal.incompatible_modes;
    let preload_static = solve_static(mesh, &static_prob)?;

    // 2. Assemble elastic stiffness K_0 (+ elastic foundation), consistent mass M, and geometric stress-stiffness K_sigma
    let t_asm = Timer::now();
    let (k_struct, _vol) = assemble_structural_stiffness(
        mesh,
        &problem.modal.material,
        problem.modal.incompatible_modes,
        None,
    )?;
    let (k_found, found_dofs, _) = assemble_foundation_stiffness(mesh, &problem.modal.foundations)?;
    let k0_full = if problem.modal.foundations.is_empty() {
        k_struct
    } else {
        k_struct.add_scaled(1.0, &k_found, 1.0)
    };
    let (m_full, total_mass) = assemble_structural_mass(
        mesh,
        &problem.modal.material,
        problem.modal.lumped_mass,
        &problem.modal.point_masses,
    )?;

    let kg_full = assemble_geometric_stiffness_csr(mesh, &preload_static.element_stresses)?;
    let k_eff_full = k0_full.add_scaled(1.0, &kg_full, 1.0);
    let asm_ms = t_asm.elapsed_ms();

    // 3. Solve base (unstressed) and pre-stressed eigenproblems
    let base_modal = solve_modal_with_matrices(
        mesh,
        &problem.modal,
        &k0_full,
        &m_full,
        &found_dofs,
        total_mass,
        asm_ms,
    )?;
    let prestressed_modal = solve_modal_with_matrices(
        mesh,
        &problem.modal,
        &k_eff_full,
        &m_full,
        &found_dofs,
        total_mass,
        asm_ms,
    )
    .map_err(|e| {
        VoigtError::SingularMatrix(format!(
            "Pre-stressed modal stiffness (K0 + K_sigma) failed (compressive preload may exceed buckling load): {e}"
        ))
    })?;

    let base_frequencies_hz: Vec<f64> = base_modal.modes.iter().map(|m| m.frequency_hz).collect();
    let prestressed_frequencies_hz: Vec<f64> = prestressed_modal
        .modes
        .iter()
        .map(|m| m.frequency_hz)
        .collect();
    let frequency_shift_pct: Vec<f64> = base_frequencies_hz
        .iter()
        .zip(prestressed_frequencies_hz.iter())
        .map(|(&fb, &fp)| {
            if fb > 1e-9 {
                (fp - fb) / fb * 100.0
            } else {
                0.0
            }
        })
        .collect();

    Ok(PrestressedModalResult {
        preload_static,
        base_modal,
        prestressed_modal,
        base_frequencies_hz,
        prestressed_frequencies_hz,
        frequency_shift_pct,
        total_time_ms: t_total.elapsed_ms(),
    })
}

/// Shared Bathe inverse subspace iteration for any SPD generalized eigenproblem `K * phi = lam * M * phi`.
fn solve_spd_bathe_subspace(
    k_ff: &CsrMatrix,
    m_ff: &CsrMatrix,
    req_modes: usize,
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>, usize)> {
    let n_free = k_ff.nrows;
    let p = (req_modes + 6).max(2 * req_modes).min(n_free);

    let k_op = LinearOperator::build(k_ff)?;
    let m_diag = m_ff.diagonal();
    let mut q = init_subspace_vectors(n_free, p, &m_diag);
    let mut prev_evals = vec![0.0; req_modes];
    let mut evals = vec![0.0; p];
    let mut iters_done = 0usize;

    for iter in 1..=max_iters {
        iters_done = iter;
        let mut y_cols = Vec::with_capacity(p);
        let mut x_cols = Vec::with_capacity(p);
        let mut mx_cols = Vec::with_capacity(p);
        for q_col in &q {
            let mut y = m_ff.mul_vec(q_col);
            let mut x = k_op.solve(&y)?;
            let mut mx = m_ff.mul_vec(&x);
            let m_norm_sq: f64 = x.iter().zip(mx.iter()).map(|(&a, &b)| a * b).sum();
            let scale = if m_norm_sq > 1e-300 {
                1.0 / m_norm_sq.sqrt()
            } else {
                let l2 = x.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-300);
                1.0 / l2
            };
            for ((xi, yi), mxi) in x.iter_mut().zip(y.iter_mut()).zip(mx.iter_mut()) {
                *xi *= scale;
                *yi *= scale;
                *mxi *= scale;
            }
            y_cols.push(y);
            x_cols.push(x);
            mx_cols.push(mx);
        }

        let mut k_sub = vec![0.0; p * p];
        let mut m_sub = vec![0.0; p * p];
        for (i, x_i) in x_cols.iter().enumerate() {
            for j in i..p {
                let mut kij = 0.0;
                let mut mij = 0.0;
                for ((&xr, &yr), &mxr) in x_i.iter().zip(y_cols[j].iter()).zip(mx_cols[j].iter()) {
                    kij += xr * yr;
                    mij += xr * mxr;
                }
                k_sub[i * p + j] = kij;
                k_sub[j * p + i] = kij;
                m_sub[i * p + j] = mij;
                m_sub[j * p + i] = mij;
            }
        }

        let (new_evals, z) = solve_reduced_spd_eigen(p, &k_sub, &m_sub)?;
        evals = new_evals;

        let mut next_q = vec![vec![0.0; n_free]; p];
        for (col, nq) in next_q.iter_mut().enumerate() {
            for (k, xk) in x_cols.iter().enumerate() {
                let z_kc = z[k * p + col];
                for (dst, &xv) in nq.iter_mut().zip(xk.iter()) {
                    *dst += xv * z_kc;
                }
            }
        }
        q = next_q;

        if iter >= 2 {
            let max_rel = evals
                .iter()
                .zip(prev_evals.iter())
                .take(req_modes)
                .map(|(&ev, &pev)| (ev - pev).abs() / ev.abs().max(1e-12))
                .fold(0.0_f64, f64::max);
            if max_rel < tol {
                break;
            }
        }
        prev_evals.copy_from_slice(&evals[..req_modes]);
    }

    Ok((evals, q, iters_done))
}

fn solve_modal_with_matrices(
    mesh: &VolumeMesh,
    problem: &ModalProblem,
    k_full: &CsrMatrix,
    m_full: &CsrMatrix,
    foundation_dofs: &[usize],
    total_mass: f64,
    assembly_time_ms: f64,
) -> Result<ModalResult> {
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;

    let mut is_fixed = vec![false; n_dof];
    for c in &problem.constraints {
        if c.node >= n_nodes {
            return Err(VoigtError::inv("Constraint node out of range"));
        }
        for axis in 0..3 {
            if c.mask[axis] {
                is_fixed[3 * c.node + axis] = true;
            }
        }
    }
    let mut check_dofs: Vec<usize> = is_fixed
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| if f { Some(i) } else { None })
        .collect();
    check_dofs.extend_from_slice(foundation_dofs);
    k_full.check_constraint_sufficiency(3, &check_dofs)?;

    let mut free_to_dof = Vec::new();
    let mut dof_to_free = vec![None; n_dof];
    for (dof, &fix) in is_fixed.iter().enumerate() {
        if !fix {
            dof_to_free[dof] = Some(free_to_dof.len());
            free_to_dof.push(dof);
        }
    }
    let n_free = free_to_dof.len();
    if n_free == 0 {
        return Err(VoigtError::inv("All DOFs are constrained; no free vibration modes exist"));
    }

    let k_ff = extract_free_submatrix(k_full, &dof_to_free, n_free);
    let m_ff = extract_free_submatrix(m_full, &dof_to_free, n_free);

    let t1 = Timer::now();
    let req_modes = problem.num_modes.min(n_free);
    let (evals, q, iters_done) =
        solve_spd_bathe_subspace(&k_ff, &m_ff, req_modes, problem.tol, problem.max_iters)?;
    let solve_time_ms = t1.elapsed_ms();

    // Build rigid-body unit translation vectors (r_x, r_y, r_z) in full DOF space so consistent
    // mass M_fd boundary coupling is captured exactly: Gamma_{k,d} = phi_k^T M_full r_d.
    let mut m_rigid_full = [vec![0.0; n_dof], vec![0.0; n_dof], vec![0.0; n_dof]];
    for dir in 0..3 {
        let mut r_full = vec![0.0; n_dof];
        for i in 0..n_nodes {
            r_full[3 * i + dir] = 1.0;
        }
        m_full.spmv(&r_full, &mut m_rigid_full[dir]);
    }

    let mut modes = Vec::with_capacity(req_modes);
    let mut cum_eff_mass = [0.0; 3];
    for m_idx in 0..req_modes {
        let lam = evals[m_idx].max(0.0);
        let omega = lam.sqrt();
        let freq = omega / (2.0 * std::f64::consts::PI);

        // Exact modal participation factor Gamma_{k,d} and effective modal mass M_eff = Gamma^2
        let phi = &q[m_idx];
        let mut gammas = [0.0; 3];
        let mut eff_mass = [0.0; 3];
        let mut ratios = [0.0; 3];
        for dir in 0..3 {
            let gamma: f64 = phi
                .iter()
                .zip(free_to_dof.iter())
                .map(|(&a, &dof)| a * m_rigid_full[dir][dof])
                .sum();
            let me = gamma * gamma;
            gammas[dir] = gamma;
            eff_mass[dir] = me;
            ratios[dir] = me / total_mass.max(1e-30);
            cum_eff_mass[dir] += me;
        }

        // Expand to nodal Vec3 and normalize max displacement magnitude to 1.0
        let mut disp = vec![Vec3::ZERO; n_nodes];
        let mut max_mag = 0.0_f64;
        let mut sum_sq = [0.0_f64; 3];
        for (&val, &dof) in phi.iter().zip(free_to_dof.iter()) {
            let node = dof / 3;
            let axis = dof % 3;
            match axis {
                0 => disp[node].x = val,
                1 => disp[node].y = val,
                _ => disp[node].z = val,
            }
            sum_sq[axis] += val * val;
        }
        for d in &disp {
            max_mag = max_mag.max(d.norm());
        }
        if max_mag > 1e-30 {
            for d in &mut disp {
                *d = *d * (1.0 / max_mag);
            }
        }
        let tot_e = (sum_sq[0] + sum_sq[1] + sum_sq[2]).max(1e-30);
        // Detect torsional twist around X/Y/Z axis via antisymmetric cross-section angular momentum
        let bb = mesh.bbox();
        let center = bb.center();
        let mut twist_x = 0.0;
        let mut bend_y_net = 0.0;
        let mut abs_y_sum = 0.0;
        let mut twist_denom = 0.0;
        for (p, d) in mesh.nodes.iter().zip(disp.iter()) {
            let dz = p.z - center.z;
            let dy = p.y - center.y;
            let r_yz = (dy * dy + dz * dz).sqrt();
            twist_x += dz * d.y - dy * d.z;
            twist_denom += r_yz * (d.y * d.y + d.z * d.z).sqrt();
            bend_y_net += d.y;
            abs_y_sum += d.y.abs();
        }
        let twist_ratio = twist_x.abs() / twist_denom.max(1e-30);
        let y_antisym = bend_y_net.abs() / abs_y_sum.max(1e-30);
        let dominant_axis = if twist_ratio > 0.45 && y_antisym < 0.25 {
            "Torsion".to_string()
        } else if sum_sq[0] / tot_e > 0.65 {
            "X-Bending/Axial".to_string()
        } else if sum_sq[1] / tot_e > 0.65 {
            "Y-Bending".to_string()
        } else if sum_sq[2] / tot_e > 0.65 {
            "Z-Bending".to_string()
        } else {
            "Torsion/Coupled".to_string()
        };

        modes.push(ModeShape {
            mode_index: m_idx + 1,
            frequency_hz: freq,
            omega_rad_s: omega,
            eigenvalue: lam,
            displacements: disp,
            m_norm_scale: max_mag,
            dominant_axis,
            participation_factors: gammas,
            effective_mass_kg: eff_mass,
            participation_ratios: ratios,
        });
    }

    let inv_m = 1.0 / total_mass.max(1e-30);
    let cumulative_mass_ratios = [
        cum_eff_mass[0] * inv_m,
        cum_eff_mass[1] * inv_m,
        cum_eff_mass[2] * inv_m,
    ];
    let modal_mass_90pct_pass = [
        cumulative_mass_ratios[0] >= 0.90,
        cumulative_mass_ratios[1] >= 0.90,
        cumulative_mass_ratios[2] >= 0.90,
    ];

    Ok(ModalResult {
        modes,
        total_mass_kg: total_mass,
        cumulative_effective_mass_kg: cum_eff_mass,
        cumulative_mass_ratios,
        modal_mass_90pct_pass,
        assembly_time_ms,
        solve_time_ms,
        subspace_iters: iters_done,
    })
}

/// Linear Elastic Buckling analysis: solves static preload K*u0 = F, builds geometric stiffness K_G(sigma0),
/// then extracts the lowest positive critical buckling load multipliers of K * phi = lambda * (-K_G) * phi.
pub fn solve_buckling(
    mesh: &VolumeMesh,
    material: Material,
    constraints: Vec<NodeConstraint>,
    loads: Vec<StructuralLoad>,
    num_modes: usize,
) -> Result<BucklingResult> {
    let t0 = Timer::now();
    let mut static_prob = StaticProblem::new(material.clone());
    static_prob.constraints = constraints.clone();
    static_prob.loads = loads;
    let preload = solve_static(mesh, &static_prob)?;

    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    let (k_full, _) = assemble_structural_stiffness(mesh, &material, true, None)?;

    // Assemble geometric stiffness S_G = -K_G so compressive stresses produce positive eigenvalues!
    let mut sg_builder = TripletBuilder::with_capacity(n_dof, n_dof, mesh.num_elements() * 128);
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let kg = element_geometric_stiffness(elem, &mesh.nodes, &preload.element_stresses[ei])?;
        let en = elem.nodes();
        let dim = 3 * en.len();
        for (a, &na) in en.iter().enumerate() {
            for (b, &nb) in en.iter().enumerate() {
                for ia in 0..3 {
                    for ib in 0..3 {
                        let v = -kg[(3 * a + ia) * dim + (3 * b + ib)];
                        if v != 0.0 {
                            sg_builder.add(3 * na + ia, 3 * nb + ib, v);
                        }
                    }
                }
            }
        }
    }
    let sg_full = sg_builder.build_csr();

    let mut is_fixed = vec![false; n_dof];
    for c in &constraints {
        for axis in 0..3 {
            if c.mask[axis] {
                is_fixed[3 * c.node + axis] = true;
            }
        }
    }
    let mut free_to_dof = Vec::new();
    let mut dof_to_free = vec![None; n_dof];
    for (dof, &fix) in is_fixed.iter().enumerate() {
        if !fix {
            dof_to_free[dof] = Some(free_to_dof.len());
            free_to_dof.push(dof);
        }
    }
    let n_free = free_to_dof.len();
    let k_ff = extract_free_submatrix(&k_full, &dof_to_free, n_free);
    let sg_ff = extract_free_submatrix(&sg_full, &dof_to_free, n_free);
    let k_op = LinearOperator::build(&k_ff)?;

    // Subspace iteration on symmetric operator A = K^{-1} (-K_G) with K-inner product:
    // K-orthonormal basis V: V^T K V = I, H = V^T (-K_G) V -> largest positive eigenvalues of H are 1/lambda_cr!
    let req = num_modes.max(1).min(n_free);
    let p = (req + 6).max(2 * req).min(n_free);
    let mut q = init_subspace_vectors(n_free, p, &vec![1.0; n_free]);
    let mut mu_vals = vec![0.0; p];

    for _iter in 0..25 {
        // X_j = K^{-1} (S_G * q_j)
        let mut x_cols = Vec::with_capacity(p);
        for q_col in &q {
            let y = sg_ff.mul_vec(q_col);
            x_cols.push(k_op.solve(&y)?);
        }
        // Orthonormalize X with respect to K (Modified Gram-Schmidt in K-inner product)
        let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(p);
        let mut kv_cols: Vec<Vec<f64>> = Vec::with_capacity(p);
        for mut x in x_cols {
            for (v, kv) in v_cols.iter().zip(kv_cols.iter()) {
                let proj: f64 = x.iter().zip(kv.iter()).map(|(&a, &b)| a * b).sum();
                for (xi, &vi) in x.iter_mut().zip(v.iter()) {
                    *xi -= proj * vi;
                }
            }
            let kx = k_ff.mul_vec(&x);
            let k_norm_sq: f64 = x.iter().zip(kx.iter()).map(|(&a, &b)| a * b).sum();
            if k_norm_sq > 1e-24 {
                let inv = 1.0 / k_norm_sq.sqrt();
                for xi in &mut x {
                    *xi *= inv;
                }
                let mut kx_s = kx;
                for kxi in &mut kx_s {
                    *kxi *= inv;
                }
                v_cols.push(x);
                kv_cols.push(kx_s);
            }
        }
        let m = v_cols.len();
        if m == 0 {
            return Err(VoigtError::inv("No compressive buckling modes exist under current load state"));
        }
        // Projected symmetric matrix H = V^T * S_G * V (eigenvalues are mu = 1/lambda_cr)
        let sg_v: Vec<Vec<f64>> = v_cols.iter().map(|v| sg_ff.mul_vec(v)).collect();
        let mut h = vec![0.0; m * m];
        for i in 0..m {
            for j in i..m {
                let val: f64 = v_cols[i]
                    .iter()
                    .zip(sg_v[j].iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                h[i * m + j] = val;
                h[j * m + i] = val;
            }
        }
        let (evals, evecs) = dense_symmetric_eigen(m, h);
        // Sort descending by mu (largest positive mu = smallest positive buckling load factor lambda_cr = 1/mu)
        let mut next_q = Vec::with_capacity(m);
        let mut next_mu = Vec::with_capacity(m);
        for col in (0..m).rev() {
            next_mu.push(evals[col]);
            let mut vec_c = vec![0.0; n_free];
            for k in 0..m {
                let w = evecs[k * m + col];
                for row in 0..n_free {
                    vec_c[row] += v_cols[k][row] * w;
                }
            }
            next_q.push(vec_c);
        }
        q = next_q;
        mu_vals = next_mu;
    }

    let mut modes = Vec::new();
    for (idx, &mu) in mu_vals.iter().enumerate() {
        if mu <= 1e-12 || modes.len() >= req {
            continue;
        }
        let mut disp = vec![Vec3::ZERO; n_nodes];
        let mut max_mag = 0.0_f64;
        for (&val, &dof) in q[idx].iter().zip(free_to_dof.iter()) {
            let node = dof / 3;
            match dof % 3 {
                0 => disp[node].x = val,
                1 => disp[node].y = val,
                _ => disp[node].z = val,
            }
        }
        for d in &disp {
            max_mag = max_mag.max(d.norm());
        }
        if max_mag > 1e-30 {
            for d in &mut disp {
                *d = *d * (1.0 / max_mag);
            }
        }
        modes.push(BucklingMode {
            mode_index: modes.len() + 1,
            load_factor: 1.0 / mu,
            displacements: disp,
        });
    }

    Ok(BucklingResult {
        modes,
        solve_time_ms: t0.elapsed_ms(),
    })
}

/// Standard speed of sound `c` [m/s] presets for common acoustic fluid media at 20 deg C.
pub fn acoustic_medium_speed(medium: &str) -> Option<(f64, &'static str)> {
    match medium.trim().to_ascii_lowercase().as_str() {
        "air" => Some((343.0, "air")),
        "water" | "freshwater" => Some((1480.0, "water")),
        "seawater" => Some((1531.0, "seawater")),
        "helium" | "he" => Some((972.0, "helium")),
        "co2" => Some((267.0, "co2")),
        "hydrogen" | "h2" => Some((1286.0, "hydrogen")),
        _ => None,
    }
}

/// Specification for a 3D Acoustic Helmholtz Cavity Eigenmode analysis:
/// `K_a * p_k = lambda_k * M_a * p_k`, `f_k = c * sqrt(lambda_k) / (2 * pi)`.
/// Rigid walls satisfy natural Neumann BC `dp/dn = 0` automatically; open ports use Dirichlet `p = 0`.
#[derive(Debug, Clone)]
pub struct AcousticProblem {
    /// Speed of sound `c` [m/s] (default: `343.0` for air at 20 C).
    pub speed_of_sound_m_s: f64,
    pub medium_name: String,
    /// Number of non-zero acoustic cavity eigenmodes to extract.
    pub num_modes: usize,
    /// Optional Dirichlet pressure-release nodes (`p = 0` open port / duct exit).
    pub pressure_release_nodes: Vec<usize>,
    pub tol: f64,
    pub max_iters: usize,
}

impl AcousticProblem {
    pub fn new(num_modes: usize, speed_of_sound_m_s: f64) -> Self {
        Self {
            speed_of_sound_m_s,
            medium_name: if (speed_of_sound_m_s - 343.0).abs() < 1e-3 {
                "air".into()
            } else {
                "custom".into()
            },
            num_modes: num_modes.max(1),
            pressure_release_nodes: Vec::new(),
            tol: 1e-7,
            max_iters: 50,
        }
    }
}

/// Single 3D acoustic Helmholtz cavity eigenmode.
#[derive(Debug, Clone)]
pub struct AcousticMode {
    pub mode_index: usize,
    pub frequency_hz: f64,
    pub wavelength_m: f64,
    pub wavenumber_rad_m: f64,
    /// Normalized nodal acoustic pressure mode shape (`max |p| = 1.0`).
    pub pressures: Vec<f64>,
    /// Fraction of mesh nodes lying near pressure nodal planes (`|p| < 0.05`).
    pub nodal_plane_fraction: f64,
    pub dominant_axis: String,
}

/// Complete results of a 3D Acoustic Helmholtz Cavity Modal analysis.
#[derive(Debug, Clone)]
pub struct AcousticResult {
    pub modes: Vec<AcousticMode>,
    pub speed_of_sound_m_s: f64,
    pub medium: String,
    pub cavity_volume_m3: f64,
    pub is_closed_cavity: bool,
    pub pressure_release_node_count: usize,
    pub assembly_time_ms: f64,
    pub solve_time_ms: f64,
    pub subspace_iters: usize,
}

/// Solve 3D Acoustic Helmholtz Cavity Eigenmodes (`TET4`, `TET10`, `HEX8`) using
/// shift-invert Bathe subspace iteration (automatically skipping the rigid constant-pressure
/// mode `f_0 = 0 Hz` for closed rigid-wall cavities).
pub fn solve_acoustic_modes(
    mesh: &VolumeMesh,
    problem: &AcousticProblem,
) -> Result<AcousticResult> {
    let n_nodes = mesh.num_nodes();
    let n_elem = mesh.num_elements();
    if n_nodes == 0 || n_elem == 0 {
        return Err(VoigtError::mesh("Cannot run acoustic modal analysis on empty mesh"));
    }
    if !(problem.speed_of_sound_m_s.is_finite() && problem.speed_of_sound_m_s > 0.0) {
        return Err(VoigtError::InvalidInput(format!(
            "Acoustic speed_of_sound must be positive finite, got {}",
            problem.speed_of_sound_m_s
        )));
    }

    let t0 = Timer::now();
    // Assemble exact 3D scalar acoustic stiffness K_a = int grad(N)^T grad(N) dV
    // and consistent acoustic mass M_a = int N^T N dV reusing `element_thermal_matrices(k=1, rho_cp=1)`.
    type AcChunk = Result<(Vec<(usize, usize, f64)>, Vec<(usize, usize, f64)>, f64)>;
    let chunks: Vec<AcChunk> = parallel_range_map(n_elem, 128, |lo, hi| {
        let mut kt = Vec::with_capacity((hi - lo) * 64);
        let mut mt = Vec::with_capacity((hi - lo) * 64);
        let mut vol_sum = 0.0;
        for ei in lo..hi {
            let elem = &mesh.elements[ei];
            let (ke, me, vol) = element_thermal_matrices(elem, &mesh.nodes, 1.0, 1.0)?;
            vol_sum += vol;
            let en = elem.nodes();
            let m = en.len();
            for (a, &na) in en.iter().enumerate() {
                for (b, &nb) in en.iter().enumerate() {
                    let kv = ke[a * m + b];
                    if kv != 0.0 {
                        kt.push((na, nb, kv));
                    }
                    let mv = me[a * m + b];
                    if mv != 0.0 {
                        mt.push((na, nb, mv));
                    }
                }
            }
        }
        Ok((kt, mt, vol_sum))
    });

    let mut k_builder = TripletBuilder::with_capacity(n_nodes, n_nodes, n_elem * 64);
    let mut m_builder = TripletBuilder::with_capacity(n_nodes, n_nodes, n_elem * 64);
    let mut cavity_volume = 0.0;
    for ch in chunks {
        let (kt, mt, vs) = ch?;
        k_builder.extend_from(kt);
        m_builder.extend_from(mt);
        cavity_volume += vs;
    }
    let k_full = k_builder.build_csr();
    let m_full = m_builder.build_csr();
    let assembly_time_ms = t0.elapsed_ms();

    let mut is_fixed = vec![false; n_nodes];
    let mut fixed_count = 0usize;
    for &ni in &problem.pressure_release_nodes {
        if ni >= n_nodes {
            return Err(VoigtError::InvalidInput(format!(
                "Acoustic pressure_release node {ni} out of range (num_nodes={n_nodes})"
            )));
        }
        if !is_fixed[ni] {
            is_fixed[ni] = true;
            fixed_count += 1;
        }
    }
    let is_closed = fixed_count == 0;

    let mut free_to_node = Vec::with_capacity(n_nodes - fixed_count);
    let mut node_to_free = vec![None; n_nodes];
    for (ni, &fix) in is_fixed.iter().enumerate() {
        if !fix {
            node_to_free[ni] = Some(free_to_node.len());
            free_to_node.push(ni);
        }
    }
    let n_free = free_to_node.len();
    if n_free < 2 {
        return Err(VoigtError::inv("Insufficient free acoustic nodes to extract cavity eigenmodes"));
    }

    let k_ff = extract_free_submatrix(&k_full, &node_to_free, n_free);
    let m_ff = extract_free_submatrix(&m_full, &node_to_free, n_free);

    // For closed rigid-wall cavities (no Dirichlet p=0 nodes), shift K_sigma = K_a + sigma * M_a
    // to make the operator strictly SPD and skip the constant-pressure zero mode (f_0 = 0 Hz)!
    let bb = mesh.bbox();
    let l_diag = (bb.max - bb.min).norm().max(1e-6);
    let k_scale = (std::f64::consts::PI / l_diag).powi(2);
    let (k_op_mat, shift, req_raw) = if is_closed {
        let sigma = 0.05 * k_scale;
        (
            k_ff.add_scaled(1.0, &m_ff, sigma),
            sigma,
            (problem.num_modes + 1).min(n_free),
        )
    } else {
        (k_ff, 0.0, problem.num_modes.min(n_free))
    };

    let t1 = Timer::now();
    let (raw_evals, raw_q, subspace_iters) =
        solve_spd_bathe_subspace(&k_op_mat, &m_ff, req_raw, problem.tol, problem.max_iters)?;
    let solve_time_ms = t1.elapsed_ms();

    let zero_cut = 1e-4 * k_scale;
    let c_sound = problem.speed_of_sound_m_s;
    let mut modes = Vec::with_capacity(problem.num_modes);

    for (idx, &mu) in raw_evals.iter().enumerate() {
        if modes.len() >= problem.num_modes {
            break;
        }
        let lam = (mu - shift).max(0.0);
        if is_closed && lam <= zero_cut {
            continue;
        }
        let wavenumber = lam.sqrt();
        let freq_hz = c_sound * wavenumber / std::f64::consts::TAU;
        let wavelength_m = if freq_hz > 1e-9 {
            c_sound / freq_hz
        } else {
            f64::INFINITY
        };

        let mut p_full = vec![0.0; n_nodes];
        let mut max_abs = 0.0_f64;
        for (&val, &ni) in raw_q[idx].iter().zip(free_to_node.iter()) {
            p_full[ni] = val;
            max_abs = max_abs.max(val.abs());
        }
        if max_abs > 1e-30 {
            let inv = 1.0 / max_abs;
            for v in &mut p_full {
                *v *= inv;
            }
        }
        let nodal_plane_cnt = p_full.iter().filter(|&&v| v.abs() < 0.05).count();
        let nodal_plane_fraction = nodal_plane_cnt as f64 / n_nodes.max(1) as f64;

        // Classify dominant acoustic standing-wave axis via nodal pressure gradient variance along X/Y/Z
        let mut gx_e = 0.0;
        let mut gy_e = 0.0;
        let mut gz_e = 0.0;
        for elem in &mesh.elements {
            let en = elem.nodes();
            let mut p_min = f64::INFINITY;
            let mut p_max = f64::NEG_INFINITY;
            for &ni in en {
                p_min = p_min.min(p_full[ni]);
                p_max = p_max.max(p_full[ni]);
            }
            let dp = p_max - p_min;
            if dp <= 1e-12 {
                continue;
            }
            // Weighted finite difference between first and remaining corner nodes
            let p0 = mesh.nodes[en[0]];
            let v0 = p_full[en[0]];
            for &nj in en.iter().skip(1).take(4) {
                let d = mesh.nodes[nj] - p0;
                let dv = p_full[nj] - v0;
                let d2 = d.norm_sq().max(1e-18);
                let g = dv / d2;
                gx_e += (g * d.x).powi(2);
                gy_e += (g * d.y).powi(2);
                gz_e += (g * d.z).powi(2);
            }
        }
        let g_tot = (gx_e + gy_e + gz_e).max(1e-30);
        let dominant_axis = if gx_e / g_tot > 0.70 {
            "X".into()
        } else if gy_e / g_tot > 0.70 {
            "Y".into()
        } else if gz_e / g_tot > 0.70 {
            "Z".into()
        } else {
            "3D/Coupled".into()
        };

        modes.push(AcousticMode {
            mode_index: modes.len() + 1,
            frequency_hz: freq_hz,
            wavelength_m,
            wavenumber_rad_m: wavenumber,
            pressures: p_full,
            nodal_plane_fraction,
            dominant_axis,
        });
    }

    Ok(AcousticResult {
        modes,
        speed_of_sound_m_s: c_sound,
        medium: problem.medium_name.clone(),
        cavity_volume_m3: cavity_volume,
        is_closed_cavity: is_closed,
        pressure_release_node_count: fixed_count,
        assembly_time_ms,
        solve_time_ms,
        subspace_iters,
    })
}
