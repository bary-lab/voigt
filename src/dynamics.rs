use std::f64::consts::PI;
use crate::parallel::Timer;

use crate::amg::AmgPreconditioner;
use crate::element::element_stress_recovery;
use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::{StressTensor, Vec3};
use crate::mesh::VolumeMesh;
use crate::modal::{ModalProblem, PointMass, assemble_structural_mass, solve_modal};
use crate::sparse::{
    BlockJacobi3Preconditioner, CsrMatrix, Ic0Preconditioner, PcgConfig, SkylineLdlt, pcg_solve,
};
use crate::structural::{
    ElasticFoundation, NodeConstraint, StructuralLoad, assemble_foundation_stiffness,
    assemble_structural_rhs, assemble_structural_stiffness,
};

/// Time-varying external load envelope g(t) multiplying the spatial load vector F_0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DynamicLoadProfile {
    /// Suddenly applied constant step load: g(t) = 1.0 for t >= 0 (exact undamped SDOF DAF = 2.0).
    Step,
    /// Rectangular impact pulse: g(t) = 1.0 for t <= pulse_duration_s, else 0.0.
    Impulse { pulse_duration_s: f64 },
    /// Half-sine shock/drop pulse: g(t) = sin(pi * t / pulse_duration_s) for t <= pulse_duration_s, else 0.0.
    HalfSine { pulse_duration_s: f64 },
    /// Continuous harmonic sine forcing: g(t) = sin(2 * pi * freq_hz * t).
    Sine { freq_hz: f64 },
}

impl DynamicLoadProfile {
    #[inline]
    pub fn eval(&self, t: f64) -> f64 {
        if t < 0.0 {
            return 0.0;
        }
        match *self {
            DynamicLoadProfile::Step => 1.0,
            DynamicLoadProfile::Impulse { pulse_duration_s } => {
                if t <= pulse_duration_s { 1.0 } else { 0.0 }
            }
            DynamicLoadProfile::HalfSine { pulse_duration_s } => {
                if pulse_duration_s > 1e-12 && t <= pulse_duration_s {
                    (PI * t / pulse_duration_s).sin()
                } else {
                    0.0
                }
            }
            DynamicLoadProfile::Sine { freq_hz } => (2.0 * PI * freq_hz * t).sin(),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            DynamicLoadProfile::Step => "step",
            DynamicLoadProfile::Impulse { .. } => "impulse",
            DynamicLoadProfile::HalfSine { .. } => "half_sine",
            DynamicLoadProfile::Sine { .. } => "sine",
        }
    }
}

/// Specification for 3D Implicit Newmark-beta Transient Structural Dynamics.
#[derive(Debug, Clone)]
pub struct TransientDynamicProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub foundations: Vec<ElasticFoundation>,
    pub loads: Vec<StructuralLoad>,
    pub point_masses: Vec<PointMass>,
    /// Total simulated physical duration [s].
    pub duration_s: f64,
    /// Number of uniform implicit Newmark time steps.
    pub num_steps: usize,
    /// Time-varying load envelope.
    pub load_profile: DynamicLoadProfile,
    /// Target modal damping ratio zeta anchored at fundamental frequency omega_1 via Rayleigh damping
    /// (alpha_M = zeta * omega_1, beta_K = zeta / omega_1 => exact zeta(omega_1) = zeta!).
    pub damping_ratio: f64,
    /// Optional explicit Rayleigh mass coefficient alpha_M [1/s] (overrides auto Rayleigh if both set).
    pub rayleigh_alpha_m: Option<f64>,
    /// Optional explicit Rayleigh stiffness coefficient beta_K [s].
    pub rayleigh_beta_k: Option<f64>,
    /// Newmark parameters (default unconditional average acceleration: beta=0.25, gamma=0.5).
    pub beta: f64,
    pub gamma: f64,
    pub incompatible_modes: bool,
    pub lumped_mass: bool,
}

impl TransientDynamicProblem {
    pub fn new(
        material: Material,
        duration_s: f64,
        num_steps: usize,
        load_profile: DynamicLoadProfile,
        damping_ratio: f64,
    ) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            foundations: Vec::new(),
            loads: Vec::new(),
            point_masses: Vec::new(),
            duration_s: duration_s.max(1e-6),
            num_steps: num_steps.max(2),
            load_profile,
            damping_ratio: damping_ratio.clamp(0.0, 0.99),
            rayleigh_alpha_m: None,
            rayleigh_beta_k: None,
            beta: 0.25,
            gamma: 0.5,
            incompatible_modes: true,
            lumped_mass: false,
        }
    }

    pub fn fix_nodes(&mut self, nodes: &[usize]) {
        for &n in nodes {
            self.constraints.push(NodeConstraint::fixed_all(n));
        }
    }
}

/// Time-history record at a single Newmark step.
#[derive(Debug, Clone)]
pub struct DynamicStepRecord {
    pub step: usize,
    pub time_s: f64,
    pub load_scale: f64,
    pub max_displacement_m: f64,
    pub probe_displacement_m: f64,
    pub kinetic_energy_j: f64,
    pub strain_energy_j: f64,
}

/// Complete output of a 3D Implicit Newmark-beta Transient Structural Dynamics solve.
#[derive(Debug, Clone)]
pub struct TransientDynamicResult {
    pub time_history: Vec<DynamicStepRecord>,
    pub duration_s: f64,
    pub dt_s: f64,
    pub damping_ratio: f64,
    pub rayleigh_alpha_m: f64,
    pub rayleigh_beta_k: f64,
    pub load_profile_name: String,
    /// Time of peak displacement [s].
    pub peak_time_s: f64,
    /// Peak displacement magnitude over the full transient [m].
    pub peak_displacement_m: f64,
    /// Node index where peak displacement occurred.
    pub peak_displacement_node: usize,
    /// Peak Von Mises stress evaluated at the peak dynamic response instant [Pa].
    pub peak_von_mises_pa: f64,
    /// Node index of peak Von Mises stress at the peak instant.
    pub peak_von_mises_node: usize,
    pub peak_von_mises_pos: Vec3,
    pub min_safety_factor: f64,
    /// Full 3D displacement snapshot at `peak_time_s`.
    pub peak_displacements: Vec<Vec3>,
    /// Nodal Von Mises stress field at `peak_time_s` [Pa].
    pub peak_nodal_von_mises: Vec<f64>,
    pub total_mass_kg: f64,
    pub solver_name: String,
    pub solve_time_ms: f64,
}

enum ReusableEffSolver {
    DirectLdlt(SkylineLdlt),
    PcgIc0(CsrMatrix, Ic0Preconditioner),
    PcgAmg(CsrMatrix, AmgPreconditioner),
    PcgBlockJacobi(CsrMatrix, BlockJacobi3Preconditioner),
}

impl ReusableEffSolver {
    fn build(k_eff: CsrMatrix) -> Result<(Self, String)> {
        let n_dof = k_eff.nrows;
        if n_dof <= 20_000 {
            let factor = SkylineLdlt::factorize(&k_eff)?;
            Ok((
                ReusableEffSolver::DirectLdlt(factor),
                "Pre-Factored RCM Skyline LDLT".into(),
            ))
        } else if n_dof <= 36_000 {
            if let Some(ic0) = Ic0Preconditioner::build(&k_eff) {
                Ok((
                    ReusableEffSolver::PcgIc0(k_eff, ic0),
                    "Reusable PCG + IC(0)".into(),
                ))
            } else {
                let bj = BlockJacobi3Preconditioner::build(&k_eff);
                Ok((
                    ReusableEffSolver::PcgBlockJacobi(k_eff, bj),
                    "Reusable PCG + Block-Jacobi".into(),
                ))
            }
        } else {
            let amg = AmgPreconditioner::build(&k_eff, 3);
            let lvls = amg.num_levels();
            Ok((
                ReusableEffSolver::PcgAmg(k_eff, amg),
                format!("Reusable PCG + AMG({lvls}-level)"),
            ))
        }
    }

    fn solve(&self, rhs: &[f64], guess: &[f64]) -> Result<Vec<f64>> {
        match self {
            ReusableEffSolver::DirectLdlt(f) => Ok(f.solve(rhs)),
            ReusableEffSolver::PcgIc0(k, pre) => {
                let mut x = guess.to_vec();
                pcg_solve(
                    k,
                    rhs,
                    &mut x,
                    pre,
                    PcgConfig {
                        tol: 1e-8,
                        max_iters: 6000,
                    },
                )?;
                Ok(x)
            }
            ReusableEffSolver::PcgAmg(k, pre) => {
                let mut x = guess.to_vec();
                pcg_solve(
                    k,
                    rhs,
                    &mut x,
                    pre,
                    PcgConfig {
                        tol: 1e-8,
                        max_iters: 6000,
                    },
                )?;
                Ok(x)
            }
            ReusableEffSolver::PcgBlockJacobi(k, pre) => {
                let mut x = guess.to_vec();
                pcg_solve(
                    k,
                    rhs,
                    &mut x,
                    pre,
                    PcgConfig {
                        tol: 1e-8,
                        max_iters: 8000,
                    },
                )?;
                Ok(x)
            }
        }
    }
}

/// Solve 3D Implicit Newmark-beta Transient Structural Dynamics end-to-end:
/// `M * a + C * v + K * u = g(t) * F_0`, with Rayleigh damping `C = alpha_M * M + beta_K * K`
/// and pre-factored reusable effective stiffness `K_eff = K + a0 * M + a1 * C`.
pub fn solve_transient_dynamic(
    mesh: &VolumeMesh,
    problem: &TransientDynamicProblem,
) -> Result<TransientDynamicResult> {
    mesh.validate_materials(&problem.material)?;
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    if n_nodes == 0 || mesh.num_elements() == 0 {
        return Err(VoigtError::Mesh(
            "Cannot run transient dynamics on empty mesh".into(),
        ));
    }
    if !(problem.beta > 0.0 && problem.beta <= 0.5 && problem.gamma >= 0.5 && problem.gamma <= 1.0)
    {
        return Err(VoigtError::InvalidInput(
            "Newmark parameters require 0 < beta <= 0.5 and 0.5 <= gamma <= 1.0".into(),
        ));
    }

    let t0 = Timer::now();
    let (k_struct, _vol) = assemble_structural_stiffness(
        mesh,
        &problem.material,
        problem.incompatible_modes,
        None,
    )?;
    let (k_found, found_dofs, _) = assemble_foundation_stiffness(mesh, &problem.foundations)?;
    let k_orig = if problem.foundations.is_empty() {
        k_struct
    } else {
        k_struct.add_scaled(1.0, &k_found, 1.0)
    };
    let (m_orig, total_mass_kg) = assemble_structural_mass(
        mesh,
        &problem.material,
        problem.lumped_mass,
        &problem.point_masses,
    )?;
    let (f0, _nodal_dt) = assemble_structural_rhs(mesh, &problem.material, &problem.loads, None)?;

    // Build Dirichlet fixed DOF mask (homogeneous zero displacement on supports)
    let mut is_fixed = vec![false; n_dof];
    for c in &problem.constraints {
        if c.node >= n_nodes {
            return Err(VoigtError::InvalidInput(format!(
                "Constraint node {} out of range (num_nodes={n_nodes})",
                c.node
            )));
        }
        for axis in 0..3 {
            if c.mask[axis] {
                is_fixed[3 * c.node + axis] = true;
            }
        }
    }
    let mut fixed_pairs = Vec::new();
    let mut fixed_dofs = Vec::new();
    for (dof, &fx) in is_fixed.iter().enumerate() {
        if fx {
            fixed_pairs.push((dof, 0.0));
            fixed_dofs.push(dof);
        }
    }
    let mut check_dofs = fixed_dofs.clone();
    check_dofs.extend_from_slice(&found_dofs);
    k_orig.check_constraint_sufficiency(3, &check_dofs)?;

    // Determine Rayleigh damping coefficients (alpha_M, beta_K)
    let (alpha_m, beta_k) = if let (Some(am), Some(bk)) =
        (problem.rayleigh_alpha_m, problem.rayleigh_beta_k)
    {
        (am.max(0.0), bk.max(0.0))
    } else if problem.damping_ratio > 0.0 {
        let mut mp = ModalProblem::new(problem.material.clone(), 1);
        mp.constraints = problem.constraints.clone();
        mp.foundations = problem.foundations.clone();
        mp.point_masses = problem.point_masses.clone();
        mp.incompatible_modes = problem.incompatible_modes;
        mp.lumped_mass = problem.lumped_mass;
        let mod_res = solve_modal(mesh, &mp)?;
        let omega1 = mod_res
            .modes
            .first()
            .map(|m| m.omega_rad_s)
            .unwrap_or(100.0)
            .max(1e-3);
        let z = problem.damping_ratio;
        (z * omega1, z / omega1)
    } else {
        (0.0, 0.0)
    };

    // Newmark-beta integration constants
    let n_steps = problem.num_steps.max(2);
    let dt = problem.duration_s / n_steps as f64;
    let beta = problem.beta;
    let gamma = problem.gamma;
    let a0 = 1.0 / (beta * dt * dt);
    let a1 = gamma / (beta * dt);
    let a2 = 1.0 / (beta * dt);
    let a3 = 1.0 / (2.0 * beta) - 1.0;
    let a4 = gamma / beta - 1.0;
    let a5 = 0.5 * dt * (gamma / beta - 2.0);
    let a6 = dt * (1.0 - gamma);
    let a7 = gamma * dt;

    // Pre-build & pre-factor constant effective stiffness:
    // K_eff = K + a0*M + a1*C = (1 + a1*beta_k)*K + (a0 + a1*alpha_m)*M
    let mut k_eff = k_orig.add_scaled(1.0 + a1 * beta_k, &m_orig, a0 + a1 * alpha_m);
    let mut dummy_rhs = vec![0.0; n_dof];
    k_eff.apply_dirichlet(&mut dummy_rhs, &fixed_pairs);
    let (eff_solver, solver_name) = ReusableEffSolver::build(k_eff)?;

    // Choose probe DOF from maximum loaded free DOF (for clean signed oscillation trace)
    let mut probe_dof = 0usize;
    let mut max_f0 = 0.0_f64;
    for (dof, &fv) in f0.iter().enumerate() {
        if !is_fixed[dof] && fv.abs() > max_f0 {
            max_f0 = fv.abs();
            probe_dof = dof;
        }
    }

    // Initial state at t = 0: u = 0, v = 0, M * a_0 = g(0) * F_0
    let mut u = vec![0.0; n_dof];
    let mut v = vec![0.0; n_dof];
    let g0 = problem.load_profile.eval(0.0);
    let mut a = if g0.abs() > 1e-15 {
        let mut m_bc = m_orig.clone();
        let mut rhs0: Vec<f64> = f0.iter().map(|&x| g0 * x).collect();
        m_bc.apply_dirichlet(&mut rhs0, &fixed_pairs);
        let (m_sol, _) = ReusableEffSolver::build(m_bc)?;
        m_sol.solve(&rhs0, &vec![0.0; n_dof])?
    } else {
        vec![0.0; n_dof]
    };

    let mut time_history = Vec::with_capacity(n_steps + 1);
    time_history.push(DynamicStepRecord {
        step: 0,
        time_s: 0.0,
        load_scale: g0,
        max_displacement_m: 0.0,
        probe_displacement_m: 0.0,
        kinetic_energy_j: 0.0,
        strain_energy_j: 0.0,
    });

    let mut peak_disp = 0.0_f64;
    let mut peak_node = 0usize;
    let mut peak_time = 0.0_f64;
    let mut peak_u = vec![0.0; n_dof];

    let mut m_vec = vec![0.0; n_dof];
    let mut c_vec = vec![0.0; n_dof];
    let mut m_acc = vec![0.0; n_dof];
    let mut c_m_acc = vec![0.0; n_dof];
    let mut c_k_acc = vec![0.0; n_dof];
    let mut rhs_eff = vec![0.0; n_dof];
    let mut mv = vec![0.0; n_dof];
    let mut ku = vec![0.0; n_dof];

    for step in 1..=n_steps {
        let t_next = step as f64 * dt;
        let g_t = problem.load_profile.eval(t_next);

        for i in 0..n_dof {
            m_vec[i] = a0 * u[i] + a2 * v[i] + a3 * a[i];
            c_vec[i] = a1 * u[i] + a4 * v[i] + a5 * a[i];
        }
        m_orig.spmv(&m_vec, &mut m_acc);
        if alpha_m > 0.0 {
            m_orig.spmv(&c_vec, &mut c_m_acc);
        }
        if beta_k > 0.0 {
            k_orig.spmv(&c_vec, &mut c_k_acc);
        }

        for i in 0..n_dof {
            if is_fixed[i] {
                rhs_eff[i] = 0.0;
            } else {
                let mut val = g_t * f0[i] + m_acc[i];
                if alpha_m > 0.0 {
                    val += alpha_m * c_m_acc[i];
                }
                if beta_k > 0.0 {
                    val += beta_k * c_k_acc[i];
                }
                rhs_eff[i] = val;
            }
        }

        let u_next = eff_solver.solve(&rhs_eff, &u)?;
        for i in 0..n_dof {
            let a_next = a0 * (u_next[i] - u[i]) - a2 * v[i] - a3 * a[i];
            let v_next = v[i] + a6 * a[i] + a7 * a_next;
            u[i] = if is_fixed[i] { 0.0 } else { u_next[i] };
            v[i] = if is_fixed[i] { 0.0 } else { v_next };
            a[i] = if is_fixed[i] { 0.0 } else { a_next };
        }

        let mut step_max = 0.0_f64;
        let mut step_max_node = 0usize;
        for ni in 0..n_nodes {
            let mag = Vec3::new(u[3 * ni], u[3 * ni + 1], u[3 * ni + 2]).norm();
            if mag > step_max {
                step_max = mag;
                step_max_node = ni;
            }
        }
        m_orig.spmv(&v, &mut mv);
        k_orig.spmv(&u, &mut ku);
        let ke_j = 0.5 * v.iter().zip(mv.iter()).map(|(&x, &y)| x * y).sum::<f64>();
        let se_j = 0.5 * u.iter().zip(ku.iter()).map(|(&x, &y)| x * y).sum::<f64>();

        if step_max > peak_disp {
            peak_disp = step_max;
            peak_node = step_max_node;
            peak_time = t_next;
            peak_u.copy_from_slice(&u);
        }

        time_history.push(DynamicStepRecord {
            step,
            time_s: t_next,
            load_scale: g_t,
            max_displacement_m: step_max,
            probe_displacement_m: u[probe_dof],
            kinetic_energy_j: ke_j.max(0.0),
            strain_energy_j: se_j.max(0.0),
        });
    }

    // Recover 3D Von Mises stress field at the peak dynamic instant (multi-material exact!)
    let multi = mesh.is_multi_material();
    let d_table: Vec<[[f64; 6]; 6]> = if multi {
        mesh.materials
            .iter()
            .map(Material::elasticity_matrix_voigt)
            .collect()
    } else {
        vec![problem.material.elasticity_matrix_voigt()]
    };
    let mut nodal_acc = vec![[0.0; 6]; n_nodes];
    let mut nodal_wt = vec![0.0; n_nodes];
    let mut elem_min_fos = 999.0_f64;
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let mat_e = mesh.material_for_element(ei, &problem.material);
        let d_e = if multi {
            &d_table[mesh.material_index_for_element(ei)]
        } else {
            &d_table[0]
        };
        let (center_s, node_s, vol) = element_stress_recovery(
            elem,
            &mesh.nodes,
            mat_e,
            d_e,
            &peak_u,
            None,
            problem.incompatible_modes,
        )?;
        let c_vm = center_s.von_mises();
        if c_vm > 1e-6 {
            elem_min_fos = elem_min_fos.min(mat_e.yield_strength / c_vm);
        }
        let w = vol.max(1e-24);
        for (&ni, ns) in elem.nodes().iter().zip(node_s.iter()) {
            for (acc, &sv) in nodal_acc[ni].iter_mut().zip(ns.voigt.iter()) {
                *acc += sv * w;
            }
            nodal_wt[ni] += w;
        }
    }

    let mut peak_nodal_vm = Vec::with_capacity(n_nodes);
    let mut peak_vm = 0.0_f64;
    let mut peak_vm_node = 0usize;
    let mut peak_displacements = Vec::with_capacity(n_nodes);
    for i in 0..n_nodes {
        let inv_w = if nodal_wt[i] > 1e-30 {
            1.0 / nodal_wt[i]
        } else {
            0.0
        };
        let st = StressTensor::from_voigt(nodal_acc[i].map(|x| x * inv_w));
        let vm = st.von_mises();
        if vm > peak_vm {
            peak_vm = vm;
            peak_vm_node = i;
        }
        peak_nodal_vm.push(vm);
        peak_displacements.push(Vec3::new(
            peak_u[3 * i],
            peak_u[3 * i + 1],
            peak_u[3 * i + 2],
        ));
    }

    let vm_fos = if peak_vm > 1e-6 {
        problem.material.yield_strength / peak_vm
    } else {
        999.0
    };
    let min_safety_factor = if multi { vm_fos.min(elem_min_fos) } else { vm_fos };

    Ok(TransientDynamicResult {
        time_history,
        duration_s: problem.duration_s,
        dt_s: dt,
        damping_ratio: problem.damping_ratio,
        rayleigh_alpha_m: alpha_m,
        rayleigh_beta_k: beta_k,
        load_profile_name: problem.load_profile.name().to_string(),
        peak_time_s: peak_time,
        peak_displacement_m: peak_disp,
        peak_displacement_node: peak_node,
        peak_von_mises_pa: peak_vm,
        peak_von_mises_node: peak_vm_node,
        peak_von_mises_pos: mesh.nodes[peak_vm_node],
        min_safety_factor,
        peak_displacements,
        peak_nodal_von_mises: peak_nodal_vm,
        total_mass_kg,
        solver_name,
        solve_time_ms: t0.elapsed_ms(),
    })
}
