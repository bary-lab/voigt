use std::f64::consts::TAU;
use crate::parallel::Timer;

use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::Vec3;
use crate::mesh::VolumeMesh;
use crate::modal::{ModalProblem, PointMass, solve_modal};
use crate::structural::{
    ElasticFoundation, NodeConstraint, StructuralLoad, assemble_structural_rhs,
};

/// Specification for Modal-Superposition Harmonic Frequency Response (FRF) analysis.
#[derive(Debug, Clone)]
pub struct HarmonicProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub foundations: Vec<ElasticFoundation>,
    pub loads: Vec<StructuralLoad>,
    pub point_masses: Vec<PointMass>,
    /// Start sweep frequency [Hz].
    pub freq_min_hz: f64,
    /// End sweep frequency [Hz].
    pub freq_max_hz: f64,
    /// Number of base sweep points (modal resonances are auto-inserted into the grid!).
    pub num_points: usize,
    /// Uniform modal viscous damping ratio zeta (e.g. 0.02 = 2% critical damping, Q = 1/(2*zeta) = 25).
    pub damping_ratio: f64,
    /// Number of lowest natural modes retained in modal superposition (default: 6).
    pub num_modes: usize,
    pub incompatible_modes: bool,
}

impl HarmonicProblem {
    pub fn new(material: Material, freq_min_hz: f64, freq_max_hz: f64, damping_ratio: f64) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            foundations: Vec::new(),
            loads: Vec::new(),
            point_masses: Vec::new(),
            freq_min_hz: freq_min_hz.max(0.0),
            freq_max_hz: freq_max_hz.max(freq_min_hz + 1.0),
            num_points: 50,
            damping_ratio: damping_ratio.clamp(1e-4, 0.99),
            num_modes: 6,
            incompatible_modes: true,
        }
    }

    pub fn fix_nodes(&mut self, nodes: &[usize]) {
        for &n in nodes {
            self.constraints.push(NodeConstraint::fixed_all(n));
        }
    }
}

/// Single frequency point in a Harmonic FRF sweep.
#[derive(Debug, Clone)]
pub struct FrfPoint {
    pub freq_hz: f64,
    /// Global maximum nodal displacement amplitude [m] across the structure.
    pub max_amplitude_m: f64,
    /// Displacement amplitude [m] at the peak-response probe DOF.
    pub probe_amplitude_m: f64,
    /// Phase lag [deg] in (-180, 180] at the probe DOF relative to harmonic excitation.
    pub probe_phase_deg: f64,
    /// Dynamic magnification factor A(f) / A(0).
    pub dynamic_amplification: f64,
}

/// Complete output of a Modal-Superposition Harmonic Frequency Response (FRF) solve.
#[derive(Debug, Clone)]
pub struct HarmonicResult {
    pub sweep: Vec<FrfPoint>,
    pub modal_frequencies_hz: Vec<f64>,
    pub damping_ratio: f64,
    pub peak_freq_hz: f64,
    pub peak_amplitude_m: f64,
    pub static_amplitude_m: f64,
    pub peak_amplification_q: f64,
    pub peak_node: usize,
    /// Nodal displacement amplitude vector envelope at peak resonance frequency (for VTU/HTML5/PNG).
    pub peak_displacements: Vec<Vec3>,
    pub total_mass_kg: f64,
    pub solve_time_ms: f64,
}

/// Solve steady-state Harmonic Frequency Response (FRF) via $M$-orthonormal modal superposition:
/// `q_r(omega) = (phi_r^T F_0) / ((omega_r^2 - omega^2) + i * 2 * zeta * omega_r * omega)`.
pub fn solve_harmonic(mesh: &VolumeMesh, problem: &HarmonicProblem) -> Result<HarmonicResult> {
    if !(problem.damping_ratio.is_finite() && problem.damping_ratio > 0.0) {
        return Err(VoigtError::InvalidInput(
            "Harmonic damping ratio must be positive finite".into(),
        ));
    }
    let t0 = Timer::now();
    let mut modal_prob = ModalProblem::new(problem.material.clone(), problem.num_modes.max(1));
    modal_prob.constraints = problem.constraints.clone();
    modal_prob.foundations = problem.foundations.clone();
    modal_prob.point_masses = problem.point_masses.clone();
    modal_prob.incompatible_modes = problem.incompatible_modes;

    let modal = solve_modal(mesh, &modal_prob)?;
    let (f_ext, _) = assemble_structural_rhs(mesh, &problem.material, &problem.loads, None)?;
    let n_nodes = mesh.num_nodes();

    // Compute exact M-orthonormal modal participation force p_r = phi_r^T * F_0
    let m_count = modal.modes.len();
    let mut p_modal = vec![0.0; m_count];
    let mut omega_r = vec![0.0; m_count];
    let mut modal_freqs = Vec::with_capacity(m_count);

    for (r, mode) in modal.modes.iter().enumerate() {
        omega_r[r] = mode.omega_rad_s;
        modal_freqs.push(mode.frequency_hz);
        let scale = mode.m_norm_scale;
        let mut dot = 0.0;
        for (ni, d) in mode.displacements.iter().enumerate() {
            dot += scale
                * (d.x * f_ext[3 * ni] + d.y * f_ext[3 * ni + 1] + d.z * f_ext[3 * ni + 2]);
        }
        p_modal[r] = dot;
    }

    // Build sorted frequency sweep grid with exact resonance peaks auto-inserted
    let n_pts = problem.num_points.max(5);
    let mut freqs = Vec::with_capacity(n_pts + m_count * 3);
    for i in 0..n_pts {
        let t = i as f64 / (n_pts - 1) as f64;
        freqs.push(problem.freq_min_hz + t * (problem.freq_max_hz - problem.freq_min_hz));
    }
    let zeta = problem.damping_ratio;
    for &fr in &modal_freqs {
        for mult in [1.0 - zeta, 1.0, 1.0 + zeta] {
            let f_cand = fr * mult;
            if f_cand >= problem.freq_min_hz && f_cand <= problem.freq_max_hz {
                freqs.push(f_cand);
            }
        }
    }
    freqs.sort_by(|a, b| a.total_cmp(b));
    freqs.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

    // Helper: evaluate complex modal coordinates (re, im) at circular frequency omega
    let eval_q = |omega: f64| -> Vec<(f64, f64)> {
        let mut q = Vec::with_capacity(m_count);
        for r in 0..m_count {
            let wr = omega_r[r];
            if wr <= 1e-12 {
                q.push((0.0, 0.0));
                continue;
            }
            let dr = wr * wr - omega * omega;
            let di = 2.0 * zeta * wr * omega;
            let denom = (dr * dr + di * di).max(1e-30);
            let pr = p_modal[r];
            q.push((pr * dr / denom, -pr * di / denom));
        }
        q
    };

    // Evaluate modal-superposed static (omega = 0) displacement to establish probe DOF & static baseline
    let q_static = eval_q(0.0);
    let mut static_disp = vec![Vec3::ZERO; n_nodes];
    for (r, mode) in modal.modes.iter().enumerate() {
        let coeff = q_static[r].0 * mode.m_norm_scale;
        for (dst, &d) in static_disp.iter_mut().zip(mode.displacements.iter()) {
            *dst += d * coeff;
        }
    }
    let mut probe_node = 0usize;
    let mut static_max = 0.0_f64;
    for (ni, d) in static_disp.iter().enumerate() {
        let mag = d.norm();
        if mag > static_max {
            static_max = mag;
            probe_node = ni;
        }
    }
    let probe_axis = {
        let d = static_disp[probe_node];
        if d.x.abs() >= d.y.abs() && d.x.abs() >= d.z.abs() {
            0usize
        } else if d.y.abs() >= d.z.abs() {
            1usize
        } else {
            2usize
        }
    };

    // Sweep frequencies and find exact peak resonance
    let mut sweep = Vec::with_capacity(freqs.len());
    let mut peak_freq_hz = freqs.first().copied().unwrap_or(0.0);
    let mut peak_amp = 0.0_f64;
    let mut peak_node = probe_node;
    let mut peak_q = vec![(0.0, 0.0); m_count];

    for f in freqs {
        let omega = TAU * f;
        let q = eval_q(omega);

        let mut max_amp = 0.0_f64;
        let mut best_ni = probe_node;
        let mut probe_re = 0.0;
        let mut probe_im = 0.0;

        for ni in 0..n_nodes {
            let mut re = Vec3::ZERO;
            let mut im = Vec3::ZERO;
            for (r, mode) in modal.modes.iter().enumerate() {
                let sc = mode.m_norm_scale;
                let d = mode.displacements[ni];
                re += d * (q[r].0 * sc);
                im += d * (q[r].1 * sc);
            }
            let amp = (re.norm_sq() + im.norm_sq()).sqrt();
            if amp > max_amp {
                max_amp = amp;
                best_ni = ni;
            }
            if ni == probe_node {
                probe_re = re.to_array()[probe_axis];
                probe_im = im.to_array()[probe_axis];
            }
        }

        let probe_amp = probe_re.hypot(probe_im);
        let probe_phase_deg = probe_im.atan2(probe_re).to_degrees();
        let dyn_amp = if static_max > 1e-24 {
            max_amp / static_max
        } else {
            0.0
        };
        if max_amp > peak_amp {
            peak_amp = max_amp;
            peak_freq_hz = f;
            peak_node = best_ni;
            peak_q = q;
        }
        sweep.push(FrfPoint {
            freq_hz: f,
            max_amplitude_m: max_amp,
            probe_amplitude_m: probe_amp,
            probe_phase_deg,
            dynamic_amplification: dyn_amp,
        });
    }

    // Build signed real envelope displacement field at peak resonance for 3D visualization
    let mut peak_displacements = vec![Vec3::ZERO; n_nodes];
    for (ni, dst) in peak_displacements.iter_mut().enumerate() {
        let mut re = Vec3::ZERO;
        let mut im = Vec3::ZERO;
        for (r, mode) in modal.modes.iter().enumerate() {
            let sc = mode.m_norm_scale;
            let d = mode.displacements[ni];
            re += d * (peak_q[r].0 * sc);
            im += d * (peak_q[r].1 * sc);
        }
        // Choose dominant quadrature phase (at resonance, imaginary component carries peak motion!)
        let v = if im.norm_sq() >= re.norm_sq() { im } else { re };
        let scale = (re.norm_sq() + im.norm_sq()).sqrt() / v.norm().max(1e-30);
        *dst = v * scale;
    }

    let peak_amplification_q = if static_max > 1e-24 {
        peak_amp / static_max
    } else {
        0.0
    };

    Ok(HarmonicResult {
        sweep,
        modal_frequencies_hz: modal_freqs,
        damping_ratio: zeta,
        peak_freq_hz,
        peak_amplitude_m: peak_amp,
        static_amplitude_m: static_max,
        peak_amplification_q,
        peak_node,
        peak_displacements,
        total_mass_kg: modal.total_mass_kg,
        solve_time_ms: t0.elapsed_ms(),
    })
}

/// High-cycle fatigue specification (Basquin S-N + Modified Goodman & Soderberg).
#[derive(Debug, Clone, Copy)]
pub struct FatigueSpec {
    /// Design target cycle count (e.g. 1e6).
    pub target_cycles: f64,
    /// Cyclic load stress ratio R = sigma_min / sigma_max (-1.0 = fully reversed, 0.0 = pulsating).
    pub stress_ratio_r: f64,
    /// Marin surface/size modification factor k_a in (0, 1] (default 1.0).
    pub surface_factor: f64,
}

impl Default for FatigueSpec {
    fn default() -> Self {
        Self {
            target_cycles: 1.0e6,
            stress_ratio_r: -1.0,
            surface_factor: 1.0,
        }
    }
}

/// Quantitative high-cycle fatigue assessment output.
#[derive(Debug, Clone)]
pub struct FatigueResult {
    pub target_cycles: f64,
    pub stress_ratio_r: f64,
    pub endurance_limit_mpa: f64,
    pub target_fatigue_strength_mpa: f64,
    pub alternating_stress_mpa: f64,
    pub mean_stress_mpa: f64,
    pub goodman_fos: f64,
    pub soderberg_fos: f64,
    pub predicted_cycles: f64,
    pub infinite_life: bool,
    pub basquin_a_mpa: f64,
    pub basquin_b: f64,
}

/// Estimate textbook Marin/Shigley endurance limit S_e [Pa] at 10^6 cycles for any built-in material.
pub fn material_endurance_limit_pa(mat: &Material) -> f64 {
    let sut = mat.ultimate_strength.max(mat.yield_strength);
    let id = mat.id.to_ascii_lowercase();
    if id.contains("steel") {
        (0.50 * sut).min(700.0e6)
    } else if id.contains("ti") {
        0.45 * sut
    } else if id.contains("cfrp") {
        0.40 * sut
    } else if id.contains("al") || id.contains("copper") {
        0.35 * sut
    } else {
        // Engineering polymers (PLA, PETG, ABS, Nylon)
        0.30 * sut
    }
}

/// Evaluate High-Cycle Fatigue life (Basquin S-N) and Modified Goodman / Soderberg safety factors
/// from peak cyclic Von Mises stress `sigma_max_pa`.
pub fn evaluate_fatigue(mat: &Material, sigma_max_pa: f64, spec: FatigueSpec) -> FatigueResult {
    let r = spec.stress_ratio_r.clamp(-1.0, 0.99);
    let ka = spec.surface_factor.clamp(0.1, 1.0);
    let sut = mat.ultimate_strength.max(mat.yield_strength).max(1.0);
    let sy = mat.yield_strength.max(1.0);
    let se = (material_endurance_limit_pa(mat) * ka).max(1.0);

    // Basquin S-N curve anchored at (10^3, 0.90*Sut) and (10^6, Se)
    let s1000 = (0.90 * sut).max(se * 1.01);
    let b = -(1.0 / 3.0) * (s1000 / se).log10();
    let a = (s1000 * s1000) / se;

    let n_target = spec.target_cycles.max(1.0e3);
    let s_target = if n_target >= 1.0e6 {
        se
    } else {
        (a * n_target.powf(b)).clamp(se, s1000)
    };

    let sigma_max = sigma_max_pa.max(0.0);
    let sigma_a = 0.5 * (1.0 - r) * sigma_max;
    let sigma_m = 0.5 * (1.0 + r) * sigma_max;
    let sigma_m_pos = sigma_m.max(0.0);

    let inv_goodman = sigma_a / s_target + sigma_m_pos / sut;
    let goodman_fos = if inv_goodman > 1e-12 {
        (1.0 / inv_goodman).min(999.0)
    } else {
        999.0
    };

    let inv_soderberg = sigma_a / s_target + sigma_m_pos / sy;
    let soderberg_fos = if inv_soderberg > 1e-12 {
        (1.0 / inv_soderberg).min(999.0)
    } else {
        999.0
    };

    // Equivalent fully-reversed alternating stress via Modified Goodman
    let (infinite_life, predicted_cycles) = if sigma_m_pos >= sut {
        (false, 1.0)
    } else {
        let sigma_ar = sigma_a / (1.0 - sigma_m_pos / sut);
        if sigma_ar <= se {
            (true, 1.0e9)
        } else {
            let nf = (sigma_ar / a).powf(1.0 / b).clamp(1.0, 1.0e9);
            (false, nf)
        }
    };

    FatigueResult {
        target_cycles: n_target,
        stress_ratio_r: r,
        endurance_limit_mpa: se * 1e-6,
        target_fatigue_strength_mpa: s_target * 1e-6,
        alternating_stress_mpa: sigma_a * 1e-6,
        mean_stress_mpa: sigma_m * 1e-6,
        goodman_fos,
        soderberg_fos,
        predicted_cycles,
        infinite_life,
        basquin_a_mpa: a * 1e-6,
        basquin_b: b,
    }
}

/// Standard Linear Elastic Fracture Mechanics (LEFM) crack geometry models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrackType {
    /// Center through-thickness crack of half-length `a` (total `2a`) in plate of width `W` (Feddersen secant correction).
    Through,
    /// Single-edge crack of depth `a` in plate of width `W` (Tada-Paris-Irwin exact formula, Y -> 1.1215).
    Edge,
    /// Semi-elliptical surface crack of depth `a` and aspect ratio `a/c` in thickness `t = W` (Newman-Raju 1981).
    Surface,
}

impl CrackType {
    pub fn as_str(&self) -> &'static str {
        match self {
            CrackType::Through => "through",
            CrackType::Edge => "edge",
            CrackType::Surface => "surface",
        }
    }
}

/// Handbook fracture toughness & Paris-Erdogan crack growth constants for a material.
#[derive(Debug, Clone, Copy)]
pub struct MaterialFractureProps {
    /// Plane-strain fracture toughness K_Ic [MPa*sqrt(m)].
    pub k_ic_mpa_sqrt_m: f64,
    /// Fatigue crack propagation threshold Delta K_th [MPa*sqrt(m)].
    pub dk_th_mpa_sqrt_m: f64,
    /// Paris law coefficient C [m/cycle / (MPa*sqrt(m))^m].
    pub paris_c: f64,
    /// Paris law exponent m [dimensionless].
    pub paris_m: f64,
}

/// Return handbook LEFM fracture toughness and Paris-Erdogan constants for built-in alloys & composites.
pub fn material_fracture_props(mat: &Material) -> MaterialFractureProps {
    let id = mat.id.to_ascii_lowercase();
    if id.contains("al6061") {
        MaterialFractureProps {
            k_ic_mpa_sqrt_m: 29.0,
            dk_th_mpa_sqrt_m: 3.0,
            paris_c: 2.0e-11,
            paris_m: 3.2,
        }
    } else if id.contains("al7075") {
        MaterialFractureProps {
            k_ic_mpa_sqrt_m: 24.0,
            dk_th_mpa_sqrt_m: 2.5,
            paris_c: 5.0e-11,
            paris_m: 3.3,
        }
    } else if id.contains("ti_6al_4v") || id.contains("ti6") {
        MaterialFractureProps {
            k_ic_mpa_sqrt_m: 75.0,
            dk_th_mpa_sqrt_m: 4.5,
            paris_c: 1.5e-11,
            paris_m: 3.1,
        }
    } else if id.contains("steel_4140") || id.contains("4340") {
        MaterialFractureProps {
            k_ic_mpa_sqrt_m: 60.0,
            dk_th_mpa_sqrt_m: 5.0,
            paris_c: 6.9e-12,
            paris_m: 3.0,
        }
    } else if id.contains("steel_304") || id.contains("316") {
        MaterialFractureProps {
            k_ic_mpa_sqrt_m: 110.0,
            dk_th_mpa_sqrt_m: 6.0,
            paris_c: 3.5e-12,
            paris_m: 3.1,
        }
    } else if id.contains("inconel") || id.contains("718") {
        MaterialFractureProps {
            k_ic_mpa_sqrt_m: 95.0,
            dk_th_mpa_sqrt_m: 5.5,
            paris_c: 4.0e-12,
            paris_m: 3.2,
        }
    } else if id.contains("copper") {
        MaterialFractureProps {
            k_ic_mpa_sqrt_m: 45.0,
            dk_th_mpa_sqrt_m: 3.5,
            paris_c: 1.0e-11,
            paris_m: 3.3,
        }
    } else if id.contains("cfrp") {
        MaterialFractureProps {
            k_ic_mpa_sqrt_m: 35.0,
            dk_th_mpa_sqrt_m: 4.0,
            paris_c: 1.0e-12,
            paris_m: 4.5,
        }
    } else {
        // Engineering polymers (PLA, PETG, ABS, Nylon PA12)
        MaterialFractureProps {
            k_ic_mpa_sqrt_m: 3.5,
            dk_th_mpa_sqrt_m: 0.5,
            paris_c: 1.0e-9,
            paris_m: 3.8,
        }
    }
}

/// Configuration for LEFM & Paris-Erdogan fatigue crack growth damage-tolerance audit.
#[derive(Debug, Clone, Copy)]
pub struct FractureSpec {
    pub crack_type: CrackType,
    /// Initial NDT-detectable crack depth/half-length a0 [m] (default 0.5 mm = 5e-4 m).
    pub initial_crack_m: f64,
    /// Finite plate width / wall thickness W [m] (<= 0 means infinite plate).
    pub width_m: f64,
    /// Semi-elliptical surface crack aspect ratio a/c (default 0.5).
    pub aspect_ratio_a_over_c: f64,
    /// Cyclic stress ratio R = sigma_min / sigma_max (default 0.1).
    pub stress_ratio_r: f64,
    /// Optional nominal tensile stress override [Pa]; if None, uses FEA peak 1st principal stress sigma_1.
    pub nominal_stress_pa: Option<f64>,
    /// Optional material property overrides.
    pub k_ic_override: Option<f64>,
    pub dk_th_override: Option<f64>,
    pub paris_c_override: Option<f64>,
    pub paris_m_override: Option<f64>,
}

impl Default for FractureSpec {
    fn default() -> Self {
        Self {
            crack_type: CrackType::Edge,
            initial_crack_m: 0.5e-3,
            width_m: 0.0,
            aspect_ratio_a_over_c: 0.5,
            stress_ratio_r: 0.1,
            nominal_stress_pa: None,
            k_ic_override: None,
            dk_th_override: None,
            paris_c_override: None,
            paris_m_override: None,
        }
    }
}

/// One sampled point on the Paris crack-growth curve `a(N)`.
#[derive(Debug, Clone, Copy)]
pub struct CrackGrowthPoint {
    pub cycles: f64,
    pub crack_length_mm: f64,
    pub delta_k_mpa_sqrt_m: f64,
}

/// Complete LEFM fracture mechanics & Paris-Erdogan damage-tolerance audit result.
#[derive(Debug, Clone)]
pub struct FractureResult {
    pub crack_type: CrackType,
    pub sigma_max_mpa: f64,
    pub delta_sigma_mpa: f64,
    pub stress_ratio_r: f64,
    pub initial_crack_mm: f64,
    pub width_mm: f64,
    pub geometry_factor_y0: f64,
    pub y_deep_point: Option<f64>,
    pub y_surface_point: Option<f64>,
    pub k_i_mpa_sqrt_m: f64,
    pub delta_k_0_mpa_sqrt_m: f64,
    pub k_ic_mpa_sqrt_m: f64,
    pub dk_th_mpa_sqrt_m: f64,
    pub paris_c: f64,
    pub paris_m: f64,
    /// Brittle fracture safety factor SF_K = K_Ic / K_I(a0).
    pub fracture_safety_factor: f64,
    /// Critical unstable crack length a_c where K_I(a_c) = K_Ic [mm].
    pub critical_crack_mm: f64,
    /// True if Delta K(a0) <= Delta K_th (no fatigue crack propagation).
    pub arrested: bool,
    /// True if a0 >= a_c or K_I(a0) >= K_Ic (immediate unstable fracture).
    pub unstable_now: bool,
    /// Remaining fatigue crack propagation cycles N_prop from a0 to a_c (1e12 if arrested).
    pub propagation_cycles: f64,
    /// Recommended aerospace NDT inspection interval N_inspect = N_prop / 2.
    pub inspection_interval_cycles: f64,
    pub growth_curve: Vec<CrackGrowthPoint>,
}

/// Compute exact LEFM dimensionless geometry correction factor `Y(a/W)`.
/// For `CrackType::Surface` (Newman-Raju 1981), returns `(Y_governing, Some(Y_deep), Some(Y_surface))`.
pub fn lefm_geometry_factor(
    crack_type: CrackType,
    a_m: f64,
    width_m: f64,
    aspect_ratio: f64,
) -> (f64, Option<f64>, Option<f64>) {
    let xi = if width_m > 1e-12 {
        (a_m / width_m).clamp(0.0, 0.94)
    } else {
        0.0
    };
    match crack_type {
        CrackType::Through => {
            if xi <= 1e-12 {
                (1.0, None, None)
            } else {
                // Feddersen finite-width secant correction: sqrt(sec(pi * a / W))
                let arg = (std::f64::consts::PI * xi.min(0.475)).min(1.52);
                let y = (1.0 / arg.cos().max(1e-6)).sqrt();
                (y, None, None)
            }
        }
        CrackType::Edge => {
            // Tada-Paris-Irwin single-edge tension formula (exact Y(0) = 1.1215, valid to xi -> 0.94)
            if xi <= 1e-12 {
                (1.1215, None, None)
            } else {
                let half_pi_xi = 0.5 * std::f64::consts::PI * xi;
                let tan_term = (half_pi_xi.tan() / half_pi_xi).sqrt();
                let sin_term = (1.0 - half_pi_xi.sin()).powi(3);
                let y = tan_term * (0.7515 + 2.02 * xi + 0.37 * sin_term)
                    / half_pi_xi.cos().max(1e-6);
                (y, None, None)
            }
        }
        CrackType::Surface => {
            // Newman-Raju (1981) NASA TP-1578 semi-elliptical surface crack under tension
            let ac = aspect_ratio.clamp(0.05, 1.0);
            let at = xi.min(0.85);
            let q = 1.0 + 1.464 * ac.powf(1.65);
            let m1 = 1.13 - 0.09 * ac;
            let m2 = -0.54 + 0.89 / (0.2 + ac);
            let m3 = 0.5 - 1.0 / (0.65 + ac) + 14.0 * (1.0 - ac).powi(24);
            let f_base = m1 + m2 * at * at + m3 * at.powi(4);
            let inv_sqrt_q = 1.0 / q.sqrt();
            // Deepest point phi = pi/2 (g = 1.0, f_phi = 1.0)
            let y_deep = (f_base * inv_sqrt_q).max(0.1);
            // Surface tip phi = 0 (g = 1 + 0.1 + 0.35*(a/t)^2, f_phi = sqrt(a/c))
            let g_surf = 1.1 + 0.35 * at * at;
            let y_surf = (f_base * g_surf * ac.sqrt() * inv_sqrt_q).max(0.1);
            (y_deep.max(y_surf), Some(y_deep), Some(y_surf))
        }
    }
}

/// Evaluate LEFM stress intensity factor K_I, brittle fracture safety factor SF_K, exact critical
/// crack length a_c, and adaptive RK4 Paris-Erdogan fatigue crack propagation life N_prop.
pub fn evaluate_fracture(
    mat: &Material,
    peak_principal_stress_pa: f64,
    spec: &FractureSpec,
) -> FractureResult {
    let base = material_fracture_props(mat);
    let k_ic = spec.k_ic_override.unwrap_or(base.k_ic_mpa_sqrt_m).max(0.1);
    let dk_th = spec.dk_th_override.unwrap_or(base.dk_th_mpa_sqrt_m).max(0.0);
    let paris_c = spec.paris_c_override.unwrap_or(base.paris_c).max(1e-30);
    let paris_m = spec.paris_m_override.unwrap_or(base.paris_m).max(0.5);

    let sigma_max_mpa = (spec
        .nominal_stress_pa
        .unwrap_or(peak_principal_stress_pa)
        * 1e-6)
        .max(0.0);
    let r_clamped = spec.stress_ratio_r.clamp(-1.0, 0.99);
    // Effective cyclic stress range Delta_sigma = (1 - R) * sigma_max (tensile closure for R < 0 -> sigma_max)
    let r_eff = r_clamped.max(0.0);
    let delta_sigma_mpa = ((1.0 - r_eff) * sigma_max_mpa).max(0.0);
    let a0 = spec.initial_crack_m.max(1e-7);
    let w = spec.width_m.max(0.0);
    let ac_ratio = spec.aspect_ratio_a_over_c.clamp(0.05, 1.0);

    let (y0, y_deep, y_surf) = lefm_geometry_factor(spec.crack_type, a0, w, ac_ratio);
    let k_of_a = |a: f64| -> f64 {
        let (y, _, _) = lefm_geometry_factor(spec.crack_type, a, w, ac_ratio);
        y * sigma_max_mpa * (std::f64::consts::PI * a).sqrt()
    };

    let k_i_0 = k_of_a(a0);
    let dk_0 = y0 * delta_sigma_mpa * (std::f64::consts::PI * a0).sqrt();
    let sf_k = if k_i_0 > 1e-12 {
        (k_ic / k_i_0).min(999.0)
    } else {
        999.0
    };

    // Exact critical unstable crack length a_c solving K_I(a_c) = K_Ic
    let a_limit = if w > 1e-12 {
        match spec.crack_type {
            CrackType::Through => 0.475 * w,
            CrackType::Edge => 0.92 * w,
            CrackType::Surface => 0.85 * w,
        }
    } else {
        1.0e4
    };

    let a_c = if sigma_max_mpa <= 1e-9 {
        a_limit
    } else if spec.crack_type == CrackType::Through && w <= 1e-12 {
        // Exact closed-form infinite center crack: a_c = (K_Ic / sigma)^2 / pi
        (k_ic / sigma_max_mpa).powi(2) / std::f64::consts::PI
    } else if k_of_a(a_limit) <= k_ic {
        a_limit
    } else {
        let mut lo = 1e-12_f64;
        let mut hi = a_limit;
        for _ in 0..70 {
            let mid = 0.5 * (lo + hi);
            if k_of_a(mid) < k_ic {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    let unstable_now = k_i_0 >= k_ic || a0 >= a_c;
    let arrested = !unstable_now && (delta_sigma_mpa <= 1e-12 || dk_0 <= dk_th);

    let mut growth_curve = Vec::new();
    let propagation_cycles = if unstable_now {
        growth_curve.push(CrackGrowthPoint {
            cycles: 0.0,
            crack_length_mm: a0 * 1e3,
            delta_k_mpa_sqrt_m: dk_0,
        });
        0.0
    } else if arrested {
        growth_curve.push(CrackGrowthPoint {
            cycles: 0.0,
            crack_length_mm: a0 * 1e3,
            delta_k_mpa_sqrt_m: dk_0,
        });
        1.0e12
    } else {
        // Adaptive RK4 integration of dN/du = a / (C * (Delta K(a))^m) in log-crack coordinate u = ln(a)
        let dn_du = |u: f64| -> f64 {
            let a = u.exp();
            let (y, _, _) = lefm_geometry_factor(spec.crack_type, a, w, ac_ratio);
            let dk = (y * delta_sigma_mpa * (std::f64::consts::PI * a).sqrt()).max(1e-15);
            a / (paris_c * dk.powf(paris_m))
        };
        let rk4_step = |u: f64, du: f64| -> f64 {
            let k1 = dn_du(u);
            let k2 = dn_du(u + 0.5 * du);
            let k3 = dn_du(u + 0.5 * du);
            let k4 = dn_du(u + du);
            (du / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        };

        let u0 = a0.ln();
        let uc = a_c.ln();
        let n_sample_segs = 12usize;
        let du_seg = (uc - u0) / n_sample_segs as f64;
        let mut total_n = 0.0_f64;

        growth_curve.push(CrackGrowthPoint {
            cycles: 0.0,
            crack_length_mm: a0 * 1e3,
            delta_k_mpa_sqrt_m: dk_0,
        });

        for seg in 0..n_sample_segs {
            let mut u = u0 + seg as f64 * du_seg;
            let u_end = if seg + 1 == n_sample_segs {
                uc
            } else {
                u0 + (seg + 1) as f64 * du_seg
            };
            let mut h = (u_end - u) * 0.25;
            let mut sub_iters = 0usize;
            while u < u_end - 1e-15 && sub_iters < 4000 {
                sub_iters += 1;
                if u + h > u_end {
                    h = u_end - u;
                }
                let full = rk4_step(u, h);
                let half = rk4_step(u, 0.5 * h) + rk4_step(u + 0.5 * h, 0.5 * h);
                let err = (half - full).abs();
                let tol = 1e-9 * half.abs().max(1.0);
                if err <= tol || h <= 1e-12 * (uc - u0) {
                    // Richardson extrapolation (5th-order local accuracy)
                    total_n += half + (half - full) / 15.0;
                    u += h;
                    if err < 0.05 * tol {
                        h = (h * 2.0).min(u_end - u);
                    }
                } else {
                    h *= 0.5;
                }
            }
            let a_cur = u_end.exp();
            let (y_cur, _, _) = lefm_geometry_factor(spec.crack_type, a_cur, w, ac_ratio);
            let dk_cur = y_cur * delta_sigma_mpa * (std::f64::consts::PI * a_cur).sqrt();
            growth_curve.push(CrackGrowthPoint {
                cycles: total_n,
                crack_length_mm: a_cur * 1e3,
                delta_k_mpa_sqrt_m: dk_cur,
            });
        }
        total_n
    };

    let inspection_interval_cycles = if arrested {
        1.0e12
    } else {
        0.5 * propagation_cycles
    };

    FractureResult {
        crack_type: spec.crack_type,
        sigma_max_mpa,
        delta_sigma_mpa,
        stress_ratio_r: r_clamped,
        initial_crack_mm: a0 * 1e3,
        width_mm: w * 1e3,
        geometry_factor_y0: y0,
        y_deep_point: y_deep,
        y_surface_point: y_surf,
        k_i_mpa_sqrt_m: k_i_0,
        delta_k_0_mpa_sqrt_m: dk_0,
        k_ic_mpa_sqrt_m: k_ic,
        dk_th_mpa_sqrt_m: dk_th,
        paris_c,
        paris_m,
        fracture_safety_factor: sf_k,
        critical_crack_mm: a_c * 1e3,
        arrested,
        unstable_now,
        propagation_cycles,
        inspection_interval_cycles,
        growth_curve,
    }
}

/// Geometry class for classical Hertzian elastic contact mechanics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HertzContactType {
    /// Point contact: sphere-on-flat (`r2 = None`), sphere-on-sphere (`r2 > 0`), or ball-in-socket (`r2 < 0`).
    Sphere,
    /// Line contact: cylinder-on-flat (`r2 = None`) or parallel cylinders / gear teeth (`r2 > 0`).
    Cylinder,
    /// Conforming internal cylindrical line contact: pin (`r1`) inside bore (`r2 > r1`), `1/R* = 1/r1 - 1/r2`.
    PinInHole,
}

impl HertzContactType {
    pub fn as_str(&self) -> &'static str {
        match self {
            HertzContactType::Sphere => "sphere",
            HertzContactType::Cylinder => "cylinder",
            HertzContactType::PinInHole => "pin_in_hole",
        }
    }
}

/// Configuration for classical Hertzian elastic contact & subsurface shear spalling audit.
#[derive(Debug, Clone)]
pub struct HertzSpec {
    pub contact_type: HertzContactType,
    /// Radius of body 1 (sphere, roller, or pin) [m].
    pub r1_m: f64,
    /// Optional radius of counterface body 2 [m] (`None` = flat half-space; for `PinInHole`, hole radius `> r1_m`).
    pub r2_m: Option<f64>,
    /// Line-contact axial length `L` [m] (used for `Cylinder` and `PinInHole`; default 10 mm).
    pub length_m: Option<f64>,
    /// Optional explicit normal contact force `F` [N]; if `None`, derived from FEA anchor reaction force.
    pub force_n: Option<f64>,
    /// Optional named `fix(...)` anchor whose 3D reaction force drives the contact load.
    pub anchor: Option<String>,
    /// Optional counterface material ID (`None` = self-mated with model material).
    pub mat2_id: Option<String>,
}

/// Complete Hertzian contact pressure, indentation, subsurface shear stress, and spalling audit result.
#[derive(Debug, Clone)]
pub struct HertzResult {
    pub contact_type: HertzContactType,
    pub material_1: String,
    pub material_2: String,
    pub force_n: f64,
    pub force_source: String,
    pub r1_mm: f64,
    pub r2_mm: Option<f64>,
    pub effective_radius_mm: f64,
    pub contact_length_mm: Option<f64>,
    pub effective_modulus_gpa: f64,
    /// Point-contact circle radius `a` [mm] or line-contact half-width `b` [mm].
    pub contact_half_width_mm: f64,
    pub contact_area_mm2: f64,
    /// Peak Hertzian normal pressure `p0` [MPa].
    pub max_pressure_mpa: f64,
    pub mean_pressure_mpa: f64,
    /// Normal elastic approach / indentation `delta` [mm].
    pub approach_mm: f64,
    /// Exact subsurface maximum principal shear stress `tau_max` [MPa].
    pub max_subsurface_shear_mpa: f64,
    /// Depth `z_tau` beneath the contact surface where `tau_max` occurs [mm].
    pub max_shear_depth_mm: f64,
    /// Dimensionless depth `z_tau / a` (point) or `z_tau / b` (line).
    pub max_shear_depth_ratio: f64,
    /// Peak subsurface Von Mises equivalent stress along symmetry axis [MPa].
    pub subsurface_von_mises_mpa: f64,
    /// Governing Tresca shear yield limit `tau_y = 0.5 * min(Sy1, Sy2)` [MPa].
    pub allowable_shear_mpa: f64,
    /// Governing subsurface contact-fatigue spalling shear limit [MPa].
    pub spalling_limit_mpa: f64,
    /// Subsurface static shear yield safety factor `SF_hertz = tau_y / tau_max`.
    pub shear_yield_fos: f64,
    /// Subsurface rolling/contact fatigue spalling safety factor `tau_spall / tau_max`.
    pub spalling_fos: f64,
    pub passes: bool,
}

fn golden_section_max<F: Fn(f64) -> f64>(f: F, mut a: f64, mut b: f64, iters: usize) -> (f64, f64) {
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..iters {
        if fc < fd {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = f(d);
        } else {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = f(c);
        }
    }
    let x = 0.5 * (a + b);
    (x, f(x))
}

fn material_spalling_shear_limit_pa(mat: &Material) -> f64 {
    let id_lo = mat.id.to_ascii_lowercase();
    let se_ratio = if id_lo.contains("steel") || id_lo.contains("inconel") || id_lo.contains("ti") {
        0.50
    } else if id_lo.contains("al") || id_lo.contains("copper") {
        0.35
    } else {
        0.30
    };
    let se = (se_ratio * mat.ultimate_strength).min(0.80 * mat.yield_strength);
    0.5 * se
}

/// Evaluate exact Hertzian elastic contact (`Sphere`, `Cylinder`, `PinInHole`) and subsurface
/// principal shear stress distribution per K.L. Johnson (*Contact Mechanics*, 1985).
pub fn evaluate_hertz(
    mat1: &Material,
    mat2: &Material,
    spec: &HertzSpec,
    fallback_force_n: Option<f64>,
    force_source: &str,
) -> Result<HertzResult> {
    let r1 = spec.r1_m;
    if !r1.is_finite() || r1 <= 0.0 {
        return Err(VoigtError::InvalidInput(
            "Hertz contact radius r1 must be positive".into(),
        ));
    }
    let force_n = spec.force_n.or(fallback_force_n).unwrap_or(0.0);
    if !force_n.is_finite() || force_n <= 0.0 {
        return Err(VoigtError::InvalidInput(
            "Hertz contact force must be positive (specify force=... or run a loaded structural solve)"
                .into(),
        ));
    }

    let e1 = mat1.youngs_modulus;
    let nu1 = mat1.poissons_ratio;
    let e2 = mat2.youngs_modulus;
    let nu2 = mat2.poissons_ratio;
    let inv_e_star = (1.0 - nu1 * nu1) / e1 + (1.0 - nu2 * nu2) / e2;
    if !inv_e_star.is_finite() || inv_e_star <= 0.0 {
        return Err(VoigtError::InvalidInput(
            "Invalid elastic constants for Hertz contact".into(),
        ));
    }
    let e_star = 1.0 / inv_e_star;

    let r_star = match spec.contact_type {
        HertzContactType::PinInHole => {
            let r2 = spec.r2_m.ok_or_else(|| {
                VoigtError::InvalidInput("Hertz pin_in_hole requires hole radius r2 > r1".into())
            })?;
            if !r2.is_finite() || r2 <= r1 {
                return Err(VoigtError::InvalidInput(
                    "Hertz pin_in_hole requires hole radius r2 strictly greater than pin radius r1"
                        .into(),
                ));
            }
            (r1 * r2) / (r2 - r1)
        }
        HertzContactType::Sphere | HertzContactType::Cylinder => match spec.r2_m {
            None => r1,
            Some(r2) if r2.is_finite() && r2 > 0.0 => (r1 * r2) / (r1 + r2),
            Some(r2) if r2.is_finite() && r2 < 0.0 && r2.abs() > r1 => {
                (r1 * r2.abs()) / (r2.abs() - r1)
            }
            _ => {
                return Err(VoigtError::InvalidInput(
                    "Invalid counterface radius r2 for Hertz contact".into(),
                ));
            }
        },
    };

    let tau_y1 = 0.5 * mat1.yield_strength;
    let tau_y2 = 0.5 * mat2.yield_strength;
    let nu_gov = if tau_y1 <= tau_y2 { nu1 } else { nu2 };
    let tau_y_pa = tau_y1.min(tau_y2);
    let tau_spall_pa = material_spalling_shear_limit_pa(mat1).min(material_spalling_shear_limit_pa(mat2));

    let pi = std::f64::consts::PI;
    let (half_w_m, area_m2, p0_pa, p_mean_pa, approach_m, z_ratio, tau_ratio, vm_ratio, len_mm) =
        match spec.contact_type {
            HertzContactType::Sphere => {
                let a = (0.75 * force_n * r_star / e_star).cbrt();
                let p0 = 1.5 * force_n / (pi * a * a);
                let p_mean = (2.0 / 3.0) * p0;
                let area = pi * a * a;
                let delta = (a * a) / r_star;
                // Johnson Eq. (3.45): principal stresses along z-axis (zeta = z/a)
                let tau_fn = |zeta: f64| -> f64 {
                    let z2 = zeta * zeta;
                    let inv1z2 = 1.0 / (1.0 + z2);
                    let atan_term = if zeta <= 1e-12 {
                        0.0
                    } else {
                        zeta * (1.0 / zeta).atan()
                    };
                    let sz = -inv1z2;
                    let sr = -(1.0 + nu_gov) * (1.0 - atan_term) + 0.5 * inv1z2;
                    0.5 * (sr - sz).abs()
                };
                let (zr, tr) = golden_section_max(tau_fn, 0.0, 2.0, 64);
                // On symmetry axis sigma_r == sigma_theta, so Von Mises = |sigma_r - sigma_z| = 2*tau_1
                (a, area, p0, p_mean, delta, zr, tr, 2.0 * tr, None)
            }
            HertzContactType::Cylinder | HertzContactType::PinInHole => {
                let length = spec.length_m.unwrap_or(0.01);
                if !length.is_finite() || length <= 0.0 {
                    return Err(VoigtError::InvalidInput(
                        "Hertz line-contact length must be positive".into(),
                    ));
                }
                let b = (4.0 * force_n * r_star / (pi * length * e_star)).sqrt();
                let p0 = 2.0 * force_n / (pi * b * length);
                let p_mean = 0.25 * pi * p0;
                let area = 2.0 * b * length;
                let delta = match (spec.contact_type, spec.r2_m) {
                    (HertzContactType::Cylinder, Some(r2)) if r2 > 0.0 => {
                        let t1 = ((1.0 - nu1 * nu1) / e1) * ((4.0 * r1 / b).max(1.0).ln() - 0.5);
                        let t2 = ((1.0 - nu2 * nu2) / e2) * ((4.0 * r2 / b).max(1.0).ln() - 0.5);
                        ((force_n / (pi * length)) * (t1 + t2)).max(0.0)
                    }
                    _ => ((force_n / (pi * length * e_star)) * ((4.0 * r1 / b).max(1.0).ln() - 0.5))
                        .max(0.0),
                };
                // Johnson Eq. (4.46): plane-strain principal stresses along z-axis (zeta = z/b)
                let stress_xyz = |zeta: f64| -> (f64, f64, f64) {
                    let s = (1.0 + zeta * zeta).sqrt();
                    let sx = -(1.0 + 2.0 * zeta * zeta) / s + 2.0 * zeta;
                    let sz = -1.0 / s;
                    let sy = -2.0 * nu_gov * (s - zeta);
                    (sx, sy, sz)
                };
                let tau_fn = |zeta: f64| -> f64 {
                    let (sx, sy, sz) = stress_xyz(zeta);
                    let smax = sx.max(sy).max(sz);
                    let smin = sx.min(sy).min(sz);
                    0.5 * (smax - smin)
                };
                let vm_fn = |zeta: f64| -> f64 {
                    let (sx, sy, sz) = stress_xyz(zeta);
                    (0.5 * ((sx - sy).powi(2) + (sy - sz).powi(2) + (sz - sx).powi(2))).sqrt()
                };
                // Search both low-z and analytical golden-ratio region to cover all nu in [0, 0.5]
                let z_exact = (0.5 * (5.0_f64.sqrt() - 1.0)).sqrt();
                let (z1, t1) = golden_section_max(tau_fn, 0.0, z_exact, 64);
                let (z2, t2) = golden_section_max(tau_fn, 0.5, 1.5, 64);
                let t_ex = tau_fn(z_exact);
                let (mut zr, mut tr) = if t1 >= t2 { (z1, t1) } else { (z2, t2) };
                if t_ex >= tr {
                    zr = z_exact;
                    tr = t_ex;
                }
                let (_, vmr) = golden_section_max(vm_fn, 0.0, 2.0, 64);
                (
                    b,
                    area,
                    p0,
                    p_mean,
                    delta,
                    zr,
                    tr,
                    vmr,
                    Some(length * 1e3),
                )
            }
        };

    let tau_max_pa = tau_ratio * p0_pa;
    let vm_max_pa = vm_ratio * p0_pa;
    let shear_yield_fos = if tau_max_pa > 1e-6 {
        (tau_y_pa / tau_max_pa).min(999.0)
    } else {
        999.0
    };
    let spalling_fos = if tau_max_pa > 1e-6 {
        (tau_spall_pa / tau_max_pa).min(999.0)
    } else {
        999.0
    };

    Ok(HertzResult {
        contact_type: spec.contact_type,
        material_1: mat1.id.clone(),
        material_2: mat2.id.clone(),
        force_n,
        force_source: force_source.to_string(),
        r1_mm: r1 * 1e3,
        r2_mm: spec.r2_m.map(|v| v * 1e3),
        effective_radius_mm: r_star * 1e3,
        contact_length_mm: len_mm,
        effective_modulus_gpa: e_star * 1e-9,
        contact_half_width_mm: half_w_m * 1e3,
        contact_area_mm2: area_m2 * 1e6,
        max_pressure_mpa: p0_pa * 1e-6,
        mean_pressure_mpa: p_mean_pa * 1e-6,
        approach_mm: approach_m * 1e3,
        max_subsurface_shear_mpa: tau_max_pa * 1e-6,
        max_shear_depth_mm: z_ratio * half_w_m * 1e3,
        max_shear_depth_ratio: z_ratio,
        subsurface_von_mises_mpa: vm_max_pa * 1e-6,
        allowable_shear_mpa: tau_y_pa * 1e-6,
        spalling_limit_mpa: tau_spall_pa * 1e-6,
        shear_yield_fos,
        spalling_fos,
        passes: shear_yield_fos >= 1.5 && spalling_fos >= 1.2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::lookup_material;

    #[test]
    fn test_goodman_and_basquin_exactness() {
        let steel = lookup_material("Steel_4140").unwrap(); // Sut=1020 MPa, Sy=655 MPa -> Se = 510 MPa
        let res_rev = evaluate_fatigue(&steel, 255.0e6, FatigueSpec::default());
        assert!((res_rev.endurance_limit_mpa - 510.0).abs() < 1e-6);
        assert!((res_rev.goodman_fos - 2.0).abs() < 1e-6);
        assert!(res_rev.infinite_life);

        // Pulsating R = 0 at sigma_max = 400 MPa -> sigma_a = 200, sigma_m = 200
        // 1/n_G = 200/510 + 200/1020 = 600/1020 => n_G = 1.70 exact!
        let res_r0 = evaluate_fatigue(
            &steel,
            400.0e6,
            FatigueSpec {
                target_cycles: 1.0e6,
                stress_ratio_r: 0.0,
                surface_factor: 1.0,
            },
        );
        assert!((res_r0.goodman_fos - 1.7).abs() < 1e-6);
    }
}
