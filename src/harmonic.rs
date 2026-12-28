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
