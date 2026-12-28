use std::f64::consts::{PI, TAU};

use crate::element::element_stress_recovery;
use crate::error::{Result, VoigtError};
use crate::harmonic::material_endurance_limit_pa;
use crate::material::Material;
use crate::math::{StressTensor, Vec3, compact_sort_by, compact_sort_f64};
use crate::mesh::VolumeMesh;
use crate::modal::{ModalProblem, ModalResult, PointMass, assemble_structural_mass, solve_modal};
use crate::parallel::Timer;
use crate::structural::{ElasticFoundation, NodeConstraint};

/// Standard gravity [m/s^2] for converting PSD from g^2/Hz to (m/s^2)^2/Hz.
pub const STD_GRAVITY: f64 = 9.80665;

/// Single breakpoint `(freq_hz, g^2/Hz)` on a log-log piecewise base-acceleration PSD specification.
#[derive(Debug, Clone, Copy)]
pub struct PsdPoint {
    pub freq_hz: f64,
    pub g2_per_hz: f64,
}

/// NASA GEVS (GSFC-STD-7000) general environmental qualification random vibration PSD (14.1 Grms).
pub fn nasa_gevs_psd() -> Vec<PsdPoint> {
    vec![
        PsdPoint {
            freq_hz: 20.0,
            g2_per_hz: 0.026,
        },
        PsdPoint {
            freq_hz: 50.0,
            g2_per_hz: 0.16,
        },
        PsdPoint {
            freq_hz: 800.0,
            g2_per_hz: 0.16,
        },
        PsdPoint {
            freq_hz: 2000.0,
            g2_per_hz: 0.026,
        },
    ]
}

/// Specification for Modal-Superposition Base-Excitation Random Vibration PSD analysis
/// (NASA GEVS / MIL-STD-810 + Steinberg 3-Band Fatigue).
#[derive(Debug, Clone)]
pub struct RandomVibProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub foundations: Vec<ElasticFoundation>,
    pub point_masses: Vec<PointMass>,
    /// Log-log piecewise base-acceleration PSD breakpoints `(freq_hz, g^2/Hz)`.
    pub psd_curve: Vec<PsdPoint>,
    /// Base excitation direction (automatically normalized; default +Y `[0, 1, 0]`).
    pub excitation_dir: Vec3,
    /// Uniform modal viscous damping ratio zeta (e.g. 0.02 => Q = 25).
    pub damping_ratio: f64,
    /// Exposure duration [s] for Steinberg 3-band random vibration fatigue damage (e.g. 600 s).
    pub duration_s: f64,
    /// Number of lowest natural modes retained in modal superposition (default 8).
    pub num_modes: usize,
    pub incompatible_modes: bool,
}

impl RandomVibProblem {
    pub fn new(material: Material, psd_curve: Vec<PsdPoint>, damping_ratio: f64, duration_s: f64) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            foundations: Vec::new(),
            point_masses: Vec::new(),
            psd_curve,
            excitation_dir: Vec3::new(0.0, 1.0, 0.0),
            damping_ratio: damping_ratio.clamp(1e-4, 0.99),
            duration_s: duration_s.max(1.0),
            num_modes: 8,
            incompatible_modes: true,
        }
    }

    pub fn fix_nodes(&mut self, nodes: &[usize]) {
        for &n in nodes {
            self.constraints.push(NodeConstraint::fixed_all(n));
        }
    }
}

/// Modal participation summary along the base-excitation direction.
#[derive(Debug, Clone)]
pub struct ModalParticipation {
    pub mode_number: usize,
    pub freq_hz: f64,
    /// M-orthonormal modal participation factor Gamma_r = phi_r^T * M * r [sqrt(kg)].
    pub gamma: f64,
    /// Effective modal mass Gamma_r^2 [kg].
    pub effective_mass_kg: f64,
    /// Fraction of total structural mass participated by this mode.
    pub mass_fraction: f64,
}

/// Single frequency point on the computed response Power Spectral Density (PSD) curves.
#[derive(Debug, Clone)]
pub struct PsdSweepPoint {
    pub freq_hz: f64,
    /// Input base acceleration PSD [g^2/Hz].
    pub input_accel_g2_hz: f64,
    /// Relative displacement PSD at the peak-displacement node [m^2/Hz].
    pub resp_disp_m2_hz: f64,
    /// Absolute acceleration PSD at the peak-acceleration node [g^2/Hz].
    pub resp_accel_g2_hz: f64,
    /// Multiaxial Von Mises stress PSD at the peak-stress node [MPa^2/Hz].
    pub resp_vm_mpa2_hz: f64,
}

/// Steinberg 3-Band Random Vibration Fatigue Damage evaluation (1σ 68.3%, 2σ 27.1%, 3σ 4.33%).
#[derive(Debug, Clone)]
pub struct SteinbergFatigue {
    pub duration_s: f64,
    /// Zero-crossing / apparent frequency f_0 = (1 / 2pi) * sqrt(m_2 / m_0) [Hz].
    pub zero_crossing_hz: f64,
    /// Total positive zero-crossing cycles N_total = f_0 * T.
    pub total_cycles: f64,
    pub damage_1sigma: f64,
    pub damage_2sigma: f64,
    pub damage_3sigma: f64,
    /// Cumulative Miner's damage D = D_1 + D_2 + D_3 (passes when D < 1.0).
    pub total_damage: f64,
    pub passes: bool,
    /// Yield safety factor against 3-sigma peak Von Mises stress: Sy / (3 * sigma_vm_1sigma).
    pub fos_3sigma: f64,
    pub endurance_limit_mpa: f64,
}

/// Complete MIL-STD-810H / Aerospace frequency-domain spectral fatigue evaluation comparing
/// Steinberg 3-Band, Narrow-Band Rayleigh (Bendat/Miles), and Dirlik (1985) wideband rainflow methods.
#[derive(Debug, Clone)]
pub struct PsdFatigueResult {
    pub duration_h: f64,
    pub duration_s: f64,
    /// Stress PSD spectral moments in Hz units: `m_k = integral f^k * G_sigma(f) df` [MPa^2 * Hz^k].
    pub m0_mpa2: f64,
    pub m1_mpa2_hz: f64,
    pub m2_mpa2_hz2: f64,
    pub m4_mpa2_hz4: f64,
    pub sigma_rms_mpa: f64,
    /// Apparent zero-crossing frequency `f_0 = sqrt(m_2 / m_0)` [Hz].
    pub zero_crossing_hz: f64,
    /// Expected peak rate `f_p = sqrt(m_4 / m_2)` [Hz].
    pub peak_freq_hz: f64,
    /// Bandwidth irregularity factor `gamma = m_2 / sqrt(m_0 * m_4) = f_0 / f_p` in `(0, 1]`.
    pub irregularity_gamma: f64,
    /// Basquin S-N law `N * S^b = C` (with S in Pa).
    pub sn_slope_b: f64,
    pub sn_intercept_c_pa: f64,
    /// MIL-STD-810H Steinberg 3-band Miner damage & predicted life [hours].
    pub steinberg_damage: f64,
    pub steinberg_life_h: f64,
    /// Narrow-band Rayleigh closed-form damage & predicted life [hours].
    pub rayleigh_damage: f64,
    pub rayleigh_life_h: f64,
    /// Dirlik (1985) wideband rainflow damage & predicted life [hours].
    pub dirlik_damage: f64,
    pub dirlik_life_h: f64,
    pub dirlik_d1: f64,
    pub dirlik_d2: f64,
    pub dirlik_d3: f64,
    pub dirlik_q: f64,
    pub dirlik_r: f64,
    /// Governing spectral cumulative damage ratio (Dirlik).
    pub damage_ratio: f64,
    pub passes: bool,
}

/// Complete output of a Modal-Superposition Random Vibration PSD solve.
#[derive(Debug, Clone)]
pub struct RandomVibResult {
    /// Input base acceleration overall Grms = sqrt(integral S_a(f) df).
    pub input_grms: f64,
    pub max_disp_1sigma_m: f64,
    pub max_disp_3sigma_m: f64,
    pub peak_disp_node: usize,
    pub max_accel_1sigma_g: f64,
    pub max_accel_3sigma_g: f64,
    pub peak_accel_node: usize,
    pub max_vm_1sigma_pa: f64,
    pub max_vm_3sigma_pa: f64,
    pub peak_vm_node: usize,
    pub peak_vm_pos: Vec3,
    pub nodal_disp_1sigma_m: Vec<f64>,
    /// Signed 3-sigma displacement envelope vector field for 3D visualization & VTU/HTML5 export.
    pub nodal_disp_3sigma_vec: Vec<Vec3>,
    pub nodal_accel_1sigma_g: Vec<f64>,
    pub nodal_vm_1sigma_pa: Vec<f64>,
    pub nodal_vm_3sigma_pa: Vec<f64>,
    pub modal_participation: Vec<ModalParticipation>,
    pub response_psd: Vec<PsdSweepPoint>,
    pub steinberg: SteinbergFatigue,
    pub psd_fatigue: PsdFatigueResult,
    pub damping_ratio: f64,
    pub excitation_dir: Vec3,
    pub total_mass_kg: f64,
    pub solve_time_ms: f64,
}

/// Evaluate log-log piecewise PSD curve [g^2/Hz] at frequency `f_hz` (0 outside curve bounds).
pub fn eval_psd_log_log(sorted_curve: &[PsdPoint], f_hz: f64) -> f64 {
    if sorted_curve.is_empty() {
        return 0.0;
    }
    if sorted_curve.len() == 1 {
        return if (f_hz - sorted_curve[0].freq_hz).abs() < 1e-9 {
            sorted_curve[0].g2_per_hz.max(0.0)
        } else {
            0.0
        };
    }
    let f0 = sorted_curve[0].freq_hz;
    let f1 = sorted_curve[sorted_curve.len() - 1].freq_hz;
    if f_hz < f0 - 1e-12 || f_hz > f1 + 1e-12 {
        return 0.0;
    }
    if f_hz <= f0 {
        return sorted_curve[0].g2_per_hz.max(0.0);
    }
    if f_hz >= f1 {
        return sorted_curve[sorted_curve.len() - 1].g2_per_hz.max(0.0);
    }
    // Binary search for segment [a, b]
    let pos = sorted_curve.partition_point(|p| p.freq_hz < f_hz);
    let idx = pos.saturating_sub(1).min(sorted_curve.len() - 2);
    let a = sorted_curve[idx];
    let b = sorted_curve[idx + 1];
    if (b.freq_hz - a.freq_hz).abs() < 1e-12 {
        return a.g2_per_hz.max(0.0);
    }
    if a.freq_hz > 0.0 && b.freq_hz > a.freq_hz && a.g2_per_hz > 0.0 && b.g2_per_hz > 0.0 {
        let slope = (b.g2_per_hz / a.g2_per_hz).ln() / (b.freq_hz / a.freq_hz).ln();
        a.g2_per_hz * (f_hz / a.freq_hz).powf(slope)
    } else {
        let t = (f_hz - a.freq_hz) / (b.freq_hz - a.freq_hz);
        (a.g2_per_hz + t * (b.g2_per_hz - a.g2_per_hz)).max(0.0)
    }
}

/// Von Mises bilinear form `a^T A b` for 6-component Voigt stresses `[sxx, syy, szz, txy, tyz, tzx]`.
#[inline]
fn von_mises_bilinear(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a[0] * b[0]
        + a[1] * b[1]
        + a[2] * b[2]
        - 0.5 * (a[0] * b[1] + a[1] * b[0])
        - 0.5 * (a[1] * b[2] + a[2] * b[1])
        - 0.5 * (a[2] * b[0] + a[0] * b[2])
        + 3.0 * (a[3] * b[3] + a[4] * b[4] + a[5] * b[5])
}

/// High-precision Lanczos approximation of Euler's Gamma function `Gamma(z)` (`< 1e-14` rel error for `z > 0`).
pub fn gamma_fn(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI / ((PI * z).sin() * gamma_fn(1.0 - z));
    }
    let zm = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        x += c / (zm + i as f64);
    }
    let t = zm + 7.5;
    TAU.sqrt() * t.powf(zm + 0.5) * (-t).exp() * x
}

/// Extract Basquin S-N power-law constants `(C_pa, b)` for `N * S^b = C` (with S = stress amplitude [Pa])
/// anchored at `(10^3, 0.90*Sut)` and `(10^6, Se)`.
pub fn material_sn_power_law(mat: &Material) -> (f64, f64) {
    let sut = mat.ultimate_strength.max(mat.yield_strength).max(1.0);
    let se = material_endurance_limit_pa(mat).max(1.0);
    let s1000 = (0.90 * sut).max(se * 1.01);
    let b = (3.0 / (s1000 / se).log10()).clamp(1.0, 30.0);
    let c = 1.0e3 * s1000.powf(b);
    (c, b)
}

/// Evaluate exact frequency-domain random vibration fatigue damage and life [hours] from stress PSD
/// spectral moments `(m0, m1, m2, m4)` [Pa^2 * Hz^k] and S-N power law `N * S^b = C` (S in Pa)
/// across three aerospace standards: MIL-STD-810H Steinberg 3-Band, Narrow-Band Rayleigh, and Dirlik (1985).
pub fn evaluate_spectral_fatigue_from_moments(
    m0_pa2: f64,
    m1_pa2_hz: f64,
    m2_pa2_hz2: f64,
    m4_pa2_hz4: f64,
    sn_c_pa: f64,
    sn_b: f64,
    duration_s: f64,
) -> PsdFatigueResult {
    let t_s = duration_s.max(1e-6);
    let t_h = t_s / 3600.0;
    let m0 = m0_pa2.max(0.0);
    let m1 = m1_pa2_hz.max(0.0);
    let m2 = m2_pa2_hz2.max(0.0);
    let m4 = m4_pa2_hz4.max(0.0);
    let sigma_rms = m0.sqrt();
    let f0 = if m0 > 1e-30 && m2 > 0.0 {
        (m2 / m0).sqrt()
    } else {
        0.0
    };
    let fp = if m2 > 1e-30 && m4 > 0.0 {
        (m4 / m2).sqrt()
    } else {
        f0
    };
    let gamma = if m0 > 1e-30 && m4 > 1e-30 {
        (m2 / (m0 * m4).sqrt()).clamp(1e-6, 1.0)
    } else {
        1.0
    };
    let xm = if m0 > 1e-30 && m4 > 1e-30 {
        ((m1 / m0) * (m2 / m4).sqrt()).clamp(1e-6, 1.0)
    } else {
        gamma
    };

    let c_sn = sn_c_pa.max(1e-30);
    let b = sn_b.clamp(0.5, 40.0);

    // 1. MIL-STD-810H Steinberg 3-band: 68.31% @ 1σ, 27.1% @ 2σ, 4.33% @ 3σ
    let sb_factor = 0.6831 + 0.271 * 2.0_f64.powf(b) + 0.0433 * 3.0_f64.powf(b);
    let steinberg_damage = if sigma_rms > 0.0 && f0 > 0.0 {
        (f0 * t_s / c_sn) * sigma_rms.powf(b) * sb_factor
    } else {
        0.0
    };

    // 2. Narrow-Band Rayleigh (Bendat/Miles): D_R = (f_0 * T / C) * (sqrt(2)*sigma_rms)^b * Gamma(1 + b/2)
    let g_half = gamma_fn(1.0 + 0.5 * b);
    let sqrt2_b = 2.0_f64.powf(0.5 * b);
    let rayleigh_damage = if sigma_rms > 0.0 && f0 > 0.0 {
        (f0 * t_s / c_sn) * sigma_rms.powf(b) * sqrt2_b * g_half
    } else {
        0.0
    };

    // 3. Dirlik (1985) empirical wideband rainflow distribution
    let (d1, d2, d3, q, r) = if 1.0 - gamma <= 1e-9 || (xm - gamma * gamma).abs() <= 1e-12 {
        (0.0, 0.0, 1.0, 1.0, 1.0)
    } else {
        let d1_raw = (2.0 * (xm - gamma * gamma) / (1.0 + gamma * gamma)).clamp(0.0, 1.0);
        let denom_r = 1.0 - gamma - d1_raw + d1_raw * d1_raw;
        let r_raw = if denom_r.abs() > 1e-12 {
            ((gamma - xm - d1_raw * d1_raw) / denom_r).clamp(1e-6, 1.0 - 1e-6)
        } else {
            0.5
        };
        let d2_raw = (denom_r / (1.0 - r_raw)).clamp(0.0, 1.0 - d1_raw);
        let d3_raw = (1.0 - d1_raw - d2_raw).clamp(0.0, 1.0);
        let q_raw = if d1_raw > 1e-12 {
            (1.25 * (gamma - d3_raw - d2_raw * r_raw) / d1_raw).max(1e-6)
        } else {
            1.0
        };
        (d1_raw, d2_raw, d3_raw, q_raw, r_raw)
    };

    let dirlik_damage = if sigma_rms > 0.0 && fp > 0.0 {
        let g_full = gamma_fn(1.0 + b);
        let term_exp = if d1 > 0.0 { d1 * q.powf(b) * g_full } else { 0.0 };
        let term_ray = sqrt2_b * g_half * (d2 * r.powf(b) + d3);
        (fp * t_s / c_sn) * sigma_rms.powf(b) * (term_exp + term_ray)
    } else {
        0.0
    };

    let to_life_h = |d: f64| -> f64 {
        if d > 1e-18 {
            (t_h / d).min(1.0e9)
        } else {
            1.0e9
        }
    };

    PsdFatigueResult {
        duration_h: t_h,
        duration_s: t_s,
        m0_mpa2: m0 * 1e-12,
        m1_mpa2_hz: m1 * 1e-12,
        m2_mpa2_hz2: m2 * 1e-12,
        m4_mpa2_hz4: m4 * 1e-12,
        sigma_rms_mpa: sigma_rms * 1e-6,
        zero_crossing_hz: f0,
        peak_freq_hz: fp,
        irregularity_gamma: gamma,
        sn_slope_b: b,
        sn_intercept_c_pa: c_sn,
        steinberg_damage,
        steinberg_life_h: to_life_h(steinberg_damage),
        rayleigh_damage,
        rayleigh_life_h: to_life_h(rayleigh_damage),
        dirlik_damage,
        dirlik_life_h: to_life_h(dirlik_damage),
        dirlik_d1: d1,
        dirlik_d2: d2,
        dirlik_d3: d3,
        dirlik_q: q,
        dirlik_r: r,
        damage_ratio: dirlik_damage,
        passes: dirlik_damage < 1.0 && steinberg_damage < 1.0,
    }
}

/// Evaluate spectral fatigue (Steinberg / Rayleigh / Dirlik) for a Voigt `Material` from stress PSD moments.
pub fn evaluate_spectral_fatigue(
    mat: &Material,
    m0_pa2: f64,
    m1_pa2_hz: f64,
    m2_pa2_hz2: f64,
    m4_pa2_hz4: f64,
    duration_s: f64,
) -> PsdFatigueResult {
    let (c_pa, b) = material_sn_power_law(mat);
    evaluate_spectral_fatigue_from_moments(m0_pa2, m1_pa2_hz, m2_pa2_hz2, m4_pa2_hz4, c_pa, b, duration_s)
}

/// Compute Steinberg 3-Band Random Vibration Fatigue Damage from 1-sigma Von Mises stress [Pa],
/// apparent zero-crossing frequency `f0_hz`, exposure `duration_s`, and material properties.
pub fn evaluate_steinberg_fatigue(
    mat: &Material,
    sigma_vm_1sigma_pa: f64,
    zero_crossing_hz: f64,
    duration_s: f64,
) -> SteinbergFatigue {
    let sut = mat.ultimate_strength.max(mat.yield_strength).max(1.0);
    let sy = mat.yield_strength.max(1.0);
    let se = material_endurance_limit_pa(mat).max(1.0);

    // Basquin S-N law: S(N) = A * N^b anchored at (10^3, 0.90*Sut) and (10^6, Se)
    let s1000 = (0.90 * sut).max(se * 1.01);
    let b = -(1.0 / 3.0) * (s1000 / se).log10();
    let a = (s1000 * s1000) / se;

    let n_total = (zero_crossing_hz.max(0.0) * duration_s.max(0.0)).max(0.0);
    let band_damage = |frac: f64, sigma_pa: f64| -> f64 {
        let n_band = frac * n_total;
        if n_band <= 0.0 || sigma_pa <= 1.0 {
            return 0.0;
        }
        let n_allow = if sigma_pa >= sut {
            1.0
        } else {
            (sigma_pa / a).powf(1.0 / b).max(1.0)
        };
        n_band / n_allow
    };

    let s1 = sigma_vm_1sigma_pa.max(0.0);
    let d1 = band_damage(0.683, s1);
    let d2 = band_damage(0.271, 2.0 * s1);
    let d3 = band_damage(0.0433, 3.0 * s1);
    let total_damage = d1 + d2 + d3;

    let sigma_3 = 3.0 * s1;
    let fos_3sigma = if sigma_3 > 1e-6 {
        (sy / sigma_3).min(999.0)
    } else {
        999.0
    };

    SteinbergFatigue {
        duration_s,
        zero_crossing_hz,
        total_cycles: n_total,
        damage_1sigma: d1,
        damage_2sigma: d2,
        damage_3sigma: d3,
        total_damage,
        passes: total_damage < 1.0 && fos_3sigma >= 1.0,
        fos_3sigma,
        endurance_limit_mpa: se * 1e-6,
    }
}

/// Solve 3D Modal-Superposition Random Vibration Power Spectral Density (PSD) analysis
/// with exact cross-modal correlation, nodal 1σ/3σ displacement, acceleration (Grms),
/// Preumont/Segalman-Fulcher multiaxial Von Mises stress RMS, and Steinberg 3-band fatigue.
pub fn solve_random_vibration(
    mesh: &VolumeMesh,
    problem: &RandomVibProblem,
) -> Result<RandomVibResult> {
    if !(problem.damping_ratio.is_finite() && problem.damping_ratio > 0.0) {
        return Err(VoigtError::inv("Random vibration damping ratio must be positive finite"));
    }
    if problem.psd_curve.len() < 2 {
        return Err(VoigtError::inv("Random vibration PSD curve requires at least 2 (freq_hz, g^2/Hz) breakpoints"));
    }
    let dir = problem.excitation_dir.normalized();
    if dir.norm() < 0.5 {
        return Err(VoigtError::inv("Random vibration excitation direction must be non-zero"));
    }

    let mut curve = problem.psd_curve.clone();
    compact_sort_by(&mut curve, |a, b| a.freq_hz.total_cmp(&b.freq_hz));
    let f_min = curve[0].freq_hz;
    let f_max = curve[curve.len() - 1].freq_hz;
    if !(f_min > 0.0 && f_max > f_min && f_min.is_finite() && f_max.is_finite()) {
        return Err(VoigtError::inv("Random vibration PSD frequencies must be positive finite and strictly spanning f_min < f_max"));
    }
    for p in &curve {
        if !(p.g2_per_hz.is_finite() && p.g2_per_hz >= 0.0) {
            return Err(VoigtError::inv("Random vibration PSD amplitudes must be non-negative finite"));
        }
    }

    let t0 = Timer::now();
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;

    // 1. Solve natural modes & assemble consistent mass matrix for exact modal participation Gamma_r
    let mut modal_prob = ModalProblem::new(problem.material.clone(), problem.num_modes.max(1));
    modal_prob.constraints = problem.constraints.clone();
    modal_prob.foundations = problem.foundations.clone();
    modal_prob.point_masses = problem.point_masses.clone();
    modal_prob.incompatible_modes = problem.incompatible_modes;

    let modal = solve_modal(mesh, &modal_prob)?;
    let (m_full, total_mass_kg) =
        assemble_structural_mass(mesh, &problem.material, true, &problem.point_masses)?;

    // Build rigid-body unit influence vector r along excitation direction
    let mut r_vec = vec![0.0; n_dof];
    for i in 0..n_nodes {
        r_vec[3 * i] = dir.x;
        r_vec[3 * i + 1] = dir.y;
        r_vec[3 * i + 2] = dir.z;
    }
    let mut mr = vec![0.0; n_dof];
    m_full.spmv(&r_vec, &mut mr);

    let m_count = modal.modes.len();
    let mut omega_r = vec![0.0; m_count];
    let mut gamma_r = vec![0.0; m_count];
    let mut phi_modes: Vec<Vec<Vec3>> = Vec::with_capacity(m_count);
    let mut modal_participation = Vec::with_capacity(m_count);

    for (r, mode) in modal.modes.iter().enumerate() {
        omega_r[r] = mode.omega_rad_s;
        let sc = mode.m_norm_scale;
        let mut phi = Vec::with_capacity(n_nodes);
        let mut g_dot = 0.0;
        for (&d, mrc) in mode.displacements.iter().zip(mr.chunks_exact(3)) {
            let p = d * sc;
            g_dot += p.x * mrc[0] + p.y * mrc[1] + p.z * mrc[2];
            phi.push(p);
        }
        gamma_r[r] = g_dot;
        phi_modes.push(phi);
        let m_eff = g_dot * g_dot;
        modal_participation.push(ModalParticipation {
            mode_number: mode.mode_index,
            freq_hz: mode.frequency_hz,
            gamma: g_dot,
            effective_mass_kg: m_eff,
            mass_fraction: if total_mass_kg > 1e-15 {
                m_eff / total_mass_kg
            } else {
                0.0
            },
        });
    }

    // 2. Recover exact 6-component Voigt modal stress fields psi_r(node) for each M-orthonormal mode
    let multi = mesh.is_multi_material();
    let d_table: Vec<[[f64; 6]; 6]> = if multi {
        mesh.materials
            .iter()
            .map(Material::elasticity_matrix_voigt)
            .collect()
    } else {
        vec![problem.material.elasticity_matrix_voigt()]
    };

    let mut modal_stresses: Vec<Vec<[f64; 6]>> = Vec::with_capacity(m_count);
    for phi in &phi_modes {
        let mut u_flat = vec![0.0; n_dof];
        for (ni, &p) in phi.iter().enumerate() {
            u_flat[3 * ni] = p.x;
            u_flat[3 * ni + 1] = p.y;
            u_flat[3 * ni + 2] = p.z;
        }
        let mut acc = vec![[0.0; 6]; n_nodes];
        let mut wt = vec![0.0; n_nodes];
        for (ei, elem) in mesh.elements.iter().enumerate() {
            let mat_e = mesh.material_for_element(ei, &problem.material);
            let d_e = if multi {
                &d_table[mesh.material_index_for_element(ei)]
            } else {
                &d_table[0]
            };
            let (_c, node_s, vol) = element_stress_recovery(
                elem,
                &mesh.nodes,
                mat_e,
                d_e,
                &u_flat,
                None,
                problem.incompatible_modes,
            )?;
            let w = vol.max(1e-24);
            for (&ni, ns) in elem.nodes().iter().zip(node_s.iter()) {
                for (a, &sv) in acc[ni].iter_mut().zip(ns.voigt.iter()) {
                    *a += sv * w;
                }
                wt[ni] += w;
            }
        }
        let mut nodal_s = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            let inv = if wt[i] > 1e-30 { 1.0 / wt[i] } else { 0.0 };
            nodal_s.push(acc[i].map(|v| v * inv));
        }
        modal_stresses.push(nodal_s);
    }

    // 3. Build adaptive Lorentzian-clustered + log-spaced frequency integration grid
    let zeta = problem.damping_ratio;
    let mut freqs = Vec::with_capacity(220 + m_count * 64 + curve.len());
    for p in &curve {
        freqs.push(p.freq_hz);
    }
    let n_log = 180usize;
    let ln0 = f_min.ln();
    let ln1 = f_max.ln();
    for i in 0..=n_log {
        let t = i as f64 / n_log as f64;
        freqs.push((ln0 + t * (ln1 - ln0)).exp());
    }
    // Lorentzian tangent-clustered sampling around every modal peak in [f_min, f_max]
    // df/dtheta = zeta * fr * sec^2(theta) cancels the resonant Lorentzian peak exactly!
    let n_peak = 60usize;
    let th_lim = 0.5 * PI - 0.04;
    for mp in &modal_participation {
        let fr = mp.freq_hz;
        if fr > 0.0 {
            let bw = (zeta * fr).max(1e-3);
            for k in 0..=n_peak {
                let th = -th_lim + 2.0 * th_lim * (k as f64 / n_peak as f64);
                let f = fr + bw * th.tan();
                if f >= f_min && f <= f_max {
                    freqs.push(f);
                }
            }
        }
    }
    compact_sort_f64(&mut freqs);
    freqs.dedup_by(|a, b| (*a - *b).abs() <= (a.abs() * 1e-9).max(1e-9));

    // 4. Integrate exact modal cross-spectral matrices over the frequency grid
    //    I0[r][s] = int Re(H_r * H_s^*) * S_acc_m2(f) df            (disp & stress m_0)
    //    I2[r][s] = int omega^2 Re(H_r * H_s^*) * S_acc_m2(f) df    (stress m_2 for f_0)
    //    J_g[r]   = int (-omega^2) Re(H_r) * S_acc_g2(f) df         (base-mode accel cross-term)
    //    K_g[r][s]= int omega^4 Re(H_r * H_s^*) * S_acc_g2(f) df    (relative accel term)
    let g2 = STD_GRAVITY * STD_GRAVITY;
    let eval_h = |omega: f64| -> Vec<(f64, f64)> {
        let mut h = Vec::with_capacity(m_count);
        for r in 0..m_count {
            let wr = omega_r[r];
            if wr <= 1e-12 {
                h.push((0.0, 0.0));
                continue;
            }
            let dr = wr * wr - omega * omega;
            let di = 2.0 * zeta * wr * omega;
            let denom = (dr * dr + di * di).max(1e-30);
            let num = -gamma_r[r];
            // num / (dr + i*di) = num * (dr - i*di) / denom
            h.push((num * dr / denom, -num * di / denom));
        }
        h
    };

    let mut i_base_g2 = 0.0;
    let mm = m_count * m_count;
    let mut i0 = vec![0.0; mm];
    let mut i1 = vec![0.0; mm];
    let mut i2 = vec![0.0; mm];
    let mut j_g = vec![0.0; m_count];
    let mut k_g = vec![0.0; mm];

    let n_f = freqs.len();
    let mut s_g_arr = Vec::with_capacity(n_f);
    let mut h_arr = Vec::with_capacity(n_f);
    for &f in &freqs {
        s_g_arr.push(eval_psd_log_log(&curve, f));
        h_arr.push(eval_h(TAU * f));
    }

    for ((fw, sw), hw) in freqs
        .windows(2)
        .zip(s_g_arr.windows(2))
        .zip(h_arr.windows(2))
    {
        let (f_a, f_b) = (fw[0], fw[1]);
        let df = f_b - f_a;
        if df <= 0.0 {
            continue;
        }
        let (sa_g, sb_g) = (sw[0], sw[1]);
        i_base_g2 += 0.5 * (sa_g + sb_g) * df;

        let (wa, wb) = (TAU * f_a, TAU * f_b);
        let (wa2, wb2) = (wa * wa, wb * wb);
        let (wa4, wb4) = (wa2 * wa2, wb2 * wb2);
        let (ha, hb) = (&hw[0], &hw[1]);

        for ((r, j_r), (&har, &hbr)) in j_g
            .iter_mut()
            .enumerate()
            .zip(ha.iter().zip(hb.iter()))
        {
            *j_r += 0.5 * (-wa2 * har.0 * sa_g - wb2 * hbr.0 * sb_g) * df;
            for (s, (&has, &hbs)) in ha.iter().zip(hb.iter()).enumerate().skip(r) {
                let re_a = har.0 * has.0 + har.1 * has.1;
                let re_b = hbr.0 * hbs.0 + hbr.1 * hbs.1;
                let (ra, rb) = (re_a * sa_g, re_b * sb_g);
                let v0 = 0.5 * (ra + rb) * g2 * df;
                let v1 = 0.5 * (wa * ra + wb * rb) * g2 * df;
                let v2 = 0.5 * (wa2 * ra + wb2 * rb) * g2 * df;
                let vk = 0.5 * (wa4 * ra + wb4 * rb) * df;
                for idx in [r * m_count + s, s * m_count + r] {
                    i0[idx] += v0;
                    i1[idx] += v1;
                    i2[idx] += v2;
                    k_g[idx] += vk;
                    if s == r {
                        break;
                    }
                }
            }
        }
    }

    let input_grms = i_base_g2.max(0.0).sqrt();

    // 5. Evaluate exact nodal 1σ RMS displacement, absolute acceleration (Grms), and Von Mises stress
    let mut nodal_disp_1sigma_m = Vec::with_capacity(n_nodes);
    let mut nodal_accel_1sigma_g = Vec::with_capacity(n_nodes);
    let mut nodal_vm_1sigma_pa = Vec::with_capacity(n_nodes);
    let mut nodal_vm_3sigma_pa = Vec::with_capacity(n_nodes);

    let mut max_disp_1s = 0.0_f64;
    let mut peak_disp_node = 0usize;
    let mut max_accel_1s = 0.0_f64;
    let mut peak_accel_node = 0usize;
    let mut max_vm_1s = 0.0_f64;
    let mut peak_vm_node = 0usize;

    for ni in 0..n_nodes {
        let mut disp_var = 0.0;
        let mut acc_var = i_base_g2;
        let mut vm_var = 0.0;

        for (r, ((pm_r, ms_r), &jr)) in phi_modes
            .iter()
            .zip(modal_stresses.iter())
            .zip(j_g.iter())
            .enumerate()
        {
            let pr = pm_r[ni];
            acc_var += 2.0 * jr * dir.dot(pr);
            let sr = &ms_r[ni];
            let base = r * m_count;
            for ((pm_s, ms_s), (&i0_rs, &kg_rs)) in phi_modes
                .iter()
                .zip(modal_stresses.iter())
                .zip(i0[base..base + m_count].iter().zip(k_g[base..base + m_count].iter()))
            {
                let pdot = pr.dot(pm_s[ni]);
                disp_var += pdot * i0_rs;
                acc_var += pdot * kg_rs;
                vm_var += von_mises_bilinear(sr, &ms_s[ni]) * i0_rs;
            }
        }

        let d1 = disp_var.max(0.0).sqrt();
        let a1 = acc_var.max(0.0).sqrt();
        let v1 = vm_var.max(0.0).sqrt();
        nodal_disp_1sigma_m.push(d1);
        nodal_accel_1sigma_g.push(a1);
        nodal_vm_1sigma_pa.push(v1);
        nodal_vm_3sigma_pa.push(3.0 * v1);

        if d1 > max_disp_1s {
            max_disp_1s = d1;
            peak_disp_node = ni;
        }
        if a1 > max_accel_1s {
            max_accel_1s = a1;
            peak_accel_node = ni;
        }
        if v1 > max_vm_1s {
            max_vm_1s = v1;
            peak_vm_node = ni;
        }
    }

    // Build signed 3-sigma displacement envelope vector field oriented along dominant modal contribution
    let dom_mode = (0..m_count)
        .max_by(|&a, &b| i0[a * m_count + a].total_cmp(&i0[b * m_count + b]))
        .unwrap_or(0);
    let mut nodal_disp_3sigma_vec = Vec::with_capacity(n_nodes);
    for (ni, &d1) in nodal_disp_1sigma_m.iter().enumerate() {
        let mag3 = 3.0 * d1;
        let v_dir = if let Some(pm) = phi_modes.get(dom_mode) {
            let p = pm[ni];
            if p.norm() > 1e-24 {
                p.normalized()
            } else {
                dir
            }
        } else {
            dir
        };
        nodal_disp_3sigma_vec.push(v_dir * mag3);
    }

    // 6. Compute exact spectral moments m_0, m_1, m_2, m_4 [Pa^2 * Hz^k] at peak stress node
    let mut m0_vm = 0.0;
    let mut m1_w = 0.0;
    let mut m2_w = 0.0;
    let mut m4_w = 0.0;
    for (r, ms_r) in modal_stresses.iter().enumerate() {
        let sr = &ms_r[peak_vm_node];
        let base = r * m_count;
        for (s, ms_s) in modal_stresses.iter().enumerate() {
            let quad = von_mises_bilinear(sr, &ms_s[peak_vm_node]);
            let idx = base + s;
            m0_vm += quad * i0[idx];
            m1_w += quad * i1[idx];
            m2_w += quad * i2[idx];
            m4_w += quad * k_g[idx] * g2;
        }
    }
    let tau2 = TAU * TAU;
    let m1_hz = m1_w / TAU;
    let m2_hz = m2_w / tau2;
    let m4_hz = m4_w / (tau2 * tau2);
    let zero_crossing_hz = if m0_vm > 1e-30 && m2_hz > 0.0 {
        (m2_hz / m0_vm).sqrt()
    } else {
        modal_participation.first().map(|m| m.freq_hz).unwrap_or(0.0)
    };

    // Determine governing material at peak stress node (multi-material safe)
    let peak_mat = if multi {
        let mut chosen = &problem.material;
        let mut min_sy = f64::INFINITY;
        for (ei, elem) in mesh.elements.iter().enumerate() {
            if elem.nodes().contains(&peak_vm_node) {
                let me = mesh.material_for_element(ei, &problem.material);
                if me.yield_strength < min_sy {
                    min_sy = me.yield_strength;
                    chosen = me;
                }
            }
        }
        chosen
    } else {
        &problem.material
    };

    let steinberg = evaluate_steinberg_fatigue(peak_mat, max_vm_1s, zero_crossing_hz, problem.duration_s);
    let psd_fatigue = evaluate_spectral_fatigue(peak_mat, m0_vm, m1_hz, m2_hz, m4_hz, problem.duration_s);

    // 7. Build compact representative response PSD sweep (~140 points) for JSON & log-log HTML5 SVG
    let stride = (n_f / 140).max(1);
    let mut response_psd = Vec::with_capacity((n_f / stride) + m_count * 4 + curve.len());
    for (k, &f) in freqs.iter().enumerate() {
        let is_bp = curve.iter().any(|p| (p.freq_hz - f).abs() <= f * 1e-5 + 1e-9);
        let is_near_peak = modal_participation
            .iter()
            .any(|mp| mp.freq_hz > 0.0 && (mp.freq_hz - f).abs() <= (zeta * mp.freq_hz * 1.5).max(1e-3));
        if k == 0 || k + 1 == n_f || k % stride == 0 || is_bp || is_near_peak {
            let sg = s_g_arr[k];
            let sm2 = sg * g2;
            let omega = TAU * f;
            let w2 = omega * omega;
            let h = &h_arr[k];

            // Displacement PSD at peak_disp_node
            let mut du_re = Vec3::ZERO;
            let mut du_im = Vec3::ZERO;
            // Acceleration transmissibility at peak_accel_node
            let mut acc_re = dir;
            let mut acc_im = Vec3::ZERO;
            // Stress transfer vector at peak_vm_node
            let mut st_re = [0.0; 6];
            let mut st_im = [0.0; 6];

            for r in 0..m_count {
                let (hr, hi) = h[r];
                let pd = phi_modes[r][peak_disp_node];
                du_re += pd * hr;
                du_im += pd * hi;

                let pa = phi_modes[r][peak_accel_node];
                acc_re += pa * (-w2 * hr);
                acc_im += pa * (-w2 * hi);

                let sr = &modal_stresses[r][peak_vm_node];
                for c in 0..6 {
                    st_re[c] += sr[c] * hr;
                    st_im[c] += sr[c] * hi;
                }
            }

            let resp_disp = (du_re.norm_sq() + du_im.norm_sq()) * sm2;
            let resp_accel = (acc_re.norm_sq() + acc_im.norm_sq()) * sg;
            let vm_re = StressTensor::from_voigt(st_re);
            let vm_im = StressTensor::from_voigt(st_im);
            let resp_vm_pa2 =
                (von_mises_bilinear(&vm_re.voigt, &vm_re.voigt) + von_mises_bilinear(&vm_im.voigt, &vm_im.voigt))
                    * sm2;

            response_psd.push(PsdSweepPoint {
                freq_hz: f,
                input_accel_g2_hz: sg,
                resp_disp_m2_hz: resp_disp.max(0.0),
                resp_accel_g2_hz: resp_accel.max(0.0),
                resp_vm_mpa2_hz: (resp_vm_pa2 * 1e-12).max(0.0),
            });
        }
    }

    Ok(RandomVibResult {
        input_grms,
        max_disp_1sigma_m: max_disp_1s,
        max_disp_3sigma_m: 3.0 * max_disp_1s,
        peak_disp_node,
        max_accel_1sigma_g: max_accel_1s,
        max_accel_3sigma_g: 3.0 * max_accel_1s,
        peak_accel_node,
        max_vm_1sigma_pa: max_vm_1s,
        max_vm_3sigma_pa: 3.0 * max_vm_1s,
        peak_vm_node,
        peak_vm_pos: mesh.nodes[peak_vm_node],
        nodal_disp_1sigma_m,
        nodal_disp_3sigma_vec,
        nodal_accel_1sigma_g,
        nodal_vm_1sigma_pa,
        nodal_vm_3sigma_pa,
        modal_participation,
        response_psd,
        steinberg,
        psd_fatigue,
        damping_ratio: zeta,
        excitation_dir: dir,
        total_mass_kg,
        solve_time_ms: t0.elapsed_ms(),
    })
}

/// Modal combination rule for Seismic / Shock Response Spectrum Analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectrumCombination {
    /// Square Root of Sum of Squares: R = sqrt(sum_k R_k^2).
    Srss,
    /// Complete Quadratic Combination (Der Kiureghian 1981): R = sqrt(sum_i sum_j rho_ij R_i R_j).
    Cqc,
}

impl SpectrumCombination {
    pub fn as_str(&self) -> &'static str {
        match self {
            SpectrumCombination::Srss => "SRSS",
            SpectrumCombination::Cqc => "CQC",
        }
    }
}

/// Single breakpoint `(freq_hz, accel_g)` on a base-acceleration response spectrum curve.
#[derive(Debug, Clone, Copy)]
pub struct SpectrumPoint {
    pub freq_hz: f64,
    pub accel_g: f64,
}

/// Complete specification for 3D Seismic / Aerospace Shock Response Spectrum Analysis.
#[derive(Debug, Clone)]
pub struct ResponseSpectrumProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub foundations: Vec<ElasticFoundation>,
    pub point_masses: Vec<PointMass>,
    /// Log-log piecewise response spectrum curve `(freq_hz, accel_g)`.
    pub spectrum: Vec<SpectrumPoint>,
    /// Base excitation direction (automatically normalized).
    pub excitation_dir: Vec3,
    /// Uniform modal viscous damping ratio zeta (used in Der Kiureghian CQC rho_ij; default 0.05).
    pub damping_ratio: f64,
    /// Modal combination law (`Cqc` or `Srss`).
    pub method: SpectrumCombination,
    /// Number of lowest natural modes to extract and combine.
    pub num_modes: usize,
    pub incompatible_modes: bool,
    pub lumped_mass: bool,
}

impl ResponseSpectrumProblem {
    pub fn new(
        material: Material,
        spectrum: Vec<SpectrumPoint>,
        excitation_dir: Vec3,
        damping_ratio: f64,
        method: SpectrumCombination,
    ) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            foundations: Vec::new(),
            point_masses: Vec::new(),
            spectrum,
            excitation_dir,
            damping_ratio: damping_ratio.clamp(1e-4, 0.99),
            method,
            num_modes: 8,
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

/// Per-mode spectral response summary along the excitation direction.
#[derive(Debug, Clone)]
pub struct SpectrumModeResponse {
    pub mode_number: usize,
    pub freq_hz: f64,
    /// M-orthonormal modal participation factor Gamma_k along excitation_dir [sqrt(kg)].
    pub gamma: f64,
    /// Effective modal mass M_eff_k = Gamma_k^2 along excitation_dir [kg].
    pub effective_mass_kg: f64,
    /// Effective modal mass fraction M_eff_k / M_total along excitation_dir.
    pub mass_fraction: f64,
    /// Interpolated spectral acceleration S_a(f_k) [g].
    pub spectral_accel_g: f64,
    /// Modal base shear V_{b,k} = M_eff_k * S_a(f_k) [N].
    pub modal_base_shear_n: f64,
    /// Peak nodal displacement amplitude of mode k alone [m].
    pub max_modal_disp_m: f64,
}

/// Complete results of a 3D Response Spectrum Analysis (`SRSS` or `CQC`).
#[derive(Debug, Clone)]
pub struct ResponseSpectrumResult {
    pub method: SpectrumCombination,
    pub damping_ratio: f64,
    pub excitation_dir: Vec3,
    pub modal_result: ModalResult,
    pub mode_responses: Vec<SpectrumModeResponse>,
    /// Modal cross-correlation matrix rho_ij (identity for SRSS, Der Kiureghian 1981 for CQC).
    pub correlation_matrix: Vec<Vec<f64>>,
    /// Cumulative effective modal mass fraction along `excitation_dir`.
    pub cumulative_dir_mass_ratio: f64,
    /// NASA-STD-7002 / ASCE 7 90% effective modal mass sufficiency check along `excitation_dir`.
    pub modal_mass_90pct_pass: bool,
    /// Combined total base shear along `excitation_dir` [N].
    pub base_shear_n: f64,
    /// Combined nodal spectral displacement magnitude [m].
    pub nodal_disp_mag_m: Vec<f64>,
    /// Combined nodal spectral displacement vector (oriented along dominant modal shape) [m].
    pub nodal_disp_vec: Vec<Vec3>,
    pub max_disp_m: f64,
    pub peak_disp_node: usize,
    /// Combined nodal spectral Von Mises stress (rotationally invariant quadratic combination) [Pa].
    pub nodal_von_mises_pa: Vec<f64>,
    /// Combined element spectral Von Mises stress [Pa].
    pub element_von_mises_pa: Vec<f64>,
    pub max_von_mises_pa: f64,
    pub peak_vm_node: usize,
    pub peak_vm_pos: Vec3,
    pub min_safety_factor: f64,
    pub total_time_ms: f64,
}

/// Der Kiureghian (1981) CQC modal cross-correlation coefficient `rho_ij` for uniform damping `zeta`.
pub fn cqc_correlation(omega_i: f64, omega_j: f64, zeta: f64) -> f64 {
    if omega_i <= 0.0 || omega_j <= 0.0 {
        return if (omega_i - omega_j).abs() < 1e-12 {
            1.0
        } else {
            0.0
        };
    }
    let r = if omega_i >= omega_j {
        omega_j / omega_i
    } else {
        omega_i / omega_j
    };
    let num = 8.0 * zeta * zeta * (1.0 + r) * r * r.sqrt();
    let den = (1.0 - r * r).powi(2) + 4.0 * zeta * zeta * r * (1.0 + r).powi(2);
    if den > 1e-30 {
        (num / den).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Evaluate a piecewise log-log response spectrum curve `S_a(f)` [g] with constant end-clamping.
pub fn eval_spectrum_log_log(curve: &[SpectrumPoint], freq_hz: f64) -> f64 {
    if curve.is_empty() || freq_hz <= 0.0 {
        return 0.0;
    }
    if curve.len() == 1 || freq_hz <= curve[0].freq_hz {
        return curve[0].accel_g;
    }
    let last = curve.len() - 1;
    if freq_hz >= curve[last].freq_hz {
        return curve[last].accel_g;
    }
    for w in curve.windows(2) {
        let a = w[0];
        let b = w[1];
        if freq_hz >= a.freq_hz && freq_hz <= b.freq_hz {
            if a.accel_g <= 0.0 || b.accel_g <= 0.0 || b.freq_hz <= a.freq_hz {
                let t = (freq_hz - a.freq_hz) / (b.freq_hz - a.freq_hz).max(1e-30);
                return a.accel_g + t * (b.accel_g - a.accel_g);
            }
            let slope = (b.accel_g / a.accel_g).ln() / (b.freq_hz / a.freq_hz).ln();
            return a.accel_g * (freq_hz / a.freq_hz).powf(slope);
        }
    }
    curve[last].accel_g
}

/// Solve 3D Seismic / Aerospace Shock Response Spectrum Analysis using `SRSS` or
/// Der Kiureghian (1981) `CQC` modal combination with exact 3-axis effective modal mass audit.
pub fn solve_response_spectrum(
    mesh: &VolumeMesh,
    problem: &ResponseSpectrumProblem,
) -> Result<ResponseSpectrumResult> {
    if !(problem.damping_ratio.is_finite() && problem.damping_ratio > 0.0) {
        return Err(VoigtError::inv("Response spectrum damping ratio must be positive finite"));
    }
    if problem.spectrum.is_empty() {
        return Err(VoigtError::inv("Response spectrum requires at least 1 (freq_hz, accel_g) point"));
    }
    let dir = problem.excitation_dir.normalized();
    if dir.norm() < 0.5 {
        return Err(VoigtError::inv("Response spectrum excitation direction must be non-zero"));
    }

    let mut curve = problem.spectrum.clone();
    compact_sort_by(&mut curve, |a, b| a.freq_hz.total_cmp(&b.freq_hz));
    for p in &curve {
        if !(p.freq_hz.is_finite() && p.freq_hz > 0.0 && p.accel_g.is_finite() && p.accel_g >= 0.0) {
            return Err(VoigtError::inv("Response spectrum points require finite freq_hz > 0 and accel_g >= 0"));
        }
    }

    let t0 = Timer::now();
    let n_nodes = mesh.num_nodes();
    let n_elem = mesh.num_elements();
    let n_dof = 3 * n_nodes;

    let mut modal_prob = ModalProblem::new(problem.material.clone(), problem.num_modes.max(1));
    modal_prob.constraints = problem.constraints.clone();
    modal_prob.foundations = problem.foundations.clone();
    modal_prob.point_masses = problem.point_masses.clone();
    modal_prob.incompatible_modes = problem.incompatible_modes;
    modal_prob.lumped_mass = problem.lumped_mass;

    let modal_result = solve_modal(mesh, &modal_prob)?;
    let total_mass = modal_result.total_mass_kg.max(1e-30);
    let m_count = modal_result.modes.len();

    let d_mat = problem.material.elasticity_matrix_voigt();
    let multi = mesh.is_multi_material();
    let d_table: Vec<[[f64; 6]; 6]> = if multi {
        mesh.materials
            .iter()
            .map(Material::elasticity_matrix_voigt)
            .collect()
    } else {
        vec![d_mat]
    };

    let mut mode_responses = Vec::with_capacity(m_count);
    let mut modal_u: Vec<Vec<Vec3>> = Vec::with_capacity(m_count);
    let mut modal_nodal_s: Vec<Vec<[f64; 6]>> = Vec::with_capacity(m_count);
    let mut modal_elem_s: Vec<Vec<[f64; 6]>> = Vec::with_capacity(m_count);
    let mut cum_dir_mass = 0.0_f64;

    for mode in &modal_result.modes {
        let g3 = mode.participation_factors;
        let gamma = dir.x * g3[0] + dir.y * g3[1] + dir.z * g3[2];
        let m_eff = gamma * gamma;
        cum_dir_mass += m_eff;
        let sa_g = eval_spectrum_log_log(&curve, mode.frequency_hz);
        let sa_ms2 = sa_g * STD_GRAVITY;
        let omega2 = mode.omega_rad_s.powi(2).max(1e-24);
        let q_k = gamma * sa_ms2 / omega2;
        let scale_u = q_k * mode.m_norm_scale;

        let mut u_raw = vec![0.0; n_dof];
        let mut u_vec = Vec::with_capacity(n_nodes);
        let mut max_uk = 0.0_f64;
        for (ni, &d) in mode.displacements.iter().enumerate() {
            let u = d * scale_u;
            u_raw[3 * ni] = u.x;
            u_raw[3 * ni + 1] = u.y;
            u_raw[3 * ni + 2] = u.z;
            max_uk = max_uk.max(u.norm());
            u_vec.push(u);
        }

        let mut elem_s = Vec::with_capacity(n_elem);
        let mut nodal_acc = vec![[0.0; 6]; n_nodes];
        let mut nodal_wt = vec![0.0; n_nodes];
        for (ei, elem) in mesh.elements.iter().enumerate() {
            let mat_e = mesh.material_for_element(ei, &problem.material);
            let d_e = if multi {
                &d_table[mesh.material_index_for_element(ei)]
            } else {
                &d_table[0]
            };
            let (cs, ns_list, vol) = element_stress_recovery(
                elem,
                &mesh.nodes,
                mat_e,
                d_e,
                &u_raw,
                None,
                problem.incompatible_modes,
            )?;
            elem_s.push(cs.voigt);
            let w = vol.max(1e-24);
            for (&ni, ns) in elem.nodes().iter().zip(ns_list.iter()) {
                for (acc, &sv) in nodal_acc[ni].iter_mut().zip(ns.voigt.iter()) {
                    *acc += sv * w;
                }
                nodal_wt[ni] += w;
            }
        }
        let mut nodal_s = Vec::with_capacity(n_nodes);
        for (acc, &wt) in nodal_acc.iter().zip(nodal_wt.iter()) {
            let inv = if wt > 1e-30 { 1.0 / wt } else { 0.0 };
            nodal_s.push(acc.map(|v| v * inv));
        }

        mode_responses.push(SpectrumModeResponse {
            mode_number: mode.mode_index,
            freq_hz: mode.frequency_hz,
            gamma,
            effective_mass_kg: m_eff,
            mass_fraction: m_eff / total_mass,
            spectral_accel_g: sa_g,
            modal_base_shear_n: m_eff * sa_ms2,
            max_modal_disp_m: max_uk,
        });
        modal_u.push(u_vec);
        modal_elem_s.push(elem_s);
        modal_nodal_s.push(nodal_s);
    }

    let mut rho = vec![vec![0.0; m_count]; m_count];
    for (i, row_i) in rho.iter_mut().enumerate() {
        let wi = modal_result.modes[i].omega_rad_s;
        for (j, slot) in row_i.iter_mut().enumerate() {
            if i == j {
                *slot = 1.0;
            } else if problem.method == SpectrumCombination::Cqc {
                let wj = modal_result.modes[j].omega_rad_s;
                *slot = cqc_correlation(wi, wj, problem.damping_ratio);
            }
        }
    }

    let mut vb_sq = 0.0_f64;
    for (i, mr_i) in mode_responses.iter().enumerate() {
        let vi = mr_i.modal_base_shear_n;
        for (j, mr_j) in mode_responses.iter().enumerate() {
            vb_sq += rho[i][j] * vi * mr_j.modal_base_shear_n;
        }
    }
    let base_shear_n = vb_sq.max(0.0).sqrt();

    let mut nodal_disp_mag_m = vec![0.0; n_nodes];
    let mut nodal_vm_pa = vec![0.0; n_nodes];
    let mut max_disp_m = 0.0_f64;
    let mut peak_disp_node = 0usize;
    let mut max_vm_pa = 0.0_f64;
    let mut peak_vm_node = 0usize;

    for (ni, (u_slot, vm_slot)) in nodal_disp_mag_m
        .iter_mut()
        .zip(nodal_vm_pa.iter_mut())
        .enumerate()
    {
        let mut u_sq = 0.0_f64;
        let mut vm_sq = 0.0_f64;
        for ((mu_i, ms_i), rho_i) in modal_u.iter().zip(modal_nodal_s.iter()).zip(rho.iter()) {
            let ui = mu_i[ni];
            let si = &ms_i[ni];
            for ((mu_j, ms_j), &r) in modal_u.iter().zip(modal_nodal_s.iter()).zip(rho_i.iter()) {
                if r == 0.0 {
                    continue;
                }
                u_sq += r * ui.dot(mu_j[ni]);
                vm_sq += r * von_mises_bilinear(si, &ms_j[ni]);
            }
        }
        let um = u_sq.max(0.0).sqrt();
        let vm = vm_sq.max(0.0).sqrt();
        *u_slot = um;
        *vm_slot = vm;
        if um > max_disp_m {
            max_disp_m = um;
            peak_disp_node = ni;
        }
        if vm > max_vm_pa {
            max_vm_pa = vm;
            peak_vm_node = ni;
        }
    }

    let mut element_vm_pa = vec![0.0; n_elem];
    for (ei, slot) in element_vm_pa.iter_mut().enumerate() {
        let mut vm_sq = 0.0_f64;
        for (ms_i, rho_i) in modal_elem_s.iter().zip(rho.iter()) {
            let si = &ms_i[ei];
            for (ms_j, &r) in modal_elem_s.iter().zip(rho_i.iter()) {
                if r == 0.0 {
                    continue;
                }
                vm_sq += r * von_mises_bilinear(si, &ms_j[ei]);
            }
        }
        *slot = vm_sq.max(0.0).sqrt();
    }

    let dom_mode = mode_responses
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.max_modal_disp_m.total_cmp(&b.max_modal_disp_m))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut nodal_disp_vec = Vec::with_capacity(n_nodes);
    for (ni, &mag) in nodal_disp_mag_m.iter().enumerate() {
        let v_dir = if dom_mode < m_count {
            let p = modal_u[dom_mode][ni];
            if p.norm() > 1e-24 {
                p.normalized()
            } else {
                dir
            }
        } else {
            dir
        };
        nodal_disp_vec.push(v_dir * mag);
    }

    let cum_dir_ratio = cum_dir_mass / total_mass;
    let min_safety_factor = if max_vm_pa > 1e-6 {
        (problem.material.yield_strength / max_vm_pa).min(999.0)
    } else {
        999.0
    };

    Ok(ResponseSpectrumResult {
        method: problem.method,
        damping_ratio: problem.damping_ratio,
        excitation_dir: dir,
        modal_result,
        mode_responses,
        correlation_matrix: rho,
        cumulative_dir_mass_ratio: cum_dir_ratio,
        modal_mass_90pct_pass: cum_dir_ratio >= 0.90,
        base_shear_n,
        nodal_disp_mag_m,
        nodal_disp_vec,
        max_disp_m,
        peak_disp_node,
        nodal_von_mises_pa: nodal_vm_pa,
        element_von_mises_pa: element_vm_pa,
        max_von_mises_pa: max_vm_pa,
        peak_vm_node,
        peak_vm_pos: mesh.nodes[peak_vm_node],
        min_safety_factor,
        total_time_ms: t0.elapsed_ms(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::lookup_material;

    #[test]
    fn test_psd_log_log_interpolation_and_steinberg() {
        let curve = vec![
            PsdPoint {
                freq_hz: 20.0,
                g2_per_hz: 0.01,
            },
            PsdPoint {
                freq_hz: 80.0,
                g2_per_hz: 0.04,
            },
            PsdPoint {
                freq_hz: 350.0,
                g2_per_hz: 0.04,
            },
        ];
        // Geometric midpoint of (20, 0.01) and (80, 0.04) is f=40 => S=0.02 exact!
        assert!((eval_psd_log_log(&curve, 40.0) - 0.02).abs() < 1e-12);
        assert!((eval_psd_log_log(&curve, 200.0) - 0.04).abs() < 1e-12);
        assert_eq!(eval_psd_log_log(&curve, 10.0), 0.0);

        let al = lookup_material("Al6061_T6").unwrap();
        let st = evaluate_steinberg_fatigue(&al, 40.0e6, 100.0, 600.0);
        assert!((st.total_cycles - 60_000.0).abs() < 1e-6);
        assert!(st.total_damage > 0.0 && st.total_damage < 1.0);
        assert!(st.passes);
        assert!((st.fos_3sigma - al.yield_strength / 120.0e6).abs() < 1e-6);
    }
}
