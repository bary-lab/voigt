use std::collections::BTreeMap;

use crate::dsl::{
    AdaptiveStep, DslStatement, ExecutedSimulation, ParamOptResult, SimulationOutcome, SolveSpec,
};
use crate::dynamics::TransientDynamicResult;
use crate::export::{
    acoustic_summary_json, adaptive_history_json, campbell_summary_json, contact_summary_json,
    creep_summary_json, darcy_summary_json, diffusion_stress_summary_json,
    electro_thermal_summary_json, fatigue_summary_json, fracture_result_to_json,
    hertz_result_to_json, hyperelastic_summary_json, laminate_audit_to_json, material_regions_json,
    param_optimize_summary_json, piezo_summary_json, poroelastic_summary_json,
    port_stiffness_summary_json, psd_fatigue_summary_json, response_spectrum_summary_json,
    thermal_shock_summary_json,
};
use crate::geometry::NamedHole;
use crate::harmonic::{FatigueResult, FractureResult, HarmonicResult, HertzResult, evaluate_fatigue};
use crate::json::{JsonValue, j_bool, j_num, j_opt_r2, j_opt_r4, j_r2, j_r4, j_str, j_val};
use crate::material::{LaminateAudit, Material, builtin_materials};
use crate::math::{Vec3, compact_sort_by, compact_sort_f64};
use crate::mesh::VolumeMesh;
use crate::modal::{AcousticResult, CampbellResult, ModalResult, PrestressedModalResult};
use crate::nonlinear::NonlinearStaticResult;
use crate::piezo::PiezoResult;
use crate::plastic::{CreepResult, PlasticResult};
use crate::random_vib::{PsdFatigueResult, RandomVibResult, ResponseSpectrumResult};
use crate::structural::{
    AnchorReaction, ContactResult, LoadcaseEnvelopeResult, MaterialRegionSummary,
    PortStiffnessResult, StaticResult, StressLinearizationResult,
};
use crate::thermal::{
    DarcyResult, DiffusionStressResult, ElectroThermalResult, PoroelasticResult, ThermalResult,
    ThermalShockResult,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditVerdict {
    Pass,
    Warning,
    Fail,
}

impl AuditVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            AuditVerdict::Pass => "PASS",
            AuditVerdict::Warning => "WARNING",
            AuditVerdict::Fail => "FAIL",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HotspotInfo {
    pub rank: usize,
    pub value: f64,
    pub unit: String,
    pub position_mm: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct MaterialAlternative {
    pub material_id: String,
    pub name: String,
    pub predicted_fos: f64,
    pub mass_delta_pct: f64,
    pub cost_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct RedesignAction {
    pub category: String, // "THICKEN", "FILLET", "MATERIAL_SWAP", "COOLING", "STIFFEN_MODAL"
    pub priority: String, // "CRITICAL", "RECOMMENDED", "OPTIMIZATION"
    pub summary: String,
    pub quantitative_detail: String,
}

#[inline(never)]
fn push_rec(
    recs: &mut Vec<RedesignAction>,
    category: &str,
    priority: &str,
    summary: String,
    detail: String,
) {
    recs.push(RedesignAction {
        category: category.into(),
        priority: priority.into(),
        summary,
        quantitative_detail: detail,
    });
}

#[inline(never)]
fn flag_audit_risk(
    a: &mut EngineeringAudit,
    is_fail: bool,
    fail_score: u32,
    warn_score: u32,
    category: &str,
    summary: String,
    detail: &str,
) {
    if is_fail {
        a.verdict = AuditVerdict::Fail;
        a.score_0_100 = a.score_0_100.min(fail_score);
    } else if a.verdict == AuditVerdict::Pass {
        a.verdict = AuditVerdict::Warning;
        a.score_0_100 = a.score_0_100.min(warn_score);
    }
    prepend_rec(
        &mut a.recommendations,
        category,
        if is_fail { "CRITICAL" } else { "RECOMMENDED" },
        summary,
        detail.into(),
    );
}

#[inline(never)]
fn prepend_rec(
    recs: &mut Vec<RedesignAction>,
    category: &str,
    priority: &str,
    summary: String,
    detail: String,
) {
    recs.insert(
        0,
        RedesignAction {
            category: category.into(),
            priority: priority.into(),
            summary,
            quantitative_detail: detail,
        },
    );
}

/// Aerospace / mechanical bolt-joint bearing and double-plane shear tear-out margin audit.
#[derive(Debug, Clone)]
pub struct BoltJointAudit {
    pub hole_name: String,
    pub diameter_mm: f64,
    pub thickness_mm: f64,
    pub min_edge_distance_mm: f64,
    pub edge_ratio_e_over_d: f64,
    pub radial_load_n: f64,
    pub bearing_stress_mpa: f64,
    pub bearing_fos: f64,
    pub tearout_shear_stress_mpa: f64,
    pub tearout_fos: f64,
    pub passes: bool,
}

#[derive(Debug, Clone)]
pub struct EngineeringAudit {
    pub model_name: String,
    pub analysis: String,
    pub verdict: AuditVerdict,
    pub score_0_100: u32,
    pub target_safety_factor: f64,
    pub min_safety_factor: Option<f64>,
    pub yield_ratio: Option<f64>,
    pub max_von_mises_mpa: Option<f64>,
    pub max_displacement_mm: Option<f64>,
    pub stress_concentration_est: Option<f64>,
    pub zz_error_pct: Option<f64>,
    pub max_tsai_wu_index: Option<f64>,
    pub max_eq_plastic_strain: Option<f64>,
    pub plastic_zone_pct: Option<f64>,
    pub max_green_strain: Option<f64>,
    pub harmonic_peak_freq_hz: Option<f64>,
    pub harmonic_peak_q: Option<f64>,
    pub dynamic_amplification_factor: Option<f64>,
    pub fatigue: Option<FatigueResult>,
    pub adaptive_history: Vec<AdaptiveStep>,
    pub max_temp_c: Option<f64>,
    pub thermal_margin_c: Option<f64>,
    pub first_natural_freq_hz: Option<f64>,
    pub reactions: Vec<AnchorReaction>,
    pub equilibrium_force_residual_n: Option<f64>,
    pub equilibrium_moment_residual_nm: Option<f64>,
    pub governing_loadcase: Option<String>,
    pub stress_linearization: Vec<StressLinearizationResult>,
    pub bolt_joints: Vec<BoltJointAudit>,
    pub laminate_audit: Option<LaminateAudit>,
    pub fracture_audit: Option<FractureResult>,
    pub hertz_contact: Option<HertzResult>,
    pub creep_audit: Option<Box<CreepResult>>,
    pub electro_thermal: Option<Box<ElectroThermalResult>>,
    pub hyperelastic: Option<Box<NonlinearStaticResult>>,
    pub acoustic: Option<Box<AcousticResult>>,
    pub campbell: Option<Box<CampbellResult>>,
    pub port_stiffness: Option<Box<PortStiffnessResult>>,
    pub darcy_seepage: Option<Box<DarcyResult>>,
    pub poroelastic: Option<Box<PoroelasticResult>>,
    pub diffusion_stress: Option<Box<DiffusionStressResult>>,
    pub contact_analysis: Option<Box<ContactResult>>,
    pub param_optimize: Option<Box<ParamOptResult>>,
    pub psd_fatigue: Option<Box<PsdFatigueResult>>,
    pub thermal_shock: Option<Box<ThermalShockResult>>,
    pub piezoelectric: Option<Box<PiezoResult>>,
    pub material_regions: Vec<MaterialRegionSummary>,
    pub modal_mass_ratios_xyz: Option<[f64; 3]>,
    pub response_spectrum: Option<Box<ResponseSpectrumResult>>,
    pub hotspots: Vec<HotspotInfo>,
    pub recommendations: Vec<RedesignAction>,
    pub material_alternatives: Vec<MaterialAlternative>,
}

impl EngineeringAudit {
    #[inline(never)]
    pub fn empty(model_name: &str, analysis: &str) -> Self {
        Self {
            model_name: model_name.to_string(),
            analysis: analysis.to_string(),
            verdict: AuditVerdict::Pass,
            score_0_100: 95,
            target_safety_factor: 1.0,
            min_safety_factor: None,
            yield_ratio: None,
            max_von_mises_mpa: None,
            max_displacement_mm: None,
            stress_concentration_est: None,
            zz_error_pct: None,
            max_tsai_wu_index: None,
            max_eq_plastic_strain: None,
            plastic_zone_pct: None,
            max_green_strain: None,
            harmonic_peak_freq_hz: None,
            harmonic_peak_q: None,
            dynamic_amplification_factor: None,
            fatigue: None,
            adaptive_history: Vec::new(),
            max_temp_c: None,
            thermal_margin_c: None,
            first_natural_freq_hz: None,
            reactions: Vec::new(),
            equilibrium_force_residual_n: None,
            equilibrium_moment_residual_nm: None,
            governing_loadcase: None,
            stress_linearization: Vec::new(),
            bolt_joints: Vec::new(),
            laminate_audit: None,
            fracture_audit: None,
            hertz_contact: None,
            creep_audit: None,
            electro_thermal: None,
            hyperelastic: None,
            acoustic: None,
            campbell: None,
            port_stiffness: None,
            darcy_seepage: None,
            poroelastic: None,
            diffusion_stress: None,
            contact_analysis: None,
            param_optimize: None,
            psd_fatigue: None,
            thermal_shock: None,
            piezoelectric: None,
            material_regions: Vec::new(),
            modal_mass_ratios_xyz: None,
            response_spectrum: None,
            hotspots: Vec::new(),
            recommendations: Vec::new(),
            material_alternatives: Vec::new(),
        }
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        j_str(&mut m, "schema", "voigt.audit.v1");
        j_str(&mut m, "model", &self.model_name);
        j_str(&mut m, "analysis", &self.analysis);
        j_str(&mut m, "verdict", self.verdict.as_str());
        j_num(&mut m, "score", self.score_0_100 as f64);
        j_num(&mut m, "target_safety_factor", self.target_safety_factor);
        j_opt_r4(&mut m, "min_safety_factor", self.min_safety_factor);
        j_opt_r4(&mut m, "yield_ratio", self.yield_ratio);
        j_opt_r4(&mut m, "max_von_mises_mpa", self.max_von_mises_mpa);
        j_opt_r4(&mut m, "max_displacement_mm", self.max_displacement_mm);
        j_opt_r4(&mut m, "stress_concentration_kt_est", self.stress_concentration_est);
        j_opt_r4(&mut m, "zz_error_pct", self.zz_error_pct);
        j_opt_r4(&mut m, "max_tsai_wu_index", self.max_tsai_wu_index);
        j_opt_r4(&mut m, "max_eq_plastic_strain", self.max_eq_plastic_strain);
        j_opt_r2(&mut m, "plastic_zone_pct", self.plastic_zone_pct);
        j_opt_r4(&mut m, "max_green_strain", self.max_green_strain);
        j_opt_r2(&mut m, "harmonic_peak_freq_hz", self.harmonic_peak_freq_hz);
        j_opt_r2(&mut m, "harmonic_peak_amplification_q", self.harmonic_peak_q);
        j_opt_r4(&mut m, "daf", self.dynamic_amplification_factor);
        if let Some(ref f) = self.fatigue {
            j_val(&mut m, "fatigue", fatigue_summary_json(f));
        }
        if !self.adaptive_history.is_empty() {
            j_val(&mut m, "adaptive_history", adaptive_history_json(&self.adaptive_history));
        }
        j_opt_r4(&mut m, "max_temp_c", self.max_temp_c);
        j_opt_r4(&mut m, "thermal_margin_c", self.thermal_margin_c);
        j_opt_r4(&mut m, "first_natural_freq_hz", self.first_natural_freq_hz);
        if !self.reactions.is_empty() {
            let rx_arr: Vec<JsonValue> = self
                .reactions
                .iter()
                .map(|r| {
                    let mut rm = BTreeMap::new();
                    j_str(&mut rm, "anchor", &r.anchor);
                    j_num(&mut rm, "nodes", r.node_count as f64);
                    let w = r.wrench_6dof();
                    j_val(&mut rm, "wrench_6dof", JsonValue::Array(w.iter().map(|&v| JsonValue::Number(r4(v))).collect()));
                    JsonValue::Object(rm)
                })
                .collect();
            j_val(&mut m, "reactions", JsonValue::Array(rx_arr));
        }
        j_opt_r4(&mut m, "equilibrium_force_residual_n", self.equilibrium_force_residual_n);
        j_opt_r4(&mut m, "equilibrium_moment_residual_nm", self.equilibrium_moment_residual_nm);
        if let Some(ref gov) = self.governing_loadcase {
            j_str(&mut m, "governing_loadcase", gov);
        }
        if !self.stress_linearization.is_empty() {
            let scls: Vec<JsonValue> = self
                .stress_linearization
                .iter()
                .map(|s| {
                    let mut sm = BTreeMap::new();
                    j_str(&mut sm, "name", &s.name);
                    j_r4(&mut sm, "membrane_pm_mpa", s.membrane_vm_mpa);
                    j_r4(&mut sm, "bending_pb_mpa", s.bending_vm_mpa);
                    j_r4(&mut sm, "pm_plus_pb_max_mpa", s.membrane_plus_bending_max_mpa);
                    j_r4(&mut sm, "peak_f_mpa", s.peak_vm_mpa);
                    j_bool(&mut sm, "asme_passes", s.asme_passes);
                    JsonValue::Object(sm)
                })
                .collect();
            j_val(&mut m, "stress_linearization", JsonValue::Array(scls));
        }
        if !self.bolt_joints.is_empty() {
            let bjs: Vec<JsonValue> = self
                .bolt_joints
                .iter()
                .map(|b| {
                    let mut bm = BTreeMap::new();
                    j_str(&mut bm, "hole", &b.hole_name);
                    j_r2(&mut bm, "diameter_mm", b.diameter_mm);
                    j_r2(&mut bm, "thickness_mm", b.thickness_mm);
                    j_r2(&mut bm, "edge_distance_mm", b.min_edge_distance_mm);
                    j_r2(&mut bm, "edge_ratio_e_over_d", b.edge_ratio_e_over_d);
                    j_r2(&mut bm, "radial_load_n", b.radial_load_n);
                    j_r4(&mut bm, "bearing_stress_mpa", b.bearing_stress_mpa);
                    j_r4(&mut bm, "bearing_fos", b.bearing_fos);
                    j_r4(&mut bm, "tearout_shear_stress_mpa", b.tearout_shear_stress_mpa);
                    j_r4(&mut bm, "tearout_fos", b.tearout_fos);
                    j_bool(&mut bm, "passes", b.passes);
                    JsonValue::Object(bm)
                })
                .collect();
            j_val(&mut m, "bolt_joints", JsonValue::Array(bjs));
        }
        if let Some(ref la) = self.laminate_audit {
            j_val(&mut m, "laminate_audit", laminate_audit_to_json(la));
        }
        if let Some(ref fr) = self.fracture_audit {
            j_val(&mut m, "fracture_audit", fracture_result_to_json(fr));
        }
        if let Some(ref hz) = self.hertz_contact {
            j_val(&mut m, "hertz_contact", hertz_result_to_json(hz));
        }
        if let Some(ref cr) = self.creep_audit {
            j_val(&mut m, "creep_audit", creep_summary_json(cr));
        }
        if let Some(ref et) = self.electro_thermal {
            j_val(&mut m, "electro_thermal", electro_thermal_summary_json(et));
        }
        if let Some(ref hy) = self.hyperelastic {
            j_val(&mut m, "hyperelastic", hyperelastic_summary_json(hy));
        }
        if let Some(ref ac) = self.acoustic {
            j_val(&mut m, "acoustic", acoustic_summary_json(ac));
        }
        if let Some(ref cb) = self.campbell {
            j_val(&mut m, "campbell", campbell_summary_json(cb));
        }
        if let Some(ref ps) = self.port_stiffness {
            j_val(&mut m, "port_stiffness", port_stiffness_summary_json(ps));
        }
        if let Some(ref dr) = self.darcy_seepage {
            j_val(&mut m, "darcy_seepage", darcy_summary_json(dr));
        }
        if let Some(ref pe) = self.poroelastic {
            j_val(&mut m, "poroelastic", poroelastic_summary_json(pe));
        }
        if let Some(ref ds) = self.diffusion_stress {
            j_val(&mut m, "diffusion_stress", diffusion_stress_summary_json(ds));
        }
        if let Some(ref ct) = self.contact_analysis {
            j_val(&mut m, "contact_analysis", contact_summary_json(ct));
        }
        if let Some(ref po) = self.param_optimize {
            j_val(&mut m, "param_optimize", param_optimize_summary_json(po));
        }
        if let Some(ref pf) = self.psd_fatigue {
            j_val(&mut m, "psd_fatigue", psd_fatigue_summary_json(pf));
        }
        if let Some(ref ts) = self.thermal_shock {
            j_val(&mut m, "thermal_shock", thermal_shock_summary_json(ts));
        }
        if let Some(ref pz) = self.piezoelectric {
            j_val(&mut m, "piezoelectric", piezo_summary_json(pz));
        }
        if !self.material_regions.is_empty() {
            j_val(&mut m, "material_regions", material_regions_json(&self.material_regions));
        }
        if let Some(mr) = self.modal_mass_ratios_xyz {
            j_val(&mut m, "cumulative_modal_mass_ratios_xyz", JsonValue::Array(mr.iter().map(|&v| JsonValue::Number(r4(v))).collect()));
        }
        if let Some(ref rs) = self.response_spectrum {
            j_val(&mut m, "response_spectrum", response_spectrum_summary_json(rs));
        }

        let hs: Vec<JsonValue> = self
            .hotspots
            .iter()
            .map(|h| {
                let mut hm = BTreeMap::new();
                j_num(&mut hm, "rank", h.rank as f64);
                j_r4(&mut hm, "value", h.value);
                j_str(&mut hm, "unit", &h.unit);
                j_val(&mut hm, "position_mm", JsonValue::Array(
                        h.position_mm
                            .iter()
                            .map(|&c| JsonValue::Number(r2(c)))
                            .collect(),
                    ));
                JsonValue::Object(hm)
            })
            .collect();
        j_val(&mut m, "hotspots", JsonValue::Array(hs));

        let recs: Vec<JsonValue> = self
            .recommendations
            .iter()
            .map(|r| {
                let mut rm = BTreeMap::new();
                j_str(&mut rm, "category", &r.category);
                j_str(&mut rm, "priority", &r.priority);
                j_str(&mut rm, "summary", &r.summary);
                j_str(&mut rm, "quantitative_detail", &r.quantitative_detail);
                JsonValue::Object(rm)
            })
            .collect();
        j_val(&mut m, "recommendations", JsonValue::Array(recs));

        let alts: Vec<JsonValue> = self
            .material_alternatives
            .iter()
            .map(|a| {
                let mut am = BTreeMap::new();
                j_str(&mut am, "material", &a.material_id);
                j_str(&mut am, "name", &a.name);
                j_r2(&mut am, "predicted_fos", a.predicted_fos);
                j_r2(&mut am, "mass_delta_pct", a.mass_delta_pct);
                j_r2(&mut am, "cost_ratio", a.cost_ratio);
                JsonValue::Object(am)
            })
            .collect();
        j_val(&mut m, "material_alternatives", JsonValue::Array(alts));

        JsonValue::Object(m)
    }
}

/// Run comprehensive engineering audit on an executed DSL simulation.
pub fn audit_executed_simulation(exec: &ExecutedSimulation) -> EngineeringAudit {
    let mut audit = match &exec.outcome {
        SimulationOutcome::Static(res) => {
            let target = match exec.spec.solve {
                SolveSpec::Static { target_fos } => target_fos,
                _ => 2.0,
            };
            audit_static(&exec.spec.name, &exec.mesh, &exec.material, res, target)
        }
        SimulationOutcome::LoadcaseEnvelope(env) => {
            let target = match exec.spec.solve {
                SolveSpec::Static { target_fos } => target_fos,
                _ => 2.0,
            };
            audit_loadcase_envelope(&exec.spec.name, &exec.mesh, &exec.material, env, target)
        }
        SimulationOutcome::NonlinearStatic(nl) => {
            let target = match exec.spec.solve {
                SolveSpec::NonlinearStatic { target_fos, .. } => target_fos,
                _ => 2.0,
            };
            let mut a = audit_static(
                &exec.spec.name,
                &exec.mesh,
                &exec.material,
                &nl.static_result,
                target,
            );
            a.analysis = match nl.hyperelastic_model {
                "mooney_rivlin" => "mooney_rivlin_hyperelastic",
                "neo_hookean" => "neo_hookean_hyperelastic",
                _ => "total_lagrangian_nonlinear_static",
            }
            .into();
            a.max_green_strain = Some(nl.max_green_strain);
            if nl.is_hyperelastic {
                a.hyperelastic = Some(Box::new(nl.as_ref().clone()));
            }
            a
        }
        SimulationOutcome::Plastic(pl) => {
            let target = match exec.spec.solve {
                SolveSpec::Plastic { target_fos, .. } => target_fos,
                _ => 1.5,
            };
            audit_plastic(&exec.spec.name, &exec.mesh, &exec.material, pl, target)
        }
        SimulationOutcome::Creep(cr) => {
            let target = match exec.spec.solve {
                SolveSpec::Creep { target_fos, .. } => target_fos,
                _ => 1.5,
            };
            audit_creep(&exec.spec.name, &exec.mesh, &exec.material, cr, target)
        }
        SimulationOutcome::Thermal(th) => {
            audit_thermal(&exec.spec.name, &exec.mesh, &exec.material, th, None, 2.0)
        }
        SimulationOutcome::ThermoElastic(th, st) => {
            let target = match exec.spec.solve {
                SolveSpec::ThermoElastic { target_fos, .. } => target_fos,
                _ => 2.0,
            };
            audit_thermal(&exec.spec.name, &exec.mesh, &exec.material, th, Some(st), target)
        }
        SimulationOutcome::ThermalShock(ts) => {
            let target = match exec.spec.solve {
                SolveSpec::ThermalShock { target_fos, .. } => target_fos,
                _ => 1.5,
            };
            let mut a = audit_static(
                &exec.spec.name,
                &exec.mesh,
                &exec.material,
                &ts.peak_static,
                target,
            );
            a.analysis = "transient_thermal_shock".into();
            a.max_temp_c = Some(ts.peak_thermal.max_temp_c.max(ts.initial_temp_c));
            a.thermal_margin_c =
                Some(exec.material.max_service_temp_c - ts.peak_thermal.max_temp_c);
            if ts.min_safety_factor < target || ts.shock_amplification > 1.5 {
                flag_audit_risk(
                    &mut a,
                    ts.min_safety_factor < 1.0,
                    25,
                    65,
                    "THERMAL_SHOCK_RISK",
                    format!(
                        "Transient thermal shock peak {:.1} MPa @ t={:.2}s (FoS {:.2}x, amp {:.2}x, grad {:.1} C/mm, Bi={:.2})",
                        ts.peak_von_mises_pa * 1e-6,
                        ts.critical_time_s,
                        ts.min_safety_factor,
                        ts.shock_amplification,
                        ts.max_temp_gradient_c_per_mm,
                        ts.biot_number
                    ),
                    "Reduce quench rate / heat transfer coefficient h, lower section thickness L_c to cut Biot number, or switch to higher k/(E*alpha) alloy (e.g. Copper/Al or low-CTE Ti/Invar).",
                );
            }
            a.thermal_shock = Some(ts.clone());
            a
        }
        SimulationOutcome::ElectroThermal(et) => {
            let target = match exec.spec.solve {
                SolveSpec::JouleHeating { target_fos, .. } => target_fos,
                _ => 2.0,
            };
            audit_electro_thermal(&exec.spec.name, &exec.mesh, &exec.material, et, target)
        }
        SimulationOutcome::Piezo(pz) => {
            let target = match exec.spec.solve {
                SolveSpec::Piezo { target_fos, .. } => target_fos,
                _ => 2.0,
            };
            let mut a = audit_static(
                &exec.spec.name,
                &exec.mesh,
                &exec.material,
                &pz.static_result,
                target,
            );
            a.analysis = "piezoelectric".into();
            if pz.depoling_risk {
                flag_audit_risk(
                    &mut a,
                    pz.max_electric_field_kv_mm >= pz.depoling_limit_kv_mm,
                    25,
                    65,
                    "PIEZO_DEPOLING_RISK",
                    format!(
                        "Electric field {:.3} kV/mm approaches/exceeds depoling limit {:.3} kV/mm ({:.0}%)",
                        pz.max_electric_field_kv_mm,
                        pz.depoling_limit_kv_mm,
                        (pz.max_electric_field_kv_mm / pz.depoling_limit_kv_mm.max(1e-9)) * 100.0
                    ),
                    "Increase piezo layer thickness t, reduce drive voltage, or switch to harder PZT_4 / PVDF.",
                );
            }
            a.piezoelectric = Some(pz.clone());
            a
        }
        SimulationOutcome::Modal(modal) => {
            let ex = match exec.spec.solve {
                SolveSpec::Modal { excitation_hz, .. } => excitation_hz,
                _ => None,
            };
            audit_modal(&exec.spec.name, &exec.material, modal, ex)
        }
        SimulationOutcome::PrestressedModal(pm) => {
            let ex = match exec.spec.solve {
                SolveSpec::PrestressedModal { excitation_hz, .. } => excitation_hz,
                _ => None,
            };
            audit_prestressed_modal(&exec.spec.name, &exec.material, pm, ex)
        }
        SimulationOutcome::Campbell(cb) => {
            let mut a = EngineeringAudit::empty(&exec.spec.name, "rotordynamics_campbell");
            a.first_natural_freq_hz = cb.base_modal.modes.first().map(|m| m.frequency_hz);
            a.modal_mass_ratios_xyz = Some(cb.base_modal.cumulative_mass_ratios);
            if cb.critical_speed_risk {
                let margin = cb.min_separation_margin_pct.unwrap_or(0.0);
                flag_audit_risk(
                    &mut a,
                    margin < 5.0,
                    30,
                    65,
                    "CRITICAL_SPEED_PROXIMITY",
                    format!(
                        "Operating speed {:.0} RPM is within {:.1}% of {}X critical speed {:.0} RPM (< 15% API 617 margin)",
                        cb.operating_rpm.unwrap_or(0.0),
                        margin,
                        cb.nearest_critical_order.unwrap_or(1),
                        cb.nearest_critical_rpm.unwrap_or(0.0)
                    ),
                    "Increase bearing/shaft stiffness, reduce overhung rotor mass, or shift operating speed outside the +-15% exclusion band.",
                );
            }
            a.campbell = Some(cb.clone());
            a
        }
        SimulationOutcome::Acoustic(ac) => audit_acoustic(&exec.spec.name, ac),
        SimulationOutcome::PortStiffness(ps) => audit_port_stiffness(&exec.spec.name, ps),
        SimulationOutcome::Darcy(dr) => audit_darcy(&exec.spec.name, dr),
        SimulationOutcome::Poroelastic(pe) => {
            let target = match exec.spec.solve {
                SolveSpec::Poroelastic { target_fos, .. } => target_fos,
                _ => 2.0,
            };
            let mut a = audit_static(
                &exec.spec.name,
                &exec.mesh,
                &exec.material,
                &pe.static_result,
                target,
            );
            a.analysis = if pe.is_transient {
                "terzaghi_consolidation"
            } else {
                "biot_poroelastic"
            }
            .into();
            a.poroelastic = Some(pe.clone());
            a
        }
        SimulationOutcome::DiffusionStress(ds) => {
            let target = match exec.spec.solve {
                SolveSpec::Diffusion { target_fos, .. } => target_fos,
                _ => 1.5,
            };
            let mut a = audit_static(
                &exec.spec.name,
                &exec.mesh,
                &exec.material,
                &ds.peak_static,
                target,
            );
            a.analysis = "fickian_diffusion_stress".into();
            if ds.min_safety_factor < target {
                flag_audit_risk(
                    &mut a,
                    ds.min_safety_factor < 1.0,
                    25,
                    65,
                    "DIFFUSION_STRESS_RISK",
                    format!(
                        "Diffusion-induced peak stress {:.1} MPa (tensile {:.1} MPa, FoS {:.2}x @ t={:.1}s)",
                        ds.peak_von_mises_pa * 1e-6,
                        ds.max_tensile_principal_pa * 1e-6,
                        ds.min_safety_factor,
                        ds.critical_time_s
                    ),
                    "Lower surface charge/flux rate J, reduce diffusion thickness L, or select lower swelling coefficient beta_c / higher diffusivity D.",
                );
            }
            a.diffusion_stress = Some(ds.clone());
            a
        }
        SimulationOutcome::Contact(ct) => {
            let target = match exec.spec.solve {
                SolveSpec::Contact { target_fos, .. } => target_fos,
                _ => 2.0,
            };
            let mut a = audit_static(
                &exec.spec.name,
                &exec.mesh,
                &exec.material,
                &ct.static_result,
                target,
            );
            a.analysis = "unilateral_contact".into();
            if !ct.converged || ct.max_penetration_m > 1e-8 {
                flag_audit_risk(
                    &mut a,
                    !ct.converged,
                    20,
                    70,
                    "CONTACT_PENETRATION_RISK",
                    format!(
                        "Augmented Lagrangian contact residual penetration {:.2e} m (converged={}, iters={})",
                        ct.max_penetration_m, ct.converged, ct.outer_iterations
                    ),
                    "Increase contact max_iters or penalty factor, or refine mesh around the contact interface.",
                );
            }
            if ct.max_contact_pressure_pa > exec.material.yield_strength {
                flag_audit_risk(
                    &mut a,
                    true,
                    25,
                    60,
                    "CONTACT_STRESS_RISK",
                    format!(
                        "Peak contact pressure {:.1} MPa exceeds material yield {:.1} MPa (F_contact={:.1} N)",
                        ct.max_contact_pressure_pa * 1e-6,
                        exec.material.yield_strength * 1e-6,
                        ct.total_contact_force_n
                    ),
                    "Increase bearing contact area, add chamfer/fillet lead-in, or select higher-strength alloy.",
                );
            }
            a.contact_analysis = Some(ct.clone());
            a
        }
        SimulationOutcome::Harmonic(hm) => audit_harmonic(&exec.spec.name, hm),
        SimulationOutcome::TransientDynamic(td) => {
            let target = match exec.spec.solve {
                SolveSpec::TransientDynamic { target_fos, .. } => target_fos,
                _ => 2.0,
            };
            audit_transient_dynamic(&exec.spec.name, td, target)
        }
        SimulationOutcome::RandomVibration(rv) => {
            let target = match exec.spec.solve {
                SolveSpec::RandomVibration { target_fos, .. } => target_fos,
                _ => 1.5,
            };
            audit_random_vibration(&exec.spec.name, rv, target)
        }
        SimulationOutcome::ResponseSpectrum(rs) => {
            let target = match exec.spec.solve {
                SolveSpec::ResponseSpectrum { target_fos, .. } => target_fos,
                _ => 1.5,
            };
            audit_response_spectrum(&exec.spec.name, rs, target)
        }
        SimulationOutcome::TopOpt(top) => audit_static(
            &format!("{}_topopt", exec.spec.name),
            &top.optimized_mesh,
            &exec.material,
            &top.optimized_static,
            2.0,
        ),
        SimulationOutcome::ParamOptimize(po) => {
            let mut a = audit_static(
                &exec.spec.name,
                &po.optimized_mesh,
                &exec.material,
                &po.optimized_static,
                po.min_fos_target,
            );
            a.analysis = "parametric_size_optimization".into();
            a.first_natural_freq_hz = po.optimized_first_freq_hz;
            if !po.feasible {
                a.verdict = AuditVerdict::Fail;
                a.score_0_100 = a.score_0_100.min(35);
                prepend_rec(
                    &mut a.recommendations,
                    "PARAM_OPT_INFEASIBLE",
                    "CRITICAL",
                    format!(
                        "No feasible design found within parameter bounds after {} evals (best FoS={:.2}x, disp={:.3} mm)",
                        po.total_evals, po.optimized_fos, po.optimized_max_disp_mm
                    ),
                    "Widen upper parameter bounds, upgrade alloy, or relax displacement/frequency limits.".into(),
                );
            }
            a.param_optimize = Some(po.clone());
            a
        }
    };
    audit.adaptive_history = exec.adaptive_history.clone();
    audit.stress_linearization = exec.scl_results.clone();
    if let Some(st) = crate::dsl::primary_static_result(&exec.outcome) {
        audit.material_regions = st.material_regions.clone();
    }
    if let Some(ref la) = exec.laminate_audit {
        if !la.is_symmetric {
            if audit.verdict == AuditVerdict::Pass {
                audit.verdict = AuditVerdict::Warning;
                audit.score_0_100 = audit.score_0_100.min(78);
            }
            audit.recommendations.push(RedesignAction {
                category: "LAMINATE_UNSYMMETRIC".into(),
                priority: "RECOMMENDED".into(),
                summary: format!(
                    "Unsymmetric layup detected (||B||/(||A||*H) = {:.3e}): induces cure warpage & bend-extension coupling",
                    la.b_coupling_norm
                ),
                quantitative_detail:
                    "Mirror the laminate stacking sequence (`symmetric=true`) to drive B = 0 and eliminate thermal warpage."
                        .into(),
            });
        }
        if !la.is_balanced {
            if audit.verdict == AuditVerdict::Pass {
                audit.verdict = AuditVerdict::Warning;
                audit.score_0_100 = audit.score_0_100.min(82);
            }
            push_rec(&mut audit.recommendations, "LAMINATE_UNBALANCED", "RECOMMENDED", "Unbalanced layup (A16/A26 != 0): axial load induces unintended in-plane shear distortion"
                        .into(), "Pair every +theta off-axis ply with an equal-thickness -theta ply to achieve A16 = A26 = 0.".into());
        }
        if let Some(ref mut cur_fos) = audit.min_safety_factor {
            *cur_fos = (*cur_fos).min(la.fpf_reserve_factor);
        } else {
            audit.min_safety_factor = Some(la.fpf_reserve_factor);
        }
        if la.fpf_reserve_factor < audit.target_safety_factor {
            let fix_hint = match la.fpf_mode.as_str() {
                "matrix_tension" | "matrix_compression" => {
                    "Matrix cracking governs FPF: add +/-45 deg plies or re-orient transverse 90 deg plies toward principal load direction."
                }
                "in_plane_shear" => {
                    "In-plane shear governs FPF: increase +/-45 deg ply fraction."
                }
                _ => "Fiber failure governs FPF: increase laminate ply count along primary load axis.",
            };
            flag_audit_risk(
                &mut audit,
                la.fpf_reserve_factor < 1.0,
                28,
                68,
                "LAMINATE_FPF",
                format!(
                    "First-Ply Failure at ply #{} ({:.1} deg): Tsai-Wu RF = {:.2}x (FI = {:.3}), mode = {}",
                    la.fpf_ply_index,
                    la.fpf_angle_deg,
                    la.fpf_reserve_factor,
                    la.fpf_tsai_wu_index,
                    la.fpf_mode
                ),
                fix_hint,
            );
        }
        audit.laminate_audit = Some(la.clone());
    }
    audit.bolt_joints = audit_bolt_joints(
        &exec.mesh,
        &exec.material,
        &exec.holes,
        &exec.spec.statements,
        &audit.reactions,
        audit.target_safety_factor,
    );
    for bj in &audit.bolt_joints {
        if bj.radial_load_n > 1e-6 && !bj.passes {
            if bj.bearing_fos < 1.0 || bj.tearout_fos < 1.0 {
                audit.verdict = AuditVerdict::Fail;
                audit.score_0_100 = audit.score_0_100.min(35);
            } else if audit.verdict == AuditVerdict::Pass {
                audit.verdict = AuditVerdict::Warning;
                audit.score_0_100 = audit.score_0_100.min(72);
            }
            push_rec(&mut audit.recommendations, if bj.tearout_fos < bj.bearing_fos {
                    "BOLT_TEAROUT"
                } else {
                    "BOLT_BEARING"
                }, if bj.bearing_fos < 1.0 || bj.tearout_fos < 1.0 {
                    "CRITICAL"
                } else {
                    "RECOMMENDED"
                }, format!(
                    "Bolt hole '{}' (D={:.1} mm, t={:.1} mm, e/D={:.2}): bearing={:.1} MPa (FoS {:.2}x), tear-out={:.1} MPa (FoS {:.2}x)",
                    bj.hole_name,
                    bj.diameter_mm,
                    bj.thickness_mm,
                    bj.edge_ratio_e_over_d,
                    bj.bearing_stress_mpa,
                    bj.bearing_fos,
                    bj.tearout_shear_stress_mpa,
                    bj.tearout_fos
                ), format!(
                    "Under {:.0} N radial load, increase boss thickness above {:.1} mm or edge distance e >= {:.1} mm (1.5D aerospace standard).",
                    bj.radial_load_n,
                    bj.thickness_mm * (audit.target_safety_factor / bj.bearing_fos.max(0.05)).max(1.0),
                    1.5 * bj.diameter_mm
                ));
        }
    }
    for s in &exec.scl_results {
        if !s.asme_passes {
            audit.verdict = AuditVerdict::Fail;
            audit.score_0_100 = audit.score_0_100.min(35);
            push_rec(&mut audit.recommendations, "ASME_SCL_FAIL", "CRITICAL", format!(
                    "ASME VIII-2 SCL '{}' failed: Pm={:.1} MPa (<= {:.1}), Pm+Pb={:.1} MPa (<= {:.1})",
                    s.name,
                    s.membrane_vm_mpa,
                    s.allowable_sm_mpa,
                    s.membrane_plus_bending_max_mpa,
                    1.5 * s.allowable_sm_mpa
                ), format!(
                    "Through-thickness linearization ({:.1} mm wall) exceeds ASME VIII-2 primary stress limits. Increase wall thickness or reduce bending moment.",
                    s.thickness_m * 1e3
                ));
        }
    }
    if let Some(ref fr) = exec.fracture_audit {
        if fr.unstable_now || fr.fracture_safety_factor < 1.5 {
            if fr.unstable_now || fr.fracture_safety_factor < 1.0 {
                audit.verdict = AuditVerdict::Fail;
                audit.score_0_100 = audit.score_0_100.min(25);
            } else if audit.verdict == AuditVerdict::Pass {
                audit.verdict = AuditVerdict::Warning;
                audit.score_0_100 = audit.score_0_100.min(68);
            }
            prepend_rec(&mut audit.recommendations, "FRACTURE_CRITICAL", if fr.unstable_now || fr.fracture_safety_factor < 1.0 {
                        "CRITICAL"
                    } else {
                        "RECOMMENDED"
                    }, format!(
                        "LEFM {} crack (a0={:.2} mm): K_I={:.2} MPa*m^0.5 vs K_Ic={:.1} (SF_K={:.2}x, a_c={:.2} mm)",
                        fr.crack_type.as_str(),
                        fr.initial_crack_mm,
                        fr.k_i_mpa_sqrt_m,
                        fr.k_ic_mpa_sqrt_m,
                        fr.fracture_safety_factor,
                        fr.critical_crack_mm
                    ), format!(
                        "Reduce peak tensile principal stress ({:.1} MPa), tighten NDT flaw detection below {:.2} mm, or upgrade to higher-toughness alloy (e.g. Ti_6Al_4V K_Ic=75).",
                        fr.sigma_max_mpa,
                        (fr.critical_crack_mm * 0.25).max(0.1)
                    ));
        } else if !fr.arrested && fr.propagation_cycles < 1.0e5 {
            if audit.verdict == AuditVerdict::Pass {
                audit.verdict = AuditVerdict::Warning;
                audit.score_0_100 = audit.score_0_100.min(72);
            }
            push_rec(&mut audit.recommendations, "CRACK_LIFE_LOW", "RECOMMENDED", format!(
                    "Paris crack growth life N_prop={:.2e} cycles (NDT inspection interval {:.2e} cycles)",
                    fr.propagation_cycles, fr.inspection_interval_cycles
                ), format!(
                    "Delta_K0={:.2} MPa*m^0.5 exceeds threshold {:.2}. Schedule periodic NDT inspection every {:.0} cycles or lower cyclic stress range.",
                    fr.delta_k_0_mpa_sqrt_m, fr.dk_th_mpa_sqrt_m, fr.inspection_interval_cycles
                ));
        }
        audit.fracture_audit = Some(fr.clone());
    }
    if let Some(ref hz) = exec.hertz_contact {
        if hz.shear_yield_fos < 1.0 {
            audit.verdict = AuditVerdict::Fail;
            audit.score_0_100 = audit.score_0_100.min(25);
            prepend_rec(&mut audit.recommendations, "HERTZ_YIELD_RISK", "CRITICAL", format!(
                        "Hertz {} subsurface yield risk: p0={:.1} MPa, tau_max={:.1} MPa @ z={:.3} mm vs tau_y={:.1} MPa (SF={:.2}x)",
                        hz.contact_type.as_str(),
                        hz.max_pressure_mpa,
                        hz.max_subsurface_shear_mpa,
                        hz.max_shear_depth_mm,
                        hz.allowable_shear_mpa,
                        hz.shear_yield_fos
                    ), format!(
                        "Subsurface shear exceeds Tresca yield ({:.1} MPa). Increase effective curvature radius R*={:.2} mm, lengthen contact line, or case-harden/upgrade mating alloy.",
                        hz.allowable_shear_mpa, hz.effective_radius_mm
                    ));
        } else if hz.shear_yield_fos < 1.5 || hz.spalling_fos < 1.2 {
            if audit.verdict == AuditVerdict::Pass {
                audit.verdict = AuditVerdict::Warning;
                audit.score_0_100 = audit.score_0_100.min(70);
            }
            push_rec(&mut audit.recommendations, "HERTZ_SPALLING_RISK", "RECOMMENDED", format!(
                    "Hertz {} contact fatigue / spalling risk: tau_max={:.1} MPa @ z={:.3} mm (SF_y={:.2}x, SF_spall={:.2}x)",
                    hz.contact_type.as_str(),
                    hz.max_subsurface_shear_mpa,
                    hz.max_shear_depth_mm,
                    hz.shear_yield_fos,
                    hz.spalling_fos
                ), format!(
                    "Subsurface shear approaches contact fatigue limit ({:.1} MPa). Increase R* or contact length, tighten pin-bore clearance, or apply surface hardening.",
                    hz.spalling_limit_mpa
                ));
        }
        audit.hertz_contact = Some(hz.clone());
    }
    if let Some(f_spec) = exec.spec.fatigue {
        if let Some(vm_mpa) = audit.max_von_mises_mpa {
            let fres = evaluate_fatigue(&exec.material, vm_mpa * 1e6, f_spec);
            if fres.goodman_fos < 1.5 {
                if fres.goodman_fos < 1.0 {
                    audit.verdict = AuditVerdict::Fail;
                    audit.score_0_100 = audit.score_0_100.min(30);
                } else if audit.verdict == AuditVerdict::Pass {
                    audit.verdict = AuditVerdict::Warning;
                    audit.score_0_100 = audit.score_0_100.min(72);
                }
                prepend_rec(&mut audit.recommendations, "FATIGUE_LIFE", if fres.goodman_fos < 1.0 {
                            "CRITICAL"
                        } else {
                            "RECOMMENDED"
                        }, format!(
                            "High-cycle fatigue Goodman FoS = {:.2}x (Soderberg {:.2}x, life {:.2e} cycles vs target {:.2e})",
                            fres.goodman_fos, fres.soderberg_fos, fres.predicted_cycles, fres.target_cycles
                        ), format!(
                            "Alternating stress {:.1} MPa + mean stress {:.1} MPa (R={:.2}) vs endurance limit Se={:.1} MPa. Reduce notch Kt or upgrade alloy for infinite life.",
                            fres.alternating_stress_mpa,
                            fres.mean_stress_mpa,
                            fres.stress_ratio_r,
                            fres.endurance_limit_mpa
                        ));
            }
            audit.fatigue = Some(fres);
        }
    }
    audit
}

/// Deterministic AI structural engineering audit with quantitative thickness/fillet/material-swap advice!
pub fn audit_static(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    res: &StaticResult,
    target_fos: f64,
) -> EngineeringAudit {
    let target_fos = target_fos.max(1.0);
    let max_vm_mpa = res.max_von_mises * 1e-6;
    let yield_mpa = mat.yield_strength * 1e-6;
    let fos = res.min_safety_factor;
    let yield_ratio = res.yield_ratio;
    let max_disp_mm = res.max_displacement * 1e3;

    // Spatial clustering for top-3 distinct stress hotspots
    let diag = mesh.bbox().diagonal().max(1e-6);
    let hotspots = extract_top_hotspots(&mesh.nodes, &res.nodal_von_mises, 1e-6, "MPa", diag * 0.14, 3);

    // Estimate local stress concentration Kt = max_vm / 85th_percentile_vm
    let mut sorted_vm = res.nodal_von_mises.clone();
    compact_sort_f64(&mut sorted_vm);
    let p85 = sorted_vm[(sorted_vm.len() * 85 / 100).min(sorted_vm.len().saturating_sub(1))]
        .max(1e-3);
    let kt_est = (res.max_von_mises / p85).clamp(1.0, 20.0);

    let verdict = if fos >= target_fos {
        AuditVerdict::Pass
    } else if fos >= 1.15 {
        AuditVerdict::Warning
    } else {
        AuditVerdict::Fail
    };

    let score = if fos >= target_fos * 1.25 {
        100
    } else if fos >= target_fos {
        92
    } else if fos >= 1.0 {
        (50.0 + 40.0 * (fos - 1.0) / (target_fos - 1.0).max(0.1)).round() as u32
    } else {
        (45.0 * fos).round().clamp(5.0, 45.0) as u32
    };

    let mut recs = Vec::new();
    let sz = mesh.bbox().size();
    let char_thick_mm = sz.x.min(sz.y).min(sz.z) * 1e3;
    let hot_mm = [
        res.max_von_mises_pos.x * 1e3,
        res.max_von_mises_pos.y * 1e3,
        res.max_von_mises_pos.z * 1e3,
    ];

    if fos < target_fos {
        // 1. Quantitative section thickening (bending modulus scaling: sigma ~ 1/t^2)
        let ratio = (target_fos / fos.max(1e-6)).max(1.0);
        let bend_mult = ratio.sqrt();
        let axial_mult = ratio;
        let delta_bend_mm = (bend_mult - 1.0) * char_thick_mm * 0.35;
        push_rec(&mut recs, "THICKEN", if fos < 1.15 { "CRITICAL" } else { "RECOMMENDED" }, format!(
                "Increase local cross-section thickness near ({:.1}, {:.1}, {:.1}) mm by +{:.0}% (~+{:.1} mm)",
                hot_mm[0],
                hot_mm[1],
                hot_mm[2],
                (bend_mult - 1.0) * 100.0,
                delta_bend_mm.max(0.5)
            ), format!(
                "Bending-dominated scaling requires t_new/t_old >= sqrt({target_fos:.2}/{fos:.2}) = {bend_mult:.2}x \
                 (pure membrane/axial requires {axial_mult:.2}x) to drop Von Mises from {max_vm_mpa:.1} MPa to <= {:.1} MPa.",
                yield_mpa / target_fos
            ));
    }

    if kt_est > 2.1 {
        let r_fillet = (char_thick_mm * 0.18).clamp(2.0, 12.0);
        push_rec(&mut recs, "FILLET", if fos < target_fos {
                "CRITICAL"
            } else {
                "RECOMMENDED"
            }, format!(
                "Add R{:.1} mm stress-relief fillet or gusset rib at hotspot ({:.1}, {:.1}, {:.1}) mm",
                r_fillet, hot_mm[0], hot_mm[1], hot_mm[2]
            ), format!(
                "Local stress concentration ratio Kt_est = {kt_est:.2}x (peak {max_vm_mpa:.1} MPa vs P85 {:.1} MPa). \
                 A smooth R{r_fillet:.1} mm fillet typically reduces peak notch stress by 25%-40% with < 2% mass penalty.",
                p85 * 1e-6
            ));
    }

    // Stiffness / precision deflection check
    let span_mm = sz.x.max(sz.y).max(sz.z) * 1e3;
    if max_disp_mm > span_mm / 250.0 {
        push_rec(&mut recs, "STIFFEN", "RECOMMENDED", format!(
                "High elastic deflection ({max_disp_mm:.3} mm = L/{:.0}); add triangular stiffening gussets",
                span_mm / max_disp_mm.max(1e-6)
            ), format!(
                "Deflection exceeds L/250 precision CNC threshold ({:.3} mm). Switching to higher-modulus alloy or adding ribs raises EI directly.",
                span_mm / 250.0
            ));
    }

    // Over-engineered weight reduction opportunity!
    if fos > target_fos * 2.5 {
        let save_pct = ((1.0 - (target_fos * 1.5 / fos).sqrt()) * 100.0).clamp(15.0, 50.0);
        push_rec(&mut recs, "LIGHTWEIGHT", "OPTIMIZATION", format!(
                "Structure is over-designed (FoS={fos:.2}x >> target {target_fos:.1}x); run SIMP topology optimization to cut ~{save_pct:.0}% mass"
            ), format!(
                "Peak stress {max_vm_mpa:.1} MPa uses only {:.1}% of {} yield ({yield_mpa:.0} MPa). \
                 Run `solve: topopt(volume={:.2})` to carve out zero-stress dead zones.",
                yield_ratio * 100.0,
                mat.id,
                (1.0 - save_pct / 100.0).clamp(0.45, 0.80)
            ));
    }

    // Material substitution matrix
    let mut alts = Vec::new();
    for cand in builtin_materials() {
        if cand.id == mat.id {
            continue;
        }
        // In linear elasticity under force control, stress is essentially independent of E (depends weakly on nu)
        let pred_fos = if max_vm_mpa > 1e-6 {
            (cand.yield_strength * 1e-6) / max_vm_mpa
        } else {
            999.0
        };
        let mass_delta_pct = (cand.density / mat.density - 1.0) * 100.0;
        let cost_ratio = cand.relative_cost / mat.relative_cost.max(0.05);
        if pred_fos >= target_fos && (pred_fos > fos * 1.15 || mass_delta_pct < -15.0) {
            alts.push(MaterialAlternative {
                material_id: cand.id,
                name: cand.name,
                predicted_fos: pred_fos,
                mass_delta_pct,
                cost_ratio,
            });
        }
    }
    compact_sort_by(&mut alts, |a, b| {
        // Prefer lighter + stronger + cost-effective upgrades
        let score_a = a.cost_ratio + (a.mass_delta_pct / 100.0).max(-0.5);
        let score_b = b.cost_ratio + (b.mass_delta_pct / 100.0).max(-0.5);
        score_a.total_cmp(&score_b)
    });
    alts.truncate(4);

    if fos < target_fos {
        if let Some(best) = alts.first() {
            push_rec(&mut recs, "MATERIAL_SWAP", "RECOMMENDED", format!(
                    "Drop-in material upgrade: {} -> {} raises FoS to {:.2}x (mass {:+.1}%, cost {:.1}x)",
                    mat.id, best.material_id, best.predicted_fos, best.mass_delta_pct, best.cost_ratio
                ), format!(
                    "Requires zero CAD geometry changes. {} achieves FoS={:.2}x >= target {:.1}x.",
                    best.name, best.predicted_fos, target_fos
                ));
        }
    }

    if let Some(fi) = res.max_tsai_wu_index {
        if fi >= 1.0 / (target_fos * target_fos) {
            push_rec(&mut recs, "COMPOSITE_LAYUP", if fi >= 1.0 { "CRITICAL" } else { "RECOMMENDED" }, format!(
                    "Anisotropic Tsai-Wu failure index FI = {fi:.3} (FoS = {:.2}x); align principal fibers/print layers with peak load path",
                    res.min_tsai_wu_fos.unwrap_or(fos)
                ), format!(
                    "Orthotropic {} exhibits directional strength sensitivity (orientation {:?} deg). Re-orienting build/fiber axes or switching to CFRP_Woven eliminates transverse/Z-interlayer delamination.",
                    mat.id, mat.orientation_deg
                ));
        }
    }

    if res.zz_error_pct > 10.0 {
        push_rec(&mut recs, "MESH_REFINE", if res.zz_error_pct > 20.0 {
                "CRITICAL"
            } else {
                "RECOMMENDED"
            }, format!(
                "Zienkiewicz-Zhu discretization error eta = {:.1}% (> 10% target); refine mesh size by 0.6x or switch to TET10",
                res.zz_error_pct
            ), format!(
                "High stress-gradient discontinuity detected across elements (ZZ energy-norm error {:.2}%). Reducing cell size cuts discretization error roughly linearly for HEX8 and quadratically for TET10.",
                res.zz_error_pct
            ));
    }

    let mut a = EngineeringAudit::empty(
        model_name,
        if res.contact_iterations > 0 {
            "static_compression_contact"
        } else if mat.is_orthotropic() {
            "orthotropic_static"
        } else {
            "linear_static"
        },
    );
    a.verdict = verdict;
    a.score_0_100 = score;
    a.target_safety_factor = target_fos;
    a.min_safety_factor = Some(fos);
    a.yield_ratio = Some(yield_ratio);
    a.max_von_mises_mpa = Some(max_vm_mpa);
    a.max_displacement_mm = Some(max_disp_mm);
    a.stress_concentration_est = Some(kt_est);
    a.zz_error_pct = Some(res.zz_error_pct);
    a.max_tsai_wu_index = res.max_tsai_wu_index;
    a.reactions = res.anchor_reactions.clone();
    a.equilibrium_force_residual_n = Some((res.applied_force_sum + res.reaction_force_sum).norm());
    a.equilibrium_moment_residual_nm =
        Some((res.applied_moment_sum + res.reaction_moment_sum).norm());
    a.hotspots = hotspots;
    a.recommendations = recs;
    a.material_alternatives = alts;
    a
}

/// Deterministic AI Engineering Audit for Nonlinear J2 Elasto-Plastic Simulations.
pub fn audit_plastic(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    pl: &PlasticResult,
    target_fos: f64,
) -> EngineeringAudit {
    let mut base = audit_static(model_name, mesh, mat, &pl.static_result, target_fos);
    base.analysis = "j2_elasto_plastic".into();
    base.max_eq_plastic_strain = Some(pl.max_eq_plastic_strain);
    base.plastic_zone_pct = Some(pl.plastic_zone_fraction * 100.0);

    if pl.max_eq_plastic_strain > 0.02 {
        base.verdict = AuditVerdict::Fail;
        base.score_0_100 = base.score_0_100.min(35);
        prepend_rec(&mut base.recommendations, "PLASTIC_YIELD", "CRITICAL", format!(
                    "Excessive permanent plastic strain eps_p = {:.3}% ({:.1}% volume yielded)",
                    pl.max_eq_plastic_strain * 100.0,
                    pl.plastic_zone_fraction * 100.0
                ), format!(
                    "J2 elasto-plastic solve exceeded 2.0% plastic strain limit over {:.1}% of volume ({} Newton iterations). Reinforce plastic hinge zone or upgrade to higher-yield alloy.",
                    pl.plastic_zone_fraction * 100.0,
                    pl.total_nr_iterations
                ));
    } else if pl.max_eq_plastic_strain > 1e-5 {
        if base.verdict == AuditVerdict::Pass {
            base.verdict = AuditVerdict::Warning;
            base.score_0_100 = base.score_0_100.min(78);
        }
        prepend_rec(&mut base.recommendations, "LOCAL_PLASTICITY", "RECOMMENDED", format!(
                    "Localized yielding detected: max eps_p = {:.4}% ({:.2}% volume yielded)",
                    pl.max_eq_plastic_strain * 100.0,
                    pl.plastic_zone_fraction * 100.0
                ), format!(
                    "Structure remains stable under isotropic hardening (Et/E = {:.1}%), but permanent set will remain after unloading.",
                    pl.tangent_modulus_ratio * 100.0
                ));
    }
    base
}

/// Deterministic AI Engineering Audit for 3D Norton Creep & Larson-Miller Rupture.
pub fn audit_creep(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    cr: &CreepResult,
    target_fos: f64,
) -> EngineeringAudit {
    let mut base = audit_static(model_name, mesh, mat, &cr.static_result, target_fos);
    base.analysis = "norton_creep".into();
    base.creep_audit = Some(Box::new(cr.clone()));

    let eps_pct = cr.max_eq_creep_strain * 100.0;
    if !cr.strain_limit_passes {
        base.verdict = AuditVerdict::Fail;
        base.score_0_100 = base.score_0_100.min(35);
        prepend_rec(&mut base.recommendations, "CREEP_STRAIN_EXCEEDED", "CRITICAL", format!(
                    "Creep strain {:.4}% exceeds engineering limit {:.2}% over {:.1}h at {:.0}C",
                    eps_pct, cr.max_strain_limit_pct, cr.duration_hours, cr.service_temp_c
                ), format!(
                    "Peak Norton creep strain reached {:.4}% (initial VM {:.2} MPa -> final {:.2} MPa, relaxation {:.1}%). Lower operating temperature, thicken load-bearing section, or upgrade to a superalloy (e.g. Inconel_718).",
                    eps_pct,
                    cr.initial_max_von_mises_pa * 1e-6,
                    cr.final_max_von_mises_pa * 1e-6,
                    cr.stress_relaxation_pct
                ));
    }
    if !cr.rupture_passes {
        base.verdict = AuditVerdict::Fail;
        base.score_0_100 = base.score_0_100.min(30);
        prepend_rec(&mut base.recommendations, "CREEP_RUPTURE_RISK", "CRITICAL", format!(
                    "Larson-Miller rupture life {:.1}h < required {:.1}h (life FoS = {:.2}x)",
                    cr.rupture_time_hours, cr.duration_hours, cr.rupture_life_fos
                ), format!(
                    "At T={:.0}C (P_LM={:.1}, C_LM={:.1}), predicted creep-rupture time {:.1}h is below target service duration {:.1}h. Reduce peak stress or temperature immediately.",
                    cr.service_temp_c,
                    cr.larson_miller_param,
                    cr.larson_miller_c,
                    cr.rupture_time_hours,
                    cr.duration_hours
                ));
    } else if cr.rupture_life_fos < target_fos {
        if base.verdict == AuditVerdict::Pass {
            base.verdict = AuditVerdict::Warning;
            base.score_0_100 = base.score_0_100.min(72);
        }
        prepend_rec(&mut base.recommendations, "CREEP_RUPTURE_RISK", "RECOMMENDED", format!(
                    "Low Larson-Miller rupture life margin: FoS = {:.2}x < target {:.2}x",
                    cr.rupture_life_fos, target_fos
                ), format!(
                    "Predicted rupture time {:.1}h vs service {:.1}h (creep strain {:.4}%). Consider modest section thickening or active cooling.",
                    cr.rupture_time_hours, cr.duration_hours, eps_pct
                ));
    }
    base
}

/// Deterministic AI Engineering Audit for 3D Electro-Thermal / Electro-Thermal-Mechanical Joule Heating.
pub fn audit_electro_thermal(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    et: &ElectroThermalResult,
    target_fos: f64,
) -> EngineeringAudit {
    let mut base = audit_thermal(
        model_name,
        mesh,
        mat,
        &et.thermal_result,
        et.static_result.as_ref(),
        target_fos,
    );
    base.analysis = if et.static_result.is_some() {
        "electro_thermal_mechanical".into()
    } else {
        "electro_thermal".into()
    };
    base.electro_thermal = Some(Box::new(et.clone()));

    let margin_c = mat.max_service_temp_c - et.thermal_result.max_temp_c;
    if margin_c < 0.0 {
        base.verdict = AuditVerdict::Fail;
        base.score_0_100 = base.score_0_100.min(30);
        prepend_rec(&mut base.recommendations, "JOULE_OVERHEAT", "CRITICAL", format!(
                    "Joule heating peak {:.1} C exceeds {} limit {:.0} C (P={:.1} W, I={:.1} A)",
                    et.thermal_result.max_temp_c,
                    mat.id,
                    mat.max_service_temp_c,
                    et.joule_power_w,
                    et.total_current_a
                ), format!(
                    "Resistance R={:.3e} Ohm carrying {:.1} A (J_max={:.2} A/mm^2) produces {:.1} W Joule heat. Increase conductor cross-section, upgrade to Copper_C110, or add convective cooling.",
                    et.resistance_ohm,
                    et.total_current_a,
                    et.max_current_density_a_mm2,
                    et.joule_power_w
                ));
    } else if et.max_current_density_a_mm2 > 20.0 {
        if base.verdict == AuditVerdict::Pass {
            base.verdict = AuditVerdict::Warning;
            base.score_0_100 = base.score_0_100.min(76);
        }
        prepend_rec(&mut base.recommendations, "JOULE_OVERHEAT", "RECOMMENDED", format!(
                    "High busbar current density J_max = {:.2} A/mm^2 (> 20 A/mm^2 continuous rating)",
                    et.max_current_density_a_mm2
                ), format!(
                    "Total current {:.1} A (R={:.3e} Ohm, P={:.1} W, T_max={:.1} C). Widen current-carrying cross-section to reduce Joule heating and voltage drop ({:.4} V).",
                    et.total_current_a,
                    et.resistance_ohm,
                    et.joule_power_w,
                    et.thermal_result.max_temp_c,
                    et.voltage_drop_v
                ));
    }
    base
}

/// Deterministic Thermal & Thermo-Elastic Engineering Audit.
pub fn audit_thermal(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    th: &ThermalResult,
    coupled_static: Option<&StaticResult>,
    target_fos: f64,
) -> EngineeringAudit {
    let margin_c = mat.max_service_temp_c - th.max_temp_c;
    let diag = mesh.bbox().diagonal().max(1e-6);
    let hotspots = extract_top_hotspots(&mesh.nodes, &th.temperatures_c, 1.0, "degC", diag * 0.15, 3);

    let stress_ok = coupled_static
        .map(|s| s.min_safety_factor >= target_fos)
        .unwrap_or(true);
    let verdict = if margin_c >= 15.0 && stress_ok {
        AuditVerdict::Pass
    } else if margin_c >= 0.0 && coupled_static.map(|s| s.min_safety_factor >= 1.1).unwrap_or(true) {
        AuditVerdict::Warning
    } else {
        AuditVerdict::Fail
    };

    let mut recs = Vec::new();
    if margin_c < 20.0 {
        let target_t = (mat.max_service_temp_c - 20.0).max(45.0);
        let amb_est = th.min_temp_c.min(25.0);
        let boost = ((th.max_temp_c - amb_est) / (target_t - amb_est).max(5.0)).max(1.2);
        push_rec(&mut recs, "COOLING", if margin_c < 0.0 { "CRITICAL" } else { "RECOMMENDED" }, format!(
                "Increase convective cooling (h * A) by {:.2}x or add forced airflow to keep T_max <= {:.0} C",
                boost, target_t
            ), format!(
                "Peak temperature {:.1} C leaves only {:.1} C margin below {} limit ({:.0} C). \
                 Switching to Copper_C110 (k=388 W/mK) cuts internal conductive Delta-T ({:.1} K) by 57%.",
                th.max_temp_c,
                margin_c,
                mat.id,
                mat.max_service_temp_c,
                th.max_temp_c - th.min_temp_c
            ));
    }
    if let Some(st) = coupled_static {
        if st.min_safety_factor < target_fos {
            push_rec(&mut recs, "THERMAL_RELIEF", "RECOMMENDED", format!(
                    "Thermal expansion stress ({:.1} MPa, FoS={:.2}x) below target {target_fos:.1}x; use slotted mounting holes",
                    st.max_von_mises * 1e-6,
                    st.min_safety_factor
                ), format!(
                    "Unconstrained thermal expansion is {:.3} mm (alpha={:.1}e-6/K). \
                     Allowing sliding on one mounting bolt eliminates constrained thermal compression.",
                    st.max_displacement * 1e3,
                    mat.thermal_expansion * 1e6
                ));
        }
    }

    let score = match verdict {
        AuditVerdict::Pass => 96,
        AuditVerdict::Warning => 72,
        AuditVerdict::Fail => 30,
    };

    let mut a = EngineeringAudit::empty(
        model_name,
        if coupled_static.is_some() {
            "thermo_elastic"
        } else {
            "thermal"
        },
    );
    a.verdict = verdict;
    a.score_0_100 = score;
    a.target_safety_factor = target_fos;
    a.min_safety_factor = coupled_static.map(|s| s.min_safety_factor);
    a.yield_ratio = coupled_static.map(|s| s.yield_ratio);
    a.max_von_mises_mpa = coupled_static.map(|s| s.max_von_mises * 1e-6);
    a.max_displacement_mm = coupled_static.map(|s| s.max_displacement * 1e3);
    a.zz_error_pct = coupled_static.map(|s| s.zz_error_pct);
    a.max_tsai_wu_index = coupled_static.and_then(|s| s.max_tsai_wu_index);
    a.max_temp_c = Some(th.max_temp_c);
    a.thermal_margin_c = Some(margin_c);
    a.reactions = coupled_static
        .map(|s| s.anchor_reactions.clone())
        .unwrap_or_default();
    a.equilibrium_force_residual_n =
        coupled_static.map(|s| (s.applied_force_sum + s.reaction_force_sum).norm());
    a.equilibrium_moment_residual_nm =
        coupled_static.map(|s| (s.applied_moment_sum + s.reaction_moment_sum).norm());
    a.hotspots = hotspots;
    a.recommendations = recs;
    a
}

/// Deterministic Engineering Audit for 3D Acoustic Helmholtz Cavity Eigenmodes.
pub fn audit_acoustic(model_name: &str, ac: &AcousticResult) -> EngineeringAudit {
    let mut a = EngineeringAudit::empty(model_name, "acoustic_helmholtz");
    a.first_natural_freq_hz = ac.modes.first().map(|m| m.frequency_hz);
    a.acoustic = Some(Box::new(ac.clone()));
    a
}

/// Deterministic Engineering Audit for 6-DOF Superelement Port Stiffness & Compliance.
pub fn audit_port_stiffness(model_name: &str, ps: &PortStiffnessResult) -> EngineeringAudit {
    let mut a = EngineeringAudit::empty(model_name, "port_stiffness_6dof");
    a.port_stiffness = Some(Box::new(ps.clone()));
    if ps.reciprocity_rel_err > 1e-4 {
        a.verdict = AuditVerdict::Warning;
        a.score_0_100 = 75;
    }
    a
}

/// Deterministic Geotechnical / Filtration Audit for 3D Darcy Porous Media Seepage & Piping Safety.
pub fn audit_darcy(model_name: &str, dr: &DarcyResult) -> EngineeringAudit {
    let mut a = EngineeringAudit::empty(model_name, "darcy_seepage");
    a.target_safety_factor = 2.0;
    a.min_safety_factor = Some(dr.piping_safety_factor);
    a.darcy_seepage = Some(Box::new(dr.clone()));
    if dr.piping_safety_factor < 1.0 {
        a.verdict = AuditVerdict::Fail;
        a.score_0_100 = 25;
        push_rec(&mut a.recommendations, "PIPING_RISK", "CRITICAL", format!(
                "Critical hydraulic piping risk: i_max={:.3} exceeds critical i_c={:.2} (SF={:.2}x < 1.0)",
                dr.max_hydraulic_gradient, dr.critical_hydraulic_gradient, dr.piping_safety_factor
            ), format!(
                "Seepage flow Q={:.3} L/min across dP={:.1} kPa (k_eff={:.3e} m^2). Lengthen seepage path, install a low-permeability cutoff wall, or add downstream weighted filter blanket.",
                dr.total_flow_lpm,
                dr.pressure_drop_pa * 1e-3,
                dr.effective_permeability_m2
            ));
    } else if !dr.piping_passes {
        a.verdict = AuditVerdict::Warning;
        a.score_0_100 = 70;
        push_rec(&mut a.recommendations, "PIPING_RISK", "RECOMMENDED", format!(
                "Low piping safety margin: SF={:.2}x < 2.0 (i_max={:.3} vs i_c={:.2})",
                dr.piping_safety_factor, dr.max_hydraulic_gradient, dr.critical_hydraulic_gradient
            ), format!(
                "Increase seepage path length or add graded drainage filter to raise Terzaghi piping SF above 2.0 (Q={:.3} L/min).",
                dr.total_flow_lpm
            ));
    }
    a
}

/// Deterministic Modal Resonance & Harmonic Avoidance Engineering Audit.
pub fn audit_modal(
    model_name: &str,
    mat: &Material,
    modal: &ModalResult,
    excitation_hz: Option<f64>,
) -> EngineeringAudit {
    let f1 = modal.modes.first().map(|m| m.frequency_hz).unwrap_or(0.0);
    let mut verdict = AuditVerdict::Pass;
    let mut score = 95u32;
    let mut recs = Vec::new();

    if f1 <= 1e-2 {
        verdict = AuditVerdict::Fail;
        score = 10;
        push_rec(&mut recs, "RIGID_BODY_MODE", "CRITICAL", format!("Zero-frequency rigid-body mode detected (f1 = {f1:.4} Hz); check boundary supports"), "An unconstrained mechanism or numerical rank deficiency exists in the modal model.".into());
    } else if let Some(f_ex) = excitation_hz {
        // Check fundamental (1x) and 2-blade propeller harmonic (2x) against all extracted modes
        for (h_mult, label) in [(1.0, "1X shaft"), (2.0, "2X blade-pass")] {
            let f_target = f_ex * h_mult;
            for m in &modal.modes {
                let sep = (m.frequency_hz - f_target).abs() / f_target.max(1e-6);
                if sep < 0.20 {
                    verdict = AuditVerdict::Fail;
                    score = 35;
                    let req_stiff = (1.25 / (m.frequency_hz / f_target).max(0.1)).powi(2);
                    push_rec(&mut recs, "STIFFEN_MODAL", "CRITICAL", format!(
                            "Mode {} ({:.1} Hz) collides with {label} excitation ({:.1} Hz, sep {:.1}% < 20%)",
                            m.mode_index,
                            m.frequency_hz,
                            f_target,
                            sep * 100.0
                        ), format!(
                            "Increase arm height by +{:.0}% (f ~ h) or raise EI/m by {req_stiff:.2}x to shift Mode {} above {:.1} Hz.",
                            (1.25 * f_target / m.frequency_hz.max(1.0) - 1.0).max(0.15) * 100.0,
                            m.mode_index,
                            f_target * 1.25
                        ));
                } else if sep < 0.30 && verdict == AuditVerdict::Pass {
                    verdict = AuditVerdict::Warning;
                    score = 75;
                }
            }
        }
        if recs.is_empty() {
            push_rec(&mut recs, "RESONANCE_CLEAR", "OPTIMIZATION", format!(
                    "All {} extracted modes clear {:.0} Hz excitation ({:.0} RPM) with > 20% frequency margin",
                    modal.modes.len(),
                    f_ex,
                    f_ex * 60.0
                ), format!(
                    "Fundamental Mode 1 = {f1:.1} Hz ({} total mass {:.3} kg).",
                    mat.id, modal.total_mass_kg
                ));
        }
    }

    let max_cum_mass = modal
        .cumulative_mass_ratios
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    if max_cum_mass < 0.90 {
        push_rec(&mut recs, "MODAL_MASS_INSUFFICIENT", "RECOMMENDED", format!(
                "Cumulative effective modal mass ({:.1}% X / {:.1}% Y / {:.1}% Z) is below 90% NASA-STD-7002 / ASCE 7 threshold",
                modal.cumulative_mass_ratios[0] * 100.0,
                modal.cumulative_mass_ratios[1] * 100.0,
                modal.cumulative_mass_ratios[2] * 100.0
            ), format!(
                "Increase extracted mode count beyond {} (e.g. modes={}) to capture >= 90% effective modal mass along active excitation axes.",
                modal.modes.len(),
                (modal.modes.len() * 2).max(12)
            ));
    }

    let mut a = EngineeringAudit::empty(model_name, "modal");
    a.verdict = verdict;
    a.score_0_100 = score;
    a.target_safety_factor = 1.25;
    a.first_natural_freq_hz = Some(f1);
    a.modal_mass_ratios_xyz = Some(modal.cumulative_mass_ratios);
    a.recommendations = recs;
    a
}

/// Deterministic Harmonic Frequency Response (FRF) Engineering Audit.
pub fn audit_harmonic(model_name: &str, hm: &HarmonicResult) -> EngineeringAudit {
    let verdict = if hm.peak_amplification_q > 15.0 {
        AuditVerdict::Warning
    } else {
        AuditVerdict::Pass
    };
    let score = if hm.peak_amplification_q > 20.0 {
        65
    } else if hm.peak_amplification_q > 10.0 {
        80
    } else {
        95
    };
    let mut recs = Vec::new();
    if hm.peak_amplification_q > 10.0 {
        push_rec(&mut recs, "HARMONIC_DAMPING", "RECOMMENDED", format!(
                "Sharp resonant peak at {:.1} Hz (Q = {:.1}x, peak amp {:.3} mm, zeta = {:.3})",
                hm.peak_freq_hz,
                hm.peak_amplification_q,
                hm.peak_amplitude_m * 1e3,
                hm.damping_ratio
            ), format!(
                "Dynamic magnification Q = {:.1}x relative to static amplitude {:.4} mm. Add viscoelastic damping or stiffen structure to shift resonance outside sweep band.",
                hm.peak_amplification_q,
                hm.static_amplitude_m * 1e3
            ));
    }
    let mut a = EngineeringAudit::empty(model_name, "harmonic_frf");
    a.verdict = verdict;
    a.score_0_100 = score;
    a.target_safety_factor = 1.5;
    a.max_displacement_mm = Some(hm.peak_amplitude_m * 1e3);
    a.harmonic_peak_freq_hz = Some(hm.peak_freq_hz);
    a.harmonic_peak_q = Some(hm.peak_amplification_q);
    a.first_natural_freq_hz = hm.modal_frequencies_hz.first().copied();
    a.recommendations = recs;
    a
}

/// Deterministic Implicit Newmark-beta Transient Dynamics Engineering Audit.
pub fn audit_transient_dynamic(
    model_name: &str,
    td: &TransientDynamicResult,
    target_fos: f64,
) -> EngineeringAudit {
    let fos = td.min_safety_factor;
    let verdict = if fos >= target_fos {
        AuditVerdict::Pass
    } else if fos >= 1.15 {
        AuditVerdict::Warning
    } else {
        AuditVerdict::Fail
    };
    let score = if fos >= target_fos {
        96
    } else if fos >= 1.15 {
        74
    } else {
        32
    };
    let mut recs = Vec::new();
    if fos < target_fos {
        push_rec(&mut recs, "DYNAMIC_IMPACT", if fos < 1.15 { "CRITICAL" } else { "RECOMMENDED" }, format!(
                "Peak transient dynamic stress {:.1} MPa at t={:.2} ms yields FoS={:.2}x < target {:.1}x",
                td.peak_von_mises_pa * 1e-6,
                td.peak_time_s * 1e3,
                fos,
                target_fos
            ), format!(
                "Peak dynamic deflection {:.3} mm under '{}' load (zeta={:.3}). Add structural damping or stiffen load path to attenuate transient overshoot.",
                td.peak_displacement_m * 1e3,
                td.load_profile_name,
                td.damping_ratio
            ));
    }
    let mut a = EngineeringAudit::empty(model_name, "transient_dynamic_newmark");
    a.verdict = verdict;
    a.score_0_100 = score;
    a.target_safety_factor = target_fos;
    a.min_safety_factor = Some(fos);
    a.yield_ratio = if fos > 1e-6 { Some(1.0 / fos) } else { None };
    a.max_von_mises_mpa = Some(td.peak_von_mises_pa * 1e-6);
    a.max_displacement_mm = Some(td.peak_displacement_m * 1e3);
    a.dynamic_amplification_factor = Some(td.daf);
    a.hotspots = vec![HotspotInfo {
        rank: 1,
        value: td.peak_von_mises_pa * 1e-6,
        unit: "MPa".into(),
        position_mm: [
            td.peak_von_mises_pos.x * 1e3,
            td.peak_von_mises_pos.y * 1e3,
            td.peak_von_mises_pos.z * 1e3,
        ],
    }];
    a.recommendations = recs;
    a
}

/// Deterministic NASA GEVS / MIL-STD-810 Random Vibration PSD & Steinberg Fatigue Audit.
pub fn audit_random_vibration(
    model_name: &str,
    rv: &RandomVibResult,
    target_fos: f64,
) -> EngineeringAudit {
    let fos = rv.steinberg.fos_3sigma;
    let pf = &rv.psd_fatigue;
    let dmg = rv.steinberg.total_damage.max(pf.dirlik_damage);
    let verdict = if fos >= target_fos && dmg < 0.7 {
        AuditVerdict::Pass
    } else if fos >= 1.0 && dmg < 1.0 {
        AuditVerdict::Warning
    } else {
        AuditVerdict::Fail
    };
    let score = if verdict == AuditVerdict::Pass {
        95
    } else if verdict == AuditVerdict::Warning {
        72
    } else {
        30
    };
    let mut recs = Vec::new();
    if pf.dirlik_damage >= 1.0 || pf.steinberg_damage >= 1.0 {
        push_rec(
            &mut recs,
            "PSD_FATIGUE_RISK",
            "CRITICAL",
            format!(
                "Spectral fatigue life insufficient over {:.2}h test: Dirlik={:.2}h (D={:.3}), Steinberg={:.2}h (D={:.3}), Rayleigh={:.2}h (gamma={:.3})",
                pf.duration_h,
                pf.dirlik_life_h,
                pf.dirlik_damage,
                pf.steinberg_life_h,
                pf.steinberg_damage,
                pf.rayleigh_life_h,
                pf.irregularity_gamma
            ),
            format!(
                "RMS Von Mises {:.1} MPa at f0={:.1} Hz exceeds MIL-STD-810H spectral endurance. Add viscoelastic damping, stiffen primary mode above PSD plateau, or upgrade alloy.",
                pf.sigma_rms_mpa, pf.zero_crossing_hz
            ),
        );
    }
    if dmg >= 1.0 || fos < target_fos {
        push_rec(&mut recs, "RANDOM_VIBRATION", if dmg >= 1.0 || fos < 1.0 {
                "CRITICAL"
            } else {
                "RECOMMENDED"
            }, format!(
                "3-sigma Von Mises {:.1} MPa (FoS={:.2}x) and Steinberg 3-band damage D={:.3} over {:.0}s (peak {:.1} Grms)",
                rv.max_vm_3sigma_pa * 1e-6,
                fos,
                dmg,
                rv.steinberg.duration_s,
                rv.max_accel_1sigma_g
            ), format!(
                "Input {:.2} Grms amplified to {:.2} Grms at f0={:.1} Hz (zeta={:.3}). Increase primary stiffness to push f1 above PSD plateau or add constrained-layer viscoelastic damping.",
                rv.input_grms,
                rv.max_accel_1sigma_g,
                rv.steinberg.zero_crossing_hz,
                rv.damping_ratio
            ));
    }
    let mut a = EngineeringAudit::empty(model_name, "random_vibration_psd");
    a.verdict = verdict;
    a.score_0_100 = score;
    a.target_safety_factor = target_fos;
    a.min_safety_factor = Some(fos);
    a.yield_ratio = if fos > 1e-6 { Some(1.0 / fos) } else { None };
    a.max_von_mises_mpa = Some(rv.max_vm_3sigma_pa * 1e-6);
    a.max_displacement_mm = Some(rv.max_disp_3sigma_m * 1e3);
    a.harmonic_peak_freq_hz = rv.modal_participation.first().map(|m| m.freq_hz);
    a.harmonic_peak_q = Some(0.5 / rv.damping_ratio.max(1e-4));
    a.first_natural_freq_hz = rv.modal_participation.first().map(|m| m.freq_hz);
    a.hotspots = vec![HotspotInfo {
        rank: 1,
        value: rv.max_vm_3sigma_pa * 1e-6,
        unit: "MPa (3-sigma)".into(),
        position_mm: [
            rv.peak_vm_pos.x * 1e3,
            rv.peak_vm_pos.y * 1e3,
            rv.peak_vm_pos.z * 1e3,
        ],
    }];
    a.recommendations = recs;
    a.psd_fatigue = Some(Box::new(rv.psd_fatigue.clone()));
    a
}

/// Deterministic Pre-Stressed / Stress-Stiffened Modal Engineering Audit.
pub fn audit_prestressed_modal(
    model_name: &str,
    mat: &Material,
    pm: &PrestressedModalResult,
    excitation_hz: Option<f64>,
) -> EngineeringAudit {
    let mut a = audit_modal(model_name, mat, &pm.prestressed_modal, excitation_hz);
    a.analysis = "prestressed_modal".into();
    a.min_safety_factor = Some(pm.preload_static.min_safety_factor);
    a.max_von_mises_mpa = Some(pm.preload_static.max_von_mises * 1e-6);
    if let (Some(&fb), Some(&fp), Some(&sh)) = (
        pm.base_frequencies_hz.first(),
        pm.prestressed_frequencies_hz.first(),
        pm.frequency_shift_pct.first(),
    ) {
        if sh < -15.0 {
            if a.verdict == AuditVerdict::Pass {
                a.verdict = AuditVerdict::Warning;
                a.score_0_100 = a.score_0_100.min(72);
            }
            push_rec(&mut a.recommendations, "STRESS_SOFTENING", "RECOMMENDED", format!(
                    "Compressive preload softened Mode 1 from {:.1} Hz to {:.1} Hz ({:+.1}% shift)",
                    fb, fp, sh
                ), "Significant stress softening indicates proximity to Euler buckling. Increase section inertia or reduce compressive axial load.".into());
        }
    }
    a
}

/// Deterministic Multi-Loadcase Envelope Engineering Audit (evaluates governing loadcase).
pub fn audit_loadcase_envelope(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    env: &LoadcaseEnvelopeResult,
    target_fos: f64,
) -> EngineeringAudit {
    let gov = &env.cases[env.governing_loadcase_idx];
    let mut a = audit_static(model_name, mesh, mat, &gov.result, target_fos);
    a.analysis = "static_loadcase_envelope".into();
    a.max_von_mises_mpa = Some(env.envelope_max_von_mises * 1e-6);
    a.min_safety_factor = Some(env.envelope_min_safety_factor);
    a.max_displacement_mm = Some(env.envelope_max_displacement * 1e3);
    a.governing_loadcase = Some(env.governing_loadcase.clone());
    a
}

/// Deterministic Seismic / Aerospace Shock Response Spectrum (`SRSS` / `CQC`) Engineering Audit.
pub fn audit_response_spectrum(
    model_name: &str,
    rs: &ResponseSpectrumResult,
    target_fos: f64,
) -> EngineeringAudit {
    let fos = rs.min_safety_factor;
    let f1 = rs
        .modal_result
        .modes
        .first()
        .map(|m| m.frequency_hz)
        .unwrap_or(0.0);
    let mut verdict = if fos >= target_fos {
        AuditVerdict::Pass
    } else if fos >= 1.0 {
        AuditVerdict::Warning
    } else {
        AuditVerdict::Fail
    };
    let mut score = match verdict {
        AuditVerdict::Pass => 95,
        AuditVerdict::Warning => 72,
        AuditVerdict::Fail => 30,
    };
    let mut recs = Vec::new();
    if !rs.modal_mass_90pct_pass {
        if verdict == AuditVerdict::Pass {
            verdict = AuditVerdict::Warning;
            score = score.min(78);
        }
        push_rec(&mut recs, "MODAL_MASS_INSUFFICIENT", "RECOMMENDED", format!(
                "Directional cumulative effective modal mass is {:.1}% (< 90% NASA-STD-7002 / ASCE 7 requirement)",
                rs.cumulative_dir_mass_ratio * 100.0
            ), format!(
                "Increase modes beyond {} (e.g. modes={}) so >= 90% of structural mass participates along excitation direction.",
                rs.mode_responses.len(),
                (rs.mode_responses.len() * 2).max(12)
            ));
    }
    if fos < target_fos {
        push_rec(&mut recs, "RESPONSE_SPECTRUM", if fos < 1.0 { "CRITICAL" } else { "RECOMMENDED" }, format!(
                "{} spectral peak Von Mises {:.1} MPa (FoS {:.2}x < {:.1}x), base shear {:.1} N",
                rs.method.as_str(),
                rs.max_von_mises_pa * 1e-6,
                fos,
                target_fos,
                rs.base_shear_n
            ), format!(
                "Peak response displacement {:.3} mm (f1={:.1} Hz, zeta={:.3}). Stiffen primary load path or add structural damping.",
                rs.max_disp_m * 1e3,
                f1,
                rs.damping_ratio
            ));
    }

    let mut a = EngineeringAudit::empty(model_name, "response_spectrum");
    a.verdict = verdict;
    a.score_0_100 = score;
    a.target_safety_factor = target_fos;
    a.min_safety_factor = Some(fos);
    a.yield_ratio = if fos > 1e-6 { Some(1.0 / fos) } else { None };
    a.max_von_mises_mpa = Some(rs.max_von_mises_pa * 1e-6);
    a.max_displacement_mm = Some(rs.max_disp_m * 1e3);
    a.first_natural_freq_hz = Some(f1);
    a.modal_mass_ratios_xyz = Some(rs.modal_result.cumulative_mass_ratios);
    a.response_spectrum = Some(Box::new(rs.clone()));
    a.hotspots = vec![HotspotInfo {
        rank: 1,
        value: rs.max_von_mises_pa * 1e-6,
        unit: "MPa".into(),
        position_mm: [
            rs.peak_vm_pos.x * 1e3,
            rs.peak_vm_pos.y * 1e3,
            rs.peak_vm_pos.z * 1e3,
        ],
    }];
    a.recommendations = recs;
    a
}

/// Evaluate cylindrical bolt/pin holes for bearing stress (`sigma_b = F / (D * t)`) and
/// double-plane shear tear-out (`tau_so = F / (2 * (e - R) * t)` vs `Sy / sqrt(3)`).
pub fn audit_bolt_joints(
    mesh: &VolumeMesh,
    mat: &Material,
    holes: &[NamedHole],
    statements: &[DslStatement],
    reactions: &[AnchorReaction],
    target_fos: f64,
) -> Vec<BoltJointAudit> {
    if holes.is_empty() {
        return Vec::new();
    }
    let bb = mesh.bbox();
    let mount_count = holes
        .iter()
        .filter(|h| h.name.to_ascii_lowercase().contains("mount"))
        .count()
        .max(1);
    let bolt_count = holes
        .iter()
        .filter(|h| {
            let n = h.name.to_ascii_lowercase();
            n.contains("bolt") || n.contains("mount")
        })
        .count()
        .max(1);
    let tau_y = mat.yield_strength / 3.0_f64.sqrt();

    let mut out = Vec::with_capacity(holes.len());
    for hole in holes {
        let hname = hole.name.to_ascii_lowercase();
        let axis = match hole.axis {
            'x' | 'X' => Vec3::new(1.0, 0.0, 0.0),
            'y' | 'Y' => Vec3::new(0.0, 1.0, 0.0),
            _ => Vec3::new(0.0, 0.0, 1.0),
        };
        let d = (2.0 * hole.radius).max(1e-6);
        let t = hole.length.max(1e-6);

        // Resolve radial force acting on this bolt hole from applied loads or reactions
        let mut f_vec = Vec3::ZERO;
        for stmt in statements {
            let (anc, fv) = match stmt {
                DslStatement::ForceLoad { anchor, force }
                | DslStatement::BearingLoad { anchor, force } => (anchor, *force),
                _ => continue,
            };
            let an = anc.trim().to_ascii_lowercase().replace('-', "_");
            if an == hname {
                f_vec += fv;
            } else if an == "mount_holes" && hname.contains("mount") {
                f_vec += fv * (1.0 / mount_count as f64);
            } else if (an == "bolt_holes" || an == "bolts")
                && (hname.contains("bolt") || hname.contains("mount"))
            {
                f_vec += fv * (1.0 / bolt_count as f64);
            }
        }
        if f_vec.norm() <= 1e-6 {
            for rx in reactions {
                let an = rx.anchor.trim().to_ascii_lowercase().replace('-', "_");
                if an == hname {
                    f_vec += rx.force_n;
                } else if an == "mount_holes" && hname.contains("mount") {
                    f_vec += rx.force_n * (1.0 / mount_count as f64);
                } else if (an == "bolt_holes" || an == "bolts")
                    && (hname.contains("bolt") || hname.contains("mount"))
                {
                    f_vec += rx.force_n * (1.0 / bolt_count as f64);
                }
            }
        }

        let f_perp = f_vec - axis * f_vec.dot(axis);
        let f_rad = f_perp.norm();

        // Compute edge distance perpendicular to hole axis (along load ray when loaded)
        let c = hole.center;
        let perp_dists: [f64; 4] = match hole.axis {
            'x' | 'X' => [
                (c.y - bb.min.y).max(0.0),
                (bb.max.y - c.y).max(0.0),
                (c.z - bb.min.z).max(0.0),
                (bb.max.z - c.z).max(0.0),
            ],
            'y' | 'Y' => [
                (c.x - bb.min.x).max(0.0),
                (bb.max.x - c.x).max(0.0),
                (c.z - bb.min.z).max(0.0),
                (bb.max.z - c.z).max(0.0),
            ],
            _ => [
                (c.x - bb.min.x).max(0.0),
                (bb.max.x - c.x).max(0.0),
                (c.y - bb.min.y).max(0.0),
                (bb.max.y - c.y).max(0.0),
            ],
        };
        let e_min_perp = perp_dists
            .iter()
            .copied()
            .filter(|&v| v > hole.radius)
            .fold(f64::INFINITY, f64::min);

        let e_ray = if f_rad > 1e-6 {
            let dir = f_perp * (1.0 / f_rad);
            let mut t_hit = f64::INFINITY;
            let slabs: [(f64, f64, f64, f64); 2] = match hole.axis {
                'x' | 'X' => [
                    (c.y, dir.y, bb.min.y, bb.max.y),
                    (c.z, dir.z, bb.min.z, bb.max.z),
                ],
                'y' | 'Y' => [
                    (c.x, dir.x, bb.min.x, bb.max.x),
                    (c.z, dir.z, bb.min.z, bb.max.z),
                ],
                _ => [
                    (c.x, dir.x, bb.min.x, bb.max.x),
                    (c.y, dir.y, bb.min.y, bb.max.y),
                ],
            };
            for (ci, di, lo, hi) in slabs {
                if di > 1e-9 {
                    t_hit = t_hit.min((hi - ci).max(0.0) / di);
                } else if di < -1e-9 {
                    t_hit = t_hit.min((lo - ci).min(0.0) / di);
                }
            }
            if t_hit.is_finite() && t_hit > hole.radius {
                t_hit
            } else {
                e_min_perp
            }
        } else {
            e_min_perp
        };

        let e = if e_ray.is_finite() {
            e_ray.max(hole.radius + 1e-5)
        } else {
            (1.5 * d).max(hole.radius + 1e-5)
        };
        let net_lig = (e - hole.radius).max(1e-5);
        let sigma_b = f_rad / (d * t);
        let tau_so = f_rad / (2.0 * net_lig * t);
        let bearing_fos = if sigma_b > 1e-3 {
            (mat.yield_strength / sigma_b).min(999.0)
        } else {
            999.0
        };
        let tearout_fos = if tau_so > 1e-3 {
            (tau_y / tau_so).min(999.0)
        } else {
            999.0
        };
        let e_over_d = e / d;
        let passes = bearing_fos >= target_fos && tearout_fos >= target_fos && e_over_d >= 1.5;

        out.push(BoltJointAudit {
            hole_name: hole.name.clone(),
            diameter_mm: d * 1e3,
            thickness_mm: t * 1e3,
            min_edge_distance_mm: e * 1e3,
            edge_ratio_e_over_d: e_over_d,
            radial_load_n: f_rad,
            bearing_stress_mpa: sigma_b * 1e-6,
            bearing_fos,
            tearout_shear_stress_mpa: tau_so * 1e-6,
            tearout_fos,
            passes,
        });
    }
    out
}

fn extract_top_hotspots(
    nodes: &[Vec3],
    values: &[f64],
    unit_scale: f64,
    unit: &str,
    min_sep: f64,
    max_count: usize,
) -> Vec<HotspotInfo> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    compact_sort_by(&mut order, |&a, &b| values[b].total_cmp(&values[a]));

    let mut chosen: Vec<(usize, Vec3)> = Vec::new();
    for ni in order {
        let p = nodes[ni];
        if chosen.iter().all(|(_, q)| (p - *q).norm() >= min_sep) {
            chosen.push((ni, p));
            if chosen.len() >= max_count {
                break;
            }
        }
    }
    chosen
        .into_iter()
        .enumerate()
        .map(|(idx, (ni, p))| HotspotInfo {
            rank: idx + 1,
            value: values[ni] * unit_scale,
            unit: unit.to_string(),
            position_mm: [p.x * 1e3, p.y * 1e3, p.z * 1e3],
        })
        .collect()
}

fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn r4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

/// CI gate classification for comparing two FEA design revisions (`voigt diff`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffStatus {
    Improved,
    Regressed,
    Unchanged,
}

impl DiffStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            DiffStatus::Improved => "IMPROVED",
            DiffStatus::Regressed => "REGRESSED",
            DiffStatus::Unchanged => "UNCHANGED",
        }
    }
}

/// Semantic FEA design revision diff comparing two executed `.vgt` simulations.
#[derive(Debug, Clone)]
pub struct DesignDiff {
    pub status: DiffStatus,
    pub model_old: String,
    pub model_new: String,
    pub analysis_old: String,
    pub analysis_new: String,
    pub verdict_old: AuditVerdict,
    pub verdict_new: AuditVerdict,
    pub material_old: String,
    pub material_new: String,
    pub material_changed: bool,
    pub elements_old: usize,
    pub elements_new: usize,
    pub nodes_old: usize,
    pub nodes_new: usize,
    pub mesh_changed: bool,
    pub mass_old_kg: f64,
    pub mass_new_kg: f64,
    pub mass_delta_kg: f64,
    pub mass_delta_pct: f64,
    pub max_vm_old_mpa: Option<f64>,
    pub max_vm_new_mpa: Option<f64>,
    pub max_vm_delta_mpa: Option<f64>,
    pub min_fos_old: Option<f64>,
    pub min_fos_new: Option<f64>,
    pub min_fos_delta: Option<f64>,
    pub max_disp_old_mm: Option<f64>,
    pub max_disp_new_mm: Option<f64>,
    pub max_disp_delta_mm: Option<f64>,
    pub zz_error_old_pct: Option<f64>,
    pub zz_error_new_pct: Option<f64>,
    pub zz_error_delta_pct: Option<f64>,
    pub first_freq_old_hz: Option<f64>,
    pub first_freq_new_hz: Option<f64>,
    pub first_freq_delta_hz: Option<f64>,
    pub reasons: Vec<String>,
}

fn outcome_mass_kg(exec: &ExecutedSimulation) -> f64 {
    match &exec.outcome {
        SimulationOutcome::Static(r) => r.total_mass_kg,
        SimulationOutcome::LoadcaseEnvelope(env) => env
            .cases
            .get(env.governing_loadcase_idx)
            .map(|c| c.result.total_mass_kg)
            .unwrap_or(0.0),
        SimulationOutcome::NonlinearStatic(nl) => nl.static_result.total_mass_kg,
        SimulationOutcome::Plastic(pl) => pl.static_result.total_mass_kg,
        SimulationOutcome::Creep(cr) => cr.static_result.total_mass_kg,
        SimulationOutcome::ThermoElastic(_, st) => st.total_mass_kg,
        SimulationOutcome::ThermalShock(ts) => ts.peak_static.total_mass_kg,
        SimulationOutcome::ElectroThermal(et) => et
            .static_result
            .as_ref()
            .map(|st| st.total_mass_kg)
            .unwrap_or_else(|| {
                crate::element::audit_mesh_quality(&exec.mesh).total_volume * exec.material.density
            }),
        SimulationOutcome::Piezo(pz) => pz.static_result.total_mass_kg,
        SimulationOutcome::Modal(md) => md.total_mass_kg,
        SimulationOutcome::PrestressedModal(pm) => pm.prestressed_modal.total_mass_kg,
        SimulationOutcome::Campbell(cb) => cb.total_mass_kg,
        SimulationOutcome::Acoustic(ac) => ac.cavity_volume_m3 * 1.204,
        SimulationOutcome::PortStiffness(ps) => ps.total_mass_kg,
        SimulationOutcome::Darcy(dr) => dr.total_volume_m3 * 1000.0,
        SimulationOutcome::Poroelastic(pe) => pe.static_result.total_mass_kg,
        SimulationOutcome::DiffusionStress(ds) => ds.peak_static.total_mass_kg,
        SimulationOutcome::Contact(ct) => ct.static_result.total_mass_kg,
        SimulationOutcome::Harmonic(hm) => hm.total_mass_kg,
        SimulationOutcome::TransientDynamic(td) => td.total_mass_kg,
        SimulationOutcome::RandomVibration(rv) => rv.total_mass_kg,
        SimulationOutcome::ResponseSpectrum(rs) => rs.modal_result.total_mass_kg,
        SimulationOutcome::TopOpt(tp) => tp.optimized_static.total_mass_kg,
        SimulationOutcome::ParamOptimize(po) => po.optimized_mass_kg,
        SimulationOutcome::Thermal(_) => {
            crate::element::audit_mesh_quality(&exec.mesh).total_volume * exec.material.density
        }
    }
}

fn verdict_rank(v: AuditVerdict) -> i32 {
    match v {
        AuditVerdict::Fail => 0,
        AuditVerdict::Warning => 1,
        AuditVerdict::Pass => 2,
    }
}

/// Compare two executed FEA revisions and classify engineering impact as `IMPROVED`, `REGRESSED`, or `UNCHANGED`.
pub fn diff_simulations(old_exec: &ExecutedSimulation, new_exec: &ExecutedSimulation) -> DesignDiff {
    let a_old = audit_executed_simulation(old_exec);
    let a_new = audit_executed_simulation(new_exec);

    let mass_old = outcome_mass_kg(old_exec);
    let mass_new = outcome_mass_kg(new_exec);
    let mass_delta = mass_new - mass_old;
    let mass_delta_pct = if mass_old > 1e-12 {
        (mass_delta / mass_old) * 100.0
    } else {
        0.0
    };

    let vm_delta = match (a_old.max_von_mises_mpa, a_new.max_von_mises_mpa) {
        (Some(o), Some(n)) => Some(n - o),
        _ => None,
    };
    let fos_delta = match (a_old.min_safety_factor, a_new.min_safety_factor) {
        (Some(o), Some(n)) => Some(n - o),
        _ => None,
    };
    let disp_delta = match (a_old.max_displacement_mm, a_new.max_displacement_mm) {
        (Some(o), Some(n)) => Some(n - o),
        _ => None,
    };
    let zz_delta = match (a_old.zz_error_pct, a_new.zz_error_pct) {
        (Some(o), Some(n)) => Some(n - o),
        _ => None,
    };
    let freq_delta = match (a_old.first_natural_freq_hz, a_new.first_natural_freq_hz) {
        (Some(o), Some(n)) => Some(n - o),
        _ => None,
    };

    let material_changed = old_exec.material.id != new_exec.material.id
        || old_exec.material.orientation_deg != new_exec.material.orientation_deg;
    let mesh_changed = old_exec.mesh.num_elements() != new_exec.mesh.num_elements()
        || old_exec.mesh.num_nodes() != new_exec.mesh.num_nodes();

    let mut reasons = Vec::new();
    let r_old = verdict_rank(a_old.verdict);
    let r_new = verdict_rank(a_new.verdict);

    let status = if r_new < r_old {
        reasons.push(format!(
            "Audit verdict regressed: {} -> {}",
            a_old.verdict.as_str(),
            a_new.verdict.as_str()
        ));
        DiffStatus::Regressed
    } else if r_new > r_old {
        reasons.push(format!(
            "Audit verdict improved: {} -> {}",
            a_old.verdict.as_str(),
            a_new.verdict.as_str()
        ));
        DiffStatus::Improved
    } else {
        let fos_rel = match (a_old.min_safety_factor, fos_delta) {
            (Some(o), Some(d)) if o > 1e-6 => d / o,
            _ => 0.0,
        };
        let vm_rel = match (a_old.max_von_mises_mpa, vm_delta) {
            (Some(o), Some(d)) if o > 1e-6 => d / o,
            _ => 0.0,
        };
        let disp_rel = match (a_old.max_displacement_mm, disp_delta) {
            (Some(o), Some(d)) if o > 1e-6 => d / o,
            _ => 0.0,
        };
        if fos_rel < -0.01 {
            reasons.push(format!(
                "Safety factor decreased by {:.1}%",
                fos_rel * 100.0
            ));
            DiffStatus::Regressed
        } else if vm_rel > 0.01 && fos_rel <= 0.01 {
            reasons.push(format!(
                "Peak Von Mises stress increased by +{:.1}%",
                vm_rel * 100.0
            ));
            DiffStatus::Regressed
        } else if fos_rel > 0.01 {
            reasons.push(format!(
                "Safety factor increased by +{:.1}%",
                fos_rel * 100.0
            ));
            DiffStatus::Improved
        } else if mass_delta_pct < -1.0 {
            reasons.push(format!(
                "Mass reduced by {:.1}% without safety regression",
                mass_delta_pct
            ));
            DiffStatus::Improved
        } else if disp_rel < -0.01 {
            reasons.push(format!(
                "Max displacement reduced by {:.1}%",
                disp_rel * 100.0
            ));
            DiffStatus::Improved
        } else if let (Some(fo), Some(fd)) = (a_old.first_natural_freq_hz, freq_delta) {
            if fo > 1e-6 && fd / fo > 0.01 {
                reasons.push(format!(
                    "Fundamental frequency increased by +{:.1}%",
                    (fd / fo) * 100.0
                ));
                DiffStatus::Improved
            } else if fo > 1e-6 && fd / fo < -0.01 {
                reasons.push(format!(
                    "Fundamental frequency dropped by {:.1}%",
                    (fd / fo) * 100.0
                ));
                DiffStatus::Regressed
            } else {
                reasons.push("Key engineering metrics within 1% tolerance".into());
                DiffStatus::Unchanged
            }
        } else {
            reasons.push("Key engineering metrics within 1% tolerance".into());
            DiffStatus::Unchanged
        }
    };

    if material_changed {
        reasons.push(format!(
            "Material changed: {} -> {}",
            old_exec.material.id, new_exec.material.id
        ));
    }
    if mesh_changed {
        reasons.push(format!(
            "Mesh changed: {} -> {} elements",
            old_exec.mesh.num_elements(),
            new_exec.mesh.num_elements()
        ));
    }

    DesignDiff {
        status,
        model_old: old_exec.spec.name.clone(),
        model_new: new_exec.spec.name.clone(),
        analysis_old: a_old.analysis,
        analysis_new: a_new.analysis,
        verdict_old: a_old.verdict,
        verdict_new: a_new.verdict,
        material_old: old_exec.material.id.clone(),
        material_new: new_exec.material.id.clone(),
        material_changed,
        elements_old: old_exec.mesh.num_elements(),
        elements_new: new_exec.mesh.num_elements(),
        nodes_old: old_exec.mesh.num_nodes(),
        nodes_new: new_exec.mesh.num_nodes(),
        mesh_changed,
        mass_old_kg: mass_old,
        mass_new_kg: mass_new,
        mass_delta_kg: mass_delta,
        mass_delta_pct,
        max_vm_old_mpa: a_old.max_von_mises_mpa,
        max_vm_new_mpa: a_new.max_von_mises_mpa,
        max_vm_delta_mpa: vm_delta,
        min_fos_old: a_old.min_safety_factor,
        min_fos_new: a_new.min_safety_factor,
        min_fos_delta: fos_delta,
        max_disp_old_mm: a_old.max_displacement_mm,
        max_disp_new_mm: a_new.max_displacement_mm,
        max_disp_delta_mm: disp_delta,
        zz_error_old_pct: a_old.zz_error_pct,
        zz_error_new_pct: a_new.zz_error_pct,
        zz_error_delta_pct: zz_delta,
        first_freq_old_hz: a_old.first_natural_freq_hz,
        first_freq_new_hz: a_new.first_natural_freq_hz,
        first_freq_delta_hz: freq_delta,
        reasons,
    }
}

impl DesignDiff {
    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        j_str(&mut m, "schema", "voigt.diff.v1");
        j_val(&mut m, "status", JsonValue::String(self.status.as_str().into()));
        j_str(&mut m, "model_old", &self.model_old);
        j_str(&mut m, "model_new", &self.model_new);
        j_str(&mut m, "analysis_old", &self.analysis_old);
        j_str(&mut m, "analysis_new", &self.analysis_new);
        j_val(&mut m, "verdict_old", JsonValue::String(self.verdict_old.as_str().into()));
        j_val(&mut m, "verdict_new", JsonValue::String(self.verdict_new.as_str().into()));
        j_str(&mut m, "material_old", &self.material_old);
        j_str(&mut m, "material_new", &self.material_new);
        j_bool(&mut m, "material_changed", self.material_changed);
        j_num(&mut m, "elements_old", self.elements_old as f64);
        j_num(&mut m, "elements_new", self.elements_new as f64);
        j_num(&mut m, "nodes_old", self.nodes_old as f64);
        j_num(&mut m, "nodes_new", self.nodes_new as f64);
        j_bool(&mut m, "mesh_changed", self.mesh_changed);
        j_r4(&mut m, "mass_old_kg", self.mass_old_kg);
        j_r4(&mut m, "mass_new_kg", self.mass_new_kg);
        j_r4(&mut m, "mass_delta_kg", self.mass_delta_kg);
        j_r2(&mut m, "mass_delta_pct", self.mass_delta_pct);
        if let (Some(o), Some(n), Some(d)) = (
            self.max_vm_old_mpa,
            self.max_vm_new_mpa,
            self.max_vm_delta_mpa,
        ) {
            j_r4(&mut m, "max_vm_old_mpa", o);
            j_r4(&mut m, "max_vm_new_mpa", n);
            j_r4(&mut m, "max_vm_delta_mpa", d);
        }
        if let (Some(o), Some(n), Some(d)) =
            (self.min_fos_old, self.min_fos_new, self.min_fos_delta)
        {
            j_r4(&mut m, "min_fos_old", o);
            j_r4(&mut m, "min_fos_new", n);
            j_r4(&mut m, "min_fos_delta", d);
        }
        if let (Some(o), Some(n), Some(d)) = (
            self.max_disp_old_mm,
            self.max_disp_new_mm,
            self.max_disp_delta_mm,
        ) {
            j_r4(&mut m, "max_disp_old_mm", o);
            j_r4(&mut m, "max_disp_new_mm", n);
            j_r4(&mut m, "max_disp_delta_mm", d);
        }
        if let (Some(o), Some(n), Some(d)) = (
            self.zz_error_old_pct,
            self.zz_error_new_pct,
            self.zz_error_delta_pct,
        ) {
            j_r4(&mut m, "zz_error_old_pct", o);
            j_r4(&mut m, "zz_error_new_pct", n);
            j_r4(&mut m, "zz_error_delta_pct", d);
        }
        if let (Some(o), Some(n), Some(d)) = (
            self.first_freq_old_hz,
            self.first_freq_new_hz,
            self.first_freq_delta_hz,
        ) {
            j_r4(&mut m, "first_freq_old_hz", o);
            j_r4(&mut m, "first_freq_new_hz", n);
            j_r4(&mut m, "first_freq_delta_hz", d);
        }
        j_val(&mut m, "reasons", JsonValue::Array(
                self.reasons
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ));
        JsonValue::Object(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{execute_spec, parse_dsl};

    #[test]
    fn test_audit_detects_overload_and_recommends_fix() {
        // Intentionally overload PLA bracket with 1200N -> MUST fail & emit THICKEN + MATERIAL_SWAP!
        let dsl = r#"
            model "overloaded_pla_bracket" {
              geometry: part("cnc_servo_bracket")
              mesh: hex8(size=8.0mm)
              material: PLA
              fix(face="left")
              load(face="top_hole", force=[0, -2500N, 0])
              solve: static(safety_factor=2.0)
            }
        "#;
        let exec = execute_spec(parse_dsl(dsl).unwrap(), None).unwrap();
        let audit = audit_executed_simulation(&exec);
        assert_eq!(audit.verdict, AuditVerdict::Fail);
        assert!(audit.recommendations.iter().any(|r| r.category == "THICKEN"));
        assert!(audit.recommendations.iter().any(|r| r.category == "MATERIAL_SWAP"));
        assert!(!audit.material_alternatives.is_empty());
        assert!(audit.to_json().to_json_pretty().contains("voigt.audit.v1"));
    }
}
