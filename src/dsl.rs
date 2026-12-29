use std::path::Path;

use crate::dynamics::{
    DynamicLoadProfile, TransientDynamicProblem, TransientDynamicResult, solve_transient_dynamic,
};
use crate::error::{Result, VoigtError};
use crate::geometry::{NamedHole, ParametricPart, SdfNode, TriMesh, builtin_part};
use crate::harmonic::{
    CrackType, FatigueSpec, FractureResult, FractureSpec, HarmonicProblem, HarmonicResult,
    HertzContactType, HertzResult, HertzSpec, evaluate_fracture, evaluate_hertz, solve_harmonic,
};
use crate::json::{JsonValue, j_bool, j_num, j_str, j_val};
use crate::material::{
    LaminateAudit, LaminateProperties, LaminateSpec, Material, PiezoelectricProps,
    evaluate_laminate_fpf_on_stresses, homogenize_laminate, lookup_material,
};
use crate::math::Vec3;
use crate::mesh::{BBox, ElementKind, VolumeMesh};
use crate::mesher::{MesherConfig, mesh_parametric_part, mesh_trimesh, mesh_trimesh_clipped};
use crate::modal::{
    AcousticProblem, AcousticResult, CampbellProblem, CampbellResult, ModalProblem, ModalResult,
    PointMass, PrestressedModalProblem, PrestressedModalResult, acoustic_medium_speed,
    solve_acoustic_modes, solve_campbell, solve_modal, solve_prestressed_modal,
};
use crate::nonlinear::{
    ConstitutiveModel, NonlinearStaticConfig, NonlinearStaticProblem, NonlinearStaticResult,
    solve_nonlinear_static,
};
use crate::piezo::{
    PiezoElectricalBC, PiezoProblem, PiezoResult, PolingAxis, solve_piezoelectric,
};
use crate::plastic::{
    CreepConfig, CreepProblem, CreepResult, PlasticConfig, PlasticProblem, PlasticResult,
    solve_creep, solve_plastic,
};
use crate::random_vib::{
    PsdPoint, RandomVibProblem, RandomVibResult, ResponseSpectrumProblem, ResponseSpectrumResult,
    SpectrumCombination, SpectrumPoint, nasa_gevs_psd, solve_random_vibration,
    solve_response_spectrum,
};
use crate::step_io::import_step_file;
use crate::structural::{
    CompressionSupport, ContactPlane, ContactProblem, ContactResult, ElasticFoundation,
    LoadcaseEnvelopeResult, LoadcaseSpec, NodeConstraint, PortStiffnessProblem,
    PortStiffnessResult, ReactionGroup, SclSpec, StaticProblem, StaticResult,
    StressLinearizationResult, StructuralLoad, SubmodelResult, SubmodelSpec,
    detect_submodel_cut_faces, linearize_stress_line, solve_contact, solve_port_stiffness,
    solve_static, solve_static_loadcases, solve_submodel,
};
use crate::thermal::{
    DarcyBC, DarcyProblem, DarcyResult, DiffusionBC, DiffusionStressProblem, DiffusionStressResult,
    ElectricalBC, ElectroThermalProblem, ElectroThermalResult, PoroelasticProblem,
    PoroelasticResult, ThermalBC, ThermalProblem, ThermalResult, ThermalShockProblem,
    ThermalShockResult, darcy_medium_permeability, solve_darcy_seepage, solve_diffusion_stress,
    solve_electro_thermal, solve_poroelastic, solve_thermal_shock, solve_thermal_steady,
    solve_thermo_elastic,
};
use crate::topopt::{TopOptConfig, TopOptResult, run_topology_optimization};

#[derive(Debug, Clone)]
pub enum GeometrySpec {
    BuiltinPart(String),
    Box { size: Vec3 },
    StlFile(String),
    ObjFile(String),
    StepFile(String),
    BaryScene(String),
}

#[derive(Debug, Clone)]
pub enum SolveSpec {
    Static {
        target_fos: f64,
    },
    NonlinearStatic {
        steps: usize,
        target_fos: f64,
        constitutive: ConstitutiveModel,
    },
    Plastic {
        steps: usize,
        hardening: f64,
        target_fos: f64,
    },
    Creep {
        config: CreepConfig,
        target_fos: f64,
    },
    Thermal,
    ThermoElastic {
        ref_temp_c: f64,
        target_fos: f64,
    },
    ThermalShock {
        duration_s: f64,
        num_steps: usize,
        initial_temp_c: f64,
        ref_temp_c: f64,
        theta: f64,
        target_fos: f64,
        k_xyz_override: Option<[f64; 3]>,
    },
    JouleHeating {
        ref_temp_c: f64,
        target_fos: f64,
    },
    Piezo {
        poling: PolingAxis,
        d33_override: Option<f64>,
        d31_override: Option<f64>,
        d15_override: Option<f64>,
        eps_r_override: Option<f64>,
        target_fos: f64,
    },
    Modal {
        num_modes: usize,
        excitation_hz: Option<f64>,
    },
    PrestressedModal {
        num_modes: usize,
        excitation_hz: Option<f64>,
    },
    Campbell {
        axis: Vec3,
        origin: Vec3,
        rpm_min: f64,
        rpm_max: f64,
        steps: usize,
        num_modes: usize,
        operating_rpm: Option<f64>,
        include_stress_stiffening: bool,
        include_spin_softening: bool,
    },
    Acoustic {
        num_modes: usize,
        speed_of_sound_m_s: f64,
        medium: String,
    },
    PortStiffness {
        port_anchor: String,
    },
    Darcy {
        permeability_m2: f64,
        viscosity_pa_s: f64,
        medium: String,
        critical_gradient: f64,
    },
    Poroelastic {
        biot_alpha: f64,
        permeability_m2: f64,
        viscosity_pa_s: f64,
        medium: String,
        storage_1_pa: Option<f64>,
        duration_s: Option<f64>,
        num_steps: usize,
        initial_pressure_pa: Option<f64>,
        drainage_length_m: Option<f64>,
        target_fos: f64,
    },
    Diffusion {
        diffusivity_m2_s: f64,
        swelling_coeff: f64,
        ref_conc: f64,
        initial_conc: f64,
        duration_s: Option<f64>,
        num_steps: usize,
        target_fos: f64,
    },
    Harmonic {
        freq_min_hz: f64,
        freq_max_hz: f64,
        damping_ratio: f64,
        num_points: usize,
        num_modes: usize,
    },
    TransientDynamic {
        duration_s: f64,
        num_steps: usize,
        load_profile: DynamicLoadProfile,
        damping_ratio: f64,
        rayleigh_alpha_m: Option<f64>,
        rayleigh_beta_k: Option<f64>,
        target_fos: f64,
    },
    RandomVibration {
        psd_curve: Vec<PsdPoint>,
        excitation_dir: Vec3,
        damping_ratio: f64,
        duration_s: f64,
        num_modes: usize,
        target_fos: f64,
    },
    ResponseSpectrum {
        spectrum: Vec<SpectrumPoint>,
        excitation_dir: Vec3,
        damping_ratio: f64,
        method: SpectrumCombination,
        num_modes: usize,
        target_fos: f64,
    },
    TopOpt {
        volume_fraction: f64,
        max_iters: usize,
    },
    ParamOptimize(ParamOptConfig),
    Contact {
        penalty_factor: f64,
        max_iters: usize,
        penetration_tol_m: f64,
        target_fos: f64,
    },
}

/// Named scalar parameter declared via `param <name> = <value>[<unit>]` in `.vgt` DSL.
#[derive(Debug, Clone)]
pub struct DslParam {
    pub name: String,
    pub raw_value: f64,
    pub unit_suffix: String,
}

/// Bounded design variable for CNC parametric size optimization (`vars=[h: 6..40, ...]`).
#[derive(Debug, Clone)]
pub struct ParamOptVar {
    pub name: String,
    pub min_val: f64,
    pub max_val: f64,
    pub unit_suffix: String,
}

/// Configuration for feasibility-first CNC parametric size optimization (`solve: optimize(...)`).
#[derive(Debug, Clone)]
pub struct ParamOptConfig {
    pub vars: Vec<ParamOptVar>,
    pub objective: String,
    pub min_fos: f64,
    pub max_disp_mm: Option<f64>,
    pub min_freq_hz: Option<f64>,
    pub max_evals: usize,
}

/// Single 3D FEA evaluation record in the parametric size optimization trajectory.
#[derive(Debug, Clone)]
pub struct ParamOptStep {
    pub eval_index: usize,
    pub params: Vec<(String, f64)>,
    pub mass_kg: f64,
    pub min_fos: f64,
    pub max_vm_mpa: f64,
    pub max_disp_mm: f64,
    pub first_freq_hz: Option<f64>,
    pub feasible: bool,
    pub violation: f64,
}

/// Complete 3D FEA parametric size optimization report with verified final mesh & static result.
#[derive(Debug, Clone)]
pub struct ParamOptResult {
    pub objective: String,
    pub feasible: bool,
    pub initial_params: Vec<(String, f64, String)>,
    pub best_params: Vec<(String, f64, String)>,
    pub initial_mass_kg: f64,
    pub optimized_mass_kg: f64,
    pub mass_reduction_pct: f64,
    pub min_fos_target: f64,
    pub max_disp_limit_mm: Option<f64>,
    pub min_freq_limit_hz: Option<f64>,
    pub initial_fos: f64,
    pub optimized_fos: f64,
    pub optimized_max_vm_mpa: f64,
    pub optimized_max_disp_mm: f64,
    pub optimized_first_freq_hz: Option<f64>,
    pub total_evals: usize,
    pub total_time_ms: f64,
    pub history: Vec<ParamOptStep>,
    pub optimized_mesh: VolumeMesh,
    pub optimized_static: StaticResult,
}

/// Configuration for ZZ-driven closed-loop Adaptive Mesh Refinement (AMR).
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveConfig {
    pub target_error_pct: f64,
    pub max_iters: usize,
}

/// Convergence record for one adaptive mesh refinement iteration.
#[derive(Debug, Clone)]
pub struct AdaptiveStep {
    pub iteration: usize,
    pub cell_size_mm: f64,
    pub elements: usize,
    pub nodes: usize,
    pub dofs: usize,
    pub max_von_mises_mpa: f64,
    pub max_displacement_mm: f64,
    pub zz_error_pct: f64,
}

#[derive(Debug, Clone)]
pub enum DslStatement {
    Fix {
        anchor: String,
        axes: [bool; 3],
    },
    PrescribedDisp {
        anchor: String,
        axes: [bool; 3],
        values: [f64; 3],
    },
    CompressionSupport {
        anchor: String,
        penalty_factor: f64,
    },
    Foundation {
        anchor: String,
        k_normal: f64,
        k_tangent: f64,
    },
    ForceLoad {
        anchor: String,
        force: Vec3,
    },
    BearingLoad {
        anchor: String,
        force: Vec3,
    },
    BoltPreload {
        anchor: String,
        preload_n: f64,
    },
    PressureLoad {
        anchor: String,
        pressure_pa: f64,
    },
    HydrostaticLoad {
        anchor: String,
        fluid_density: f64,
        gravity: f64,
        surface_level: f64,
        up_axis: Vec3,
    },
    Gravity(Vec3),
    Centrifugal {
        omega_rad_s: f64,
        axis: Vec3,
        origin: Vec3,
    },
    FixedTemp {
        anchor: String,
        temp_c: f64,
    },
    HeatPower {
        anchor: String,
        power_w: f64,
    },
    HeatFlux {
        anchor: String,
        flux_w_m2: f64,
    },
    Convection {
        anchor: String,
        h_w_m2k: f64,
        ambient_c: f64,
    },
    Radiation {
        anchor: String,
        emissivity: f64,
        ambient_c: f64,
    },
    FixedVoltage {
        anchor: String,
        volts: f64,
    },
    FloatingElectrode {
        anchor: String,
    },
    CurrentIn {
        anchor: String,
        amps: f64,
    },
    PointMass {
        anchor: String,
        mass_kg: f64,
    },
    PressureRelease {
        anchor: String,
    },
    FluidPressure {
        anchor: String,
        pressure_pa: f64,
    },
    FlowRate {
        anchor: String,
        flow_m3_s: f64,
    },
    PermeabilityRegion {
        min: Vec3,
        max: Vec3,
        permeability_m2: f64,
    },
    FixedConcentration {
        anchor: String,
        value: f64,
    },
    SpeciesFlux {
        anchor: String,
        flux: f64,
    },
    ContactPlane {
        name: String,
        point: Option<Vec3>,
        normal: Option<Vec3>,
        gap_m: f64,
        anchor: Option<String>,
    },
}

/// Box-bounded multi-material region specification (`region(box=[x0,y0,z0, x1,y1,z1], material=...)`).
#[derive(Debug, Clone)]
pub struct MaterialRegionSpec {
    pub min: Vec3,
    pub max: Vec3,
    pub material_id: String,
    pub orientation_deg: [f64; 3],
}

/// Declarative multi-loadcase block (`loadcase "<name>" { ... }`) sharing assembled K & BCs.
#[derive(Debug, Clone)]
pub struct DslLoadcase {
    pub name: String,
    pub statements: Vec<DslStatement>,
}

#[derive(Debug, Clone)]
pub struct SimulationSpec {
    pub name: String,
    pub geometry: GeometrySpec,
    pub element_kind: ElementKind,
    pub cell_size_m: f64,
    pub surface_snap: bool,
    pub material_id: String,
    pub electrical_conductivity_override: Option<f64>,
    pub thermal_conductivity_xyz_override: Option<[f64; 3]>,
    pub orientation_deg: [f64; 3],
    pub laminate: Option<LaminateSpec>,
    pub material_regions: Vec<MaterialRegionSpec>,
    pub adaptive: Option<AdaptiveConfig>,
    pub fatigue: Option<FatigueSpec>,
    pub fracture: Option<FractureSpec>,
    pub hertz: Option<HertzSpec>,
    pub statements: Vec<DslStatement>,
    pub loadcases: Vec<DslLoadcase>,
    pub scl_lines: Vec<SclSpec>,
    pub submodel: Option<SubmodelSpec>,
    pub params: Vec<DslParam>,
    pub source_dsl: Option<String>,
    pub solve: SolveSpec,
}

/// Unified output of running a DSL simulation specification.
#[derive(Debug, Clone)]
pub enum SimulationOutcome {
    Static(StaticResult),
    LoadcaseEnvelope(Box<LoadcaseEnvelopeResult>),
    NonlinearStatic(Box<NonlinearStaticResult>),
    Plastic(Box<PlasticResult>),
    Creep(Box<CreepResult>),
    Thermal(ThermalResult),
    ThermoElastic(ThermalResult, StaticResult),
    ThermalShock(Box<ThermalShockResult>),
    ElectroThermal(Box<ElectroThermalResult>),
    Piezo(Box<PiezoResult>),
    Modal(ModalResult),
    PrestressedModal(Box<PrestressedModalResult>),
    Campbell(Box<CampbellResult>),
    Acoustic(Box<AcousticResult>),
    PortStiffness(Box<PortStiffnessResult>),
    Darcy(Box<DarcyResult>),
    Poroelastic(Box<PoroelasticResult>),
    DiffusionStress(Box<DiffusionStressResult>),
    Contact(Box<ContactResult>),
    Harmonic(Box<HarmonicResult>),
    TransientDynamic(Box<TransientDynamicResult>),
    RandomVibration(Box<RandomVibResult>),
    ResponseSpectrum(Box<ResponseSpectrumResult>),
    TopOpt(Box<TopOptResult>),
    ParamOptimize(Box<ParamOptResult>),
}

pub struct ExecutedSimulation {
    pub spec: SimulationSpec,
    pub material: Material,
    pub mesh: VolumeMesh,
    pub holes: Vec<NamedHole>,
    pub outcome: SimulationOutcome,
    pub adaptive_history: Vec<AdaptiveStep>,
    pub scl_results: Vec<StressLinearizationResult>,
    pub submodel_result: Option<Box<SubmodelResult>>,
    pub laminate: Option<LaminateProperties>,
    pub laminate_audit: Option<LaminateAudit>,
    pub fracture_audit: Option<FractureResult>,
    pub hertz_contact: Option<HertzResult>,
}

/// Parse a compact Voigt `.vgt` simulation DSL script.
pub fn parse_dsl(input: &str) -> Result<SimulationSpec> {
    let mut name = "voigt_model".to_string();
    let mut geometry: Option<GeometrySpec> = None;
    let mut element_kind = ElementKind::Hex8;
    let mut cell_size_m = 0.0;
    let mut surface_snap = true;
    let mut material_id = "Al6061_T6".to_string();
    let mut electrical_conductivity_override: Option<f64> = None;
    let mut thermal_conductivity_xyz_override: Option<[f64; 3]> = None;
    let mut orientation_deg = [0.0; 3];
    let mut explicit_solve = false;
    let mut laminate: Option<LaminateSpec> = None;
    let mut material_regions = Vec::new();
    let mut adaptive: Option<AdaptiveConfig> = None;
    let mut fatigue: Option<FatigueSpec> = None;
    let mut fracture: Option<FractureSpec> = None;
    let mut hertz: Option<HertzSpec> = None;
    let mut statements = Vec::new();
    let mut loadcases: Vec<DslLoadcase> = Vec::new();
    let mut scl_lines: Vec<SclSpec> = Vec::new();
    let mut submodel: Option<SubmodelSpec> = None;
    let mut params: Vec<DslParam> = Vec::new();
    let mut active_loadcase: Option<(String, Vec<DslStatement>)> = None;
    let mut solve = SolveSpec::Static { target_fos: 2.0 };

    // Expand single-line `loadcase "name" { stmt1; stmt2 }` or multi-line blocks cleanly
    let mut expanded_lines: Vec<(usize, String)> = Vec::new();
    for (line_no, raw_line) in input.lines().enumerate() {
        let stripped = strip_comment(raw_line).trim();
        if stripped.is_empty() {
            continue;
        }
        if let Some(rest) = stripped.strip_prefix("loadcase") {
            let trimmed_rest = rest.trim();
            if let (Some(open), Some(close)) = (trimmed_rest.find('{'), trimmed_rest.rfind('}')) {
                if close > open {
                    let header = format!("loadcase {} {{", trimmed_rest[..open].trim());
                    expanded_lines.push((line_no, header));
                    for part in trimmed_rest[open + 1..close].split(';') {
                        let p = part.trim();
                        if !p.is_empty() {
                            expanded_lines.push((line_no, p.to_string()));
                        }
                    }
                    expanded_lines.push((line_no, "}".to_string()));
                    continue;
                }
            }
        }
        expanded_lines.push((line_no, stripped.to_string()));
    }

    for (line_no, raw_line_owned) in expanded_lines {
        let raw_line = raw_line_owned.as_str();
        if raw_line.is_empty() || raw_line == "{" {
            continue;
        }
        // Parse `param <name> = <val>[<unit>]` declarations before substitution
        if let Some(rest) = raw_line.strip_prefix("param") {
            if rest.starts_with(char::is_whitespace) {
                let p = parse_param_decl(rest.trim(), line_no + 1)?;
                if let Some(existing) = params.iter_mut().find(|x| x.name == p.name) {
                    *existing = p;
                } else {
                    params.push(p);
                }
                continue;
            }
        }
        // Keep `optimize(...)` lines un-substituted so variable names stay intact
        let is_opt_line = raw_line.starts_with("optimize(")
            || raw_line.starts_with("param_optimize(")
            || (raw_line.starts_with("solve:") && raw_line.contains("optimize("));
        let substituted = if params.is_empty() || is_opt_line {
            raw_line_owned
        } else {
            substitute_params(raw_line, &params)
        };
        let line = substituted.as_str();
        if line == "}" {
            if let Some((lc_name, lc_stmts)) = active_loadcase.take() {
                loadcases.push(DslLoadcase {
                    name: lc_name,
                    statements: lc_stmts,
                });
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("loadcase") {
            let after = rest.trim();
            if rest.starts_with(char::is_whitespace) || after.starts_with('"') {
                if active_loadcase.is_some() {
                    return Err(parse_err_line(line_no + 1, "nested loadcase blocks are not supported"));
                }
                let raw_name = after.trim_end_matches('{').trim();
                let lc_name = unquote(raw_name).unwrap_or_else(|| raw_name.to_string());
                if lc_name.is_empty() {
                    return Err(parse_err_line(line_no + 1, "loadcase block requires a name"));
                }
                active_loadcase = Some((lc_name, Vec::new()));
                continue;
            }
        }
        if let Some(rest) = line.strip_prefix("model") {
            let rest = rest.trim().trim_end_matches('{').trim();
            if let Some(quoted) = unquote(rest) {
                name = quoted;
            }
            continue;
        }

        // Key: value directives
        if let Some((key, val)) = split_key_colon(line) {
            let key = key.trim().to_ascii_lowercase();
            let val = val.trim().trim_end_matches(';').trim();
            match key.as_str() {
                "geometry" => {
                    geometry = Some(parse_geometry_expr(val, line_no + 1)?);
                }
                "mesh" => {
                    let (ek, sz, snap) = parse_mesh_expr(val, line_no + 1)?;
                    element_kind = ek;
                    cell_size_m = sz;
                    surface_snap = snap;
                }
                "material" => {
                    if let Some((mat_name, args_str)) = split_call(val) {
                        if mat_name.eq_ignore_ascii_case("laminate") {
                            let map = parse_named_args(args_str, line_no + 1)?;
                            let lam = parse_laminate_spec(&map, line_no + 1)?;
                            material_id = lam.base_material_id.clone();
                            laminate = Some(lam);
                        } else {
                            material_id = unquote(mat_name).unwrap_or_else(|| mat_name.to_string());
                            let map = parse_named_args(args_str, line_no + 1)?;
                            if let Some(ang) = map.get("angle").or_else(|| map.get("fiber_angle")) {
                                let deg = parse_value_with_unit(ang, line_no + 1)?;
                                orientation_deg = [0.0, 0.0, deg];
                            }
                            if let Some(ori) = map.get("orientation") {
                                let v = parse_vec3_expr(ori, line_no + 1)?;
                                orientation_deg = v.to_array();
                            }
                        }
                    } else {
                        material_id = unquote(val).unwrap_or_else(|| val.to_string());
                    }
                }
                "laminate" => {
                    let args_str = split_call(val).map(|(_, a)| a).unwrap_or(val);
                    let map = parse_named_args(args_str, line_no + 1)?;
                    let lam = parse_laminate_spec(&map, line_no + 1)?;
                    material_id = lam.base_material_id.clone();
                    laminate = Some(lam);
                }
                "orientation" => {
                    let v = parse_vec3_expr(val, line_no + 1)?;
                    orientation_deg = v.to_array();
                }
                "electrical_conductivity" | "sigma_e" | "conductivity" => {
                    electrical_conductivity_override =
                        Some(parse_value_with_unit(val, line_no + 1)?);
                }
                "thermal_conductivity" | "k_xyz" | "k_ortho" => {
                    let v = parse_vec3_expr(val, line_no + 1)?;
                    thermal_conductivity_xyz_override = Some(v.to_array());
                }
                "adaptive" => {
                    adaptive = Some(parse_adaptive_args(val, line_no + 1)?);
                }
                "fatigue" => {
                    fatigue = Some(parse_fatigue_args(val, line_no + 1)?);
                }
                "fracture" => {
                    let args_str = split_call(val).map(|(_, a)| a).unwrap_or(val);
                    let map = parse_named_args(args_str, line_no + 1)?;
                    fracture = Some(parse_fracture_spec(&map, line_no + 1)?);
                }
                "hertz" | "hertz_contact" => {
                    let args_str = split_call(val).map(|(_, a)| a).unwrap_or(val);
                    let map = parse_named_args(args_str, line_no + 1)?;
                    hertz = Some(parse_hertz_spec(&map, line_no + 1)?);
                }
                "gravity" => {
                    let v = parse_vec3_expr(val, line_no + 1)?;
                    let target = if let Some((_, ref mut lc_stmts)) = active_loadcase {
                        lc_stmts
                    } else {
                        &mut statements
                    };
                    target.push(DslStatement::Gravity(v));
                }
                "solve" => {
                    solve = parse_solve_expr(val, &params, line_no + 1)?;
                    explicit_solve = true;
                }
                _ => {
                    return Err(parse_err_val(line_no + 1, "unknown directive", &key));
                }
            }
            continue;
        }

        // Function-call statements: fix(...), load(...), pressure(...), temp(...), heat_power(...), convection(...), point_mass(...)
        let stmt_str = line.trim_end_matches(';').trim();
        if let Some((fn_name, args_str)) = split_call(stmt_str) {
            let args = parse_named_args(args_str, line_no + 1)?;
            match fn_name.to_ascii_lowercase().as_str() {
                "fix" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    if let Some(mode) = args.get("mode") {
                        let m = unquote(mode)
                            .unwrap_or_else(|| mode.clone())
                            .to_ascii_lowercase();
                        if m == "compression_only" || m == "unilateral" {
                            let pen = opt_arg_f64(&args, "penalty", line_no + 1)?
                                .unwrap_or(1.0e4);
                            statements.push(DslStatement::CompressionSupport {
                                anchor,
                                penalty_factor: pen,
                            });
                            continue;
                        }
                    }
                    let axes = if let Some(ax) = args.get("axes") {
                        let s = unquote(ax).unwrap_or_else(|| ax.clone()).to_ascii_lowercase();
                        [s.contains('x'), s.contains('y'), s.contains('z')]
                    } else {
                        [true, true, true]
                    };
                    statements.push(DslStatement::Fix { anchor, axes });
                }
                "disp" | "prescribed_disp" | "displacement" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let (mut axes, values) = if let Some(v_expr) = args
                        .get("value")
                        .or_else(|| args.get("disp"))
                        .or_else(|| args.get("u"))
                    {
                        parse_optional_vec3_expr(v_expr, line_no + 1)?
                    } else {
                        let mut m = [false; 3];
                        let mut v = [0.0; 3];
                        for (ax_idx, keys) in [
                            (0usize, ["dx", "x"]),
                            (1usize, ["dy", "y"]),
                            (2usize, ["dz", "z"]),
                        ] {
                            if let Some(raw) = args.get(keys[0]).or_else(|| args.get(keys[1])) {
                                m[ax_idx] = true;
                                v[ax_idx] = parse_value_with_unit(raw, line_no + 1)?;
                            }
                        }
                        if !m.iter().any(|&b| b) {
                            return Err(parse_err_line(line_no + 1, "disp() requires value=[dx, dy, dz] or dx=/dy=/dz="));
                        }
                        (m, v)
                    };
                    if let Some(ax) = args.get("axes") {
                        let s = unquote(ax).unwrap_or_else(|| ax.clone()).to_ascii_lowercase();
                        axes = [
                            axes[0] && s.contains('x'),
                            axes[1] && s.contains('y'),
                            axes[2] && s.contains('z'),
                        ];
                    }
                    let target = if let Some((_, ref mut lc_stmts)) = active_loadcase {
                        lc_stmts
                    } else {
                        &mut statements
                    };
                    target.push(DslStatement::PrescribedDisp {
                        anchor,
                        axes,
                        values,
                    });
                }
                "support" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let mode = args
                        .get("mode")
                        .map(|s| unquote(s).unwrap_or_else(|| s.clone()).to_ascii_lowercase())
                        .unwrap_or_else(|| "compression_only".into());
                    match mode.as_str() {
                        "compression_only" | "unilateral" | "contact" => {
                            let pen = opt_arg_f64(&args, "penalty", line_no + 1)?
                                .unwrap_or(1.0e4);
                            statements.push(DslStatement::CompressionSupport {
                                anchor,
                                penalty_factor: pen,
                            });
                        }
                        "fixed" => {
                            statements.push(DslStatement::Fix {
                                anchor,
                                axes: [true, true, true],
                            });
                        }
                        other => {
                            return Err(parse_err_val(
                                line_no + 1,
                                "unknown support mode (expected compression_only or fixed)",
                                other,
                            ));
                        }
                    }
                }
                "foundation" | "spring" | "elastic_support" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let k_normal = req_arg_f64(&args, "k|kn|stiffness", line_no + 1, "foundation() requires k=... [N/m^3]")?;
                    let k_tangent = opt_arg_f64(&args, "kt|k_tangent|shear", line_no + 1)?
                        .unwrap_or(0.0);
                    statements.push(DslStatement::Foundation {
                        anchor,
                        k_normal,
                        k_tangent,
                    });
                }
                "load" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let target = if let Some((_, ref mut lc_stmts)) = active_loadcase {
                        lc_stmts
                    } else {
                        &mut statements
                    };
                    if let Some(f_expr) = args.get("force") {
                        let force = parse_vec3_expr(f_expr, line_no + 1)?;
                        target.push(DslStatement::ForceLoad { anchor, force });
                    } else if let Some(p_expr) = args.get("pressure") {
                        let p = parse_value_with_unit(p_expr, line_no + 1)?;
                        target.push(DslStatement::PressureLoad {
                            anchor,
                            pressure_pa: p,
                        });
                    } else {
                        return Err(parse_err_line(line_no + 1, "load() requires force=[...] or pressure=..."));
                    }
                }
                "bearing_load" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let f_expr = args.get("force").ok_or_else(|| {
                        parse_err_line(line_no + 1, "bearing_load() requires force=[fx, fy, fz]")
                    })?;
                    let force = parse_vec3_expr(f_expr, line_no + 1)?;
                    let target = if let Some((_, ref mut lc_stmts)) = active_loadcase {
                        lc_stmts
                    } else {
                        &mut statements
                    };
                    target.push(DslStatement::BearingLoad { anchor, force });
                }
                "bolt_preload" | "preload" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let preload_n = req_arg_f64(&args, "force|preload|value", line_no + 1, "bolt_preload() requires force=...")?;
                    let target = if let Some((_, ref mut lc_stmts)) = active_loadcase {
                        lc_stmts
                    } else {
                        &mut statements
                    };
                    target.push(DslStatement::BoltPreload { anchor, preload_n });
                }
                "adaptive" => {
                    adaptive = Some(parse_adaptive_args(args_str, line_no + 1)?);
                }
                "fatigue" => {
                    fatigue = Some(parse_fatigue_args(args_str, line_no + 1)?);
                }
                "scl" | "linearize" | "stress_linearize" => {
                    let scl_name = args
                        .get("name")
                        .map(|s| unquote(s).unwrap_or_else(|| s.clone()))
                        .unwrap_or_else(|| format!("scl_{}", scl_lines.len() + 1));
                    let p0_str = args.get("p0").or_else(|| args.get("start")).ok_or_else(|| {
                        parse_err_line(line_no + 1, "scl() requires p0=[x, y, z]")
                    })?;
                    let p1_str = args.get("p1").or_else(|| args.get("end")).ok_or_else(|| {
                        parse_err_line(line_no + 1, "scl() requires p1=[x, y, z]")
                    })?;
                    let p0 = parse_vec3_expr(p0_str, line_no + 1)?;
                    let p1 = parse_vec3_expr(p1_str, line_no + 1)?;
                    let num_samples = opt_arg_f64(&args, "samples|points", line_no + 1)?
                        .unwrap_or(21.0) as usize;
                    scl_lines.push(SclSpec {
                        name: scl_name,
                        p0,
                        p1,
                        num_samples: num_samples.max(5),
                    });
                }
                "submodel" => {
                    let b_str = args.get("box").or_else(|| args.get("bounds")).ok_or_else(|| {
                        parse_err_line(line_no + 1, "submodel() requires box=[x0,y0,z0, x1,y1,z1]")
                    })?;
                    let (b0, b1) = parse_box6_expr(b_str, line_no + 1)?;
                    let sz_m = opt_arg_f64(&args, "size|h", line_no + 1)?
                        .unwrap_or(0.0);
                    submodel = Some(SubmodelSpec {
                        min: b0.min_comp(b1),
                        max: b0.max_comp(b1),
                        cell_size_m: sz_m,
                    });
                }
                "laminate" => {
                    let lam = parse_laminate_spec(&args, line_no + 1)?;
                    material_id = lam.base_material_id.clone();
                    laminate = Some(lam);
                }
                "spectrum" | "response_spectrum" | "srs" => {
                    solve = parse_spectrum_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "psd" | "random_vibration" | "random_vib" => {
                    solve = parse_random_vib_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "fracture" | "lefm" => {
                    fracture = Some(parse_fracture_spec(&args, line_no + 1)?);
                }
                "hertz" | "hertz_contact" => {
                    hertz = Some(parse_hertz_spec(&args, line_no + 1)?);
                }
                "transient_structural" | "transient_dynamic" | "newmark" => {
                    solve = parse_transient_dynamic_spec(&args, line_no + 1)?;
                }
                "creep" | "norton_creep" => {
                    solve = parse_creep_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "hyperelastic" | "neo_hookean" | "mooney_rivlin" => {
                    solve = parse_hyperelastic_spec(
                        &args,
                        fn_name.eq_ignore_ascii_case("mooney_rivlin"),
                        line_no + 1,
                    )?;
                    explicit_solve = true;
                }
                "acoustic" | "helmholtz" | "cavity_modes" => {
                    solve = parse_acoustic_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "pressure_release" | "open_port" | "open_end" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    statements.push(DslStatement::PressureRelease { anchor });
                }
                "stiffness" | "compliance" | "superelement" | "port" => {
                    let port_anchor = get_anchor(&args, line_no + 1)?;
                    solve = SolveSpec::PortStiffness { port_anchor };
                    explicit_solve = true;
                }
                "darcy" | "seepage" | "porous" => {
                    solve = parse_darcy_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "poroelastic" | "biot" | "consolidation" => {
                    solve = parse_poroelastic_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "diffusion" | "fick" | "intercalation" | "diffusion_stress" => {
                    solve = parse_diffusion_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "contact" | "unilateral_contact" | "al_contact" => {
                    solve = parse_contact_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "contact_plane" | "rigid_plane" | "rigid_wall" | "stop_plane" => {
                    let point = match args.get("point").or_else(|| args.get("origin")).or_else(|| args.get("p0")) {
                        Some(s) => Some(parse_vec3_expr(s, line_no + 1)?),
                        None => None,
                    };
                    let normal = match args.get("normal").or_else(|| args.get("n")).or_else(|| args.get("dir")) {
                        Some(s) => Some(parse_vec3_expr(s, line_no + 1)?),
                        None => None,
                    };
                    let anchor = args
                        .get("face")
                        .or_else(|| args.get("anchor"))
                        .or_else(|| args.get("hole"))
                        .map(|s| s.trim_matches('"').trim_matches('\'').to_string());
                    if anchor.is_none() && (point.is_none() || normal.is_none()) {
                        return Err(parse_err_line(
                            line_no + 1,
                            "contact_plane() requires point=[x,y,z] and normal=[nx,ny,nz], or face=\"...\"",
                        ));
                    }
                    let gap_m = opt_arg_f64(&args, "gap|clearance|offset", line_no + 1)?.unwrap_or(0.0);
                    let name = args
                        .get("name")
                        .map(|s| s.trim_matches('"').trim_matches('\'').to_string())
                        .or_else(|| anchor.clone())
                        .unwrap_or_default();
                    statements.push(DslStatement::ContactPlane {
                        name,
                        point,
                        normal,
                        gap_m,
                        anchor,
                    });
                }
                "concentration" | "conc" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let value = req_arg_f64(
                        &args,
                        "value|c|val",
                        line_no + 1,
                        "concentration() requires value=...",
                    )?;
                    statements.push(DslStatement::FixedConcentration { anchor, value });
                }
                "species_flux" | "molar_flux" | "mass_flux" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let flux = req_arg_f64(
                        &args,
                        "flux|j|value",
                        line_no + 1,
                        "species_flux() requires flux=...",
                    )?;
                    statements.push(DslStatement::SpeciesFlux { anchor, flux });
                }
                "campbell" | "rotordynamics" | "critical_speed" => {
                    solve = parse_campbell_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "piezo" | "piezoelectric" => {
                    solve = parse_piezo_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "electrode" | "floating_electrode" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    statements.push(DslStatement::FloatingElectrode { anchor });
                }
                "optimize" | "param_optimize" | "size_optimize" => {
                    solve = SolveSpec::ParamOptimize(parse_optimize_spec(&args, &params, line_no + 1)?);
                    explicit_solve = true;
                }
                "fluid_pressure" | "pore_pressure" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let p_pa = req_arg_f64(&args, "pa|pressure|value|p", line_no + 1, "fluid_pressure() requires pa=... or value=...")?;
                    statements.push(DslStatement::FluidPressure {
                        anchor,
                        pressure_pa: p_pa,
                    });
                }
                "flow_rate" | "inflow" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let q_m3_s = if let Some(lpm) = opt_arg_f64(&args, "lpm", line_no + 1)? {
                        // If user wrote lpm=12 (bare number), convert L/min -> m^3/s; if lpm=12lpm unit already scaled!
                        let raw = args.get("lpm").map(|s| s.to_ascii_lowercase()).unwrap_or_default();
                        if raw.ends_with("lpm") || raw.ends_with("l/min") || raw.ends_with("m3/s") {
                            lpm
                        } else {
                            lpm / 60_000.0
                        }
                    } else {
                        opt_arg_f64(&args, "q|flow|value|m3_s", line_no + 1)?
                            .ok_or_else(|| {
                                parse_err_line(line_no + 1, "flow_rate() requires lpm=... or value=...")
                            })?
                    };
                    statements.push(DslStatement::FlowRate {
                        anchor,
                        flow_m3_s: q_m3_s,
                    });
                }
                "permeability_region" | "porous_region" => {
                    let box_str = args
                        .get("box")
                        .ok_or_else(|| parse_err_line(line_no + 1, "permeability_region() requires box=[...]"))?;
                    let (bmin, bmax) = parse_box6_expr(box_str, line_no + 1)?;
                    let perm = req_arg_f64(&args, "permeability|k|kappa", line_no + 1, "permeability_region() requires permeability=...")?;
                    statements.push(DslStatement::PermeabilityRegion {
                        min: bmin.min_comp(bmax),
                        max: bmin.max_comp(bmax),
                        permeability_m2: perm,
                    });
                }
                "joule_heating" | "electro_thermal" | "joule" => {
                    let ref_t = opt_arg_f64(&args, "ref_temp|t_ref", line_no + 1)?
                        .unwrap_or(25.0);
                    let fos = opt_arg_f64(&args, "safety_factor|target_fos", line_no + 1)?
                        .unwrap_or(2.0);
                    solve = SolveSpec::JouleHeating {
                        ref_temp_c: ref_t,
                        target_fos: fos,
                    };
                    explicit_solve = true;
                }
                "thermal_shock" | "quench" => {
                    solve = parse_thermal_shock_spec(&args, line_no + 1)?;
                    explicit_solve = true;
                }
                "voltage" | "potential" | "volt" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let volts = req_arg_f64(&args, "volts|v|value", line_no + 1, "voltage() requires volts=...")?;
                    statements.push(DslStatement::FixedVoltage { anchor, volts });
                }
                "current" | "amps" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let amps = req_arg_f64(&args, "amps|i|current|value", line_no + 1, "current() requires amps=...")?;
                    statements.push(DslStatement::CurrentIn { anchor, amps });
                }
                "region" | "material_region" => {
                    let box_str = args.get("box").ok_or_else(|| {
                        parse_err_line(line_no + 1, "material_region() requires box=[x0,y0,z0, x1,y1,z1]")
                    })?;
                    let (bmin, bmax) = parse_box6_expr(box_str, line_no + 1)?;
                    let mat_raw = args.get("material").ok_or_else(|| {
                        parse_err_line(line_no + 1, "material_region() requires material=...")
                    })?;
                    let mut r_ori = [0.0; 3];
                    let r_mat_id = if let Some((mn, margs)) = split_call(mat_raw) {
                        let mmap = parse_named_args(margs, line_no + 1)?;
                        if let Some(ang) = mmap.get("angle").or_else(|| mmap.get("fiber_angle")) {
                            r_ori = [0.0, 0.0, parse_value_with_unit(ang, line_no + 1)?];
                        }
                        if let Some(ori) = mmap.get("orientation") {
                            r_ori = parse_vec3_expr(ori, line_no + 1)?.to_array();
                        }
                        unquote(mn).unwrap_or_else(|| mn.to_string())
                    } else {
                        unquote(mat_raw).unwrap_or_else(|| mat_raw.to_string())
                    };
                    material_regions.push(MaterialRegionSpec {
                        min: bmin.min_comp(bmax),
                        max: bmin.max_comp(bmax),
                        material_id: r_mat_id,
                        orientation_deg: r_ori,
                    });
                }
                "spin" | "centrifugal" | "omega" => {
                    let omega_rad_s = if let Some(rpm_str) = args.get("rpm") {
                        let rpm = parse_value_with_unit(rpm_str, line_no + 1)?;
                        rpm * std::f64::consts::TAU / 60.0
                    } else if let Some(w_str) = args.get("omega").or_else(|| args.get("rad_s")) {
                        parse_value_with_unit(w_str, line_no + 1)?
                    } else {
                        return Err(parse_err_line(line_no + 1, "spin() requires rpm=... or omega=..."));
                    };
                    let axis = if let Some(ax_str) = args.get("axis") {
                        parse_vec3_expr(ax_str, line_no + 1)?
                    } else {
                        Vec3::new(0.0, 0.0, 1.0)
                    };
                    let origin = if let Some(orig_str) = args.get("origin").or_else(|| args.get("center")) {
                        parse_vec3_expr(orig_str, line_no + 1)?
                    } else {
                        Vec3::ZERO
                    };
                    let target = if let Some((_, ref mut lc_stmts)) = active_loadcase {
                        lc_stmts
                    } else {
                        &mut statements
                    };
                    target.push(DslStatement::Centrifugal {
                        omega_rad_s,
                        axis,
                        origin,
                    });
                }
                "hydrostatic" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let density = opt_arg_f64(&args, "density|fluid_density|rho", line_no + 1)?
                        .unwrap_or(1000.0);
                    let gravity = opt_arg_f64(&args, "gravity|g", line_no + 1)?
                        .unwrap_or(9.81);
                    let surface_level = req_arg_f64(
                        &args,
                        "surface|surface_level|level",
                        line_no + 1,
                        "hydrostatic() requires surface=... (fluid surface height)",
                    )?;
                    let up_axis = if let Some(ax_str) = args.get("axis").or_else(|| args.get("up")) {
                        parse_vec3_expr(ax_str, line_no + 1)?
                    } else {
                        Vec3::new(0.0, 1.0, 0.0)
                    };
                    let target = if let Some((_, ref mut lc_stmts)) = active_loadcase {
                        lc_stmts
                    } else {
                        &mut statements
                    };
                    target.push(DslStatement::HydrostaticLoad {
                        anchor,
                        fluid_density: density,
                        gravity,
                        surface_level,
                        up_axis,
                    });
                }
                "pressure" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let p = req_arg_f64(&args, "value|pressure", line_no + 1, "pressure() missing value")?;
                    let target = if let Some((_, ref mut lc_stmts)) = active_loadcase {
                        lc_stmts
                    } else {
                        &mut statements
                    };
                    target.push(DslStatement::PressureLoad {
                        anchor,
                        pressure_pa: p,
                    });
                }
                "temp" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let t = req_arg_f64(&args, "value|temp", line_no + 1, "temp() missing value")?;
                    statements.push(DslStatement::FixedTemp { anchor, temp_c: t });
                }
                "heat_power" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let power_w = req_arg_f64(&args, "power|value", line_no + 1, "heat_power() missing power")?;
                    statements.push(DslStatement::HeatPower { anchor, power_w });
                }
                "heat_flux" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let flux_w_m2 = req_arg_f64(&args, "flux|value", line_no + 1, "heat_flux() missing flux")?;
                    statements.push(DslStatement::HeatFlux { anchor, flux_w_m2 });
                }
                "convection" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let h_w_m2k = req_arg_f64(&args, "h", line_no + 1, "convection() missing h")?;
                    let ambient_c = req_arg_f64(&args, "ambient", line_no + 1, "convection() missing ambient")?;
                    statements.push(DslStatement::Convection {
                        anchor,
                        h_w_m2k,
                        ambient_c,
                    });
                }
                "radiation" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let emissivity = req_arg_f64(&args, "emissivity|eps|e", line_no + 1, "radiation() missing emissivity")?;
                    let ambient_c = req_arg_f64(&args, "t_amb|ambient|t_inf", line_no + 1, "radiation() missing t_amb / ambient")?;
                    statements.push(DslStatement::Radiation {
                        anchor,
                        emissivity,
                        ambient_c,
                    });
                }
                "point_mass" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let mass_kg = req_arg_f64(&args, "mass|value", line_no + 1, "point_mass() missing mass")?;
                    statements.push(DslStatement::PointMass { anchor, mass_kg });
                }
                other => {
                    return Err(parse_err_val(line_no + 1, "unknown DSL statement", other));
                }
            }
            continue;
        }

        return Err(parse_err_val(line_no + 1, "could not parse", line));
    }

    let geometry = geometry.ok_or_else(|| {
        VoigtError::parse("DSL model is missing required 'geometry:' directive")
    })?;

    let has_floating_electrode = statements
        .iter()
        .any(|s| matches!(s, DslStatement::FloatingElectrode { .. }));
    let mat_is_piezo = lookup_material(&material_id)
        .map(|m| m.piezo.is_some())
        .unwrap_or(false);
    if !explicit_solve && (has_floating_electrode || mat_is_piezo) {
        solve = SolveSpec::Piezo {
            poling: PolingAxis::Z,
            d33_override: None,
            d31_override: None,
            d15_override: None,
            eps_r_override: None,
            target_fos: 2.0,
        };
    } else if !explicit_solve
        && statements.iter().any(|s| {
            matches!(
                s,
                DslStatement::FixedVoltage { .. } | DslStatement::CurrentIn { .. }
            )
        })
    {
        solve = SolveSpec::JouleHeating {
            ref_temp_c: 25.0,
            target_fos: 2.0,
        };
    } else if !explicit_solve {
        if let Ok(mat_chk) = lookup_material(&material_id) {
            if mat_chk.is_hyperelastic_elastomer() {
                solve = SolveSpec::NonlinearStatic {
                    steps: 10,
                    target_fos: 2.0,
                    constitutive: ConstitutiveModel::NeoHookean {
                        mu_override: None,
                        lambda_override: None,
                    },
                };
            }
        }
    }

    let source_dsl = if matches!(solve, SolveSpec::ParamOptimize(_)) {
        Some(input.to_string())
    } else {
        None
    };

    Ok(SimulationSpec {
        name,
        geometry,
        element_kind,
        cell_size_m,
        surface_snap,
        material_id,
        electrical_conductivity_override,
        thermal_conductivity_xyz_override,
        orientation_deg,
        laminate,
        material_regions,
        adaptive,
        fatigue,
        fracture,
        hertz,
        statements,
        loadcases,
        scl_lines,
        submodel,
        params,
        source_dsl,
        solve,
    })
}

/// Cached geometry source so adaptive mesh refinement avoids re-reading STL/OBJ/STEP files.
enum LoadedGeometry {
    Part(ParametricPart, bool),
    Tri(TriMesh, Vec<NamedHole>),
}

impl LoadedGeometry {
    fn bbox(&self) -> BBox {
        match self {
            LoadedGeometry::Part(p, _) => p.bbox,
            LoadedGeometry::Tri(t, _) => t.bbox(),
        }
    }

    fn holes(&self) -> Vec<NamedHole> {
        match self {
            LoadedGeometry::Part(p, _) => p.holes.clone(),
            LoadedGeometry::Tri(_, h) => h.clone(),
        }
    }

    fn build_mesh(&self, cfg: &MesherConfig) -> Result<VolumeMesh> {
        match self {
            LoadedGeometry::Part(part, is_box) => {
                let mut c = cfg.clone();
                if *is_box {
                    c.surface_snap = false;
                    c.smooth_iters = 0;
                }
                mesh_parametric_part(part, &c)
            }
            LoadedGeometry::Tri(tri, _) => mesh_trimesh(tri, cfg),
        }
    }

    fn build_submesh(&self, sub_min: Vec3, sub_max: Vec3, cfg: &MesherConfig) -> Result<VolumeMesh> {
        let bb = self.bbox();
        let bmin = bb.min.max_comp(sub_min);
        let bmax = bb.max.min_comp(sub_max);
        if bmax.x <= bmin.x + 1e-9 || bmax.y <= bmin.y + 1e-9 || bmax.z <= bmin.z + 1e-9 {
            return Err(VoigtError::inv("Submodel box does not intersect global geometry"));
        }
        let h = if cfg.cell_size > 0.0 {
            cfg.cell_size
        } else {
            ((bmax - bmin).norm() / 16.0).max(1e-4)
        };
        match self {
            LoadedGeometry::Part(_, true) => {
                let sz = bmax - bmin;
                let nx = ((sz.x / h).round() as usize).max(1);
                let ny = ((sz.y / h).round() as usize).max(1);
                let nz = ((sz.z / h).round() as usize).max(1);
                Ok(match cfg.element_kind {
                    ElementKind::Hex8 => VolumeMesh::structured_hex8_box(bmin, bmax, nx, ny, nz),
                    ElementKind::Tet4 => VolumeMesh::structured_tet4_box(bmin, bmax, nx, ny, nz),
                    ElementKind::Tet10 => VolumeMesh::structured_tet10_box(bmin, bmax, nx, ny, nz),
                })
            }
            LoadedGeometry::Part(part, false) => {
                let sub_part = ParametricPart {
                    name: format!("{}_submodel", part.name),
                    sdf: SdfNode::Intersect(
                        Box::new(part.sdf.clone()),
                        Box::new(SdfNode::Box {
                            min: bmin,
                            max: bmax,
                        }),
                    ),
                    bbox: BBox {
                        min: bmin,
                        max: bmax,
                    },
                    holes: part.holes.clone(),
                };
                let mut c = cfg.clone();
                c.cell_size = h;
                mesh_parametric_part(&sub_part, &c)
            }
            LoadedGeometry::Tri(tri, _) => {
                let mut c = cfg.clone();
                c.cell_size = h;
                mesh_trimesh_clipped(tri, bmin, bmax, &c)
            }
        }
    }
}

/// Execute a parsed DSL `SimulationSpec` end-to-end: build/load geometry -> mesh (with optional
/// ZZ-driven closed-loop adaptive refinement) -> resolve semantic anchors -> solve!
pub fn execute_spec(spec: SimulationSpec, base_dir: Option<&Path>) -> Result<ExecutedSimulation> {
    if let SolveSpec::ParamOptimize(ref opt_cfg) = spec.solve {
        return execute_param_optimize(spec.clone(), opt_cfg.clone(), base_dir);
    }
    execute_spec_single(spec, base_dir)
}

#[inline(never)]
fn execute_spec_single(
    spec: SimulationSpec,
    base_dir: Option<&Path>,
) -> Result<ExecutedSimulation> {
    let laminate_props = if let Some(ref lam_spec) = spec.laminate {
        Some(homogenize_laminate(lam_spec)?)
    } else {
        None
    };
    let mut material = if let Some(ref lam) = laminate_props {
        lam.homogenized_material
            .clone()
            .with_orientation_deg(spec.orientation_deg)
    } else {
        lookup_material(&spec.material_id)?.with_orientation_deg(spec.orientation_deg)
    };
    if let Some(sig_e) = spec.electrical_conductivity_override {
        material.electrical_conductivity = sig_e;
    }
    if let Some(kxyz) = spec.thermal_conductivity_xyz_override {
        material = material.with_thermal_conductivity_xyz(kxyz);
    }
    if let SolveSpec::ThermalShock {
        k_xyz_override: Some(kxyz),
        ..
    } = spec.solve
    {
        material = material.with_thermal_conductivity_xyz(kxyz);
    }
    if let SolveSpec::Piezo {
        d33_override,
        d31_override,
        d15_override,
        eps_r_override,
        ..
    } = spec.solve
    {
        if d33_override.is_some()
            || d31_override.is_some()
            || d15_override.is_some()
            || eps_r_override.is_some()
        {
            let mut pz = material.piezo.unwrap_or(PiezoelectricProps {
                d31: -274.0e-12,
                d33: 593.0e-12,
                d15: 741.0e-12,
                eps_r_11_t: 3130.0,
                eps_r_33_t: 3400.0,
                depoling_field_v_m: 0.8e6,
            });
            if let Some(v) = d33_override {
                pz.d33 = v;
            }
            if let Some(v) = d31_override {
                pz.d31 = v;
            }
            if let Some(v) = d15_override {
                pz.d15 = v;
            }
            if let Some(v) = eps_r_override {
                pz.eps_r_11_t = v;
                pz.eps_r_33_t = v;
            }
            material = material.with_piezo(pz);
        }
    }

    let loaded = match &spec.geometry {
        GeometrySpec::BuiltinPart(name) => LoadedGeometry::Part(builtin_part(name)?, false),
        GeometrySpec::Box { size } => LoadedGeometry::Part(
            ParametricPart {
                name: spec.name.clone(),
                sdf: SdfNode::Box {
                    min: Vec3::ZERO,
                    max: *size,
                },
                bbox: BBox {
                    min: Vec3::ZERO,
                    max: *size,
                },
                holes: Vec::new(),
            },
            true,
        ),
        GeometrySpec::StlFile(path_str) => LoadedGeometry::Tri(
            TriMesh::from_stl_file(&resolve_path(path_str, base_dir))?,
            Vec::new(),
        ),
        GeometrySpec::ObjFile(path_str) => LoadedGeometry::Tri(
            TriMesh::from_obj_file(&resolve_path(path_str, base_dir))?,
            Vec::new(),
        ),
        GeometrySpec::StepFile(path_str) => {
            let imp = import_step_file(&resolve_path(path_str, base_dir))?;
            LoadedGeometry::Tri(imp.trimesh, imp.holes)
        }
        GeometrySpec::BaryScene(path_str) => {
            let txt = std::fs::read_to_string(resolve_path(path_str, base_dir))?;
            LoadedGeometry::Tri(TriMesh::from_bary_scene_json(&txt)?, Vec::new())
        }
    };

    let holes = loaded.holes();
    let bb = loaded.bbox();
    let max_iters = spec.adaptive.map(|a| a.max_iters.max(1)).unwrap_or(1);
    let mut cell_size = if spec.cell_size_m > 0.0 {
        spec.cell_size_m
    } else if spec.adaptive.is_some() {
        (bb.diagonal() / 22.0).max(1e-4)
    } else {
        0.0
    };
    let bb_sz = bb.size();
    let bb_vol = (bb_sz.x * bb_sz.y * bb_sz.z).max(1e-12);
    let min_safe_h = (bb_vol / 100_000.0).cbrt().max(bb.diagonal() * 0.005);

    let mut adaptive_history = Vec::new();
    let mut final_mesh = None;
    let mut final_outcome = None;

    for iter in 1..=max_iters {
        let mesh_cfg = MesherConfig {
            element_kind: spec.element_kind,
            cell_size,
            surface_snap: spec.surface_snap,
            smooth_iters: if spec.surface_snap { 6 } else { 0 },
            ..Default::default()
        };
        let mut mesh = loaded.build_mesh(&mesh_cfg)?;
        for reg in &spec.material_regions {
            let reg_mat = lookup_material(&reg.material_id)?.with_orientation_deg(reg.orientation_deg);
            mesh.assign_material_box(reg.min, reg.max, &material, reg_mat);
        }
        let outcome = run_solve_on_mesh(&spec, &material, &mesh, &holes)?;

        if let Some(amr) = spec.adaptive {
            let metrics = primary_static_result(&outcome)
                .map(|r| (r.zz_error_pct, r.max_von_mises * 1e-6, r.max_displacement * 1e3));
            if let Some((eta, vm_mpa, disp_mm)) = metrics {
                adaptive_history.push(AdaptiveStep {
                    iteration: iter,
                    cell_size_mm: cell_size * 1e3,
                    elements: mesh.num_elements(),
                    nodes: mesh.num_nodes(),
                    dofs: mesh.num_nodes() * 3,
                    max_von_mises_mpa: vm_mpa,
                    max_displacement_mm: disp_mm,
                    zz_error_pct: eta,
                });
                let converged = eta <= amr.target_error_pct || iter == max_iters;
                final_mesh = Some(mesh);
                final_outcome = Some(outcome);
                if converged {
                    break;
                }
                let p_order = match spec.element_kind {
                    ElementKind::Tet10 => 2.0,
                    _ => 1.0,
                };
                let ratio = (amr.target_error_pct / eta.max(1e-6)).powf(1.0 / p_order);
                let next_h = (cell_size * ratio.clamp(0.45, 0.85)).max(min_safe_h);
                if (cell_size - next_h).abs() < 1e-9 {
                    break;
                }
                cell_size = next_h;
                continue;
            }
        }

        final_mesh = Some(mesh);
        final_outcome = Some(outcome);
        break;
    }

    let final_mesh = final_mesh
        .ok_or_else(|| VoigtError::inv("No simulation iteration produced a mesh"))?;
    let final_outcome = final_outcome.ok_or_else(|| {
        VoigtError::inv("No simulation iteration produced an outcome")
    })?;

    // Evaluate any ASME VIII-2 Stress Classification Lines (SCL) on the converged stress field
    let mut scl_results = Vec::with_capacity(spec.scl_lines.len());
    if !spec.scl_lines.is_empty() {
        let scl_src: Option<(&VolumeMesh, &[crate::math::StressTensor])> = match &final_outcome {
            SimulationOutcome::TopOpt(tp) => {
                Some((&tp.optimized_mesh, &tp.optimized_static.nodal_stresses))
            }
            _ => primary_static_result(&final_outcome)
                .map(|r| (&final_mesh, r.nodal_stresses.as_slice())),
        };
        if let Some((scl_mesh, stresses)) = scl_src {
            for scl in &spec.scl_lines {
                scl_results.push(linearize_stress_line(scl_mesh, &material, stresses, scl)?);
            }
        }
    }

    // Run 3D FEA cut-boundary submodel if requested in DSL
    let submodel_result = if let Some(ref sm_spec) = spec.submodel {
        let global_static_opt: Option<&StaticResult> = match &final_outcome {
            SimulationOutcome::Static(r) => Some(r),
            SimulationOutcome::LoadcaseEnvelope(env) => {
                env.cases.get(env.governing_loadcase_idx).map(|c| &c.result)
            }
            SimulationOutcome::ThermoElastic(_, st) => Some(st),
        SimulationOutcome::ThermalShock(ts) => Some(&ts.peak_static),
            _ => None,
        };
        if let Some(global_res) = global_static_opt {
            let sub_h = if sm_spec.cell_size_m > 0.0 {
                sm_spec.cell_size_m
            } else if cell_size > 0.0 {
                (cell_size * 0.5).max(min_safe_h * 0.5)
            } else {
                (bb.diagonal() / 40.0).max(1e-4)
            };
            let sub_cfg = MesherConfig {
                element_kind: spec.element_kind,
                cell_size: sub_h,
                surface_snap: spec.surface_snap,
                smooth_iters: if spec.surface_snap { 4 } else { 0 },
                ..Default::default()
            };
            let mut sub_mesh = loaded.build_submesh(sm_spec.min, sm_spec.max, &sub_cfg)?;
            for reg in &spec.material_regions {
                let reg_mat =
                    lookup_material(&reg.material_id)?.with_orientation_deg(reg.orientation_deg);
                sub_mesh.assign_material_box(reg.min, reg.max, &material, reg_mat);
            }
            let cut_faces =
                detect_submodel_cut_faces(&final_mesh, &sub_mesh, sm_spec.min, sm_spec.max);
            // Carry body forces and any global Dirichlet BCs that touch the submodel exterior
            let mut local_loads = Vec::new();
            let mut extra_constraints = Vec::new();
            let s_bb = sub_mesh.bbox();
            let g_bb = final_mesh.bbox();
            let tol = (g_bb.diagonal() * 0.01).max(1e-4);
            for stmt in &spec.statements {
                match stmt {
                    DslStatement::Gravity(g) => local_loads.push(StructuralLoad::Gravity(*g)),
                    DslStatement::Centrifugal {
                        omega_rad_s,
                        axis,
                        origin,
                    } => local_loads.push(StructuralLoad::Centrifugal {
                        omega_rad_s: *omega_rad_s,
                        axis: *axis,
                        origin: *origin,
                    }),
                    DslStatement::Fix { anchor, axes } => {
                        let an = anchor.trim().to_ascii_lowercase();
                        let touches = (an == "left" && (s_bb.min.x - g_bb.min.x).abs() <= tol)
                            || (an == "right" && (s_bb.max.x - g_bb.max.x).abs() <= tol)
                            || (an == "bottom" && (s_bb.min.y - g_bb.min.y).abs() <= tol)
                            || (an == "top" && (s_bb.max.y - g_bb.max.y).abs() <= tol)
                            || (an == "back" && (s_bb.min.z - g_bb.min.z).abs() <= tol)
                            || (an == "front" && (s_bb.max.z - g_bb.max.z).abs() <= tol);
                        if touches {
                            if let Ok(nodes) = resolve_anchor_nodes(&sub_mesh, &holes, anchor) {
                                for n in nodes {
                                    extra_constraints.push(NodeConstraint {
                                        node: n,
                                        mask: *axes,
                                        values: [0.0, 0.0, 0.0],
                                    });
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            let sm_res = solve_submodel(
                &final_mesh,
                global_res,
                sub_mesh,
                material.clone(),
                &cut_faces,
                local_loads,
                extra_constraints,
            )?;
            Some(Box::new(sm_res))
        } else {
            None
        }
    } else {
        None
    };

    // Evaluate Classical Laminate Theory (CLT) ply-by-ply First-Ply Failure audit if laminate is active
    let laminate_audit = laminate_props.as_ref().and_then(|lam| {
        primary_static_result(&final_outcome)
            .map(|r| evaluate_laminate_fpf_on_stresses(lam, &r.nodal_stresses))
    });

    // Evaluate Linear Elastic Fracture Mechanics (LEFM) K_I & Paris-Erdogan crack growth if requested
    let fracture_audit = spec.fracture.as_ref().and_then(|f_spec| {
        let peak_p1 = match &final_outcome {
            SimulationOutcome::ResponseSpectrum(rs) => Some(rs.max_von_mises_pa),
            _ => primary_static_result(&final_outcome).map(|r| r.max_principal_stress.max(0.0)),
        };
        peak_p1.map(|s1| evaluate_fracture(&material, s1, f_spec))
    });

    // Evaluate Hertzian elastic contact & subsurface shear spalling audit if requested
    let hertz_contact = if let Some(ref h_spec) = spec.hertz {
        let mat2 = if let Some(ref m2_id) = h_spec.mat2_id {
            lookup_material(m2_id)?
        } else {
            material.clone()
        };
        let reactions_opt =
            primary_static_result(&final_outcome).map(|r| r.anchor_reactions.as_slice());
        let (fallback_force, src) = if h_spec.force_n.is_some() {
            (None, "explicit".to_string())
        } else if let Some(rx) = reactions_opt {
            let picked = if let Some(ref anchor_name) = h_spec.anchor {
                rx.iter()
                    .find(|r| r.anchor.eq_ignore_ascii_case(anchor_name))
                    .or_else(|| {
                        rx.iter()
                            .find(|r| {
                                r.anchor
                                    .to_ascii_lowercase()
                                    .contains(&anchor_name.to_ascii_lowercase())
                            })
                    })
            } else {
                rx.iter().max_by(|a, b| {
                    a.force_n
                        .norm()
                        .partial_cmp(&b.force_n.norm())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            };
            if let Some(r) = picked {
                (Some(r.force_n.norm()), format!("reaction:{}", r.anchor))
            } else {
                (None, "none".to_string())
            }
        } else {
            (None, "none".to_string())
        };
        Some(evaluate_hertz(&material, &mat2, h_spec, fallback_force, &src)?)
    } else {
        None
    };

    Ok(ExecutedSimulation {
        spec,
        material,
        mesh: final_mesh,
        holes,
        outcome: final_outcome,
        adaptive_history,
        scl_results,
        submodel_result,
        laminate: laminate_props,
        laminate_audit,
        fracture_audit,
        hertz_contact,
    })
}

/// Extract the primary structural `StaticResult` (if any) from a `SimulationOutcome`.
#[inline(never)]
pub fn primary_static_result(outcome: &SimulationOutcome) -> Option<&StaticResult> {
    match outcome {
        SimulationOutcome::Static(r) => Some(r),
        SimulationOutcome::LoadcaseEnvelope(env) => {
            env.cases.get(env.governing_loadcase_idx).map(|c| &c.result)
        }
        SimulationOutcome::NonlinearStatic(nl) => Some(&nl.static_result),
        SimulationOutcome::Plastic(pl) => Some(&pl.static_result),
        SimulationOutcome::Creep(cr) => Some(&cr.static_result),
        SimulationOutcome::ThermoElastic(_, st) => Some(st),
        SimulationOutcome::ThermalShock(ts) => Some(&ts.peak_static),
        SimulationOutcome::ElectroThermal(et) => et.static_result.as_ref(),
        SimulationOutcome::Piezo(pz) => Some(&pz.static_result),
        SimulationOutcome::Poroelastic(pe) => Some(&pe.static_result),
        SimulationOutcome::DiffusionStress(ds) => Some(&ds.peak_static),
        SimulationOutcome::Contact(ct) => Some(&ct.static_result),
        SimulationOutcome::PrestressedModal(pm) => Some(&pm.preload_static),
        SimulationOutcome::TopOpt(tp) => Some(&tp.optimized_static),
        SimulationOutcome::ParamOptimize(po) => Some(&po.optimized_static),
        _ => None,
    }
}

#[inline(never)]
fn resolve_structural_load_stmt(
    stmt: &DslStatement,
    mesh: &VolumeMesh,
    holes: &[NamedHole],
    loads: &mut Vec<StructuralLoad>,
) -> Result<bool> {
    match stmt {
        DslStatement::ForceLoad { anchor, force } => {
            let faces = resolve_anchor_faces(mesh, holes, anchor)?;
            if !faces.is_empty() {
                loads.push(StructuralLoad::TotalFaceForce {
                    face_indices: faces,
                    total_force: *force,
                });
            } else {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                let per = *force * (1.0 / nodes.len().max(1) as f64);
                for node in nodes {
                    loads.push(StructuralLoad::PointForce { node, force: per });
                }
            }
            Ok(true)
        }
        DslStatement::BearingLoad { anchor, force } => {
            loads.push(StructuralLoad::BearingLoad {
                face_indices: resolve_anchor_faces(mesh, holes, anchor)?,
                total_force: *force,
            });
            Ok(true)
        }
        DslStatement::BoltPreload { anchor, preload_n } => {
            loads.push(StructuralLoad::BoltPreload {
                face_indices: resolve_anchor_faces(mesh, holes, anchor)?,
                preload_n: *preload_n,
            });
            Ok(true)
        }
        DslStatement::PressureLoad {
            anchor,
            pressure_pa,
        } => {
            loads.push(StructuralLoad::SurfacePressure {
                face_indices: resolve_anchor_faces(mesh, holes, anchor)?,
                pressure: *pressure_pa,
            });
            Ok(true)
        }
        DslStatement::HydrostaticLoad {
            anchor,
            fluid_density,
            gravity,
            surface_level,
            up_axis,
        } => {
            loads.push(StructuralLoad::Hydrostatic {
                face_indices: resolve_anchor_faces(mesh, holes, anchor)?,
                fluid_density: *fluid_density,
                gravity: *gravity,
                surface_level: *surface_level,
                up_axis: *up_axis,
            });
            Ok(true)
        }
        DslStatement::Gravity(g) => {
            loads.push(StructuralLoad::Gravity(*g));
            Ok(true)
        }
        DslStatement::Centrifugal {
            omega_rad_s,
            axis,
            origin,
        } => {
            loads.push(StructuralLoad::Centrifugal {
                omega_rad_s: *omega_rad_s,
                axis: *axis,
                origin: *origin,
            });
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn run_solve_on_mesh(
    spec: &SimulationSpec,
    material: &Material,
    mesh: &VolumeMesh,
    holes: &[NamedHole],
) -> Result<SimulationOutcome> {
    // Resolve structural constraints, named reaction groups, unilateral supports, loads, thermal BCs, and point masses
    let mut constraints = Vec::new();
    let mut reaction_groups = Vec::new();
    let mut compression_supports = Vec::new();
    let mut foundations = Vec::new();
    let mut struct_loads = Vec::new();
    let mut thermal_bcs = Vec::new();
    let mut electrical_bcs = Vec::new();
    let mut piezo_bcs = Vec::new();
    let mut pressure_release_nodes = Vec::new();
    let mut darcy_bcs = Vec::new();
    let mut diffusion_bcs = Vec::new();
    let mut contact_planes = Vec::new();
    let mut perm_regions: Vec<(Vec3, Vec3, f64)> = Vec::new();
    let mut point_masses = Vec::new();

    for stmt in &spec.statements {
        match stmt {
            DslStatement::Fix { anchor, axes } => {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                reaction_groups.push(ReactionGroup {
                    name: anchor.clone(),
                    nodes: nodes.clone(),
                });
                for n in nodes {
                    constraints.push(NodeConstraint {
                        node: n,
                        mask: *axes,
                        values: [0.0, 0.0, 0.0],
                    });
                }
            }
            DslStatement::PrescribedDisp {
                anchor,
                axes,
                values,
            } => {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                reaction_groups.push(ReactionGroup {
                    name: anchor.clone(),
                    nodes: nodes.clone(),
                });
                for n in nodes {
                    constraints.push(NodeConstraint {
                        node: n,
                        mask: *axes,
                        values: *values,
                    });
                }
            }
            DslStatement::CompressionSupport {
                anchor,
                penalty_factor,
            } => {
                let faces = resolve_anchor_faces(mesh, holes, anchor)?;
                compression_supports.push(CompressionSupport {
                    face_indices: faces,
                    penalty_factor: *penalty_factor,
                });
            }
            DslStatement::Foundation {
                anchor,
                k_normal,
                k_tangent,
            } => {
                let faces = resolve_anchor_faces(mesh, holes, anchor)?;
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                reaction_groups.push(ReactionGroup {
                    name: format!("foundation:{anchor}"),
                    nodes,
                });
                foundations.push(ElasticFoundation::new(faces, *k_normal, *k_tangent));
            }
            DslStatement::ForceLoad { .. }
            | DslStatement::BearingLoad { .. }
            | DslStatement::BoltPreload { .. }
            | DslStatement::PressureLoad { .. }
            | DslStatement::HydrostaticLoad { .. }
            | DslStatement::Gravity(_)
            | DslStatement::Centrifugal { .. } => {
                resolve_structural_load_stmt(stmt, mesh, holes, &mut struct_loads)?;
            }
            DslStatement::FixedTemp { anchor, temp_c } => {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                thermal_bcs.push(ThermalBC::FixedTemp {
                    nodes,
                    temp_c: *temp_c,
                });
            }
            DslStatement::HeatPower { anchor, power_w } => {
                let faces = resolve_anchor_faces(mesh, holes, anchor)?;
                thermal_bcs.push(ThermalBC::TotalPower {
                    face_indices: faces,
                    power_w: *power_w,
                });
            }
            DslStatement::HeatFlux { anchor, flux_w_m2 } => {
                let faces = resolve_anchor_faces(mesh, holes, anchor)?;
                thermal_bcs.push(ThermalBC::HeatFlux {
                    face_indices: faces,
                    flux_w_m2: *flux_w_m2,
                });
            }
            DslStatement::Convection {
                anchor,
                h_w_m2k,
                ambient_c,
            } => {
                let faces = resolve_anchor_faces(mesh, holes, anchor)?;
                thermal_bcs.push(ThermalBC::Convection {
                    face_indices: faces,
                    h_w_m2k: *h_w_m2k,
                    ambient_c: *ambient_c,
                });
            }
            DslStatement::Radiation {
                anchor,
                emissivity,
                ambient_c,
            } => {
                let faces = resolve_anchor_faces(mesh, holes, anchor)?;
                thermal_bcs.push(ThermalBC::Radiation {
                    face_indices: faces,
                    emissivity: *emissivity,
                    ambient_c: *ambient_c,
                });
            }
            DslStatement::FixedVoltage { anchor, volts } => {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                piezo_bcs.push(PiezoElectricalBC::FixedVoltage {
                    name: anchor.clone(),
                    nodes: nodes.clone(),
                    volts: *volts,
                });
                electrical_bcs.push(ElectricalBC::FixedVoltage {
                    nodes,
                    volts: *volts,
                });
            }
            DslStatement::FloatingElectrode { anchor } => {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                piezo_bcs.push(PiezoElectricalBC::FloatingElectrode {
                    name: anchor.clone(),
                    nodes,
                });
            }
            DslStatement::CurrentIn { anchor, amps } => {
                let faces = resolve_anchor_faces(mesh, holes, anchor)?;
                electrical_bcs.push(ElectricalBC::CurrentIn {
                    face_indices: faces,
                    amps: *amps,
                });
            }
            DslStatement::PointMass { anchor, mass_kg } => {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                let per = *mass_kg / nodes.len().max(1) as f64;
                for node in nodes {
                    point_masses.push(PointMass { node, mass_kg: per });
                }
            }
            DslStatement::PressureRelease { anchor } => {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                pressure_release_nodes.extend(nodes);
            }
            DslStatement::FluidPressure {
                anchor,
                pressure_pa,
            } => {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                darcy_bcs.push(DarcyBC::FixedPressure {
                    nodes,
                    pressure_pa: *pressure_pa,
                });
            }
            DslStatement::FlowRate { anchor, flow_m3_s } => {
                let faces = resolve_anchor_faces(mesh, holes, anchor)?;
                darcy_bcs.push(DarcyBC::FlowRateIn {
                    face_indices: faces,
                    flow_m3_s: *flow_m3_s,
                });
            }
            DslStatement::PermeabilityRegion {
                min,
                max,
                permeability_m2,
            } => {
                perm_regions.push((*min, *max, *permeability_m2));
            }
            DslStatement::FixedConcentration { anchor, value } => {
                let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                diffusion_bcs.push(DiffusionBC::FixedConcentration {
                    nodes,
                    value: *value,
                });
            }
            DslStatement::SpeciesFlux { anchor, flux } => {
                let faces = resolve_anchor_faces(mesh, holes, anchor)?;
                diffusion_bcs.push(DiffusionBC::SpeciesFlux {
                    face_indices: faces,
                    flux: *flux,
                });
            }
            DslStatement::ContactPlane {
                name,
                point,
                normal,
                gap_m,
                anchor,
            } => {
                let cand_faces = match anchor {
                    Some(anc) => resolve_anchor_faces(mesh, holes, anc)?,
                    None => Vec::new(),
                };
                let plane = match (point, normal) {
                    (Some(p), Some(n)) => ContactPlane::new(*p, *n)
                        .with_gap(*gap_m)
                        .with_faces(cand_faces)
                        .with_name(name.clone()),
                    _ => ContactPlane::from_surface_faces(mesh, &cand_faces, *gap_m, name.clone())?,
                };
                contact_planes.push(plane);
            }
        }
    }

    let outcome = match &spec.solve {
        SolveSpec::Static { .. } => {
            let mut prob = StaticProblem::new(material.clone());
            prob.constraints = constraints;
            prob.reaction_groups = reaction_groups;
            prob.compression_supports = compression_supports;
            prob.foundations = foundations;
            prob.loads = struct_loads;
            if spec.loadcases.is_empty() {
                SimulationOutcome::Static(solve_static(mesh, &prob)?)
            } else {
                let mut lc_specs = Vec::with_capacity(spec.loadcases.len());
                for lc in &spec.loadcases {
                    let mut lc_loads = Vec::new();
                    let mut lc_disps = Vec::new();
                    for stmt in &lc.statements {
                        if let DslStatement::PrescribedDisp {
                            anchor,
                            axes,
                            values,
                        } = stmt
                        {
                            let nodes = resolve_anchor_nodes(mesh, holes, anchor)?;
                            for n in nodes {
                                lc_disps.push(NodeConstraint {
                                    node: n,
                                    mask: *axes,
                                    values: *values,
                                });
                            }
                        } else {
                            resolve_structural_load_stmt(stmt, mesh, holes, &mut lc_loads)?;
                        }
                    }
                    lc_specs.push(LoadcaseSpec {
                        name: lc.name.clone(),
                        loads: lc_loads,
                        prescribed_displacements: lc_disps,
                    });
                }
                SimulationOutcome::LoadcaseEnvelope(Box::new(solve_static_loadcases(
                    mesh, &prob, &lc_specs,
                )?))
            }
        }
        SolveSpec::NonlinearStatic {
            steps,
            constitutive,
            ..
        } => {
            let cfg = NonlinearStaticConfig {
                num_steps: (*steps).max(1),
                constitutive: *constitutive,
                ..Default::default()
            };
            let mut prob = NonlinearStaticProblem::new(material.clone(), cfg);
            prob.constraints = constraints;
            prob.reaction_groups = reaction_groups;
            prob.foundations = foundations;
            prob.loads = struct_loads;
            SimulationOutcome::NonlinearStatic(Box::new(solve_nonlinear_static(mesh, &prob)?))
        }
        SolveSpec::Plastic {
            steps, hardening, ..
        } => {
            let cfg = if *hardening >= 1.0 {
                let mut c = PlasticConfig::from_tangent_ratio(material.youngs_modulus, 0.0, *steps);
                c.hardening_modulus_pa = *hardening;
                c
            } else {
                PlasticConfig::from_tangent_ratio(material.youngs_modulus, *hardening, *steps)
            };
            let mut prob = PlasticProblem::new(material.clone(), cfg);
            prob.constraints = constraints;
            prob.reaction_groups = reaction_groups;
            prob.foundations = foundations;
            prob.loads = struct_loads;
            SimulationOutcome::Plastic(Box::new(solve_plastic(mesh, &prob)?))
        }
        SolveSpec::Creep { config, .. } => {
            let mut prob = CreepProblem::new(material.clone(), config.clone());
            prob.constraints = constraints;
            prob.reaction_groups = reaction_groups;
            prob.foundations = foundations;
            prob.loads = struct_loads;
            if !thermal_bcs.is_empty() {
                let mut th_prob = ThermalProblem::new(material.clone());
                th_prob.bcs = thermal_bcs;
                let th = solve_thermal_steady(mesh, &th_prob)?;
                prob.nodal_temp_c = Some(th.temperatures_c);
            }
            SimulationOutcome::Creep(Box::new(solve_creep(mesh, &prob)?))
        }
        SolveSpec::Thermal => {
            let mut prob = ThermalProblem::new(material.clone());
            prob.bcs = thermal_bcs;
            SimulationOutcome::Thermal(solve_thermal_steady(mesh, &prob)?)
        }
        SolveSpec::ThermoElastic { ref_temp_c, .. } => {
            let mut th_prob = ThermalProblem::new(material.clone());
            th_prob.bcs = thermal_bcs;
            let mut st_prob = StaticProblem::new(material.clone());
            st_prob.constraints = constraints;
            st_prob.reaction_groups = reaction_groups;
            st_prob.foundations = foundations;
            st_prob.loads = struct_loads;
            let (th, st) = solve_thermo_elastic(mesh, &th_prob, st_prob, *ref_temp_c)?;
            SimulationOutcome::ThermoElastic(th, st)
        }
        SolveSpec::ThermalShock {
            duration_s,
            num_steps,
            initial_temp_c,
            ref_temp_c,
            theta,
            ..
        } => {
            let mut prob = ThermalShockProblem::new(
                material.clone(),
                *initial_temp_c,
                *ref_temp_c,
                *duration_s,
                *num_steps,
            );
            prob.theta = *theta;
            prob.thermal.bcs = thermal_bcs;
            prob.structural.constraints = constraints;
            prob.structural.reaction_groups = reaction_groups;
            prob.structural.foundations = foundations;
            prob.structural.loads = struct_loads;
            SimulationOutcome::ThermalShock(Box::new(solve_thermal_shock(mesh, &prob)?))
        }
        SolveSpec::JouleHeating { ref_temp_c, .. } => {
            let mut prob = ElectroThermalProblem::new(material.clone());
            prob.electrical_bcs = electrical_bcs;
            prob.thermal_bcs = thermal_bcs;
            prob.ref_temp_c = *ref_temp_c;
            if !constraints.is_empty() || !foundations.is_empty() {
                let mut st_prob = StaticProblem::new(material.clone());
                st_prob.constraints = constraints;
                st_prob.reaction_groups = reaction_groups;
                st_prob.foundations = foundations;
                st_prob.loads = struct_loads;
                prob.structural_problem = Some(st_prob);
            }
            SimulationOutcome::ElectroThermal(Box::new(solve_electro_thermal(mesh, &prob)?))
        }
        SolveSpec::Piezo { poling, .. } => {
            let mut prob = PiezoProblem::new(material.clone(), *poling);
            prob.constraints = constraints;
            prob.reaction_groups = reaction_groups;
            prob.loads = struct_loads;
            prob.electrical_bcs = piezo_bcs;
            SimulationOutcome::Piezo(Box::new(solve_piezoelectric(mesh, &prob)?))
        }
        SolveSpec::Modal { num_modes, .. } => {
            let mut prob = ModalProblem::new(material.clone(), *num_modes);
            prob.constraints = constraints;
            prob.foundations = foundations;
            prob.point_masses = point_masses;
            SimulationOutcome::Modal(solve_modal(mesh, &prob)?)
        }
        SolveSpec::PrestressedModal { num_modes, .. } => {
            let mut modal = ModalProblem::new(material.clone(), *num_modes);
            modal.constraints = constraints;
            modal.foundations = foundations;
            modal.point_masses = point_masses;
            let prob = PrestressedModalProblem {
                modal,
                preload_loads: struct_loads,
                compression_supports,
            };
            SimulationOutcome::PrestressedModal(Box::new(solve_prestressed_modal(mesh, &prob)?))
        }
        SolveSpec::Campbell {
            axis,
            origin,
            rpm_min,
            rpm_max,
            steps,
            num_modes,
            operating_rpm,
            include_stress_stiffening,
            include_spin_softening,
        } => {
            let mut prob = CampbellProblem::new(material.clone(), *num_modes, *axis, *rpm_max);
            prob.origin = *origin;
            prob.rpm_min = *rpm_min;
            prob.steps = *steps;
            prob.operating_rpm = *operating_rpm;
            prob.include_stress_stiffening = *include_stress_stiffening;
            prob.include_spin_softening = *include_spin_softening;
            prob.modal.constraints = constraints;
            prob.modal.foundations = foundations;
            prob.modal.point_masses = point_masses;
            prob.preload_loads = struct_loads;
            SimulationOutcome::Campbell(Box::new(solve_campbell(mesh, &prob)?))
        }
        SolveSpec::Acoustic {
            num_modes,
            speed_of_sound_m_s,
            medium,
        } => {
            let mut prob = AcousticProblem::new(*num_modes, *speed_of_sound_m_s);
            prob.medium_name = medium.clone();
            prob.pressure_release_nodes = pressure_release_nodes;
            SimulationOutcome::Acoustic(Box::new(solve_acoustic_modes(mesh, &prob)?))
        }
        SolveSpec::PortStiffness { port_anchor } => {
            let faces = resolve_anchor_faces(mesh, holes, port_anchor)?;
            let mut prob = PortStiffnessProblem::new(material.clone(), port_anchor.clone(), faces);
            prob.constraints = constraints;
            prob.foundations = foundations;
            SimulationOutcome::PortStiffness(Box::new(solve_port_stiffness(mesh, &prob)?))
        }
        SolveSpec::Darcy {
            permeability_m2,
            viscosity_pa_s,
            medium,
            critical_gradient,
        } => {
            let mut prob = DarcyProblem::new(*permeability_m2, *viscosity_pa_s);
            prob.medium_name = medium.clone();
            prob.critical_hydraulic_gradient = *critical_gradient;
            prob.bcs = darcy_bcs;
            if !perm_regions.is_empty() {
                let mut ep = vec![*permeability_m2; mesh.num_elements()];
                for (ei, elem) in mesh.elements.iter().enumerate() {
                    let en = elem.nodes();
                    let mut c = Vec3::ZERO;
                    for &ni in en {
                        c += mesh.nodes[ni];
                    }
                    c = c * (1.0 / en.len().max(1) as f64);
                    for &(bmin, bmax, k_reg) in &perm_regions {
                        if c.x >= bmin.x - 1e-9
                            && c.x <= bmax.x + 1e-9
                            && c.y >= bmin.y - 1e-9
                            && c.y <= bmax.y + 1e-9
                            && c.z >= bmin.z - 1e-9
                            && c.z <= bmax.z + 1e-9
                        {
                            ep[ei] = k_reg;
                        }
                    }
                }
                prob.element_permeability_m2 = Some(ep);
            }
            SimulationOutcome::Darcy(Box::new(solve_darcy_seepage(mesh, &prob)?))
        }
        SolveSpec::Poroelastic {
            biot_alpha,
            permeability_m2,
            viscosity_pa_s,
            medium,
            storage_1_pa,
            duration_s,
            num_steps,
            initial_pressure_pa,
            drainage_length_m,
            ..
        } => {
            let mut prob = PoroelasticProblem::new(
                material.clone(),
                *permeability_m2,
                *viscosity_pa_s,
                *biot_alpha,
            );
            prob.darcy.medium_name = medium.clone();
            prob.darcy.bcs = darcy_bcs;
            prob.structural.constraints = constraints;
            prob.structural.reaction_groups = reaction_groups;
            prob.structural.foundations = foundations;
            prob.structural.loads = struct_loads;
            prob.storage_1_pa = *storage_1_pa;
            prob.duration_s = *duration_s;
            prob.num_steps = *num_steps;
            prob.initial_pressure_pa = *initial_pressure_pa;
            prob.drainage_length_m = *drainage_length_m;
            SimulationOutcome::Poroelastic(Box::new(solve_poroelastic(mesh, &prob)?))
        }
        SolveSpec::Diffusion {
            diffusivity_m2_s,
            swelling_coeff,
            ref_conc,
            initial_conc,
            duration_s,
            num_steps,
            ..
        } => {
            let mut prob =
                DiffusionStressProblem::new(material.clone(), *diffusivity_m2_s, *swelling_coeff);
            prob.ref_conc = *ref_conc;
            prob.initial_conc = *initial_conc;
            prob.duration_s = *duration_s;
            prob.num_steps = *num_steps;
            prob.bcs = diffusion_bcs;
            prob.structural.constraints = constraints;
            prob.structural.reaction_groups = reaction_groups;
            prob.structural.foundations = foundations;
            prob.structural.loads = struct_loads;
            SimulationOutcome::DiffusionStress(Box::new(solve_diffusion_stress(mesh, &prob)?))
        }
        SolveSpec::Contact {
            penalty_factor,
            max_iters,
            penetration_tol_m,
            ..
        } => {
            let mut prob = ContactProblem::new(material.clone());
            prob.structural.constraints = constraints;
            prob.structural.reaction_groups = reaction_groups;
            prob.structural.foundations = foundations;
            prob.structural.loads = struct_loads;
            prob.planes = contact_planes;
            prob.penalty_factor = *penalty_factor;
            prob.max_iters = *max_iters;
            prob.penetration_tol_m = *penetration_tol_m;
            SimulationOutcome::Contact(Box::new(solve_contact(mesh, &prob)?))
        }
        SolveSpec::Harmonic {
            freq_min_hz,
            freq_max_hz,
            damping_ratio,
            num_points,
            num_modes,
        } => {
            let mut prob = HarmonicProblem::new(
                material.clone(),
                *freq_min_hz,
                *freq_max_hz,
                *damping_ratio,
            );
            prob.constraints = constraints;
            prob.foundations = foundations;
            prob.loads = struct_loads;
            prob.point_masses = point_masses;
            prob.num_points = *num_points;
            prob.num_modes = *num_modes;
            SimulationOutcome::Harmonic(Box::new(solve_harmonic(mesh, &prob)?))
        }
        SolveSpec::TransientDynamic {
            duration_s,
            num_steps,
            load_profile,
            damping_ratio,
            rayleigh_alpha_m,
            rayleigh_beta_k,
            ..
        } => {
            let mut prob = TransientDynamicProblem::new(
                material.clone(),
                *duration_s,
                *num_steps,
                *load_profile,
                *damping_ratio,
            );
            prob.rayleigh_alpha_m = *rayleigh_alpha_m;
            prob.rayleigh_beta_k = *rayleigh_beta_k;
            prob.constraints = constraints;
            prob.foundations = foundations;
            prob.loads = struct_loads;
            prob.point_masses = point_masses;
            SimulationOutcome::TransientDynamic(Box::new(solve_transient_dynamic(mesh, &prob)?))
        }
        SolveSpec::RandomVibration {
            psd_curve,
            excitation_dir,
            damping_ratio,
            duration_s,
            num_modes,
            ..
        } => {
            let mut prob = RandomVibProblem::new(
                material.clone(),
                psd_curve.clone(),
                *damping_ratio,
                *duration_s,
            );
            prob.constraints = constraints;
            prob.foundations = foundations;
            prob.point_masses = point_masses;
            prob.excitation_dir = *excitation_dir;
            prob.num_modes = *num_modes;
            SimulationOutcome::RandomVibration(Box::new(solve_random_vibration(mesh, &prob)?))
        }
        SolveSpec::ResponseSpectrum {
            spectrum,
            excitation_dir,
            damping_ratio,
            method,
            num_modes,
            ..
        } => {
            let mut prob = ResponseSpectrumProblem::new(
                material.clone(),
                spectrum.clone(),
                *excitation_dir,
                *damping_ratio,
                *method,
            );
            prob.constraints = constraints;
            prob.foundations = foundations;
            prob.point_masses = point_masses;
            prob.num_modes = *num_modes;
            SimulationOutcome::ResponseSpectrum(Box::new(solve_response_spectrum(mesh, &prob)?))
        }
        SolveSpec::TopOpt {
            volume_fraction,
            max_iters,
        } => {
            let cfg = TopOptConfig {
                volume_fraction: *volume_fraction,
                max_iters: *max_iters,
                ..Default::default()
            };
            SimulationOutcome::TopOpt(Box::new(run_topology_optimization(
                mesh,
                material,
                &constraints,
                &struct_loads,
                &cfg,
            )?))
        }
        SolveSpec::ParamOptimize(_) => {
            return Err(VoigtError::inv("ParamOptimize must be executed through execute_spec"));
        }
    };
    Ok(outcome)
}

#[inline(never)]
fn split_num_and_unit_str(raw: &str) -> Option<(f64, String)> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    let mut num_end = 0usize;
    while num_end < bytes.len() {
        let b = bytes[num_end];
        let is_exp = (b == b'e' || b == b'E')
            && num_end > 0
            && num_end + 1 < bytes.len()
            && (bytes[num_end + 1].is_ascii_digit()
                || bytes[num_end + 1] == b'+'
                || bytes[num_end + 1] == b'-');
        let is_exp_sign = (b == b'+' || b == b'-')
            && num_end > 0
            && (bytes[num_end - 1] == b'e' || bytes[num_end - 1] == b'E');
        let is_lead_sign = (b == b'+' || b == b'-') && num_end == 0;
        if b.is_ascii_digit() || b == b'.' || is_exp || is_exp_sign || is_lead_sign {
            num_end += 1;
        } else {
            break;
        }
    }
    if num_end == 0 {
        return None;
    }
    let val: f64 = s[..num_end].parse().ok()?;
    let unit = s[num_end..].trim().to_string();
    Some((val, unit))
}

#[inline(never)]
fn parse_param_decl(rest: &str, line_no: usize) -> Result<DslParam> {
    let (lhs, rhs) = rest
        .split_once('=')
        .ok_or_else(|| parse_err_line(line_no, "expected `param <name> = <value>`"))?;
    let name = lhs.trim();
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || name.as_bytes()[0].is_ascii_digit()
    {
        return Err(parse_err_line(line_no, "invalid parameter identifier"));
    }
    let rhs_clean = rhs.trim().trim_end_matches(';').trim();
    let (raw_value, unit_suffix) = split_num_and_unit_str(rhs_clean)
        .ok_or_else(|| parse_err_line(line_no, "invalid numeric parameter value"))?;
    Ok(DslParam {
        name: name.to_string(),
        raw_value,
        unit_suffix,
    })
}

#[inline(never)]
fn substitute_params(line: &str, params: &[DslParam]) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len() + 32);
    let mut i = 0usize;
    let mut in_quote = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_quote = !in_quote;
            out.push('"');
            i += 1;
            continue;
        }
        if !in_quote && (b.is_ascii_alphabetic() || b == b'_') {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &line[start..i];
            // Never replace named-arg keys (ident followed by `=` or `:`)
            let mut look = i;
            while look < bytes.len() && bytes[look].is_ascii_whitespace() {
                look += 1;
            }
            let is_key = look < bytes.len() && (bytes[look] == b'=' || bytes[look] == b':');
            if !is_key {
                if let Some(p) = params.iter().find(|p| p.name == ident) {
                    let _ = std::fmt::Write::write_fmt(
                        &mut out,
                        format_args!("{:.8}{}", p.raw_value, p.unit_suffix),
                    );
                    continue;
                }
            }
            out.push_str(ident);
        } else {
            // Safe UTF-8 step
            let ch = line[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

#[inline(never)]
fn rewrite_dsl_for_eval(
    source_dsl: &str,
    var_vals: &[(String, f64, String)],
    min_fos: f64,
    modal_check: bool,
) -> String {
    let mut out = String::with_capacity(source_dsl.len() + 64);
    for raw_line in source_dsl.lines() {
        let stripped = strip_comment(raw_line).trim();
        if let Some(rest) = stripped.strip_prefix("param") {
            if rest.starts_with(char::is_whitespace) {
                if let Some((lhs, _)) = rest.trim().split_once('=') {
                    let pname = lhs.trim();
                    if let Some((_, val, unit)) = var_vals.iter().find(|(n, _, _)| n == pname) {
                        let _ = std::fmt::Write::write_fmt(
                            &mut out,
                            format_args!("  param {pname} = {val:.8}{unit}\n"),
                        );
                        continue;
                    }
                }
            }
        }
        if stripped.starts_with("optimize(")
            || stripped.starts_with("param_optimize(")
            || stripped.starts_with("size_optimize(")
            || (stripped.starts_with("solve:") && stripped.contains("optimize("))
        {
            if modal_check {
                out.push_str("  solve: modal(modes=1)\n");
            } else {
                let _ = std::fmt::Write::write_fmt(
                    &mut out,
                    format_args!("  solve: static(safety_factor={min_fos:.4})\n"),
                );
            }
            continue;
        }
        out.push_str(raw_line);
        out.push('\n');
    }
    out
}

/// Feasibility-first (Deb criterion) CNC parametric size optimization engine (`solve: optimize(...)`).
#[inline(never)]
fn execute_param_optimize(
    spec: SimulationSpec,
    cfg: ParamOptConfig,
    base_dir: Option<&Path>,
) -> Result<ExecutedSimulation> {
    let t_start = crate::parallel::Timer::now();
    let source_dsl = spec.source_dsl.clone().ok_or_else(|| {
        VoigtError::inv("Parametric optimization requires original DSL source")
    })?;
    let dim = cfg.vars.len();
    if dim == 0 || dim > 4 {
        return Err(VoigtError::inv("optimize(...) supports 1 to 4 design variables"));
    }

    let initial_x: Vec<f64> = cfg
        .vars
        .iter()
        .map(|v| {
            spec.params
                .iter()
                .find(|p| p.name == v.name)
                .map(|p| p.raw_value.clamp(v.min_val, v.max_val))
                .unwrap_or_else(|| 0.5 * (v.min_val + v.max_val))
        })
        .collect();

    struct EvalRec {
        x: Vec<f64>,
        mass_kg: f64,
        fos: f64,
        max_vm_mpa: f64,
        max_disp_mm: f64,
        first_freq_hz: Option<f64>,
        feasible: bool,
        violation: f64,
        mesh: VolumeMesh,
        static_res: StaticResult,
        material: Material,
        holes: Vec<NamedHole>,
    }

    let deb_better = |a: &EvalRec, b: &EvalRec| -> bool {
        match (a.feasible, b.feasible) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => a.mass_kg < b.mass_kg - 1e-12,
            (false, false) => a.violation < b.violation - 1e-12,
        }
    };

    struct OptCtx<'a> {
        source_dsl: &'a str,
        cfg: &'a ParamOptConfig,
        base_dir: Option<&'a Path>,
        history: Vec<ParamOptStep>,
        eval_count: usize,
    }

    impl<'a> OptCtx<'a> {
        #[inline(never)]
        fn eval(&mut self, x: &[f64]) -> Result<EvalRec> {
            self.eval_count += 1;
            let var_vals: Vec<(String, f64, String)> = self
                .cfg
                .vars
                .iter()
                .zip(x.iter())
                .map(|(v, &val)| {
                    (
                        v.name.clone(),
                        val.clamp(v.min_val, v.max_val),
                        v.unit_suffix.clone(),
                    )
                })
                .collect();
            let dsl_static =
                rewrite_dsl_for_eval(self.source_dsl, &var_vals, self.cfg.min_fos, false);
            let cand_spec = parse_dsl(&dsl_static)?;
            let exec = execute_spec_single(cand_spec, self.base_dir)?;
            let st = match exec.outcome {
                SimulationOutcome::Static(r) => r,
                _ => {
                    return Err(VoigtError::inv("optimize(...) requires a static structural model"));
                }
            };
            let f1_opt = if self.cfg.min_freq_hz.is_some() {
                let dsl_mod =
                    rewrite_dsl_for_eval(self.source_dsl, &var_vals, self.cfg.min_fos, true);
                let m_exec = execute_spec_single(parse_dsl(&dsl_mod)?, self.base_dir)?;
                match m_exec.outcome {
                    SimulationOutcome::Modal(md) => md.modes.first().map(|m| m.frequency_hz),
                    _ => None,
                }
            } else {
                None
            };

            let fos = st.min_safety_factor;
            let max_disp_mm = st.max_displacement * 1e3;
            let max_vm_mpa = st.max_von_mises * 1e-6;
            let mass_kg = st.total_mass_kg;

            let mut viol = 0.0_f64;
            if self.cfg.min_fos > 0.0 && fos < self.cfg.min_fos {
                viol += (self.cfg.min_fos - fos) / self.cfg.min_fos;
            }
            if let Some(d_lim) = self.cfg.max_disp_mm {
                if d_lim > 0.0 && max_disp_mm > d_lim {
                    viol += (max_disp_mm - d_lim) / d_lim;
                }
            }
            if let Some(f_lim) = self.cfg.min_freq_hz {
                let f1 = f1_opt.unwrap_or(0.0);
                if f_lim > 0.0 && f1 < f_lim {
                    viol += (f_lim - f1) / f_lim;
                }
            }
            let feasible = viol <= 0.0;
            let clamped_x: Vec<f64> = var_vals.iter().map(|(_, v, _)| *v).collect();
            self.history.push(ParamOptStep {
                eval_index: self.eval_count,
                params: var_vals.iter().map(|(n, v, _)| (n.clone(), *v)).collect(),
                mass_kg,
                min_fos: fos,
                max_vm_mpa,
                max_disp_mm,
                first_freq_hz: f1_opt,
                feasible,
                violation: viol,
            });
            Ok(EvalRec {
                x: clamped_x,
                mass_kg,
                fos,
                max_vm_mpa,
                max_disp_mm,
                first_freq_hz: f1_opt,
                feasible,
                violation: viol,
                mesh: exec.mesh,
                static_res: st,
                material: exec.material,
                holes: exec.holes,
            })
        }
    }

    let max_evals = cfg.max_evals.clamp(4, 120);
    let mut ctx = OptCtx {
        source_dsl: &source_dsl,
        cfg: &cfg,
        base_dir,
        history: Vec::new(),
        eval_count: 0,
    };

    let init_rec = ctx.eval(&initial_x)?;
    let initial_mass_kg = init_rec.mass_kg;
    let initial_fos = init_rec.fos;
    let initial_params: Vec<(String, f64, String)> = cfg
        .vars
        .iter()
        .zip(init_rec.x.iter())
        .map(|(v, &val)| (v.name.clone(), val, v.unit_suffix.clone()))
        .collect();
    let mut best = init_rec;

    if dim == 1 {
        // 1D Exact Monotone-Aware Bisection / Golden-Section Hybrid
        let lo = cfg.vars[0].min_val;
        let hi = cfg.vars[0].max_val;
        let r_lo = ctx.eval(&[lo])?;
        let lo_feas = r_lo.feasible;
        if deb_better(&r_lo, &best) {
            best = r_lo;
        }
        let mut r_hi_feas = best.feasible;
        let mut hi_val = hi;
        if (initial_x[0] - hi).abs() > 1e-6 * (hi - lo).max(1e-9) && ctx.eval_count < max_evals {
            let r_hi = ctx.eval(&[hi])?;
            r_hi_feas = r_hi.feasible;
            if deb_better(&r_hi, &best) {
                best = r_hi;
            }
        } else {
            hi_val = initial_x[0];
        }

        if lo_feas != r_hi_feas {
            // Exact bisection on the feasibility boundary!
            let (mut a_infeas, mut b_feas) = if r_hi_feas {
                (lo, hi_val)
            } else {
                (hi_val, lo)
            };
            while ctx.eval_count < max_evals && (b_feas - a_infeas).abs() > 5e-4 * (hi - lo).max(1e-9) {
                let mid = 0.5 * (a_infeas + b_feas);
                let r_mid = ctx.eval(&[mid])?;
                let mid_feas = r_mid.feasible;
                if deb_better(&r_mid, &best) {
                    best = r_mid;
                }
                if mid_feas {
                    b_feas = mid;
                } else {
                    a_infeas = mid;
                }
            }
        } else {
            // Both feasible (or both infeasible): golden-section search
            let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
            let mut a = lo;
            let mut b = hi;
            let mut c = b - inv_phi * (b - a);
            let mut d = a + inv_phi * (b - a);
            let mut fc = ctx.eval(&[c])?;
            let mut fd = if ctx.eval_count < max_evals {
                ctx.eval(&[d])?
            } else {
                ctx.eval(&[c])?
            };
            while ctx.eval_count < max_evals && (b - a) > 1e-3 * (hi - lo).max(1e-9) {
                if deb_better(&fc, &fd) {
                    b = d;
                    d = c;
                    if deb_better(&fd, &best) {
                        best = fd;
                    }
                    fd = fc;
                    c = b - inv_phi * (b - a);
                    fc = ctx.eval(&[c])?;
                } else {
                    a = c;
                    c = d;
                    if deb_better(&fc, &best) {
                        best = fc;
                    }
                    fc = fd;
                    d = a + inv_phi * (b - a);
                    fd = ctx.eval(&[d])?;
                }
            }
            if deb_better(&fc, &best) {
                best = fc;
            }
            if deb_better(&fd, &best) {
                best = fd;
            }
        }
    } else {
        // Multi-dimensional (2..=4 vars) Feasibility-First Hooke-Jeeves Pattern Search
        // with active-constraint ridge-slide probes!
        let mut cur_x = initial_x.clone();
        if !best.feasible && ctx.eval_count < max_evals {
            let hi_x: Vec<f64> = cfg.vars.iter().map(|v| v.max_val).collect();
            let r_hi = ctx.eval(&hi_x)?;
            if deb_better(&r_hi, &best) {
                cur_x = r_hi.x.clone();
                best = r_hi;
            }
        }
        let mut steps: Vec<f64> = cfg.vars.iter().map(|v| 0.25 * (v.max_val - v.min_val)).collect();

        while ctx.eval_count < max_evals {
            let max_rel = steps
                .iter()
                .zip(cfg.vars.iter())
                .map(|(&s, v)| s / (v.max_val - v.min_val).max(1e-12))
                .fold(0.0_f64, f64::max);
            if max_rel < 5e-3 {
                break;
            }
            let prev_x = cur_x.clone();
            let mut improved = false;

            // Coordinate exploratory moves (probe mass-reducing downward step first)
            for (i, (&st_i, var)) in steps.iter().zip(cfg.vars.iter()).enumerate() {
                for sign in [-1.0_f64, 1.0] {
                    if ctx.eval_count >= max_evals {
                        break;
                    }
                    let next_v = (cur_x[i] + sign * st_i).clamp(var.min_val, var.max_val);
                    if (next_v - cur_x[i]).abs() <= 1e-9 {
                        continue;
                    }
                    let mut cand = cur_x.clone();
                    cand[i] = next_v;
                    let r = ctx.eval(&cand)?;
                    if deb_better(&r, &best) {
                        cur_x = r.x.clone();
                        best = r;
                        improved = true;
                        break;
                    }
                }
            }

            // Active-constraint ridge-slide diagonal probe when axis moves stall at a feasible boundary
            if !improved && dim >= 2 && ctx.eval_count + 1 < max_evals {
                'ridge: for (i, (vi, &si_step)) in cfg.vars.iter().zip(steps.iter()).enumerate() {
                    for (j, (vj, &sj_step)) in
                        cfg.vars.iter().zip(steps.iter()).enumerate().skip(i + 1)
                    {
                        for &(si, sj) in &[(1.0, -1.5), (-1.5, 1.0)] {
                            if ctx.eval_count >= max_evals {
                                break 'ridge;
                            }
                            let mut cand = cur_x.clone();
                            cand[i] = (cand[i] + si * si_step).clamp(vi.min_val, vi.max_val);
                            cand[j] = (cand[j] + sj * sj_step).clamp(vj.min_val, vj.max_val);
                            if (cand[i] - cur_x[i]).abs() < 1e-9
                                && (cand[j] - cur_x[j]).abs() < 1e-9
                            {
                                continue;
                            }
                            let r = ctx.eval(&cand)?;
                            if deb_better(&r, &best) {
                                cur_x = r.x.clone();
                                best = r;
                                improved = true;
                                break 'ridge;
                            }
                        }
                    }
                }
            }

            if improved && ctx.eval_count < max_evals {
                // Hooke-Jeeves pattern extrapolation along improving direction
                let pat: Vec<f64> = cur_x
                    .iter()
                    .zip(prev_x.iter())
                    .zip(cfg.vars.iter())
                    .map(|((&cx, &px), v)| (2.0 * cx - px).clamp(v.min_val, v.max_val))
                    .collect();
                let diff: f64 = pat.iter().zip(cur_x.iter()).map(|(a, b)| (a - b).abs()).sum();
                if diff > 1e-9 {
                    let r = ctx.eval(&pat)?;
                    if deb_better(&r, &best) {
                        cur_x = r.x.clone();
                        best = r;
                    }
                }
            } else {
                for s in &mut steps {
                    *s *= 0.5;
                }
            }
        }
    }

    let best_params: Vec<(String, f64, String)> = cfg
        .vars
        .iter()
        .zip(best.x.iter())
        .map(|(v, &val)| (v.name.clone(), val, v.unit_suffix.clone()))
        .collect();
    let mass_red = if initial_mass_kg > 1e-12 {
        (initial_mass_kg - best.mass_kg) / initial_mass_kg * 100.0
    } else {
        0.0
    };
    let total_evals = ctx.eval_count;
    let history = ctx.history;
    let opt_mesh = best.mesh.clone();
    let opt_res = ParamOptResult {
        objective: cfg.objective,
        feasible: best.feasible,
        initial_params,
        best_params,
        initial_mass_kg,
        optimized_mass_kg: best.mass_kg,
        mass_reduction_pct: mass_red,
        min_fos_target: cfg.min_fos,
        max_disp_limit_mm: cfg.max_disp_mm,
        min_freq_limit_hz: cfg.min_freq_hz,
        initial_fos,
        optimized_fos: best.fos,
        optimized_max_vm_mpa: best.max_vm_mpa,
        optimized_max_disp_mm: best.max_disp_mm,
        optimized_first_freq_hz: best.first_freq_hz,
        total_evals,
        total_time_ms: t_start.elapsed_ms(),
        history,
        optimized_mesh: best.mesh,
        optimized_static: best.static_res,
    };

    Ok(ExecutedSimulation {
        spec,
        material: best.material,
        mesh: opt_mesh,
        holes: best.holes,
        outcome: SimulationOutcome::ParamOptimize(Box::new(opt_res)),
        adaptive_history: Vec::new(),
        scl_results: Vec::new(),
        submodel_result: None,
        laminate: None,
        laminate_audit: None,
        fracture_audit: None,
        hertz_contact: None,
    })
}

/// Resolve a semantic face/hole anchor (e.g. "left", "top_hole", "fins", "motor_bore") into surface face indices.
pub fn resolve_anchor_faces(
    mesh: &VolumeMesh,
    holes: &[NamedHole],
    anchor: &str,
) -> Result<Vec<usize>> {
    let bb = mesh.bbox();
    let sz = bb.size();
    let tol_x = (sz.x * 0.025).max(1e-4);
    let tol_y = (sz.y * 0.025).max(1e-4);
    let tol_z = (sz.z * 0.025).max(1e-4);
    let norm = anchor.trim().to_ascii_lowercase().replace('-', "_");

    // 1. Check named holes first!
    if let Some(hole) = holes
        .iter()
        .find(|h| h.name.to_ascii_lowercase() == norm)
    {
        let r_tol = (hole.radius * 0.45).max(sz.x.min(sz.y).min(sz.z) * 0.08);
        let faces = mesh.select_faces(|f| {
            let d = f.centroid - hole.center;
            let (radial, axial) = match hole.axis {
                'x' => ((d.y * d.y + d.z * d.z).sqrt(), d.x.abs()),
                'y' => ((d.x * d.x + d.z * d.z).sqrt(), d.y.abs()),
                _ => ((d.x * d.x + d.y * d.y).sqrt(), d.z.abs()),
            };
            (radial - hole.radius).abs() <= r_tol && axial <= hole.length * 0.75
        });
        if !faces.is_empty() {
            return Ok(faces);
        }
    }

    // 2. Standard semantic bounding-box face anchors
    let faces = match norm.as_str() {
        "left" | "min_x" | "neg_x" => {
            mesh.select_faces(|f| (f.centroid.x - bb.min.x).abs() <= tol_x && f.normal.x < -0.5)
        }
        "right" | "max_x" | "pos_x" => {
            mesh.select_faces(|f| (f.centroid.x - bb.max.x).abs() <= tol_x && f.normal.x > 0.5)
        }
        "bottom" | "base" | "min_y" | "neg_y" => {
            mesh.select_faces(|f| (f.centroid.y - bb.min.y).abs() <= tol_y && f.normal.y < -0.5)
        }
        "top" | "max_y" | "pos_y" => {
            mesh.select_faces(|f| (f.centroid.y - bb.max.y).abs() <= tol_y && f.normal.y > 0.5)
        }
        "back" | "min_z" | "neg_z" => {
            mesh.select_faces(|f| (f.centroid.z - bb.min.z).abs() <= tol_z && f.normal.z < -0.5)
        }
        "front" | "max_z" | "pos_z" => {
            mesh.select_faces(|f| (f.centroid.z - bb.max.z).abs() <= tol_z && f.normal.z > 0.5)
        }
        "fins" | "exposed" | "all_except_bottom" => {
            mesh.select_faces(|f| !((f.centroid.y - bb.min.y).abs() <= tol_y && f.normal.y < -0.5))
        }
        "all" => (0..mesh.surface_faces.len()).collect(),
        "right_tip" | "tip" => {
            mesh.select_faces(|f| (f.centroid.x - bb.max.x).abs() <= sz.x * 0.08 && f.normal.x > 0.5)
        }
        "mount_holes" => {
            let mut all = Vec::new();
            for h in holes.iter().filter(|h| h.name.contains("mount")) {
                all.extend(resolve_anchor_faces(mesh, holes, &h.name)?);
            }
            all
        }
        "bolt_holes" | "bolts" => {
            let mut all = Vec::new();
            for h in holes
                .iter()
                .filter(|h| h.name.contains("bolt") || h.name.contains("mount"))
            {
                if let Ok(fs) = resolve_anchor_faces(mesh, holes, &h.name) {
                    all.extend(fs);
                }
            }
            all
        }
        "cpu_die" | "center_bottom" => {
            let c = bb.center();
            let rx = sz.x * 0.20;
            let rz = sz.z * 0.26;
            mesh.select_faces(|f| {
                (f.centroid.y - bb.min.y).abs() <= tol_y
                    && f.normal.y < -0.5
                    && (f.centroid.x - c.x).abs() <= rx
                    && (f.centroid.z - c.z).abs() <= rz
            })
        }
        _ => {
            return Err(VoigtError::InvalidInput(format!(
                "Unknown semantic anchor '{anchor}'. Use left/right/top/bottom/front/back/fins/all or a named hole."
            )));
        }
    };

    if faces.is_empty() {
        return Err(VoigtError::InvalidInput(format!(
            "Semantic anchor '{anchor}' matched 0 surface faces on this mesh"
        )));
    }
    Ok(faces)
}

/// Resolve a semantic anchor into deduplicated node indices.
pub fn resolve_anchor_nodes(
    mesh: &VolumeMesh,
    holes: &[NamedHole],
    anchor: &str,
) -> Result<Vec<usize>> {
    let faces = resolve_anchor_faces(mesh, holes, anchor)?;
    let mut seen = vec![false; mesh.num_nodes()];
    let mut out = Vec::new();
    for fi in faces {
        for &ni in &mesh.surface_faces[fi].nodes {
            if !seen[ni] {
                seen[ni] = true;
                out.push(ni);
            }
        }
    }
    Ok(out)
}

fn resolve_path(path_str: &str, base_dir: Option<&Path>) -> std::path::PathBuf {
    let p = Path::new(path_str);
    if p.is_absolute() {
        p.to_path_buf()
    } else if let Some(base) = base_dir {
        base.join(p)
    } else {
        p.to_path_buf()
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quote = false;
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'"' {
            in_quote = !in_quote;
        }
        if !in_quote {
            if bytes[i] == b'#' {
                return &line[..i];
            }
            if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                return &line[..i];
            }
        }
    }
    line
}

fn unquote(s: &str) -> Option<String> {
    let t = s.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        Some(t[1..t.len() - 1].to_string())
    } else {
        None
    }
}

fn split_key_colon(line: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    let mut in_q = false;
    for (i, ch) in line.char_indices() {
        match ch {
            '"' => in_q = !in_q,
            '(' | '[' if !in_q => depth += 1,
            ')' | ']' if !in_q => depth = depth.saturating_sub(1),
            ':' if !in_q && depth == 0 => return Some((&line[..i], &line[i + 1..])),
            _ => {}
        }
    }
    None
}

fn split_call(s: &str) -> Option<(&str, &str)> {
    let open = s.find('(')?;
    if !s.ends_with(')') {
        return None;
    }
    Some((s[..open].trim(), &s[open + 1..s.len() - 1]))
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_q = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_q = !in_q,
            '(' | '[' if !in_q => depth += 1,
            ')' | ']' if !in_q => depth = depth.saturating_sub(1),
            ',' if !in_q && depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Compact zero-BTreeMap named-argument table for DSL calls (typically 1-6 entries).
struct ArgMap(Vec<(String, String)>);

impl ArgMap {
    fn new() -> Self {
        Self(Vec::new())
    }
    #[inline(never)]
    fn insert(&mut self, k: String, v: String) {
        for (ek, ev) in &mut self.0 {
            if *ek == k {
                *ev = v;
                return;
            }
        }
        self.0.push((k, v));
    }
    #[inline(never)]
    fn get(&self, k: &str) -> Option<&String> {
        self.0.iter().find(|(ek, _)| ek == k).map(|(_, v)| v)
    }
    fn contains_key(&self, k: &str) -> bool {
        self.get(k).is_some()
    }
}

#[inline(never)]
fn parse_named_args(args_str: &str, line_no: usize) -> Result<ArgMap> {
    let mut map = ArgMap::new();
    for part in split_top_level_commas(args_str) {
        if let Some((k, v)) = part.split_once('=') {
            map.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        } else {
            return Err(parse_err_val(line_no, "expected key=value argument", part));
        }
    }
    Ok(map)
}

fn get_anchor(args: &ArgMap, line_no: usize) -> Result<String> {
    let raw = args
        .get("face")
        .or_else(|| args.get("hole"))
        .or_else(|| args.get("region"))
        .ok_or_else(|| parse_err_line(line_no, "expected face=\"...\" or hole=\"...\" anchor"))?;
    Ok(unquote(raw).unwrap_or_else(|| raw.clone()))
}

fn parse_geometry_expr(val: &str, line_no: usize) -> Result<GeometrySpec> {
    let (fname, args) = split_call(val).ok_or_else(|| {
        parse_err_line(
            line_no,
            "geometry must be part(\"...\"), stl(\"...\"), obj(\"...\"), bary(\"...\"), or box(x,y,z)",
        )
    })?;
    match fname.to_ascii_lowercase().as_str() {
        "part" | "builtin" => {
            let name = unquote(args).unwrap_or_else(|| args.trim().to_string());
            Ok(GeometrySpec::BuiltinPart(name))
        }
        "stl" => Ok(GeometrySpec::StlFile(
            unquote(args).unwrap_or_else(|| args.trim().to_string()),
        )),
        "obj" => Ok(GeometrySpec::ObjFile(
            unquote(args).unwrap_or_else(|| args.trim().to_string()),
        )),
        "step" | "stp" => Ok(GeometrySpec::StepFile(
            unquote(args).unwrap_or_else(|| args.trim().to_string()),
        )),
        "bary" => Ok(GeometrySpec::BaryScene(
            unquote(args).unwrap_or_else(|| args.trim().to_string()),
        )),
        "box" => {
            let parts = split_top_level_commas(args);
            if parts.len() != 3 {
                return Err(parse_err_line(line_no, "box(lx, ly, lz) requires 3 dimensions"));
            }
            let x = parse_value_with_unit(parts[0], line_no)?;
            let y = parse_value_with_unit(parts[1], line_no)?;
            let z = parse_value_with_unit(parts[2], line_no)?;
            Ok(GeometrySpec::Box {
                size: Vec3::new(x, y, z),
            })
        }
        other => Err(parse_err_val(line_no, "unknown geometry source", other)),
    }
}

fn parse_mesh_expr(val: &str, line_no: usize) -> Result<(ElementKind, f64, bool)> {
    let (fname, args) = split_call(val).ok_or_else(|| {
        parse_err_line(line_no, "mesh must be hex8(size=...), tet4(size=...), or tet10(size=...)")
    })?;
    let kind = match fname.to_ascii_lowercase().as_str() {
        "hex8" | "c3d8" | "c3d8i" => ElementKind::Hex8,
        "tet4" | "c3d4" => ElementKind::Tet4,
        "tet10" | "c3d10" => ElementKind::Tet10,
        other => {
            return Err(parse_err_val(line_no, "unknown mesh element kind", other));
        }
    };
    let map = parse_named_args(args, line_no)?;
    let size = if let Some(sz) = map.get("size") {
        parse_value_with_unit(sz, line_no)?
    } else {
        0.0
    };
    let snap = map
        .get("snap")
        .map(|s| s.eq_ignore_ascii_case("true"))
        .unwrap_or(true);
    Ok((kind, size, snap))
}

fn parse_adaptive_args(val: &str, line_no: usize) -> Result<AdaptiveConfig> {
    let args_str = if let Some((_, inner)) = split_call(val) {
        inner
    } else {
        val
    };
    let map = parse_named_args(args_str, line_no)?;
    let target_error_pct = opt_arg_f64(&map, "target_error|target", line_no)?
        .unwrap_or(5.0);
    let max_iters = opt_arg_f64(&map, "max_iters|iters", line_no)?
        .unwrap_or(2.0) as usize;
    Ok(AdaptiveConfig {
        target_error_pct: target_error_pct.max(0.1),
        max_iters: max_iters.clamp(1, 6),
    })
}

fn parse_fatigue_args(val: &str, line_no: usize) -> Result<FatigueSpec> {
    let args_str = if let Some((_, inner)) = split_call(val) {
        inner
    } else {
        val
    };
    let map = parse_named_args(args_str, line_no)?;
    let cycles = opt_arg_f64(&map, "cycles|n", line_no)?
        .unwrap_or(1.0e6);
    let r = opt_arg_f64(&map, "r|stress_ratio", line_no)?
        .unwrap_or(-1.0);
    let ka = opt_arg_f64(&map, "surface_factor|ka", line_no)?
        .unwrap_or(1.0);
    Ok(FatigueSpec {
        target_cycles: cycles.max(1.0e3),
        stress_ratio_r: r,
        surface_factor: ka,
    })
}

fn parse_solve_expr(val: &str, params: &[DslParam], line_no: usize) -> Result<SolveSpec> {
    let (fname, map) = if let Some((n, args)) = split_call(val) {
        let m = if args.trim().is_empty() {
            ArgMap::new()
        } else {
            parse_named_args(args, line_no)?
        };
        (n, m)
    } else {
        (val.trim(), ArgMap::new())
    };
    match fname.to_ascii_lowercase().as_str() {
            "static" => {
                let fos = opt_arg_f64(&map, "safety_factor|fos", line_no)?
                    .unwrap_or(2.0);
                Ok(SolveSpec::Static { target_fos: fos })
            }
            "nonlinear_static" | "nl_static" | "large_deformation" | "tl_static" => {
                let steps = opt_arg_f64(&map, "steps", line_no)?
                    .unwrap_or(10.0) as usize;
                let fos = opt_arg_f64(&map, "safety_factor|fos", line_no)?
                    .unwrap_or(2.0);
                Ok(SolveSpec::NonlinearStatic {
                    steps: steps.max(1),
                    target_fos: fos,
                    constitutive: ConstitutiveModel::SaintVenantKirchhoff,
                })
            }
            "hyperelastic" | "neo_hookean" | "neohookean" | "mooney_rivlin" | "elastomer" | "rubber" => {
                parse_hyperelastic_spec(&map, fname.eq_ignore_ascii_case("mooney_rivlin"), line_no)
            }
            "plastic" | "elastoplastic" | "elasto_plastic" | "j2" => {
                let steps = opt_arg_f64(&map, "steps", line_no)?
                    .unwrap_or(10.0) as usize;
                let hardening = opt_arg_f64(&map, "hardening|h", line_no)?
                    .unwrap_or(0.05);
                let fos = opt_arg_f64(&map, "safety_factor|fos", line_no)?
                    .unwrap_or(1.5);
                Ok(SolveSpec::Plastic {
                    steps: steps.max(1),
                    hardening,
                    target_fos: fos,
                })
            }
            "creep" | "norton_creep" => parse_creep_spec(&map, line_no),
            "thermal" => Ok(SolveSpec::Thermal),
            "thermo_elastic" | "coupled" => {
                let ref_t = opt_arg_f64(&map, "ref_temp", line_no)?
                    .unwrap_or(25.0);
                let fos = opt_arg_f64(&map, "safety_factor", line_no)?
                    .unwrap_or(2.0);
                Ok(SolveSpec::ThermoElastic {
                    ref_temp_c: ref_t,
                    target_fos: fos,
                })
            }
            "thermal_shock" | "quench" => parse_thermal_shock_spec(&map, line_no),
            "joule_heating" | "electro_thermal" | "joule" | "em_thermal" => {
                let ref_t = opt_arg_f64(&map, "ref_temp|t_ref", line_no)?
                    .unwrap_or(25.0);
                let fos = opt_arg_f64(&map, "safety_factor|target_fos", line_no)?
                    .unwrap_or(2.0);
                Ok(SolveSpec::JouleHeating {
                    ref_temp_c: ref_t,
                    target_fos: fos,
                })
            }
            "piezo" | "piezoelectric" => parse_piezo_spec(&map, line_no),
            "modal" | "prestressed_modal" | "stress_stiffened_modal" | "prestress_modal" => {
                let modes = opt_arg_f64(&map, "modes", line_no)?
                    .unwrap_or(4.0) as usize;
                let ex = map
                    .get("excitation_hz")
                    .or_else(|| map.get("rpm"))
                    .map(|s| {
                        let v = parse_value_with_unit(s, line_no)?;
                        Ok::<f64, VoigtError>(if map.contains_key("rpm") { v / 60.0 } else { v })
                    })
                    .transpose()?;
                if fname.eq_ignore_ascii_case("modal") {
                    Ok(SolveSpec::Modal {
                        num_modes: modes.max(1),
                        excitation_hz: ex,
                    })
                } else {
                    Ok(SolveSpec::PrestressedModal {
                        num_modes: modes.max(1),
                        excitation_hz: ex,
                    })
                }
            }
            "harmonic" | "frf" => {
                let (f_min, f_max) = if let Some(fr) = map.get("freq").or_else(|| map.get("range")) {
                    if let Some((a, b)) = fr.split_once("..") {
                        let lo = parse_value_with_unit(a, line_no)?;
                        let hi = parse_value_with_unit(b, line_no)?;
                        (lo, hi)
                    } else {
                        let hi = parse_value_with_unit(fr, line_no)?;
                        (0.0, hi)
                    }
                } else {
                    (10.0, 500.0)
                };
                let damping = opt_arg_f64(&map, "damping|zeta", line_no)?
                    .unwrap_or(0.02);
                let points = opt_arg_f64(&map, "points|steps", line_no)?
                    .unwrap_or(50.0) as usize;
                let modes = opt_arg_f64(&map, "modes", line_no)?
                    .unwrap_or(6.0) as usize;
                Ok(SolveSpec::Harmonic {
                    freq_min_hz: f_min.max(0.0),
                    freq_max_hz: f_max.max(f_min + 1.0),
                    damping_ratio: damping.clamp(1e-4, 0.99),
                    num_points: points.max(5),
                    num_modes: modes.max(1),
                })
            }
            "transient_dynamic" | "transient_structural" | "dynamic" | "newmark" | "impact" => {
                parse_transient_dynamic_spec(&map, line_no)
            }
            "random_vibration" | "psd" | "random_vib" => parse_random_vib_spec(&map, line_no),
            "spectrum" | "response_spectrum" | "srs" => parse_spectrum_spec(&map, line_no),
            "acoustic" | "helmholtz" | "cavity" | "cavity_modes" => {
                parse_acoustic_spec(&map, line_no)
            }
            "stiffness" | "compliance" | "superelement" | "port_stiffness" => {
                let port_anchor = get_anchor(&map, line_no)?;
                Ok(SolveSpec::PortStiffness { port_anchor })
            }
            "darcy" | "seepage" | "porous" => parse_darcy_spec(&map, line_no),
            "poroelastic" | "biot" | "consolidation" => parse_poroelastic_spec(&map, line_no),
            "diffusion" | "fick" | "intercalation" | "diffusion_stress" => {
                parse_diffusion_spec(&map, line_no)
            }
            "contact" | "unilateral_contact" | "al_contact" => parse_contact_spec(&map, line_no),
            "campbell" | "rotordynamics" | "critical_speed" => parse_campbell_spec(&map, line_no),
            "optimize" | "param_optimize" | "size_optimize" => {
                Ok(SolveSpec::ParamOptimize(parse_optimize_spec(&map, params, line_no)?))
            }
            "topopt" | "simp" => {
                let vf = opt_arg_f64(&map, "volume|volume_fraction", line_no)?
                    .unwrap_or(0.55);
                let iters = opt_arg_f64(&map, "iters|max_iters", line_no)?
                    .unwrap_or(26.0) as usize;
                Ok(SolveSpec::TopOpt {
                    volume_fraction: vf,
                    max_iters: iters,
                })
            }
            other => Err(parse_err_val(line_no, "unknown solve mode", other)),
        }
}

#[inline(never)]
fn parse_random_vib_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<SolveSpec> {
    let damping = opt_arg_f64(map, "damping|zeta", line_no)?.unwrap_or(0.02);
    let duration_s = if let Some(h) = opt_arg_f64(map, "duration_h|hours", line_no)? {
        h * 3600.0
    } else if let Some(raw) = map.get("duration").or_else(|| map.get("time")) {
        let t = raw.trim();
        if let Some(h_s) = t.strip_suffix("hr").or_else(|| t.strip_suffix('h')) {
            parse_value_with_unit(h_s, line_no)? * 3600.0
        } else {
            parse_value_with_unit(t, line_no)?
        }
    } else {
        600.0
    };
    let modes = opt_arg_f64(map, "modes", line_no)?.unwrap_or(8.0) as usize;
    let fos = opt_arg_f64(map, "safety_factor|fos", line_no)?.unwrap_or(1.5);
    let excitation_dir = if let Some(d_str) = map.get("dir").or_else(|| map.get("direction")) {
        parse_vec3_expr(d_str, line_no)?
    } else if let Some(ax_str) = map.get("axis") {
        match unquote(ax_str)
            .unwrap_or_else(|| ax_str.clone())
            .to_ascii_lowercase()
            .as_str()
        {
            "x" | "+x" => Vec3::new(1.0, 0.0, 0.0),
            "-x" => Vec3::new(-1.0, 0.0, 0.0),
            "z" | "+z" => Vec3::new(0.0, 0.0, 1.0),
            "-z" => Vec3::new(0.0, 0.0, -1.0),
            "-y" => Vec3::new(0.0, -1.0, 0.0),
            _ => Vec3::new(0.0, 1.0, 0.0),
        }
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let psd_curve = if let Some(psd_str) = map.get("psd").or_else(|| map.get("points")) {
        let norm = unquote(psd_str)
            .unwrap_or_else(|| psd_str.clone())
            .to_ascii_lowercase();
        if norm == "gevs" || norm == "nasa_gevs" {
            nasa_gevs_psd()
        } else {
            parse_psd_curve_expr(psd_str, line_no)?
        }
    } else {
        nasa_gevs_psd()
    };
    Ok(SolveSpec::RandomVibration {
        psd_curve,
        excitation_dir,
        damping_ratio: damping.clamp(1e-4, 0.99),
        duration_s: duration_s.max(1.0),
        num_modes: modes.max(1),
        target_fos: fos,
    })
}

fn parse_hyperelastic_spec(
    map: &ArgMap,
    force_mr: bool,
    line_no: usize,
) -> Result<SolveSpec> {
    let steps = opt_arg_f64(map, "steps", line_no)?
        .unwrap_or(10.0) as usize;
    let fos = opt_arg_f64(map, "safety_factor|fos", line_no)?
        .unwrap_or(2.0);
    let c10_override = opt_arg_f64(map, "c10", line_no)?;
    let c01_override = opt_arg_f64(map, "c01", line_no)?;
    let model_str = map
        .get("model")
        .or_else(|| map.get("law"))
        .map(|s| unquote(s).unwrap_or_else(|| s.clone()).to_ascii_lowercase());
    let is_mr = force_mr
        || matches!(model_str.as_deref(), Some("mooney_rivlin" | "mooney-rivlin" | "mr"))
        || c10_override.is_some()
        || c01_override.is_some();
    let mut lambda_override = opt_arg_f64(map, "lambda|lam|lambda_eff", line_no)?;
    let constitutive = if is_mr {
        if lambda_override.is_none() {
            if let Some(kappa) = opt_arg_f64(map, "kappa|bulk_modulus", line_no)? {
                let c10_est = c10_override.unwrap_or(0.0);
                let c01_est = c01_override.unwrap_or(0.0);
                let mu0 = 2.0 * (c10_est + c01_est);
                lambda_override = Some((kappa - (2.0 / 3.0) * mu0 - 4.0 * c01_est).max(1e3));
            }
        }
        ConstitutiveModel::MooneyRivlin {
            c10_override,
            c01_override,
            lambda_override,
        }
    } else {
        let mu_override = opt_arg_f64(map, "mu|g|shear_modulus", line_no)?;
        if lambda_override.is_none() {
            if let (Some(kappa), Some(mu)) = (opt_arg_f64(map, "kappa|bulk_modulus", line_no)?, mu_override) {
                lambda_override = Some((kappa - (2.0 / 3.0) * mu).max(1e3));
            }
        }
        ConstitutiveModel::NeoHookean {
            mu_override,
            lambda_override,
        }
    };
    Ok(SolveSpec::NonlinearStatic {
        steps: steps.max(1),
        target_fos: fos,
        constitutive,
    })
}

#[inline(never)]
fn parse_thermal_shock_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<SolveSpec> {
    let duration_s = opt_arg_f64(map, "duration|time|t_end", line_no)?.unwrap_or(5.0);
    let num_steps = opt_arg_f64(map, "steps|n", line_no)?.unwrap_or(20.0) as usize;
    let initial_temp_c = opt_arg_f64(map, "initial_temp|t0|t_init", line_no)?.unwrap_or(200.0);
    let ref_temp_c = opt_arg_f64(map, "ref_temp|t_ref", line_no)?.unwrap_or(initial_temp_c);
    let theta = opt_arg_f64(map, "theta", line_no)?.unwrap_or(1.0);
    let target_fos = opt_arg_f64(map, "safety_factor|fos", line_no)?.unwrap_or(1.5);
    let kx = opt_arg_f64(map, "kx", line_no)?;
    let ky = opt_arg_f64(map, "ky", line_no)?;
    let kz = opt_arg_f64(map, "kz", line_no)?;
    let k_xyz_override = if kx.is_some() || ky.is_some() || kz.is_some() {
        let k0 = kx.or(ky).or(kz).unwrap_or(10.0);
        Some([kx.unwrap_or(k0), ky.unwrap_or(k0), kz.unwrap_or(k0)])
    } else {
        None
    };
    Ok(SolveSpec::ThermalShock {
        duration_s: duration_s.max(1e-6),
        num_steps: num_steps.max(1),
        initial_temp_c,
        ref_temp_c,
        theta: theta.clamp(0.5, 1.0),
        target_fos,
        k_xyz_override,
    })
}

#[inline(never)]
fn parse_piezo_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<SolveSpec> {
    let poling = if let Some(p_raw) = map.get("poling").or_else(|| map.get("axis")) {
        let s = unquote(p_raw).unwrap_or_else(|| p_raw.clone());
        PolingAxis::parse(&s).ok_or_else(|| {
            parse_err_val(
                line_no,
                "unknown piezo poling axis (expected x, -x, y, -y, z, -z)",
                &s,
            )
        })?
    } else {
        PolingAxis::Z
    };
    let d33_override = opt_arg_f64(map, "d33", line_no)?;
    let d31_override = opt_arg_f64(map, "d31", line_no)?;
    let d15_override = opt_arg_f64(map, "d15", line_no)?;
    let eps_r_override = opt_arg_f64(map, "eps_r|permittivity", line_no)?;
    let target_fos = opt_arg_f64(map, "safety_factor|fos", line_no)?.unwrap_or(2.0);
    Ok(SolveSpec::Piezo {
        poling,
        d33_override,
        d31_override,
        d15_override,
        eps_r_override,
        target_fos,
    })
}

#[inline(never)]
fn parse_campbell_spec(map: &ArgMap, line_no: usize) -> Result<SolveSpec> {
    let axis = if let Some(ax_str) = map.get("axis") {
        parse_vec3_expr(ax_str, line_no)?
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let origin = if let Some(o_str) = map.get("origin").or_else(|| map.get("center")) {
        parse_vec3_expr(o_str, line_no)?
    } else {
        Vec3::ZERO
    };
    let rpm_min = opt_arg_f64(map, "rpm_min|min_rpm", line_no)?.unwrap_or(0.0);
    let rpm_max = opt_arg_f64(map, "rpm_max|max_rpm|rpm", line_no)?.unwrap_or(30_000.0);
    let steps = opt_arg_f64(map, "steps|n", line_no)?.unwrap_or(6.0) as usize;
    let num_modes = opt_arg_f64(map, "modes", line_no)?.unwrap_or(4.0) as usize;
    let operating_rpm = opt_arg_f64(map, "operating_rpm|op_rpm|cruise_rpm", line_no)?;
    let include_stress_stiffening = map
        .get("stress_stiffening")
        .map(|s| !s.eq_ignore_ascii_case("false") && s != "0")
        .unwrap_or(true);
    let include_spin_softening = map
        .get("spin_softening")
        .map(|s| !s.eq_ignore_ascii_case("false") && s != "0")
        .unwrap_or(true);
    Ok(SolveSpec::Campbell {
        axis,
        origin,
        rpm_min: rpm_min.max(0.0),
        rpm_max: rpm_max.max(rpm_min + 1.0),
        steps: steps.max(2),
        num_modes: num_modes.max(1),
        operating_rpm,
        include_stress_stiffening,
        include_spin_softening,
    })
}

fn parse_acoustic_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<SolveSpec> {
    let modes = opt_arg_f64(map, "modes|n", line_no)?.unwrap_or(6.0) as usize;
    let (mut c_sound, mut medium) = (343.0_f64, "air".to_string());
    if let Some(m_raw) = map.get("medium").or_else(|| map.get("fluid")) {
        let m_clean = unquote(m_raw).unwrap_or_else(|| m_raw.clone());
        if let Some((c_preset, name)) = acoustic_medium_speed(&m_clean) {
            c_sound = c_preset;
            medium = name.to_string();
        } else {
            return Err(parse_err_line(
                line_no,
                "unknown acoustic medium (expected air, water, seawater, helium, co2, hydrogen)",
            ));
        }
    }
    if let Some(c_ov) = opt_arg_f64(map, "c|speed|speed_of_sound", line_no)? {
        c_sound = c_ov;
        if map.get("medium").is_none() && map.get("fluid").is_none() {
            medium = if (c_ov - 343.0).abs() < 1e-3 {
                "air".into()
            } else {
                "custom".into()
            };
        }
    }
    Ok(SolveSpec::Acoustic {
        num_modes: modes.max(1),
        speed_of_sound_m_s: c_sound,
        medium,
    })
}

fn parse_darcy_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<SolveSpec> {
    let (mut perm, mut medium) = (1.0e-12_f64, "sandstone".to_string());
    if let Some(m_raw) = map.get("medium").or_else(|| map.get("porous")) {
        let m_clean = unquote(m_raw).unwrap_or_else(|| m_raw.clone());
        if let Some((k_p, name)) = darcy_medium_permeability(&m_clean) {
            perm = k_p;
            medium = name.to_string();
        } else {
            return Err(parse_err_line(
                line_no,
                "unknown porous medium (expected gravel, sandstone, sintered_bronze, carbon_gdl, concrete, clay)",
            ));
        }
    }
    if let Some(k_ov) = opt_arg_f64(map, "permeability|k|kappa", line_no)? {
        perm = k_ov;
        if map.get("medium").is_none() && map.get("porous").is_none() {
            medium = "custom".into();
        }
    }
    let visc = opt_arg_f64(map, "viscosity|mu", line_no)?.unwrap_or(1.002e-3);
    let ic = opt_arg_f64(map, "critical_gradient|ic", line_no)?.unwrap_or(1.0);
    Ok(SolveSpec::Darcy {
        permeability_m2: perm,
        viscosity_pa_s: visc,
        medium,
        critical_gradient: ic,
    })
}

#[inline(never)]
fn parse_poroelastic_spec(map: &ArgMap, line_no: usize) -> Result<SolveSpec> {
    let SolveSpec::Darcy {
        permeability_m2,
        viscosity_pa_s,
        medium,
        ..
    } = parse_darcy_spec(map, line_no)?
    else {
        return Err(parse_err_line(line_no, "invalid poroelastic darcy spec"));
    };
    let biot_alpha = opt_arg_f64(map, "biot_alpha|alpha_b|biot|alpha", line_no)?.unwrap_or(0.8);
    let storage_1_pa = opt_arg_f64(map, "storage|ss|specific_storage", line_no)?;
    let duration_s = opt_arg_f64(map, "duration|time|t_end", line_no)?;
    let num_steps = opt_arg_f64(map, "steps|n", line_no)?.unwrap_or(24.0) as usize;
    let initial_pressure_pa = opt_arg_f64(map, "initial_pressure|p0|p_init", line_no)?;
    let drainage_length_m = opt_arg_f64(map, "drainage_length|hd|h_d", line_no)?;
    let target_fos = opt_arg_f64(map, "safety_factor|fos", line_no)?.unwrap_or(2.0);
    Ok(SolveSpec::Poroelastic {
        biot_alpha,
        permeability_m2,
        viscosity_pa_s,
        medium,
        storage_1_pa,
        duration_s,
        num_steps: num_steps.max(4),
        initial_pressure_pa,
        drainage_length_m,
        target_fos,
    })
}

#[inline(never)]
fn parse_diffusion_spec(map: &ArgMap, line_no: usize) -> Result<SolveSpec> {
    let diffusivity_m2_s = opt_arg_f64(map, "diffusivity|d|diff", line_no)?.unwrap_or(1e-10);
    let swelling_coeff = opt_arg_f64(map, "swelling|beta|omega|expansion", line_no)?.unwrap_or(0.05);
    let ref_conc = opt_arg_f64(map, "ref|c_ref|ref_conc", line_no)?.unwrap_or(0.0);
    let initial_conc = opt_arg_f64(map, "initial|c0|init|initial_conc", line_no)?.unwrap_or(0.0);
    let duration_s = opt_arg_f64(map, "duration|time|t_end", line_no)?;
    let num_steps = opt_arg_f64(map, "steps|n", line_no)?.unwrap_or(20.0) as usize;
    let target_fos = opt_arg_f64(map, "safety_factor|fos", line_no)?.unwrap_or(1.5);
    Ok(SolveSpec::Diffusion {
        diffusivity_m2_s,
        swelling_coeff,
        ref_conc,
        initial_conc,
        duration_s,
        num_steps: num_steps.max(4),
        target_fos,
    })
}

#[inline(never)]
fn parse_contact_spec(map: &ArgMap, line_no: usize) -> Result<SolveSpec> {
    let penalty_factor = opt_arg_f64(map, "penalty|penalty_factor|kp", line_no)?.unwrap_or(1000.0);
    let max_iters = opt_arg_f64(map, "max_iters|iters|steps", line_no)?.unwrap_or(40.0) as usize;
    let penetration_tol_m = opt_arg_f64(map, "tol|penetration_tol|tolerance", line_no)?.unwrap_or(1e-11);
    let target_fos = opt_arg_f64(map, "safety_factor|fos", line_no)?.unwrap_or(2.0);
    Ok(SolveSpec::Contact {
        penalty_factor: penalty_factor.max(10.0),
        max_iters: max_iters.max(1),
        penetration_tol_m: penetration_tol_m.max(1e-14),
        target_fos,
    })
}

#[inline(never)]
fn parse_optimize_spec(
    map: &ArgMap,
    params: &[DslParam],
    line_no: usize,
) -> Result<ParamOptConfig> {
    let vars_raw = map
        .get("vars")
        .or_else(|| map.get("params"))
        .or_else(|| map.get("variables"))
        .ok_or_else(|| {
            parse_err_line(
                line_no,
                "optimize(...) requires vars=[name: min..max, ...]",
            )
        })?;
    let inner = vars_raw
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(vars_raw.trim());
    let mut vars = Vec::new();
    for item in split_top_level_commas(inner) {
        let item = item.trim();
        if item.is_empty() {
            continue;
        }
        let (vname_raw, range_raw) = item
            .split_once(':')
            .or_else(|| item.split_once('='))
            .ok_or_else(|| {
                parse_err_line(line_no, "expected `name: min..max` inside optimize vars=[...]")
            })?;
        let vname = vname_raw.trim().to_string();
        let (lo_s, hi_s) = range_raw
            .trim()
            .split_once("..")
            .ok_or_else(|| parse_err_line(line_no, "expected `min..max` range in optimize vars"))?;
        let param_unit = params
            .iter()
            .find(|p| p.name == vname)
            .map(|p| p.unit_suffix.clone())
            .unwrap_or_default();
        let unit_scale = |u: &str| -> f64 {
            match u {
                "mm" => 1e-3,
                "cm" => 1e-2,
                "um" => 1e-6,
                _ => 1.0,
            }
        };
        let parse_bound = |bs: &str| -> Result<f64> {
            let (raw_v, bu) = split_num_and_unit_str(bs)
                .ok_or_else(|| parse_err_line(line_no, "invalid bound number in optimize vars"))?;
            if bu.is_empty() || bu == param_unit {
                Ok(raw_v)
            } else {
                let si = parse_value_with_unit(bs, line_no)?;
                Ok(si / unit_scale(&param_unit))
            }
        };
        let lo = parse_bound(lo_s)?;
        let hi = parse_bound(hi_s)?;
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(parse_err_line(
                line_no,
                "optimize variable upper bound must be strictly greater than lower bound",
            ));
        }
        vars.push(ParamOptVar {
            name: vname,
            min_val: lo,
            max_val: hi,
            unit_suffix: param_unit,
        });
    }
    if vars.is_empty() || vars.len() > 4 {
        return Err(parse_err_line(
            line_no,
            "optimize(...) requires 1 to 4 variables in vars=[...]",
        ));
    }

    let objective = map
        .get("objective")
        .or_else(|| map.get("obj"))
        .map(|s| unquote(s).unwrap_or_else(|| s.clone()).to_ascii_lowercase())
        .unwrap_or_else(|| "min_mass".into());
    let min_fos = opt_arg_f64(map, "min_fos|fos|safety_factor", line_no)?
        .unwrap_or(2.0)
        .max(0.1);
    let max_disp_mm = if let Some(ds) = map.get("max_disp").or_else(|| map.get("max_disp_mm")) {
        let trimmed = ds.trim();
        let has_unit = trimmed
            .bytes()
            .any(|b| b.is_ascii_alphabetic() && b != b'e' && b != b'E');
        let v = parse_value_with_unit(trimmed, line_no)?;
        Some(if has_unit { v * 1e3 } else { v })
    } else {
        None
    };
    let min_freq_hz = opt_arg_f64(map, "min_freq|min_freq_hz|freq", line_no)?;
    let max_evals = opt_arg_f64(map, "max_evals|evals|budget", line_no)?
        .unwrap_or(24.0) as usize;

    Ok(ParamOptConfig {
        vars,
        objective,
        min_fos,
        max_disp_mm,
        min_freq_hz,
        max_evals: max_evals.clamp(4, 120),
    })
}

#[inline(never)]
fn parse_pair_list_expr(
    s: &str,
    line_no: usize,
    strip_g: bool,
    min_len: usize,
) -> Result<Vec<(f64, f64)>> {
    let inner = s
        .trim()
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| parse_err_line(line_no, "expected list of (x, y) pairs [...]"))?;
    let mut pts = Vec::new();
    for item in split_top_level_commas(inner) {
        let t = item.trim();
        let pair = t
            .strip_prefix('(')
            .and_then(|r| r.strip_suffix(')'))
            .or_else(|| t.strip_prefix('[').and_then(|r| r.strip_suffix(']')))
            .ok_or_else(|| parse_err_line(line_no, "expected (x, y) or [x, y] pair"))?;
        let parts = split_top_level_commas(pair);
        if parts.len() != 2 {
            return Err(parse_err_line(line_no, "pair must have exactly 2 values"));
        }
        let x = parse_value_with_unit(parts[0], line_no)?;
        let raw_y = parts[1].trim();
        let clean_y = if strip_g {
            raw_y
                .strip_suffix('g')
                .or_else(|| raw_y.strip_suffix('G'))
                .unwrap_or(raw_y)
                .trim()
        } else {
            raw_y
        };
        let y = parse_value_with_unit(clean_y, line_no)?;
        pts.push((x, y));
    }
    if pts.len() < min_len {
        return Err(parse_err_line(line_no, "insufficient curve breakpoints"));
    }
    Ok(pts)
}

fn parse_psd_curve_expr(s: &str, line_no: usize) -> Result<Vec<PsdPoint>> {
    Ok(parse_pair_list_expr(s, line_no, false, 2)?
        .into_iter()
        .map(|(freq_hz, g2_per_hz)| PsdPoint { freq_hz, g2_per_hz })
        .collect())
}

fn parse_box6_expr(s: &str, line_no: usize) -> Result<(Vec3, Vec3)> {
    let t = s.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| parse_err_val(line_no, "expected [x0,y0,z0, x1,y1,z1] box", s))?;
    let parts = split_top_level_commas(inner);
    if parts.len() != 6 {
        return Err(parse_err_line(line_no, "box region requires 6 coordinates"));
    }
    let vals: Vec<f64> = parts
        .iter()
        .map(|p| parse_value_with_unit(p, line_no))
        .collect::<Result<_>>()?;
    match vals.as_slice() {
        &[x0, y0, z0, x1, y1, z1] => Ok((Vec3::new(x0, y0, z0), Vec3::new(x1, y1, z1))),
        _ => Err(parse_err_line(line_no, "box region requires 6 coordinates")),
    }
}

fn parse_vec3_expr(s: &str, line_no: usize) -> Result<Vec3> {
    let t = s.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| parse_err_val(line_no, "expected [x, y, z] vector", s))?;
    let parts = split_top_level_commas(inner);
    if parts.len() != 3 {
        return Err(parse_err_line(line_no, "vector must have 3 components"));
    }
    Ok(Vec3::new(
        parse_value_with_unit(parts[0], line_no)?,
        parse_value_with_unit(parts[1], line_no)?,
        parse_value_with_unit(parts[2], line_no)?,
    ))
}

/// Parse a 3-component vector where any axis may be `_`, `free`, `null`, or `none` (unconstrained).
fn parse_optional_vec3_expr(s: &str, line_no: usize) -> Result<([bool; 3], [f64; 3])> {
    let t = s.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| parse_err_val(line_no, "expected [dx, dy, dz] displacement vector", s))?;
    let parts = split_top_level_commas(inner);
    if parts.len() != 3 {
        return Err(parse_err_line(line_no, "displacement vector must have 3 components"));
    }
    let mut mask = [false; 3];
    let mut vals = [0.0; 3];
    for (ax, part) in parts.iter().enumerate() {
        let p = part.trim();
        let lower = p.to_ascii_lowercase();
        if matches!(lower.as_str(), "_" | "free" | "null" | "none") {
            mask[ax] = false;
            vals[ax] = 0.0;
        } else {
            mask[ax] = true;
            vals[ax] = parse_value_with_unit(p, line_no)?;
        }
    }
    if !mask.iter().any(|&b| b) {
        return Err(parse_err_line(line_no, "disp() must constrain at least one axis"));
    }
    Ok((mask, vals))
}

/// Instant pre-solve diagnostics for a `.vgt` DSL model (no meshing or FEA solve executed).
#[derive(Debug, Clone)]
pub struct DslDiagnostics {
    pub name: String,
    pub geometry_kind: String,
    pub geometry_source: String,
    pub bbox_mm: Option<[f64; 3]>,
    pub element_kind: String,
    pub cell_size_mm: f64,
    pub surface_snap: bool,
    pub estimated_elements: usize,
    pub estimated_nodes: usize,
    pub estimated_dofs: usize,
    pub estimated_ram_mb: f64,
    pub material_id: String,
    pub is_orthotropic: bool,
    pub orientation_deg: [f64; 3],
    pub region_materials: Vec<String>,
    pub solver_kind: String,
    pub boundary_conditions: Vec<String>,
    pub loads: Vec<String>,
    pub loadcases: Vec<String>,
    pub scl_count: usize,
    pub has_fatigue: bool,
    pub has_adaptive: bool,
    pub line_count: usize,
    pub token_count: usize,
    pub byte_count: usize,
}

impl DslDiagnostics {
    pub fn to_json(&self) -> JsonValue {
        use std::collections::BTreeMap;
        let str_arr = |v: &[String]| -> JsonValue {
            JsonValue::Array(v.iter().map(|s| JsonValue::String(s.clone())).collect())
        };
        let mut root = BTreeMap::new();
        j_str(&mut root, "schema", "voigt.inspect.v1");
        j_str(&mut root, "name", &self.name);

        let mut geom = BTreeMap::new();
        j_str(&mut geom, "kind", &self.geometry_kind);
        j_str(&mut geom, "source", &self.geometry_source);
        if let Some(bb) = self.bbox_mm {
            j_val(
                &mut geom,
                "bbox_mm",
                JsonValue::Array(bb.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
        }
        j_val(&mut root, "geometry", JsonValue::Object(geom));

        let mut mesh = BTreeMap::new();
        j_str(&mut mesh, "element_kind", &self.element_kind);
        j_num(&mut mesh, "cell_size_mm", self.cell_size_mm);
        j_bool(&mut mesh, "surface_snap", self.surface_snap);
        j_num(&mut mesh, "estimated_elements", self.estimated_elements as f64);
        j_num(&mut mesh, "estimated_nodes", self.estimated_nodes as f64);
        j_num(&mut mesh, "estimated_dofs", self.estimated_dofs as f64);
        j_num(&mut mesh, "estimated_ram_mb", self.estimated_ram_mb);
        j_val(&mut root, "mesh", JsonValue::Object(mesh));

        let mut mat = BTreeMap::new();
        j_str(&mut mat, "id", &self.material_id);
        j_bool(&mut mat, "orthotropic", self.is_orthotropic);
        j_val(
            &mut mat,
            "orientation_deg",
            JsonValue::Array(
                self.orientation_deg
                    .iter()
                    .map(|&v| JsonValue::Number(v))
                    .collect(),
            ),
        );
        j_val(&mut mat, "region_materials", str_arr(&self.region_materials));
        j_val(&mut root, "material", JsonValue::Object(mat));

        j_str(&mut root, "solver", &self.solver_kind);
        j_val(&mut root, "boundary_conditions", str_arr(&self.boundary_conditions));
        j_val(&mut root, "loads", str_arr(&self.loads));
        j_val(&mut root, "loadcases", str_arr(&self.loadcases));

        let mut cfg = BTreeMap::new();
        j_num(&mut cfg, "scl_count", self.scl_count as f64);
        j_bool(&mut cfg, "fatigue", self.has_fatigue);
        j_bool(&mut cfg, "adaptive", self.has_adaptive);
        j_val(&mut root, "analysis_options", JsonValue::Object(cfg));

        let mut src = BTreeMap::new();
        j_num(&mut src, "lines", self.line_count as f64);
        j_num(&mut src, "tokens", self.token_count as f64);
        j_num(&mut src, "bytes", self.byte_count as f64);
        j_val(&mut root, "source", JsonValue::Object(src));

        JsonValue::Object(root)
    }
}

/// Inspect a `.vgt` DSL script in milliseconds without meshing or solving.
pub fn inspect_dsl(dsl_text: &str, _base_dir: Option<&Path>) -> Result<DslDiagnostics> {
    let spec = parse_dsl(dsl_text)?;
    let mat = lookup_material(&spec.material_id)?;
    let is_ortho_mat = mat.orthotropic.is_some() || spec.laminate.is_some();
    let (geometry_kind, geometry_source, bbox_m) = match &spec.geometry {
        GeometrySpec::BuiltinPart(p) => {
            let sz = builtin_part(p).ok().map(|bp| bp.bbox.size());
            ("builtin_part".to_string(), p.clone(), sz)
        }
        GeometrySpec::Box { size } => (
            "box".to_string(),
            format!(
                "{:.2}x{:.2}x{:.2}mm",
                size.x * 1e3,
                size.y * 1e3,
                size.z * 1e3
            ),
            Some(*size),
        ),
        GeometrySpec::StlFile(f) => ("stl".to_string(), f.clone(), None),
        GeometrySpec::ObjFile(f) => ("obj".to_string(), f.clone(), None),
        GeometrySpec::StepFile(f) => ("step".to_string(), f.clone(), None),
        GeometrySpec::BaryScene(f) => ("bary".to_string(), f.clone(), None),
    };

    let cell_m = if spec.cell_size_m > 0.0 {
        spec.cell_size_m
    } else if let Some(sz) = bbox_m {
        (sz.x.max(sz.y).max(sz.z) / 14.0).max(1e-4)
    } else {
        0.005
    };
    let (est_elems, est_nodes) = if let Some(sz) = bbox_m {
        let nx = ((sz.x / cell_m).round() as usize).max(1);
        let ny = ((sz.y / cell_m).round() as usize).max(1);
        let nz = ((sz.z / cell_m).round() as usize).max(1);
        let cells = nx.saturating_mul(ny).saturating_mul(nz);
        let grid_nodes = (nx + 1).saturating_mul(ny + 1).saturating_mul(nz + 1);
        match spec.element_kind {
            ElementKind::Hex8 => (cells, grid_nodes),
            ElementKind::Tet4 => (cells.saturating_mul(5), grid_nodes),
            ElementKind::Tet10 => (cells.saturating_mul(5), grid_nodes.saturating_mul(4)),
        }
    } else {
        (0, 0)
    };
    let dofs_per_node = match spec.solve {
        SolveSpec::Thermal => 1usize,
        _ => 3usize,
    };
    let est_dofs = est_nodes.saturating_mul(dofs_per_node);
    // Empirical AMG-PCG / Skyline working set footprint (~4.5 KB/DOF + 8 MB base overhead)
    let est_ram_mb = if est_dofs > 0 {
        ((est_dofs as f64 * 4.5e-3) + 8.0).round()
    } else {
        0.0
    };

    let element_kind = match spec.element_kind {
        ElementKind::Hex8 => "hex8",
        ElementKind::Tet4 => "tet4",
        ElementKind::Tet10 => "tet10",
    }
    .to_string();

    let solver_kind = match &spec.solve {
        SolveSpec::Static { .. } if !spec.loadcases.is_empty() => "static_loadcase_envelope",
        SolveSpec::Static { .. } => "static",
        SolveSpec::NonlinearStatic { constitutive, .. } => match constitutive {
            ConstitutiveModel::NeoHookean { .. } | ConstitutiveModel::MooneyRivlin { .. } => {
                "hyperelastic"
            }
            ConstitutiveModel::SaintVenantKirchhoff => "nonlinear_static",
        },
        SolveSpec::Plastic { .. } => "plastic",
        SolveSpec::Creep { .. } => "creep",
        SolveSpec::Thermal => "thermal",
        SolveSpec::ThermoElastic { .. } => "thermo_elastic",
        SolveSpec::ThermalShock { .. } => "thermal_shock",
        SolveSpec::JouleHeating { .. } => "joule_heating",
        SolveSpec::Piezo { .. } => "piezoelectric",
        SolveSpec::Modal { .. } => "modal",
        SolveSpec::PrestressedModal { .. } => "prestressed_modal",
        SolveSpec::Campbell { .. } => "campbell",
        SolveSpec::Acoustic { .. } => "acoustic",
        SolveSpec::PortStiffness { .. } => "port_stiffness",
        SolveSpec::Darcy { .. } => "darcy_seepage",
        SolveSpec::Poroelastic { .. } => "poroelastic",
        SolveSpec::Diffusion { .. } => "diffusion_stress",
        SolveSpec::Contact { .. } => "unilateral_contact",
        SolveSpec::Harmonic { .. } => "harmonic",
        SolveSpec::TransientDynamic { .. } => "transient_dynamic",
        SolveSpec::RandomVibration { .. } => "random_vibration",
        SolveSpec::ResponseSpectrum { .. } => "response_spectrum",
        SolveSpec::TopOpt { .. } => "topopt",
        SolveSpec::ParamOptimize(_) => "param_optimize",
    }
    .to_string();

    let mut bcs = Vec::new();
    let mut loads = Vec::new();
    let tag_anchor = |k: &str, a: &str| -> String {
        let mut s = String::with_capacity(k.len() + a.len() + 2);
        s.push_str(k);
        s.push('(');
        s.push_str(a);
        s.push(')');
        s
    };
    let tag_axes = |k: &str, a: &str, axes: &[bool; 3]| -> String {
        let mut s = String::with_capacity(k.len() + a.len() + 6);
        s.push_str(k);
        s.push('(');
        s.push_str(a);
        s.push(':');
        for (&on, ch) in axes.iter().zip(['x', 'y', 'z']) {
            if on {
                s.push(ch);
            }
        }
        s.push(')');
        s
    };
    for stmt in &spec.statements {
        match stmt {
            DslStatement::Fix { anchor, axes } => bcs.push(tag_axes("fix", anchor, axes)),
            DslStatement::PrescribedDisp { anchor, axes, .. } => {
                bcs.push(tag_axes("disp", anchor, axes))
            }
            DslStatement::CompressionSupport { anchor, .. } => {
                bcs.push(tag_anchor("compression_only", anchor))
            }
            DslStatement::ContactPlane { name, anchor, .. } => {
                let lbl = if !name.is_empty() {
                    name.as_str()
                } else {
                    anchor.as_deref().unwrap_or("plane")
                };
                bcs.push(tag_anchor("contact_plane", lbl))
            }
            DslStatement::Foundation { anchor, .. } => bcs.push(tag_anchor("foundation", anchor)),
            DslStatement::FixedTemp { anchor, temp_c } => {
                bcs.push(format!("temp({anchor}={temp_c:.1}C)"))
            }
            DslStatement::Convection { anchor, h_w_m2k, .. } => {
                bcs.push(format!("convection({anchor},h={h_w_m2k:.1})"))
            }
            DslStatement::Radiation {
                anchor, emissivity, ..
            } => bcs.push(format!("radiation({anchor},eps={emissivity:.2})")),
            DslStatement::FixedVoltage { anchor, volts } => {
                bcs.push(format!("voltage({anchor}={volts:.4}V)"))
            }
            DslStatement::FloatingElectrode { anchor } => {
                bcs.push(tag_anchor("electrode", anchor))
            }
            DslStatement::PressureRelease { anchor } => {
                bcs.push(tag_anchor("pressure_release", anchor))
            }
            DslStatement::FluidPressure {
                anchor,
                pressure_pa,
            } => bcs.push(format!("fluid_pressure({anchor}={pressure_pa:.1}Pa)")),
            DslStatement::FlowRate { anchor, flow_m3_s } => {
                loads.push(format!("flow_rate({anchor}={:.3}L/min)", flow_m3_s * 60_000.0))
            }
            DslStatement::PermeabilityRegion { .. } => {}
            DslStatement::FixedConcentration { anchor, .. } => {
                bcs.push(tag_anchor("concentration", anchor))
            }
            DslStatement::SpeciesFlux { anchor, .. } => loads.push(tag_anchor("species_flux", anchor)),
            DslStatement::CurrentIn { anchor, amps } => {
                loads.push(format!("current({anchor}={amps:.2}A)"))
            }
            DslStatement::ForceLoad { anchor, .. } => loads.push(tag_anchor("force", anchor)),
            DslStatement::BearingLoad { anchor, .. } => loads.push(tag_anchor("bearing", anchor)),
            DslStatement::BoltPreload { anchor, .. } => {
                loads.push(tag_anchor("bolt_preload", anchor))
            }
            DslStatement::PressureLoad { anchor, .. } => loads.push(tag_anchor("pressure", anchor)),
            DslStatement::HydrostaticLoad { anchor, .. } => {
                loads.push(tag_anchor("hydrostatic", anchor))
            }
            DslStatement::Gravity(_) => loads.push("gravity".into()),
            DslStatement::Centrifugal { .. } => loads.push("centrifugal_spin".into()),
            DslStatement::HeatPower { anchor, power_w } => {
                loads.push(format!("heat_power({anchor}={power_w:.1}W)"))
            }
            DslStatement::HeatFlux { anchor, .. } => loads.push(tag_anchor("heat_flux", anchor)),
            DslStatement::PointMass { anchor, mass_kg } => {
                loads.push(format!("point_mass({anchor}={mass_kg:.3}kg)"))
            }
        }
    }

    let token_count = dsl_text
        .split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':'))
        .filter(|t| !t.is_empty())
        .count();

    Ok(DslDiagnostics {
        name: spec.name,
        geometry_kind,
        geometry_source,
        bbox_mm: bbox_m.map(|s| [s.x * 1e3, s.y * 1e3, s.z * 1e3]),
        element_kind,
        cell_size_mm: cell_m * 1e3,
        surface_snap: spec.surface_snap,
        estimated_elements: est_elems,
        estimated_nodes: est_nodes,
        estimated_dofs: est_dofs,
        estimated_ram_mb: est_ram_mb,
        material_id: spec.material_id,
        is_orthotropic: is_ortho_mat,
        orientation_deg: spec.orientation_deg,
        region_materials: spec
            .material_regions
            .iter()
            .map(|r| r.material_id.clone())
            .collect(),
        solver_kind,
        boundary_conditions: bcs,
        loads,
        loadcases: spec.loadcases.iter().map(|lc| lc.name.clone()).collect(),
        scl_count: spec.scl_lines.len(),
        has_fatigue: spec.fatigue.is_some(),
        has_adaptive: spec.adaptive.is_some(),
        line_count: dsl_text.lines().count(),
        token_count,
        byte_count: dsl_text.len(),
    })
}

/// Format `DslDiagnostics` as pretty JSON string (`voigt.inspect.v1`).
pub fn format_dsl_diagnostics_json(diag: &DslDiagnostics) -> String {
    diag.to_json().to_json_pretty()
}

fn parse_laminate_spec(
    args: &ArgMap,
    line_no: usize,
) -> Result<LaminateSpec> {
    let base_raw = args
        .get("base")
        .or_else(|| args.get("material"))
        .or_else(|| args.get("ply"))
        .ok_or_else(|| {
            parse_err_line(line_no, "laminate() requires base=<material_id> (e.g. CFRP_T300)")
        })?;
    let base_material_id = unquote(base_raw).unwrap_or_else(|| base_raw.clone());

    let ang_raw = args
        .get("angles")
        .or_else(|| args.get("layup"))
        .or_else(|| args.get("stack"))
        .ok_or_else(|| parse_err_line(line_no, "laminate() requires angles=[0, 45, -45, 90]"))?;
    let t = ang_raw.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| parse_err_val(line_no, "laminate angles must be a bracketed list [...]", ang_raw))?;
    let mut angles_deg = Vec::new();
    for part in split_top_level_commas(inner) {
        angles_deg.push(parse_value_with_unit(part, line_no)?);
    }
    if angles_deg.is_empty() {
        return Err(parse_err_line(line_no, "laminate angles list cannot be empty"));
    }

    let symmetric = args
        .get("symmetric")
        .or_else(|| args.get("sym"))
        .map(|s| s.eq_ignore_ascii_case("true") || s == "1")
        .unwrap_or(true);

    let ply_thickness_m = if let Some(pt_str) = args
        .get("ply_thickness")
        .or_else(|| args.get("thickness"))
        .or_else(|| args.get("t_ply"))
    {
        let trimmed = pt_str.trim();
        let has_unit = trimmed
            .bytes()
            .any(|b| b.is_ascii_alphabetic() && b != b'e' && b != b'E');
        let val = parse_value_with_unit(trimmed, line_no)?;
        // Bare ply thickness like `0.125` (> 10 mm in meters) is universally specified in millimeters
        if !has_unit && val > 0.01 {
            val * 1e-3
        } else {
            val
        }
    } else {
        0.125e-3
    };

    Ok(LaminateSpec {
        base_material_id,
        angles_deg,
        symmetric,
        ply_thickness_m,
    })
}

fn parse_spectrum_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<SolveSpec> {
    let damping = opt_arg_f64(map, "damping|zeta", line_no)?
        .unwrap_or(0.05);
    let modes = opt_arg_f64(map, "modes", line_no)?
        .unwrap_or(8.0) as usize;
    let fos = opt_arg_f64(map, "safety_factor|fos", line_no)?
        .unwrap_or(1.5);
    let method = match map
        .get("method")
        .or_else(|| map.get("combine"))
        .map(|s| unquote(s).unwrap_or_else(|| s.clone()).to_ascii_lowercase())
        .unwrap_or_else(|| "cqc".into())
        .as_str()
    {
        "srss" => SpectrumCombination::Srss,
        "cqc" => SpectrumCombination::Cqc,
        other => {
            return Err(parse_err_val(
                line_no,
                "unknown spectrum combination method (expected cqc or srss)",
                other,
            ));
        }
    };
    let excitation_dir = if let Some(d_str) = map.get("dir").or_else(|| map.get("direction")) {
        parse_vec3_expr(d_str, line_no)?
    } else if let Some(ax_str) = map.get("axis") {
        match unquote(ax_str)
            .unwrap_or_else(|| ax_str.clone())
            .to_ascii_lowercase()
            .as_str()
        {
            "x" | "+x" => Vec3::new(1.0, 0.0, 0.0),
            "-x" => Vec3::new(-1.0, 0.0, 0.0),
            "y" | "+y" => Vec3::new(0.0, 1.0, 0.0),
            "-y" => Vec3::new(0.0, -1.0, 0.0),
            "-z" => Vec3::new(0.0, 0.0, -1.0),
            _ => Vec3::new(0.0, 0.0, 1.0),
        }
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };

    let spectrum = if let Some(pts_str) = map.get("points").or_else(|| map.get("curve")) {
        parse_spectrum_points_expr(pts_str, line_no)?
    } else {
        // Default flat 1.0g seismic/shock spectrum if points omitted
        vec![
            SpectrumPoint {
                freq_hz: 1.0,
                accel_g: 1.0,
            },
            SpectrumPoint {
                freq_hz: 1000.0,
                accel_g: 1.0,
            },
        ]
    };

    Ok(SolveSpec::ResponseSpectrum {
        spectrum,
        excitation_dir,
        damping_ratio: damping.clamp(1e-4, 0.99),
        method,
        num_modes: modes.max(1),
        target_fos: fos,
    })
}

fn parse_spectrum_points_expr(s: &str, line_no: usize) -> Result<Vec<SpectrumPoint>> {
    Ok(parse_pair_list_expr(s, line_no, true, 1)?
        .into_iter()
        .map(|(freq_hz, accel_g)| SpectrumPoint { freq_hz, accel_g })
        .collect())
}

fn parse_fracture_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<FractureSpec> {
    let crack_type = match map
        .get("type")
        .or_else(|| map.get("crack"))
        .or_else(|| map.get("mode"))
        .map(|s| unquote(s).unwrap_or_else(|| s.clone()).to_ascii_lowercase())
        .unwrap_or_else(|| "edge".into())
        .as_str()
    {
        "through" | "center" | "centre" | "cct" => CrackType::Through,
        "edge" | "sent" | "single_edge" => CrackType::Edge,
        "surface" | "semi_elliptical" | "elliptical" | "newman_raju" => CrackType::Surface,
        other => {
            return Err(parse_err_val(
                line_no,
                "unknown fracture crack type (expected through, edge, or surface)",
                other,
            ));
        }
    };

    let parse_len = |raw: &str, mm_threshold: f64| -> Result<f64> {
        let trimmed = raw.trim();
        let has_unit = trimmed
            .bytes()
            .any(|b| b.is_ascii_alphabetic() && b != b'e' && b != b'E');
        let v = parse_value_with_unit(trimmed, line_no)?;
        if !has_unit && v >= mm_threshold {
            Ok(v * 1e-3)
        } else {
            Ok(v)
        }
    };

    let initial_crack_m = if let Some(s) = map.get("a0").or_else(|| map.get("crack_size")) {
        parse_len(s, 0.05)?
    } else {
        0.5e-3
    };
    let width_m = if let Some(s) = map
        .get("width")
        .or_else(|| map.get("w"))
        .or_else(|| map.get("thickness"))
    {
        parse_len(s, 2.0)?
    } else {
        0.0
    };
    let aspect_ratio_a_over_c = opt_arg_f64(map, "aspect|a_over_c", line_no)?
        .unwrap_or(0.5);
    let stress_ratio_r = opt_arg_f64(map, "r_ratio|r|stress_ratio", line_no)?
        .unwrap_or(0.1);
    let nominal_stress_pa = opt_arg_f64(map, "stress|sigma", line_no)?;
    let k_ic_override = opt_arg_f64(map, "k_ic|kic", line_no)?;
    let dk_th_override = opt_arg_f64(map, "dk_th|k_th", line_no)?;
    let paris_c_override = opt_arg_f64(map, "paris_c|c", line_no)?;
    let paris_m_override = opt_arg_f64(map, "paris_m|m", line_no)?;

    Ok(FractureSpec {
        crack_type,
        initial_crack_m,
        width_m,
        aspect_ratio_a_over_c,
        stress_ratio_r,
        nominal_stress_pa,
        k_ic_override,
        dk_th_override,
        paris_c_override,
        paris_m_override,
    })
}

fn parse_hertz_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<HertzSpec> {
    let contact_type = match map
        .get("type")
        .or_else(|| map.get("mode"))
        .or_else(|| map.get("contact"))
        .map(|s| unquote(s).unwrap_or_else(|| s.clone()).to_ascii_lowercase())
        .unwrap_or_else(|| "sphere".into())
        .as_str()
    {
        "sphere" | "ball" | "point" => HertzContactType::Sphere,
        "cylinder" | "roller" | "gear" | "line" => HertzContactType::Cylinder,
        "pin_in_hole" | "pin" | "bore" | "internal" | "journal" => HertzContactType::PinInHole,
        other => {
            return Err(parse_err_val(
                line_no,
                "unknown hertz contact type (expected sphere, cylinder, or pin_in_hole)",
                other,
            ));
        }
    };
    let r1_m = req_arg_f64(map, "r1|radius|r|r_pin", line_no, "hertz(...) requires r1=...")?;
    let r2_m = opt_arg_f64(map, "r2|r_hole|r_bore", line_no)?;
    let length_m = opt_arg_f64(map, "length|l|width|b", line_no)?;
    let force_n = opt_arg_f64(map, "force|f|load", line_no)?;
    let anchor = map
        .get("anchor")
        .or_else(|| map.get("face"))
        .map(|s| unquote(s).unwrap_or_else(|| s.clone()));
    let mat2_id = map
        .get("mat2")
        .or_else(|| map.get("material2"))
        .or_else(|| map.get("counterface"))
        .map(|s| unquote(s).unwrap_or_else(|| s.clone()));

    Ok(HertzSpec {
        contact_type,
        r1_m,
        r2_m,
        length_m,
        force_n,
        anchor,
        mat2_id,
    })
}

fn parse_transient_dynamic_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<SolveSpec> {
    let duration_s = opt_arg_f64(map, "duration|time", line_no)?
        .unwrap_or(0.05)
        .max(1e-6);
    let num_steps = if let Some(dt_str) = map.get("dt") {
        let dt = parse_value_with_unit(dt_str, line_no)?.max(1e-8);
        ((duration_s / dt).round() as usize).clamp(2, 20_000)
    } else {
        opt_arg_f64(map, "steps", line_no)?
            .unwrap_or(50.0) as usize
    };
    let damping = opt_arg_f64(map, "damping|zeta", line_no)?
        .unwrap_or(0.02);
    let rayleigh_alpha_m = opt_arg_f64(map, "alpha|rayleigh_alpha", line_no)?;
    let rayleigh_beta_k = opt_arg_f64(map, "beta|rayleigh_beta", line_no)?;
    let pulse_s = opt_arg_f64(map, "pulse|pulse_duration", line_no)?
        .unwrap_or(duration_s * 0.25);
    let rise_s = opt_arg_f64(map, "rise_time|rise", line_no)?
        .unwrap_or(duration_s * 0.25);
    let freq_hz = opt_arg_f64(map, "freq", line_no)?
        .unwrap_or(20.0);
    let lt = map
        .get("waveform")
        .or_else(|| map.get("load_type"))
        .or_else(|| map.get("profile"))
        .map(|s| unquote(s).unwrap_or_else(|| s.clone()).to_ascii_lowercase())
        .unwrap_or_else(|| "step".into());
    let load_profile = match lt.as_str() {
        "impulse" => DynamicLoadProfile::Impulse {
            pulse_duration_s: pulse_s,
        },
        "half_sine" | "halfsine" | "shock" | "drop" => DynamicLoadProfile::HalfSine {
            pulse_duration_s: pulse_s,
        },
        "ramp" => DynamicLoadProfile::Ramp {
            rise_time_s: rise_s,
        },
        "sine" | "harmonic" => DynamicLoadProfile::Sine { freq_hz },
        _ => DynamicLoadProfile::Step,
    };
    let fos = opt_arg_f64(map, "safety_factor|fos", line_no)?
        .unwrap_or(2.0);
    Ok(SolveSpec::TransientDynamic {
        duration_s,
        num_steps: num_steps.max(2),
        load_profile,
        damping_ratio: damping.clamp(0.0, 0.99),
        rayleigh_alpha_m,
        rayleigh_beta_k,
        target_fos: fos,
    })
}

fn parse_creep_spec(
    map: &ArgMap,
    line_no: usize,
) -> Result<SolveSpec> {
    let duration_hours = map
        .get("duration_h")
        .or_else(|| map.get("duration"))
        .or_else(|| map.get("hours"))
        .map(|s| {
            let clean = s
                .trim()
                .strip_suffix("h")
                .or_else(|| s.trim().strip_suffix("hr"))
                .unwrap_or(s.trim());
            parse_value_with_unit(clean, line_no)
        })
        .transpose()?
        .unwrap_or(1000.0)
        .max(1e-6);
    let temp_c = opt_arg_f64(map, "temp|temperature|t", line_no)?
        .unwrap_or(650.0);
    let num_steps = opt_arg_f64(map, "steps", line_no)?
        .unwrap_or(20.0) as usize;
    let max_strain_pct = opt_arg_f64(map, "max_strain_pct|strain_limit", line_no)?
        .unwrap_or(1.0);
    let a_override = opt_arg_f64(map, "a|norton_a", line_no)?;
    let n_override = opt_arg_f64(map, "n|norton_n", line_no)?;
    let q_j_mol_override = if let Some(s) = map.get("q_kj").or_else(|| map.get("q_kj_mol")) {
        Some(parse_value_with_unit(s, line_no)? * 1000.0)
    } else if let Some(s) = map.get("q").or_else(|| map.get("q_j")) {
        let v = parse_value_with_unit(s, line_no)?;
        // Bare values <= 1000 are in kJ/mol; > 1000 are in J/mol
        Some(if v <= 1000.0 { v * 1000.0 } else { v })
    } else {
        None
    };
    let larson_miller_c_override = opt_arg_f64(map, "c_lm|lm_c", line_no)?;
    let target_fos = opt_arg_f64(map, "safety_factor|fos", line_no)?
        .unwrap_or(1.5);

    Ok(SolveSpec::Creep {
        config: CreepConfig {
            duration_hours,
            temp_c,
            num_steps: num_steps.max(1),
            max_strain_pct: max_strain_pct.max(0.01),
            a_override,
            n_override,
            q_j_mol_override,
            larson_miller_c_override,
            ..Default::default()
        },
        target_fos,
    })
}

/// Parse a numeric literal with optional SI engineering unit suffix (mm, cm, m, N, kN, Pa, MPa, GPa, W, C, K, kg, g, Hz, W/m2, W/m2K).
#[inline(never)]
fn opt_arg_f64(
    map: &ArgMap,
    keys: &str,
    line_no: usize,
) -> Result<Option<f64>> {
    for k in keys.split('|') {
        if let Some(s) = map.get(k) {
            return Ok(Some(parse_value_with_unit(s, line_no)?));
        }
    }
    Ok(None)
}

#[inline(never)]
fn req_arg_f64(
    map: &ArgMap,
    keys: &str,
    line_no: usize,
    msg: &str,
) -> Result<f64> {
    opt_arg_f64(map, keys, line_no)?.ok_or_else(|| parse_err_line(line_no, msg))
}

#[inline(never)]
fn parse_err_line(line_no: usize, msg: &str) -> VoigtError {
    VoigtError::Parse(format!("Line {line_no}: {msg}"))
}

#[inline(never)]
fn parse_err_val(line_no: usize, msg: &str, val: &str) -> VoigtError {
    VoigtError::Parse(format!("Line {line_no}: {msg}: '{val}'"))
}

pub fn parse_value_with_unit(raw: &str, line_no: usize) -> Result<f64> {
    let s = raw.trim();
    let mut num_end = 0usize;
    let bytes = s.as_bytes();
    while num_end < bytes.len() {
        let b = bytes[num_end];
        let is_exp = (b == b'e' || b == b'E')
            && num_end > 0
            && num_end + 1 < bytes.len()
            && (bytes[num_end + 1].is_ascii_digit()
                || bytes[num_end + 1] == b'+'
                || bytes[num_end + 1] == b'-');
        if b.is_ascii_digit()
            || b == b'.'
            || ((b == b'+' || b == b'-') && (num_end == 0 || bytes[num_end - 1] == b'e' || bytes[num_end - 1] == b'E'))
            || is_exp
        {
            num_end += 1;
        } else {
            break;
        }
    }
    let num: f64 = s[..num_end]
        .parse()
        .map_err(|_| parse_err_val(line_no, "invalid number", raw))?;
    let unit = s[num_end..].trim();
    let mult = match unit {
        "" | "m" | "s" | "N" | "Pa" | "W" | "C" | "degC" | "K" | "kg" | "Hz" | "W/m2" | "W/m2K"
        | "deg" | "%" | "kg/m3" | "m/s" | "m/s2" | "rpm" | "rad/s" | "N/m3" | "Pa/m" | "V"
        | "A" | "S/m" | "Ohm" | "m3/s" | "Pa*s" | "m2" => 1.0,
        "um" | "uV" | "uA" => 1e-6,
        "mm" | "ms" | "mN" | "g" | "mV" | "mA" | "mPa*s" | "cP" => 1e-3,
        "cm" => 1e-2,
        "lpm" | "L/min" => 1.0 / 60_000.0,
        "bar" => 1e5,
        "D" | "darcy" => 9.869_233e-13,
        "mD" => 9.869_233e-16,
        "kN" | "kPa" | "kW" | "kPa/m" | "kV" | "kA" => 1e3,
        "MPa" | "MPa/m" | "MS/m" => 1e6,
        "GPa" | "N/mm3" => 1e9,
        other => {
            return Err(parse_err_val(line_no, "unknown unit suffix", other));
        }
    };
    Ok(num * mult)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dsl_parse_and_execute_servo_bracket() {
        let dsl = r#"
            // CNC Servo Motor Bracket Static Verification
            model "servo_bracket_test" {
              geometry: part("cnc_servo_bracket")
              mesh: hex8(size=7.0mm)
              material: Al6061_T6
              fix(face="left")
              load(face="top_hole", force=[0, -500N, 0])
              gravity: [0, -9.81, 0]
              solve: static(safety_factor=2.0)
            }
        "#;
        let spec = parse_dsl(dsl).unwrap();
        assert_eq!(spec.name, "servo_bracket_test");
        let exec = execute_spec(spec, None).unwrap();
        match exec.outcome {
            SimulationOutcome::Static(res) => {
                assert!(res.max_von_mises > 1e6);
                assert!(res.max_displacement > 0.0);
                assert!(res.min_safety_factor > 1.0);
            }
            _ => panic!("expected static outcome"),
        }
    }
}
