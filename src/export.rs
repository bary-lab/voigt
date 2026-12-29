use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::dsl::{AdaptiveStep, ExecutedSimulation, ParamOptResult, SimulationOutcome};
use crate::dynamics::TransientDynamicResult;
use crate::element::audit_mesh_quality;
use crate::error::Result;
use crate::harmonic::{FatigueResult, FractureResult, HarmonicResult, HertzResult, evaluate_fatigue};
use crate::json::{JsonValue, j_bool, j_num, j_r4, j_r6, j_str, j_val};
use crate::material::{LaminateAudit, Material};
use crate::math::Vec3;
use crate::mesh::{Element, VolumeMesh};
use crate::modal::{AcousticResult, CampbellResult, ModalResult, PrestressedModalResult};
use crate::nonlinear::NonlinearStaticResult;
use crate::piezo::PiezoResult;
use crate::plastic::{CreepResult, PlasticResult};
use crate::random_vib::{PsdFatigueResult, RandomVibResult, ResponseSpectrumResult};
use crate::report_gfx::auto_deform_scale;
use crate::structural::{
    ContactResult, LoadcaseEnvelopeResult, MaterialRegionSummary, PortStiffnessResult,
    StaticResult, StressLinearizationResult, SubmodelResult,
};
use crate::thermal::{
    DarcyResult, DiffusionStressResult, ElectroThermalResult, PoroelasticResult, ThermalResult,
    ThermalShockResult,
};
use crate::topopt::TopOptResult;

/// Named point/cell data bundle for VTK XML `.vtu` UnstructuredGrid export (ParaView native).
#[derive(Debug, Clone, Default)]
pub struct VtuFields {
    pub point_scalars: Vec<(String, Vec<f64>)>,
    pub point_vectors: Vec<(String, Vec<Vec3>)>,
    pub cell_scalars: Vec<(String, Vec<f64>)>,
}

#[inline(never)]
fn write_vtu_scalar_array(xml: &mut String, name: &str, data: &[f64]) {
    let _ = writeln!(
        xml,
        "        <DataArray type=\"Float64\" Name=\"{name}\" format=\"ascii\">"
    );
    for (i, &v) in data.iter().enumerate() {
        if i % 8 == 0 {
            xml.push_str("          ");
        } else {
            xml.push(' ');
        }
        let _ = write!(xml, "{v:.7e}");
        if i % 8 == 7 || i + 1 == data.len() {
            xml.push('\n');
        }
    }
    xml.push_str("        </DataArray>\n");
}

/// Format a `VolumeMesh` and attached physics fields into standard ParaView `.vtu` XML.
pub fn format_vtu(mesh: &VolumeMesh, fields: &VtuFields) -> String {
    let n_pts = mesh.num_nodes();
    let n_cells = mesh.num_elements();
    let mut xml = String::with_capacity(n_pts * 48 + n_cells * 64 + 1024);

    xml.push_str("<?xml version=\"1.0\"?>\n");
    xml.push_str("<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    xml.push_str("  <UnstructuredGrid>\n");
    let _ = writeln!(
        xml,
        "    <Piece NumberOfPoints=\"{n_pts}\" NumberOfCells=\"{n_cells}\">"
    );

    // Points
    xml.push_str("      <Points>\n");
    xml.push_str("        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n");
    for p in &mesh.nodes {
        let _ = writeln!(xml, "          {:.8e} {:.8e} {:.8e}", p.x, p.y, p.z);
    }
    xml.push_str("        </DataArray>\n");
    xml.push_str("      </Points>\n");

    // Cells
    xml.push_str("      <Cells>\n");
    xml.push_str("        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n");
    for elem in &mesh.elements {
        xml.push_str("         ");
        for &ni in elem.nodes() {
            let _ = write!(xml, " {ni}");
        }
        xml.push('\n');
    }
    xml.push_str("        </DataArray>\n");

    xml.push_str("        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n          ");
    let mut off = 0usize;
    for (i, elem) in mesh.elements.iter().enumerate() {
        off += elem.num_nodes();
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{off}");
    }
    xml.push_str("\n        </DataArray>\n");

    xml.push_str("        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n          ");
    for (i, elem) in mesh.elements.iter().enumerate() {
        let vtk_type = match elem {
            Element::Tet4(_) => 10u8,
            Element::Tet10(_) => 24u8,
            Element::Hex8(_) => 12u8,
        };
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{vtk_type}");
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </Cells>\n");

    // PointData
    if !fields.point_scalars.is_empty() || !fields.point_vectors.is_empty() {
        xml.push_str("      <PointData>\n");
        for (name, data) in &fields.point_scalars {
            write_vtu_scalar_array(&mut xml, name, data);
        }
        for (name, vecs) in &fields.point_vectors {
            let _ = writeln!(
                xml,
                "        <DataArray type=\"Float64\" Name=\"{name}\" NumberOfComponents=\"3\" format=\"ascii\">"
            );
            for v in vecs {
                let _ = writeln!(xml, "          {:.7e} {:.7e} {:.7e}", v.x, v.y, v.z);
            }
            xml.push_str("        </DataArray>\n");
        }
        xml.push_str("      </PointData>\n");
    }

    // CellData
    if !fields.cell_scalars.is_empty() {
        xml.push_str("      <CellData>\n");
        for (name, data) in &fields.cell_scalars {
            write_vtu_scalar_array(&mut xml, name, data);
        }
        xml.push_str("      </CellData>\n");
    }

    xml.push_str("    </Piece>\n");
    xml.push_str("  </UnstructuredGrid>\n");
    xml.push_str("</VTKFile>\n");
    xml
}

pub fn write_vtu(path: &Path, mesh: &VolumeMesh, fields: &VtuFields) -> Result<()> {
    write_bytes_ensuring_dir(path, format_vtu(mesh, fields).as_bytes())
}

/// Build VTU field bundle from a linear/orthotropic/contact static structural result.
pub fn vtu_fields_from_static(res: &StaticResult) -> VtuFields {
    let vm_mpa = scale_slice(&res.nodal_von_mises, 1e-6);
    let p1_mpa: Vec<f64> = res
        .nodal_stresses
        .iter()
        .map(|s| s.principal_stresses()[0] * 1e-6)
        .collect();
    let elem_vm_mpa = scale_slice(&res.element_von_mises, 1e-6);
    let disp_mag_mm = norm_scale_slice(&res.displacements, 1e3);
    let mut point_scalars = vec![
        ("VonMises_MPa".into(), vm_mpa),
        ("PrincipalStress1_MPa".into(), p1_mpa),
        ("DisplacementMag_mm".into(), disp_mag_mm),
    ];
    if let Some(ref tw) = res.nodal_tsai_wu {
        point_scalars.push(("TsaiWu_Index".into(), tw.clone()));
    }
    let mut cell_scalars = vec![("ElementVonMises_MPa".into(), elem_vm_mpa)];
    if !res.element_zz_error_pct.is_empty() {
        cell_scalars.push(("ZZ_Error_Pct".into(), res.element_zz_error_pct.clone()));
    }
    VtuFields {
        point_scalars,
        point_vectors: vec![("Displacement_m".into(), res.displacements.clone())],
        cell_scalars,
    }
}

/// Build VTU field bundle from a nonlinear J2 elasto-plastic structural result.
pub fn vtu_fields_from_plastic(res: &PlasticResult) -> VtuFields {
    let mut f = vtu_fields_from_static(&res.static_result);
    f.point_scalars.push((
        "EquivalentPlasticStrain".into(),
        res.nodal_eq_plastic_strain.clone(),
    ));
    f.cell_scalars.push((
        "ElementEqPlasticStrain".into(),
        res.element_eq_plastic_strain.clone(),
    ));
    f
}

/// Build VTU field bundle from a 3D Norton power-law creep & stress relaxation result.
pub fn vtu_fields_from_creep(res: &CreepResult) -> VtuFields {
    let mut f = vtu_fields_from_static(&res.static_result);
    f.point_scalars.push((
        "EquivalentCreepStrain".into(),
        res.nodal_eq_creep_strain.clone(),
    ));
    f.cell_scalars.push((
        "ElementEqCreepStrain".into(),
        res.element_eq_creep_strain.clone(),
    ));
    f
}

/// Build VTU field bundle from thermal (and optional coupled static) results.
pub fn vtu_fields_from_thermal(th: &ThermalResult, coupled: Option<&StaticResult>) -> VtuFields {
    let mut f = if let Some(st) = coupled {
        vtu_fields_from_static(st)
    } else {
        VtuFields::default()
    };
    f.point_scalars
        .insert(0, ("Temperature_C".into(), th.temperatures_c.clone()));
    f
}

/// Build VTU field bundle from 3D Electro-Thermal / Electro-Thermal-Mechanical Joule Heating.
pub fn vtu_fields_from_electro_thermal(et: &ElectroThermalResult) -> VtuFields {
    let mut f = vtu_fields_from_thermal(&et.thermal_result, et.static_result.as_ref());
    f.point_scalars
        .push(("Voltage_V".into(), et.voltages_v.clone()));
    f.point_scalars.push((
        "CurrentDensity_A_mm2".into(),
        et.nodal_current_density_a_m2
            .iter()
            .map(|&v| v * 1e-6)
            .collect(),
    ));
    f.cell_scalars
        .push(("JouleHeat_W_m3".into(), et.element_joule_heat_w_m3.clone()));
    f
}

#[inline(never)]
fn scale_slice(xs: &[f64], factor: f64) -> Vec<f64> {
    xs.iter().map(|&v| v * factor).collect()
}

#[inline(never)]
fn norm_scale_slice(vs: &[Vec3], factor: f64) -> Vec<f64> {
    vs.iter().map(|d| d.norm() * factor).collect()
}

/// Build VTU field bundle from Newmark-beta transient dynamics peak instant.
pub fn vtu_fields_from_dynamic(td: &TransientDynamicResult) -> VtuFields {
    VtuFields {
        point_scalars: vec![
            ("PeakVonMises_MPa".into(), scale_slice(&td.peak_nodal_von_mises, 1e-6)),
            ("PeakDisplacement_mm".into(), norm_scale_slice(&td.peak_displacements, 1e3)),
        ],
        point_vectors: vec![("PeakDisplacement_m".into(), td.peak_displacements.clone())],
        cell_scalars: Vec::new(),
    }
}

/// Build VTU field bundle from a multi-loadcase static envelope solve.
pub fn vtu_fields_from_envelope(env: &LoadcaseEnvelopeResult) -> VtuFields {
    let gov_idx: Vec<f64> = env
        .envelope_governing_case_idx
        .iter()
        .map(|&i| i as f64)
        .collect();
    let disp = env
        .cases
        .get(env.governing_loadcase_idx)
        .map(|c| c.result.displacements.clone())
        .unwrap_or_default();
    VtuFields {
        point_scalars: vec![
            ("Envelope_VonMises_MPa".into(), scale_slice(&env.envelope_nodal_von_mises, 1e-6)),
            ("Governing_Loadcase_Idx".into(), gov_idx),
        ],
        point_vectors: vec![("Governing_Displacement_m".into(), disp)],
        cell_scalars: Vec::new(),
    }
}

/// Build VTU field bundle from Random Vibration PSD (1σ/3σ Von Mises, Grms & displacement).
pub fn vtu_fields_from_random_vib(rv: &RandomVibResult) -> VtuFields {
    VtuFields {
        point_scalars: vec![
            ("VonMises_3Sigma_MPa".into(), scale_slice(&rv.nodal_vm_3sigma_pa, 1e-6)),
            ("VonMises_1Sigma_MPa".into(), scale_slice(&rv.nodal_vm_1sigma_pa, 1e-6)),
            ("Accel_Grms".into(), rv.nodal_accel_1sigma_g.clone()),
            ("Disp_1Sigma_mm".into(), scale_slice(&rv.nodal_disp_1sigma_m, 1e3)),
        ],
        point_vectors: vec![("Disp_3Sigma_m".into(), rv.nodal_disp_3sigma_vec.clone())],
        cell_scalars: Vec::new(),
    }
}

/// Build VTU field bundle from harmonic FRF peak resonance results.
pub fn vtu_fields_from_harmonic(hm: &HarmonicResult) -> VtuFields {
    VtuFields {
        point_scalars: vec![(
            format!("HarmonicPeak_{:.1}Hz_mm", hm.peak_freq_hz),
            norm_scale_slice(&hm.peak_displacements, 1e3),
        )],
        point_vectors: vec![("PeakDisplacement_m".into(), hm.peak_displacements.clone())],
        cell_scalars: Vec::new(),
    }
}

/// Build VTU field bundle from modal analysis results.
pub fn vtu_fields_from_modal(modal: &ModalResult) -> VtuFields {
    let mut f = VtuFields::default();
    for m in &modal.modes {
        f.point_scalars.push((
            format!("Mode{}_{:.1}Hz_Mag", m.mode_index, m.frequency_hz),
            norm_scale_slice(&m.displacements, 1.0),
        ));
        f.point_vectors.push((
            format!("Mode{}_{:.1}Hz_Vec", m.mode_index, m.frequency_hz),
            m.displacements.clone(),
        ));
    }
    f
}

/// Build VTU field bundle from a 3D Acoustic Helmholtz cavity eigenmode solve.
pub fn vtu_fields_from_acoustic(ac: &AcousticResult) -> VtuFields {
    let mut f = VtuFields::default();
    for m in &ac.modes {
        f.point_scalars.push((
            format!("AcousticPressure_Mode{}", m.mode_index),
            m.pressures.clone(),
        ));
    }
    f
}

/// Build VTU field bundle from a 3D Darcy Porous Media Seepage solve.
pub fn vtu_fields_from_darcy(dr: &DarcyResult) -> VtuFields {
    let vel_mag: Vec<f64> = dr.nodal_velocities_m_s.iter().map(|v| v.norm()).collect();
    VtuFields {
        point_scalars: vec![
            ("PorePressure_Pa".into(), dr.pressures_pa.clone()),
            ("DarcyVelocityMag_m_s".into(), vel_mag),
        ],
        point_vectors: vec![("DarcyVelocity_m_s".into(), dr.nodal_velocities_m_s.clone())],
        cell_scalars: Vec::new(),
    }
}

/// Build VTU field bundle from a 6-DOF Superelement Port Stiffness solve (6 unit-load fields).
pub fn vtu_fields_from_port_stiffness(ps: &PortStiffnessResult) -> VtuFields {
    const LABELS: [&str; 6] = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"];
    let mut f = VtuFields::default();
    for (lbl, u_vec) in LABELS.iter().zip(ps.unit_displacements.iter()) {
        let mag: Vec<f64> = u_vec.iter().map(|d| d.norm()).collect();
        f.point_scalars.push((format!("Unit_{lbl}_DispMag"), mag));
        f.point_vectors
            .push((format!("Unit_{lbl}_DispVec"), u_vec.clone()));
    }
    f
}

/// Serialize a static simulation summary to a structured JSON report.
#[inline(never)]
fn j_slice_r4(m: &mut BTreeMap<String, JsonValue>, k: &str, xs: &[f64]) {
    j_val(
        m,
        k,
        JsonValue::Array(xs.iter().map(|&v| JsonValue::Number(round4(v))).collect()),
    );
}

#[inline(never)]
fn j_vec3_r4(m: &mut BTreeMap<String, JsonValue>, k: &str, v: Vec3, scale: f64) {
    j_slice_r4(m, k, &[v.x * scale, v.y * scale, v.z * scale]);
}

#[inline(never)]
fn report_header(
    analysis: &str,
    model_name: &str,
    mat: Option<&Material>,
    mesh: Option<&VolumeMesh>,
) -> BTreeMap<String, JsonValue> {
    let mut m = BTreeMap::new();
    j_str(&mut m, "schema", "voigt.report.v1");
    j_str(&mut m, "analysis", analysis);
    j_str(&mut m, "model", model_name);
    if let Some(mat) = mat {
        j_str(&mut m, "material", &mat.id);
    }
    if let Some(mesh) = mesh {
        j_num(&mut m, "nodes", mesh.num_nodes() as f64);
        j_num(&mut m, "elements", mesh.num_elements() as f64);
    }
    m
}

pub fn static_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    res: &StaticResult,
) -> JsonValue {
    let q = audit_mesh_quality(mesh);
    let mut m = report_header("linear_static", model_name, Some(mat), Some(mesh));
    j_num(&mut m, "dofs", q.structural_dofs as f64);
    j_r4(&mut m, "min_scaled_jacobian", q.min_scaled_jacobian);
    j_r6(&mut m, "mass_kg", res.total_mass_kg);
    j_r4(&mut m, "max_von_mises_mpa", res.max_von_mises * 1e-6);
    j_r4(&mut m, "yield_strength_mpa", mat.yield_strength * 1e-6);
    j_r4(&mut m, "yield_ratio", res.yield_ratio);
    j_r4(&mut m, "min_safety_factor", res.min_safety_factor);
    j_r6(&mut m, "max_displacement_mm", res.max_displacement * 1e3);
    j_r4(&mut m, "max_principal_mpa", res.max_principal_stress * 1e-6);
    j_r4(&mut m, "min_principal_mpa", res.min_principal_stress * 1e-6);
    j_vec3_r4(&mut m, "hotspot_mm", res.max_von_mises_pos, 1e3);
    j_r4(&mut m, "zz_error_pct", res.zz_error_pct);
    if mat.is_orthotropic() {
        j_bool(&mut m, "orthotropic", true);
        j_slice_r4(&mut m, "orientation_deg", &mat.orientation_deg);
    }
    if let Some(fi) = res.max_tsai_wu_index {
        j_r4(&mut m, "max_tsai_wu_index", fi);
    }
    if let Some(sr) = res.min_tsai_wu_fos {
        j_r4(&mut m, "min_tsai_wu_fos", sr);
    }
    if res.contact_iterations > 0 {
        j_num(&mut m, "contact_active_nodes", res.contact_active_nodes as f64);
        j_num(&mut m, "contact_detached_nodes", res.contact_detached_nodes as f64);
        j_num(&mut m, "contact_iterations", res.contact_iterations as f64);
    }
    if !res.anchor_reactions.is_empty() {
        let rx_arr: Vec<JsonValue> = res
            .anchor_reactions
            .iter()
            .map(|r| {
                let mut rm = BTreeMap::new();
                j_str(&mut rm, "anchor", &r.anchor);
                j_num(&mut rm, "nodes", r.node_count as f64);
                j_vec3_r4(&mut rm, "force_n", r.force_n, 1.0);
                j_vec3_r4(&mut rm, "moment_nm", r.moment_nm, 1.0);
                j_slice_r4(&mut rm, "wrench_6dof", &r.wrench_6dof());
                JsonValue::Object(rm)
            })
            .collect();
        j_val(&mut m, "reactions", JsonValue::Array(rx_arr));

        let mut eq = BTreeMap::new();
        j_vec3_r4(&mut eq, "applied_force_n", res.applied_force_sum, 1.0);
        j_vec3_r4(&mut eq, "reaction_force_n", res.reaction_force_sum, 1.0);
        j_r6(&mut eq, "force_residual_n", (res.applied_force_sum + res.reaction_force_sum).norm());
        j_vec3_r4(&mut eq, "applied_moment_nm", res.applied_moment_sum, 1.0);
        j_vec3_r4(&mut eq, "reaction_moment_nm", res.reaction_moment_sum, 1.0);
        j_r6(&mut eq, "moment_residual_nm", (res.applied_moment_sum + res.reaction_moment_sum).norm());
        j_val(&mut m, "equilibrium", JsonValue::Object(eq));
    }
    j_str(&mut m, "solver", &res.solver_name);
    j_num(&mut m, "iterations", res.iterations as f64);
    j_r4(&mut m, "assembly_time_ms", res.assembly_time_ms);
    j_r4(&mut m, "solve_time_ms", res.solve_time_ms);
    JsonValue::Object(m)
}

/// Serialize a multi-loadcase envelope result to structured JSON with per-loadcase breakdown.
pub fn loadcase_envelope_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    env: &LoadcaseEnvelopeResult,
) -> JsonValue {
    let mut m = report_header("static_loadcase_envelope", model_name, Some(mat), Some(mesh));
    j_num(&mut m, "num_loadcases", env.cases.len() as f64);
    j_str(&mut m, "governing_loadcase", &env.governing_loadcase);
    j_r4(&mut m, "envelope_max_vm_mpa", env.envelope_max_von_mises * 1e-6);
    j_r4(&mut m, "envelope_min_fos", env.envelope_min_safety_factor);
    j_r6(&mut m, "envelope_max_displacement_mm", env.envelope_max_displacement * 1e3);
    j_vec3_r4(&mut m, "hotspot_mm", env.envelope_max_von_mises_pos, 1e3);
    j_str(&mut m, "solver", &env.solver_name);
    j_r4(&mut m, "shared_setup_time_ms", env.shared_setup_time_ms);
    j_r4(&mut m, "total_time_ms", env.total_time_ms);

    let cases_arr: Vec<JsonValue> = env
        .cases
        .iter()
        .map(|entry| {
            let mut cm = match static_result_to_json(&entry.name, mesh, mat, &entry.result) {
                JsonValue::Object(map) => map,
                _ => BTreeMap::new(),
            };
            j_str(&mut cm, "loadcase", &entry.name);
            JsonValue::Object(cm)
        })
        .collect();
    j_val(&mut m, "loadcases", JsonValue::Array(cases_arr));
    JsonValue::Object(m)
}

/// Serialize a nonlinear J2 elasto-plastic simulation summary to a structured JSON report.
pub fn plastic_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    res: &PlasticResult,
) -> JsonValue {
    let base = static_result_to_json(model_name, mesh, mat, &res.static_result);
    let mut m = match base {
        JsonValue::Object(map) => map,
        _ => BTreeMap::new(),
    };
    j_str(&mut m, "analysis", "j2_elasto_plastic");
    j_r6(&mut m, "max_eq_plastic_strain", res.max_eq_plastic_strain);
    j_r4(&mut m, "plastic_zone_pct", res.plastic_zone_fraction * 100.0);
    j_r4(&mut m, "hardening_modulus_mpa", res.hardening_modulus_pa * 1e-6);
    j_r4(&mut m, "tangent_modulus_ratio", res.tangent_modulus_ratio);
    j_num(&mut m, "total_nr_iterations", res.total_nr_iterations as f64);
    j_r4(&mut m, "total_time_ms", res.total_time_ms);
    let steps_arr: Vec<JsonValue> = res
        .load_steps
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            j_num(&mut sm, "step", s.step as f64);
            j_r4(&mut sm, "load_factor", s.load_factor);
            j_r6(&mut sm, "max_displacement_mm", s.max_displacement * 1e3);
            j_r4(&mut sm, "max_von_mises_mpa", s.max_von_mises * 1e-6);
            j_r6(&mut sm, "max_eq_plastic_strain", s.max_eq_plastic_strain);
            j_num(&mut sm, "nr_iterations", s.nr_iterations as f64);
            JsonValue::Object(sm)
        })
        .collect();
    j_val(&mut m, "load_steps", JsonValue::Array(steps_arr));
    JsonValue::Object(m)
}

/// Compact structured JSON summary of a 3D Norton creep & Larson-Miller rupture audit.
pub fn creep_summary_json(res: &CreepResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_r4(&mut m, "duration_hours", res.duration_hours);
    j_r4(&mut m, "service_temp_c", res.service_temp_c);
    j_num(&mut m, "norton_a", res.norton_a);
    j_r4(&mut m, "norton_n", res.norton_n);
    j_r4(&mut m, "activation_q_kj_mol", res.activation_q_kj_mol);
    j_r4(&mut m, "initial_max_von_mises_mpa", res.initial_max_von_mises_pa * 1e-6);
    j_r4(&mut m, "final_max_von_mises_mpa", res.final_max_von_mises_pa * 1e-6);
    j_r4(&mut m, "stress_relaxation_pct", res.stress_relaxation_pct);
    j_r6(&mut m, "max_eq_creep_strain", res.max_eq_creep_strain);
    j_r6(&mut m, "max_eq_creep_strain_pct", res.max_eq_creep_strain * 100.0);
    j_r4(&mut m, "max_strain_limit_pct", res.max_strain_limit_pct);
    j_r4(&mut m, "larson_miller_c", res.larson_miller_c);
    j_r4(&mut m, "larson_miller_param", res.larson_miller_param);
    j_r4(&mut m, "rupture_time_hours", res.rupture_time_hours);
    j_r4(&mut m, "rupture_life_fos", res.rupture_life_fos);
    j_bool(&mut m, "strain_limit_passes", res.strain_limit_passes);
    j_bool(&mut m, "rupture_passes", res.rupture_passes);
    j_num(&mut m, "total_substeps", res.total_substeps as f64);
    let hist: Vec<JsonValue> = res
        .time_history
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            j_num(&mut sm, "step", s.step as f64);
            j_r4(&mut sm, "time_hours", s.time_hours);
            j_r6(&mut sm, "max_displacement_mm", s.max_displacement_m * 1e3);
            j_r4(&mut sm, "max_von_mises_mpa", s.max_von_mises_pa * 1e-6);
            j_r6(&mut sm, "max_eq_creep_strain", s.max_eq_creep_strain);
            JsonValue::Object(sm)
        })
        .collect();
    j_val(&mut m, "time_history", JsonValue::Array(hist));
    JsonValue::Object(m)
}

/// Serialize a 3D Norton power-law creep & stress relaxation result to JSON.
pub fn creep_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    res: &CreepResult,
) -> JsonValue {
    let base = static_result_to_json(model_name, mesh, mat, &res.static_result);
    let mut m = match base {
        JsonValue::Object(map) => map,
        _ => BTreeMap::new(),
    };
    j_str(&mut m, "analysis", "norton_creep");
    j_val(&mut m, "creep_audit", creep_summary_json(res));
    j_r4(&mut m, "total_time_ms", res.total_time_ms);
    JsonValue::Object(m)
}

/// Compact structured JSON summary for compressible Neo-Hookean / Mooney-Rivlin hyperelasticity.
pub fn hyperelastic_summary_json(res: &NonlinearStaticResult) -> JsonValue {
    let mut hm = BTreeMap::new();
    j_str(&mut hm, "model", res.hyperelastic_model);
    if let Some(c10) = res.c10_pa {
        j_r6(&mut hm, "c10_mpa", c10 * 1e-6);
    }
    if let Some(c01) = res.c01_pa {
        j_r6(&mut hm, "c01_mpa", c01 * 1e-6);
    }
    j_r6(&mut hm, "max_stretch", res.max_principal_stretch);
    j_r6(&mut hm, "min_jacobian", res.min_det_f);
    j_r6(&mut hm, "max_log_strain", res.max_log_strain);
    j_r4(&mut hm, "max_cauchy_vm_mpa", res.static_result.max_von_mises * 1e-6);
    j_num(&mut hm, "newton_iterations", res.total_nr_iterations as f64);
    JsonValue::Object(hm)
}

/// Serialize a Total Lagrangian geometrically nonlinear / hyperelastic static result to JSON.
pub fn nonlinear_static_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    res: &NonlinearStaticResult,
) -> JsonValue {
    let base = static_result_to_json(model_name, mesh, mat, &res.static_result);
    let mut m = match base {
        JsonValue::Object(map) => map,
        _ => BTreeMap::new(),
    };
    j_str(
        &mut m,
        "analysis",
        match res.hyperelastic_model {
            "mooney_rivlin" => "mooney_rivlin_hyperelastic",
            "neo_hookean" => "neo_hookean_hyperelastic",
            _ => "total_lagrangian_nonlinear_static",
        },
    );
    j_r6(&mut m, "max_green_strain", res.max_green_strain);
    j_r6(&mut m, "min_det_f", res.min_det_f);
    if res.is_hyperelastic {
        j_val(&mut m, "hyperelastic", hyperelastic_summary_json(res));
    }
    j_num(&mut m, "total_nr_iterations", res.total_nr_iterations as f64);
    j_r4(&mut m, "total_time_ms", res.total_time_ms);
    let steps_arr: Vec<JsonValue> = res
        .load_steps
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            j_num(&mut sm, "step", s.step as f64);
            j_r4(&mut sm, "load_factor", s.load_factor);
            j_r6(&mut sm, "max_displacement_mm", s.max_displacement * 1e3);
            j_r4(&mut sm, "max_von_mises_mpa", s.max_von_mises * 1e-6);
            j_r6(&mut sm, "max_green_strain", s.max_green_strain);
            j_r6(&mut sm, "min_det_f", s.min_det_f);
            j_num(&mut sm, "nr_iterations", s.nr_iterations as f64);
            JsonValue::Object(sm)
        })
        .collect();
    j_val(&mut m, "load_steps", JsonValue::Array(steps_arr));
    JsonValue::Object(m)
}

/// Serialize an Implicit Newmark-beta Transient Structural Dynamics result to JSON.
pub fn transient_dynamic_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    td: &TransientDynamicResult,
) -> JsonValue {
    let mut m = report_header("transient_dynamic_newmark", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "duration_s", td.duration_s);
    j_r6(&mut m, "dt_s", td.dt_s);
    j_r6(&mut m, "damping_ratio", td.damping_ratio);
    j_str(&mut m, "load_profile", &td.load_profile_name);
    j_r6(&mut m, "peak_time_s", td.peak_time_s);
    j_r6(&mut m, "peak_displacement_mm", td.peak_displacement_m * 1e3);
    j_r6(&mut m, "static_displacement_mm", td.static_displacement_m * 1e3);
    j_r4(&mut m, "daf", td.daf);
    j_r6(&mut m, "rayleigh_alpha_m", td.rayleigh_alpha_m);
    j_r6(&mut m, "rayleigh_beta_k", td.rayleigh_beta_k);
    j_r4(&mut m, "peak_von_mises_mpa", td.peak_von_mises_pa * 1e-6);
    j_r4(&mut m, "min_safety_factor", td.min_safety_factor);
    let hist: Vec<JsonValue> = td
        .time_history
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            j_num(&mut sm, "step", s.step as f64);
            j_r6(&mut sm, "time_s", s.time_s);
            j_r4(&mut sm, "load_scale", s.load_scale);
            j_r6(&mut sm, "max_displacement_mm", s.max_displacement_m * 1e3);
            j_r6(&mut sm, "probe_displacement_mm", s.probe_displacement_m * 1e3);
            j_r6(&mut sm, "kinetic_energy_j", s.kinetic_energy_j);
            j_r6(&mut sm, "strain_energy_j", s.strain_energy_j);
            j_r6(&mut sm, "total_energy_j", s.total_energy_j);
            JsonValue::Object(sm)
        })
        .collect();
    j_val(&mut m, "time_history", JsonValue::Array(hist));
    let mut ts_sum = BTreeMap::new();
    j_str(&mut ts_sum, "waveform", &td.load_profile_name);
    j_r6(&mut ts_sum, "dt_s", td.dt_s);
    j_r4(&mut ts_sum, "daf", td.daf);
    j_r6(&mut ts_sum, "peak_time_s", td.peak_time_s);
    j_r6(&mut ts_sum, "peak_displacement_mm", td.peak_displacement_m * 1e3);
    j_val(&mut m, "transient_structural", JsonValue::Object(ts_sum));
    j_str(&mut m, "solver", &td.solver_name);
    j_r4(&mut m, "solve_time_ms", td.solve_time_ms);
    JsonValue::Object(m)
}

/// Serialize a modal-superposition Harmonic Frequency Response (FRF) result to JSON.
pub fn harmonic_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    hm: &HarmonicResult,
) -> JsonValue {
    let mut m = report_header("harmonic_frf", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "damping_ratio", hm.damping_ratio);
    j_r4(&mut m, "peak_freq_hz", hm.peak_freq_hz);
    j_r6(&mut m, "peak_amplitude_mm", hm.peak_amplitude_m * 1e3);
    j_r6(&mut m, "static_amplitude_mm", hm.static_amplitude_m * 1e3);
    j_r4(&mut m, "peak_amplification_q", hm.peak_amplification_q);
    j_val(&mut m, "modal_frequencies_hz", JsonValue::Array(
            hm.modal_frequencies_hz
                .iter()
                .map(|&f| JsonValue::Number(round4(f)))
                .collect(),
        ));
    let sweep_arr: Vec<JsonValue> = hm
        .sweep
        .iter()
        .map(|p| {
            let mut pm = BTreeMap::new();
            j_r4(&mut pm, "freq_hz", p.freq_hz);
            j_r6(&mut pm, "max_amplitude_mm", p.max_amplitude_m * 1e3);
            j_r4(&mut pm, "probe_phase_deg", p.probe_phase_deg);
            j_r4(&mut pm, "amplification", p.dynamic_amplification);
            JsonValue::Object(pm)
        })
        .collect();
    j_val(&mut m, "frf_sweep", JsonValue::Array(sweep_arr));
    j_r4(&mut m, "solve_time_ms", hm.solve_time_ms);
    JsonValue::Object(m)
}

/// Export Modal-Superposition Random Vibration PSD & Steinberg Fatigue results as structured JSON.
/// Compact structured JSON summary for MIL-STD-810H Spectral Random Vibration Fatigue
/// (Steinberg 3-Band, Narrow-Band Rayleigh, and Dirlik 1985 wideband rainflow methods).
#[inline(never)]
pub fn psd_fatigue_summary_json(pf: &PsdFatigueResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_r4(&mut m, "duration_h", pf.duration_h);
    j_num(&mut m, "m0", pf.m0_mpa2);
    j_num(&mut m, "m1", pf.m1_mpa2_hz);
    j_num(&mut m, "m2", pf.m2_mpa2_hz2);
    j_num(&mut m, "m4", pf.m4_mpa2_hz4);
    j_r4(&mut m, "sigma_rms_mpa", pf.sigma_rms_mpa);
    j_r4(&mut m, "zero_crossing_hz", pf.zero_crossing_hz);
    j_r4(&mut m, "peak_freq_hz", pf.peak_freq_hz);
    j_r4(&mut m, "irregularity_gamma", pf.irregularity_gamma);
    j_r4(&mut m, "sn_slope_b", pf.sn_slope_b);
    j_r6(&mut m, "steinberg_damage", pf.steinberg_damage);
    j_r4(&mut m, "steinberg_life_h", pf.steinberg_life_h);
    j_r6(&mut m, "rayleigh_damage", pf.rayleigh_damage);
    j_r4(&mut m, "rayleigh_life_h", pf.rayleigh_life_h);
    j_r6(&mut m, "dirlik_damage", pf.dirlik_damage);
    j_r4(&mut m, "dirlik_life_h", pf.dirlik_life_h);
    j_r6(&mut m, "damage_ratio", pf.damage_ratio);
    j_bool(&mut m, "passes", pf.passes);
    JsonValue::Object(m)
}

pub fn random_vib_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    rv: &RandomVibResult,
) -> JsonValue {
    let mut m = report_header("random_vibration_psd", model_name, Some(mat), Some(mesh));
    j_r4(&mut m, "damping_ratio", rv.damping_ratio);
    j_r4(&mut m, "input_grms", rv.input_grms);
    j_r6(&mut m, "max_disp_1sigma_mm", rv.max_disp_1sigma_m * 1e3);
    j_r6(&mut m, "max_disp_3sigma_mm", rv.max_disp_3sigma_m * 1e3);
    j_r4(&mut m, "max_accel_1sigma_g", rv.max_accel_1sigma_g);
    j_r4(&mut m, "max_accel_3sigma_g", rv.max_accel_3sigma_g);
    j_r4(&mut m, "max_vm_1sigma_mpa", rv.max_vm_1sigma_pa * 1e-6);
    j_r4(&mut m, "max_vm_3sigma_mpa", rv.max_vm_3sigma_pa * 1e-6);
    j_r6(&mut m, "total_mass_kg", rv.total_mass_kg);

    let mut st = BTreeMap::new();
    j_r4(&mut st, "duration_s", rv.steinberg.duration_s);
    j_r4(&mut st, "zero_crossing_hz", rv.steinberg.zero_crossing_hz);
    j_num(&mut st, "total_cycles", rv.steinberg.total_cycles.round());
    j_r6(&mut st, "damage_1sigma", rv.steinberg.damage_1sigma);
    j_r6(&mut st, "damage_2sigma", rv.steinberg.damage_2sigma);
    j_r6(&mut st, "damage_3sigma", rv.steinberg.damage_3sigma);
    j_r6(&mut st, "total_damage", rv.steinberg.total_damage);
    j_bool(&mut st, "passes", rv.steinberg.passes);
    j_r4(&mut st, "fos_3sigma", rv.steinberg.fos_3sigma);
    j_val(&mut m, "steinberg_fatigue", JsonValue::Object(st));
    j_val(&mut m, "psd_fatigue", psd_fatigue_summary_json(&rv.psd_fatigue));

    let mp_arr: Vec<JsonValue> = rv
        .modal_participation
        .iter()
        .map(|mp| {
            let mut mm = BTreeMap::new();
            j_num(&mut mm, "mode", mp.mode_number as f64);
            j_r4(&mut mm, "freq_hz", mp.freq_hz);
            j_r6(&mut mm, "gamma", mp.gamma);
            j_r6(&mut mm, "effective_mass_kg", mp.effective_mass_kg);
            j_r4(&mut mm, "mass_fraction", mp.mass_fraction);
            JsonValue::Object(mm)
        })
        .collect();
    j_val(&mut m, "modal_participation", JsonValue::Array(mp_arr));

    let psd_arr: Vec<JsonValue> = rv
        .response_psd
        .iter()
        .map(|p| {
            let mut pm = BTreeMap::new();
            j_r4(&mut pm, "freq_hz", p.freq_hz);
            j_r6(&mut pm, "input_accel_g2_hz", p.input_accel_g2_hz);
            j_r6(&mut pm, "resp_accel_g2_hz", p.resp_accel_g2_hz);
            j_r6(&mut pm, "resp_disp_mm2_hz", p.resp_disp_m2_hz * 1e6);
            j_r6(&mut pm, "resp_vm_mpa2_hz", p.resp_vm_mpa2_hz);
            JsonValue::Object(pm)
        })
        .collect();
    j_val(&mut m, "response_psd", JsonValue::Array(psd_arr));
    j_r4(&mut m, "solve_time_ms", rv.solve_time_ms);
    JsonValue::Object(m)
}

/// Build VTU visualization fields from a 3D Response Spectrum Analysis result.
pub fn vtu_fields_from_spectrum(rs: &ResponseSpectrumResult) -> VtuFields {
    VtuFields {
        point_scalars: vec![
            (
                format!("spectral_von_mises_{}_mpa", rs.method.as_str().to_ascii_lowercase()),
                scale_slice(&rs.nodal_von_mises_pa, 1e-6),
            ),
            (
                "spectral_displacement_mm".into(),
                scale_slice(&rs.nodal_disp_mag_m, 1e3),
            ),
        ],
        point_vectors: vec![("spectral_displacement_m".into(), rs.nodal_disp_vec.clone())],
        cell_scalars: vec![(
            "element_spectral_von_mises_mpa".into(),
            scale_slice(&rs.element_von_mises_pa, 1e-6),
        )],
    }
}

/// Serialize a 3D Response Spectrum Analysis (`SRSS` / `CQC`) summary payload into JSON.
pub fn response_spectrum_summary_json(rs: &ResponseSpectrumResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_str(&mut m, "method", rs.method.as_str());
    j_r4(&mut m, "damping_ratio", rs.damping_ratio);
    j_vec3_r4(&mut m, "excitation_dir", rs.excitation_dir, 1.0);
    j_r4(&mut m, "base_shear_n", rs.base_shear_n);
    j_r6(&mut m, "max_displacement_mm", rs.max_disp_m * 1e3);
    j_r4(&mut m, "max_von_mises_mpa", rs.max_von_mises_pa * 1e-6);
    j_r4(&mut m, "min_safety_factor", rs.min_safety_factor);
    j_r4(&mut m, "cumulative_dir_mass_ratio", rs.cumulative_dir_mass_ratio);
    j_bool(&mut m, "modal_mass_90pct_pass", rs.modal_mass_90pct_pass);
    j_slice_r4(&mut m, "cumulative_mass_ratios_xyz", &rs.modal_result.cumulative_mass_ratios);
    let modes_arr: Vec<JsonValue> = rs
        .mode_responses
        .iter()
        .map(|mr| {
            let mut mm = BTreeMap::new();
            j_num(&mut mm, "mode", mr.mode_number as f64);
            j_r4(&mut mm, "freq_hz", mr.freq_hz);
            j_r6(&mut mm, "gamma", mr.gamma);
            j_r6(&mut mm, "effective_mass_kg", mr.effective_mass_kg);
            j_r4(&mut mm, "mass_fraction", mr.mass_fraction);
            j_r4(&mut mm, "spectral_accel_g", mr.spectral_accel_g);
            j_r4(&mut mm, "modal_base_shear_n", mr.modal_base_shear_n);
            j_r6(&mut mm, "max_modal_disp_mm", mr.max_modal_disp_m * 1e3);
            JsonValue::Object(mm)
        })
        .collect();
    j_val(&mut m, "modes", JsonValue::Array(modes_arr));
    JsonValue::Object(m)
}

/// Serialize a 3D Response Spectrum Analysis (`SRSS` / `CQC`) full report to JSON.
pub fn response_spectrum_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    rs: &ResponseSpectrumResult,
) -> JsonValue {
    let mut m = report_header("response_spectrum", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "total_mass_kg", rs.modal_result.total_mass_kg);
    j_val(&mut m, "response_spectrum", response_spectrum_summary_json(rs));
    j_r4(&mut m, "solve_time_ms", rs.total_time_ms);
    JsonValue::Object(m)
}

/// Attach ASME BPVC Section VIII Div 2 3D Stress Linearization (SCL) results to any JSON report.
pub fn attach_scl_json(report: &mut JsonValue, scls: &[StressLinearizationResult]) {
    if scls.is_empty() {
        return;
    }
    if let JsonValue::Object(map) = report {
        let arr: Vec<JsonValue> = scls
            .iter()
            .map(|s| {
                let mut sm = BTreeMap::new();
                j_str(&mut sm, "name", &s.name);
                j_r4(&mut sm, "thickness_mm", s.thickness_m * 1e3);
                j_num(&mut sm, "samples", s.num_samples as f64);
                j_r4(&mut sm, "membrane_pm_mpa", s.membrane_vm_mpa);
                j_r4(&mut sm, "bending_pb_mpa", s.bending_vm_mpa);
                j_r4(&mut sm, "pm_plus_pb_p0_mpa", s.membrane_plus_bending_p0_mpa);
                j_r4(&mut sm, "pm_plus_pb_p1_mpa", s.membrane_plus_bending_p1_mpa);
                j_r4(&mut sm, "pm_plus_pb_max_mpa", s.membrane_plus_bending_max_mpa);
                j_r4(&mut sm, "peak_f_mpa", s.peak_vm_mpa);
                j_r4(&mut sm, "allowable_sm_mpa", s.allowable_sm_mpa);
                j_r4(&mut sm, "membrane_fos", s.membrane_fos);
                j_r4(&mut sm, "membrane_bending_fos", s.membrane_bending_fos);
                j_bool(&mut sm, "asme_passes", s.asme_passes);
                JsonValue::Object(sm)
            })
            .collect();
        j_val(map, "stress_linearization", JsonValue::Array(arr));
    }
}

/// Attach 3D FEA cut-boundary submodeling results to any JSON report.
pub fn attach_submodel_json(report: &mut JsonValue, sub: Option<&SubmodelResult>) {
    let Some(s) = sub else {
        return;
    };
    if let JsonValue::Object(map) = report {
        let mut sm = BTreeMap::new();
        j_num(&mut sm, "elements", s.sub_mesh.num_elements() as f64);
        j_num(&mut sm, "nodes", s.sub_mesh.num_nodes() as f64);
        j_num(&mut sm, "cut_boundary_faces", s.cut_boundary_faces as f64);
        j_num(&mut sm, "cut_boundary_nodes", s.cut_boundary_nodes as f64);
        j_r6(&mut sm, "max_cut_disp_mismatch_mm", s.max_cut_disp_mismatch_m * 1e3);
        j_r4(&mut sm, "global_max_von_mises_mpa", s.global_max_von_mises * 1e-6);
        j_r4(&mut sm, "submodel_max_von_mises_mpa", s.submodel_max_von_mises * 1e-6);
        j_r4(&mut sm, "submodel_min_safety_factor", s.static_result.min_safety_factor);
        j_r4(&mut sm, "submodel_zz_error_pct", s.static_result.zz_error_pct);
        j_val(map, "submodel", JsonValue::Object(sm));
    }
}

/// Serialize a Classical Laminate Theory (CLT) + First-Ply Failure audit into JSON.
pub fn laminate_audit_to_json(la: &LaminateAudit) -> JsonValue {
    let mut m = BTreeMap::new();
    j_str(&mut m, "base_material", &la.base_material_id);
    j_num(&mut m, "num_plies", la.num_plies as f64);
    j_val(&mut m, "full_angles_deg", JsonValue::Array(
            la.full_angles_deg
                .iter()
                .map(|&a| JsonValue::Number(round4(a)))
                .collect(),
        ));
    j_r4(&mut m, "total_thickness_mm", la.total_thickness_mm);
    j_bool(&mut m, "is_symmetric", la.is_symmetric);
    j_bool(&mut m, "is_balanced", la.is_balanced);
    j_r6(&mut m, "b_coupling_norm", la.b_coupling_norm);

    let mut eff = BTreeMap::new();
    j_r4(&mut eff, "ex_gpa", la.ex_eff_gpa);
    j_r4(&mut eff, "ey_gpa", la.ey_eff_gpa);
    j_r4(&mut eff, "gxy_gpa", la.gxy_eff_gpa);
    j_r4(&mut eff, "nu_xy", la.nu_xy_eff);
    j_val(&mut m, "effective_engineering_constants", JsonValue::Object(eff));

    let mut abd = BTreeMap::new();
    j_r4(&mut abd, "a11_n_per_mm", la.a11_n_per_mm);
    j_r4(&mut abd, "a22_n_per_mm", la.a22_n_per_mm);
    j_r4(&mut abd, "d11_n_mm", la.d11_n_mm);
    j_r4(&mut abd, "d22_n_mm", la.d22_n_mm);
    j_val(&mut m, "abd_summary", JsonValue::Object(abd));

    let mut fpf = BTreeMap::new();
    j_num(&mut fpf, "ply_index", la.fpf_ply_index as f64);
    j_r4(&mut fpf, "angle_deg", la.fpf_angle_deg);
    j_r4(&mut fpf, "reserve_factor", la.fpf_reserve_factor);
    j_r4(&mut fpf, "max_stress_rf", la.fpf_max_stress_rf);
    j_r4(&mut fpf, "tsai_wu_index", la.fpf_tsai_wu_index);
    j_str(&mut fpf, "mode", &la.fpf_mode);
    j_num(&mut fpf, "critical_node", la.critical_node as f64);
    j_val(&mut m, "first_ply_failure", JsonValue::Object(fpf));

    let plies_arr: Vec<JsonValue> = la
        .plies
        .iter()
        .map(|p| {
            let mut pm = BTreeMap::new();
            j_num(&mut pm, "ply", p.ply_index as f64);
            j_r4(&mut pm, "angle_deg", p.angle_deg);
            j_r4(&mut pm, "sigma_1_mpa", p.sigma_1_mpa);
            j_r4(&mut pm, "sigma_2_mpa", p.sigma_2_mpa);
            j_r4(&mut pm, "tau_12_mpa", p.tau_12_mpa);
            j_r4(&mut pm, "tsai_wu_index", p.tsai_wu_index);
            j_r4(&mut pm, "tsai_wu_rf", p.tsai_wu_rf);
            j_r4(&mut pm, "max_stress_rf", p.max_stress_rf);
            j_str(&mut pm, "mode", &p.dominant_mode);
            JsonValue::Object(pm)
        })
        .collect();
    j_val(&mut m, "plies", JsonValue::Array(plies_arr));
    JsonValue::Object(m)
}

/// Attach Classical Laminate Theory (CLT) + First-Ply Failure audit to any JSON report.
pub fn attach_laminate_json(report: &mut JsonValue, la: Option<&LaminateAudit>) {
    let Some(audit) = la else {
        return;
    };
    if let JsonValue::Object(map) = report {
        j_val(map, "laminate_audit", laminate_audit_to_json(audit));
    }
}

/// Serialize a Linear Elastic Fracture Mechanics (LEFM) & Paris crack-growth result into JSON.
pub fn fracture_result_to_json(fr: &FractureResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_val(&mut m, "crack_type", JsonValue::String(fr.crack_type.as_str().into()));
    j_r4(&mut m, "sigma_max_mpa", fr.sigma_max_mpa);
    j_r4(&mut m, "delta_sigma_mpa", fr.delta_sigma_mpa);
    j_r4(&mut m, "stress_ratio_r", fr.stress_ratio_r);
    j_r4(&mut m, "initial_crack_mm", fr.initial_crack_mm);
    j_r4(&mut m, "width_mm", fr.width_mm);
    j_r4(&mut m, "geometry_factor_y0", fr.geometry_factor_y0);
    if let Some(yd) = fr.y_deep_point {
        j_r4(&mut m, "y_deep_point", yd);
    }
    if let Some(ys) = fr.y_surface_point {
        j_r4(&mut m, "y_surface_point", ys);
    }
    j_r4(&mut m, "k_i_mpa_sqrt_m", fr.k_i_mpa_sqrt_m);
    j_r4(&mut m, "delta_k_0_mpa_sqrt_m", fr.delta_k_0_mpa_sqrt_m);
    j_r4(&mut m, "k_ic_mpa_sqrt_m", fr.k_ic_mpa_sqrt_m);
    j_r4(&mut m, "dk_th_mpa_sqrt_m", fr.dk_th_mpa_sqrt_m);
    j_num(&mut m, "paris_c", fr.paris_c);
    j_r4(&mut m, "paris_m", fr.paris_m);
    j_r4(&mut m, "fracture_safety_factor", fr.fracture_safety_factor);
    j_r4(&mut m, "critical_crack_mm", fr.critical_crack_mm);
    j_bool(&mut m, "arrested", fr.arrested);
    j_bool(&mut m, "unstable_now", fr.unstable_now);
    j_num(&mut m, "propagation_cycles", fr.propagation_cycles.round());
    j_num(&mut m, "inspection_interval_cycles", fr.inspection_interval_cycles.round());
    let curve_arr: Vec<JsonValue> = fr
        .growth_curve
        .iter()
        .map(|p| {
            let mut pm = BTreeMap::new();
            j_num(&mut pm, "cycles", p.cycles.round());
            j_r4(&mut pm, "crack_length_mm", p.crack_length_mm);
            j_r4(&mut pm, "delta_k_mpa_sqrt_m", p.delta_k_mpa_sqrt_m);
            JsonValue::Object(pm)
        })
        .collect();
    j_val(&mut m, "growth_curve", JsonValue::Array(curve_arr));
    JsonValue::Object(m)
}

/// Attach LEFM fracture mechanics & Paris crack growth audit to any JSON report.
pub fn attach_fracture_json(report: &mut JsonValue, fr: Option<&FractureResult>) {
    let Some(f) = fr else {
        return;
    };
    if let JsonValue::Object(map) = report {
        j_val(map, "fracture_audit", fracture_result_to_json(f));
    }
}

/// Serialize a Hertzian elastic contact & subsurface shear spalling audit result into JSON.
pub fn hertz_result_to_json(hz: &HertzResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_str(&mut m, "contact_type", hz.contact_type.as_str());
    j_str(&mut m, "material_1", &hz.material_1);
    j_str(&mut m, "material_2", &hz.material_2);
    j_r4(&mut m, "force_n", hz.force_n);
    j_str(&mut m, "force_source", &hz.force_source);
    j_r4(&mut m, "r1_mm", hz.r1_mm);
    if let Some(r2) = hz.r2_mm {
        j_r4(&mut m, "r2_mm", r2);
    }
    j_r4(&mut m, "effective_radius_mm", hz.effective_radius_mm);
    if let Some(l) = hz.contact_length_mm {
        j_r4(&mut m, "contact_length_mm", l);
    }
    j_r4(&mut m, "effective_modulus_gpa", hz.effective_modulus_gpa);
    j_r6(&mut m, "contact_half_width_mm", hz.contact_half_width_mm);
    j_r6(&mut m, "contact_area_mm2", hz.contact_area_mm2);
    j_r4(&mut m, "max_pressure_mpa", hz.max_pressure_mpa);
    j_r4(&mut m, "mean_pressure_mpa", hz.mean_pressure_mpa);
    j_r6(&mut m, "approach_mm", hz.approach_mm);
    j_r4(&mut m, "max_subsurface_shear_mpa", hz.max_subsurface_shear_mpa);
    j_r6(&mut m, "max_shear_depth_mm", hz.max_shear_depth_mm);
    j_r6(&mut m, "max_shear_depth_ratio", hz.max_shear_depth_ratio);
    j_r4(&mut m, "subsurface_von_mises_mpa", hz.subsurface_von_mises_mpa);
    j_r4(&mut m, "allowable_shear_mpa", hz.allowable_shear_mpa);
    j_r4(&mut m, "spalling_limit_mpa", hz.spalling_limit_mpa);
    j_r4(&mut m, "shear_yield_fos", hz.shear_yield_fos);
    j_r4(&mut m, "spalling_fos", hz.spalling_fos);
    j_bool(&mut m, "passes", hz.passes);
    JsonValue::Object(m)
}

/// Attach Hertzian elastic contact audit to any JSON report.
pub fn attach_hertz_json(report: &mut JsonValue, hz: Option<&HertzResult>) {
    let Some(h) = hz else {
        return;
    };
    if let JsonValue::Object(map) = report {
        j_val(map, "hertz_contact", hertz_result_to_json(h));
    }
}

/// Serialize a Pre-Stressed / Stress-Stiffened Modal solve comparing base vs loaded frequencies.
pub fn prestressed_modal_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    pm: &PrestressedModalResult,
) -> JsonValue {
    let mut m = match modal_result_to_json(model_name, mesh, mat, &pm.prestressed_modal) {
        JsonValue::Object(map) => map,
        _ => BTreeMap::new(),
    };
    j_str(&mut m, "analysis", "prestressed_modal");
    j_val(&mut m, "base_frequencies_hz", JsonValue::Array(
            pm.base_frequencies_hz
                .iter()
                .map(|&f| JsonValue::Number(round4(f)))
                .collect(),
        ));
    j_val(&mut m, "prestressed_frequencies_hz", JsonValue::Array(
            pm.prestressed_frequencies_hz
                .iter()
                .map(|&f| JsonValue::Number(round4(f)))
                .collect(),
        ));
    j_val(&mut m, "frequency_shift_pct", JsonValue::Array(
            pm.frequency_shift_pct
                .iter()
                .map(|&p| JsonValue::Number(round4(p)))
                .collect(),
        ));
    j_r4(&mut m, "preload_max_vm_mpa", pm.preload_static.max_von_mises * 1e-6);
    j_r4(&mut m, "preload_min_fos", pm.preload_static.min_safety_factor);
    j_r4(&mut m, "total_time_ms", pm.total_time_ms);
    JsonValue::Object(m)
}

#[inline(never)]
pub fn fatigue_summary_json(f: &FatigueResult) -> JsonValue {
    let mut fm = BTreeMap::new();
    j_num(&mut fm, "target_cycles", f.target_cycles);
    j_r4(&mut fm, "stress_ratio_r", f.stress_ratio_r);
    j_r4(&mut fm, "endurance_limit_mpa", f.endurance_limit_mpa);
    j_r4(&mut fm, "alternating_stress_mpa", f.alternating_stress_mpa);
    j_r4(&mut fm, "mean_stress_mpa", f.mean_stress_mpa);
    j_r4(&mut fm, "goodman_fos", f.goodman_fos);
    j_r4(&mut fm, "soderberg_fos", f.soderberg_fos);
    j_num(&mut fm, "predicted_cycles", f.predicted_cycles.round());
    j_bool(&mut fm, "infinite_life", f.infinite_life);
    JsonValue::Object(fm)
}

/// Attach high-cycle fatigue (Basquin S-N + Goodman/Soderberg) metrics to a JSON report.
pub fn attach_fatigue_json(report: &mut JsonValue, fatigue: Option<&FatigueResult>) {
    if let (Some(f), JsonValue::Object(map)) = (fatigue, report) {
        j_val(map, "fatigue", fatigue_summary_json(f));
    }
}

#[inline(never)]
pub fn adaptive_history_json(history: &[AdaptiveStep]) -> JsonValue {
    JsonValue::Array(
        history
            .iter()
            .map(|s| {
                let mut sm = BTreeMap::new();
                j_num(&mut sm, "iteration", s.iteration as f64);
                j_r4(&mut sm, "cell_size_mm", s.cell_size_mm);
                j_num(&mut sm, "elements", s.elements as f64);
                j_num(&mut sm, "nodes", s.nodes as f64);
                j_num(&mut sm, "dofs", s.dofs as f64);
                j_r4(&mut sm, "max_von_mises_mpa", s.max_von_mises_mpa);
                j_r6(&mut sm, "max_displacement_mm", s.max_displacement_mm);
                j_r4(&mut sm, "zz_error_pct", s.zz_error_pct);
                JsonValue::Object(sm)
            })
            .collect(),
    )
}

/// Attach ZZ-driven adaptive mesh refinement convergence history to any JSON report object.
pub fn attach_adaptive_history_json(report: &mut JsonValue, history: &[AdaptiveStep]) {
    if !history.is_empty() {
        if let JsonValue::Object(map) = report {
            j_val(map, "adaptive_history", adaptive_history_json(history));
        }
    }
}

/// Metadata displayed in the interactive single-file HTML5 3D engineering viewer.
#[derive(Debug, Clone)]
pub struct HtmlViewerMeta {
    pub title: String,
    pub analysis: String,
    pub material: String,
    pub field_name: String,
    pub unit: String,
    pub min_val: f64,
    pub max_val: f64,
    pub fos: Option<f64>,
    pub zz_error_pct: Option<f64>,
    pub max_disp_mm: f64,
    pub hotspot_mm: [f64; 3],
    pub default_deform_scale: f64,
    pub solver: String,
    pub extra_kpi: Option<(String, String)>,
    /// Optional inline SVG snippet (e.g. Harmonic FRF log/linear response plot) rendered in HUD.
    pub extra_svg: Option<String>,
}

/// Generate a completely self-contained, zero-CDN interactive HTML5 Canvas 3D FEA result viewer
/// with mouse orbit/zoom, colormap switcher (Turbo/Viridis/Inferno/Jet), deformation slider,
/// wireframe toggle, 3D hotspot marker, and FoS/ZZ-error HUD panel.
#[inline(never)]
pub fn format_html_viewer(
    mesh: &VolumeMesh,
    nodal_scalars: &[f64],
    displacements: Option<&[Vec3]>,
    meta: &HtmlViewerMeta,
) -> String {
    // Compactly reindex only exterior surface vertices to keep HTML fast & lightweight
    let n_nodes = mesh.num_nodes();
    let mut node_map = vec![usize::MAX; n_nodes];
    let mut verts: Vec<Vec3> = Vec::new();
    let mut disps: Vec<Vec3> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();

    for face in &mesh.surface_faces {
        let mut local = [0usize; 4];
        let k = face.nodes.len().min(4);
        for (slot, &ni) in local.iter_mut().take(k).zip(face.nodes.iter()) {
            let mapped = if node_map[ni] == usize::MAX {
                let idx = verts.len();
                node_map[ni] = idx;
                verts.push(mesh.nodes[ni]);
                disps.push(displacements.map(|d| d[ni]).unwrap_or(Vec3::ZERO));
                vals.push(nodal_scalars.get(ni).copied().unwrap_or(0.0));
                idx
            } else {
                node_map[ni]
            };
            *slot = mapped;
        }
        if k == 3 {
            tris.push([local[0], local[1], local[2]]);
        } else if k == 4 {
            tris.push([local[0], local[1], local[2]]);
            tris.push([local[0], local[2], local[3]]);
        }
    }

    let mut data_js = String::with_capacity(verts.len() * 32 + tris.len() * 14 + 512);
    data_js.push_str("const M={v:[");
    for (i, p) in verts.iter().enumerate() {
        if i > 0 {
            data_js.push(',');
        }
        let _ = write!(data_js, "{:.5},{:.5},{:.5}", p.x * 1e3, p.y * 1e3, p.z * 1e3);
    }
    data_js.push_str("],d:[");
    for (i, d) in disps.iter().enumerate() {
        if i > 0 {
            data_js.push(',');
        }
        let _ = write!(data_js, "{:.5},{:.5},{:.5}", d.x * 1e3, d.y * 1e3, d.z * 1e3);
    }
    data_js.push_str("],s:[");
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            data_js.push(',');
        }
        let _ = write!(data_js, "{:.4}", v);
    }
    data_js.push_str("],t:[");
    for (i, t) in tris.iter().enumerate() {
        if i > 0 {
            data_js.push(',');
        }
        let _ = write!(data_js, "{},{},{}", t[0], t[1], t[2]);
    }
    let _ = write!(
        data_js,
        "],min:{:.4},max:{:.4},def:{:.2},hs:[{:.2},{:.2},{:.2}]}};",
        meta.min_val,
        meta.max_val.max(meta.min_val + 1e-9),
        meta.default_deform_scale,
        meta.hotspot_mm[0],
        meta.hotspot_mm[1],
        meta.hotspot_mm[2],
    );

    let esc = |s: &str| {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    };
    let fos_badge = match meta.fos {
        Some(f) if f >= 2.0 => format!("<span class='b ok'>FoS {:.2}x PASS</span>", f),
        Some(f) if f >= 1.15 => format!("<span class='b wn'>FoS {:.2}x WARN</span>", f),
        Some(f) => format!("<span class='b fl'>FoS {:.2}x FAIL</span>", f),
        None => "<span class='b ok'>SOLVED</span>".into(),
    };
    let zz_row = meta
        .zz_error_pct
        .map(|z| format!("<div class='k'><span>ZZ Mesh Error &eta;</span><b>{:.2}%</b></div>", z))
        .unwrap_or_default();
    let extra_row = meta
        .extra_kpi
        .as_ref()
        .map(|(k, v)| format!("<div class='k'><span>{}</span><b>{}</b></div>", esc(k), esc(v)))
        .unwrap_or_default();
    let svg_block = meta.extra_svg.as_deref().unwrap_or("");

    format!(
        r#"<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Voigt FEA — {title}</title><style>*{{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,sans-serif}}body{{background:#0a0f1c;color:#f1f5f9;display:flex;height:100vh;overflow:hidden}}#vp{{flex:1;position:relative;background:radial-gradient(circle at 48% 45%,#1d2b48,#0b1120 75%);cursor:grab}}#vp:active{{cursor:grabbing}}canvas{{display:block;width:100%;height:100%}}#hud{{width:310px;background:#101828;border-left:1px solid #2a3b5c;padding:16px;display:flex;flex-direction:column;gap:12px;overflow-y:auto}}.hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #243452;padding-bottom:10px}}.tag{{background:#0e7490;color:#fff;font:700 12px system-ui;padding:3px 8px;border-radius:4px;letter-spacing:.06em}}.b{{font:700 12px system-ui;padding:3px 8px;border-radius:4px;color:#0a0f1c}}.ok{{background:#10b981}}.wn{{background:#f59e0b}}.fl{{background:#ef4444}}h1{{font-size:16px;color:#f8fafc;word-break:break-word}}.sub{{font-size:12px;color:#94a3b8}}.k{{background:#182338;border:1px solid #2b3d5e;border-radius:6px;padding:8px 10px;display:flex;justify-content:space-between;align-items:center;font-size:12px}}.k span{{color:#94a3b8}}.k b{{color:#38bdf8;font-size:13px}}.ctl{{background:#141e33;border:1px solid #243452;border-radius:6px;padding:10px;display:flex;flex-direction:column;gap:8px;font-size:12px}}label{{display:flex;justify-content:space-between;align-items:center;color:#cbd5e1;gap:8px}}select,input[type=range]{{background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:4px;padding:3px 6px}}#cb{{height:14px;border-radius:4px;border:1px solid #334155}}.cbl{{display:flex;justify-content:space-between;font-size:11px;color:#94a3b8;margin-top:3px}}.tip{{position:absolute;left:14px;bottom:12px;font-size:11px;color:#94a3b8;background:rgba(10,15,28,.75);padding:5px 9px;border-radius:4px;border:1px solid #243452;pointer-events:none}}</style></head><body><div id="vp"><canvas id="c"></canvas><div class="tip">Drag: Orbit &middot; Wheel: Zoom &middot; Double-Click: Reset &middot; Pure-Rust Zero-CDN Voigt v{ver}</div></div><aside id="hud"><div class="hdr"><span class="tag">VOIGT FEA</span>{fos_badge}</div><div><h1>{title}</h1><div class="sub">{analysis} &middot; {material}</div></div><div class="ctl"><div style="font-weight:600;color:#e2e8f0">{field_name} [{unit}]</div><canvas id="cb" width="260" height="14"></canvas><div class="cbl"><span>{min_val:.2}</span><span>{mid_val:.2}</span><span>{max_val:.2}</span></div></div><div class="ctl"><label>Colormap <select id="cm"><option value="turbo">Turbo</option><option value="viridis">Viridis</option><option value="inferno">Inferno</option><option value="jet">Jet</option></select></label><label>Deform <span id="dv">{def_s:.1}x</span></label><input id="ds" type="range" min="0" max="{def_max:.2}" step="{def_step:.3}" value="{def_s:.2}"><label><span>Mesh Wireframe</span><input id="wf" type="checkbox"></label><label><span>Hotspot Marker</span><input id="hm" type="checkbox" checked></label></div><div class="k"><span>Peak {field_name}</span><b>{max_val:.2} {unit}</b></div><div class="k"><span>Max Displacement</span><b>{max_disp:.3} mm</b></div>{zz_row}{extra_row}{svg_block}<div class="k"><span>Hotspot (mm)</span><b>({hx:.1}, {hy:.1}, {hz:.1})</b></div><div class="k"><span>Surface Tris</span><b>{ntri}</b></div><div class="sub">Solver: {solver}</div></aside><script>{data_js}const $=i=>document.getElementById(i),cv=$('c'),X=cv.getContext('2d'),B=$('cb').getContext('2d');let az=.65,el=.42,zm=1,cm='turbo',ds=M.def,wf=0,hm=1,dr=0,lx=0,ly=0;const P={{turbo:[[48,18,59],[62,73,137],[33,145,140],[94,201,98],[253,231,37],[249,142,9],[180,4,38]],viridis:[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],inferno:[[26,18,56],[120,28,109],[212,72,66],[249,158,28],[252,255,164]],jet:[[0,0,140],[0,120,255],[0,235,200],[255,235,0],[255,60,0],[135,0,0]]}};function C(t){{const p=P[cm],x=Math.max(0,Math.min(1,t))*(p.length-1),i=Math.min(p.length-2,x|0),f=x-i,a=p[i],b=p[i+1];return[a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f,a[2]+(b[2]-a[2])*f]}}function D(){{for(let x=0;x<260;x++){{const c=C(x/259);B.fillStyle=`rgb(${{c[0]|0}},${{c[1]|0}},${{c[2]|0}})`;B.fillRect(x,0,1,14)}}}}let mn=[1e9,1e9,1e9],mx=[-1e9,-1e9,-1e9];for(let i=0;i<M.v.length;i+=3)for(let k=0;k<3;k++){{mn[k]=Math.min(mn[k],M.v[i+k]);mx[k]=Math.max(mx[k],M.v[i+k])}}const ct=[(mn[0]+mx[0])/2,(mn[1]+mx[1])/2,(mn[2]+mx[2])/2],rd=Math.max(1e-3,Math.hypot(mx[0]-mn[0],mx[1]-mn[1],mx[2]-mn[2])/2);function R(){{const dp=devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;if(cv.width!=w*dp||cv.height!=h*dp){{cv.width=w*dp;cv.height=h*dp}}X.setTransform(dp,0,0,dp,0,0);X.clearRect(0,0,w,h);const ca=Math.cos(az),sa=Math.sin(az),ce=Math.cos(el),se=Math.sin(el),sc=Math.min(w,h)*.4*zm/rd,cx=w/2,cy=h/2,nv=M.v.length/3,px=new Float32Array(nv),py=new Float32Array(nv),pz=new Float32Array(nv);for(let i=0;i<nv;i++){{const x=M.v[3*i]+M.d[3*i]*ds-ct[0],y=M.v[3*i+1]+M.d[3*i+1]*ds-ct[1],z=M.v[3*i+2]+M.d[3*i+2]*ds-ct[2],rx=ca*x-sa*z,rz=sa*x+ca*z;px[i]=cx+rx*sc;py[i]=cy-(ce*y-se*rz)*sc;pz[i]=se*y+ce*rz}}const nt=M.t.length/3,o=[];for(let i=0;i<nt;i++){{const a=M.t[3*i],b=M.t[3*i+1],c=M.t[3*i+2];o.push([i,(pz[a]+pz[b]+pz[c])/3])}}o.sort((a,b)=>a[1]-b[1]);const rg=Math.max(1e-9,M.max-M.min);for(let q=0;q<nt;q++){{const i=o[q][0],a=M.t[3*i],b=M.t[3*i+1],c=M.t[3*i+2],ux=px[b]-px[a],uy=py[b]-py[a],uz=pz[b]-pz[a],vx=px[c]-px[a],vy=py[c]-py[a],vz=pz[c]-pz[a],nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx,nl=Math.hypot(nx,ny,nz)||1,lt=.34+.66*Math.abs((nx*.35-ny*.45+nz*.82)/nl),g=C(((M.s[a]+M.s[b]+M.s[c])/3-M.min)/rg);X.beginPath();X.moveTo(px[a],py[a]);X.lineTo(px[b],py[b]);X.lineTo(px[c],py[c]);X.closePath();X.fillStyle=`rgb(${{Math.min(255,(g[0]*lt)|0)}},${{Math.min(255,(g[1]*lt)|0)}},${{Math.min(255,(g[2]*lt)|0)}})`;X.fill();if(wf){{X.strokeStyle='rgba(15,23,42,.38)';X.lineWidth=.6;X.stroke()}}}}if(hm){{const x=M.hs[0]-ct[0],y=M.hs[1]-ct[1],z=M.hs[2]-ct[2],hx=cx+(ca*x-sa*z)*sc,hy=cy-(ce*y-se*(sa*x+ca*z))*sc;X.beginPath();X.arc(hx,hy,8,0,6.283);X.strokeStyle='#fff';X.lineWidth=2.5;X.stroke();X.beginPath();X.arc(hx,hy,4,0,6.283);X.fillStyle='#ef4444';X.fill()}}}}cv.onpointerdown=e=>{{dr=1;lx=e.clientX;ly=e.clientY;cv.setPointerCapture(e.pointerId)}};cv.onpointerup=()=>dr=0;cv.onpointermove=e=>{{if(!dr)return;az+=(e.clientX-lx)*.008;el=Math.max(-1.45,Math.min(1.45,el+(e.clientY-ly)*.008));lx=e.clientX;ly=e.clientY;R()}};cv.onwheel=e=>{{e.preventDefault();zm=Math.max(.25,Math.min(6,zm*(e.deltaY>0?.9:1.11)));R()}};cv.ondblclick=()=>{{az=.65;el=.42;zm=1;R()}};$('cm').onchange=e=>{{cm=e.target.value;D();R()}};$('ds').oninput=e=>{{ds=+e.target.value;$('dv').textContent=ds.toFixed(1)+'x';R()}};$('wf').onchange=e=>{{wf=e.target.checked;R()}};$('hm').onchange=e=>{{hm=e.target.checked;R()}};onresize=R;D();R()</script></body></html>"#,
        title = esc(&meta.title),
        ver = crate::VERSION,
        fos_badge = fos_badge,
        analysis = esc(&meta.analysis),
        material = esc(&meta.material),
        field_name = esc(&meta.field_name),
        unit = esc(&meta.unit),
        min_val = meta.min_val,
        mid_val = 0.5 * (meta.min_val + meta.max_val),
        max_val = meta.max_val,
        def_s = meta.default_deform_scale,
        def_max = (meta.default_deform_scale * 3.0).max(10.0),
        def_step = ((meta.default_deform_scale * 3.0).max(10.0) / 100.0).max(0.05),
        max_disp = meta.max_disp_mm,
        zz_row = zz_row,
        extra_row = extra_row,
        svg_block = svg_block,
        hx = meta.hotspot_mm[0],
        hy = meta.hotspot_mm[1],
        hz = meta.hotspot_mm[2],
        ntri = tris.len(),
        solver = esc(&meta.solver),
        data_js = data_js,
    )
}

#[inline(never)]
pub fn write_bytes_ensuring_dir(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, bytes)?;
    Ok(())
}

pub fn write_html_viewer(
    path: &Path,
    mesh: &VolumeMesh,
    nodal_scalars: &[f64],
    displacements: Option<&[Vec3]>,
    meta: &HtmlViewerMeta,
) -> Result<()> {
    write_bytes_ensuring_dir(
        path,
        format_html_viewer(mesh, nodal_scalars, displacements, meta).as_bytes(),
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn html_meta(
    title: String,
    analysis: String,
    material: String,
    field_name: &str,
    unit: &str,
    min_val: f64,
    max_val: f64,
    fos: Option<f64>,
    zz_error_pct: Option<f64>,
    max_disp_m: f64,
    hotspot: Vec3,
    default_deform_scale: f64,
    solver: String,
    extra_kpi: Option<(String, String)>,
    extra_svg: Option<String>,
) -> HtmlViewerMeta {
    HtmlViewerMeta {
        title,
        analysis,
        material,
        field_name: field_name.into(),
        unit: unit.into(),
        min_val,
        max_val,
        fos,
        zz_error_pct,
        max_disp_mm: max_disp_m * 1e3,
        hotspot_mm: [hotspot.x * 1e3, hotspot.y * 1e3, hotspot.z * 1e3],
        default_deform_scale,
        solver,
        extra_kpi,
        extra_svg,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn render_static_html(
    mesh: &VolumeMesh,
    title: String,
    analysis: String,
    mat_id: String,
    field_name: &str,
    unit: &str,
    scalars: &[f64],
    max_val: f64,
    r: &StaticResult,
    fos_override: Option<f64>,
    deform_override: Option<f64>,
    extra_kpi: Option<(String, String)>,
    extra_svg: Option<String>,
) -> String {
    let meta = html_meta(
        title,
        analysis,
        mat_id,
        field_name,
        unit,
        0.0,
        max_val,
        Some(fos_override.unwrap_or(r.min_safety_factor)),
        Some(r.zz_error_pct),
        r.max_displacement,
        r.max_von_mises_pos,
        deform_override.unwrap_or_else(|| auto_deform_scale(mesh, r.max_displacement)),
        r.solver_name.clone(),
        extra_kpi,
        extra_svg,
    );
    format_html_viewer(mesh, scalars, Some(&r.displacements), &meta)
}

/// Format an interactive zero-CDN single-file HTML5 3D viewer directly into an in-memory String
/// (zero filesystem I/O, fully compatible with `wasm32-unknown-unknown` browser environments).
#[inline(never)]
pub fn format_html_for_executed(exec: &ExecutedSimulation) -> String {
    let title = exec.spec.name.to_ascii_uppercase();
    let mat_id = exec.material.id.clone();
    match &exec.outcome {
        SimulationOutcome::Static(r) => {
            let vm = scale_slice(&r.nodal_von_mises, 1e-6);
            let extra = r
                .max_tsai_wu_index
                .map(|fi| ("Tsai-Wu FI".into(), format!("{fi:.3}")))
                .or_else(|| {
                    exec.hertz_contact.as_ref().map(|hz| {
                        (
                            "Hertz p0 / SF".into(),
                            format!("{:.1} MPa (SF {:.2}x)", hz.max_pressure_mpa, hz.shear_yield_fos),
                        )
                    })
                })
                .or_else(|| {
                    exec.fracture_audit.as_ref().map(|fr| {
                        (
                            "LEFM K_I / SF_K".into(),
                            format!("{:.2} MPa*m^0.5 (SF {:.2}x)", fr.k_i_mpa_sqrt_m, fr.fracture_safety_factor),
                        )
                    })
                })
                .or_else(|| {
                    exec.spec.fatigue.map(|fs| {
                        let fr = evaluate_fatigue(&exec.material, r.max_von_mises, fs);
                        ("Goodman FoS".into(), format!("{:.2}x", fr.goodman_fos))
                    })
                })
                .or_else(|| {
                    (!r.material_regions.is_empty()).then(|| {
                        (
                            "Material Regions".into(),
                            format!("{} zones", r.material_regions.len()),
                        )
                    })
                });
            render_static_html(
                &exec.mesh,
                title,
                "3D Static Structural".into(),
                mat_id,
                "Von Mises",
                "MPa",
                &vm,
                r.max_von_mises * 1e-6,
                r,
                None,
                None,
                extra,
                None,
            )
        }
        SimulationOutcome::LoadcaseEnvelope(env) => {
            let vm = scale_slice(&env.envelope_nodal_von_mises, 1e-6);
            let gov_disp = env.cases.get(env.governing_loadcase_idx).map(|c| c.result.displacements.as_slice());
            let meta = html_meta(
                title,
                format!("Multi-Loadcase Envelope ({} cases, Gov: {})", env.cases.len(), env.governing_loadcase),
                mat_id,
                "Envelope Von Mises",
                "MPa",
                0.0,
                (env.envelope_max_von_mises * 1e-6).max(1e-4),
                Some(env.envelope_min_safety_factor),
                env.cases.get(env.governing_loadcase_idx).map(|c| c.result.zz_error_pct),
                env.envelope_max_displacement,
                env.envelope_max_von_mises_pos,
                auto_deform_scale(&exec.mesh, env.envelope_max_displacement),
                format!("{} (Shared K)", env.solver_name),
                Some(("Governing Case".into(), env.governing_loadcase.clone())),
                Some(build_loadcase_bar_svg(env)),
            );
            format_html_viewer(&exec.mesh, &vm, gov_disp, &meta)
        }
        SimulationOutcome::NonlinearStatic(nl) => {
            let r = &nl.static_result;
            let vm = scale_slice(&r.nodal_von_mises, 1e-6);
            let (analysis, extra_kpi) = if nl.is_hyperelastic {
                (
                    if nl.hyperelastic_model == "mooney_rivlin" {
                        "Mooney-Rivlin Hyperelastic"
                    } else {
                        "Neo-Hookean Hyperelastic"
                    }
                    .into(),
                    Some(("Stretch / J_min".into(), format!("{:.3}x | {:.3}", nl.max_principal_stretch, nl.min_det_f))),
                )
            } else {
                (
                    "Total Lagrangian Nonlinear".into(),
                    Some(("Max Green Strain".into(), format!("{:.2}%", nl.max_green_strain * 100.0))),
                )
            };
            render_static_html(
                &exec.mesh,
                title,
                analysis,
                mat_id,
                "Cauchy VM",
                "MPa",
                &vm,
                r.max_von_mises * 1e-6,
                r,
                None,
                Some(1.0),
                extra_kpi,
                None,
            )
        }
        SimulationOutcome::Plastic(pl) => {
            let ep = scale_slice(&pl.nodal_eq_plastic_strain, 100.0);
            render_static_html(
                &exec.mesh,
                title,
                "J2 Elasto-Plastic".into(),
                mat_id,
                "Eq Plastic Strain",
                "%",
                &ep,
                (pl.max_eq_plastic_strain * 100.0).max(1e-4),
                &pl.static_result,
                None,
                None,
                Some(("Plastic Zone".into(), format!("{:.1}%", pl.plastic_zone_fraction * 100.0))),
                None,
            )
        }
        SimulationOutcome::Creep(cr) => {
            let ec_pct = scale_slice(&cr.nodal_eq_creep_strain, 100.0);
            render_static_html(
                &exec.mesh,
                title,
                format!("Norton Creep ({:.0}h @ {:.0}C)", cr.duration_hours, cr.service_temp_c),
                mat_id,
                "Eq Creep Strain",
                "%",
                &ec_pct,
                (cr.max_eq_creep_strain * 100.0).max(1e-6),
                &cr.static_result,
                Some(cr.rupture_life_fos.min(cr.static_result.min_safety_factor)),
                None,
                Some(("Stress Relax / LM FoS".into(), format!("-{:.1}% | {:.2}x", cr.stress_relaxation_pct, cr.rupture_life_fos))),
                Some(build_creep_svg(cr)),
            )
        }
        SimulationOutcome::Thermal(th) => {
            let meta = html_meta(
                title,
                "Steady Thermal".into(),
                mat_id,
                "Temperature",
                "C",
                th.min_temp_c,
                th.max_temp_c,
                None,
                None,
                0.0,
                exec.mesh.nodes[th.max_temp_node],
                0.0,
                "Steady Thermal Solver".into(),
                Some(("Heat In".into(), format!("{:.1} W", th.total_heat_in_w))),
                None,
            );
            format_html_viewer(&exec.mesh, &th.temperatures_c, None, &meta)
        }
        SimulationOutcome::ThermoElastic(th, st) => {
            let meta = html_meta(
                title,
                "Thermo-Elastic Coupled".into(),
                mat_id,
                "Temperature",
                "C",
                th.min_temp_c,
                th.max_temp_c,
                Some(st.min_safety_factor),
                Some(st.zz_error_pct),
                st.max_displacement,
                st.max_von_mises_pos,
                auto_deform_scale(&exec.mesh, st.max_displacement),
                st.solver_name.clone(),
                Some(("Thermal VM".into(), format!("{:.1} MPa", st.max_von_mises * 1e-6))),
                None,
            );
            format_html_viewer(&exec.mesh, &th.temperatures_c, Some(&st.displacements), &meta)
        }
        SimulationOutcome::ThermalShock(ts) => {
            let vm = scale_slice(&ts.peak_static.nodal_von_mises, 1e-6);
            render_static_html(
                &exec.mesh,
                title,
                format!(
                    "Transient Thermal Shock (t_crit={:.2}s, Bi={:.2})",
                    ts.critical_time_s, ts.biot_number
                ),
                mat_id,
                "Shock Von Mises",
                "MPa",
                &vm,
                (ts.peak_von_mises_pa * 1e-6).max(1e-4),
                &ts.peak_static,
                Some(ts.min_safety_factor),
                None,
                Some((
                    "Shock Amp / Grad".into(),
                    format!(
                        "{:.2}x | {:.1} C/mm",
                        ts.shock_amplification, ts.max_temp_gradient_c_per_mm
                    ),
                )),
                Some(build_thermal_shock_svg(ts)),
            )
        }
        SimulationOutcome::ElectroThermal(et) => {
            let th = &et.thermal_result;
            let disp_ref = et.static_result.as_ref().map(|s| s.displacements.as_slice());
            let max_disp = et.static_result.as_ref().map(|s| s.max_displacement).unwrap_or(0.0);
            let meta = html_meta(
                title,
                if et.static_result.is_some() { "Electro-Thermal-Mechanical Joule" } else { "Electro-Thermal Joule Heating" }.into(),
                mat_id,
                "Temperature",
                "C",
                th.min_temp_c,
                th.max_temp_c,
                et.static_result.as_ref().map(|s| s.min_safety_factor),
                et.static_result.as_ref().map(|s| s.zz_error_pct),
                max_disp,
                th.max_temp_pos,
                if max_disp > 0.0 { auto_deform_scale(&exec.mesh, max_disp) } else { 0.0 },
                "3D Joule Conduction + Thermal".into(),
                Some(("I / R / P".into(), format!("{:.1}A | {:.2}mOhm | {:.1}W", et.total_current_a, et.resistance_ohm * 1e3, et.joule_power_w))),
                None,
            );
            format_html_viewer(&exec.mesh, &th.temperatures_c, disp_ref, &meta)
        }
        SimulationOutcome::Piezo(pz) => {
            let r = &pz.static_result;
            let v_min = pz.voltages_v.iter().copied().fold(f64::INFINITY, f64::min);
            let v_max = pz.voltages_v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let meta = html_meta(
                title,
                format!("3D Piezoelectric (poling {})", pz.poling_axis),
                mat_id,
                "Electric Potential",
                "V",
                v_min,
                v_max.max(v_min + 1e-6),
                Some(r.min_safety_factor),
                Some(r.zz_error_pct),
                r.max_displacement,
                r.max_von_mises_pos,
                auto_deform_scale(&exec.mesh, r.max_displacement),
                "3D Piezo Schur-Complement Coupled FEA".into(),
                Some((
                    "V_oc / Disp / Q".into(),
                    format!("{:.2}V | {:.3}um | {:.2}nC", pz.open_circuit_voltage_v, pz.max_disp_um, pz.total_charge_nc),
                )),
                None,
            );
            format_html_viewer(&exec.mesh, &pz.voltages_v, Some(&r.displacements), &meta)
        }
        SimulationOutcome::Modal(md) => {
            let m1 = &md.modes[0];
            let mag = norm_scale_slice(&m1.displacements, 1.0);
            let max_m = mag.iter().copied().fold(0.0_f64, f64::max).max(1e-6);
            let meta = html_meta(
                title,
                format!("Modal Mode 1 ({:.1} Hz)", m1.frequency_hz),
                mat_id,
                "Mode Shape",
                "norm",
                0.0,
                max_m,
                None,
                None,
                max_m,
                Vec3::ZERO,
                auto_deform_scale(&exec.mesh, max_m),
                "Bathe Subspace Iteration".into(),
                Some(("Mode 1".into(), format!("{:.2} Hz", m1.frequency_hz))),
                None,
            );
            format_html_viewer(&exec.mesh, &mag, Some(&m1.displacements), &meta)
        }
        SimulationOutcome::Campbell(cb) => {
            let m1 = &cb.base_modal.modes[0];
            let mag = norm_scale_slice(&m1.displacements, 1.0);
            let max_m = mag.iter().copied().fold(0.0_f64, f64::max).max(1e-6);
            let kpi = if let Some(cs) = cb.critical_speeds.first() {
                format!(
                    "{:.0} RPM ({}X M{})",
                    cs.critical_rpm, cs.engine_order, cs.mode_index
                )
            } else {
                "Sub-Critical".into()
            };
            let meta = html_meta(
                title,
                format!(
                    "Campbell Diagram ({:.0}..{:.0} RPM)",
                    cb.rpm_min, cb.rpm_max
                ),
                mat_id,
                "Mode 1 Shape",
                "norm",
                0.0,
                max_m,
                None,
                None,
                max_m,
                Vec3::ZERO,
                auto_deform_scale(&exec.mesh, max_m),
                "Rotordynamics Campbell Solver".into(),
                Some(("1st Critical".into(), kpi)),
                Some(build_campbell_svg(cb)),
            );
            format_html_viewer(&exec.mesh, &mag, Some(&m1.displacements), &meta)
        }
        SimulationOutcome::Acoustic(ac) => {
            let m1 = ac.modes.first();
            let p_field = m1.map(|m| m.pressures.clone()).unwrap_or_else(|| vec![0.0; exec.mesh.num_nodes()]);
            let f1 = m1.map(|m| m.frequency_hz).unwrap_or(0.0);
            let wl = m1.map(|m| m.wavelength_m).unwrap_or(0.0);
            let meta = html_meta(
                title,
                format!("Acoustic Helmholtz Mode 1 ({f1:.2} Hz)"),
                format!("{} (c={:.1} m/s)", ac.medium, ac.speed_of_sound_m_s),
                "Acoustic Pressure",
                "norm",
                -1.0,
                1.0,
                None,
                None,
                0.0,
                Vec3::ZERO,
                0.0,
                if ac.is_closed_cavity { "Shift-Invert Helmholtz Subspace (Closed Cavity)" } else { "Helmholtz Subspace (Open Port)" }.into(),
                Some(("Wavelength / Modes".into(), format!("{wl:.3} m | {}", ac.modes.len()))),
                None,
            );
            format_html_viewer(&exec.mesh, &p_field, None, &meta)
        }
        SimulationOutcome::PortStiffness(ps) => {
            let u_show = &ps.unit_displacements[2];
            let mag_mm = norm_scale_slice(u_show, 1e3);
            let max_d = u_show.iter().map(|d| d.norm()).fold(0.0_f64, f64::max);
            let meta = html_meta(
                title,
                format!("6-DOF Superelement Port '{}'", ps.port_name),
                mat_id,
                "Unit Fz Compliance",
                "mm/N",
                0.0,
                (max_d * 1e3).max(1e-9),
                None,
                None,
                max_d,
                ps.port_centroid_m,
                auto_deform_scale(&exec.mesh, max_d),
                ps.solver_name.clone(),
                Some(("K_direct [N/mm]".into(), format!("{:.0} / {:.0} / {:.0}", ps.direct_stiffness_n_per_mm[0], ps.direct_stiffness_n_per_mm[1], ps.direct_stiffness_n_per_mm[2]))),
                None,
            );
            format_html_viewer(&exec.mesh, &mag_mm, Some(u_show), &meta)
        }
        SimulationOutcome::Darcy(dr) => {
            let p_kpa = scale_slice(&dr.pressures_pa, 1e-3);
            let meta = html_meta(
                title,
                format!("3D Darcy Seepage ({})", dr.medium),
                format!("mu={:.2e} Pa*s", dr.viscosity_pa_s),
                "Pore Pressure",
                "kPa",
                dr.min_pressure_pa * 1e-3,
                dr.max_pressure_pa * 1e-3,
                Some(dr.piping_safety_factor),
                None,
                0.0,
                Vec3::ZERO,
                0.0,
                "3D Darcy Scalar Conduction".into(),
                Some(("Flow / Piping SF".into(), format!("{:.3} L/min | {:.2}x", dr.total_flow_lpm, dr.piping_safety_factor))),
                None,
            );
            format_html_viewer(&exec.mesh, &p_kpa, None, &meta)
        }
        SimulationOutcome::Poroelastic(pe) => {
            let p_kpa = scale_slice(&pe.darcy_result.pressures_pa, 1e-3);
            let r = &pe.static_result;
            let meta = html_meta(
                title,
                if pe.is_transient {
                    format!("3D Terzaghi Consolidation (U={:.1}%, Tv={:.2})", pe.final_consolidation_degree * 100.0, pe.final_time_factor_tv)
                } else {
                    format!("3D Biot Poroelasticity (alpha_B={:.2})", pe.biot_alpha)
                },
                mat_id,
                "Pore Pressure",
                "kPa",
                pe.darcy_result.min_pressure_pa * 1e-3,
                (pe.darcy_result.max_pressure_pa * 1e-3).max(pe.darcy_result.min_pressure_pa * 1e-3 + 1e-6),
                Some(r.min_safety_factor),
                Some(r.zz_error_pct),
                r.max_displacement,
                r.max_von_mises_pos,
                auto_deform_scale(&exec.mesh, r.max_displacement),
                "3D Biot Poroelastic Coupled FEA".into(),
                Some((
                    "Eff VM / U(t)".into(),
                    format!("{:.2} MPa | {:.1}%", r.max_von_mises * 1e-6, pe.final_consolidation_degree * 100.0),
                )),
                None,
            );
            format_html_viewer(&exec.mesh, &p_kpa, Some(&r.displacements), &meta)
        }
        SimulationOutcome::DiffusionStress(ds) => {
            let r = &ds.peak_static;
            let meta = html_meta(
                title,
                if ds.is_transient {
                    format!("3D Fickian Diffusion Stress (t={:.1}s, c_avg={:.3})", ds.duration_s, ds.avg_conc)
                } else {
                    "3D Steady Fickian Diffusion Stress".into()
                },
                mat_id,
                "Concentration",
                "conc",
                ds.min_conc,
                ds.max_conc.max(ds.min_conc + 1e-9),
                Some(ds.min_safety_factor),
                Some(r.zz_error_pct),
                r.max_displacement,
                r.max_von_mises_pos,
                auto_deform_scale(&exec.mesh, r.max_displacement),
                "3D Fickian Diffusion-Stress FEA".into(),
                Some((
                    "Peak VM / Tensile".into(),
                    format!("{:.1} | {:.1} MPa", ds.peak_von_mises_pa * 1e-6, ds.max_tensile_principal_pa * 1e-6),
                )),
                None,
            );
            format_html_viewer(&exec.mesh, &ds.concentrations, Some(&r.displacements), &meta)
        }
        SimulationOutcome::Contact(ct) => {
            let r = &ct.static_result;
            let press_mpa = scale_slice(&ct.nodal_contact_pressure_pa, 1e-6);
            let has_press = ct.max_contact_pressure_pa > 0.0;
            let (field_vals, field_name, field_unit, fmax) = if has_press {
                (press_mpa, "Contact Pressure", "MPa", ct.max_contact_pressure_pa * 1e-6)
            } else {
                (scale_slice(&r.nodal_von_mises, 1e-6), "Von Mises Stress", "MPa", r.max_von_mises * 1e-6)
            };
            let meta = html_meta(
                title,
                format!(
                    "3D Unilateral AL Contact ({} active nodes, F={:.1} N, p_max={:.1} MPa)",
                    ct.active_contact_nodes,
                    ct.total_contact_force_n,
                    ct.max_contact_pressure_pa * 1e-6
                ),
                mat_id,
                field_name,
                field_unit,
                0.0,
                fmax.max(1e-6),
                Some(r.min_safety_factor),
                Some(r.zz_error_pct),
                r.max_displacement,
                r.max_von_mises_pos,
                auto_deform_scale(&exec.mesh, r.max_displacement),
                "3D Augmented Lagrangian Contact FEA".into(),
                Some((
                    "Contact Force / Pen".into(),
                    format!("{:.1} N | {:.2e} m", ct.total_contact_force_n, ct.max_penetration_m),
                )),
                None,
            );
            format_html_viewer(&exec.mesh, &field_vals, Some(&r.displacements), &meta)
        }
        SimulationOutcome::PrestressedModal(pm) => {
            let m1 = &pm.prestressed_modal.modes[0];
            let mag = norm_scale_slice(&m1.displacements, 1.0);
            let max_m = mag.iter().copied().fold(0.0_f64, f64::max).max(1e-6);
            let f_base = pm.base_frequencies_hz.first().copied().unwrap_or(0.0);
            let shift = pm.frequency_shift_pct.first().copied().unwrap_or(0.0);
            let meta = html_meta(
                title,
                format!("Pre-Stressed Modal ({:.1} -> {:.1} Hz, {:+.1}%)", f_base, m1.frequency_hz, shift),
                mat_id,
                "Mode 1 Shape",
                "norm",
                0.0,
                max_m,
                Some(pm.preload_static.min_safety_factor),
                None,
                max_m,
                Vec3::ZERO,
                auto_deform_scale(&exec.mesh, max_m),
                "Stress-Stiffened Subspace (K0 + K_sigma)".into(),
                Some(("Mode 1 Shift".into(), format!("{shift:+.2}%"))),
                None,
            );
            format_html_viewer(&exec.mesh, &mag, Some(&m1.displacements), &meta)
        }
        SimulationOutcome::Harmonic(hm) => {
            let mag_mm = norm_scale_slice(&hm.peak_displacements, 1e3);
            let meta = html_meta(
                title,
                format!("Harmonic FRF (Peak {:.1} Hz)", hm.peak_freq_hz),
                mat_id,
                "Peak Amplitude",
                "mm",
                0.0,
                (hm.peak_amplitude_m * 1e3).max(1e-6),
                None,
                None,
                hm.peak_amplitude_m,
                exec.mesh.nodes[hm.peak_node],
                auto_deform_scale(&exec.mesh, hm.peak_amplitude_m),
                format!("Modal Superposition (zeta={:.3})", hm.damping_ratio),
                Some(("Peak Q Factor".into(), format!("{:.1}x", hm.peak_amplification_q))),
                Some(build_frf_svg(hm)),
            );
            format_html_viewer(&exec.mesh, &mag_mm, Some(&hm.peak_displacements), &meta)
        }
        SimulationOutcome::TransientDynamic(td) => {
            let vm_mpa = scale_slice(&td.peak_nodal_von_mises, 1e-6);
            let meta = html_meta(
                title,
                format!("Newmark-beta Dynamics ({}, peak {:.1}ms)", td.load_profile_name, td.peak_time_s * 1e3),
                mat_id,
                "Peak Von Mises",
                "MPa",
                0.0,
                (td.peak_von_mises_pa * 1e-6).max(1e-4),
                Some(td.min_safety_factor),
                None,
                td.peak_displacement_m,
                td.peak_von_mises_pos,
                auto_deform_scale(&exec.mesh, td.peak_displacement_m),
                td.solver_name.clone(),
                Some(("Peak Time".into(), format!("{:.2} ms", td.peak_time_s * 1e3))),
                Some(build_time_history_svg(td)),
            );
            format_html_viewer(&exec.mesh, &vm_mpa, Some(&td.peak_displacements), &meta)
        }
        SimulationOutcome::RandomVibration(rv) => {
            let vm3_mpa = scale_slice(&rv.nodal_vm_3sigma_pa, 1e-6);
            let meta = html_meta(
                title,
                format!("Random Vibration PSD (In {:.1} / Out {:.1} Grms)", rv.input_grms, rv.max_accel_1sigma_g),
                mat_id,
                "3-Sigma Von Mises",
                "MPa",
                0.0,
                (rv.max_vm_3sigma_pa * 1e-6).max(1e-4),
                Some(rv.steinberg.fos_3sigma),
                None,
                rv.max_disp_3sigma_m,
                rv.peak_vm_pos,
                auto_deform_scale(&exec.mesh, rv.max_disp_3sigma_m),
                format!("Modal PSD (zeta={:.3})", rv.damping_ratio),
                Some((
                    "Dirlik / Steinberg Life".into(),
                    format!(
                        "{:.1}h | {:.1}h (D={:.3})",
                        rv.psd_fatigue.dirlik_life_h,
                        rv.psd_fatigue.steinberg_life_h,
                        rv.psd_fatigue.damage_ratio
                    ),
                )),
                Some(build_psd_log_log_svg(rv)),
            );
            format_html_viewer(&exec.mesh, &vm3_mpa, Some(&rv.nodal_disp_3sigma_vec), &meta)
        }
        SimulationOutcome::ResponseSpectrum(rs) => {
            let vm_mpa = scale_slice(&rs.nodal_von_mises_pa, 1e-6);
            let meta = html_meta(
                title,
                format!("Response Spectrum ({}, Base Shear {:.1} N)", rs.method.as_str(), rs.base_shear_n),
                mat_id,
                &format!("{} Von Mises", rs.method.as_str()),
                "MPa",
                0.0,
                (rs.max_von_mises_pa * 1e-6).max(1e-4),
                Some(rs.min_safety_factor),
                None,
                rs.max_disp_m,
                rs.peak_vm_pos,
                auto_deform_scale(&exec.mesh, rs.max_disp_m),
                format!("Modal {} (zeta={:.3}, mass={:.1}%)", rs.method.as_str(), rs.damping_ratio, rs.cumulative_dir_mass_ratio * 100.0),
                Some(("Base Shear".into(), format!("{:.1} N", rs.base_shear_n))),
                None,
            );
            format_html_viewer(&exec.mesh, &vm_mpa, Some(&rs.nodal_disp_vec), &meta)
        }
        SimulationOutcome::TopOpt(tp) => {
            let r = &tp.optimized_static;
            let vm = scale_slice(&r.nodal_von_mises, 1e-6);
            render_static_html(
                &tp.optimized_mesh,
                title,
                "SIMP Topology Optimized".into(),
                mat_id,
                "Von Mises",
                "MPa",
                &vm,
                r.max_von_mises * 1e-6,
                r,
                None,
                None,
                Some(("Mass Saved".into(), format!("-{:.1}%", tp.mass_reduction_pct))),
                None,
            )
        }
        SimulationOutcome::ParamOptimize(po) => {
            let r = &po.optimized_static;
            let vm = scale_slice(&r.nodal_von_mises, 1e-6);
            let opt_svg = build_param_opt_svg(po);
            render_static_html(
                &po.optimized_mesh,
                title,
                format!("Parametric Size Optimized ({} evals)", po.total_evals),
                mat_id,
                "Von Mises",
                "MPa",
                &vm,
                r.max_von_mises * 1e-6,
                r,
                None,
                None,
                Some(("Mass Saved".into(), format!("-{:.1}%", po.mass_reduction_pct))),
                Some(opt_svg),
            )
        }
    }
}

/// Export an interactive zero-CDN single-file HTML5 3D viewer directly from any executed simulation.
pub fn write_html_for_executed(path: &Path, exec: &ExecutedSimulation) -> Result<()> {
    write_bytes_ensuring_dir(path, format_html_for_executed(exec).as_bytes())
}

#[inline(never)]
fn wrap_svg_card(title: &str, h: usize, inner: &str) -> String {
    format!(
        "<div class='ctl'><div style='font-weight:600;color:#e2e8f0'>{title}</div>\
        <svg viewBox='0 0 260 {h}' style='width:100%;height:{h}px;background:#0b1120;border:1px solid #243452;border-radius:4px'>{inner}</svg></div>"
    )
}

#[inline(never)]
fn svg_polyline_norm(pts: &[(f64, f64)], h_scale: f64) -> String {
    let mut s = String::new();
    for &(xn, yn) in pts {
        let x = 8.0 + xn.clamp(0.0, 1.0) * 244.0;
        let y = 78.0 - yn.clamp(0.0, 1.0) * h_scale;
        let _ = write!(s, "{x:.1},{y:.1} ");
    }
    s
}

#[inline(never)]
fn svg_single_line_card(title: &str, color: &str, norm: &[(f64, f64)], h_scale: f64, note: &str) -> String {
    let pts = svg_polyline_norm(norm, h_scale);
    wrap_svg_card(
        title,
        88,
        &format!(
            "<polyline fill='none' stroke='{color}' stroke-width='2' points='{pts}'/>\
            <text x='8' y='13' fill='#94a3b8' font-size='9'>{note}</text>"
        ),
    )
}

#[inline(never)]
fn build_frf_svg(hm: &HarmonicResult) -> String {
    if hm.sweep.len() < 2 {
        return String::new();
    }
    let f_min = hm.sweep.first().map(|p| p.freq_hz).unwrap_or(0.0);
    let f_max = hm.sweep.last().map(|p| p.freq_hz).unwrap_or(1.0).max(f_min + 1e-6);
    let a_max = hm.peak_amplitude_m.max(1e-12);
    let norm: Vec<(f64, f64)> = hm
        .sweep
        .iter()
        .map(|p| ((p.freq_hz - f_min) / (f_max - f_min), p.max_amplitude_m / a_max))
        .collect();
    svg_single_line_card(
        &format!("FRF Sweep ({f_min:.0}..{f_max:.0} Hz)"),
        "#38bdf8",
        &norm,
        66.0,
        &format!("Peak {:.1}Hz (Q={:.1}x)", hm.peak_freq_hz, hm.peak_amplification_q),
    )
}

fn build_loadcase_bar_svg(env: &LoadcaseEnvelopeResult) -> String {
    if env.cases.is_empty() {
        return String::new();
    }
    let peak = env.envelope_max_von_mises.max(1e-6);
    let h_svg = (env.cases.len() * 20 + 18).max(48);
    let mut bars = String::new();
    for (i, c) in env.cases.iter().enumerate() {
        let y = 14 + i * 20;
        let vm = c.result.max_von_mises;
        let w = ((vm / peak).clamp(0.0, 1.0) * 150.0).max(2.0);
        let fill = if i == env.governing_loadcase_idx {
            "#ef4444"
        } else {
            "#38bdf8"
        };
        let label = c.name.chars().take(12).collect::<String>();
        let _ = write!(
            bars,
            "<text x='6' y='{yt}' fill='#cbd5e1' font-size='9'>{label}</text>\
             <rect x='74' y='{y}' width='{w:.1}' height='12' rx='2' fill='{fill}'/>\
             <text x='228' y='{yt}' fill='#94a3b8' font-size='9'>{vm_mpa:.1}</text>",
            yt = y + 9,
            vm_mpa = vm * 1e-6
        );
    }
    wrap_svg_card("Loadcase Envelope (MPa)", h_svg, &bars)
}

fn build_psd_log_log_svg(rv: &RandomVibResult) -> String {
    if rv.response_psd.len() < 2 {
        return String::new();
    }
    let f_min = rv.response_psd.first().map(|p| p.freq_hz).unwrap_or(1.0).max(1e-3);
    let f_max = rv
        .response_psd
        .last()
        .map(|p| p.freq_hz)
        .unwrap_or(1000.0)
        .max(f_min * 1.1);
    let lf0 = f_min.log10();
    let lf1 = f_max.log10();
    let mut s_lo = f64::INFINITY;
    let mut s_hi = f64::NEG_INFINITY;
    for p in &rv.response_psd {
        for &v in &[p.input_accel_g2_hz, p.resp_accel_g2_hz] {
            if v > 1e-12 {
                s_lo = s_lo.min(v);
                s_hi = s_hi.max(v);
            }
        }
    }
    if !(s_lo.is_finite() && s_hi.is_finite() && s_hi > 0.0) {
        return String::new();
    }
    let ls0 = (s_lo * 0.5).max(1e-12).log10();
    let ls1 = (s_hi * 2.0).max(s_lo * 10.0).log10();
    let span_f = (lf1 - lf0).max(1e-6);
    let span_s = (ls1 - ls0).max(1e-6);

    let mut in_pts = String::new();
    let mut resp_pts = String::new();
    for p in &rv.response_psd {
        let x = 8.0 + ((p.freq_hz.max(1e-3).log10() - lf0) / span_f).clamp(0.0, 1.0) * 244.0;
        let yi = 78.0
            - ((p.input_accel_g2_hz.max(1e-12).log10() - ls0) / span_s).clamp(0.0, 1.0) * 64.0;
        let yr = 78.0
            - ((p.resp_accel_g2_hz.max(1e-12).log10() - ls0) / span_s).clamp(0.0, 1.0) * 64.0;
        let _ = write!(in_pts, "{x:.1},{yi:.1} ");
        let _ = write!(resp_pts, "{x:.1},{yr:.1} ");
    }
    wrap_svg_card(
        &format!("Log-Log Response PSD ({f_min:.0}..{f_max:.0} Hz)"),
        88,
        &format!(
            "<polyline fill='none' stroke='#64748b' stroke-dasharray='3,2' stroke-width='1.5' points='{in_pts}'/>\
            <polyline fill='none' stroke='#22d3ee' stroke-width='2' points='{resp_pts}'/>\
            <text x='8' y='13' fill='#94a3b8' font-size='9'>Out {:.1} Grms | 3s VM {:.1} MPa</text>",
            rv.max_accel_1sigma_g,
            rv.max_vm_3sigma_pa * 1e-6
        ),
    )
}

#[inline(never)]
fn build_time_history_svg(td: &TransientDynamicResult) -> String {
    if td.time_history.len() < 2 {
        return String::new();
    }
    let t_max = td.duration_s.max(1e-9);
    let d_max = td.peak_displacement_m.max(1e-12);
    let norm: Vec<(f64, f64)> = td
        .time_history
        .iter()
        .map(|s| (s.time_s / t_max, s.max_displacement_m / d_max))
        .collect();
    svg_single_line_card(
        &format!("Time History (0..{:.1} ms)", t_max * 1e3),
        "#f59e0b",
        &norm,
        66.0,
        &format!("Peak {:.3}mm @ {:.1}ms", d_max * 1e3, td.peak_time_s * 1e3),
    )
}

#[inline(never)]
fn build_creep_svg(cr: &CreepResult) -> String {
    if cr.time_history.len() < 2 {
        return String::new();
    }
    let t_max = cr.duration_hours.max(1e-9);
    let ec_max = cr.max_eq_creep_strain.max(1e-12);
    let vm_max = cr
        .initial_max_von_mises_pa
        .max(cr.final_max_von_mises_pa)
        .max(1.0);
    let norm_ec: Vec<(f64, f64)> = cr
        .time_history
        .iter()
        .map(|s| (s.time_hours / t_max, s.max_eq_creep_strain / ec_max))
        .collect();
    let norm_vm: Vec<(f64, f64)> = cr
        .time_history
        .iter()
        .map(|s| (s.time_hours / t_max, s.max_von_mises_pa / vm_max))
        .collect();
    let pts_ec = svg_polyline_norm(&norm_ec, 62.0);
    let pts_vm = svg_polyline_norm(&norm_vm, 62.0);
    wrap_svg_card(
        &format!("Creep Strain &amp; Stress Relaxation (0..{t_max:.0} h)"),
        88,
        &format!(
            "<polyline fill='none' stroke='#38bdf8' stroke-width='1.6' stroke-dasharray='3,2' points='{pts_vm}'/>\
            <polyline fill='none' stroke='#f59e0b' stroke-width='2' points='{pts_ec}'/>\
            <text x='8' y='13' fill='#f59e0b' font-size='8.5'>eps_c {:.4}%</text>\
            <text x='128' y='13' fill='#38bdf8' font-size='8.5'>VM {:.0}-&gt;{:.0} MPa</text>",
            ec_max * 100.0,
            cr.initial_max_von_mises_pa * 1e-6,
            cr.final_max_von_mises_pa * 1e-6
        ),
    )
}

#[inline(never)]
fn build_param_opt_svg(po: &ParamOptResult) -> String {
    if po.history.len() < 2 {
        return String::new();
    }
    let m_max = po
        .history
        .iter()
        .map(|s| s.mass_kg)
        .fold(po.initial_mass_kg, f64::max)
        .max(1e-9);
    let n = (po.history.len() - 1).max(1) as f64;
    let norm: Vec<(f64, f64)> = po
        .history
        .iter()
        .enumerate()
        .map(|(i, s)| (i as f64 / n, s.mass_kg / m_max))
        .collect();
    svg_single_line_card(
        &format!("Parametric Optimization ({} evals)", po.total_evals),
        "#10b981",
        &norm,
        60.0,
        &format!(
            "Mass {:.3}-&gt;{:.3}kg (-{:.1}%) FoS {:.2}x",
            po.initial_mass_kg, po.optimized_mass_kg, po.mass_reduction_pct, po.optimized_fos
        ),
    )
}

#[inline(never)]
fn build_thermal_shock_svg(ts: &ThermalShockResult) -> String {
    if ts.time_history.len() < 2 {
        return String::new();
    }
    let t_max = ts.duration_s.max(1e-9);
    let vm_max = ts.peak_von_mises_pa.max(1.0);
    let norm: Vec<(f64, f64)> = ts
        .time_history
        .iter()
        .map(|s| (s.time_s / t_max, s.max_von_mises_pa / vm_max))
        .collect();
    svg_single_line_card(
        &format!("Thermal Shock Stress History (0..{t_max:.2} s)"),
        "#ef4444",
        &norm,
        62.0,
        &format!(
            "Peak {:.1}MPa @ {:.2}s (Amp {:.2}x)",
            ts.peak_von_mises_pa * 1e-6,
            ts.critical_time_s,
            ts.shock_amplification
        ),
    )
}

/// Compact structured JSON summary for 3D Transient Thermal Shock thermo-elastic analysis.
#[inline(never)]
pub fn thermal_shock_summary_json(ts: &ThermalShockResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_r4(&mut m, "initial_temp_c", ts.initial_temp_c);
    j_r4(&mut m, "ref_temp_c", ts.ref_temp_c);
    j_r4(&mut m, "duration_s", ts.duration_s);
    j_r4(&mut m, "critical_time_s", ts.critical_time_s);
    j_num(&mut m, "critical_step", ts.critical_step as f64);
    j_r4(&mut m, "peak_von_mises_mpa", ts.peak_von_mises_pa * 1e-6);
    j_r4(&mut m, "final_von_mises_mpa", ts.final_von_mises_pa * 1e-6);
    j_r4(&mut m, "shock_amplification", ts.shock_amplification);
    j_r4(&mut m, "max_temp_gradient_c_per_mm", ts.max_temp_gradient_c_per_mm);
    j_r4(&mut m, "biot_number", ts.biot_number);
    j_r4(&mut m, "min_safety_factor", ts.min_safety_factor);
    j_r6(&mut m, "peak_displacement_mm", ts.peak_static.max_displacement * 1e3);
    j_r4(&mut m, "peak_temp_min_c", ts.peak_thermal.min_temp_c);
    j_r4(&mut m, "peak_temp_max_c", ts.peak_thermal.max_temp_c);
    let hist: Vec<JsonValue> = ts
        .time_history
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            j_r4(&mut sm, "time_s", s.time_s);
            j_r4(&mut sm, "min_temp_c", s.min_temp_c);
            j_r4(&mut sm, "max_temp_c", s.max_temp_c);
            j_r4(&mut sm, "max_temp_grad_c_per_mm", s.max_temp_grad_c_per_mm);
            j_r4(&mut sm, "max_von_mises_mpa", s.max_von_mises_pa * 1e-6);
            j_r4(&mut sm, "max_principal_mpa", s.max_principal_pa * 1e-6);
            JsonValue::Object(sm)
        })
        .collect();
    j_val(&mut m, "time_history", JsonValue::Array(hist));
    JsonValue::Object(m)
}

/// Full JSON report for 3D Transient Thermal Shock coupled analysis.
#[inline(never)]
pub fn thermal_shock_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    ts: &ThermalShockResult,
) -> JsonValue {
    let mut m = report_header("transient_thermal_shock", model_name, Some(mat), Some(mesh));
    j_r4(&mut m, "peak_von_mises_mpa", ts.peak_von_mises_pa * 1e-6);
    j_r4(&mut m, "min_safety_factor", ts.min_safety_factor);
    j_val(&mut m, "thermal_shock", thermal_shock_summary_json(ts));
    j_r4(&mut m, "total_time_ms", ts.total_time_ms);
    JsonValue::Object(m)
}

/// Compact structured JSON summary for 3D Electro-Thermal / Joule Heating.
pub fn electro_thermal_summary_json(et: &ElectroThermalResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_r6(&mut m, "min_voltage_v", et.min_voltage_v);
    j_r6(&mut m, "max_voltage_v", et.max_voltage_v);
    j_r6(&mut m, "voltage_drop_v", et.voltage_drop_v);
    j_r4(&mut m, "total_current_a", et.total_current_a);
    j_num(&mut m, "resistance_ohm", et.resistance_ohm);
    j_r4(&mut m, "joule_power_w", et.joule_power_w);
    j_r4(&mut m, "max_current_density_a_mm2", et.max_current_density_a_mm2);
    j_r4(&mut m, "min_temp_c", et.thermal_result.min_temp_c);
    j_r4(&mut m, "max_temp_c", et.thermal_result.max_temp_c);
    j_r4(&mut m, "avg_temp_c", et.thermal_result.avg_temp_c);
    if let Some(ref st) = et.static_result {
        j_r4(&mut m, "max_von_mises_mpa", st.max_von_mises * 1e-6);
        j_r4(&mut m, "min_safety_factor", st.min_safety_factor);
        j_r6(&mut m, "max_displacement_mm", st.max_displacement * 1e3);
    }
    JsonValue::Object(m)
}

/// Full JSON report for 3D Electro-Thermal / Electro-Thermal-Mechanical Joule Heating.
pub fn electro_thermal_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    et: &ElectroThermalResult,
) -> JsonValue {
    let base = thermal_result_to_json(
        model_name,
        mesh,
        mat,
        &et.thermal_result,
        et.static_result.as_ref(),
    );
    let mut m = match base {
        JsonValue::Object(map) => map,
        _ => BTreeMap::new(),
    };
    j_val(&mut m, "analysis", JsonValue::String(
            if et.static_result.is_some() {
                "electro_thermal_mechanical"
            } else {
                "electro_thermal"
            }
            .into(),
        ));
    j_val(&mut m, "electro_thermal", electro_thermal_summary_json(et));
    j_r4(&mut m, "electrical_solve_time_ms", et.electrical_solve_time_ms);
    j_r4(&mut m, "total_time_ms", et.total_time_ms);
    JsonValue::Object(m)
}

pub fn thermal_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    th: &ThermalResult,
    coupled: Option<&StaticResult>,
) -> JsonValue {
    let mut m = report_header(
        if coupled.is_some() {
            "thermo_elastic"
        } else {
            "steady_thermal"
        },
        model_name,
        Some(mat),
        Some(mesh),
    );
    j_r4(&mut m, "min_temp_c", th.min_temp_c);
    j_r4(&mut m, "max_temp_c", th.max_temp_c);
    j_r4(&mut m, "avg_temp_c", th.avg_temp_c);
    j_r4(&mut m, "heat_in_w", th.total_heat_in_w);
    j_r4(&mut m, "heat_convected_w", th.total_heat_convected_w);
    if th.total_heat_radiated_w.abs() > 1e-9 {
        j_r4(&mut m, "heat_radiated_w", th.total_heat_radiated_w);
    }
    j_r4(&mut m, "solve_time_ms", th.solve_time_ms);
    if let Some(st) = coupled {
        j_r4(&mut m, "thermal_stress_max_vm_mpa", st.max_von_mises * 1e-6);
        j_r4(&mut m, "thermal_stress_min_fos", st.min_safety_factor);
        j_r6(&mut m, "thermal_max_expansion_mm", st.max_displacement * 1e3);
    }
    JsonValue::Object(m)
}

/// Compact structured JSON summary for 3D Acoustic Helmholtz cavity eigenmodes.
pub fn acoustic_summary_json(ac: &AcousticResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_str(&mut m, "medium", &ac.medium);
    j_r4(&mut m, "speed_of_sound_m_s", ac.speed_of_sound_m_s);
    j_r6(&mut m, "cavity_volume_m3", ac.cavity_volume_m3);
    j_bool(&mut m, "is_closed_cavity", ac.is_closed_cavity);
    j_num(
        &mut m,
        "pressure_release_nodes",
        ac.pressure_release_node_count as f64,
    );
    let modes_arr: Vec<JsonValue> = ac
        .modes
        .iter()
        .map(|md| {
            let mut mm = BTreeMap::new();
            j_num(&mut mm, "mode", md.mode_index as f64);
            j_r4(&mut mm, "freq_hz", md.frequency_hz);
            j_r4(&mut mm, "wavelength_m", md.wavelength_m);
            j_r4(&mut mm, "wavenumber_rad_m", md.wavenumber_rad_m);
            j_r4(&mut mm, "nodal_plane_fraction", md.nodal_plane_fraction);
            j_str(&mut mm, "dominant_axis", &md.dominant_axis);
            JsonValue::Object(mm)
        })
        .collect();
    j_val(&mut m, "modes", JsonValue::Array(modes_arr));
    JsonValue::Object(m)
}

/// Full JSON report for a 3D Acoustic Helmholtz cavity modal solve.
pub fn acoustic_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    ac: &AcousticResult,
) -> JsonValue {
    let mut m = report_header("acoustic_helmholtz", model_name, None, Some(mesh));
    j_val(&mut m, "acoustic", acoustic_summary_json(ac));
    j_r4(&mut m, "assembly_time_ms", ac.assembly_time_ms);
    j_r4(&mut m, "solve_time_ms", ac.solve_time_ms);
    j_num(&mut m, "subspace_iters", ac.subspace_iters as f64);
    JsonValue::Object(m)
}

/// Compact structured JSON summary for a 6-DOF Superelement Port Compliance & Stiffness solve.
pub fn port_stiffness_summary_json(ps: &PortStiffnessResult) -> JsonValue {
    let mat6 = |a: &[[f64; 6]; 6]| -> JsonValue {
        JsonValue::Array(
            a.iter()
                .map(|row| JsonValue::Array(row.iter().map(|&v| JsonValue::Number(v)).collect()))
                .collect(),
        )
    };
    let mut m = BTreeMap::new();
    j_str(&mut m, "port", &ps.port_name);
    j_vec3_r4(&mut m, "port_centroid_mm", ps.port_centroid_m, 1e3);
    j_r6(&mut m, "port_area_m2", ps.port_area_m2);
    j_num(&mut m, "port_nodes", ps.port_node_count as f64);
    j_val(&mut m, "compliance_6x6", mat6(&ps.compliance_6x6));
    j_val(&mut m, "stiffness_6x6", mat6(&ps.stiffness_6x6));
    j_slice_r4(&mut m, "direct_stiffness_n_per_mm", &ps.direct_stiffness_n_per_mm);
    j_slice_r4(&mut m, "rotational_stiffness_nm_per_deg", &ps.rotational_stiffness_nm_per_deg);
    j_r4(
        &mut m,
        "min_trans_stiffness_n_per_mm",
        ps.min_trans_stiffness_n_per_mm,
    );
    j_slice_r4(&mut m, "min_trans_stiffness_dir", &ps.min_trans_stiffness_dir);
    j_num(&mut m, "reciprocity_error", ps.reciprocity_rel_err);
    j_num(&mut m, "inversion_residual", ps.inversion_residual);
    JsonValue::Object(m)
}

/// Full JSON report for a 6-DOF Superelement Port Stiffness solve.
pub fn port_stiffness_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    ps: &PortStiffnessResult,
) -> JsonValue {
    let mut m = report_header("port_stiffness_6dof", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "total_mass_kg", ps.total_mass_kg);
    j_val(&mut m, "port_stiffness", port_stiffness_summary_json(ps));
    j_str(&mut m, "solver", &ps.solver_name);
    j_r4(&mut m, "assembly_time_ms", ps.assembly_time_ms);
    j_r4(&mut m, "solve_time_ms", ps.solve_time_ms);
    JsonValue::Object(m)
}

/// Compact structured JSON summary for 3D Darcy Porous Media Seepage.
pub fn darcy_summary_json(dr: &DarcyResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_str(&mut m, "medium", &dr.medium);
    j_num(&mut m, "viscosity_pa_s", dr.viscosity_pa_s);
    j_r4(&mut m, "min_pressure_pa", dr.min_pressure_pa);
    j_r4(&mut m, "max_pressure_pa", dr.max_pressure_pa);
    j_r4(&mut m, "pressure_drop_pa", dr.pressure_drop_pa);
    j_num(&mut m, "total_flow_m3_s", dr.total_flow_m3_s);
    j_r6(&mut m, "total_flow_lpm", dr.total_flow_lpm);
    j_num(&mut m, "max_darcy_velocity_m_s", dr.max_darcy_velocity_m_s);
    j_num(&mut m, "effective_permeability_m2", dr.effective_permeability_m2);
    j_r4(&mut m, "max_hydraulic_gradient", dr.max_hydraulic_gradient);
    j_r4(&mut m, "critical_hydraulic_gradient", dr.critical_hydraulic_gradient);
    j_r4(&mut m, "piping_safety_factor", dr.piping_safety_factor);
    j_bool(&mut m, "piping_passes", dr.piping_passes);
    JsonValue::Object(m)
}

/// Build VTU fields for 3D Biot Poroelasticity / Terzaghi Consolidation.
pub fn vtu_fields_from_poroelastic(pe: &PoroelasticResult) -> VtuFields {
    VtuFields {
        point_scalars: vec![
            ("PorePressure_Pa".into(), pe.darcy_result.pressures_pa.clone()),
            (
                "EffectiveVonMises_MPa".into(),
                scale_slice(&pe.static_result.nodal_von_mises, 1e-6),
            ),
        ],
        point_vectors: vec![("Displacement_m".into(), pe.static_result.displacements.clone())],
        cell_scalars: vec![(
            "ElementEffVonMises_MPa".into(),
            scale_slice(&pe.static_result.element_von_mises, 1e-6),
        )],
    }
}

/// Compact structured JSON summary for 3D Biot Poroelasticity & Terzaghi Consolidation.
#[inline(never)]
pub fn poroelastic_summary_json(pe: &PoroelasticResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_bool(&mut m, "is_transient", pe.is_transient);
    j_r4(&mut m, "biot_alpha", pe.biot_alpha);
    j_num(&mut m, "specific_storage_1_pa", pe.specific_storage_1_pa);
    j_num(&mut m, "consolidation_coeff_m2_s", pe.consolidation_coeff_m2_s);
    j_r4(&mut m, "drainage_length_m", pe.drainage_length_m);
    j_r4(&mut m, "max_pore_pressure_pa", pe.darcy_result.max_pressure_pa);
    j_r6(&mut m, "max_displacement_mm", pe.static_result.max_displacement * 1e3);
    j_r4(&mut m, "max_effective_vm_mpa", pe.static_result.max_von_mises * 1e-6);
    j_r4(&mut m, "max_total_vm_mpa", pe.max_total_vm_pa * 1e-6);
    j_r4(&mut m, "min_total_principal_mpa", pe.min_total_principal_pa * 1e-6);
    j_num(&mut m, "volumetric_strain_avg", pe.volumetric_strain_avg);
    j_r4(&mut m, "min_safety_factor", pe.static_result.min_safety_factor);
    j_r4(&mut m, "final_consolidation_degree", pe.final_consolidation_degree);
    j_r4(&mut m, "final_time_factor_tv", pe.final_time_factor_tv);
    if !pe.consolidation_history.is_empty() {
        let hist: Vec<JsonValue> = pe
            .consolidation_history
            .iter()
            .map(|s| {
                let mut sm = BTreeMap::new();
                j_num(&mut sm, "step", s.step as f64);
                j_r4(&mut sm, "time_s", s.time_s);
                j_r4(&mut sm, "time_factor_tv", s.time_factor_tv);
                j_r4(&mut sm, "avg_pressure_pa", s.avg_pressure_pa);
                j_r4(&mut sm, "consolidation_degree", s.consolidation_degree);
                j_r6(&mut sm, "max_disp_mm", s.max_disp_mm);
                JsonValue::Object(sm)
            })
            .collect();
        j_val(&mut m, "consolidation_history", JsonValue::Array(hist));
    }
    JsonValue::Object(m)
}

/// Build VTU fields for 3D Fickian Diffusion & Chemical Swelling Stress.
pub fn vtu_fields_from_diffusion(ds: &DiffusionStressResult) -> VtuFields {
    VtuFields {
        point_scalars: vec![
            ("Concentration".into(), ds.concentrations.clone()),
            (
                "VonMises_MPa".into(),
                scale_slice(&ds.peak_static.nodal_von_mises, 1e-6),
            ),
        ],
        point_vectors: vec![("Displacement_m".into(), ds.peak_static.displacements.clone())],
        cell_scalars: vec![(
            "ElementVonMises_MPa".into(),
            scale_slice(&ds.peak_static.element_von_mises, 1e-6),
        )],
    }
}

/// Compact structured JSON summary for 3D Fickian Diffusion & Chemical Swelling Stress.
#[inline(never)]
pub fn diffusion_stress_summary_json(ds: &DiffusionStressResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_bool(&mut m, "is_transient", ds.is_transient);
    j_num(&mut m, "diffusivity_m2_s", ds.diffusivity_m2_s);
    j_num(&mut m, "swelling_coeff", ds.swelling_coeff);
    j_r6(&mut m, "min_conc", ds.min_conc);
    j_r6(&mut m, "max_conc", ds.max_conc);
    j_r6(&mut m, "avg_conc", ds.avg_conc);
    j_num(&mut m, "total_flux", ds.total_flux);
    j_num(&mut m, "max_grad", ds.max_grad);
    j_r4(&mut m, "critical_time_s", ds.critical_time_s);
    j_r4(&mut m, "peak_von_mises_mpa", ds.peak_von_mises_pa * 1e-6);
    j_r4(&mut m, "max_tensile_mpa", ds.max_tensile_principal_pa * 1e-6);
    j_r4(&mut m, "min_compressive_mpa", ds.min_compressive_principal_pa * 1e-6);
    j_r4(&mut m, "min_safety_factor", ds.min_safety_factor);
    if !ds.time_history.is_empty() {
        let hist: Vec<JsonValue> = ds
            .time_history
            .iter()
            .map(|s| {
                let mut sm = BTreeMap::new();
                j_num(&mut sm, "step", s.step as f64);
                j_r4(&mut sm, "time_s", s.time_s);
                j_r6(&mut sm, "avg_conc", s.avg_conc);
                j_r6(&mut sm, "max_conc", s.max_conc);
                j_r4(&mut sm, "max_vm_mpa", s.max_vm_mpa);
                j_r4(&mut sm, "max_tensile_mpa", s.max_tensile_mpa);
                JsonValue::Object(sm)
            })
            .collect();
        j_val(&mut m, "time_history", JsonValue::Array(hist));
    }
    JsonValue::Object(m)
}

/// Compact inline SVG Campbell Diagram (natural frequency vs RPM + 1X & 2X synchronous rays).
#[inline(never)]
fn build_campbell_svg(cb: &CampbellResult) -> String {
    let (w, h, pad) = (268.0_f64, 128.0_f64, 24.0_f64);
    let r_max = cb.rpm_max.max(1.0);
    let mut f_max = (2.0 * r_max / 60.0).max(1.0);
    for sp in &cb.speed_points {
        for &f in &sp.frequencies_hz {
            f_max = f_max.max(f);
        }
    }
    f_max *= 1.08;
    let sx = |rpm: f64| pad + (rpm / r_max).clamp(0.0, 1.0) * (w - 2.0 * pad);
    let sy = |hz: f64| (h - pad) - (hz / f_max).clamp(0.0, 1.0) * (h - 2.0 * pad);
    let mut svg = String::with_capacity(1400);
    let _ = write!(
        svg,
        "<svg width=\"100%\" viewBox=\"0 0 268 128\" style=\"background:#0a1222;border-radius:6px;margin-top:6px\">\
         <text x=\"6\" y=\"12\" fill=\"#94a3b8\" font-size=\"8\">Campbell Diagram (Hz vs RPM, 1X/2X)</text>"
    );
    // 1X & 2X excitation rays
    for (ord, col) in [(1.0_f64, "#f59e0b"), (2.0_f64, "#fb7185")] {
        let f_end = ord * r_max / 60.0;
        let _ = write!(
            svg,
            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"{col}\" stroke-width=\"1\" stroke-dasharray=\"3,2\"/>",
            sx(0.0), sy(0.0), sx(r_max), sy(f_end)
        );
    }
    let cols = ["#38bdf8", "#34d399", "#a78bfa", "#facc15"];
    let n_modes = cb
        .speed_points
        .first()
        .map(|p| p.frequencies_hz.len())
        .unwrap_or(0);
    for mk in 0..n_modes.min(4) {
        let mut pts = String::new();
        for sp in &cb.speed_points {
            let f = sp.frequencies_hz.get(mk).copied().unwrap_or(0.0);
            let _ = write!(pts, "{:.1},{:.1} ", sx(sp.rpm), sy(f));
        }
        let _ = write!(
            svg,
            "<polyline fill=\"none\" stroke=\"{}\" stroke-width=\"1.5\" points=\"{pts}\"/>",
            cols[mk % cols.len()]
        );
    }
    for cs in &cb.critical_speeds {
        let _ = write!(
            svg,
            "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3\" fill=\"#ef4444\"/>",
            sx(cs.critical_rpm),
            sy(cs.frequency_hz)
        );
    }
    svg.push_str("</svg>");
    svg
}

/// Compact structured JSON summary for 3D Rotordynamics Campbell Diagram & Critical Speeds.
#[inline(never)]
pub fn campbell_summary_json(cb: &CampbellResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_vec3_r4(&mut m, "axis", cb.axis, 1.0);
    j_r4(&mut m, "rpm_min", cb.rpm_min);
    j_r4(&mut m, "rpm_max", cb.rpm_max);
    if let Some(op) = cb.operating_rpm {
        j_r4(&mut m, "operating_rpm", op);
    }
    if let Some(margin) = cb.min_separation_margin_pct {
        j_r4(&mut m, "min_separation_margin_pct", margin);
    }
    if let Some(nr) = cb.nearest_critical_rpm {
        j_r4(&mut m, "nearest_critical_rpm", nr);
    }
    j_bool(&mut m, "critical_speed_risk", cb.critical_speed_risk);
    let sp_arr: Vec<JsonValue> = cb
        .speed_points
        .iter()
        .map(|sp| {
            let mut sm = BTreeMap::new();
            j_r4(&mut sm, "rpm", sp.rpm);
            j_slice_r4(&mut sm, "frequencies_hz", &sp.frequencies_hz);
            JsonValue::Object(sm)
        })
        .collect();
    j_val(&mut m, "speed_points", JsonValue::Array(sp_arr));
    let cs_arr: Vec<JsonValue> = cb
        .critical_speeds
        .iter()
        .map(|cs| {
            let mut cm = BTreeMap::new();
            j_num(&mut cm, "mode", cs.mode_index as f64);
            j_num(&mut cm, "order", cs.engine_order as f64);
            j_r4(&mut cm, "critical_rpm", cs.critical_rpm);
            j_r4(&mut cm, "frequency_hz", cs.frequency_hz);
            JsonValue::Object(cm)
        })
        .collect();
    j_val(&mut m, "critical_rpms", JsonValue::Array(cs_arr));
    JsonValue::Object(m)
}

/// Full JSON report for 3D Rotordynamics Campbell Diagram.
pub fn campbell_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    cb: &CampbellResult,
) -> JsonValue {
    let mut m = report_header("rotordynamics_campbell", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "total_mass_kg", cb.total_mass_kg);
    j_val(&mut m, "campbell", campbell_summary_json(cb));
    j_r4(&mut m, "solve_time_ms", cb.total_time_ms);
    JsonValue::Object(m)
}

/// Full JSON report for 3D Biot Poroelasticity & Terzaghi Consolidation.
pub fn poroelastic_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    pe: &PoroelasticResult,
) -> JsonValue {
    let mut m = report_header("poroelastic", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "total_mass_kg", pe.static_result.total_mass_kg);
    j_val(&mut m, "poroelastic", poroelastic_summary_json(pe));
    j_r4(&mut m, "solve_time_ms", pe.total_time_ms);
    JsonValue::Object(m)
}

/// Build VTU fields for 3D Frictionless Unilateral Augmented Lagrangian Contact.
pub fn vtu_fields_from_contact(ct: &ContactResult) -> VtuFields {
    VtuFields {
        point_scalars: vec![
            (
                "ContactPressure_MPa".into(),
                scale_slice(&ct.nodal_contact_pressure_pa, 1e-6),
            ),
            (
                "VonMises_MPa".into(),
                scale_slice(&ct.static_result.nodal_von_mises, 1e-6),
            ),
        ],
        point_vectors: vec![("Displacement_m".into(), ct.static_result.displacements.clone())],
        cell_scalars: vec![(
            "ElementVonMises_MPa".into(),
            scale_slice(&ct.static_result.element_von_mises, 1e-6),
        )],
    }
}

/// Compact structured JSON summary for 3D Frictionless Unilateral Augmented Lagrangian Contact.
#[inline(never)]
pub fn contact_summary_json(ct: &ContactResult) -> JsonValue {
    let r = &ct.static_result;
    let mut m = BTreeMap::new();
    j_bool(&mut m, "converged", ct.converged);
    j_num(&mut m, "active_contact_nodes", ct.active_contact_nodes as f64);
    j_num(&mut m, "total_candidate_nodes", ct.total_candidate_nodes as f64);
    j_r6(&mut m, "total_contact_force_n", ct.total_contact_force_n);
    j_vec3_r4(&mut m, "net_contact_force_vec_n", ct.net_contact_force_vec_n, 1.0);
    j_r6(&mut m, "max_contact_pressure_mpa", ct.max_contact_pressure_pa * 1e-6);
    j_num(&mut m, "min_gap_m", ct.min_gap_m);
    j_num(&mut m, "max_penetration_m", ct.max_penetration_m);
    j_num(&mut m, "max_complementarity_err", ct.max_complementarity_err);
    j_num(&mut m, "outer_iterations", ct.outer_iterations as f64);
    j_num(&mut m, "total_linear_solves", ct.total_linear_solves as f64);
    j_r4(&mut m, "max_von_mises_mpa", r.max_von_mises * 1e-6);
    j_r6(&mut m, "max_displacement_mm", r.max_displacement * 1e3);
    j_r4(&mut m, "min_safety_factor", r.min_safety_factor);
    let planes: Vec<JsonValue> = ct
        .plane_summaries
        .iter()
        .map(|p| {
            let mut pm = BTreeMap::new();
            j_str(&mut pm, "name", &p.name);
            j_num(&mut pm, "active_nodes", p.active_nodes as f64);
            j_num(&mut pm, "candidate_nodes", p.candidate_nodes as f64);
            j_r6(&mut pm, "normal_force_n", p.normal_force_n);
            j_r6(&mut pm, "max_pressure_mpa", p.max_pressure_pa * 1e-6);
            j_num(&mut pm, "min_gap_m", p.min_gap_m);
            JsonValue::Object(pm)
        })
        .collect();
    j_val(&mut m, "planes", JsonValue::Array(planes));
    JsonValue::Object(m)
}

/// Full JSON report for 3D Frictionless Unilateral Augmented Lagrangian Contact.
#[inline(never)]
pub fn contact_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    ct: &ContactResult,
) -> JsonValue {
    let mut m = report_header("unilateral_contact", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "total_mass_kg", ct.static_result.total_mass_kg);
    j_val(&mut m, "contact_analysis", contact_summary_json(ct));
    j_r4(&mut m, "solve_time_ms", ct.total_time_ms);
    JsonValue::Object(m)
}

/// Full JSON report for 3D Fickian Diffusion & Chemical Swelling Stress.
pub fn diffusion_stress_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    ds: &DiffusionStressResult,
) -> JsonValue {
    let mut m = report_header("diffusion_stress", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "total_mass_kg", ds.peak_static.total_mass_kg);
    j_val(&mut m, "diffusion_stress", diffusion_stress_summary_json(ds));
    j_r4(&mut m, "solve_time_ms", ds.total_time_ms);
    JsonValue::Object(m)
}

/// Full JSON report for a 3D Darcy Porous Media Seepage solve.
pub fn darcy_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    dr: &DarcyResult,
) -> JsonValue {
    let mut m = report_header("darcy_seepage", model_name, None, Some(mesh));
    j_val(&mut m, "darcy_seepage", darcy_summary_json(dr));
    j_r4(&mut m, "solve_time_ms", dr.solve_time_ms);
    JsonValue::Object(m)
}

pub fn modal_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    modal: &ModalResult,
) -> JsonValue {
    let mut m = report_header("modal", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "total_mass_kg", modal.total_mass_kg);
    j_val(&mut m, "cumulative_effective_mass_xyz_kg", JsonValue::Array(
            modal
                .cumulative_effective_mass_kg
                .iter()
                .map(|&v| JsonValue::Number(round6(v)))
                .collect(),
        ));
    j_val(&mut m, "cumulative_mass_ratios_xyz", JsonValue::Array(
            modal
                .cumulative_mass_ratios
                .iter()
                .map(|&v| JsonValue::Number(round4(v)))
                .collect(),
        ));
    j_val(&mut m, "modal_mass_90pct_pass_xyz", JsonValue::Array(
            modal
                .modal_mass_90pct_pass
                .iter()
                .map(|&b| JsonValue::Bool(b))
                .collect(),
        ));
    j_r4(&mut m, "solve_time_ms", modal.solve_time_ms);
    let modes_arr: Vec<JsonValue> = modal
        .modes
        .iter()
        .map(|mode| {
            let mut mm = BTreeMap::new();
            j_num(&mut mm, "mode", mode.mode_index as f64);
            j_r4(&mut mm, "frequency_hz", mode.frequency_hz);
            j_str(&mut mm, "dominant_axis", &mode.dominant_axis);
            j_val(&mut mm, "participation_xyz", JsonValue::Array(
                    mode.participation_ratios
                        .iter()
                        .map(|&r| JsonValue::Number(round4(r)))
                        .collect(),
                ));
            JsonValue::Object(mm)
        })
        .collect();
    j_val(&mut m, "modes", JsonValue::Array(modes_arr));
    JsonValue::Object(m)
}

pub fn topopt_result_to_json(
    model_name: &str,
    mat: &Material,
    res: &TopOptResult,
) -> JsonValue {
    let mut m = report_header("simp_topology_optimization", model_name, Some(mat), None);
    j_r4(&mut m, "mass_reduction_pct", res.mass_reduction_pct);
    j_r6(&mut m, "baseline_mass_kg", res.baseline_static.total_mass_kg);
    j_r6(&mut m, "optimized_mass_kg", res.optimized_static.total_mass_kg);
    j_r4(&mut m, "baseline_max_vm_mpa", res.baseline_static.max_von_mises * 1e-6);
    j_r4(&mut m, "optimized_max_vm_mpa", res.optimized_static.max_von_mises * 1e-6);
    j_r4(&mut m, "baseline_fos", res.baseline_static.min_safety_factor);
    j_r4(&mut m, "optimized_fos", res.optimized_static.min_safety_factor);
    j_num(&mut m, "iterations", res.history.len() as f64);
    j_r4(&mut m, "total_time_ms", res.total_time_ms);
    JsonValue::Object(m)
}

/// Compact structured JSON summary for CNC Parametric Size Optimization (`solve: optimize(...)`).
pub fn param_optimize_summary_json(po: &ParamOptResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_str(&mut m, "objective", &po.objective);
    j_bool(&mut m, "feasible", po.feasible);
    j_r6(&mut m, "initial_mass_kg", po.initial_mass_kg);
    j_r6(&mut m, "optimized_mass_kg", po.optimized_mass_kg);
    j_r4(&mut m, "mass_reduction_pct", po.mass_reduction_pct);
    j_r4(&mut m, "min_fos_target", po.min_fos_target);
    if let Some(d) = po.max_disp_limit_mm {
        j_r4(&mut m, "max_disp_limit_mm", d);
    }
    if let Some(f) = po.min_freq_limit_hz {
        j_r4(&mut m, "min_freq_limit_hz", f);
    }
    j_r4(&mut m, "initial_fos", po.initial_fos);
    j_r4(&mut m, "optimized_fos", po.optimized_fos);
    j_r4(&mut m, "optimized_max_vm_mpa", po.optimized_max_vm_mpa);
    j_r4(&mut m, "optimized_max_disp_mm", po.optimized_max_disp_mm);
    if let Some(f1) = po.optimized_first_freq_hz {
        j_r4(&mut m, "optimized_first_freq_hz", f1);
    }
    j_num(&mut m, "total_evals", po.total_evals as f64);
    j_r4(&mut m, "total_time_ms", po.total_time_ms);
    let mut bp = BTreeMap::new();
    for (n, v, _) in &po.best_params {
        j_r6(&mut bp, n, *v);
    }
    j_val(&mut m, "best_params", JsonValue::Object(bp));
    let mut ip = BTreeMap::new();
    for (n, v, _) in &po.initial_params {
        j_r6(&mut ip, n, *v);
    }
    j_val(&mut m, "initial_params", JsonValue::Object(ip));
    let hist: Vec<JsonValue> = po
        .history
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            j_num(&mut sm, "eval", s.eval_index as f64);
            let mut pm = BTreeMap::new();
            for (n, v) in &s.params {
                j_r6(&mut pm, n, *v);
            }
            j_val(&mut sm, "params", JsonValue::Object(pm));
            j_r6(&mut sm, "mass_kg", s.mass_kg);
            j_r4(&mut sm, "fos", s.min_fos);
            j_r4(&mut sm, "max_vm_mpa", s.max_vm_mpa);
            j_r4(&mut sm, "max_disp_mm", s.max_disp_mm);
            j_bool(&mut sm, "feasible", s.feasible);
            JsonValue::Object(sm)
        })
        .collect();
    j_val(&mut m, "history", JsonValue::Array(hist));
    JsonValue::Object(m)
}

/// Full JSON report for CNC Parametric Size Optimization.
pub fn param_optimize_result_to_json(
    model_name: &str,
    mat: &Material,
    po: &ParamOptResult,
) -> JsonValue {
    let mut m = report_header(
        "parametric_size_optimization",
        model_name,
        Some(mat),
        Some(&po.optimized_mesh),
    );
    j_val(&mut m, "param_optimize", param_optimize_summary_json(po));
    JsonValue::Object(m)
}

/// Build VTU visualization fields from a 3D Piezoelectric Coupled FEA result.
pub fn vtu_fields_from_piezo(pz: &PiezoResult) -> VtuFields {
    VtuFields {
        point_scalars: vec![
            ("ElectricPotential_V".into(), pz.voltages_v.clone()),
            (
                "VonMises_MPa".into(),
                scale_slice(&pz.static_result.nodal_von_mises, 1e-6),
            ),
        ],
        point_vectors: vec![("Displacement_m".into(), pz.static_result.displacements.clone())],
        cell_scalars: vec![(
            "ElementVonMises_MPa".into(),
            scale_slice(&pz.static_result.element_von_mises, 1e-6),
        )],
    }
}

/// Compact structured JSON summary for 3D Bidirectional Piezoelectric Coupled FEA.
#[inline(never)]
pub fn piezo_summary_json(pz: &PiezoResult) -> JsonValue {
    let mut m = BTreeMap::new();
    j_str(&mut m, "poling_axis", &pz.poling_axis);
    j_r6(&mut m, "max_disp_um", pz.max_disp_um);
    j_r4(&mut m, "open_circuit_voltage_v", pz.open_circuit_voltage_v);
    j_r4(&mut m, "blocked_force_n", pz.blocked_force_n);
    j_r4(&mut m, "total_charge_nc", pz.total_charge_nc);
    j_r4(&mut m, "capacitance_nf", pz.capacitance_nf);
    j_r4(&mut m, "coupling_k_eff", pz.coupling_k_eff);
    j_r4(&mut m, "max_electric_field_kv_mm", pz.max_electric_field_kv_mm);
    j_r4(&mut m, "depoling_limit_kv_mm", pz.depoling_limit_kv_mm);
    j_bool(&mut m, "depoling_risk", pz.depoling_risk);
    j_r4(
        &mut m,
        "max_von_mises_mpa",
        pz.static_result.max_von_mises * 1e-6,
    );
    j_r4(&mut m, "min_safety_factor", pz.static_result.min_safety_factor);
    j_num(&mut m, "schur_iterations", pz.schur_iterations as f64);
    JsonValue::Object(m)
}

/// Full JSON report for a 3D Piezoelectric Electro-Mechanical Coupled FEA solve.
pub fn piezo_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    pz: &PiezoResult,
) -> JsonValue {
    let mut m = report_header("piezoelectric", model_name, Some(mat), Some(mesh));
    j_r6(&mut m, "total_mass_kg", pz.static_result.total_mass_kg);
    j_val(&mut m, "piezoelectric", piezo_summary_json(pz));
    j_r4(&mut m, "solve_time_ms", pz.total_time_ms);
    JsonValue::Object(m)
}

/// Compact structured JSON array for 3D Multi-Material Region volume, mass, stress, and per-material FoS.
#[inline(never)]
pub fn material_regions_json(regions: &[MaterialRegionSummary]) -> JsonValue {
    JsonValue::Array(
        regions
            .iter()
            .map(|r| {
                let mut rm = BTreeMap::new();
                j_num(&mut rm, "material_index", r.material_index as f64);
                j_str(&mut rm, "material", &r.material_id);
                j_num(&mut rm, "elements", r.element_count as f64);
                j_r4(&mut rm, "volume_mm3", r.volume_m3 * 1e9);
                j_r6(&mut rm, "mass_kg", r.mass_kg);
                j_r4(&mut rm, "yield_strength_mpa", r.yield_strength_mpa);
                j_r4(&mut rm, "max_von_mises_mpa", r.max_von_mises_mpa);
                j_r4(&mut rm, "min_safety_factor", r.min_safety_factor);
                JsonValue::Object(rm)
            })
            .collect(),
    )
}

/// Unified VTU exporter for any `ExecutedSimulation` (shared by CLI and MCP).
#[inline(never)]
pub fn write_vtu_for_executed(path: &Path, exec: &ExecutedSimulation) -> Result<()> {
    let (mesh, mut fields) = match &exec.outcome {
        SimulationOutcome::Static(r) => (&exec.mesh, vtu_fields_from_static(r)),
        SimulationOutcome::LoadcaseEnvelope(env) => (&exec.mesh, vtu_fields_from_envelope(env)),
        SimulationOutcome::NonlinearStatic(nl) => (&exec.mesh, vtu_fields_from_static(&nl.static_result)),
        SimulationOutcome::Plastic(pl) => (&exec.mesh, vtu_fields_from_plastic(pl)),
        SimulationOutcome::Creep(cr) => (&exec.mesh, vtu_fields_from_creep(cr)),
        SimulationOutcome::Thermal(th) => (&exec.mesh, vtu_fields_from_thermal(th, None)),
        SimulationOutcome::ThermoElastic(th, st) => (&exec.mesh, vtu_fields_from_thermal(th, Some(st))),
        SimulationOutcome::ThermalShock(ts) => {
            (&exec.mesh, vtu_fields_from_thermal(&ts.peak_thermal, Some(&ts.peak_static)))
        }
        SimulationOutcome::ElectroThermal(et) => (&exec.mesh, vtu_fields_from_electro_thermal(et)),
        SimulationOutcome::Piezo(pz) => (&exec.mesh, vtu_fields_from_piezo(pz)),
        SimulationOutcome::Modal(md) => (&exec.mesh, vtu_fields_from_modal(md)),
        SimulationOutcome::PrestressedModal(pm) => (&exec.mesh, vtu_fields_from_modal(&pm.prestressed_modal)),
        SimulationOutcome::Campbell(cb) => (&exec.mesh, vtu_fields_from_modal(&cb.base_modal)),
        SimulationOutcome::Acoustic(ac) => (&exec.mesh, vtu_fields_from_acoustic(ac)),
        SimulationOutcome::PortStiffness(ps) => (&exec.mesh, vtu_fields_from_port_stiffness(ps)),
        SimulationOutcome::Darcy(dr) => (&exec.mesh, vtu_fields_from_darcy(dr)),
        SimulationOutcome::Poroelastic(pe) => (&exec.mesh, vtu_fields_from_poroelastic(pe)),
        SimulationOutcome::DiffusionStress(ds) => (&exec.mesh, vtu_fields_from_diffusion(ds)),
        SimulationOutcome::Contact(ct) => (&exec.mesh, vtu_fields_from_contact(ct)),
        SimulationOutcome::Harmonic(hm) => (&exec.mesh, vtu_fields_from_harmonic(hm)),
        SimulationOutcome::TransientDynamic(td) => (&exec.mesh, vtu_fields_from_dynamic(td)),
        SimulationOutcome::RandomVibration(rv) => (&exec.mesh, vtu_fields_from_random_vib(rv)),
        SimulationOutcome::ResponseSpectrum(rs) => (&exec.mesh, vtu_fields_from_spectrum(rs)),
        SimulationOutcome::TopOpt(tp) => (&tp.optimized_mesh, vtu_fields_from_static(&tp.optimized_static)),
        SimulationOutcome::ParamOptimize(po) => (&po.optimized_mesh, vtu_fields_from_static(&po.optimized_static)),
    };
    if mesh.is_multi_material() {
        fields.cell_scalars.push((
            "MaterialId".into(),
            (0..mesh.num_elements())
                .map(|ei| mesh.material_index_for_element(ei) as f64)
                .collect(),
        ));
    }
    write_vtu(path, mesh, &fields)
}

/// Unified JSON report serializer for any `ExecutedSimulation` with all attachments
/// (adaptive history, SCL, submodel, laminate, fracture, fatigue) — shared by CLI, MCP, and WASM API.
#[inline(never)]
pub fn executed_simulation_to_json(exec: &ExecutedSimulation) -> JsonValue {
    let mut report = match &exec.outcome {
        SimulationOutcome::Static(r) => {
            static_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, r)
        }
        SimulationOutcome::LoadcaseEnvelope(env) => {
            loadcase_envelope_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, env)
        }
        SimulationOutcome::NonlinearStatic(nl) => {
            nonlinear_static_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, nl)
        }
        SimulationOutcome::Plastic(pl) => {
            plastic_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, pl)
        }
        SimulationOutcome::Creep(cr) => {
            creep_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, cr)
        }
        SimulationOutcome::Thermal(th) => {
            thermal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, th, None)
        }
        SimulationOutcome::ThermoElastic(th, st) => {
            thermal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, th, Some(st))
        }
        SimulationOutcome::ThermalShock(ts) => {
            thermal_shock_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, ts)
        }
        SimulationOutcome::ElectroThermal(et) => {
            electro_thermal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, et)
        }
        SimulationOutcome::Piezo(pz) => {
            piezo_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, pz)
        }
        SimulationOutcome::Modal(md) => {
            modal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, md)
        }
        SimulationOutcome::PrestressedModal(pm) => {
            prestressed_modal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, pm)
        }
        SimulationOutcome::Campbell(cb) => {
            campbell_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, cb)
        }
        SimulationOutcome::Acoustic(ac) => acoustic_result_to_json(&exec.spec.name, &exec.mesh, ac),
        SimulationOutcome::PortStiffness(ps) => {
            port_stiffness_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, ps)
        }
        SimulationOutcome::Darcy(dr) => darcy_result_to_json(&exec.spec.name, &exec.mesh, dr),
        SimulationOutcome::Poroelastic(pe) => {
            poroelastic_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, pe)
        }
        SimulationOutcome::DiffusionStress(ds) => {
            diffusion_stress_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, ds)
        }
        SimulationOutcome::Contact(ct) => {
            contact_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, ct)
        }
        SimulationOutcome::Harmonic(hm) => {
            harmonic_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, hm)
        }
        SimulationOutcome::TransientDynamic(td) => {
            transient_dynamic_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, td)
        }
        SimulationOutcome::RandomVibration(rv) => {
            random_vib_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, rv)
        }
        SimulationOutcome::ResponseSpectrum(rs) => {
            response_spectrum_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, rs)
        }
        SimulationOutcome::TopOpt(tp) => {
            topopt_result_to_json(&exec.spec.name, &exec.material, tp)
        }
        SimulationOutcome::ParamOptimize(po) => {
            param_optimize_result_to_json(&exec.spec.name, &exec.material, po)
        }
    };
    attach_adaptive_history_json(&mut report, &exec.adaptive_history);
    attach_scl_json(&mut report, &exec.scl_results);
    attach_submodel_json(&mut report, exec.submodel_result.as_deref());
    attach_laminate_json(&mut report, exec.laminate_audit.as_ref());
    attach_fracture_json(&mut report, exec.fracture_audit.as_ref());
    attach_hertz_json(&mut report, exec.hertz_contact.as_ref());
    if let Some(st) = crate::dsl::primary_static_result(&exec.outcome) {
        if !st.material_regions.is_empty() {
            if let JsonValue::Object(ref mut map) = report {
                j_val(map, "material_regions", material_regions_json(&st.material_regions));
            }
        }
    }
    if let Some(f_spec) = exec.spec.fatigue {
        let peak_vm = match &exec.outcome {
            SimulationOutcome::LoadcaseEnvelope(env) => Some(env.envelope_max_von_mises),
            _ => crate::dsl::primary_static_result(&exec.outcome).map(|r| r.max_von_mises),
        };
        if let Some(vm) = peak_vm {
            let fres = evaluate_fatigue(&exec.material, vm, f_spec);
            attach_fatigue_json(&mut report, Some(&fres));
        }
    }
    report
}

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::lookup_material;
    use crate::structural::{StaticProblem, StructuralLoad, solve_static};

    #[test]
    fn test_vtu_and_json_export() {
        let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.2, 0.05, 0.05), 4, 2, 2);
        let mat = lookup_material("Al6061_T6").unwrap();
        let mut prob = StaticProblem::new(mat.clone());
        let fixed = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
        prob.fix_nodes(&fixed);
        let tip = mesh.select_faces(|f| (f.centroid.x - 0.2).abs() < 1e-6);
        prob.loads.push(StructuralLoad::TotalFaceForce {
            face_indices: tip,
            total_force: Vec3::new(0.0, -500.0, 0.0),
        });
        let res = solve_static(&mesh, &prob).unwrap();

        let fields = vtu_fields_from_static(&res);
        let xml = format_vtu(&mesh, &fields);
        assert!(xml.contains("<VTKFile type=\"UnstructuredGrid\""));
        assert!(xml.contains("Name=\"VonMises_MPa\""));
        assert!(xml.contains("Name=\"Displacement_m\""));

        let j = static_result_to_json("test_beam", &mesh, &mat, &res);
        assert!(j.to_json_pretty().contains("voigt.report.v1"));
    }
}
