use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::dsl::{AdaptiveStep, ExecutedSimulation, SimulationOutcome};
use crate::dynamics::TransientDynamicResult;
use crate::element::audit_mesh_quality;
use crate::error::Result;
use crate::harmonic::{FatigueResult, FractureResult, HarmonicResult, evaluate_fatigue};
use crate::json::JsonValue;
use crate::material::{LaminateAudit, Material};
use crate::math::Vec3;
use crate::mesh::{Element, VolumeMesh};
use crate::modal::{ModalResult, PrestressedModalResult};
use crate::nonlinear::NonlinearStaticResult;
use crate::plastic::{CreepResult, PlasticResult};
use crate::random_vib::{RandomVibResult, ResponseSpectrumResult};
use crate::report_gfx::auto_deform_scale;
use crate::structural::{
    LoadcaseEnvelopeResult, StaticResult, StressLinearizationResult, SubmodelResult,
};
use crate::thermal::{ElectroThermalResult, ThermalResult};
use crate::topopt::TopOptResult;

/// Named point/cell data bundle for VTK XML `.vtu` UnstructuredGrid export (ParaView native).
#[derive(Debug, Clone, Default)]
pub struct VtuFields {
    pub point_scalars: Vec<(String, Vec<f64>)>,
    pub point_vectors: Vec<(String, Vec<Vec3>)>,
    pub cell_scalars: Vec<(String, Vec<f64>)>,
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
        xml.push_str("      </CellData>\n");
    }

    xml.push_str("    </Piece>\n");
    xml.push_str("  </UnstructuredGrid>\n");
    xml.push_str("</VTKFile>\n");
    xml
}

pub fn write_vtu(path: &Path, mesh: &VolumeMesh, fields: &VtuFields) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, format_vtu(mesh, fields))?;
    Ok(())
}

/// Build VTU field bundle from a linear/orthotropic/contact static structural result.
pub fn vtu_fields_from_static(res: &StaticResult) -> VtuFields {
    let vm_mpa: Vec<f64> = res.nodal_von_mises.iter().map(|&v| v * 1e-6).collect();
    let p1_mpa: Vec<f64> = res
        .nodal_stresses
        .iter()
        .map(|s| s.principal_stresses()[0] * 1e-6)
        .collect();
    let elem_vm_mpa: Vec<f64> = res.element_von_mises.iter().map(|&v| v * 1e-6).collect();
    let disp_mag_mm: Vec<f64> = res.displacements.iter().map(|d| d.norm() * 1e3).collect();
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

/// Build VTU field bundle from Newmark-beta transient dynamics peak instant.
pub fn vtu_fields_from_dynamic(td: &TransientDynamicResult) -> VtuFields {
    let vm_mpa: Vec<f64> = td.peak_nodal_von_mises.iter().map(|&v| v * 1e-6).collect();
    let mag_mm: Vec<f64> = td
        .peak_displacements
        .iter()
        .map(|d| d.norm() * 1e3)
        .collect();
    VtuFields {
        point_scalars: vec![
            ("PeakVonMises_MPa".into(), vm_mpa),
            ("PeakDisplacement_mm".into(), mag_mm),
        ],
        point_vectors: vec![("PeakDisplacement_m".into(), td.peak_displacements.clone())],
        cell_scalars: Vec::new(),
    }
}

/// Build VTU field bundle from a multi-loadcase static envelope solve.
pub fn vtu_fields_from_envelope(env: &LoadcaseEnvelopeResult) -> VtuFields {
    let vm_mpa: Vec<f64> = env
        .envelope_nodal_von_mises
        .iter()
        .map(|&v| v * 1e-6)
        .collect();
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
            ("Envelope_VonMises_MPa".into(), vm_mpa),
            ("Governing_Loadcase_Idx".into(), gov_idx),
        ],
        point_vectors: vec![("Governing_Displacement_m".into(), disp)],
        cell_scalars: Vec::new(),
    }
}

/// Build VTU field bundle from Random Vibration PSD (1σ/3σ Von Mises, Grms & displacement).
pub fn vtu_fields_from_random_vib(rv: &RandomVibResult) -> VtuFields {
    let vm_1s: Vec<f64> = rv.nodal_vm_1sigma_pa.iter().map(|&v| v * 1e-6).collect();
    let vm_3s: Vec<f64> = rv.nodal_vm_3sigma_pa.iter().map(|&v| v * 1e-6).collect();
    let d_1s_mm: Vec<f64> = rv.nodal_disp_1sigma_m.iter().map(|&v| v * 1e3).collect();
    VtuFields {
        point_scalars: vec![
            ("VonMises_3Sigma_MPa".into(), vm_3s),
            ("VonMises_1Sigma_MPa".into(), vm_1s),
            ("Accel_Grms".into(), rv.nodal_accel_1sigma_g.clone()),
            ("Disp_1Sigma_mm".into(), d_1s_mm),
        ],
        point_vectors: vec![("Disp_3Sigma_m".into(), rv.nodal_disp_3sigma_vec.clone())],
        cell_scalars: Vec::new(),
    }
}

/// Build VTU field bundle from harmonic FRF peak resonance results.
pub fn vtu_fields_from_harmonic(hm: &HarmonicResult) -> VtuFields {
    let mag_mm: Vec<f64> = hm
        .peak_displacements
        .iter()
        .map(|d| d.norm() * 1e3)
        .collect();
    VtuFields {
        point_scalars: vec![(
            format!("HarmonicPeak_{:.1}Hz_mm", hm.peak_freq_hz),
            mag_mm,
        )],
        point_vectors: vec![("PeakDisplacement_m".into(), hm.peak_displacements.clone())],
        cell_scalars: Vec::new(),
    }
}

/// Build VTU field bundle from modal analysis results.
pub fn vtu_fields_from_modal(modal: &ModalResult) -> VtuFields {
    let mut f = VtuFields::default();
    for m in &modal.modes {
        let mag: Vec<f64> = m.displacements.iter().map(|d| d.norm()).collect();
        f.point_scalars.push((
            format!("Mode{}_{:.1}Hz_Mag", m.mode_index, m.frequency_hz),
            mag,
        ));
        f.point_vectors.push((
            format!("Mode{}_{:.1}Hz_Vec", m.mode_index, m.frequency_hz),
            m.displacements.clone(),
        ));
    }
    f
}

/// Serialize a static simulation summary to a structured JSON report.
pub fn static_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    res: &StaticResult,
) -> JsonValue {
    let q = audit_mesh_quality(mesh);
    let mut m = BTreeMap::new();
    m.insert("schema".into(), JsonValue::String("voigt.report.v1".into()));
    m.insert("analysis".into(), JsonValue::String("linear_static".into()));
    m.insert("model".into(), JsonValue::String(model_name.into()));
    m.insert("material".into(), JsonValue::String(mat.id.clone()));
    m.insert("nodes".into(), JsonValue::Number(q.num_nodes as f64));
    m.insert("elements".into(), JsonValue::Number(q.num_elements as f64));
    m.insert("dofs".into(), JsonValue::Number(q.structural_dofs as f64));
    m.insert(
        "min_scaled_jacobian".into(),
        JsonValue::Number(round4(q.min_scaled_jacobian)),
    );
    m.insert(
        "mass_kg".into(),
        JsonValue::Number(round6(res.total_mass_kg)),
    );
    m.insert(
        "max_von_mises_mpa".into(),
        JsonValue::Number(round4(res.max_von_mises * 1e-6)),
    );
    m.insert(
        "yield_strength_mpa".into(),
        JsonValue::Number(round4(mat.yield_strength * 1e-6)),
    );
    m.insert(
        "yield_ratio".into(),
        JsonValue::Number(round4(res.yield_ratio)),
    );
    m.insert(
        "min_safety_factor".into(),
        JsonValue::Number(round4(res.min_safety_factor)),
    );
    m.insert(
        "max_displacement_mm".into(),
        JsonValue::Number(round6(res.max_displacement * 1e3)),
    );
    m.insert(
        "max_principal_mpa".into(),
        JsonValue::Number(round4(res.max_principal_stress * 1e-6)),
    );
    m.insert(
        "min_principal_mpa".into(),
        JsonValue::Number(round4(res.min_principal_stress * 1e-6)),
    );
    m.insert(
        "hotspot_mm".into(),
        JsonValue::Array(vec![
            JsonValue::Number(round4(res.max_von_mises_pos.x * 1e3)),
            JsonValue::Number(round4(res.max_von_mises_pos.y * 1e3)),
            JsonValue::Number(round4(res.max_von_mises_pos.z * 1e3)),
        ]),
    );
    m.insert(
        "zz_error_pct".into(),
        JsonValue::Number(round4(res.zz_error_pct)),
    );
    if mat.is_orthotropic() {
        m.insert("orthotropic".into(), JsonValue::Bool(true));
        m.insert(
            "orientation_deg".into(),
            JsonValue::Array(
                mat.orientation_deg
                    .iter()
                    .map(|&a| JsonValue::Number(round4(a)))
                    .collect(),
            ),
        );
    }
    if let Some(fi) = res.max_tsai_wu_index {
        m.insert("max_tsai_wu_index".into(), JsonValue::Number(round4(fi)));
    }
    if let Some(sr) = res.min_tsai_wu_fos {
        m.insert("min_tsai_wu_fos".into(), JsonValue::Number(round4(sr)));
    }
    if res.contact_iterations > 0 {
        m.insert(
            "contact_active_nodes".into(),
            JsonValue::Number(res.contact_active_nodes as f64),
        );
        m.insert(
            "contact_detached_nodes".into(),
            JsonValue::Number(res.contact_detached_nodes as f64),
        );
        m.insert(
            "contact_iterations".into(),
            JsonValue::Number(res.contact_iterations as f64),
        );
    }
    if !res.anchor_reactions.is_empty() {
        let rx_arr: Vec<JsonValue> = res
            .anchor_reactions
            .iter()
            .map(|r| {
                let mut rm = BTreeMap::new();
                rm.insert("anchor".into(), JsonValue::String(r.anchor.clone()));
                rm.insert("nodes".into(), JsonValue::Number(r.node_count as f64));
                rm.insert(
                    "force_n".into(),
                    JsonValue::Array(vec![
                        JsonValue::Number(round4(r.force_n.x)),
                        JsonValue::Number(round4(r.force_n.y)),
                        JsonValue::Number(round4(r.force_n.z)),
                    ]),
                );
                rm.insert(
                    "moment_nm".into(),
                    JsonValue::Array(vec![
                        JsonValue::Number(round4(r.moment_nm.x)),
                        JsonValue::Number(round4(r.moment_nm.y)),
                        JsonValue::Number(round4(r.moment_nm.z)),
                    ]),
                );
                let w = r.wrench_6dof();
                rm.insert(
                    "wrench_6dof".into(),
                    JsonValue::Array(w.iter().map(|&v| JsonValue::Number(round4(v))).collect()),
                );
                JsonValue::Object(rm)
            })
            .collect();
        m.insert("reactions".into(), JsonValue::Array(rx_arr));

        let mut eq = BTreeMap::new();
        eq.insert(
            "applied_force_n".into(),
            JsonValue::Array(vec![
                JsonValue::Number(round4(res.applied_force_sum.x)),
                JsonValue::Number(round4(res.applied_force_sum.y)),
                JsonValue::Number(round4(res.applied_force_sum.z)),
            ]),
        );
        eq.insert(
            "reaction_force_n".into(),
            JsonValue::Array(vec![
                JsonValue::Number(round4(res.reaction_force_sum.x)),
                JsonValue::Number(round4(res.reaction_force_sum.y)),
                JsonValue::Number(round4(res.reaction_force_sum.z)),
            ]),
        );
        eq.insert(
            "force_residual_n".into(),
            JsonValue::Number(round6((res.applied_force_sum + res.reaction_force_sum).norm())),
        );
        eq.insert(
            "applied_moment_nm".into(),
            JsonValue::Array(vec![
                JsonValue::Number(round4(res.applied_moment_sum.x)),
                JsonValue::Number(round4(res.applied_moment_sum.y)),
                JsonValue::Number(round4(res.applied_moment_sum.z)),
            ]),
        );
        eq.insert(
            "reaction_moment_nm".into(),
            JsonValue::Array(vec![
                JsonValue::Number(round4(res.reaction_moment_sum.x)),
                JsonValue::Number(round4(res.reaction_moment_sum.y)),
                JsonValue::Number(round4(res.reaction_moment_sum.z)),
            ]),
        );
        eq.insert(
            "moment_residual_nm".into(),
            JsonValue::Number(round6((res.applied_moment_sum + res.reaction_moment_sum).norm())),
        );
        m.insert("equilibrium".into(), JsonValue::Object(eq));
    }
    m.insert("solver".into(), JsonValue::String(res.solver_name.clone()));
    m.insert(
        "iterations".into(),
        JsonValue::Number(res.iterations as f64),
    );
    m.insert(
        "assembly_time_ms".into(),
        JsonValue::Number(round4(res.assembly_time_ms)),
    );
    m.insert(
        "solve_time_ms".into(),
        JsonValue::Number(round4(res.solve_time_ms)),
    );
    JsonValue::Object(m)
}

/// Serialize a multi-loadcase envelope result to structured JSON with per-loadcase breakdown.
pub fn loadcase_envelope_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    env: &LoadcaseEnvelopeResult,
) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("schema".into(), JsonValue::String("voigt.report.v1".into()));
    m.insert(
        "analysis".into(),
        JsonValue::String("static_loadcase_envelope".into()),
    );
    m.insert("model".into(), JsonValue::String(model_name.into()));
    m.insert("material".into(), JsonValue::String(mat.id.clone()));
    m.insert("nodes".into(), JsonValue::Number(mesh.num_nodes() as f64));
    m.insert(
        "elements".into(),
        JsonValue::Number(mesh.num_elements() as f64),
    );
    m.insert(
        "num_loadcases".into(),
        JsonValue::Number(env.cases.len() as f64),
    );
    m.insert(
        "governing_loadcase".into(),
        JsonValue::String(env.governing_loadcase.clone()),
    );
    m.insert(
        "envelope_max_vm_mpa".into(),
        JsonValue::Number(round4(env.envelope_max_von_mises * 1e-6)),
    );
    m.insert(
        "envelope_min_fos".into(),
        JsonValue::Number(round4(env.envelope_min_safety_factor)),
    );
    m.insert(
        "envelope_max_displacement_mm".into(),
        JsonValue::Number(round6(env.envelope_max_displacement * 1e3)),
    );
    m.insert(
        "hotspot_mm".into(),
        JsonValue::Array(vec![
            JsonValue::Number(round4(env.envelope_max_von_mises_pos.x * 1e3)),
            JsonValue::Number(round4(env.envelope_max_von_mises_pos.y * 1e3)),
            JsonValue::Number(round4(env.envelope_max_von_mises_pos.z * 1e3)),
        ]),
    );
    m.insert("solver".into(), JsonValue::String(env.solver_name.clone()));
    m.insert(
        "shared_setup_time_ms".into(),
        JsonValue::Number(round4(env.shared_setup_time_ms)),
    );
    m.insert(
        "total_time_ms".into(),
        JsonValue::Number(round4(env.total_time_ms)),
    );

    let cases_arr: Vec<JsonValue> = env
        .cases
        .iter()
        .map(|entry| {
            let mut cm = match static_result_to_json(&entry.name, mesh, mat, &entry.result) {
                JsonValue::Object(map) => map,
                _ => BTreeMap::new(),
            };
            cm.insert("loadcase".into(), JsonValue::String(entry.name.clone()));
            JsonValue::Object(cm)
        })
        .collect();
    m.insert("loadcases".into(), JsonValue::Array(cases_arr));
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
    m.insert(
        "analysis".into(),
        JsonValue::String("j2_elasto_plastic".into()),
    );
    m.insert(
        "max_eq_plastic_strain".into(),
        JsonValue::Number(round6(res.max_eq_plastic_strain)),
    );
    m.insert(
        "plastic_zone_pct".into(),
        JsonValue::Number(round4(res.plastic_zone_fraction * 100.0)),
    );
    m.insert(
        "hardening_modulus_mpa".into(),
        JsonValue::Number(round4(res.hardening_modulus_pa * 1e-6)),
    );
    m.insert(
        "tangent_modulus_ratio".into(),
        JsonValue::Number(round4(res.tangent_modulus_ratio)),
    );
    m.insert(
        "total_nr_iterations".into(),
        JsonValue::Number(res.total_nr_iterations as f64),
    );
    m.insert(
        "total_time_ms".into(),
        JsonValue::Number(round4(res.total_time_ms)),
    );
    let steps_arr: Vec<JsonValue> = res
        .load_steps
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            sm.insert("step".into(), JsonValue::Number(s.step as f64));
            sm.insert(
                "load_factor".into(),
                JsonValue::Number(round4(s.load_factor)),
            );
            sm.insert(
                "max_displacement_mm".into(),
                JsonValue::Number(round6(s.max_displacement * 1e3)),
            );
            sm.insert(
                "max_von_mises_mpa".into(),
                JsonValue::Number(round4(s.max_von_mises * 1e-6)),
            );
            sm.insert(
                "max_eq_plastic_strain".into(),
                JsonValue::Number(round6(s.max_eq_plastic_strain)),
            );
            sm.insert(
                "nr_iterations".into(),
                JsonValue::Number(s.nr_iterations as f64),
            );
            JsonValue::Object(sm)
        })
        .collect();
    m.insert("load_steps".into(), JsonValue::Array(steps_arr));
    JsonValue::Object(m)
}

/// Compact structured JSON summary of a 3D Norton creep & Larson-Miller rupture audit.
pub fn creep_summary_json(res: &CreepResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("duration_hours".into(), JsonValue::Number(round4(res.duration_hours)));
    m.insert("service_temp_c".into(), JsonValue::Number(round4(res.service_temp_c)));
    m.insert("norton_a".into(), JsonValue::Number(res.norton_a));
    m.insert("norton_n".into(), JsonValue::Number(round4(res.norton_n)));
    m.insert(
        "activation_q_kj_mol".into(),
        JsonValue::Number(round4(res.activation_q_kj_mol)),
    );
    m.insert(
        "initial_max_von_mises_mpa".into(),
        JsonValue::Number(round4(res.initial_max_von_mises_pa * 1e-6)),
    );
    m.insert(
        "final_max_von_mises_mpa".into(),
        JsonValue::Number(round4(res.final_max_von_mises_pa * 1e-6)),
    );
    m.insert(
        "stress_relaxation_pct".into(),
        JsonValue::Number(round4(res.stress_relaxation_pct)),
    );
    m.insert(
        "max_eq_creep_strain".into(),
        JsonValue::Number(round6(res.max_eq_creep_strain)),
    );
    m.insert(
        "max_eq_creep_strain_pct".into(),
        JsonValue::Number(round6(res.max_eq_creep_strain * 100.0)),
    );
    m.insert(
        "max_strain_limit_pct".into(),
        JsonValue::Number(round4(res.max_strain_limit_pct)),
    );
    m.insert(
        "larson_miller_c".into(),
        JsonValue::Number(round4(res.larson_miller_c)),
    );
    m.insert(
        "larson_miller_param".into(),
        JsonValue::Number(round4(res.larson_miller_param)),
    );
    m.insert(
        "rupture_time_hours".into(),
        JsonValue::Number(round4(res.rupture_time_hours)),
    );
    m.insert(
        "rupture_life_fos".into(),
        JsonValue::Number(round4(res.rupture_life_fos)),
    );
    m.insert(
        "strain_limit_passes".into(),
        JsonValue::Bool(res.strain_limit_passes),
    );
    m.insert(
        "rupture_passes".into(),
        JsonValue::Bool(res.rupture_passes),
    );
    m.insert(
        "total_substeps".into(),
        JsonValue::Number(res.total_substeps as f64),
    );
    let hist: Vec<JsonValue> = res
        .time_history
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            sm.insert("step".into(), JsonValue::Number(s.step as f64));
            sm.insert("time_hours".into(), JsonValue::Number(round4(s.time_hours)));
            sm.insert(
                "max_displacement_mm".into(),
                JsonValue::Number(round6(s.max_displacement_m * 1e3)),
            );
            sm.insert(
                "max_von_mises_mpa".into(),
                JsonValue::Number(round4(s.max_von_mises_pa * 1e-6)),
            );
            sm.insert(
                "max_eq_creep_strain".into(),
                JsonValue::Number(round6(s.max_eq_creep_strain)),
            );
            JsonValue::Object(sm)
        })
        .collect();
    m.insert("time_history".into(), JsonValue::Array(hist));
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
    m.insert("analysis".into(), JsonValue::String("norton_creep".into()));
    m.insert("creep_audit".into(), creep_summary_json(res));
    m.insert(
        "total_time_ms".into(),
        JsonValue::Number(round4(res.total_time_ms)),
    );
    JsonValue::Object(m)
}

/// Serialize a Total Lagrangian geometrically nonlinear large-deformation static result to JSON.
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
    m.insert(
        "analysis".into(),
        JsonValue::String("total_lagrangian_nonlinear_static".into()),
    );
    m.insert(
        "max_green_strain".into(),
        JsonValue::Number(round6(res.max_green_strain)),
    );
    m.insert("min_det_f".into(), JsonValue::Number(round6(res.min_det_f)));
    m.insert(
        "total_nr_iterations".into(),
        JsonValue::Number(res.total_nr_iterations as f64),
    );
    m.insert(
        "total_time_ms".into(),
        JsonValue::Number(round4(res.total_time_ms)),
    );
    let steps_arr: Vec<JsonValue> = res
        .load_steps
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            sm.insert("step".into(), JsonValue::Number(s.step as f64));
            sm.insert("load_factor".into(), JsonValue::Number(round4(s.load_factor)));
            sm.insert(
                "max_displacement_mm".into(),
                JsonValue::Number(round6(s.max_displacement * 1e3)),
            );
            sm.insert(
                "max_von_mises_mpa".into(),
                JsonValue::Number(round4(s.max_von_mises * 1e-6)),
            );
            sm.insert(
                "max_green_strain".into(),
                JsonValue::Number(round6(s.max_green_strain)),
            );
            sm.insert("min_det_f".into(), JsonValue::Number(round6(s.min_det_f)));
            sm.insert(
                "nr_iterations".into(),
                JsonValue::Number(s.nr_iterations as f64),
            );
            JsonValue::Object(sm)
        })
        .collect();
    m.insert("load_steps".into(), JsonValue::Array(steps_arr));
    JsonValue::Object(m)
}

/// Serialize an Implicit Newmark-beta Transient Structural Dynamics result to JSON.
pub fn transient_dynamic_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    td: &TransientDynamicResult,
) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("schema".into(), JsonValue::String("voigt.report.v1".into()));
    m.insert(
        "analysis".into(),
        JsonValue::String("transient_dynamic_newmark".into()),
    );
    m.insert("model".into(), JsonValue::String(model_name.into()));
    m.insert("material".into(), JsonValue::String(mat.id.clone()));
    m.insert("nodes".into(), JsonValue::Number(mesh.num_nodes() as f64));
    m.insert("elements".into(), JsonValue::Number(mesh.num_elements() as f64));
    m.insert("duration_s".into(), JsonValue::Number(round6(td.duration_s)));
    m.insert("dt_s".into(), JsonValue::Number(round6(td.dt_s)));
    m.insert("damping_ratio".into(), JsonValue::Number(round6(td.damping_ratio)));
    m.insert(
        "load_profile".into(),
        JsonValue::String(td.load_profile_name.clone()),
    );
    m.insert("peak_time_s".into(), JsonValue::Number(round6(td.peak_time_s)));
    m.insert(
        "peak_displacement_mm".into(),
        JsonValue::Number(round6(td.peak_displacement_m * 1e3)),
    );
    m.insert(
        "static_displacement_mm".into(),
        JsonValue::Number(round6(td.static_displacement_m * 1e3)),
    );
    m.insert("daf".into(), JsonValue::Number(round4(td.daf)));
    m.insert(
        "rayleigh_alpha_m".into(),
        JsonValue::Number(round6(td.rayleigh_alpha_m)),
    );
    m.insert(
        "rayleigh_beta_k".into(),
        JsonValue::Number(round6(td.rayleigh_beta_k)),
    );
    m.insert(
        "peak_von_mises_mpa".into(),
        JsonValue::Number(round4(td.peak_von_mises_pa * 1e-6)),
    );
    m.insert(
        "min_safety_factor".into(),
        JsonValue::Number(round4(td.min_safety_factor)),
    );
    let hist: Vec<JsonValue> = td
        .time_history
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            sm.insert("step".into(), JsonValue::Number(s.step as f64));
            sm.insert("time_s".into(), JsonValue::Number(round6(s.time_s)));
            sm.insert("load_scale".into(), JsonValue::Number(round4(s.load_scale)));
            sm.insert(
                "max_displacement_mm".into(),
                JsonValue::Number(round6(s.max_displacement_m * 1e3)),
            );
            sm.insert(
                "probe_displacement_mm".into(),
                JsonValue::Number(round6(s.probe_displacement_m * 1e3)),
            );
            sm.insert(
                "kinetic_energy_j".into(),
                JsonValue::Number(round6(s.kinetic_energy_j)),
            );
            sm.insert(
                "strain_energy_j".into(),
                JsonValue::Number(round6(s.strain_energy_j)),
            );
            sm.insert(
                "total_energy_j".into(),
                JsonValue::Number(round6(s.total_energy_j)),
            );
            JsonValue::Object(sm)
        })
        .collect();
    m.insert("time_history".into(), JsonValue::Array(hist));
    let mut ts_sum = BTreeMap::new();
    ts_sum.insert(
        "waveform".into(),
        JsonValue::String(td.load_profile_name.clone()),
    );
    ts_sum.insert("dt_s".into(), JsonValue::Number(round6(td.dt_s)));
    ts_sum.insert("daf".into(), JsonValue::Number(round4(td.daf)));
    ts_sum.insert(
        "peak_time_s".into(),
        JsonValue::Number(round6(td.peak_time_s)),
    );
    ts_sum.insert(
        "peak_displacement_mm".into(),
        JsonValue::Number(round6(td.peak_displacement_m * 1e3)),
    );
    m.insert("transient_structural".into(), JsonValue::Object(ts_sum));
    m.insert("solver".into(), JsonValue::String(td.solver_name.clone()));
    m.insert("solve_time_ms".into(), JsonValue::Number(round4(td.solve_time_ms)));
    JsonValue::Object(m)
}

/// Serialize a modal-superposition Harmonic Frequency Response (FRF) result to JSON.
pub fn harmonic_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    hm: &HarmonicResult,
) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("schema".into(), JsonValue::String("voigt.report.v1".into()));
    m.insert("analysis".into(), JsonValue::String("harmonic_frf".into()));
    m.insert("model".into(), JsonValue::String(model_name.into()));
    m.insert("material".into(), JsonValue::String(mat.id.clone()));
    m.insert("nodes".into(), JsonValue::Number(mesh.num_nodes() as f64));
    m.insert("elements".into(), JsonValue::Number(mesh.num_elements() as f64));
    m.insert("damping_ratio".into(), JsonValue::Number(round6(hm.damping_ratio)));
    m.insert("peak_freq_hz".into(), JsonValue::Number(round4(hm.peak_freq_hz)));
    m.insert(
        "peak_amplitude_mm".into(),
        JsonValue::Number(round6(hm.peak_amplitude_m * 1e3)),
    );
    m.insert(
        "static_amplitude_mm".into(),
        JsonValue::Number(round6(hm.static_amplitude_m * 1e3)),
    );
    m.insert(
        "peak_amplification_q".into(),
        JsonValue::Number(round4(hm.peak_amplification_q)),
    );
    m.insert(
        "modal_frequencies_hz".into(),
        JsonValue::Array(
            hm.modal_frequencies_hz
                .iter()
                .map(|&f| JsonValue::Number(round4(f)))
                .collect(),
        ),
    );
    let sweep_arr: Vec<JsonValue> = hm
        .sweep
        .iter()
        .map(|p| {
            let mut pm = BTreeMap::new();
            pm.insert("freq_hz".into(), JsonValue::Number(round4(p.freq_hz)));
            pm.insert(
                "max_amplitude_mm".into(),
                JsonValue::Number(round6(p.max_amplitude_m * 1e3)),
            );
            pm.insert(
                "probe_phase_deg".into(),
                JsonValue::Number(round4(p.probe_phase_deg)),
            );
            pm.insert(
                "amplification".into(),
                JsonValue::Number(round4(p.dynamic_amplification)),
            );
            JsonValue::Object(pm)
        })
        .collect();
    m.insert("frf_sweep".into(), JsonValue::Array(sweep_arr));
    m.insert("solve_time_ms".into(), JsonValue::Number(round4(hm.solve_time_ms)));
    JsonValue::Object(m)
}

/// Export Modal-Superposition Random Vibration PSD & Steinberg Fatigue results as structured JSON.
pub fn random_vib_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    rv: &RandomVibResult,
) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("schema".into(), JsonValue::String("voigt.report.v1".into()));
    m.insert(
        "analysis".into(),
        JsonValue::String("random_vibration_psd".into()),
    );
    m.insert("model".into(), JsonValue::String(model_name.into()));
    m.insert("material".into(), JsonValue::String(mat.id.clone()));
    m.insert("nodes".into(), JsonValue::Number(mesh.num_nodes() as f64));
    m.insert(
        "elements".into(),
        JsonValue::Number(mesh.num_elements() as f64),
    );
    m.insert("damping_ratio".into(), JsonValue::Number(round4(rv.damping_ratio)));
    m.insert("input_grms".into(), JsonValue::Number(round4(rv.input_grms)));
    m.insert(
        "max_disp_1sigma_mm".into(),
        JsonValue::Number(round6(rv.max_disp_1sigma_m * 1e3)),
    );
    m.insert(
        "max_disp_3sigma_mm".into(),
        JsonValue::Number(round6(rv.max_disp_3sigma_m * 1e3)),
    );
    m.insert(
        "max_accel_1sigma_g".into(),
        JsonValue::Number(round4(rv.max_accel_1sigma_g)),
    );
    m.insert(
        "max_accel_3sigma_g".into(),
        JsonValue::Number(round4(rv.max_accel_3sigma_g)),
    );
    m.insert(
        "max_vm_1sigma_mpa".into(),
        JsonValue::Number(round4(rv.max_vm_1sigma_pa * 1e-6)),
    );
    m.insert(
        "max_vm_3sigma_mpa".into(),
        JsonValue::Number(round4(rv.max_vm_3sigma_pa * 1e-6)),
    );
    m.insert(
        "total_mass_kg".into(),
        JsonValue::Number(round6(rv.total_mass_kg)),
    );

    let mut st = BTreeMap::new();
    st.insert(
        "duration_s".into(),
        JsonValue::Number(round4(rv.steinberg.duration_s)),
    );
    st.insert(
        "zero_crossing_hz".into(),
        JsonValue::Number(round4(rv.steinberg.zero_crossing_hz)),
    );
    st.insert(
        "total_cycles".into(),
        JsonValue::Number(rv.steinberg.total_cycles.round()),
    );
    st.insert(
        "damage_1sigma".into(),
        JsonValue::Number(round6(rv.steinberg.damage_1sigma)),
    );
    st.insert(
        "damage_2sigma".into(),
        JsonValue::Number(round6(rv.steinberg.damage_2sigma)),
    );
    st.insert(
        "damage_3sigma".into(),
        JsonValue::Number(round6(rv.steinberg.damage_3sigma)),
    );
    st.insert(
        "total_damage".into(),
        JsonValue::Number(round6(rv.steinberg.total_damage)),
    );
    st.insert("passes".into(), JsonValue::Bool(rv.steinberg.passes));
    st.insert(
        "fos_3sigma".into(),
        JsonValue::Number(round4(rv.steinberg.fos_3sigma)),
    );
    m.insert("steinberg_fatigue".into(), JsonValue::Object(st));

    let mp_arr: Vec<JsonValue> = rv
        .modal_participation
        .iter()
        .map(|mp| {
            let mut mm = BTreeMap::new();
            mm.insert("mode".into(), JsonValue::Number(mp.mode_number as f64));
            mm.insert("freq_hz".into(), JsonValue::Number(round4(mp.freq_hz)));
            mm.insert("gamma".into(), JsonValue::Number(round6(mp.gamma)));
            mm.insert(
                "effective_mass_kg".into(),
                JsonValue::Number(round6(mp.effective_mass_kg)),
            );
            mm.insert(
                "mass_fraction".into(),
                JsonValue::Number(round4(mp.mass_fraction)),
            );
            JsonValue::Object(mm)
        })
        .collect();
    m.insert("modal_participation".into(), JsonValue::Array(mp_arr));

    let psd_arr: Vec<JsonValue> = rv
        .response_psd
        .iter()
        .map(|p| {
            let mut pm = BTreeMap::new();
            pm.insert("freq_hz".into(), JsonValue::Number(round4(p.freq_hz)));
            pm.insert(
                "input_accel_g2_hz".into(),
                JsonValue::Number(round6(p.input_accel_g2_hz)),
            );
            pm.insert(
                "resp_accel_g2_hz".into(),
                JsonValue::Number(round6(p.resp_accel_g2_hz)),
            );
            pm.insert(
                "resp_disp_mm2_hz".into(),
                JsonValue::Number(round6(p.resp_disp_m2_hz * 1e6)),
            );
            pm.insert(
                "resp_vm_mpa2_hz".into(),
                JsonValue::Number(round6(p.resp_vm_mpa2_hz)),
            );
            JsonValue::Object(pm)
        })
        .collect();
    m.insert("response_psd".into(), JsonValue::Array(psd_arr));
    m.insert("solve_time_ms".into(), JsonValue::Number(round4(rv.solve_time_ms)));
    JsonValue::Object(m)
}

/// Build VTU visualization fields from a 3D Response Spectrum Analysis result.
pub fn vtu_fields_from_spectrum(rs: &ResponseSpectrumResult) -> VtuFields {
    let mut fs = VtuFields::default();
    fs.point_scalars.push((
        format!("spectral_von_mises_{}_mpa", rs.method.as_str().to_ascii_lowercase()),
        rs.nodal_von_mises_pa.iter().map(|&v| v * 1e-6).collect(),
    ));
    fs.point_scalars.push((
        "spectral_displacement_mm".into(),
        rs.nodal_disp_mag_m.iter().map(|&v| v * 1e3).collect(),
    ));
    fs.point_vectors
        .push(("spectral_displacement_m".into(), rs.nodal_disp_vec.clone()));
    fs.cell_scalars.push((
        "element_spectral_von_mises_mpa".into(),
        rs.element_von_mises_pa.iter().map(|&v| v * 1e-6).collect(),
    ));
    fs
}

/// Serialize a 3D Response Spectrum Analysis (`SRSS` / `CQC`) summary payload into JSON.
pub fn response_spectrum_summary_json(rs: &ResponseSpectrumResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("method".into(), JsonValue::String(rs.method.as_str().into()));
    m.insert(
        "damping_ratio".into(),
        JsonValue::Number(round4(rs.damping_ratio)),
    );
    m.insert(
        "excitation_dir".into(),
        JsonValue::Array(vec![
            JsonValue::Number(round4(rs.excitation_dir.x)),
            JsonValue::Number(round4(rs.excitation_dir.y)),
            JsonValue::Number(round4(rs.excitation_dir.z)),
        ]),
    );
    m.insert("base_shear_n".into(), JsonValue::Number(round4(rs.base_shear_n)));
    m.insert(
        "max_displacement_mm".into(),
        JsonValue::Number(round6(rs.max_disp_m * 1e3)),
    );
    m.insert(
        "max_von_mises_mpa".into(),
        JsonValue::Number(round4(rs.max_von_mises_pa * 1e-6)),
    );
    m.insert(
        "min_safety_factor".into(),
        JsonValue::Number(round4(rs.min_safety_factor)),
    );
    m.insert(
        "cumulative_dir_mass_ratio".into(),
        JsonValue::Number(round4(rs.cumulative_dir_mass_ratio)),
    );
    m.insert(
        "modal_mass_90pct_pass".into(),
        JsonValue::Bool(rs.modal_mass_90pct_pass),
    );
    m.insert(
        "cumulative_mass_ratios_xyz".into(),
        JsonValue::Array(
            rs.modal_result
                .cumulative_mass_ratios
                .iter()
                .map(|&v| JsonValue::Number(round4(v)))
                .collect(),
        ),
    );
    let modes_arr: Vec<JsonValue> = rs
        .mode_responses
        .iter()
        .map(|mr| {
            let mut mm = BTreeMap::new();
            mm.insert("mode".into(), JsonValue::Number(mr.mode_number as f64));
            mm.insert("freq_hz".into(), JsonValue::Number(round4(mr.freq_hz)));
            mm.insert("gamma".into(), JsonValue::Number(round6(mr.gamma)));
            mm.insert(
                "effective_mass_kg".into(),
                JsonValue::Number(round6(mr.effective_mass_kg)),
            );
            mm.insert(
                "mass_fraction".into(),
                JsonValue::Number(round4(mr.mass_fraction)),
            );
            mm.insert(
                "spectral_accel_g".into(),
                JsonValue::Number(round4(mr.spectral_accel_g)),
            );
            mm.insert(
                "modal_base_shear_n".into(),
                JsonValue::Number(round4(mr.modal_base_shear_n)),
            );
            mm.insert(
                "max_modal_disp_mm".into(),
                JsonValue::Number(round6(mr.max_modal_disp_m * 1e3)),
            );
            JsonValue::Object(mm)
        })
        .collect();
    m.insert("modes".into(), JsonValue::Array(modes_arr));
    JsonValue::Object(m)
}

/// Serialize a 3D Response Spectrum Analysis (`SRSS` / `CQC`) full report to JSON.
pub fn response_spectrum_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    rs: &ResponseSpectrumResult,
) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("schema".into(), JsonValue::String("voigt.report.v1".into()));
    m.insert(
        "analysis".into(),
        JsonValue::String("response_spectrum".into()),
    );
    m.insert("model".into(), JsonValue::String(model_name.into()));
    m.insert("material".into(), JsonValue::String(mat.id.clone()));
    m.insert("nodes".into(), JsonValue::Number(mesh.num_nodes() as f64));
    m.insert(
        "elements".into(),
        JsonValue::Number(mesh.num_elements() as f64),
    );
    m.insert(
        "total_mass_kg".into(),
        JsonValue::Number(round6(rs.modal_result.total_mass_kg)),
    );
    m.insert(
        "response_spectrum".into(),
        response_spectrum_summary_json(rs),
    );
    m.insert(
        "solve_time_ms".into(),
        JsonValue::Number(round4(rs.total_time_ms)),
    );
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
                sm.insert("name".into(), JsonValue::String(s.name.clone()));
                sm.insert(
                    "thickness_mm".into(),
                    JsonValue::Number(round4(s.thickness_m * 1e3)),
                );
                sm.insert("samples".into(), JsonValue::Number(s.num_samples as f64));
                sm.insert(
                    "membrane_pm_mpa".into(),
                    JsonValue::Number(round4(s.membrane_vm_mpa)),
                );
                sm.insert(
                    "bending_pb_mpa".into(),
                    JsonValue::Number(round4(s.bending_vm_mpa)),
                );
                sm.insert(
                    "pm_plus_pb_p0_mpa".into(),
                    JsonValue::Number(round4(s.membrane_plus_bending_p0_mpa)),
                );
                sm.insert(
                    "pm_plus_pb_p1_mpa".into(),
                    JsonValue::Number(round4(s.membrane_plus_bending_p1_mpa)),
                );
                sm.insert(
                    "pm_plus_pb_max_mpa".into(),
                    JsonValue::Number(round4(s.membrane_plus_bending_max_mpa)),
                );
                sm.insert(
                    "peak_f_mpa".into(),
                    JsonValue::Number(round4(s.peak_vm_mpa)),
                );
                sm.insert(
                    "allowable_sm_mpa".into(),
                    JsonValue::Number(round4(s.allowable_sm_mpa)),
                );
                sm.insert(
                    "membrane_fos".into(),
                    JsonValue::Number(round4(s.membrane_fos)),
                );
                sm.insert(
                    "membrane_bending_fos".into(),
                    JsonValue::Number(round4(s.membrane_bending_fos)),
                );
                sm.insert("asme_passes".into(), JsonValue::Bool(s.asme_passes));
                JsonValue::Object(sm)
            })
            .collect();
        map.insert("stress_linearization".into(), JsonValue::Array(arr));
    }
}

/// Attach 3D FEA cut-boundary submodeling results to any JSON report.
pub fn attach_submodel_json(report: &mut JsonValue, sub: Option<&SubmodelResult>) {
    let Some(s) = sub else {
        return;
    };
    if let JsonValue::Object(map) = report {
        let mut sm = BTreeMap::new();
        sm.insert(
            "elements".into(),
            JsonValue::Number(s.sub_mesh.num_elements() as f64),
        );
        sm.insert(
            "nodes".into(),
            JsonValue::Number(s.sub_mesh.num_nodes() as f64),
        );
        sm.insert(
            "cut_boundary_faces".into(),
            JsonValue::Number(s.cut_boundary_faces as f64),
        );
        sm.insert(
            "cut_boundary_nodes".into(),
            JsonValue::Number(s.cut_boundary_nodes as f64),
        );
        sm.insert(
            "max_cut_disp_mismatch_mm".into(),
            JsonValue::Number(round6(s.max_cut_disp_mismatch_m * 1e3)),
        );
        sm.insert(
            "global_max_von_mises_mpa".into(),
            JsonValue::Number(round4(s.global_max_von_mises * 1e-6)),
        );
        sm.insert(
            "submodel_max_von_mises_mpa".into(),
            JsonValue::Number(round4(s.submodel_max_von_mises * 1e-6)),
        );
        sm.insert(
            "submodel_min_safety_factor".into(),
            JsonValue::Number(round4(s.static_result.min_safety_factor)),
        );
        sm.insert(
            "submodel_zz_error_pct".into(),
            JsonValue::Number(round4(s.static_result.zz_error_pct)),
        );
        map.insert("submodel".into(), JsonValue::Object(sm));
    }
}

/// Serialize a Classical Laminate Theory (CLT) + First-Ply Failure audit into JSON.
pub fn laminate_audit_to_json(la: &LaminateAudit) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "base_material".into(),
        JsonValue::String(la.base_material_id.clone()),
    );
    m.insert("num_plies".into(), JsonValue::Number(la.num_plies as f64));
    m.insert(
        "full_angles_deg".into(),
        JsonValue::Array(
            la.full_angles_deg
                .iter()
                .map(|&a| JsonValue::Number(round4(a)))
                .collect(),
        ),
    );
    m.insert(
        "total_thickness_mm".into(),
        JsonValue::Number(round4(la.total_thickness_mm)),
    );
    m.insert("is_symmetric".into(), JsonValue::Bool(la.is_symmetric));
    m.insert("is_balanced".into(), JsonValue::Bool(la.is_balanced));
    m.insert(
        "b_coupling_norm".into(),
        JsonValue::Number(round6(la.b_coupling_norm)),
    );

    let mut eff = BTreeMap::new();
    eff.insert("ex_gpa".into(), JsonValue::Number(round4(la.ex_eff_gpa)));
    eff.insert("ey_gpa".into(), JsonValue::Number(round4(la.ey_eff_gpa)));
    eff.insert("gxy_gpa".into(), JsonValue::Number(round4(la.gxy_eff_gpa)));
    eff.insert("nu_xy".into(), JsonValue::Number(round4(la.nu_xy_eff)));
    m.insert("effective_engineering_constants".into(), JsonValue::Object(eff));

    let mut abd = BTreeMap::new();
    abd.insert(
        "a11_n_per_mm".into(),
        JsonValue::Number(round4(la.a11_n_per_mm)),
    );
    abd.insert(
        "a22_n_per_mm".into(),
        JsonValue::Number(round4(la.a22_n_per_mm)),
    );
    abd.insert("d11_n_mm".into(), JsonValue::Number(round4(la.d11_n_mm)));
    abd.insert("d22_n_mm".into(), JsonValue::Number(round4(la.d22_n_mm)));
    m.insert("abd_summary".into(), JsonValue::Object(abd));

    let mut fpf = BTreeMap::new();
    fpf.insert("ply_index".into(), JsonValue::Number(la.fpf_ply_index as f64));
    fpf.insert("angle_deg".into(), JsonValue::Number(round4(la.fpf_angle_deg)));
    fpf.insert(
        "reserve_factor".into(),
        JsonValue::Number(round4(la.fpf_reserve_factor)),
    );
    fpf.insert(
        "max_stress_rf".into(),
        JsonValue::Number(round4(la.fpf_max_stress_rf)),
    );
    fpf.insert(
        "tsai_wu_index".into(),
        JsonValue::Number(round4(la.fpf_tsai_wu_index)),
    );
    fpf.insert("mode".into(), JsonValue::String(la.fpf_mode.clone()));
    fpf.insert(
        "critical_node".into(),
        JsonValue::Number(la.critical_node as f64),
    );
    m.insert("first_ply_failure".into(), JsonValue::Object(fpf));

    let plies_arr: Vec<JsonValue> = la
        .plies
        .iter()
        .map(|p| {
            let mut pm = BTreeMap::new();
            pm.insert("ply".into(), JsonValue::Number(p.ply_index as f64));
            pm.insert("angle_deg".into(), JsonValue::Number(round4(p.angle_deg)));
            pm.insert("sigma_1_mpa".into(), JsonValue::Number(round4(p.sigma_1_mpa)));
            pm.insert("sigma_2_mpa".into(), JsonValue::Number(round4(p.sigma_2_mpa)));
            pm.insert("tau_12_mpa".into(), JsonValue::Number(round4(p.tau_12_mpa)));
            pm.insert(
                "tsai_wu_index".into(),
                JsonValue::Number(round4(p.tsai_wu_index)),
            );
            pm.insert("tsai_wu_rf".into(), JsonValue::Number(round4(p.tsai_wu_rf)));
            pm.insert(
                "max_stress_rf".into(),
                JsonValue::Number(round4(p.max_stress_rf)),
            );
            pm.insert("mode".into(), JsonValue::String(p.dominant_mode.clone()));
            JsonValue::Object(pm)
        })
        .collect();
    m.insert("plies".into(), JsonValue::Array(plies_arr));
    JsonValue::Object(m)
}

/// Attach Classical Laminate Theory (CLT) + First-Ply Failure audit to any JSON report.
pub fn attach_laminate_json(report: &mut JsonValue, la: Option<&LaminateAudit>) {
    let Some(audit) = la else {
        return;
    };
    if let JsonValue::Object(map) = report {
        map.insert("laminate_audit".into(), laminate_audit_to_json(audit));
    }
}

/// Serialize a Linear Elastic Fracture Mechanics (LEFM) & Paris crack-growth result into JSON.
pub fn fracture_result_to_json(fr: &FractureResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "crack_type".into(),
        JsonValue::String(fr.crack_type.as_str().into()),
    );
    m.insert(
        "sigma_max_mpa".into(),
        JsonValue::Number(round4(fr.sigma_max_mpa)),
    );
    m.insert(
        "delta_sigma_mpa".into(),
        JsonValue::Number(round4(fr.delta_sigma_mpa)),
    );
    m.insert(
        "stress_ratio_r".into(),
        JsonValue::Number(round4(fr.stress_ratio_r)),
    );
    m.insert(
        "initial_crack_mm".into(),
        JsonValue::Number(round4(fr.initial_crack_mm)),
    );
    m.insert("width_mm".into(), JsonValue::Number(round4(fr.width_mm)));
    m.insert(
        "geometry_factor_y0".into(),
        JsonValue::Number(round4(fr.geometry_factor_y0)),
    );
    if let Some(yd) = fr.y_deep_point {
        m.insert("y_deep_point".into(), JsonValue::Number(round4(yd)));
    }
    if let Some(ys) = fr.y_surface_point {
        m.insert("y_surface_point".into(), JsonValue::Number(round4(ys)));
    }
    m.insert(
        "k_i_mpa_sqrt_m".into(),
        JsonValue::Number(round4(fr.k_i_mpa_sqrt_m)),
    );
    m.insert(
        "delta_k_0_mpa_sqrt_m".into(),
        JsonValue::Number(round4(fr.delta_k_0_mpa_sqrt_m)),
    );
    m.insert(
        "k_ic_mpa_sqrt_m".into(),
        JsonValue::Number(round4(fr.k_ic_mpa_sqrt_m)),
    );
    m.insert(
        "dk_th_mpa_sqrt_m".into(),
        JsonValue::Number(round4(fr.dk_th_mpa_sqrt_m)),
    );
    m.insert("paris_c".into(), JsonValue::Number(fr.paris_c));
    m.insert("paris_m".into(), JsonValue::Number(round4(fr.paris_m)));
    m.insert(
        "fracture_safety_factor".into(),
        JsonValue::Number(round4(fr.fracture_safety_factor)),
    );
    m.insert(
        "critical_crack_mm".into(),
        JsonValue::Number(round4(fr.critical_crack_mm)),
    );
    m.insert("arrested".into(), JsonValue::Bool(fr.arrested));
    m.insert("unstable_now".into(), JsonValue::Bool(fr.unstable_now));
    m.insert(
        "propagation_cycles".into(),
        JsonValue::Number(fr.propagation_cycles.round()),
    );
    m.insert(
        "inspection_interval_cycles".into(),
        JsonValue::Number(fr.inspection_interval_cycles.round()),
    );
    let curve_arr: Vec<JsonValue> = fr
        .growth_curve
        .iter()
        .map(|p| {
            let mut pm = BTreeMap::new();
            pm.insert("cycles".into(), JsonValue::Number(p.cycles.round()));
            pm.insert(
                "crack_length_mm".into(),
                JsonValue::Number(round4(p.crack_length_mm)),
            );
            pm.insert(
                "delta_k_mpa_sqrt_m".into(),
                JsonValue::Number(round4(p.delta_k_mpa_sqrt_m)),
            );
            JsonValue::Object(pm)
        })
        .collect();
    m.insert("growth_curve".into(), JsonValue::Array(curve_arr));
    JsonValue::Object(m)
}

/// Attach LEFM fracture mechanics & Paris crack growth audit to any JSON report.
pub fn attach_fracture_json(report: &mut JsonValue, fr: Option<&FractureResult>) {
    let Some(f) = fr else {
        return;
    };
    if let JsonValue::Object(map) = report {
        map.insert("fracture_audit".into(), fracture_result_to_json(f));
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
    m.insert("analysis".into(), JsonValue::String("prestressed_modal".into()));
    m.insert(
        "base_frequencies_hz".into(),
        JsonValue::Array(
            pm.base_frequencies_hz
                .iter()
                .map(|&f| JsonValue::Number(round4(f)))
                .collect(),
        ),
    );
    m.insert(
        "prestressed_frequencies_hz".into(),
        JsonValue::Array(
            pm.prestressed_frequencies_hz
                .iter()
                .map(|&f| JsonValue::Number(round4(f)))
                .collect(),
        ),
    );
    m.insert(
        "frequency_shift_pct".into(),
        JsonValue::Array(
            pm.frequency_shift_pct
                .iter()
                .map(|&p| JsonValue::Number(round4(p)))
                .collect(),
        ),
    );
    m.insert(
        "preload_max_vm_mpa".into(),
        JsonValue::Number(round4(pm.preload_static.max_von_mises * 1e-6)),
    );
    m.insert(
        "preload_min_fos".into(),
        JsonValue::Number(round4(pm.preload_static.min_safety_factor)),
    );
    m.insert("total_time_ms".into(), JsonValue::Number(round4(pm.total_time_ms)));
    JsonValue::Object(m)
}

/// Attach high-cycle fatigue (Basquin S-N + Goodman/Soderberg) metrics to a JSON report.
pub fn attach_fatigue_json(report: &mut JsonValue, fatigue: Option<&FatigueResult>) {
    let Some(f) = fatigue else {
        return;
    };
    if let JsonValue::Object(map) = report {
        let mut fm = BTreeMap::new();
        fm.insert("target_cycles".into(), JsonValue::Number(f.target_cycles));
        fm.insert("stress_ratio_r".into(), JsonValue::Number(round4(f.stress_ratio_r)));
        fm.insert(
            "endurance_limit_mpa".into(),
            JsonValue::Number(round4(f.endurance_limit_mpa)),
        );
        fm.insert(
            "alternating_stress_mpa".into(),
            JsonValue::Number(round4(f.alternating_stress_mpa)),
        );
        fm.insert(
            "mean_stress_mpa".into(),
            JsonValue::Number(round4(f.mean_stress_mpa)),
        );
        fm.insert("goodman_fos".into(), JsonValue::Number(round4(f.goodman_fos)));
        fm.insert("soderberg_fos".into(), JsonValue::Number(round4(f.soderberg_fos)));
        fm.insert("predicted_cycles".into(), JsonValue::Number(f.predicted_cycles.round()));
        fm.insert("infinite_life".into(), JsonValue::Bool(f.infinite_life));
        map.insert("fatigue".into(), JsonValue::Object(fm));
    }
}

/// Attach ZZ-driven adaptive mesh refinement convergence history to any JSON report object.
pub fn attach_adaptive_history_json(report: &mut JsonValue, history: &[AdaptiveStep]) {
    if history.is_empty() {
        return;
    }
    if let JsonValue::Object(map) = report {
        let arr: Vec<JsonValue> = history
            .iter()
            .map(|s| {
                let mut sm = BTreeMap::new();
                sm.insert("iteration".into(), JsonValue::Number(s.iteration as f64));
                sm.insert("cell_size_mm".into(), JsonValue::Number(round4(s.cell_size_mm)));
                sm.insert("elements".into(), JsonValue::Number(s.elements as f64));
                sm.insert("nodes".into(), JsonValue::Number(s.nodes as f64));
                sm.insert("dofs".into(), JsonValue::Number(s.dofs as f64));
                sm.insert(
                    "max_von_mises_mpa".into(),
                    JsonValue::Number(round4(s.max_von_mises_mpa)),
                );
                sm.insert(
                    "max_displacement_mm".into(),
                    JsonValue::Number(round6(s.max_displacement_mm)),
                );
                sm.insert("zz_error_pct".into(), JsonValue::Number(round4(s.zz_error_pct)));
                JsonValue::Object(sm)
            })
            .collect();
        map.insert("adaptive_history".into(), JsonValue::Array(arr));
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
        r#"<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Voigt FEA — {title}</title><style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
body{{background:#0a0f1c;color:#f1f5f9;display:flex;height:100vh;overflow:hidden}}
#vp{{flex:1;position:relative;background:radial-gradient(circle at 48% 45%,#1d2b48 0%,#0b1120 75%);cursor:grab}}
#vp:active{{cursor:grabbing}}
canvas{{display:block;width:100%;height:100%}}
#hud{{width:310px;background:#101828;border-left:1px solid #2a3b5c;padding:16px;display:flex;flex-direction:column;gap:12px;overflow-y:auto}}
.hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #243452;padding-bottom:10px}}
.tag{{background:#0e7490;color:#fff;font-weight:700;font-size:12px;padding:3px 8px;border-radius:4px;letter-spacing:.06em}}
.b{{font-size:12px;font-weight:700;padding:3px 8px;border-radius:4px;color:#0a0f1c}}
.ok{{background:#10b981}}.wn{{background:#f59e0b}}.fl{{background:#ef4444}}
h1{{font-size:16px;font-weight:700;color:#f8fafc;word-break:break-word}}
.sub{{font-size:12px;color:#94a3b8}}
.k{{background:#182338;border:1px solid #2b3d5e;border-radius:6px;padding:8px 10px;display:flex;justify-content:space-between;align-items:center;font-size:12px}}
.k span{{color:#94a3b8}}.k b{{color:#38bdf8;font-size:13px}}
.ctl{{background:#141e33;border:1px solid #243452;border-radius:6px;padding:10px;display:flex;flex-direction:column;gap:8px;font-size:12px}}
label{{display:flex;justify-content:space-between;align-items:center;color:#cbd5e1;gap:8px}}
select,input[type=range]{{background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:4px;padding:3px 6px}}
#cb{{height:14px;border-radius:4px;border:1px solid #334155}}
.cbl{{display:flex;justify-content:space-between;font-size:11px;color:#94a3b8;margin-top:3px}}
.tip{{position:absolute;left:14px;bottom:12px;font-size:11px;color:#94a3b8;background:rgba(10,15,28,.75);padding:5px 9px;border-radius:4px;border:1px solid #243452;pointer-events:none}}
</style></head><body>
<div id="vp"><canvas id="c"></canvas><div class="tip">Drag: Orbit &middot; Wheel: Zoom &middot; Double-Click: Reset &middot; Pure-Rust Zero-CDN Voigt v{ver}</div></div>
<aside id="hud">
<div class="hdr"><span class="tag">VOIGT FEA</span>{fos_badge}</div>
<div><h1>{title}</h1><div class="sub">{analysis} &middot; {material}</div></div>
<div class="ctl">
<div style="font-weight:600;color:#e2e8f0">{field_name} [{unit}]</div>
<canvas id="cb" width="260" height="14"></canvas>
<div class="cbl"><span>{min_val:.2}</span><span>{mid_val:.2}</span><span>{max_val:.2}</span></div>
</div>
<div class="ctl">
<label>Colormap <select id="cm"><option value="turbo">Turbo</option><option value="viridis">Viridis</option><option value="inferno">Inferno</option><option value="jet">Jet</option></select></label>
<label>Deform <span id="dv">{def_s:.1}x</span></label>
<input id="ds" type="range" min="0" max="{def_max:.2}" step="{def_step:.3}" value="{def_s:.2}">
<label><span>Mesh Wireframe</span><input id="wf" type="checkbox"></label>
<label><span>Hotspot Marker</span><input id="hm" type="checkbox" checked></label>
</div>
<div class="k"><span>Peak {field_name}</span><b>{max_val:.2} {unit}</b></div>
<div class="k"><span>Max Displacement</span><b>{max_disp:.3} mm</b></div>
{zz_row}{extra_row}{svg_block}
<div class="k"><span>Hotspot (mm)</span><b>({hx:.1}, {hy:.1}, {hz:.1})</b></div>
<div class="k"><span>Surface Tris</span><b>{ntri}</b></div>
<div class="sub">Solver: {solver}</div>
</aside>
<script>{data_js}
const cv=document.getElementById('c'),ctx=cv.getContext('2d'),cb=document.getElementById('cb').getContext('2d');
let az=.65,el=.42,zm=1,cm='turbo',ds=M.def,wf=false,hm=true,drag=false,lx=0,ly=0;
const PAL={{
turbo:[[48,18,59],[62,73,137],[33,145,140],[94,201,98],[253,231,37],[249,142,9],[180,4,38]],
viridis:[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],
inferno:[[26,18,56],[120,28,109],[212,72,66],[249,158,28],[252,255,164]],
jet:[[0,0,140],[0,120,255],[0,235,200],[255,235,0],[255,60,0],[135,0,0]]
}};
function col(t){{const p=PAL[cm],x=Math.max(0,Math.min(1,t))*(p.length-1),i=Math.min(p.length-2,x|0),f=x-i,a=p[i],b=p[i+1];return[a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f,a[2]+(b[2]-a[2])*f];}}
function drawCB(){{for(let x=0;x<260;x++){{const c=col(x/259);cb.fillStyle=`rgb(${{c[0]|0}},${{c[1]|0}},${{c[2]|0}})`;cb.fillRect(x,0,1,14);}}}}
let bmin=[1e9,1e9,1e9],bmax=[-1e9,-1e9,-1e9];
for(let i=0;i<M.v.length;i+=3){{for(let k=0;k<3;k++){{bmin[k]=Math.min(bmin[k],M.v[i+k]);bmax[k]=Math.max(bmax[k],M.v[i+k]);}}}}
const ctr=[(bmin[0]+bmax[0])/2,(bmin[1]+bmax[1])/2,(bmin[2]+bmax[2])/2];
const rad=Math.max(1e-3,Math.hypot(bmax[0]-bmin[0],bmax[1]-bmin[1],bmax[2]-bmin[2])*0.5);
function render(){{
const dpr=window.devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;
if(cv.width!==w*dpr||cv.height!==h*dpr){{cv.width=w*dpr;cv.height=h*dpr;}}
ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
const ca=Math.cos(az),sa=Math.sin(az),ce=Math.cos(el),se=Math.sin(el);
const sc=Math.min(w,h)*0.40*zm/rad,cx=w*0.5,cy=h*0.5;
const nv=M.v.length/3,px=new Float32Array(nv),py=new Float32Array(nv),pz=new Float32Array(nv);
for(let i=0;i<nv;i++){{
const x=M.v[3*i]+M.d[3*i]*ds-ctr[0],y=M.v[3*i+1]+M.d[3*i+1]*ds-ctr[1],z=M.v[3*i+2]+M.d[3*i+2]*ds-ctr[2];
const rx=ca*x-sa*z,rz=sa*x+ca*z,ry=ce*y-se*rz,rz2=se*y+ce*rz;
px[i]=cx+rx*sc;py[i]=cy-ry*sc;pz[i]=rz2;
}}
const nt=M.t.length/3,ord=[];
for(let i=0;i<nt;i++){{const a=M.t[3*i],b=M.t[3*i+1],c=M.t[3*i+2];ord.push([i,(pz[a]+pz[b]+pz[c])/3]);}}
ord.sort((a,b)=>a[1]-b[1]);
const rng=Math.max(1e-9,M.max-M.min);
for(let q=0;q<nt;q++){{
const i=ord[q][0],a=M.t[3*i],b=M.t[3*i+1],c=M.t[3*i+2];
const ux=px[b]-px[a],uy=py[b]-py[a],uz=pz[b]-pz[a],vx=px[c]-px[a],vy=py[c]-py[a],vz=pz[c]-pz[a];
const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx,nl=Math.hypot(nx,ny,nz)||1;
const lit=0.34+0.66*Math.abs(nx*0.35/nl-ny*0.45/nl+nz*0.82/nl);
const s=(M.s[a]+M.s[b]+M.s[c])/3,rgb=col((s-M.min)/rng);
ctx.beginPath();ctx.moveTo(px[a],py[a]);ctx.lineTo(px[b],py[b]);ctx.lineTo(px[c],py[c]);ctx.closePath();
ctx.fillStyle=`rgb(${{Math.min(255,(rgb[0]*lit)|0)}},${{Math.min(255,(rgb[1]*lit)|0)}},${{Math.min(255,(rgb[2]*lit)|0)}})`;
ctx.fill();
if(wf){{ctx.strokeStyle='rgba(15,23,42,0.38)';ctx.lineWidth=0.6;ctx.stroke();}}
}}
if(hm){{
const x=M.hs[0]-ctr[0],y=M.hs[1]-ctr[1],z=M.hs[2]-ctr[2];
const rx=ca*x-sa*z,rz=sa*x+ca*z,ry=ce*y-se*rz;
const hx=cx+rx*sc,hy=cy-ry*sc;
ctx.beginPath();ctx.arc(hx,hy,8,0,6.283);ctx.strokeStyle='#fff';ctx.lineWidth=2.5;ctx.stroke();
ctx.beginPath();ctx.arc(hx,hy,4,0,6.283);ctx.fillStyle='#ef4444';ctx.fill();
}}
}}
cv.onpointerdown=e=>{{drag=true;lx=e.clientX;ly=e.clientY;cv.setPointerCapture(e.pointerId);}};
cv.onpointerup=()=>drag=false;
cv.onpointermove=e=>{{if(!drag)return;az+=(e.clientX-lx)*0.008;el=Math.max(-1.45,Math.min(1.45,el+(e.clientY-ly)*0.008));lx=e.clientX;ly=e.clientY;render();}};
cv.onwheel=e=>{{e.preventDefault();zm=Math.max(0.25,Math.min(6,zm*(e.deltaY>0?0.9:1.11)));render();}};
cv.ondblclick=()=>{{az=.65;el=.42;zm=1;render();}};
document.getElementById('cm').onchange=e=>{{cm=e.target.value;drawCB();render();}};
document.getElementById('ds').oninput=e=>{{ds=+e.target.value;document.getElementById('dv').textContent=ds.toFixed(1)+'x';render();}};
document.getElementById('wf').onchange=e=>{{wf=e.target.checked;render();}};
document.getElementById('hm').onchange=e=>{{hm=e.target.checked;render();}};
window.onresize=render;drawCB();render();
</script></body></html>"#,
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

pub fn write_html_viewer(
    path: &Path,
    mesh: &VolumeMesh,
    nodal_scalars: &[f64],
    displacements: Option<&[Vec3]>,
    meta: &HtmlViewerMeta,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, format_html_viewer(mesh, nodal_scalars, displacements, meta))?;
    Ok(())
}

/// Format an interactive zero-CDN single-file HTML5 3D viewer directly into an in-memory String
/// (zero filesystem I/O, fully compatible with `wasm32-unknown-unknown` browser environments).
pub fn format_html_for_executed(exec: &ExecutedSimulation) -> String {
    let title = exec.spec.name.to_uppercase();
    let mat_id = exec.material.id.clone();
    match &exec.outcome {
        SimulationOutcome::Static(r) => {
            let vm: Vec<f64> = r.nodal_von_mises.iter().map(|&v| v * 1e-6).collect();
            let extra = r
                .max_tsai_wu_index
                .map(|fi| ("Tsai-Wu FI".into(), format!("{fi:.3}")));
            let meta = HtmlViewerMeta {
                title,
                analysis: "3D Static Structural".into(),
                material: mat_id,
                field_name: "Von Mises".into(),
                unit: "MPa".into(),
                min_val: 0.0,
                max_val: r.max_von_mises * 1e-6,
                fos: Some(r.min_safety_factor),
                zz_error_pct: Some(r.zz_error_pct),
                max_disp_mm: r.max_displacement * 1e3,
                hotspot_mm: [
                    r.max_von_mises_pos.x * 1e3,
                    r.max_von_mises_pos.y * 1e3,
                    r.max_von_mises_pos.z * 1e3,
                ],
                default_deform_scale: auto_deform_scale(&exec.mesh, r.max_displacement),
                solver: r.solver_name.clone(),
                extra_kpi: extra
                    .or_else(|| {
                        exec.fracture_audit.as_ref().map(|fr| {
                            (
                                "LEFM K_I / SF_K".into(),
                                format!(
                                    "{:.2} MPa*m^0.5 (SF {:.2}x)",
                                    fr.k_i_mpa_sqrt_m, fr.fracture_safety_factor
                                ),
                            )
                        })
                    })
                    .or_else(|| {
                        exec.spec.fatigue.map(|fs| {
                            let fr = evaluate_fatigue(&exec.material, r.max_von_mises, fs);
                            ("Goodman FoS".into(), format!("{:.2}x", fr.goodman_fos))
                        })
                    }),
                extra_svg: None,
            };
            format_html_viewer(&exec.mesh, &vm, Some(&r.displacements), &meta)
        }
        SimulationOutcome::LoadcaseEnvelope(env) => {
            let vm: Vec<f64> = env
                .envelope_nodal_von_mises
                .iter()
                .map(|&v| v * 1e-6)
                .collect();
            let gov_disp = env
                .cases
                .get(env.governing_loadcase_idx)
                .map(|c| c.result.displacements.as_slice());
            let env_svg = build_loadcase_bar_svg(env);
            let meta = HtmlViewerMeta {
                title,
                analysis: format!(
                    "Multi-Loadcase Envelope ({} cases, Gov: {})",
                    env.cases.len(),
                    env.governing_loadcase
                ),
                material: mat_id,
                field_name: "Envelope Von Mises".into(),
                unit: "MPa".into(),
                min_val: 0.0,
                max_val: (env.envelope_max_von_mises * 1e-6).max(1e-4),
                fos: Some(env.envelope_min_safety_factor),
                zz_error_pct: env
                    .cases
                    .get(env.governing_loadcase_idx)
                    .map(|c| c.result.zz_error_pct),
                max_disp_mm: env.envelope_max_displacement * 1e3,
                hotspot_mm: [
                    env.envelope_max_von_mises_pos.x * 1e3,
                    env.envelope_max_von_mises_pos.y * 1e3,
                    env.envelope_max_von_mises_pos.z * 1e3,
                ],
                default_deform_scale: auto_deform_scale(&exec.mesh, env.envelope_max_displacement),
                solver: format!("{} (Shared K)", env.solver_name),
                extra_kpi: Some((
                    "Governing Case".into(),
                    env.governing_loadcase.clone(),
                )),
                extra_svg: Some(env_svg),
            };
            format_html_viewer(&exec.mesh, &vm, gov_disp, &meta)
        }
        SimulationOutcome::NonlinearStatic(nl) => {
            let r = &nl.static_result;
            let vm: Vec<f64> = r.nodal_von_mises.iter().map(|&v| v * 1e-6).collect();
            let meta = HtmlViewerMeta {
                title,
                analysis: "Total Lagrangian Nonlinear".into(),
                material: mat_id,
                field_name: "Cauchy VM".into(),
                unit: "MPa".into(),
                min_val: 0.0,
                max_val: r.max_von_mises * 1e-6,
                fos: Some(r.min_safety_factor),
                zz_error_pct: Some(r.zz_error_pct),
                max_disp_mm: r.max_displacement * 1e3,
                hotspot_mm: [
                    r.max_von_mises_pos.x * 1e3,
                    r.max_von_mises_pos.y * 1e3,
                    r.max_von_mises_pos.z * 1e3,
                ],
                default_deform_scale: 1.0,
                solver: r.solver_name.clone(),
                extra_kpi: Some((
                    "Max Green Strain".into(),
                    format!("{:.2}%", nl.max_green_strain * 100.0),
                )),
                extra_svg: None,
            };
            format_html_viewer(&exec.mesh, &vm, Some(&r.displacements), &meta)
        }
        SimulationOutcome::Plastic(pl) => {
            let r = &pl.static_result;
            let ep: Vec<f64> = pl.nodal_eq_plastic_strain.iter().map(|&v| v * 100.0).collect();
            let meta = HtmlViewerMeta {
                title,
                analysis: "J2 Elasto-Plastic".into(),
                material: mat_id,
                field_name: "Eq Plastic Strain".into(),
                unit: "%".into(),
                min_val: 0.0,
                max_val: (pl.max_eq_plastic_strain * 100.0).max(1e-4),
                fos: Some(r.min_safety_factor),
                zz_error_pct: Some(r.zz_error_pct),
                max_disp_mm: r.max_displacement * 1e3,
                hotspot_mm: [
                    r.max_von_mises_pos.x * 1e3,
                    r.max_von_mises_pos.y * 1e3,
                    r.max_von_mises_pos.z * 1e3,
                ],
                default_deform_scale: auto_deform_scale(&exec.mesh, r.max_displacement),
                solver: r.solver_name.clone(),
                extra_kpi: Some((
                    "Plastic Zone".into(),
                    format!("{:.1}%", pl.plastic_zone_fraction * 100.0),
                )),
                extra_svg: None,
            };
            format_html_viewer(&exec.mesh, &ep, Some(&r.displacements), &meta)
        }
        SimulationOutcome::Creep(cr) => {
            let r = &cr.static_result;
            let ec_pct: Vec<f64> = cr
                .nodal_eq_creep_strain
                .iter()
                .map(|&v| v * 100.0)
                .collect();
            let creep_svg = build_creep_svg(cr);
            let meta = HtmlViewerMeta {
                title,
                analysis: format!(
                    "Norton Creep ({:.0}h @ {:.0}C)",
                    cr.duration_hours, cr.service_temp_c
                ),
                material: mat_id,
                field_name: "Eq Creep Strain".into(),
                unit: "%".into(),
                min_val: 0.0,
                max_val: (cr.max_eq_creep_strain * 100.0).max(1e-6),
                fos: Some(cr.rupture_life_fos.min(r.min_safety_factor)),
                zz_error_pct: Some(r.zz_error_pct),
                max_disp_mm: r.max_displacement * 1e3,
                hotspot_mm: [
                    r.max_von_mises_pos.x * 1e3,
                    r.max_von_mises_pos.y * 1e3,
                    r.max_von_mises_pos.z * 1e3,
                ],
                default_deform_scale: auto_deform_scale(&exec.mesh, r.max_displacement),
                solver: r.solver_name.clone(),
                extra_kpi: Some((
                    "Stress Relax / LM FoS".into(),
                    format!(
                        "-{:.1}% | {:.2}x",
                        cr.stress_relaxation_pct, cr.rupture_life_fos
                    ),
                )),
                extra_svg: Some(creep_svg),
            };
            format_html_viewer(&exec.mesh, &ec_pct, Some(&r.displacements), &meta)
        }
        SimulationOutcome::Thermal(th) => {
            let meta = HtmlViewerMeta {
                title,
                analysis: "Steady Thermal".into(),
                material: mat_id,
                field_name: "Temperature".into(),
                unit: "C".into(),
                min_val: th.min_temp_c,
                max_val: th.max_temp_c,
                fos: None,
                zz_error_pct: None,
                max_disp_mm: 0.0,
                hotspot_mm: [
                    exec.mesh.nodes[th.max_temp_node].x * 1e3,
                    exec.mesh.nodes[th.max_temp_node].y * 1e3,
                    exec.mesh.nodes[th.max_temp_node].z * 1e3,
                ],
                default_deform_scale: 0.0,
                solver: "Steady Thermal Solver".into(),
                extra_kpi: Some(("Heat In".into(), format!("{:.1} W", th.total_heat_in_w))),
                extra_svg: None,
            };
            format_html_viewer(&exec.mesh, &th.temperatures_c, None, &meta)
        }
        SimulationOutcome::ThermoElastic(th, st) => {
            let meta = HtmlViewerMeta {
                title,
                analysis: "Thermo-Elastic Coupled".into(),
                material: mat_id,
                field_name: "Temperature".into(),
                unit: "C".into(),
                min_val: th.min_temp_c,
                max_val: th.max_temp_c,
                fos: Some(st.min_safety_factor),
                zz_error_pct: Some(st.zz_error_pct),
                max_disp_mm: st.max_displacement * 1e3,
                hotspot_mm: [
                    st.max_von_mises_pos.x * 1e3,
                    st.max_von_mises_pos.y * 1e3,
                    st.max_von_mises_pos.z * 1e3,
                ],
                default_deform_scale: auto_deform_scale(&exec.mesh, st.max_displacement),
                solver: st.solver_name.clone(),
                extra_kpi: Some((
                    "Thermal VM".into(),
                    format!("{:.1} MPa", st.max_von_mises * 1e-6),
                )),
                extra_svg: None,
            };
            format_html_viewer(&exec.mesh, &th.temperatures_c, Some(&st.displacements), &meta)
        }
        SimulationOutcome::ElectroThermal(et) => {
            let th = &et.thermal_result;
            let disp_ref = et.static_result.as_ref().map(|s| s.displacements.as_slice());
            let max_disp = et
                .static_result
                .as_ref()
                .map(|s| s.max_displacement)
                .unwrap_or(0.0);
            let meta = HtmlViewerMeta {
                title,
                analysis: if et.static_result.is_some() {
                    "Electro-Thermal-Mechanical Joule".into()
                } else {
                    "Electro-Thermal Joule Heating".into()
                },
                material: mat_id,
                field_name: "Temperature".into(),
                unit: "C".into(),
                min_val: th.min_temp_c,
                max_val: th.max_temp_c,
                fos: et.static_result.as_ref().map(|s| s.min_safety_factor),
                zz_error_pct: et.static_result.as_ref().map(|s| s.zz_error_pct),
                max_disp_mm: max_disp * 1e3,
                hotspot_mm: [
                    th.max_temp_pos.x * 1e3,
                    th.max_temp_pos.y * 1e3,
                    th.max_temp_pos.z * 1e3,
                ],
                default_deform_scale: if max_disp > 0.0 {
                    auto_deform_scale(&exec.mesh, max_disp)
                } else {
                    0.0
                },
                solver: "3D Joule Conduction + Thermal".into(),
                extra_kpi: Some((
                    "I / R / P".into(),
                    format!(
                        "{:.1}A | {:.2}mOhm | {:.1}W",
                        et.total_current_a,
                        et.resistance_ohm * 1e3,
                        et.joule_power_w
                    ),
                )),
                extra_svg: None,
            };
            format_html_viewer(&exec.mesh, &th.temperatures_c, disp_ref, &meta)
        }
        SimulationOutcome::Modal(md) => {
            let m1 = &md.modes[0];
            let mag: Vec<f64> = m1.displacements.iter().map(|d| d.norm()).collect();
            let max_m = mag.iter().copied().fold(0.0_f64, f64::max).max(1e-6);
            let meta = HtmlViewerMeta {
                title,
                analysis: format!("Modal Mode 1 ({:.1} Hz)", m1.frequency_hz),
                material: mat_id,
                field_name: "Mode Shape".into(),
                unit: "norm".into(),
                min_val: 0.0,
                max_val: max_m,
                fos: None,
                zz_error_pct: None,
                max_disp_mm: max_m * 1e3,
                hotspot_mm: [0.0; 3],
                default_deform_scale: auto_deform_scale(&exec.mesh, max_m),
                solver: "Bathe Subspace Iteration".into(),
                extra_kpi: Some(("Mode 1".into(), format!("{:.2} Hz", m1.frequency_hz))),
                extra_svg: None,
            };
            format_html_viewer(&exec.mesh, &mag, Some(&m1.displacements), &meta)
        }
        SimulationOutcome::PrestressedModal(pm) => {
            let m1 = &pm.prestressed_modal.modes[0];
            let mag: Vec<f64> = m1.displacements.iter().map(|d| d.norm()).collect();
            let max_m = mag.iter().copied().fold(0.0_f64, f64::max).max(1e-6);
            let f_base = pm.base_frequencies_hz.first().copied().unwrap_or(0.0);
            let shift = pm.frequency_shift_pct.first().copied().unwrap_or(0.0);
            let meta = HtmlViewerMeta {
                title,
                analysis: format!(
                    "Pre-Stressed Modal ({:.1} -> {:.1} Hz, {:+.1}%)",
                    f_base, m1.frequency_hz, shift
                ),
                material: mat_id,
                field_name: "Mode 1 Shape".into(),
                unit: "norm".into(),
                min_val: 0.0,
                max_val: max_m,
                fos: Some(pm.preload_static.min_safety_factor),
                zz_error_pct: None,
                max_disp_mm: max_m * 1e3,
                hotspot_mm: [0.0; 3],
                default_deform_scale: auto_deform_scale(&exec.mesh, max_m),
                solver: "Stress-Stiffened Subspace (K0 + K_sigma)".into(),
                extra_kpi: Some(("Mode 1 Shift".into(), format!("{shift:+.2}%"))),
                extra_svg: None,
            };
            format_html_viewer(&exec.mesh, &mag, Some(&m1.displacements), &meta)
        }
        SimulationOutcome::Harmonic(hm) => {
            let mag_mm: Vec<f64> = hm
                .peak_displacements
                .iter()
                .map(|d| d.norm() * 1e3)
                .collect();
            let peak_pos = exec.mesh.nodes[hm.peak_node];
            let frf_svg = build_frf_svg(hm);
            let meta = HtmlViewerMeta {
                title,
                analysis: format!("Harmonic FRF (Peak {:.1} Hz)", hm.peak_freq_hz),
                material: mat_id,
                field_name: "Peak Amplitude".into(),
                unit: "mm".into(),
                min_val: 0.0,
                max_val: (hm.peak_amplitude_m * 1e3).max(1e-6),
                fos: None,
                zz_error_pct: None,
                max_disp_mm: hm.peak_amplitude_m * 1e3,
                hotspot_mm: [peak_pos.x * 1e3, peak_pos.y * 1e3, peak_pos.z * 1e3],
                default_deform_scale: auto_deform_scale(&exec.mesh, hm.peak_amplitude_m),
                solver: format!("Modal Superposition (zeta={:.3})", hm.damping_ratio),
                extra_kpi: Some(("Peak Q Factor".into(), format!("{:.1}x", hm.peak_amplification_q))),
                extra_svg: Some(frf_svg),
            };
            format_html_viewer(&exec.mesh, &mag_mm, Some(&hm.peak_displacements), &meta)
        }
        SimulationOutcome::TransientDynamic(td) => {
            let vm_mpa: Vec<f64> = td.peak_nodal_von_mises.iter().map(|&v| v * 1e-6).collect();
            let th_svg = build_time_history_svg(td);
            let meta = HtmlViewerMeta {
                title,
                analysis: format!(
                    "Newmark-beta Dynamics ({}, peak {:.1}ms)",
                    td.load_profile_name,
                    td.peak_time_s * 1e3
                ),
                material: mat_id,
                field_name: "Peak Von Mises".into(),
                unit: "MPa".into(),
                min_val: 0.0,
                max_val: (td.peak_von_mises_pa * 1e-6).max(1e-4),
                fos: Some(td.min_safety_factor),
                zz_error_pct: None,
                max_disp_mm: td.peak_displacement_m * 1e3,
                hotspot_mm: [
                    td.peak_von_mises_pos.x * 1e3,
                    td.peak_von_mises_pos.y * 1e3,
                    td.peak_von_mises_pos.z * 1e3,
                ],
                default_deform_scale: auto_deform_scale(&exec.mesh, td.peak_displacement_m),
                solver: td.solver_name.clone(),
                extra_kpi: Some((
                    "Peak Time".into(),
                    format!("{:.2} ms", td.peak_time_s * 1e3),
                )),
                extra_svg: Some(th_svg),
            };
            format_html_viewer(&exec.mesh, &vm_mpa, Some(&td.peak_displacements), &meta)
        }
        SimulationOutcome::RandomVibration(rv) => {
            let vm3_mpa: Vec<f64> = rv.nodal_vm_3sigma_pa.iter().map(|&v| v * 1e-6).collect();
            let psd_svg = build_psd_log_log_svg(rv);
            let meta = HtmlViewerMeta {
                title,
                analysis: format!(
                    "Random Vibration PSD (In {:.1} / Out {:.1} Grms)",
                    rv.input_grms, rv.max_accel_1sigma_g
                ),
                material: mat_id,
                field_name: "3-Sigma Von Mises".into(),
                unit: "MPa".into(),
                min_val: 0.0,
                max_val: (rv.max_vm_3sigma_pa * 1e-6).max(1e-4),
                fos: Some(rv.steinberg.fos_3sigma),
                zz_error_pct: None,
                max_disp_mm: rv.max_disp_3sigma_m * 1e3,
                hotspot_mm: [
                    rv.peak_vm_pos.x * 1e3,
                    rv.peak_vm_pos.y * 1e3,
                    rv.peak_vm_pos.z * 1e3,
                ],
                default_deform_scale: auto_deform_scale(&exec.mesh, rv.max_disp_3sigma_m),
                solver: format!("Modal PSD (zeta={:.3})", rv.damping_ratio),
                extra_kpi: Some((
                    "Steinberg Damage D".into(),
                    format!("{:.4}", rv.steinberg.total_damage),
                )),
                extra_svg: Some(psd_svg),
            };
            format_html_viewer(
                &exec.mesh,
                &vm3_mpa,
                Some(&rv.nodal_disp_3sigma_vec),
                &meta,
            )
        }
        SimulationOutcome::ResponseSpectrum(rs) => {
            let vm_mpa: Vec<f64> = rs.nodal_von_mises_pa.iter().map(|&v| v * 1e-6).collect();
            let meta = HtmlViewerMeta {
                title,
                analysis: format!(
                    "Response Spectrum ({}, Base Shear {:.1} N)",
                    rs.method.as_str(),
                    rs.base_shear_n
                ),
                material: mat_id,
                field_name: format!("{} Von Mises", rs.method.as_str()),
                unit: "MPa".into(),
                min_val: 0.0,
                max_val: (rs.max_von_mises_pa * 1e-6).max(1e-4),
                fos: Some(rs.min_safety_factor),
                zz_error_pct: None,
                max_disp_mm: rs.max_disp_m * 1e3,
                hotspot_mm: [
                    rs.peak_vm_pos.x * 1e3,
                    rs.peak_vm_pos.y * 1e3,
                    rs.peak_vm_pos.z * 1e3,
                ],
                default_deform_scale: auto_deform_scale(&exec.mesh, rs.max_disp_m),
                solver: format!(
                    "Modal {} (zeta={:.3}, mass={:.1}%)",
                    rs.method.as_str(),
                    rs.damping_ratio,
                    rs.cumulative_dir_mass_ratio * 100.0
                ),
                extra_kpi: Some((
                    "Base Shear".into(),
                    format!("{:.1} N", rs.base_shear_n),
                )),
                extra_svg: None,
            };
            format_html_viewer(&exec.mesh, &vm_mpa, Some(&rs.nodal_disp_vec), &meta)
        }
        SimulationOutcome::TopOpt(tp) => {
            let r = &tp.optimized_static;
            let vm: Vec<f64> = r.nodal_von_mises.iter().map(|&v| v * 1e-6).collect();
            let meta = HtmlViewerMeta {
                title,
                analysis: "SIMP Topology Optimized".into(),
                material: mat_id,
                field_name: "Von Mises".into(),
                unit: "MPa".into(),
                min_val: 0.0,
                max_val: r.max_von_mises * 1e-6,
                fos: Some(r.min_safety_factor),
                zz_error_pct: Some(r.zz_error_pct),
                max_disp_mm: r.max_displacement * 1e3,
                hotspot_mm: [
                    r.max_von_mises_pos.x * 1e3,
                    r.max_von_mises_pos.y * 1e3,
                    r.max_von_mises_pos.z * 1e3,
                ],
                default_deform_scale: auto_deform_scale(&tp.optimized_mesh, r.max_displacement),
                solver: r.solver_name.clone(),
                extra_kpi: Some((
                    "Mass Saved".into(),
                    format!("-{:.1}%", tp.mass_reduction_pct),
                )),
                extra_svg: None,
            };
            format_html_viewer(&tp.optimized_mesh, &vm, Some(&r.displacements), &meta)
        }
    }
}

/// Export an interactive zero-CDN single-file HTML5 3D viewer directly from any executed simulation.
pub fn write_html_for_executed(path: &Path, exec: &ExecutedSimulation) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, format_html_for_executed(exec))?;
    Ok(())
}

fn build_frf_svg(hm: &HarmonicResult) -> String {
    if hm.sweep.len() < 2 {
        return String::new();
    }
    let f_min = hm.sweep.first().map(|p| p.freq_hz).unwrap_or(0.0);
    let f_max = hm.sweep.last().map(|p| p.freq_hz).unwrap_or(1.0).max(f_min + 1e-6);
    let a_max = hm.peak_amplitude_m.max(1e-12);
    let mut pts = String::new();
    for p in &hm.sweep {
        let x = 8.0 + ((p.freq_hz - f_min) / (f_max - f_min)) * 244.0;
        let y = 78.0 - (p.max_amplitude_m / a_max).clamp(0.0, 1.0) * 66.0;
        let _ = write!(pts, "{x:.1},{y:.1} ");
    }
    format!(
        "<div class='ctl'><div style='font-weight:600;color:#e2e8f0'>FRF Sweep ({:.0}..{:.0} Hz)</div>\
        <svg viewBox='0 0 260 88' style='width:100%;height:88px;background:#0b1120;border:1px solid #243452;border-radius:4px'>\
        <polyline fill='none' stroke='#38bdf8' stroke-width='2' points='{pts}'/>\
        <text x='8' y='14' fill='#94a3b8' font-size='9'>Peak {:.1}Hz (Q={:.1}x)</text>\
        </svg></div>",
        f_min, f_max, hm.peak_freq_hz, hm.peak_amplification_q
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
    format!(
        "<div class='ctl'><div style='font-weight:600;color:#e2e8f0'>Loadcase Envelope (MPa)</div>\
        <svg viewBox='0 0 260 {h_svg}' style='width:100%;height:{h_svg}px;background:#0b1120;border:1px solid #243452;border-radius:4px'>\
        {bars}</svg></div>"
    )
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
    format!(
        "<div class='ctl'><div style='font-weight:600;color:#e2e8f0'>Log-Log Response PSD ({:.0}..{:.0} Hz)</div>\
        <svg viewBox='0 0 260 88' style='width:100%;height:88px;background:#0b1120;border:1px solid #243452;border-radius:4px'>\
        <polyline fill='none' stroke='#64748b' stroke-dasharray='3,2' stroke-width='1.5' points='{in_pts}'/>\
        <polyline fill='none' stroke='#22d3ee' stroke-width='2' points='{resp_pts}'/>\
        <text x='8' y='13' fill='#94a3b8' font-size='9'>Out {:.1} Grms | 3s VM {:.1} MPa</text>\
        </svg></div>",
        f_min,
        f_max,
        rv.max_accel_1sigma_g,
        rv.max_vm_3sigma_pa * 1e-6
    )
}

fn build_time_history_svg(td: &TransientDynamicResult) -> String {
    if td.time_history.len() < 2 {
        return String::new();
    }
    let t_max = td.duration_s.max(1e-9);
    let d_max = td.peak_displacement_m.max(1e-12);
    let mut pts = String::new();
    for s in &td.time_history {
        let x = 8.0 + (s.time_s / t_max) * 244.0;
        let y = 78.0 - (s.max_displacement_m / d_max).clamp(0.0, 1.0) * 66.0;
        let _ = write!(pts, "{x:.1},{y:.1} ");
    }
    format!(
        "<div class='ctl'><div style='font-weight:600;color:#e2e8f0'>Time History (0..{:.1} ms)</div>\
        <svg viewBox='0 0 260 88' style='width:100%;height:88px;background:#0b1120;border:1px solid #243452;border-radius:4px'>\
        <polyline fill='none' stroke='#f59e0b' stroke-width='2' points='{pts}'/>\
        <text x='8' y='14' fill='#94a3b8' font-size='9'>Peak {:.3}mm @ {:.1}ms</text>\
        </svg></div>",
        t_max * 1e3,
        d_max * 1e3,
        td.peak_time_s * 1e3
    )
}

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
    let mut pts_ec = String::new();
    let mut pts_vm = String::new();
    for s in &cr.time_history {
        let x = 8.0 + (s.time_hours / t_max) * 244.0;
        let y_ec = 78.0 - (s.max_eq_creep_strain / ec_max).clamp(0.0, 1.0) * 62.0;
        let y_vm = 78.0 - (s.max_von_mises_pa / vm_max).clamp(0.0, 1.0) * 62.0;
        let _ = write!(pts_ec, "{x:.1},{y_ec:.1} ");
        let _ = write!(pts_vm, "{x:.1},{y_vm:.1} ");
    }
    format!(
        "<div class='ctl'><div style='font-weight:600;color:#e2e8f0'>Creep Strain &amp; Stress Relaxation (0..{:.0} h)</div>\
        <svg viewBox='0 0 260 88' style='width:100%;height:88px;background:#0b1120;border:1px solid #243452;border-radius:4px'>\
        <polyline fill='none' stroke='#38bdf8' stroke-width='1.6' stroke-dasharray='3,2' points='{pts_vm}'/>\
        <polyline fill='none' stroke='#f59e0b' stroke-width='2' points='{pts_ec}'/>\
        <text x='8' y='13' fill='#f59e0b' font-size='8.5'>eps_c {:.4}%</text>\
        <text x='128' y='13' fill='#38bdf8' font-size='8.5'>VM {:.0}-&gt;{:.0} MPa</text>\
        </svg></div>",
        t_max,
        ec_max * 100.0,
        cr.initial_max_von_mises_pa * 1e-6,
        cr.final_max_von_mises_pa * 1e-6
    )
}

/// Compact structured JSON summary for 3D Electro-Thermal / Joule Heating.
pub fn electro_thermal_summary_json(et: &ElectroThermalResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("min_voltage_v".into(), JsonValue::Number(round6(et.min_voltage_v)));
    m.insert("max_voltage_v".into(), JsonValue::Number(round6(et.max_voltage_v)));
    m.insert("voltage_drop_v".into(), JsonValue::Number(round6(et.voltage_drop_v)));
    m.insert("total_current_a".into(), JsonValue::Number(round4(et.total_current_a)));
    m.insert("resistance_ohm".into(), JsonValue::Number(et.resistance_ohm));
    m.insert("joule_power_w".into(), JsonValue::Number(round4(et.joule_power_w)));
    m.insert(
        "max_current_density_a_mm2".into(),
        JsonValue::Number(round4(et.max_current_density_a_mm2)),
    );
    m.insert(
        "min_temp_c".into(),
        JsonValue::Number(round4(et.thermal_result.min_temp_c)),
    );
    m.insert(
        "max_temp_c".into(),
        JsonValue::Number(round4(et.thermal_result.max_temp_c)),
    );
    m.insert(
        "avg_temp_c".into(),
        JsonValue::Number(round4(et.thermal_result.avg_temp_c)),
    );
    if let Some(ref st) = et.static_result {
        m.insert(
            "max_von_mises_mpa".into(),
            JsonValue::Number(round4(st.max_von_mises * 1e-6)),
        );
        m.insert(
            "min_safety_factor".into(),
            JsonValue::Number(round4(st.min_safety_factor)),
        );
        m.insert(
            "max_displacement_mm".into(),
            JsonValue::Number(round6(st.max_displacement * 1e3)),
        );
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
    m.insert(
        "analysis".into(),
        JsonValue::String(
            if et.static_result.is_some() {
                "electro_thermal_mechanical"
            } else {
                "electro_thermal"
            }
            .into(),
        ),
    );
    m.insert("electro_thermal".into(), electro_thermal_summary_json(et));
    m.insert(
        "electrical_solve_time_ms".into(),
        JsonValue::Number(round4(et.electrical_solve_time_ms)),
    );
    m.insert(
        "total_time_ms".into(),
        JsonValue::Number(round4(et.total_time_ms)),
    );
    JsonValue::Object(m)
}

pub fn thermal_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    th: &ThermalResult,
    coupled: Option<&StaticResult>,
) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("schema".into(), JsonValue::String("voigt.report.v1".into()));
    m.insert(
        "analysis".into(),
        JsonValue::String(
            if coupled.is_some() {
                "thermo_elastic"
            } else {
                "steady_thermal"
            }
            .into(),
        ),
    );
    m.insert("model".into(), JsonValue::String(model_name.into()));
    m.insert("material".into(), JsonValue::String(mat.id.clone()));
    m.insert("nodes".into(), JsonValue::Number(mesh.num_nodes() as f64));
    m.insert(
        "elements".into(),
        JsonValue::Number(mesh.num_elements() as f64),
    );
    m.insert(
        "min_temp_c".into(),
        JsonValue::Number(round4(th.min_temp_c)),
    );
    m.insert(
        "max_temp_c".into(),
        JsonValue::Number(round4(th.max_temp_c)),
    );
    m.insert(
        "avg_temp_c".into(),
        JsonValue::Number(round4(th.avg_temp_c)),
    );
    m.insert(
        "heat_in_w".into(),
        JsonValue::Number(round4(th.total_heat_in_w)),
    );
    m.insert(
        "heat_convected_w".into(),
        JsonValue::Number(round4(th.total_heat_convected_w)),
    );
    if th.total_heat_radiated_w.abs() > 1e-9 {
        m.insert(
            "heat_radiated_w".into(),
            JsonValue::Number(round4(th.total_heat_radiated_w)),
        );
    }
    m.insert(
        "solve_time_ms".into(),
        JsonValue::Number(round4(th.solve_time_ms)),
    );
    if let Some(st) = coupled {
        m.insert(
            "thermal_stress_max_vm_mpa".into(),
            JsonValue::Number(round4(st.max_von_mises * 1e-6)),
        );
        m.insert(
            "thermal_stress_min_fos".into(),
            JsonValue::Number(round4(st.min_safety_factor)),
        );
        m.insert(
            "thermal_max_expansion_mm".into(),
            JsonValue::Number(round6(st.max_displacement * 1e3)),
        );
    }
    JsonValue::Object(m)
}

pub fn modal_result_to_json(
    model_name: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    modal: &ModalResult,
) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("schema".into(), JsonValue::String("voigt.report.v1".into()));
    m.insert("analysis".into(), JsonValue::String("modal".into()));
    m.insert("model".into(), JsonValue::String(model_name.into()));
    m.insert("material".into(), JsonValue::String(mat.id.clone()));
    m.insert("nodes".into(), JsonValue::Number(mesh.num_nodes() as f64));
    m.insert(
        "elements".into(),
        JsonValue::Number(mesh.num_elements() as f64),
    );
    m.insert(
        "total_mass_kg".into(),
        JsonValue::Number(round6(modal.total_mass_kg)),
    );
    m.insert(
        "cumulative_effective_mass_xyz_kg".into(),
        JsonValue::Array(
            modal
                .cumulative_effective_mass_kg
                .iter()
                .map(|&v| JsonValue::Number(round6(v)))
                .collect(),
        ),
    );
    m.insert(
        "cumulative_mass_ratios_xyz".into(),
        JsonValue::Array(
            modal
                .cumulative_mass_ratios
                .iter()
                .map(|&v| JsonValue::Number(round4(v)))
                .collect(),
        ),
    );
    m.insert(
        "modal_mass_90pct_pass_xyz".into(),
        JsonValue::Array(
            modal
                .modal_mass_90pct_pass
                .iter()
                .map(|&b| JsonValue::Bool(b))
                .collect(),
        ),
    );
    m.insert(
        "solve_time_ms".into(),
        JsonValue::Number(round4(modal.solve_time_ms)),
    );
    let modes_arr: Vec<JsonValue> = modal
        .modes
        .iter()
        .map(|mode| {
            let mut mm = BTreeMap::new();
            mm.insert("mode".into(), JsonValue::Number(mode.mode_index as f64));
            mm.insert(
                "frequency_hz".into(),
                JsonValue::Number(round4(mode.frequency_hz)),
            );
            mm.insert(
                "dominant_axis".into(),
                JsonValue::String(mode.dominant_axis.clone()),
            );
            mm.insert(
                "participation_xyz".into(),
                JsonValue::Array(
                    mode.participation_ratios
                        .iter()
                        .map(|&r| JsonValue::Number(round4(r)))
                        .collect(),
                ),
            );
            JsonValue::Object(mm)
        })
        .collect();
    m.insert("modes".into(), JsonValue::Array(modes_arr));
    JsonValue::Object(m)
}

pub fn topopt_result_to_json(
    model_name: &str,
    mat: &Material,
    res: &TopOptResult,
) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("schema".into(), JsonValue::String("voigt.report.v1".into()));
    m.insert(
        "analysis".into(),
        JsonValue::String("simp_topology_optimization".into()),
    );
    m.insert("model".into(), JsonValue::String(model_name.into()));
    m.insert("material".into(), JsonValue::String(mat.id.clone()));
    m.insert(
        "mass_reduction_pct".into(),
        JsonValue::Number(round4(res.mass_reduction_pct)),
    );
    m.insert(
        "baseline_mass_kg".into(),
        JsonValue::Number(round6(res.baseline_static.total_mass_kg)),
    );
    m.insert(
        "optimized_mass_kg".into(),
        JsonValue::Number(round6(res.optimized_static.total_mass_kg)),
    );
    m.insert(
        "baseline_max_vm_mpa".into(),
        JsonValue::Number(round4(res.baseline_static.max_von_mises * 1e-6)),
    );
    m.insert(
        "optimized_max_vm_mpa".into(),
        JsonValue::Number(round4(res.optimized_static.max_von_mises * 1e-6)),
    );
    m.insert(
        "baseline_fos".into(),
        JsonValue::Number(round4(res.baseline_static.min_safety_factor)),
    );
    m.insert(
        "optimized_fos".into(),
        JsonValue::Number(round4(res.optimized_static.min_safety_factor)),
    );
    m.insert(
        "iterations".into(),
        JsonValue::Number(res.history.len() as f64),
    );
    m.insert(
        "total_time_ms".into(),
        JsonValue::Number(round4(res.total_time_ms)),
    );
    JsonValue::Object(m)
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
