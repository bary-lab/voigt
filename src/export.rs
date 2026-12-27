use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::element::audit_mesh_quality;
use crate::error::Result;
use crate::json::JsonValue;
use crate::material::Material;
use crate::math::Vec3;
use crate::mesh::{Element, VolumeMesh};
use crate::modal::ModalResult;
use crate::plastic::PlasticResult;
use crate::structural::StaticResult;
use crate::thermal::ThermalResult;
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
