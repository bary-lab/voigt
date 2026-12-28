use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::Path;

use crate::audit::audit_executed_simulation;
use crate::dsl::{SimulationOutcome, SolveSpec, execute_spec, parse_dsl};
use crate::element::audit_mesh_quality;
use crate::error::{Result, VoigtError};
use crate::export::{
    attach_adaptive_history_json, attach_fatigue_json, attach_fracture_json, attach_laminate_json,
    attach_scl_json, attach_submodel_json, creep_result_to_json, electro_thermal_result_to_json,
    harmonic_result_to_json, loadcase_envelope_result_to_json, modal_result_to_json,
    nonlinear_static_result_to_json, plastic_result_to_json, prestressed_modal_result_to_json,
    random_vib_result_to_json, response_spectrum_result_to_json, static_result_to_json,
    thermal_result_to_json, topopt_result_to_json, transient_dynamic_result_to_json,
    vtu_fields_from_creep, vtu_fields_from_dynamic, vtu_fields_from_electro_thermal,
    vtu_fields_from_envelope, vtu_fields_from_harmonic, vtu_fields_from_modal,
    vtu_fields_from_plastic, vtu_fields_from_random_vib, vtu_fields_from_spectrum,
    vtu_fields_from_static, vtu_fields_from_thermal, write_html_for_executed, write_vtu,
};
use crate::geometry::{TriMesh, builtin_part};
use crate::harmonic::evaluate_fatigue;
use crate::json::{JsonValue, parse_json};
use crate::material::builtin_materials;
use crate::math::Vec3;
use crate::mesh::ElementKind;
use crate::mesher::{MesherConfig, mesh_parametric_part, mesh_trimesh, volume_mesh_to_trimesh};
use crate::render::Colormap;
use crate::report_gfx::{
    ViewAngle, render_modal_gallery_png, render_plastic_report_png, render_static_report_png,
    render_thermal_coupled_png, render_topopt_comparison_png,
};
use crate::step_io::import_step_file;

/// Run the Voigt Slim 5-Tool MCP JSON-RPC 2.0 server over stdin/stdout.
pub fn run_mcp_stdio() -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp) = handle_mcp_message(trimmed) {
            writeln!(stdout, "{}", resp.to_json_string())?;
            stdout.flush()?;
        }
    }
    Ok(())
}

/// Handle a single JSON-RPC 2.0 request line, returning `None` for notifications.
pub fn handle_mcp_message(line: &str) -> Option<JsonValue> {
    let req = match parse_json(line) {
        Ok(v) => v,
        Err(e) => {
            return Some(jsonrpc_error(JsonValue::Null, -32700, &e.to_string()));
        }
    };
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = req.get("params");

    // Notifications without id produce no response
    let id = id?;

    let result = match method {
        "initialize" => Ok(mcp_initialize_result()),
        "ping" => Ok(JsonValue::Object(BTreeMap::new())),
        "tools/list" => Ok(mcp_tools_list()),
        "tools/call" => handle_tool_call(params),
        other => {
            return Some(jsonrpc_error(
                id,
                -32601,
                &format!("Method not found: {other}"),
            ));
        }
    };

    match result {
        Ok(val) => Some(jsonrpc_ok(id, val)),
        Err(e) => Some(jsonrpc_error(id, -32000, &e.to_string())),
    }
}

fn jsonrpc_ok(id: JsonValue, result: JsonValue) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("jsonrpc".into(), JsonValue::String("2.0".into()));
    m.insert("id".into(), id);
    m.insert("result".into(), result);
    JsonValue::Object(m)
}

fn jsonrpc_error(id: JsonValue, code: i32, msg: &str) -> JsonValue {
    let mut err = BTreeMap::new();
    err.insert("code".into(), JsonValue::Number(code as f64));
    err.insert("message".into(), JsonValue::String(msg.into()));
    let mut m = BTreeMap::new();
    m.insert("jsonrpc".into(), JsonValue::String("2.0".into()));
    m.insert("id".into(), id);
    m.insert("error".into(), JsonValue::Object(err));
    JsonValue::Object(m)
}

fn mcp_initialize_result() -> JsonValue {
    let mut info = BTreeMap::new();
    info.insert("name".into(), JsonValue::String("voigt-fea-mcp".into()));
    info.insert("version".into(), JsonValue::String(crate::VERSION.into()));

    let mut tools_cap = BTreeMap::new();
    tools_cap.insert("listChanged".into(), JsonValue::Bool(false));
    let mut caps = BTreeMap::new();
    caps.insert("tools".into(), JsonValue::Object(tools_cap));

    let mut res = BTreeMap::new();
    res.insert(
        "protocolVersion".into(),
        JsonValue::String("2024-11-05".into()),
    );
    res.insert("serverInfo".into(), JsonValue::Object(info));
    res.insert("capabilities".into(), JsonValue::Object(caps));
    JsonValue::Object(res)
}

fn mcp_tools_list() -> JsonValue {
    let tools = vec![
        tool_schema(
            "voigt_inspect",
            "Inspect an STL/OBJ/STEP AP242 (.stp/.step)/bary geometry file or built-in parametric part (bbox, watertightness, semantic faces & named holes, material catalog).",
            &[("target", "string", "File path (.stl/.obj/.stp/.step/.json) or built-in part name (cnc_servo_bracket, l_bracket, finned_heatsink, drone_arm)")],
            &["target"],
        ),
        tool_schema(
            "voigt_mesh",
            "Generate a conformal 3D volumetric finite element mesh (hex8, tet4, or tet10) with strict Jacobian quality verification.",
            &[
                ("target", "string", "STL/OBJ path or built-in part name"),
                ("element", "string", "Element type: hex8 (C3D8I), tet4, or tet10"),
                ("size_mm", "number", "Target cell edge size in millimeters"),
            ],
            &["target"],
        ),
        tool_schema(
            "voigt_solve",
            "Run 3D linear/orthotropic static (Tsai-Wu, fatigue S-N/Goodman, bearing/bolt-preload, compression contact, ZZ AMR), Total Lagrangian large-deformation, J2 elasto-plastic, harmonic FRF, thermal, thermo-elastic, modal, or SIMP topopt from a compact Voigt DSL script; export VTU/HTML5/JSON/STL.",
            &[
                ("dsl", "string", "Compact Voigt .vgt simulation DSL script"),
                ("out_vtu", "string", "Optional path to export ParaView .vtu file"),
                ("out_html", "string", "Optional path to export interactive zero-CDN single-file HTML5 3D viewer"),
                ("out_stl", "string", "Optional path to export optimized/deformed .stl file"),
            ],
            &["dsl"],
        ),
        tool_schema(
            "voigt_render",
            "Solve a Voigt DSL model and render a cinema-grade 2400x1440 (2.5K QHD, 2x2 SSAA + SSAO) PNG engineering contour report (Turbo/Viridis/Inferno colorbar, callout arrows, deformed ghost overlay).",
            &[
                ("dsl", "string", "Compact Voigt .vgt simulation DSL script"),
                ("out_png", "string", "Output PNG file path"),
                ("colormap", "string", "Optional colormap: turbo, viridis, inferno, jet"),
            ],
            &["dsl", "out_png"],
        ),
        tool_schema(
            "voigt_eval",
            "Run deterministic AI structural engineering audit: computes max Von Mises, Tsai-Wu failure index, equivalent plastic strain, ZZ discretization error eta%, min Safety Factor, 3D hotspot coordinates, Kt, and quantitative redesign recommendations.",
            &[("dsl", "string", "Compact Voigt .vgt simulation DSL script")],
            &["dsl"],
        ),
    ];
    let mut m = BTreeMap::new();
    m.insert("tools".into(), JsonValue::Array(tools));
    JsonValue::Object(m)
}

fn tool_schema(
    name: &str,
    desc: &str,
    props: &[(&str, &str, &str)],
    required: &[&str],
) -> JsonValue {
    let mut prop_map = BTreeMap::new();
    for &(pname, ptype, pdesc) in props {
        let mut p = BTreeMap::new();
        p.insert("type".into(), JsonValue::String(ptype.into()));
        p.insert("description".into(), JsonValue::String(pdesc.into()));
        prop_map.insert(pname.into(), JsonValue::Object(p));
    }
    let mut schema = BTreeMap::new();
    schema.insert("type".into(), JsonValue::String("object".into()));
    schema.insert("properties".into(), JsonValue::Object(prop_map));
    schema.insert(
        "required".into(),
        JsonValue::Array(
            required
                .iter()
                .map(|&r| JsonValue::String(r.into()))
                .collect(),
        ),
    );

    let mut t = BTreeMap::new();
    t.insert("name".into(), JsonValue::String(name.into()));
    t.insert("description".into(), JsonValue::String(desc.into()));
    t.insert("inputSchema".into(), JsonValue::Object(schema));
    JsonValue::Object(t)
}

fn mcp_text_result(payload: JsonValue) -> JsonValue {
    let mut content_item = BTreeMap::new();
    content_item.insert("type".into(), JsonValue::String("text".into()));
    content_item.insert("text".into(), JsonValue::String(payload.to_json_pretty()));
    let mut res = BTreeMap::new();
    res.insert(
        "content".into(),
        JsonValue::Array(vec![JsonValue::Object(content_item)]),
    );
    res.insert("isError".into(), JsonValue::Bool(false));
    JsonValue::Object(res)
}

fn handle_tool_call(params: Option<&JsonValue>) -> Result<JsonValue> {
    let params = params.ok_or_else(|| VoigtError::InvalidInput("Missing tools/call params".into()))?;
    let name = params
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| VoigtError::InvalidInput("Missing tool name".into()))?;
    let args = params.get("arguments").unwrap_or(&JsonValue::Null);

    let payload = match name {
        "voigt_inspect" => tool_inspect(args)?,
        "voigt_mesh" => tool_mesh(args)?,
        "voigt_solve" => tool_solve(args)?,
        "voigt_render" => tool_render(args)?,
        "voigt_eval" => tool_eval(args)?,
        other => {
            return Err(VoigtError::InvalidInput(format!(
                "Unknown MCP tool '{other}'"
            )));
        }
    };
    Ok(mcp_text_result(payload))
}

fn tool_inspect(args: &JsonValue) -> Result<JsonValue> {
    let target = args
        .get("target")
        .and_then(|v| v.as_str())
        .ok_or_else(|| VoigtError::InvalidInput("voigt_inspect requires 'target'".into()))?;

    let mut m = BTreeMap::new();
    m.insert("target".into(), JsonValue::String(target.into()));
    let path = Path::new(target);
    if path.exists() {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let (tri, step_holes, step_faces) = match ext.as_str() {
            "stl" => (TriMesh::from_stl_file(path)?, Vec::new(), Vec::new()),
            "obj" => (TriMesh::from_obj_file(path)?, Vec::new(), Vec::new()),
            "stp" | "step" => {
                let imp = import_step_file(path)?;
                (imp.trimesh, imp.holes, imp.named_faces)
            }
            "json" => (
                TriMesh::from_bary_scene_json(&std::fs::read_to_string(path)?)?,
                Vec::new(),
                Vec::new(),
            ),
            _ => {
                return Err(VoigtError::Geometry(format!(
                    "Unsupported file extension '.{ext}'"
                )));
            }
        };
        let a = tri.audit();
        m.insert("source".into(), JsonValue::String("file".into()));
        m.insert("vertices".into(), JsonValue::Number(a.num_vertices as f64));
        m.insert("triangles".into(), JsonValue::Number(a.num_triangles as f64));
        m.insert("watertight".into(), JsonValue::Bool(a.is_watertight));
        if !step_holes.is_empty() {
            m.insert(
                "named_holes".into(),
                JsonValue::Array(
                    step_holes
                        .into_iter()
                        .map(|h| JsonValue::String(h.name))
                        .collect(),
                ),
            );
        }
        if !step_faces.is_empty() {
            m.insert(
                "step_named_faces".into(),
                JsonValue::Array(step_faces.into_iter().map(JsonValue::String).collect()),
            );
        }
        let sz = a.bbox.size();
        m.insert(
            "size_mm".into(),
            JsonValue::Array(vec![
                JsonValue::Number((sz.x * 1e3 * 100.0).round() / 100.0),
                JsonValue::Number((sz.y * 1e3 * 100.0).round() / 100.0),
                JsonValue::Number((sz.z * 1e3 * 100.0).round() / 100.0),
            ]),
        );
    } else {
        let part = builtin_part(target)?;
        let sz = part.bbox.size();
        m.insert("source".into(), JsonValue::String("parametric_builtin".into()));
        m.insert("name".into(), JsonValue::String(part.name));
        m.insert(
            "size_mm".into(),
            JsonValue::Array(vec![
                JsonValue::Number((sz.x * 1e3 * 100.0).round() / 100.0),
                JsonValue::Number((sz.y * 1e3 * 100.0).round() / 100.0),
                JsonValue::Number((sz.z * 1e3 * 100.0).round() / 100.0),
            ]),
        );
        m.insert(
            "named_holes".into(),
            JsonValue::Array(
                part.holes
                    .into_iter()
                    .map(|h| JsonValue::String(h.name))
                    .collect(),
            ),
        );
    }
    m.insert(
        "semantic_faces".into(),
        JsonValue::Array(
            ["left", "right", "top", "bottom", "front", "back", "fins", "all"]
                .into_iter()
                .map(|s| JsonValue::String(s.into()))
                .collect(),
        ),
    );
    m.insert(
        "available_materials".into(),
        JsonValue::Array(
            builtin_materials()
                .into_iter()
                .map(|mat| JsonValue::String(mat.id))
                .collect(),
        ),
    );
    Ok(JsonValue::Object(m))
}

fn tool_mesh(args: &JsonValue) -> Result<JsonValue> {
    let target = args
        .get("target")
        .and_then(|v| v.as_str())
        .ok_or_else(|| VoigtError::InvalidInput("voigt_mesh requires 'target'".into()))?;
    let elem_str = args
        .get("element")
        .and_then(|v| v.as_str())
        .unwrap_or("hex8");
    let element_kind = match elem_str.to_ascii_lowercase().as_str() {
        "tet4" => ElementKind::Tet4,
        "tet10" => ElementKind::Tet10,
        _ => ElementKind::Hex8,
    };
    let size_m = args
        .get("size_mm")
        .and_then(|v| v.as_f64())
        .map(|mm| mm * 1e-3)
        .unwrap_or(0.0);

    let cfg = MesherConfig {
        element_kind,
        cell_size: size_m,
        ..Default::default()
    };
    let path = Path::new(target);
    let mesh = if path.exists() {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let tri = match ext.as_str() {
            "stl" => TriMesh::from_stl_file(path)?,
            "obj" => TriMesh::from_obj_file(path)?,
            "stp" | "step" => import_step_file(path)?.trimesh,
            _ => TriMesh::from_bary_scene_json(&std::fs::read_to_string(path)?)?,
        };
        mesh_trimesh(&tri, &cfg)?
    } else {
        mesh_parametric_part(&builtin_part(target)?, &cfg)?
    };
    let q = audit_mesh_quality(&mesh);
    let mut m = BTreeMap::new();
    m.insert("element_kind".into(), JsonValue::String(elem_str.into()));
    m.insert("nodes".into(), JsonValue::Number(q.num_nodes as f64));
    m.insert("elements".into(), JsonValue::Number(q.num_elements as f64));
    m.insert(
        "structural_dofs".into(),
        JsonValue::Number(q.structural_dofs as f64),
    );
    m.insert(
        "min_scaled_jacobian".into(),
        JsonValue::Number((q.min_scaled_jacobian * 1e4).round() / 1e4),
    );
    m.insert(
        "avg_scaled_jacobian".into(),
        JsonValue::Number((q.avg_scaled_jacobian * 1e4).round() / 1e4),
    );
    m.insert(
        "degenerate_elements".into(),
        JsonValue::Number(q.degenerate_elements as f64),
    );
    Ok(JsonValue::Object(m))
}

fn tool_solve(args: &JsonValue) -> Result<JsonValue> {
    let dsl = args
        .get("dsl")
        .and_then(|v| v.as_str())
        .ok_or_else(|| VoigtError::InvalidInput("voigt_solve requires 'dsl'".into()))?;
    let spec = parse_dsl(dsl)?;
    let exec = execute_spec(spec, None)?;

    if let Some(vtu_path) = args.get("out_vtu").and_then(|v| v.as_str()) {
        match &exec.outcome {
            SimulationOutcome::Static(r) => {
                write_vtu(Path::new(vtu_path), &exec.mesh, &vtu_fields_from_static(r))?;
            }
            SimulationOutcome::LoadcaseEnvelope(env) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_envelope(env),
                )?;
            }
            SimulationOutcome::NonlinearStatic(nl) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_static(&nl.static_result),
                )?;
            }
            SimulationOutcome::Plastic(pl) => {
                write_vtu(Path::new(vtu_path), &exec.mesh, &vtu_fields_from_plastic(pl))?;
            }
            SimulationOutcome::Creep(cr) => {
                write_vtu(Path::new(vtu_path), &exec.mesh, &vtu_fields_from_creep(cr))?;
            }
            SimulationOutcome::Thermal(th) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_thermal(th, None),
                )?;
            }
            SimulationOutcome::ThermoElastic(th, st) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_thermal(th, Some(st)),
                )?;
            }
            SimulationOutcome::ElectroThermal(et) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_electro_thermal(et),
                )?;
            }
            SimulationOutcome::Modal(md) => {
                write_vtu(Path::new(vtu_path), &exec.mesh, &vtu_fields_from_modal(md))?;
            }
            SimulationOutcome::PrestressedModal(pm) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_modal(&pm.prestressed_modal),
                )?;
            }
            SimulationOutcome::Harmonic(hm) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_harmonic(hm),
                )?;
            }
            SimulationOutcome::TransientDynamic(td) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_dynamic(td),
                )?;
            }
            SimulationOutcome::RandomVibration(rv) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_random_vib(rv),
                )?;
            }
            SimulationOutcome::ResponseSpectrum(rs) => {
                write_vtu(
                    Path::new(vtu_path),
                    &exec.mesh,
                    &vtu_fields_from_spectrum(rs),
                )?;
            }
            SimulationOutcome::TopOpt(tp) => {
                write_vtu(
                    Path::new(vtu_path),
                    &tp.optimized_mesh,
                    &vtu_fields_from_static(&tp.optimized_static),
                )?;
            }
        }
    }

    if let Some(html_path) = args.get("out_html").and_then(|v| v.as_str()) {
        write_html_for_executed(Path::new(html_path), &exec)?;
    }

    if let Some(stl_path) = args.get("out_stl").and_then(|v| v.as_str()) {
        let tri = match &exec.outcome {
            SimulationOutcome::TopOpt(tp) => volume_mesh_to_trimesh(&tp.optimized_mesh, None),
            _ => volume_mesh_to_trimesh(&exec.mesh, None),
        };
        tri.write_binary_stl(Path::new(stl_path))?;
    }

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
        SimulationOutcome::ElectroThermal(et) => {
            electro_thermal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, et)
        }
        SimulationOutcome::Modal(md) => {
            modal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, md)
        }
        SimulationOutcome::PrestressedModal(pm) => {
            prestressed_modal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, pm)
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
    };
    attach_adaptive_history_json(&mut report, &exec.adaptive_history);
    attach_scl_json(&mut report, &exec.scl_results);
    attach_submodel_json(&mut report, exec.submodel_result.as_deref());
    attach_laminate_json(&mut report, exec.laminate_audit.as_ref());
    attach_fracture_json(&mut report, exec.fracture_audit.as_ref());
    if let Some(f_spec) = exec.spec.fatigue {
        let peak_vm = match &exec.outcome {
            SimulationOutcome::Static(r) => Some(r.max_von_mises),
            SimulationOutcome::NonlinearStatic(nl) => Some(nl.static_result.max_von_mises),
            SimulationOutcome::Plastic(pl) => Some(pl.static_result.max_von_mises),
            SimulationOutcome::Creep(cr) => Some(cr.static_result.max_von_mises),
            SimulationOutcome::ThermoElastic(_, st) => Some(st.max_von_mises),
            SimulationOutcome::ElectroThermal(et) => {
                et.static_result.as_ref().map(|st| st.max_von_mises)
            }
            SimulationOutcome::TopOpt(tp) => Some(tp.optimized_static.max_von_mises),
            _ => None,
        };
        if let Some(vm) = peak_vm {
            let fres = evaluate_fatigue(&exec.material, vm, f_spec);
            attach_fatigue_json(&mut report, Some(&fres));
        }
    }
    Ok(report)
}

fn tool_render(args: &JsonValue) -> Result<JsonValue> {
    let dsl = args
        .get("dsl")
        .and_then(|v| v.as_str())
        .ok_or_else(|| VoigtError::InvalidInput("voigt_render requires 'dsl'".into()))?;
    let out_png = args
        .get("out_png")
        .and_then(|v| v.as_str())
        .ok_or_else(|| VoigtError::InvalidInput("voigt_render requires 'out_png'".into()))?;
    let cm = match args
        .get("colormap")
        .and_then(|v| v.as_str())
        .unwrap_or("turbo")
        .to_ascii_lowercase()
        .as_str()
    {
        "viridis" => Colormap::Viridis,
        "inferno" => Colormap::Inferno,
        "jet" => Colormap::Jet,
        _ => Colormap::Turbo,
    };

    let spec = parse_dsl(dsl)?;
    let exec = execute_spec(spec, None)?;
    let path = Path::new(out_png);
    let view = ViewAngle::default();

    match &exec.outcome {
        SimulationOutcome::Static(r) => {
            render_static_report_png(
                path,
                &exec.spec.name.to_uppercase(),
                &exec.mesh,
                &exec.material,
                r,
                view,
                cm,
                None,
            )?;
        }
        SimulationOutcome::LoadcaseEnvelope(env) => {
            let gov = &env.cases[env.governing_loadcase_idx];
            render_static_report_png(
                path,
                &format!(
                    "{} (ENVELOPE GOV: {})",
                    exec.spec.name.to_uppercase(),
                    env.governing_loadcase.to_uppercase()
                ),
                &exec.mesh,
                &exec.material,
                &gov.result,
                view,
                cm,
                None,
            )?;
        }
        SimulationOutcome::NonlinearStatic(nl) => {
            render_static_report_png(
                path,
                &format!("{} (NONLINEAR)", exec.spec.name.to_uppercase()),
                &exec.mesh,
                &exec.material,
                &nl.static_result,
                view,
                cm,
                Some(1.0),
            )?;
        }
        SimulationOutcome::Plastic(pl) => {
            render_plastic_report_png(
                path,
                &exec.spec.name.to_uppercase(),
                &exec.mesh,
                &exec.material,
                pl,
                view,
                cm,
            )?;
        }
        SimulationOutcome::Creep(cr) => {
            render_static_report_png(
                path,
                &format!(
                    "{} (NORTON CREEP {:.0}h)",
                    exec.spec.name.to_uppercase(),
                    cr.duration_hours
                ),
                &exec.mesh,
                &exec.material,
                &cr.static_result,
                view,
                cm,
                None,
            )?;
        }
        SimulationOutcome::ThermoElastic(th, st) => {
            render_thermal_coupled_png(
                path,
                &exec.spec.name.to_uppercase(),
                &exec.mesh,
                &exec.material,
                th,
                st,
                view,
            )?;
        }
        SimulationOutcome::ElectroThermal(et) => {
            if let Some(ref st) = et.static_result {
                render_thermal_coupled_png(
                    path,
                    &exec.spec.name.to_uppercase(),
                    &exec.mesh,
                    &exec.material,
                    &et.thermal_result,
                    st,
                    view,
                )?;
            } else {
                let mut dummy = crate::structural::StaticProblem::new(exec.material.clone());
                dummy.fix_nodes(&exec.mesh.select_nodes(|_, p| {
                    (p.y - exec.mesh.bbox().min.y).abs() < 1e-4
                }));
                dummy.loads.push(crate::structural::StructuralLoad::ThermalField {
                    nodal_temp_c: et.thermal_result.temperatures_c.clone(),
                    ref_temp_c: et.thermal_result.min_temp_c,
                });
                let st = crate::structural::solve_static(&exec.mesh, &dummy)?;
                render_thermal_coupled_png(
                    path,
                    &exec.spec.name.to_uppercase(),
                    &exec.mesh,
                    &exec.material,
                    &et.thermal_result,
                    &st,
                    view,
                )?;
            }
        }
        SimulationOutcome::Thermal(th) => {
            // Render pure thermal by reusing static zero-stress wrapper or direct thermal contour
            let mut dummy = crate::structural::StaticProblem::new(exec.material.clone());
            dummy.fix_nodes(&exec.mesh.select_nodes(|_, p| {
                (p.y - exec.mesh.bbox().min.y).abs() < 1e-4
            }));
            dummy.loads.push(crate::structural::StructuralLoad::ThermalField {
                nodal_temp_c: th.temperatures_c.clone(),
                ref_temp_c: 25.0,
            });
            let st = crate::structural::solve_static(&exec.mesh, &dummy)?;
            render_thermal_coupled_png(
                path,
                &exec.spec.name.to_uppercase(),
                &exec.mesh,
                &exec.material,
                th,
                &st,
                view,
            )?;
        }
        SimulationOutcome::Modal(md) => {
            let ex = match exec.spec.solve {
                SolveSpec::Modal { excitation_hz, .. } => excitation_hz,
                _ => None,
            };
            render_modal_gallery_png(
                path,
                &exec.spec.name.to_uppercase(),
                &exec.mesh,
                &exec.material,
                md,
                view,
                ex,
            )?;
        }
        SimulationOutcome::PrestressedModal(pm) => {
            let ex = match exec.spec.solve {
                SolveSpec::PrestressedModal { excitation_hz, .. } => excitation_hz,
                _ => None,
            };
            render_modal_gallery_png(
                path,
                &format!("{} (PRE-STRESSED)", exec.spec.name.to_uppercase()),
                &exec.mesh,
                &exec.material,
                &pm.prestressed_modal,
                view,
                ex,
            )?;
        }
        SimulationOutcome::Harmonic(hm) => {
            // Render harmonic peak amplitude envelope using static report template
            let dummy = crate::structural::StaticResult {
                displacements: hm.peak_displacements.clone(),
                raw_u: Vec::new(),
                nodal_stresses: Vec::new(),
                nodal_von_mises: hm
                    .peak_displacements
                    .iter()
                    .map(|d| d.norm() * 1e9)
                    .collect(),
                element_stresses: Vec::new(),
                element_von_mises: Vec::new(),
                max_displacement: hm.peak_amplitude_m,
                max_displacement_node: hm.peak_node,
                max_von_mises: hm.peak_amplitude_m * 1e9,
                max_von_mises_node: hm.peak_node,
                max_von_mises_pos: exec.mesh.nodes[hm.peak_node],
                max_principal_stress: 0.0,
                min_principal_stress: 0.0,
                min_safety_factor: 999.0,
                yield_ratio: 0.0,
                nodal_tsai_wu: None,
                max_tsai_wu_index: None,
                min_tsai_wu_fos: None,
                zz_error_pct: 0.0,
                element_zz_error_pct: Vec::new(),
                contact_active_nodes: 0,
                contact_detached_nodes: 0,
                contact_iterations: 0,
                compliance: 0.0,
                total_volume: 0.0,
                total_mass_kg: hm.total_mass_kg,
                applied_force_sum: crate::math::Vec3::ZERO,
                reaction_force_sum: crate::math::Vec3::ZERO,
                applied_moment_sum: crate::math::Vec3::ZERO,
                reaction_moment_sum: crate::math::Vec3::ZERO,
                anchor_reactions: Vec::new(),
                assembly_time_ms: 0.0,
                solve_time_ms: hm.solve_time_ms,
                iterations: hm.sweep.len(),
                relative_residual: 0.0,
                solver_name: format!("Harmonic FRF Q={:.1}x", hm.peak_amplification_q),
            };
            render_static_report_png(
                path,
                &format!("{} (FRF {:.1} HZ)", exec.spec.name.to_uppercase(), hm.peak_freq_hz),
                &exec.mesh,
                &exec.material,
                &dummy,
                view,
                cm,
                None,
            )?;
        }
        SimulationOutcome::TransientDynamic(td) => {
            let dummy = crate::structural::StaticResult {
                displacements: td.peak_displacements.clone(),
                raw_u: Vec::new(),
                nodal_stresses: Vec::new(),
                nodal_von_mises: td.peak_nodal_von_mises.clone(),
                element_stresses: Vec::new(),
                element_von_mises: Vec::new(),
                max_displacement: td.peak_displacement_m,
                max_displacement_node: td.peak_displacement_node,
                max_von_mises: td.peak_von_mises_pa,
                max_von_mises_node: td.peak_von_mises_node,
                max_von_mises_pos: td.peak_von_mises_pos,
                max_principal_stress: 0.0,
                min_principal_stress: 0.0,
                min_safety_factor: td.min_safety_factor,
                yield_ratio: if td.min_safety_factor > 1e-6 {
                    1.0 / td.min_safety_factor
                } else {
                    0.0
                },
                nodal_tsai_wu: None,
                max_tsai_wu_index: None,
                min_tsai_wu_fos: None,
                zz_error_pct: 0.0,
                element_zz_error_pct: Vec::new(),
                contact_active_nodes: 0,
                contact_detached_nodes: 0,
                contact_iterations: 0,
                compliance: 0.0,
                total_volume: 0.0,
                total_mass_kg: td.total_mass_kg,
                applied_force_sum: crate::math::Vec3::ZERO,
                reaction_force_sum: crate::math::Vec3::ZERO,
                applied_moment_sum: crate::math::Vec3::ZERO,
                reaction_moment_sum: crate::math::Vec3::ZERO,
                anchor_reactions: Vec::new(),
                assembly_time_ms: 0.0,
                solve_time_ms: td.solve_time_ms,
                iterations: td.time_history.len().saturating_sub(1),
                relative_residual: 0.0,
                solver_name: td.solver_name.clone(),
            };
            render_static_report_png(
                path,
                &format!(
                    "{} (NEWMARK {:.1} MS)",
                    exec.spec.name.to_uppercase(),
                    td.peak_time_s * 1e3
                ),
                &exec.mesh,
                &exec.material,
                &dummy,
                view,
                cm,
                None,
            )?;
        }
        SimulationOutcome::RandomVibration(rv) => {
            let dummy = crate::structural::StaticResult {
                displacements: rv.nodal_disp_3sigma_vec.clone(),
                raw_u: Vec::new(),
                nodal_stresses: Vec::new(),
                nodal_von_mises: rv.nodal_vm_3sigma_pa.clone(),
                element_stresses: Vec::new(),
                element_von_mises: Vec::new(),
                max_displacement: rv.max_disp_3sigma_m,
                max_displacement_node: rv.peak_disp_node,
                max_von_mises: rv.max_vm_3sigma_pa,
                max_von_mises_node: rv.peak_vm_node,
                max_von_mises_pos: rv.peak_vm_pos,
                max_principal_stress: 0.0,
                min_principal_stress: 0.0,
                min_safety_factor: rv.steinberg.fos_3sigma,
                yield_ratio: if rv.steinberg.fos_3sigma > 1e-6 {
                    1.0 / rv.steinberg.fos_3sigma
                } else {
                    0.0
                },
                nodal_tsai_wu: None,
                max_tsai_wu_index: None,
                min_tsai_wu_fos: None,
                zz_error_pct: 0.0,
                element_zz_error_pct: Vec::new(),
                contact_active_nodes: 0,
                contact_detached_nodes: 0,
                contact_iterations: 0,
                compliance: 0.0,
                total_volume: 0.0,
                total_mass_kg: rv.total_mass_kg,
                applied_force_sum: crate::math::Vec3::ZERO,
                reaction_force_sum: crate::math::Vec3::ZERO,
                applied_moment_sum: crate::math::Vec3::ZERO,
                reaction_moment_sum: crate::math::Vec3::ZERO,
                anchor_reactions: Vec::new(),
                assembly_time_ms: 0.0,
                solve_time_ms: rv.solve_time_ms,
                iterations: rv.response_psd.len(),
                relative_residual: 0.0,
                solver_name: format!("Random PSD ({:.1} Grms)", rv.max_accel_1sigma_g),
            };
            render_static_report_png(
                path,
                &format!(
                    "{} (PSD 3-SIGMA {:.1} GRMS)",
                    exec.spec.name.to_uppercase(),
                    rv.max_accel_1sigma_g
                ),
                &exec.mesh,
                &exec.material,
                &dummy,
                view,
                cm,
                None,
            )?;
        }
        SimulationOutcome::ResponseSpectrum(rs) => {
            let dummy = crate::structural::StaticResult {
                displacements: rs.nodal_disp_vec.clone(),
                raw_u: Vec::new(),
                nodal_stresses: Vec::new(),
                nodal_von_mises: rs.nodal_von_mises_pa.clone(),
                element_stresses: Vec::new(),
                element_von_mises: rs.element_von_mises_pa.clone(),
                max_displacement: rs.max_disp_m,
                max_displacement_node: rs.peak_disp_node,
                max_von_mises: rs.max_von_mises_pa,
                max_von_mises_node: rs.peak_vm_node,
                max_von_mises_pos: rs.peak_vm_pos,
                max_principal_stress: 0.0,
                min_principal_stress: 0.0,
                min_safety_factor: rs.min_safety_factor,
                yield_ratio: if rs.min_safety_factor > 1e-6 {
                    1.0 / rs.min_safety_factor
                } else {
                    0.0
                },
                nodal_tsai_wu: None,
                max_tsai_wu_index: None,
                min_tsai_wu_fos: None,
                zz_error_pct: 0.0,
                element_zz_error_pct: Vec::new(),
                contact_active_nodes: 0,
                contact_detached_nodes: 0,
                contact_iterations: 0,
                compliance: 0.0,
                total_volume: 0.0,
                total_mass_kg: rs.modal_result.total_mass_kg,
                applied_force_sum: Vec3::ZERO,
                reaction_force_sum: Vec3::ZERO,
                applied_moment_sum: Vec3::ZERO,
                reaction_moment_sum: Vec3::ZERO,
                anchor_reactions: Vec::new(),
                assembly_time_ms: 0.0,
                solve_time_ms: rs.total_time_ms,
                iterations: rs.mode_responses.len(),
                relative_residual: 0.0,
                solver_name: format!("Response Spectrum {}", rs.method.as_str()),
            };
            render_static_report_png(
                Path::new(out_png),
                &format!(
                    "{} ({} SPECTRUM, Vb={:.0}N)",
                    exec.spec.name.to_uppercase(),
                    rs.method.as_str(),
                    rs.base_shear_n
                ),
                &exec.mesh,
                &exec.material,
                &dummy,
                view,
                cm,
                None,
            )?;
        }
        SimulationOutcome::TopOpt(tp) => {
            render_topopt_comparison_png(
                path,
                &exec.spec.name.to_uppercase(),
                &exec.mesh,
                &exec.material,
                tp,
                view,
            )?;
        }
    }

    let mut m = BTreeMap::new();
    m.insert("status".into(), JsonValue::String("rendered".into()));
    m.insert("out_png".into(), JsonValue::String(out_png.into()));
    m.insert("resolution".into(), JsonValue::String("1600x960".into()));
    Ok(JsonValue::Object(m))
}

fn tool_eval(args: &JsonValue) -> Result<JsonValue> {
    let dsl = args
        .get("dsl")
        .and_then(|v| v.as_str())
        .ok_or_else(|| VoigtError::InvalidInput("voigt_eval requires 'dsl'".into()))?;
    let spec = parse_dsl(dsl)?;
    let exec = execute_spec(spec, None)?;
    Ok(audit_executed_simulation(&exec).to_json())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcp_5_tools_protocol_smoke() {
        let init = handle_mcp_message(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        )
        .unwrap();
        assert_eq!(
            init.get("result")
                .and_then(|r| r.get("serverInfo"))
                .and_then(|s| s.get("name"))
                .and_then(|n| n.as_str()),
            Some("voigt-fea-mcp")
        );

        let list = handle_mcp_message(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
        )
        .unwrap();
        let tools = list
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(|t| t.as_array())
            .unwrap();
        assert_eq!(tools.len(), 5);

        let inspect = handle_mcp_message(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"voigt_inspect","arguments":{"target":"cnc_servo_bracket"}}}"#,
        )
        .unwrap();
        assert!(inspect.to_json_string().contains("top_hole"));

        let eval = handle_mcp_message(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"voigt_eval","arguments":{"dsl":"model \"t\" {\n geometry: part(\"cnc_servo_bracket\")\n mesh: hex8(size=9mm)\n material: Al6061_T6\n fix(face=\"left\")\n load(face=\"top_hole\", force=[0, -500N, 0])\n solve: static(safety_factor=2.0)\n}"}}}"#,
        )
        .unwrap();
        assert!(eval.to_json_string().contains("voigt.audit.v1"));
    }
}
