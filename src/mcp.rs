use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::Path;

use crate::audit::audit_executed_simulation;
use crate::dsl::{SimulationOutcome, execute_spec, parse_dsl};
use crate::element::audit_mesh_quality;
use crate::error::{Result, VoigtError};
use crate::export::{
    executed_simulation_to_json, write_html_for_executed, write_vtu_for_executed,
};
use crate::geometry::{TriMesh, builtin_part};
use crate::json::{JsonValue, j_bool, j_num, j_r4, j_str, j_val, parse_json};
use crate::material::builtin_materials;
use crate::mesh::ElementKind;
use crate::mesher::{MesherConfig, mesh_parametric_part, mesh_trimesh, volume_mesh_to_trimesh};
use crate::render::Colormap;
use crate::report_gfx::{ViewAngle, render_executed_png};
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
            "target|string|File path (.stl/.obj/.stp/.step/.json) or built-in part name (cnc_servo_bracket, l_bracket, finned_heatsink, drone_arm)",
            "target",
        ),
        tool_schema(
            "voigt_mesh",
            "Generate a conformal 3D volumetric finite element mesh (hex8, tet4, or tet10) with strict Jacobian quality verification.",
            "target|string|STL/OBJ path or built-in part name\nelement|string|Element type: hex8 (C3D8I), tet4, or tet10\nsize_mm|number|Target cell edge size in millimeters",
            "target",
        ),
        tool_schema(
            "voigt_solve",
            "Run 3D linear/orthotropic static (Tsai-Wu, fatigue S-N/Goodman, Hertzian contact, LEFM fracture, bearing/bolt-preload, compression contact, ZZ AMR), parametric size optimization, Total Lagrangian / Neo-Hookean hyperelastic, J2 elasto-plastic, Norton creep, harmonic FRF, response spectrum, random vibration PSD, acoustic cavity, 6-DOF port stiffness, Darcy seepage, electro-thermal Joule heating, thermal, thermo-elastic, modal, or SIMP topopt from a compact Voigt DSL script; export VTU/HTML5/JSON/STL.",
            "dsl|string|Compact Voigt .vgt simulation DSL script\nout_vtu|string|Optional path to export ParaView .vtu file\nout_html|string|Optional path to export interactive zero-CDN single-file HTML5 3D viewer\nout_stl|string|Optional path to export optimized/deformed .stl file",
            "dsl",
        ),
        tool_schema(
            "voigt_render",
            "Solve a Voigt DSL model and render a cinema-grade 2400x1440 (2.5K QHD, 2x2 SSAA + SSAO) PNG engineering contour report (Turbo/Viridis/Inferno colorbar, callout arrows, deformed ghost overlay).",
            "dsl|string|Compact Voigt .vgt simulation DSL script\nout_png|string|Output PNG file path\ncolormap|string|Optional colormap: turbo, viridis, inferno, jet",
            "dsl,out_png",
        ),
        tool_schema(
            "voigt_eval",
            "Run deterministic AI structural engineering audit: computes max Von Mises, Tsai-Wu failure index, equivalent plastic strain, ZZ discretization error eta%, min Safety Factor, 3D hotspot coordinates, Kt, and quantitative redesign recommendations.",
            "dsl|string|Compact Voigt .vgt simulation DSL script",
            "dsl",
        ),
    ];
    let mut m = BTreeMap::new();
    j_val(&mut m, "tools", JsonValue::Array(tools));
    JsonValue::Object(m)
}

#[inline(never)]
fn tool_schema(name: &str, desc: &str, props_spec: &str, required_csv: &str) -> JsonValue {
    let mut prop_map = BTreeMap::new();
    for line in props_spec.lines() {
        let mut it = line.splitn(3, '|');
        if let (Some(pname), Some(ptype), Some(pdesc)) = (it.next(), it.next(), it.next()) {
            let mut p = BTreeMap::new();
            j_str(&mut p, "type", ptype);
            j_str(&mut p, "description", pdesc);
            j_val(&mut prop_map, pname, JsonValue::Object(p));
        }
    }
    let mut schema = BTreeMap::new();
    j_str(&mut schema, "type", "object");
    j_val(&mut schema, "properties", JsonValue::Object(prop_map));
    j_val(
        &mut schema,
        "required",
        JsonValue::Array(
            required_csv
                .split(',')
                .filter(|r| !r.is_empty())
                .map(|r| JsonValue::String(r.into()))
                .collect(),
        ),
    );

    let mut t = BTreeMap::new();
    j_str(&mut t, "name", name);
    j_str(&mut t, "description", desc);
    j_val(&mut t, "inputSchema", JsonValue::Object(schema));
    JsonValue::Object(t)
}

fn mcp_text_result(payload: JsonValue) -> JsonValue {
    let mut content_item = BTreeMap::new();
    j_str(&mut content_item, "type", "text");
    j_str(&mut content_item, "text", &payload.to_json_pretty());
    let mut res = BTreeMap::new();
    j_val(
        &mut res,
        "content",
        JsonValue::Array(vec![JsonValue::Object(content_item)]),
    );
    j_bool(&mut res, "isError", false);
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
    j_str(&mut m, "element_kind", elem_str);
    j_num(&mut m, "nodes", q.num_nodes as f64);
    j_num(&mut m, "elements", q.num_elements as f64);
    j_num(&mut m, "structural_dofs", q.structural_dofs as f64);
    j_r4(&mut m, "min_scaled_jacobian", q.min_scaled_jacobian);
    j_r4(&mut m, "avg_scaled_jacobian", q.avg_scaled_jacobian);
    j_num(&mut m, "degenerate_elements", q.degenerate_elements as f64);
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
        write_vtu_for_executed(Path::new(vtu_path), &exec)?;
    }

    if let Some(html_path) = args.get("out_html").and_then(|v| v.as_str()) {
        write_html_for_executed(Path::new(html_path), &exec)?;
    }

    if let Some(stl_path) = args.get("out_stl").and_then(|v| v.as_str()) {
        let tri = match &exec.outcome {
            SimulationOutcome::TopOpt(tp) => volume_mesh_to_trimesh(&tp.optimized_mesh, None),
            SimulationOutcome::ParamOptimize(po) => {
                volume_mesh_to_trimesh(&po.optimized_mesh, None)
            }
            _ => volume_mesh_to_trimesh(&exec.mesh, None),
        };
        tri.write_binary_stl(Path::new(stl_path))?;
    }

    Ok(executed_simulation_to_json(&exec))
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
    render_executed_png(Path::new(out_png), &exec, ViewAngle::default(), cm)?;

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
