//! Zero-file-I/O in-memory Browser / WASM32 public API for `voigt`.
//!
//! All functions accept pure `&str` DSL inputs and return JSON or self-contained HTML5 strings
//! without touching the host filesystem, compiling cleanly under both native targets and
//! `wasm32-unknown-unknown` with `#![forbid(unsafe_code)]` and zero production unwraps/panics.

use std::collections::BTreeMap;

use crate::audit::{audit_executed_simulation, diff_simulations};
use crate::dsl::{ExecutedSimulation, SimulationOutcome, execute_spec, inspect_dsl, parse_dsl};
use crate::error::Result;
use crate::export::{
    attach_adaptive_history_json, attach_fatigue_json, attach_fracture_json, attach_laminate_json,
    attach_scl_json, attach_submodel_json, creep_result_to_json, electro_thermal_result_to_json,
    format_html_for_executed,
    harmonic_result_to_json, loadcase_envelope_result_to_json, modal_result_to_json,
    nonlinear_static_result_to_json, plastic_result_to_json, prestressed_modal_result_to_json,
    random_vib_result_to_json, response_spectrum_result_to_json, static_result_to_json,
    thermal_result_to_json, topopt_result_to_json, transient_dynamic_result_to_json,
};
use crate::harmonic::evaluate_fatigue;
use crate::json::JsonValue;
use crate::material::builtin_materials;

fn ok_envelope(key: &str, payload: JsonValue) -> String {
    let mut m = BTreeMap::new();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert(key.into(), payload);
    JsonValue::Object(m).to_json_string()
}

fn err_envelope(msg: &str) -> String {
    let mut m = BTreeMap::new();
    m.insert("ok".into(), JsonValue::Bool(false));
    m.insert("error".into(), JsonValue::String(msg.to_string()));
    JsonValue::Object(m).to_json_string()
}

fn executed_to_report_json(exec: &ExecutedSimulation) -> JsonValue {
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
            SimulationOutcome::LoadcaseEnvelope(env) => Some(env.envelope_max_von_mises),
            SimulationOutcome::NonlinearStatic(nl) => Some(nl.static_result.max_von_mises),
            SimulationOutcome::Plastic(pl) => Some(pl.static_result.max_von_mises),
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
    report
}

/// Inspect a `.vgt` DSL script in memory (instant pre-solve diagnostics without meshing/solving),
/// returning `{"ok":true,"inspect":...}` or `{"ok":false,"error":"..."}`.
pub fn inspect_dsl_json(dsl: &str) -> String {
    match inspect_dsl(dsl, None) {
        Ok(diag) => ok_envelope("inspect", diag.to_json()),
        Err(e) => err_envelope(&e.to_string()),
    }
}

/// Parse and solve a `.vgt` DSL script in memory, returning `{"ok":true,"report":...}` or
/// `{"ok":false,"error":"..."}` without panicking or accessing the filesystem.
pub fn solve_dsl_json(dsl: &str) -> String {
    match parse_dsl(dsl).and_then(|spec| execute_spec(spec, None)) {
        Ok(exec) => ok_envelope("report", executed_to_report_json(&exec)),
        Err(e) => err_envelope(&e.to_string()),
    }
}

/// Parse, solve, and run deterministic engineering audit on a `.vgt` DSL script in memory,
/// returning `{"ok":true,"audit":...}` or `{"ok":false,"error":"..."}`.
pub fn eval_dsl_json(dsl: &str) -> String {
    match parse_dsl(dsl).and_then(|spec| execute_spec(spec, None)) {
        Ok(exec) => ok_envelope("audit", audit_executed_simulation(&exec).to_json()),
        Err(e) => err_envelope(&e.to_string()),
    }
}

/// Compare two `.vgt` DSL design revisions in memory and return `{"ok":true,"diff":...}`
/// with `IMPROVED` / `REGRESSED` / `UNCHANGED` CI gate status.
pub fn diff_dsl_json(old_dsl: &str, new_dsl: &str) -> String {
    let run = || -> Result<JsonValue> {
        let exec_old = execute_spec(parse_dsl(old_dsl)?, None)?;
        let exec_new = execute_spec(parse_dsl(new_dsl)?, None)?;
        Ok(diff_simulations(&exec_old, &exec_new).to_json())
    };
    match run() {
        Ok(diff_json) => ok_envelope("diff", diff_json),
        Err(e) => err_envelope(&e.to_string()),
    }
}

/// Parse, solve, and generate a complete zero-CDN single-file HTML5 3D viewer document in memory.
pub fn export_html_viewer(dsl: &str) -> Result<String> {
    let spec = parse_dsl(dsl)?;
    let exec = execute_spec(spec, None)?;
    Ok(format_html_for_executed(&exec))
}

/// Return all 14 built-in SI isotropic & 3D orthotropic materials as a JSON array string.
pub fn list_materials_json() -> String {
    let arr: Vec<JsonValue> = builtin_materials()
        .into_iter()
        .map(|mat| {
            let mut m = BTreeMap::new();
            m.insert("id".into(), JsonValue::String(mat.id.clone()));
            m.insert("name".into(), JsonValue::String(mat.name.clone()));
            m.insert("orthotropic".into(), JsonValue::Bool(mat.is_orthotropic()));
            m.insert(
                "youngs_modulus_gpa".into(),
                JsonValue::Number((mat.youngs_modulus * 1e-9 * 100.0).round() / 100.0),
            );
            m.insert(
                "yield_strength_mpa".into(),
                JsonValue::Number((mat.yield_strength * 1e-6 * 100.0).round() / 100.0),
            );
            m.insert("density_kg_m3".into(), JsonValue::Number(mat.density));
            JsonValue::Object(m)
        })
        .collect();
    ok_envelope("materials", JsonValue::Array(arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wasm_api_in_memory_and_malformed_zero_panic() {
        let dsl = r#"model "wasm_beam" {
  geometry: box(120mm, 20mm, 20mm)
  mesh: hex8(size=20mm)
  material: Al6061_T6
  fix(face="left")
  load(face="right", force=[0, -250N, 0])
  solve: static(safety_factor=2.0)
}"#;
        let solved = solve_dsl_json(dsl);
        assert!(solved.contains("\"ok\":true"));
        assert!(solved.contains("voigt.report.v1"));

        let audited = eval_dsl_json(dsl);
        assert!(audited.contains("\"ok\":true"));
        assert!(audited.contains("voigt.audit.v1"));

        let html = export_html_viewer(dsl).unwrap();
        assert!(html.contains("<!doctype html>"));
        assert!(!html.contains("https://") && !html.contains("http://"));

        let mats = list_materials_json();
        assert!(mats.contains("Al6061_T6") && mats.contains("CFRP"));

        // Zero-panic malformed DSL guards
        for bad in [
            "",
            "{{{not valid dsl!!!",
            "model \"x\" { geometry: unknown_shape() }",
            "model \"y\" { geometry: box(10mm, 10mm, 10mm)\n solve: static\n }",
        ] {
            let r1 = solve_dsl_json(bad);
            assert!(r1.contains("\"ok\":false"), "Expected error for '{bad}': {r1}");
            let r2 = eval_dsl_json(bad);
            assert!(r2.contains("\"ok\":false"), "Expected error for '{bad}': {r2}");
            let r3 = diff_dsl_json(bad, dsl);
            assert!(r3.contains("\"ok\":false"), "Expected error for '{bad}': {r3}");
            assert!(export_html_viewer(bad).is_err());
        }
    }
}
