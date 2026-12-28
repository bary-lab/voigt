#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use voigt::audit::{audit_executed_simulation, diff_simulations};
use voigt::dsl::{
    SimulationOutcome, SolveSpec, execute_spec, format_dsl_diagnostics_json, inspect_dsl, parse_dsl,
};
use voigt::element::audit_mesh_quality;
use voigt::error::Result;
use voigt::export::{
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
use voigt::geometry::{TriMesh, builtin_part};
use voigt::harmonic::evaluate_fatigue;
use voigt::material::{builtin_materials, lookup_material};
use voigt::math::Vec3;
use voigt::mcp::run_mcp_stdio;
use voigt::mesh::VolumeMesh;
use voigt::mesher::volume_mesh_to_trimesh;
use voigt::render::Colormap;
use voigt::report_gfx::{
    ViewAngle, render_modal_gallery_png, render_plastic_report_png, render_static_report_png,
    render_thermal_coupled_png, render_topopt_comparison_png,
};
use voigt::step_io::import_step_file;
use voigt::structural::{LinearSolverChoice, StaticProblem, StructuralLoad, solve_static};

fn main() {
    if let Err(e) = run_cli() {
        eprintln!("voigt error: {e}");
        process::exit(1);
    }
}

fn run_cli() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");

    match cmd {
        "--version" | "-V" | "version" => {
            println!("voigt {}", voigt::VERSION);
        }
        "materials" => {
            println!(
                "{:<12} {:<40} {:>7} {:>8} {:>6} {:>8} {:>7}",
                "ID", "Name", "E(GPa)", "Sy(MPa)", "rho", "k(W/mK)", "Tmax(C)"
            );
            for m in builtin_materials() {
                println!(
                    "{:<12} {:<40} {:>7.1} {:>8.1} {:>6.0} {:>8.2} {:>7.0}",
                    m.id,
                    m.name,
                    m.youngs_modulus * 1e-9,
                    m.yield_strength * 1e-6,
                    m.density,
                    m.thermal_conductivity,
                    m.max_service_temp_c
                );
            }
        }
        "mcp" => {
            run_mcp_stdio()?;
        }
        "inspect" => {
            let want_json = args.iter().any(|a| a == "--json");
            let target = args
                .iter()
                .skip(2)
                .find(|a| !a.starts_with('-'))
                .map(String::as_str)
                .unwrap_or("cnc_servo_bracket");
            let p = Path::new(target);
            if p.exists() {
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if ext == "vgt" {
                    let dsl_text = fs::read_to_string(p)?;
                    let diag = inspect_dsl(&dsl_text, p.parent())?;
                    if want_json {
                        println!("{}", format_dsl_diagnostics_json(&diag));
                    } else {
                        println!("Model: {} (DSL: {})", diag.name, target);
                        if let Some(bb) = diag.bbox_mm {
                            println!(
                                "  Geometry: {} ({}) | bbox={:.2}x{:.2}x{:.2} mm",
                                diag.geometry_kind, diag.geometry_source, bb[0], bb[1], bb[2]
                            );
                        } else {
                            println!(
                                "  Geometry: {} ({})",
                                diag.geometry_kind, diag.geometry_source
                            );
                        }
                        println!(
                            "  Mesh: {} (h={:.2} mm, snap={}) | est_elems={} est_nodes={} est_dofs={} est_ram={:.0} MB",
                            diag.element_kind,
                            diag.cell_size_mm,
                            diag.surface_snap,
                            diag.estimated_elements,
                            diag.estimated_nodes,
                            diag.estimated_dofs,
                            diag.estimated_ram_mb
                        );
                        println!(
                            "  Material: {} (ortho={}, regions={:?}) | Solver: {}",
                            diag.material_id,
                            diag.is_orthotropic,
                            diag.region_materials,
                            diag.solver_kind
                        );
                        println!(
                            "  BCs ({}): {:?} | Loads ({}): {:?} | Loadcases: {:?}",
                            diag.boundary_conditions.len(),
                            diag.boundary_conditions,
                            diag.loads.len(),
                            diag.loads,
                            diag.loadcases
                        );
                        println!(
                            "  Options: scl={} fatigue={} adaptive={} | Source: {} lines, {} tokens, {} bytes",
                            diag.scl_count,
                            diag.has_fatigue,
                            diag.has_adaptive,
                            diag.line_count,
                            diag.token_count,
                            diag.byte_count
                        );
                    }
                    return Ok(());
                }
                let (tri, step_holes) = match ext.as_str() {
                    "obj" => (TriMesh::from_obj_file(p)?, Vec::new()),
                    "json" => (TriMesh::from_bary_scene_json(&fs::read_to_string(p)?)?, Vec::new()),
                    "stp" | "step" => {
                        let imp = import_step_file(p)?;
                        (imp.trimesh, imp.holes)
                    }
                    _ => (TriMesh::from_stl_file(p)?, Vec::new()),
                };
                let a = tri.audit();
                let sz = a.bbox.size();
                println!(
                    "File: {} | vertices={} triangles={} watertight={} | size={:.2}x{:.2}x{:.2} mm | volume={:.3} cm^3 | holes={:?}",
                    target,
                    a.num_vertices,
                    a.num_triangles,
                    a.is_watertight,
                    sz.x * 1e3,
                    sz.y * 1e3,
                    sz.z * 1e3,
                    a.signed_volume.abs() * 1e6,
                    step_holes.iter().map(|h| &h.name).collect::<Vec<_>>()
                );
            } else {
                let part = builtin_part(target)?;
                let sz = part.bbox.size();
                println!(
                    "Parametric Part: {} | size={:.1}x{:.1}x{:.1} mm | holes={:?}",
                    part.name,
                    sz.x * 1e3,
                    sz.y * 1e3,
                    sz.z * 1e3,
                    part.holes.iter().map(|h| &h.name).collect::<Vec<_>>()
                );
            }
        }
        "run" => {
            let file = args
                .get(2)
                .ok_or_else(|| voigt::error::VoigtError::InvalidInput("Usage: voigt run <model.vgt> [--out-png ...] [--out-vtu ...] [--out-json ...] [--out-stl ...]".into()))?;
            let path = Path::new(file);
            let dsl_text = fs::read_to_string(path)?;
            let spec = parse_dsl(&dsl_text)?;
            let exec = execute_spec(spec, path.parent())?;

            let out_png = flag_value(&args, "--out-png");
            let out_vtu = flag_value(&args, "--out-vtu");
            let out_json = flag_value(&args, "--out-json");
            let out_stl = flag_value(&args, "--out-stl");
            let out_html = flag_value(&args, "--out-html");
            let az = flag_value(&args, "--az")
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(36.0);
            let el = flag_value(&args, "--el")
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(24.0);
            let cm = match flag_value(&args, "--colormap")
                .unwrap_or_else(|| "turbo".into())
                .to_ascii_lowercase()
                .as_str()
            {
                "viridis" => Colormap::Viridis,
                "inferno" => Colormap::Inferno,
                "jet" => Colormap::Jet,
                _ => Colormap::Turbo,
            };
            let view = ViewAngle {
                azimuth_deg: az,
                elevation_deg: el,
            };

            let q = audit_mesh_quality(&exec.mesh);
            println!(
                "[Voigt] Model '{}' | material={} | elems={} nodes={} min_sj={:.3}",
                exec.spec.name, exec.material.id, q.num_elements, q.num_nodes, q.min_scaled_jacobian
            );

            if !exec.adaptive_history.is_empty() {
                for step in &exec.adaptive_history {
                    println!(
                        "  [AMR iter {}] h={:.2} mm | elems={} dofs={} | max_VM={:.2} MPa | ZZ_err={:.2}%",
                        step.iteration,
                        step.cell_size_mm,
                        step.elements,
                        step.dofs,
                        step.max_von_mises_mpa,
                        step.zz_error_pct
                    );
                }
            }

            let mut report_json = match &exec.outcome {
                SimulationOutcome::Static(r) => {
                    println!(
                        "  [Static] max_VM={:.2} MPa | FoS={:.2}x | max_disp={:.3} mm | ZZ_err={:.2}% | solver={} ({} iters, {:.1} ms)",
                        r.max_von_mises * 1e-6,
                        r.min_safety_factor,
                        r.max_displacement * 1e3,
                        r.zz_error_pct,
                        r.solver_name,
                        r.iterations,
                        r.solve_time_ms
                    );
                    if let Some(fi) = r.max_tsai_wu_index {
                        println!(
                            "  [Composite Tsai-Wu] max_FI={:.4} | min_SR(FoS)={:.2}x | orientation={:?} deg",
                            fi,
                            r.min_tsai_wu_fos.unwrap_or(r.min_safety_factor),
                            exec.material.orientation_deg
                        );
                    }
                    if r.contact_iterations > 0 {
                        println!(
                            "  [Compression Contact] active={} detached={} ({} active-set iters)",
                            r.contact_active_nodes, r.contact_detached_nodes, r.contact_iterations
                        );
                    }
                    if let Some(ref p) = out_png {
                        render_static_report_png(
                            Path::new(p),
                            &exec.spec.name.to_uppercase(),
                            &exec.mesh,
                            &exec.material,
                            r,
                            view,
                            cm,
                            None,
                        )?;
                    }
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_static(r))?;
                    }
                    static_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, r)
                }
                SimulationOutcome::LoadcaseEnvelope(env) => {
                    println!(
                        "  [Loadcase Envelope] {} cases | gov='{}' | env_VM={:.2} MPa | min_FoS={:.2}x | max_disp={:.3} mm | shared_K={:.1} ms total={:.1} ms",
                        env.cases.len(),
                        env.governing_loadcase,
                        env.envelope_max_von_mises * 1e-6,
                        env.envelope_min_safety_factor,
                        env.envelope_max_displacement * 1e3,
                        env.shared_setup_time_ms,
                        env.total_time_ms
                    );
                    if let Some(ref p) = out_png {
                        let gov = &env.cases[env.governing_loadcase_idx];
                        render_static_report_png(
                            Path::new(p),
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
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_envelope(env))?;
                    }
                    loadcase_envelope_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, env)
                }
                SimulationOutcome::NonlinearStatic(nl) => {
                    let r = &nl.static_result;
                    println!(
                        "  [Total-Lagrangian NL] max_VM={:.2} MPa | max_disp={:.3} mm | max_E={:.2}% | min_detF={:.4} | ZZ_err={:.2}% | steps={} nr={} ({:.1} ms)",
                        r.max_von_mises * 1e-6,
                        r.max_displacement * 1e3,
                        nl.max_green_strain * 100.0,
                        nl.min_det_f,
                        r.zz_error_pct,
                        nl.load_steps.len(),
                        nl.total_nr_iterations,
                        nl.total_time_ms
                    );
                    if let Some(ref p) = out_png {
                        render_static_report_png(
                            Path::new(p),
                            &format!("{} (NONLINEAR)", exec.spec.name.to_uppercase()),
                            &exec.mesh,
                            &exec.material,
                            r,
                            view,
                            cm,
                            Some(1.0),
                        )?;
                    }
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_static(r))?;
                    }
                    nonlinear_static_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, nl)
                }
                SimulationOutcome::Plastic(pl) => {
                    let r = &pl.static_result;
                    println!(
                        "  [J2 Plastic] max_VM={:.2} MPa | max_ep={:.4}% | plastic_zone={:.1}% | max_disp={:.3} mm | ZZ_err={:.2}% | steps={} nr_iters={} ({:.1} ms)",
                        r.max_von_mises * 1e-6,
                        pl.max_eq_plastic_strain * 100.0,
                        pl.plastic_zone_fraction * 100.0,
                        r.max_displacement * 1e3,
                        r.zz_error_pct,
                        pl.load_steps.len(),
                        pl.total_nr_iterations,
                        pl.total_time_ms
                    );
                    if let Some(ref p) = out_png {
                        render_plastic_report_png(
                            Path::new(p),
                            &exec.spec.name.to_uppercase(),
                            &exec.mesh,
                            &exec.material,
                            pl,
                            view,
                            cm,
                        )?;
                    }
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_plastic(pl))?;
                    }
                    plastic_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, pl)
                }
                SimulationOutcome::Creep(cr) => {
                    let r = &cr.static_result;
                    println!(
                        "  [Norton Creep] {:.0} h @ {:.0} C | max_eps_c={:.4}% (lim {:.2}%) | VM {:.2}->{:.2} MPa (relax {:.1}%) | LM t_r={:.0} h (FoS {:.2}x) ({:.1} ms)",
                        cr.duration_hours,
                        cr.service_temp_c,
                        cr.max_eq_creep_strain * 100.0,
                        cr.max_strain_limit_pct,
                        cr.initial_max_von_mises_pa * 1e-6,
                        cr.final_max_von_mises_pa * 1e-6,
                        cr.stress_relaxation_pct,
                        cr.rupture_time_hours,
                        cr.rupture_life_fos,
                        cr.total_time_ms
                    );
                    if let Some(ref p) = out_png {
                        render_static_report_png(
                            Path::new(p),
                            &format!("{} (CREEP {:.0}H)", exec.spec.name.to_uppercase(), cr.duration_hours),
                            &exec.mesh,
                            &exec.material,
                            r,
                            view,
                            cm,
                            None,
                        )?;
                    }
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_creep(cr))?;
                    }
                    creep_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, cr)
                }
                SimulationOutcome::Thermal(th) => {
                    println!(
                        "  [Thermal] T_min={:.1} C | T_max={:.1} C | Q_in={:.1} W | Q_conv={:.1} W ({:.1} ms)",
                        th.min_temp_c, th.max_temp_c, th.total_heat_in_w, th.total_heat_convected_w, th.solve_time_ms
                    );
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_thermal(th, None))?;
                    }
                    thermal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, th, None)
                }
                SimulationOutcome::ThermoElastic(th, st) => {
                    println!(
                        "  [Thermo-Elastic] T={:.1}..{:.1} C | thermal_VM={:.2} MPa | FoS={:.2}x | expansion={:.4} mm",
                        th.min_temp_c,
                        th.max_temp_c,
                        st.max_von_mises * 1e-6,
                        st.min_safety_factor,
                        st.max_displacement * 1e3
                    );
                    if let Some(ref p) = out_png {
                        render_thermal_coupled_png(
                            Path::new(p),
                            &exec.spec.name.to_uppercase(),
                            &exec.mesh,
                            &exec.material,
                            th,
                            st,
                            view,
                        )?;
                    }
                    if let Some(ref p) = out_vtu {
                        write_vtu(
                            Path::new(p),
                            &exec.mesh,
                            &vtu_fields_from_thermal(th, Some(st)),
                        )?;
                    }
                    thermal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, th, Some(st))
                }
                SimulationOutcome::ElectroThermal(et) => {
                    println!(
                        "  [Joule Heating] dV={:.4} V | I={:.2} A | R={:.3e} Ohm | P={:.2} W | J_max={:.2} A/mm^2 | T={:.1}..{:.1} C",
                        et.voltage_drop_v,
                        et.total_current_a,
                        et.resistance_ohm,
                        et.joule_power_w,
                        et.max_current_density_a_mm2,
                        et.thermal_result.min_temp_c,
                        et.thermal_result.max_temp_c
                    );
                    if let Some(ref st) = et.static_result {
                        println!(
                            "  [Thermo-Mech]   thermal_VM={:.2} MPa | FoS={:.2}x | expansion={:.4} mm",
                            st.max_von_mises * 1e-6,
                            st.min_safety_factor,
                            st.max_displacement * 1e3
                        );
                        if let Some(ref p) = out_png {
                            render_thermal_coupled_png(
                                Path::new(p),
                                &exec.spec.name.to_uppercase(),
                                &exec.mesh,
                                &exec.material,
                                &et.thermal_result,
                                st,
                                view,
                            )?;
                        }
                    }
                    if let Some(ref p) = out_vtu {
                        write_vtu(
                            Path::new(p),
                            &exec.mesh,
                            &vtu_fields_from_electro_thermal(et),
                        )?;
                    }
                    electro_thermal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, et)
                }
                SimulationOutcome::Modal(md) => {
                    for m in &md.modes {
                        println!(
                            "  [Modal] Mode {}: {:.2} Hz [{}]",
                            m.mode_index, m.frequency_hz, m.dominant_axis
                        );
                    }
                    let ex = match exec.spec.solve {
                        SolveSpec::Modal { excitation_hz, .. } => excitation_hz,
                        _ => None,
                    };
                    if let Some(ref p) = out_png {
                        render_modal_gallery_png(
                            Path::new(p),
                            &exec.spec.name.to_uppercase(),
                            &exec.mesh,
                            &exec.material,
                            md,
                            view,
                            ex,
                        )?;
                    }
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_modal(md))?;
                    }
                    modal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, md)
                }
                SimulationOutcome::PrestressedModal(pm) => {
                    for (i, ((&fb, &fp), &sh)) in pm
                        .base_frequencies_hz
                        .iter()
                        .zip(pm.prestressed_frequencies_hz.iter())
                        .zip(pm.frequency_shift_pct.iter())
                        .enumerate()
                    {
                        println!(
                            "  [Pre-Stressed Modal] Mode {}: {:.2} -> {:.2} Hz ({:+.2}%)",
                            i + 1,
                            fb,
                            fp,
                            sh
                        );
                    }
                    let ex = match exec.spec.solve {
                        SolveSpec::PrestressedModal { excitation_hz, .. } => excitation_hz,
                        _ => None,
                    };
                    if let Some(ref p) = out_png {
                        render_modal_gallery_png(
                            Path::new(p),
                            &format!("{} (PRE-STRESSED)", exec.spec.name.to_uppercase()),
                            &exec.mesh,
                            &exec.material,
                            &pm.prestressed_modal,
                            view,
                            ex,
                        )?;
                    }
                    if let Some(ref p) = out_vtu {
                        write_vtu(
                            Path::new(p),
                            &exec.mesh,
                            &vtu_fields_from_modal(&pm.prestressed_modal),
                        )?;
                    }
                    prestressed_modal_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, pm)
                }
                SimulationOutcome::Harmonic(hm) => {
                    println!(
                        "  [Harmonic FRF] peak={:.2} Hz | peak_amp={:.4} mm | static={:.4} mm | Q={:.1}x (zeta={:.3}, {} pts, {:.1} ms)",
                        hm.peak_freq_hz,
                        hm.peak_amplitude_m * 1e3,
                        hm.static_amplitude_m * 1e3,
                        hm.peak_amplification_q,
                        hm.damping_ratio,
                        hm.sweep.len(),
                        hm.solve_time_ms
                    );
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_harmonic(hm))?;
                    }
                    harmonic_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, hm)
                }
                SimulationOutcome::TransientDynamic(td) => {
                    println!(
                        "  [Transient Newmark] peak_disp={:.3} mm (DAF={:.3}x) @ t={:.2} ms | peak_VM={:.2} MPa | FoS={:.2}x | steps={} ({:.1} ms)",
                        td.peak_displacement_m * 1e3,
                        td.daf,
                        td.peak_time_s * 1e3,
                        td.peak_von_mises_pa * 1e-6,
                        td.min_safety_factor,
                        td.time_history.len().saturating_sub(1),
                        td.solve_time_ms
                    );
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_dynamic(td))?;
                    }
                    transient_dynamic_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, td)
                }
                SimulationOutcome::RandomVibration(rv) => {
                    println!(
                        "  [Random Vib PSD] in={:.2} Grms | out={:.2} Grms | 1s/3s_disp={:.3}/{:.3} mm | 3s_VM={:.2} MPa | FoS_3s={:.2}x | Steinberg_D={:.4} ({:.1} ms)",
                        rv.input_grms,
                        rv.max_accel_1sigma_g,
                        rv.max_disp_1sigma_m * 1e3,
                        rv.max_disp_3sigma_m * 1e3,
                        rv.max_vm_3sigma_pa * 1e-6,
                        rv.steinberg.fos_3sigma,
                        rv.steinberg.total_damage,
                        rv.solve_time_ms
                    );
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_random_vib(rv))?;
                    }
                    random_vib_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, rv)
                }
                SimulationOutcome::ResponseSpectrum(rs) => {
                    println!(
                        "  [Response Spectrum {}] base_shear={:.1} N | max_disp={:.3} mm | max_VM={:.2} MPa | FoS={:.2}x | modal_mass={:.1}% (90%={}) ({:.1} ms)",
                        rs.method.as_str(),
                        rs.base_shear_n,
                        rs.max_disp_m * 1e3,
                        rs.max_von_mises_pa * 1e-6,
                        rs.min_safety_factor,
                        rs.cumulative_dir_mass_ratio * 100.0,
                        rs.modal_mass_90pct_pass,
                        rs.total_time_ms
                    );
                    if let Some(ref p) = out_vtu {
                        write_vtu(Path::new(p), &exec.mesh, &vtu_fields_from_spectrum(rs))?;
                    }
                    response_spectrum_result_to_json(&exec.spec.name, &exec.mesh, &exec.material, rs)
                }
                SimulationOutcome::TopOpt(tp) => {
                    println!(
                        "  [SIMP TopOpt] mass -{:.1}% ({:.3} -> {:.3} kg) | VM {:.1} -> {:.1} MPa | FoS {:.2} -> {:.2} ({:.0} ms)",
                        tp.mass_reduction_pct,
                        tp.baseline_static.total_mass_kg,
                        tp.optimized_static.total_mass_kg,
                        tp.baseline_static.max_von_mises * 1e-6,
                        tp.optimized_static.max_von_mises * 1e-6,
                        tp.baseline_static.min_safety_factor,
                        tp.optimized_static.min_safety_factor,
                        tp.total_time_ms
                    );
                    if let Some(ref p) = out_png {
                        render_topopt_comparison_png(
                            Path::new(p),
                            &exec.spec.name.to_uppercase(),
                            &exec.mesh,
                            &exec.material,
                            tp,
                            view,
                        )?;
                    }
                    if let Some(ref p) = out_vtu {
                        write_vtu(
                            Path::new(p),
                            &tp.optimized_mesh,
                            &vtu_fields_from_static(&tp.optimized_static),
                        )?;
                    }
                    topopt_result_to_json(&exec.spec.name, &exec.material, tp)
                }
            };

            attach_adaptive_history_json(&mut report_json, &exec.adaptive_history);
            attach_scl_json(&mut report_json, &exec.scl_results);
            attach_submodel_json(&mut report_json, exec.submodel_result.as_deref());
            attach_laminate_json(&mut report_json, exec.laminate_audit.as_ref());
            attach_fracture_json(&mut report_json, exec.fracture_audit.as_ref());
            if let Some(ref fr) = exec.fracture_audit {
                println!(
                    "  [LEFM Fracture] {} crack a0={:.2} mm -> ac={:.2} mm | K_I={:.2}/{:.1} MPa*m^0.5 (SF_K={:.2}x) | Paris N_prop={:.2e} (NDT={:.2e}, arrested={})",
                    fr.crack_type.as_str(),
                    fr.initial_crack_mm,
                    fr.critical_crack_mm,
                    fr.k_i_mpa_sqrt_m,
                    fr.k_ic_mpa_sqrt_m,
                    fr.fracture_safety_factor,
                    fr.propagation_cycles,
                    fr.inspection_interval_cycles,
                    fr.arrested
                );
            }
            if let Some(ref la) = exec.laminate_audit {
                println!(
                    "  [Laminate CLT] {} plies ({:.2} mm, sym={} bal={}) | Ex={:.2} Ey={:.2} Gxy={:.2} GPa nu={:.3} | FPF ply #{} ({:.0}deg) RF={:.2}x [{}]",
                    la.num_plies,
                    la.total_thickness_mm,
                    la.is_symmetric,
                    la.is_balanced,
                    la.ex_eff_gpa,
                    la.ey_eff_gpa,
                    la.gxy_eff_gpa,
                    la.nu_xy_eff,
                    la.fpf_ply_index,
                    la.fpf_angle_deg,
                    la.fpf_reserve_factor,
                    la.fpf_mode
                );
            }
            if let Some(ref sub) = exec.submodel_result {
                println!(
                    "  [Submodel] elems={} nodes={} cut_nodes={} | local_VM={:.2} MPa (global {:.2} MPa) | local_ZZ={:.2}% | cut_err={:.2e} mm",
                    sub.sub_mesh.num_elements(),
                    sub.sub_mesh.num_nodes(),
                    sub.cut_boundary_nodes,
                    sub.submodel_max_von_mises * 1e-6,
                    sub.global_max_von_mises * 1e-6,
                    sub.static_result.zz_error_pct,
                    sub.max_cut_disp_mismatch_m * 1e3
                );
            }
            if let Some(f_spec) = exec.spec.fatigue {
                let peak_vm = match &exec.outcome {
                    SimulationOutcome::Static(r) => Some(r.max_von_mises),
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
                    println!(
                        "  [Fatigue S-N] Goodman FoS={:.2}x | Soderberg FoS={:.2}x | life={} (R={:.2})",
                        fres.goodman_fos,
                        fres.soderberg_fos,
                        if fres.infinite_life {
                            "INFINITE (>=1e6)".to_string()
                        } else {
                            format!("{:.2e} cycles", fres.predicted_cycles)
                        },
                        fres.stress_ratio_r
                    );
                    attach_fatigue_json(&mut report_json, Some(&fres));
                }
            }
            if let Some(ref p) = out_html {
                write_html_for_executed(Path::new(p), &exec)?;
            }
            if let Some(ref p) = out_stl {
                let tri = match &exec.outcome {
                    SimulationOutcome::TopOpt(tp) => volume_mesh_to_trimesh(&tp.optimized_mesh, None),
                    _ => volume_mesh_to_trimesh(&exec.mesh, None),
                };
                tri.write_binary_stl(Path::new(p))?;
            }
            if let Some(ref p) = out_json {
                let path_j = PathBuf::from(p);
                if let Some(par) = path_j.parent() {
                    if !par.as_os_str().is_empty() {
                        fs::create_dir_all(par)?;
                    }
                }
                fs::write(path_j, report_json.to_json_pretty())?;
            }
        }
        "diff" => {
            let old_file = args.get(2).ok_or_else(|| {
                voigt::error::VoigtError::InvalidInput(
                    "Usage: voigt diff <old.vgt> <new.vgt> [--json]".into(),
                )
            })?;
            let new_file = args.get(3).ok_or_else(|| {
                voigt::error::VoigtError::InvalidInput(
                    "Usage: voigt diff <old.vgt> <new.vgt> [--json]".into(),
                )
            })?;
            let p_old = Path::new(old_file);
            let p_new = Path::new(new_file);
            let exec_old = execute_spec(parse_dsl(&fs::read_to_string(p_old)?)?, p_old.parent())?;
            let exec_new = execute_spec(parse_dsl(&fs::read_to_string(p_new)?)?, p_new.parent())?;
            let diff = diff_simulations(&exec_old, &exec_new);
            if args.iter().any(|a| a == "--json") {
                println!("{}", diff.to_json().to_json_pretty());
            } else {
                println!(
                    "=== VOIGT DESIGN DIFF: {} -> {} [{}] ===",
                    diff.model_old,
                    diff.model_new,
                    diff.status.as_str()
                );
                println!(
                    "Verdict:  {} -> {}",
                    diff.verdict_old.as_str(),
                    diff.verdict_new.as_str()
                );
                println!(
                    "Material: {} -> {}{}",
                    diff.material_old,
                    diff.material_new,
                    if diff.material_changed { " (CHANGED)" } else { "" }
                );
                println!(
                    "Mesh:     {} elems ({} nodes) -> {} elems ({} nodes)",
                    diff.elements_old, diff.nodes_old, diff.elements_new, diff.nodes_new
                );
                println!(
                    "Mass:     {:.4} -> {:.4} kg ({:+.4} kg, {:+.2}%)",
                    diff.mass_old_kg, diff.mass_new_kg, diff.mass_delta_kg, diff.mass_delta_pct
                );
                if let (Some(o), Some(n), Some(d)) = (
                    diff.max_vm_old_mpa,
                    diff.max_vm_new_mpa,
                    diff.max_vm_delta_mpa,
                ) {
                    println!("Max VM:   {o:.2} -> {n:.2} MPa ({d:+.2} MPa)");
                }
                if let (Some(o), Some(n), Some(d)) =
                    (diff.min_fos_old, diff.min_fos_new, diff.min_fos_delta)
                {
                    println!("Min FoS:  {o:.2}x -> {n:.2}x ({d:+.2}x)");
                }
                if let (Some(o), Some(n), Some(d)) = (
                    diff.max_disp_old_mm,
                    diff.max_disp_new_mm,
                    diff.max_disp_delta_mm,
                ) {
                    println!("Max Disp: {o:.4} -> {n:.4} mm ({d:+.4} mm)");
                }
                if let (Some(o), Some(n), Some(d)) = (
                    diff.zz_error_old_pct,
                    diff.zz_error_new_pct,
                    diff.zz_error_delta_pct,
                ) {
                    println!("ZZ Error: {o:.2}% -> {n:.2}% ({d:+.2}%)");
                }
                if let (Some(o), Some(n), Some(d)) = (
                    diff.first_freq_old_hz,
                    diff.first_freq_new_hz,
                    diff.first_freq_delta_hz,
                ) {
                    println!("Mode 1:   {o:.2} -> {n:.2} Hz ({d:+.2} Hz)");
                }
                for r in &diff.reasons {
                    println!("  * {r}");
                }
            }
        }
        "eval" => {
            let file = args
                .get(2)
                .ok_or_else(|| voigt::error::VoigtError::InvalidInput("Usage: voigt eval <model.vgt> [--json]".into()))?;
            let path = Path::new(file);
            let dsl_text = fs::read_to_string(path)?;
            let spec = parse_dsl(&dsl_text)?;
            let exec = execute_spec(spec, path.parent())?;
            let audit = audit_executed_simulation(&exec);
            if args.iter().any(|a| a == "--json") {
                println!("{}", audit.to_json().to_json_pretty());
            } else {
                println!(
                    "=== VOIGT ENGINEERING AUDIT: {} ===",
                    audit.model_name.to_uppercase()
                );
                println!(
                    "Verdict: {} | Score: {}/100 | Analysis: {}",
                    audit.verdict.as_str(),
                    audit.score_0_100,
                    audit.analysis
                );
                if let Some(vm) = audit.max_von_mises_mpa {
                    println!(
                        "Peak Von Mises: {:.2} MPa | Min FoS: {:.2}x (Target {:.1}x) | Max Disp: {:.3} mm",
                        vm,
                        audit.min_safety_factor.unwrap_or(0.0),
                        audit.target_safety_factor,
                        audit.max_displacement_mm.unwrap_or(0.0)
                    );
                }
                if let Some(zz) = audit.zz_error_pct {
                    println!("Zienkiewicz-Zhu Mesh Error (eta): {:.2}%", zz);
                }
                if let Some(fi) = audit.max_tsai_wu_index {
                    println!("Peak Tsai-Wu Failure Index: {:.4}", fi);
                }
                if let Some(ep) = audit.max_eq_plastic_strain {
                    println!(
                        "Max Eq Plastic Strain: {:.4}% | Plastic Zone: {:.2}%",
                        ep * 100.0,
                        audit.plastic_zone_pct.unwrap_or(0.0)
                    );
                }
                if let Some(t) = audit.max_temp_c {
                    println!(
                        "Peak Temp: {:.1} C | Thermal Margin: {:.1} C",
                        t,
                        audit.thermal_margin_c.unwrap_or(0.0)
                    );
                }
                if let Some(f1) = audit.first_natural_freq_hz {
                    println!("Fundamental Frequency f1: {:.2} Hz", f1);
                }
                if let Some(q) = audit.harmonic_peak_q {
                    println!(
                        "Harmonic FRF Peak: {:.2} Hz | Amplification Q: {:.1}x",
                        audit.harmonic_peak_freq_hz.unwrap_or(0.0),
                        q
                    );
                }
                if let Some(ref f) = audit.fatigue {
                    println!(
                        "Fatigue Life (R={:.2}, N={:.1e}): Goodman FoS={:.2}x | Soderberg FoS={:.2}x | Life={}",
                        f.stress_ratio_r,
                        f.target_cycles,
                        f.goodman_fos,
                        f.soderberg_fos,
                        if f.infinite_life {
                            "INFINITE".to_string()
                        } else {
                            format!("{:.2e} cycles", f.predicted_cycles)
                        }
                    );
                }
                for step in &audit.adaptive_history {
                    println!(
                        "  [AMR iter {}] h={:.2} mm | elems={} | max_VM={:.2} MPa | ZZ_err={:.2}%",
                        step.iteration,
                        step.cell_size_mm,
                        step.elements,
                        step.max_von_mises_mpa,
                        step.zz_error_pct
                    );
                }
                for h in &audit.hotspots {
                    println!(
                        "  Hotspot #{}: {:.2} {} at ({:.1}, {:.1}, {:.1}) mm",
                        h.rank,
                        h.value,
                        h.unit,
                        h.position_mm[0],
                        h.position_mm[1],
                        h.position_mm[2]
                    );
                }
                for r in &audit.recommendations {
                    println!("  [{}][{}] {}", r.priority, r.category, r.summary);
                    println!("      -> {}", r.quantitative_detail);
                }
            }
        }
        "bench" => {
            let scale = args.get(2).map(String::as_str).unwrap_or("all");
            run_scale_benchmarks(scale)?;
        }
        "help" | "--help" | "-h" => {
            println!("Voigt {} — Pure-Rust AI-Native Headless 3D FEA Engine", voigt::VERSION);
            println!("Usage: voigt <command> [options]\n");
            println!("Commands:");
            println!("  run <file.vgt>      Run DSL simulation (--out-png, --out-html, --out-vtu, --out-json, --out-stl)");
            println!("  eval <file.vgt>     Run deterministic AI structural audit & redesign advisor (--json)");
            println!("  diff <old.vgt> <new.vgt>  Compare two FEA revisions for CI sign-off (--json)");
            println!("  inspect <target>    Inspect STL/OBJ/STEP(.stp)/bary file or built-in parametric part");
            println!("  bench [10k|50k|200k|all]  Run 10k/50k/200k DOF scaling & analytical accuracy benchmarks");
            println!("  materials           List 14 built-in engineering materials (isotropic & 3D orthotropic SI)");
            println!("  mcp                 Start Slim 5-Tool JSON-RPC 2.0 MCP server on stdio");
            println!("  version             Print Voigt version");
        }
        other => {
            eprintln!("Unknown command: {other}. Run `voigt help` for usage.");
            process::exit(2);
        }
    }
    Ok(())
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn run_scale_benchmarks(scale: &str) -> Result<()> {
    let mat = lookup_material("Al6061_T6")?;
    let l: f64 = 1.0;
    let h: f64 = 0.12;
    let b: f64 = 0.10;
    let p_load: f64 = 2000.0;
    let i_zz = b * h.powi(3) / 12.0;
    let area = b * h;
    let delta_eb = p_load * l.powi(3) / (3.0 * mat.youngs_modulus * i_zz);
    let kappa = 10.0 * (1.0 + mat.poissons_ratio) / (12.0 + 11.0 * mat.poissons_ratio);
    let delta_tim = delta_eb + p_load * l / (kappa * mat.shear_modulus() * area);

    let cases: Vec<(&str, usize, usize, usize)> = match scale {
        "10k" => vec![("10k", 36, 9, 8)],
        "50k" => vec![("50k", 64, 15, 15)],
        "200k" => vec![("200k", 100, 25, 25)],
        _ => vec![("10k", 36, 9, 8), ("50k", 64, 15, 15), ("200k", 100, 25, 25)],
    };

    println!(
        "{:<6} {:>9} {:>9} {:>10} {:>10} {:>7} {:>9} {:>26}",
        "Scale", "Elems", "DOFs", "Asm(ms)", "Solve(ms)", "Iters", "Err(%)", "Solver"
    );
    for (tag, nx, ny, nz) in cases {
        let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), nx, ny, nz);
        let mut prob = StaticProblem::new(mat.clone());
        prob.solver = LinearSolverChoice::PcgAmg;
        prob.pcg_tol = 1e-7;
        let fixed = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
        prob.fix_nodes(&fixed);
        let tip_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
        prob.loads.push(StructuralLoad::TotalFaceForce {
            face_indices: tip_faces,
            total_force: Vec3::new(0.0, -p_load, 0.0),
        });
        let res = solve_static(&mesh, &prob)?;
        let tip_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
        let avg_uy: f64 = tip_nodes
            .iter()
            .map(|&ni| -res.displacements[ni].y)
            .sum::<f64>()
            / tip_nodes.len() as f64;
        let err_pct = (avg_uy - delta_tim).abs() / delta_tim * 100.0;
        println!(
            "{:<6} {:>9} {:>9} {:>10.1} {:>10.1} {:>7} {:>8.3}% {:>26}",
            tag,
            mesh.num_elements(),
            mesh.num_nodes() * 3,
            res.assembly_time_ms,
            res.solve_time_ms,
            res.iterations,
            err_pct,
            res.solver_name
        );
    }
    Ok(())
}
