#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use voigt::audit::{audit_executed_simulation, diff_simulations};
use voigt::dsl::{
    SimulationOutcome, execute_spec, format_dsl_diagnostics_json, inspect_dsl, parse_dsl,
    primary_static_result,
};
use voigt::element::audit_mesh_quality;
use voigt::error::Result;
use voigt::export::{
    executed_simulation_to_json, write_bytes_ensuring_dir, write_html_for_executed,
    write_vtu_for_executed,
};
use voigt::geometry::{TriMesh, builtin_part};
use voigt::harmonic::evaluate_fatigue;
use voigt::material::{builtin_materials, lookup_material};
use voigt::math::Vec3;
use voigt::mcp::run_mcp_stdio;
use voigt::mesh::VolumeMesh;
use voigt::mesher::volume_mesh_to_trimesh;
use voigt::render::Colormap;
use voigt::report_gfx::{ViewAngle, render_executed_png};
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
                        let bb_str = diag
                            .bbox_mm
                            .map(|bb| format!(" | bbox={:.2}x{:.2}x{:.2} mm", bb[0], bb[1], bb[2]))
                            .unwrap_or_default();
                        println!(
                            "Model: {} (DSL: {})\n  Geometry: {} ({}){}\n  Mesh: {} (h={:.2} mm, snap={}) | est_elems={} est_nodes={} est_dofs={} est_ram={:.0} MB\n  Material: {} (ortho={}, regions={:?}) | Solver: {}\n  BCs ({}): {:?} | Loads ({}): {:?} | Loadcases: {:?}\n  Options: scl={} fatigue={} adaptive={} | Source: {} lines, {} tokens, {} bytes",
                            diag.name, target, diag.geometry_kind, diag.geometry_source, bb_str,
                            diag.element_kind, diag.cell_size_mm, diag.surface_snap,
                            diag.estimated_elements, diag.estimated_nodes, diag.estimated_dofs, diag.estimated_ram_mb,
                            diag.material_id, diag.is_orthotropic, diag.region_materials, diag.solver_kind,
                            diag.boundary_conditions.len(), diag.boundary_conditions,
                            diag.loads.len(), diag.loads, diag.loadcases,
                            diag.scl_count, diag.has_fatigue, diag.has_adaptive,
                            diag.line_count, diag.token_count, diag.byte_count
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
                .ok_or_else(|| voigt::error::VoigtError::inv("Usage: voigt run <model.vgt> [--out-png ...] [--out-vtu ...] [--out-json ...] [--out-stl ...]"))?;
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

            match &exec.outcome {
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
                }
                SimulationOutcome::NonlinearStatic(nl) => {
                    let r = &nl.static_result;
                    if nl.is_hyperelastic {
                        let lbl = if nl.hyperelastic_model == "mooney_rivlin" {
                            "Mooney-Rivlin Hyperelastic"
                        } else {
                            "Neo-Hookean Hyperelastic"
                        };
                        println!(
                            "  [{lbl}] Cauchy_VM={:.3} MPa | max_stretch={:.4}x | J_min={:.4} | max_disp={:.3} mm | steps={} nr={} ({:.1} ms)",
                            r.max_von_mises * 1e-6,
                            nl.max_principal_stretch,
                            nl.min_det_f,
                            r.max_displacement * 1e3,
                            nl.load_steps.len(),
                            nl.total_nr_iterations,
                            nl.total_time_ms
                        );
                    } else {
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
                    }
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
                }
                SimulationOutcome::Creep(cr) => {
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
                }
                SimulationOutcome::Thermal(th) => {
                    println!(
                        "  [Thermal] T_min={:.1} C | T_max={:.1} C | Q_in={:.1} W | Q_conv={:.1} W ({:.1} ms)",
                        th.min_temp_c, th.max_temp_c, th.total_heat_in_w, th.total_heat_convected_w, th.solve_time_ms
                    );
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
                }
                SimulationOutcome::ThermalShock(ts) => {
                    println!(
                        "  [Thermal Shock] peak_VM={:.2} MPa @ t={:.2}s (final {:.2} MPa, amp {:.2}x) | FoS={:.2}x | grad={:.2} C/mm | Bi={:.2} ({:.1} ms)",
                        ts.peak_von_mises_pa * 1e-6,
                        ts.critical_time_s,
                        ts.final_von_mises_pa * 1e-6,
                        ts.shock_amplification,
                        ts.min_safety_factor,
                        ts.max_temp_gradient_c_per_mm,
                        ts.biot_number,
                        ts.total_time_ms
                    );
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
                    }
                }
                SimulationOutcome::Piezo(pz) => {
                    println!(
                        "  [Piezoelectric ({})] max_disp={:.4} um | V_oc={:.3} V | F_blk={:.2} N | Q={:.2} nC | C={:.2} nF | E_max={:.3} kV/mm ({:.1} ms)",
                        pz.poling_axis,
                        pz.max_disp_um,
                        pz.open_circuit_voltage_v,
                        pz.blocked_force_n,
                        pz.total_charge_nc,
                        pz.capacitance_nf,
                        pz.max_electric_field_kv_mm,
                        pz.total_time_ms
                    );
                }
                SimulationOutcome::Modal(md) => {
                    for m in &md.modes {
                        println!(
                            "  [Modal] Mode {}: {:.2} Hz [{}]",
                            m.mode_index, m.frequency_hz, m.dominant_axis
                        );
                    }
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
                }
                SimulationOutcome::Campbell(cb) => {
                    println!(
                        "  [Campbell {:.0}..{:.0} RPM] {} speed pts | {} critical crossings ({:.1} ms)",
                        cb.rpm_min,
                        cb.rpm_max,
                        cb.speed_points.len(),
                        cb.critical_speeds.len(),
                        cb.total_time_ms
                    );
                    for cs in &cb.critical_speeds {
                        println!(
                            "    Critical {}X Mode {}: {:.1} RPM ({:.2} Hz)",
                            cs.engine_order, cs.mode_index, cs.critical_rpm, cs.frequency_hz
                        );
                    }
                }
                SimulationOutcome::Acoustic(ac) => {
                    println!(
                        "  [Acoustic Helmholtz] medium={} (c={:.1} m/s) | vol={:.4} m^3 | closed={} ({:.1} ms)",
                        ac.medium, ac.speed_of_sound_m_s, ac.cavity_volume_m3, ac.is_closed_cavity, ac.solve_time_ms
                    );
                    for m in &ac.modes {
                        println!(
                            "    Mode {}: {:.2} Hz | lambda={:.3} m | axis={} | nodal_plane={:.1}%",
                            m.mode_index,
                            m.frequency_hz,
                            m.wavelength_m,
                            m.dominant_axis,
                            m.nodal_plane_fraction * 100.0
                        );
                    }
                }
                SimulationOutcome::PortStiffness(ps) => {
                    println!(
                        "  [6-DOF Superelement '{}'] K_direct=[{:.1}, {:.1}, {:.1}] N/mm | K_rot=[{:.2}, {:.2}, {:.2}] N*m/deg | recip={:.2e} ({:.1} ms)",
                        ps.port_name,
                        ps.direct_stiffness_n_per_mm[0],
                        ps.direct_stiffness_n_per_mm[1],
                        ps.direct_stiffness_n_per_mm[2],
                        ps.rotational_stiffness_nm_per_deg[0],
                        ps.rotational_stiffness_nm_per_deg[1],
                        ps.rotational_stiffness_nm_per_deg[2],
                        ps.reciprocity_rel_err,
                        ps.solve_time_ms
                    );
                }
                SimulationOutcome::Darcy(dr) => {
                    println!(
                        "  [Darcy Seepage ({})] dP={:.2} kPa | Q={:.4} L/min | v_max={:.3e} m/s | k_eff={:.3e} m^2 | i_max={:.3} (Piping SF={:.2}x) ({:.1} ms)",
                        dr.medium,
                        dr.pressure_drop_pa * 1e-3,
                        dr.total_flow_lpm,
                        dr.max_darcy_velocity_m_s,
                        dr.effective_permeability_m2,
                        dr.max_hydraulic_gradient,
                        dr.piping_safety_factor,
                        dr.solve_time_ms
                    );
                }
                SimulationOutcome::Poroelastic(pe) => {
                    println!(
                        "  [Biot Poroelastic (aB={:.2})] max_p={:.2} kPa | disp={:.4} mm | eff_VM={:.2} MPa | U={:.1}% (Tv={:.2}) ({:.1} ms)",
                        pe.biot_alpha,
                        pe.darcy_result.max_pressure_pa * 1e-3,
                        pe.static_result.max_displacement * 1e3,
                        pe.static_result.max_von_mises * 1e-6,
                        pe.final_consolidation_degree * 100.0,
                        pe.final_time_factor_tv,
                        pe.total_time_ms
                    );
                }
                SimulationOutcome::DiffusionStress(ds) => {
                    println!(
                        "  [Fickian Diffusion Stress] c_avg={:.4} (max={:.4}) | peak_VM={:.2} MPa | tensile={:.2} MPa | FoS={:.2}x ({:.1} ms)",
                        ds.avg_conc,
                        ds.max_conc,
                        ds.peak_von_mises_pa * 1e-6,
                        ds.max_tensile_principal_pa * 1e-6,
                        ds.min_safety_factor,
                        ds.total_time_ms
                    );
                }
                SimulationOutcome::Contact(ct) => {
                    println!(
                        "  [Unilateral AL Contact] active={}/{} | F_contact={:.2} N | p_max={:.2} MPa | pen={:.2e} m | VM={:.2} MPa | FoS={:.2}x ({} iters, {:.1} ms)",
                        ct.active_contact_nodes,
                        ct.total_candidate_nodes,
                        ct.total_contact_force_n,
                        ct.max_contact_pressure_pa * 1e-6,
                        ct.max_penetration_m,
                        ct.static_result.max_von_mises * 1e-6,
                        ct.static_result.min_safety_factor,
                        ct.outer_iterations,
                        ct.total_time_ms
                    );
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
                }
                SimulationOutcome::RandomVibration(rv) => {
                    println!(
                        "  [Random Vib PSD] in={:.2} Grms | out={:.2} Grms | 1s/3s_disp={:.3}/{:.3} mm | 3s_VM={:.2} MPa | FoS_3s={:.2}x | Dirlik={:.1}h Steinberg={:.1}h Rayleigh={:.1}h (gamma={:.3}, {:.1} ms)",
                        rv.input_grms,
                        rv.max_accel_1sigma_g,
                        rv.max_disp_1sigma_m * 1e3,
                        rv.max_disp_3sigma_m * 1e3,
                        rv.max_vm_3sigma_pa * 1e-6,
                        rv.steinberg.fos_3sigma,
                        rv.psd_fatigue.dirlik_life_h,
                        rv.psd_fatigue.steinberg_life_h,
                        rv.psd_fatigue.rayleigh_life_h,
                        rv.psd_fatigue.irregularity_gamma,
                        rv.solve_time_ms
                    );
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
                }
                SimulationOutcome::ParamOptimize(po) => {
                    let p_str: Vec<String> = po
                        .best_params
                        .iter()
                        .map(|(n, v, u)| format!("{n}={v:.3}{u}"))
                        .collect();
                    println!(
                        "  [Parametric Opt] feasible={} | mass {:.4}->{:.4} kg ({:+.1}%) | [{}] | FoS={:.2}x | disp={:.3} mm | evals={} ({:.0} ms)",
                        po.feasible,
                        po.initial_mass_kg,
                        po.optimized_mass_kg,
                        -po.mass_reduction_pct,
                        p_str.join(", "),
                        po.optimized_fos,
                        po.optimized_max_disp_mm,
                        po.total_evals,
                        po.total_time_ms
                    );
                }
            }

            if let Some(ref p) = out_png {
                render_executed_png(Path::new(p), &exec, view, cm)?;
            }
            if let Some(ref p) = out_vtu {
                write_vtu_for_executed(Path::new(p), &exec)?;
            }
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
            if let Some(ref hz) = exec.hertz_contact {
                println!(
                    "  [Hertz Contact] {} ({}/{}) F={:.1} N [{}] | p0={:.1} MPa | half_w={:.4} mm | tau_max={:.1} MPa @ z={:.4} mm | SF_y={:.2}x SF_spall={:.2}x",
                    hz.contact_type.as_str(),
                    hz.material_1,
                    hz.material_2,
                    hz.force_n,
                    hz.force_source,
                    hz.max_pressure_mpa,
                    hz.contact_half_width_mm,
                    hz.max_subsurface_shear_mpa,
                    hz.max_shear_depth_mm,
                    hz.shear_yield_fos,
                    hz.spalling_fos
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
                if let Some(r) = primary_static_result(&exec.outcome) {
                    let fres = evaluate_fatigue(&exec.material, r.max_von_mises, f_spec);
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
                }
            }
            if let Some(ref p) = out_html {
                write_html_for_executed(Path::new(p), &exec)?;
            }
            if let Some(ref p) = out_stl {
                let tri = match &exec.outcome {
                    SimulationOutcome::TopOpt(tp) => volume_mesh_to_trimesh(&tp.optimized_mesh, None),
                    SimulationOutcome::ParamOptimize(po) => {
                        volume_mesh_to_trimesh(&po.optimized_mesh, None)
                    }
                    _ => volume_mesh_to_trimesh(&exec.mesh, None),
                };
                tri.write_binary_stl(Path::new(p))?;
            }
            if let Some(ref p) = out_json {
                let report_json = executed_simulation_to_json(&exec);
                write_bytes_ensuring_dir(Path::new(p), report_json.to_json_pretty().as_bytes())?;
            }
        }
        "diff" => {
            let old_file = args.get(2).ok_or_else(|| {
                voigt::error::VoigtError::inv("Usage: voigt diff <old.vgt> <new.vgt> [--json]")
            })?;
            let new_file = args.get(3).ok_or_else(|| {
                voigt::error::VoigtError::inv("Usage: voigt diff <old.vgt> <new.vgt> [--json]")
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
                    "=== VOIGT DESIGN DIFF: {} -> {} [{}] ===\nVerdict:  {} -> {}\nMaterial: {} -> {}{}\nMesh:     {} elems ({} nodes) -> {} elems ({} nodes)\nMass:     {:.4} -> {:.4} kg ({:+.4} kg, {:+.2}%)",
                    diff.model_old, diff.model_new, diff.status.as_str(),
                    diff.verdict_old.as_str(), diff.verdict_new.as_str(),
                    diff.material_old, diff.material_new,
                    if diff.material_changed { " (CHANGED)" } else { "" },
                    diff.elements_old, diff.nodes_old, diff.elements_new, diff.nodes_new,
                    diff.mass_old_kg, diff.mass_new_kg, diff.mass_delta_kg, diff.mass_delta_pct
                );
                print_diff_opt("Max VM:  ", diff.max_vm_old_mpa, diff.max_vm_new_mpa, diff.max_vm_delta_mpa, " MPa", 2);
                print_diff_opt("Min FoS: ", diff.min_fos_old, diff.min_fos_new, diff.min_fos_delta, "x", 2);
                print_diff_opt("Max Disp:", diff.max_disp_old_mm, diff.max_disp_new_mm, diff.max_disp_delta_mm, " mm", 4);
                print_diff_opt("ZZ Error:", diff.zz_error_old_pct, diff.zz_error_new_pct, diff.zz_error_delta_pct, "%", 2);
                print_diff_opt("Mode 1:  ", diff.first_freq_old_hz, diff.first_freq_new_hz, diff.first_freq_delta_hz, " Hz", 2);
                for r in &diff.reasons {
                    println!("  * {r}");
                }
            }
        }
        "eval" => {
            let file = args
                .get(2)
                .ok_or_else(|| voigt::error::VoigtError::inv("Usage: voigt eval <model.vgt> [--json]"))?;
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
                    audit.model_name.to_ascii_uppercase()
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
                if let Some(ref hz) = audit.hertz_contact {
                    println!(
                        "Hertz Contact ({}): p0={:.1} MPa | tau_max={:.1} MPa @ z={:.4} mm | SF_y={:.2}x | SF_spall={:.2}x",
                        hz.contact_type.as_str(),
                        hz.max_pressure_mpa,
                        hz.max_subsurface_shear_mpa,
                        hz.max_shear_depth_mm,
                        hz.shear_yield_fos,
                        hz.spalling_fos
                    );
                }
                for mr in &audit.material_regions {
                    println!(
                        "  [Material #{} {}] elems={} | vol={:.1} mm^3 | mass={:.4} kg | max_VM={:.2} MPa | FoS={:.2}x",
                        mr.material_index,
                        mr.material_id,
                        mr.element_count,
                        mr.volume_m3 * 1e9,
                        mr.mass_kg,
                        mr.max_von_mises_mpa,
                        mr.min_safety_factor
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
            println!(
                concat!(
                    "Voigt {} — Pure-Rust AI-Native Headless 3D FEA Engine\n",
                    "Usage: voigt <command> [options]\n\n",
                    "Commands:\n",
                    "  run <file.vgt>      Run DSL simulation (--out-png, --out-html, --out-vtu, --out-json, --out-stl)\n",
                    "  eval <file.vgt>     Run deterministic AI structural audit & redesign advisor (--json)\n",
                    "  diff <old.vgt> <new.vgt>  Compare two FEA revisions for CI sign-off (--json)\n",
                    "  inspect <target>    Inspect .vgt/STL/OBJ/STEP(.stp)/bary file or built-in parametric part\n",
                    "  bench [10k|50k|200k|all]  Run 10k/50k/200k DOF scaling & analytical accuracy benchmarks\n",
                    "  materials           List 21 built-in engineering materials (isotropic, orthotropic, hyperelastic, piezo SI)\n",
                    "  mcp                 Start Slim 5-Tool JSON-RPC 2.0 MCP server on stdio\n",
                    "  version             Print Voigt version"
                ),
                voigt::VERSION
            );
        }
        other => {
            eprintln!("Unknown command: {other}. Run `voigt help` for usage.");
            process::exit(2);
        }
    }
    Ok(())
}

#[inline(never)]
fn print_diff_opt(
    label: &str,
    old: Option<f64>,
    new: Option<f64>,
    delta: Option<f64>,
    unit: &str,
    prec: usize,
) {
    if let (Some(o), Some(n), Some(d)) = (old, new, delta) {
        println!("{label} {o:.prec$}{unit} -> {n:.prec$}{unit} ({d:+.prec$}{unit})");
    }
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
