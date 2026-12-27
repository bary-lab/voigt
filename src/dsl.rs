use std::path::Path;

use crate::error::{Result, VoigtError};
use crate::geometry::{NamedHole, ParametricPart, SdfNode, TriMesh, builtin_part};
use crate::material::{Material, lookup_material};
use crate::math::Vec3;
use crate::mesh::{BBox, ElementKind, VolumeMesh};
use crate::mesher::{MesherConfig, mesh_parametric_part, mesh_trimesh};
use crate::modal::{ModalProblem, ModalResult, PointMass, solve_modal};
use crate::plastic::{PlasticConfig, PlasticProblem, PlasticResult, solve_plastic};
use crate::structural::{
    CompressionSupport, NodeConstraint, StaticProblem, StaticResult, StructuralLoad, solve_static,
};
use crate::thermal::{
    ThermalBC, ThermalProblem, ThermalResult, solve_thermal_steady, solve_thermo_elastic,
};
use crate::topopt::{TopOptConfig, TopOptResult, run_topology_optimization};

#[derive(Debug, Clone)]
pub enum GeometrySpec {
    BuiltinPart(String),
    Box { size: Vec3 },
    StlFile(String),
    ObjFile(String),
    BaryScene(String),
}

#[derive(Debug, Clone)]
pub enum SolveSpec {
    Static {
        target_fos: f64,
    },
    Plastic {
        steps: usize,
        hardening: f64,
        target_fos: f64,
    },
    Thermal,
    ThermoElastic {
        ref_temp_c: f64,
        target_fos: f64,
    },
    Modal {
        num_modes: usize,
        excitation_hz: Option<f64>,
    },
    TopOpt {
        volume_fraction: f64,
        max_iters: usize,
    },
}

#[derive(Debug, Clone)]
pub enum DslStatement {
    Fix {
        anchor: String,
        axes: [bool; 3],
    },
    CompressionSupport {
        anchor: String,
        penalty_factor: f64,
    },
    ForceLoad {
        anchor: String,
        force: Vec3,
    },
    PressureLoad {
        anchor: String,
        pressure_pa: f64,
    },
    Gravity(Vec3),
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
    PointMass {
        anchor: String,
        mass_kg: f64,
    },
}

#[derive(Debug, Clone)]
pub struct SimulationSpec {
    pub name: String,
    pub geometry: GeometrySpec,
    pub element_kind: ElementKind,
    pub cell_size_m: f64,
    pub surface_snap: bool,
    pub material_id: String,
    pub orientation_deg: [f64; 3],
    pub statements: Vec<DslStatement>,
    pub solve: SolveSpec,
}

/// Unified output of running a DSL simulation specification.
#[derive(Debug, Clone)]
pub enum SimulationOutcome {
    Static(StaticResult),
    Plastic(Box<PlasticResult>),
    Thermal(ThermalResult),
    ThermoElastic(ThermalResult, StaticResult),
    Modal(ModalResult),
    TopOpt(Box<TopOptResult>),
}

pub struct ExecutedSimulation {
    pub spec: SimulationSpec,
    pub material: Material,
    pub mesh: VolumeMesh,
    pub holes: Vec<NamedHole>,
    pub outcome: SimulationOutcome,
}

/// Parse a compact Voigt `.vgt` simulation DSL script.
pub fn parse_dsl(input: &str) -> Result<SimulationSpec> {
    let mut name = "voigt_model".to_string();
    let mut geometry: Option<GeometrySpec> = None;
    let mut element_kind = ElementKind::Hex8;
    let mut cell_size_m = 0.0;
    let mut surface_snap = true;
    let mut material_id = "Al6061_T6".to_string();
    let mut orientation_deg = [0.0; 3];
    let mut statements = Vec::new();
    let mut solve = SolveSpec::Static { target_fos: 2.0 };

    for (line_no, raw_line) in input.lines().enumerate() {
        // Strip // or # comments (outside quotes)
        let line = strip_comment(raw_line).trim();
        if line.is_empty() || line == "{" || line == "}" {
            continue;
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
                    } else {
                        material_id = unquote(val).unwrap_or_else(|| val.to_string());
                    }
                }
                "orientation" => {
                    let v = parse_vec3_expr(val, line_no + 1)?;
                    orientation_deg = v.to_array();
                }
                "gravity" => {
                    let v = parse_vec3_expr(val, line_no + 1)?;
                    statements.push(DslStatement::Gravity(v));
                }
                "solve" => {
                    solve = parse_solve_expr(val, line_no + 1)?;
                }
                _ => {
                    return Err(VoigtError::Parse(format!(
                        "Line {}: unknown directive '{key}'",
                        line_no + 1
                    )));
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
                            let pen = args
                                .get("penalty")
                                .map(|s| parse_value_with_unit(s, line_no + 1))
                                .transpose()?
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
                "support" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let mode = args
                        .get("mode")
                        .map(|s| unquote(s).unwrap_or_else(|| s.clone()).to_ascii_lowercase())
                        .unwrap_or_else(|| "compression_only".into());
                    match mode.as_str() {
                        "compression_only" | "unilateral" | "contact" => {
                            let pen = args
                                .get("penalty")
                                .map(|s| parse_value_with_unit(s, line_no + 1))
                                .transpose()?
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
                            return Err(VoigtError::Parse(format!(
                                "Line {}: unknown support mode '{other}' (expected compression_only or fixed)",
                                line_no + 1
                            )));
                        }
                    }
                }
                "load" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    if let Some(f_expr) = args.get("force") {
                        let force = parse_vec3_expr(f_expr, line_no + 1)?;
                        statements.push(DslStatement::ForceLoad { anchor, force });
                    } else if let Some(p_expr) = args.get("pressure") {
                        let p = parse_value_with_unit(p_expr, line_no + 1)?;
                        statements.push(DslStatement::PressureLoad {
                            anchor,
                            pressure_pa: p,
                        });
                    } else {
                        return Err(VoigtError::Parse(format!(
                            "Line {}: load() requires force=[...] or pressure=...",
                            line_no + 1
                        )));
                    }
                }
                "pressure" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let p_str = args.get("value").or_else(|| args.get("pressure")).ok_or_else(
                        || VoigtError::Parse(format!("Line {}: pressure() missing value", line_no + 1)),
                    )?;
                    let p = parse_value_with_unit(p_str, line_no + 1)?;
                    statements.push(DslStatement::PressureLoad {
                        anchor,
                        pressure_pa: p,
                    });
                }
                "temp" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let t_str = args.get("value").or_else(|| args.get("temp")).ok_or_else(|| {
                        VoigtError::Parse(format!("Line {}: temp() missing value", line_no + 1))
                    })?;
                    let t = parse_value_with_unit(t_str, line_no + 1)?;
                    statements.push(DslStatement::FixedTemp { anchor, temp_c: t });
                }
                "heat_power" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let p_str = args.get("power").or_else(|| args.get("value")).ok_or_else(|| {
                        VoigtError::Parse(format!("Line {}: heat_power() missing power", line_no + 1))
                    })?;
                    let power_w = parse_value_with_unit(p_str, line_no + 1)?;
                    statements.push(DslStatement::HeatPower { anchor, power_w });
                }
                "heat_flux" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let f_str = args.get("flux").or_else(|| args.get("value")).ok_or_else(|| {
                        VoigtError::Parse(format!("Line {}: heat_flux() missing flux", line_no + 1))
                    })?;
                    let flux_w_m2 = parse_value_with_unit(f_str, line_no + 1)?;
                    statements.push(DslStatement::HeatFlux { anchor, flux_w_m2 });
                }
                "convection" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let h_str = args.get("h").ok_or_else(|| {
                        VoigtError::Parse(format!("Line {}: convection() missing h", line_no + 1))
                    })?;
                    let amb_str = args.get("ambient").ok_or_else(|| {
                        VoigtError::Parse(format!("Line {}: convection() missing ambient", line_no + 1))
                    })?;
                    let h_w_m2k = parse_value_with_unit(h_str, line_no + 1)?;
                    let ambient_c = parse_value_with_unit(amb_str, line_no + 1)?;
                    statements.push(DslStatement::Convection {
                        anchor,
                        h_w_m2k,
                        ambient_c,
                    });
                }
                "point_mass" => {
                    let anchor = get_anchor(&args, line_no + 1)?;
                    let m_str = args.get("mass").or_else(|| args.get("value")).ok_or_else(|| {
                        VoigtError::Parse(format!("Line {}: point_mass() missing mass", line_no + 1))
                    })?;
                    let mass_kg = parse_value_with_unit(m_str, line_no + 1)?;
                    statements.push(DslStatement::PointMass { anchor, mass_kg });
                }
                other => {
                    return Err(VoigtError::Parse(format!(
                        "Line {}: unknown DSL statement '{other}'",
                        line_no + 1
                    )));
                }
            }
            continue;
        }

        return Err(VoigtError::Parse(format!(
            "Line {}: could not parse '{line}'",
            line_no + 1
        )));
    }

    let geometry = geometry.ok_or_else(|| {
        VoigtError::Parse("DSL model is missing required 'geometry:' directive".into())
    })?;

    Ok(SimulationSpec {
        name,
        geometry,
        element_kind,
        cell_size_m,
        surface_snap,
        material_id,
        orientation_deg,
        statements,
        solve,
    })
}

/// Execute a parsed DSL `SimulationSpec` end-to-end: build/load geometry -> mesh -> resolve semantic anchors -> solve!
pub fn execute_spec(spec: SimulationSpec, base_dir: Option<&Path>) -> Result<ExecutedSimulation> {
    let material = lookup_material(&spec.material_id)?.with_orientation_deg(spec.orientation_deg);
    let mesh_cfg = MesherConfig {
        element_kind: spec.element_kind,
        cell_size: spec.cell_size_m,
        surface_snap: spec.surface_snap,
        smooth_iters: if spec.surface_snap { 6 } else { 0 },
        ..Default::default()
    };

    let (mesh, holes) = match &spec.geometry {
        GeometrySpec::BuiltinPart(name) => {
            let part = builtin_part(name)?;
            let m = mesh_parametric_part(&part, &mesh_cfg)?;
            (m, part.holes)
        }
        GeometrySpec::Box { size } => {
            let part = ParametricPart {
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
            };
            let mut box_cfg = mesh_cfg.clone();
            box_cfg.surface_snap = false;
            box_cfg.smooth_iters = 0;
            let m = mesh_parametric_part(&part, &box_cfg)?;
            (m, Vec::new())
        }
        GeometrySpec::StlFile(path_str) => {
            let p = resolve_path(path_str, base_dir);
            let tri = TriMesh::from_stl_file(&p)?;
            let m = mesh_trimesh(&tri, &mesh_cfg)?;
            (m, Vec::new())
        }
        GeometrySpec::ObjFile(path_str) => {
            let p = resolve_path(path_str, base_dir);
            let tri = TriMesh::from_obj_file(&p)?;
            let m = mesh_trimesh(&tri, &mesh_cfg)?;
            (m, Vec::new())
        }
        GeometrySpec::BaryScene(path_str) => {
            let p = resolve_path(path_str, base_dir);
            let txt = std::fs::read_to_string(&p)?;
            let tri = TriMesh::from_bary_scene_json(&txt)?;
            let m = mesh_trimesh(&tri, &mesh_cfg)?;
            (m, Vec::new())
        }
    };

    // Resolve structural constraints, unilateral supports, loads, thermal BCs, and point masses
    let mut constraints = Vec::new();
    let mut compression_supports = Vec::new();
    let mut struct_loads = Vec::new();
    let mut thermal_bcs = Vec::new();
    let mut point_masses = Vec::new();

    for stmt in &spec.statements {
        match stmt {
            DslStatement::Fix { anchor, axes } => {
                let nodes = resolve_anchor_nodes(&mesh, &holes, anchor)?;
                for n in nodes {
                    constraints.push(NodeConstraint {
                        node: n,
                        mask: *axes,
                        values: [0.0, 0.0, 0.0],
                    });
                }
            }
            DslStatement::CompressionSupport {
                anchor,
                penalty_factor,
            } => {
                let faces = resolve_anchor_faces(&mesh, &holes, anchor)?;
                compression_supports.push(CompressionSupport {
                    face_indices: faces,
                    penalty_factor: *penalty_factor,
                });
            }
            DslStatement::ForceLoad { anchor, force } => {
                let faces = resolve_anchor_faces(&mesh, &holes, anchor)?;
                if !faces.is_empty() {
                    struct_loads.push(StructuralLoad::TotalFaceForce {
                        face_indices: faces,
                        total_force: *force,
                    });
                } else {
                    let nodes = resolve_anchor_nodes(&mesh, &holes, anchor)?;
                    let per = *force * (1.0 / nodes.len().max(1) as f64);
                    for node in nodes {
                        struct_loads.push(StructuralLoad::PointForce { node, force: per });
                    }
                }
            }
            DslStatement::PressureLoad {
                anchor,
                pressure_pa,
            } => {
                let faces = resolve_anchor_faces(&mesh, &holes, anchor)?;
                struct_loads.push(StructuralLoad::SurfacePressure {
                    face_indices: faces,
                    pressure: *pressure_pa,
                });
            }
            DslStatement::Gravity(g) => {
                struct_loads.push(StructuralLoad::Gravity(*g));
            }
            DslStatement::FixedTemp { anchor, temp_c } => {
                let nodes = resolve_anchor_nodes(&mesh, &holes, anchor)?;
                thermal_bcs.push(ThermalBC::FixedTemp {
                    nodes,
                    temp_c: *temp_c,
                });
            }
            DslStatement::HeatPower { anchor, power_w } => {
                let faces = resolve_anchor_faces(&mesh, &holes, anchor)?;
                thermal_bcs.push(ThermalBC::TotalPower {
                    face_indices: faces,
                    power_w: *power_w,
                });
            }
            DslStatement::HeatFlux { anchor, flux_w_m2 } => {
                let faces = resolve_anchor_faces(&mesh, &holes, anchor)?;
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
                let faces = resolve_anchor_faces(&mesh, &holes, anchor)?;
                thermal_bcs.push(ThermalBC::Convection {
                    face_indices: faces,
                    h_w_m2k: *h_w_m2k,
                    ambient_c: *ambient_c,
                });
            }
            DslStatement::PointMass { anchor, mass_kg } => {
                let nodes = resolve_anchor_nodes(&mesh, &holes, anchor)?;
                let per = *mass_kg / nodes.len().max(1) as f64;
                for node in nodes {
                    point_masses.push(PointMass { node, mass_kg: per });
                }
            }
        }
    }

    let outcome = match &spec.solve {
        SolveSpec::Static { .. } => {
            let mut prob = StaticProblem::new(material.clone());
            prob.constraints = constraints;
            prob.compression_supports = compression_supports;
            prob.loads = struct_loads;
            SimulationOutcome::Static(solve_static(&mesh, &prob)?)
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
            prob.loads = struct_loads;
            SimulationOutcome::Plastic(Box::new(solve_plastic(&mesh, &prob)?))
        }
        SolveSpec::Thermal => {
            let mut prob = ThermalProblem::new(material.clone());
            prob.bcs = thermal_bcs;
            SimulationOutcome::Thermal(solve_thermal_steady(&mesh, &prob)?)
        }
        SolveSpec::ThermoElastic { ref_temp_c, .. } => {
            let mut th_prob = ThermalProblem::new(material.clone());
            th_prob.bcs = thermal_bcs;
            let mut st_prob = StaticProblem::new(material.clone());
            st_prob.constraints = constraints;
            st_prob.loads = struct_loads;
            let (th, st) = solve_thermo_elastic(&mesh, &th_prob, st_prob, *ref_temp_c)?;
            SimulationOutcome::ThermoElastic(th, st)
        }
        SolveSpec::Modal { num_modes, .. } => {
            let mut prob = ModalProblem::new(material.clone(), *num_modes);
            prob.constraints = constraints;
            prob.point_masses = point_masses;
            SimulationOutcome::Modal(solve_modal(&mesh, &prob)?)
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
                &mesh,
                &material,
                &constraints,
                &struct_loads,
                &cfg,
            )?))
        }
    };

    Ok(ExecutedSimulation {
        spec,
        material,
        mesh,
        holes,
        outcome,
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

fn parse_named_args(
    args_str: &str,
    line_no: usize,
) -> Result<std::collections::HashMap<String, String>> {
    let mut map = std::collections::HashMap::new();
    for part in split_top_level_commas(args_str) {
        if let Some((k, v)) = part.split_once('=') {
            map.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        } else {
            return Err(VoigtError::Parse(format!(
                "Line {line_no}: expected key=value argument, got '{part}'"
            )));
        }
    }
    Ok(map)
}

fn get_anchor(args: &std::collections::HashMap<String, String>, line_no: usize) -> Result<String> {
    let raw = args
        .get("face")
        .or_else(|| args.get("hole"))
        .or_else(|| args.get("region"))
        .ok_or_else(|| {
            VoigtError::Parse(format!(
                "Line {line_no}: expected face=\"...\" or hole=\"...\" anchor"
            ))
        })?;
    Ok(unquote(raw).unwrap_or_else(|| raw.clone()))
}

fn parse_geometry_expr(val: &str, line_no: usize) -> Result<GeometrySpec> {
    let (fname, args) = split_call(val).ok_or_else(|| {
        VoigtError::Parse(format!(
            "Line {line_no}: geometry must be part(\"...\"), stl(\"...\"), obj(\"...\"), bary(\"...\"), or box(x,y,z)"
        ))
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
        "bary" => Ok(GeometrySpec::BaryScene(
            unquote(args).unwrap_or_else(|| args.trim().to_string()),
        )),
        "box" => {
            let parts = split_top_level_commas(args);
            if parts.len() != 3 {
                return Err(VoigtError::Parse(format!(
                    "Line {line_no}: box(lx, ly, lz) requires 3 dimensions"
                )));
            }
            let x = parse_value_with_unit(parts[0], line_no)?;
            let y = parse_value_with_unit(parts[1], line_no)?;
            let z = parse_value_with_unit(parts[2], line_no)?;
            Ok(GeometrySpec::Box {
                size: Vec3::new(x, y, z),
            })
        }
        other => Err(VoigtError::Parse(format!(
            "Line {line_no}: unknown geometry source '{other}'"
        ))),
    }
}

fn parse_mesh_expr(val: &str, line_no: usize) -> Result<(ElementKind, f64, bool)> {
    let (fname, args) = split_call(val).ok_or_else(|| {
        VoigtError::Parse(format!(
            "Line {line_no}: mesh must be hex8(size=...), tet4(size=...), or tet10(size=...)"
        ))
    })?;
    let kind = match fname.to_ascii_lowercase().as_str() {
        "hex8" | "c3d8" | "c3d8i" => ElementKind::Hex8,
        "tet4" | "c3d4" => ElementKind::Tet4,
        "tet10" | "c3d10" => ElementKind::Tet10,
        other => {
            return Err(VoigtError::Parse(format!(
                "Line {line_no}: unknown mesh element kind '{other}'"
            )));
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

fn parse_solve_expr(val: &str, line_no: usize) -> Result<SolveSpec> {
    if let Some((fname, args)) = split_call(val) {
        let map = if args.trim().is_empty() {
            std::collections::HashMap::new()
        } else {
            parse_named_args(args, line_no)?
        };
        match fname.to_ascii_lowercase().as_str() {
            "static" => {
                let fos = map
                    .get("safety_factor")
                    .or_else(|| map.get("fos"))
                    .map(|s| parse_value_with_unit(s, line_no))
                    .transpose()?
                    .unwrap_or(2.0);
                Ok(SolveSpec::Static { target_fos: fos })
            }
            "plastic" | "elastoplastic" | "elasto_plastic" | "j2" => {
                let steps = map
                    .get("steps")
                    .map(|s| parse_value_with_unit(s, line_no))
                    .transpose()?
                    .unwrap_or(10.0) as usize;
                let hardening = map
                    .get("hardening")
                    .or_else(|| map.get("h"))
                    .map(|s| parse_value_with_unit(s, line_no))
                    .transpose()?
                    .unwrap_or(0.05);
                let fos = map
                    .get("safety_factor")
                    .or_else(|| map.get("fos"))
                    .map(|s| parse_value_with_unit(s, line_no))
                    .transpose()?
                    .unwrap_or(1.5);
                Ok(SolveSpec::Plastic {
                    steps: steps.max(1),
                    hardening,
                    target_fos: fos,
                })
            }
            "thermal" => Ok(SolveSpec::Thermal),
            "thermo_elastic" | "coupled" => {
                let ref_t = map
                    .get("ref_temp")
                    .map(|s| parse_value_with_unit(s, line_no))
                    .transpose()?
                    .unwrap_or(25.0);
                let fos = map
                    .get("safety_factor")
                    .map(|s| parse_value_with_unit(s, line_no))
                    .transpose()?
                    .unwrap_or(2.0);
                Ok(SolveSpec::ThermoElastic {
                    ref_temp_c: ref_t,
                    target_fos: fos,
                })
            }
            "modal" => {
                let modes = map
                    .get("modes")
                    .map(|s| parse_value_with_unit(s, line_no))
                    .transpose()?
                    .unwrap_or(4.0) as usize;
                let ex = map
                    .get("excitation_hz")
                    .or_else(|| map.get("rpm"))
                    .map(|s| {
                        let v = parse_value_with_unit(s, line_no)?;
                        Ok::<f64, VoigtError>(if map.contains_key("rpm") { v / 60.0 } else { v })
                    })
                    .transpose()?;
                Ok(SolveSpec::Modal {
                    num_modes: modes.max(1),
                    excitation_hz: ex,
                })
            }
            "topopt" | "simp" => {
                let vf = map
                    .get("volume")
                    .or_else(|| map.get("volume_fraction"))
                    .map(|s| parse_value_with_unit(s, line_no))
                    .transpose()?
                    .unwrap_or(0.55);
                let iters = map
                    .get("iters")
                    .or_else(|| map.get("max_iters"))
                    .map(|s| parse_value_with_unit(s, line_no))
                    .transpose()?
                    .unwrap_or(26.0) as usize;
                Ok(SolveSpec::TopOpt {
                    volume_fraction: vf,
                    max_iters: iters,
                })
            }
            other => Err(VoigtError::Parse(format!(
                "Line {line_no}: unknown solve mode '{other}'"
            ))),
        }
    } else {
        match val.to_ascii_lowercase().as_str() {
            "static" => Ok(SolveSpec::Static { target_fos: 2.0 }),
            "plastic" | "elastoplastic" | "j2" => Ok(SolveSpec::Plastic {
                steps: 10,
                hardening: 0.05,
                target_fos: 1.5,
            }),
            "thermal" => Ok(SolveSpec::Thermal),
            "modal" => Ok(SolveSpec::Modal {
                num_modes: 4,
                excitation_hz: None,
            }),
            other => Err(VoigtError::Parse(format!(
                "Line {line_no}: invalid solve directive '{other}'"
            ))),
        }
    }
}

fn parse_vec3_expr(s: &str, line_no: usize) -> Result<Vec3> {
    let t = s.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| {
            VoigtError::Parse(format!("Line {line_no}: expected [x, y, z] vector, got '{s}'"))
        })?;
    let parts = split_top_level_commas(inner);
    if parts.len() != 3 {
        return Err(VoigtError::Parse(format!(
            "Line {line_no}: vector must have 3 components, got {}",
            parts.len()
        )));
    }
    Ok(Vec3::new(
        parse_value_with_unit(parts[0], line_no)?,
        parse_value_with_unit(parts[1], line_no)?,
        parse_value_with_unit(parts[2], line_no)?,
    ))
}

/// Parse a numeric literal with optional SI engineering unit suffix (mm, cm, m, N, kN, Pa, MPa, GPa, W, C, K, kg, g, Hz, W/m2, W/m2K).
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
    let num: f64 = s[..num_end].parse().map_err(|_| {
        VoigtError::Parse(format!("Line {line_no}: invalid number in '{raw}'"))
    })?;
    let unit = s[num_end..].trim();
    let mult = match unit {
        "" | "m" | "N" | "Pa" | "W" | "C" | "degC" | "K" | "kg" | "Hz" | "W/m2" | "W/m2K"
        | "deg" => 1.0,
        "mm" | "mN" | "g" => 1e-3,
        "cm" => 1e-2,
        "kN" | "kPa" | "kW" => 1e3,
        "MPa" => 1e6,
        "GPa" => 1e9,
        other => {
            return Err(VoigtError::Parse(format!(
                "Line {line_no}: unknown unit suffix '{other}' in '{raw}'"
            )));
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
