use std::collections::HashMap;
use std::f64::consts::TAU;
use std::fs;
use std::path::Path;

use crate::error::{Result, VoigtError};
use crate::geometry::{NamedHole, TriMesh};
use crate::math::Vec3;

const CIRCLE_SEGMENTS: usize = 32;

/// Result of importing an ISO 10303-21 STEP AP242 B-Rep CAD model.
#[derive(Debug, Clone)]
pub struct StepImportResult {
    pub trimesh: TriMesh,
    pub holes: Vec<NamedHole>,
    pub named_faces: Vec<String>,
    pub unit_scale_to_m: f64,
    pub num_step_faces: usize,
}

#[derive(Debug, Clone)]
struct StepEntity {
    kind: String,
    args: String,
}

#[derive(Debug, Clone, Copy)]
struct Axis3D {
    origin: Vec3,
    x_dir: Vec3,
    y_dir: Vec3,
    z_dir: Vec3,
}

/// Import an ISO 10303-21 STEP AP242 file from disk into a watertight `TriMesh` + detected holes.
pub fn import_step_file(path: &Path) -> Result<StepImportResult> {
    let text = fs::read_to_string(path)?;
    import_step_str(&text)
}

/// Parse an ISO 10303-21 STEP AP242 ASCII string and tessellate planar & cylindrical B-Rep faces.
pub fn import_step_str(input: &str) -> Result<StepImportResult> {
    let stripped = strip_block_comments(input);
    let data_slice = extract_data_section(&stripped);
    let entities = parse_step_entities(data_slice)?;
    if entities.is_empty() {
        return Err(VoigtError::Geometry(
            "STEP file contains zero recognizable ISO-10303-21 entities".into(),
        ));
    }

    let unit_scale = detect_step_unit_scale(&entities);

    // Collect ADVANCED_FACE ids sorted deterministically
    let mut face_ids: Vec<u64> = entities
        .iter()
        .filter(|(_, e)| e.kind == "ADVANCED_FACE")
        .map(|(&id, _)| id)
        .collect();
    face_ids.sort_unstable();
    if face_ids.is_empty() {
        return Err(VoigtError::Geometry(
            "STEP file contains zero ADVANCED_FACE entities".into(),
        ));
    }

    let mut raw_tris: Vec<[Vec3; 3]> = Vec::new();
    let mut holes: Vec<NamedHole> = Vec::new();
    let mut named_faces: Vec<String> = Vec::new();
    let mut hole_counter = 0usize;

    for fid in &face_ids {
        let ent = match entities.get(fid) {
            Some(e) => e,
            None => continue,
        };
        let args = split_step_args(&ent.args);
        if args.len() < 4 {
            continue;
        }
        let face_name = unquote_step(args[0]);
        if !face_name.is_empty() && !named_faces.contains(&face_name) {
            named_faces.push(face_name.clone());
        }
        let bound_ids = parse_ref_list(args[1]);
        let surf_id = match parse_ref(args[2]) {
            Some(id) => id,
            None => continue,
        };
        let same_sense = parse_step_bool(args[3]).unwrap_or(true);
        let surf = match entities.get(&surf_id) {
            Some(s) => s,
            None => continue,
        };

        match surf.kind.as_str() {
            "PLANE" => {
                tessellate_planar_face(
                    &entities,
                    unit_scale,
                    &bound_ids,
                    surf,
                    same_sense,
                    &mut raw_tris,
                )?;
            }
            "CYLINDRICAL_SURFACE" => {
                if let Some(hole) = tessellate_cylindrical_face(
                    &entities,
                    unit_scale,
                    &bound_ids,
                    surf,
                    same_sense,
                    &face_name,
                    &mut hole_counter,
                    &mut raw_tris,
                )? {
                    holes.push(hole);
                }
            }
            _ => {}
        }
    }

    if raw_tris.is_empty() {
        return Err(VoigtError::Geometry(
            "STEP tessellator produced zero triangles (supported surfaces: PLANE, CYLINDRICAL_SURFACE)".into(),
        ));
    }

    // Weld coincident vertices within tight relative tolerance for watertight manifold stitching
    let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for tri in &raw_tris {
        for &p in tri {
            bmin = bmin.min_comp(p);
            bmax = bmax.max_comp(p);
        }
    }
    let tol = ((bmax - bmin).norm() * 1e-5).max(1e-8);
    let mut trimesh = TriMesh::from_unindexed_triangles(&raw_tris, tol);
    let audit = trimesh.audit();
    if audit.signed_volume < 0.0 {
        for tri in &mut trimesh.triangles {
            tri.swap(1, 2);
        }
    }

    Ok(StepImportResult {
        trimesh,
        holes,
        named_faces,
        unit_scale_to_m: unit_scale,
        num_step_faces: face_ids.len(),
    })
}

fn strip_block_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            in_str = !in_str;
            out.push('\'');
            i += 1;
            continue;
        }
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn extract_data_section(s: &str) -> &str {
    let start = s
        .find("DATA;")
        .map(|i| i + 5)
        .unwrap_or(0);
    let tail = &s[start..];
    if let Some(end) = tail.find("ENDSEC;") {
        &tail[..end]
    } else {
        tail
    }
}

fn parse_step_entities(data: &str) -> Result<HashMap<u64, StepEntity>> {
    let mut map = HashMap::new();
    let mut cur = String::new();
    let mut in_str = false;

    for ch in data.chars() {
        if ch == '\'' {
            in_str = !in_str;
            cur.push(ch);
            continue;
        }
        if !in_str && ch == ';' {
            let stmt = cur.trim();
            if let Some(rest) = stmt.strip_prefix('#') {
                if let Some((id_str, rhs)) = rest.split_once('=') {
                    if let Ok(id) = id_str.trim().parse::<u64>() {
                        let rhs = rhs.trim();
                        if rhs.starts_with('(') && rhs.ends_with(')') {
                            // Complex STEP instance e.g. (LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))
                            map.insert(
                                id,
                                StepEntity {
                                    kind: "COMPLEX".into(),
                                    args: rhs[1..rhs.len() - 1].to_string(),
                                },
                            );
                        } else if let Some(open) = rhs.find('(') {
                            if rhs.ends_with(')') {
                                let kind = rhs[..open].trim().to_ascii_uppercase();
                                let args = rhs[open + 1..rhs.len() - 1].trim().to_string();
                                map.insert(id, StepEntity { kind, args });
                            }
                        }
                    }
                }
            }
            cur.clear();
        } else if in_str || (ch != '\r' && ch != '\n') {
            cur.push(ch);
        }
    }
    Ok(map)
}

fn detect_step_unit_scale(entities: &HashMap<u64, StepEntity>) -> f64 {
    let mut saw_meter_si = false;
    for ent in entities.values() {
        let up = format!("{}({})", ent.kind, ent.args).to_ascii_uppercase();
        if up.contains("SI_UNIT") && up.contains(".METRE.") {
            if up.contains(".MILLI.") {
                return 1e-3;
            }
            if up.contains(".CENTI.") {
                return 1e-2;
            }
            if up.contains(".MICRO.") {
                return 1e-6;
            }
            saw_meter_si = true;
        }
        if up.contains("CONVERSION_BASED_UNIT") && up.contains("'INCH'") {
            return 0.0254;
        }
    }
    if saw_meter_si { 1.0 } else { 1e-3 }
}

fn split_step_args(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '\'' => in_str = !in_str,
            '(' if !in_str => depth += 1,
            ')' if !in_str => depth = depth.saturating_sub(1),
            ',' if !in_str && depth == 0 => {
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

fn unquote_step(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        t[1..t.len() - 1].replace("''", "'").trim().to_string()
    } else {
        String::new()
    }
}

fn parse_ref(s: &str) -> Option<u64> {
    s.trim().strip_prefix('#')?.trim().parse::<u64>().ok()
}

fn parse_ref_list(s: &str) -> Vec<u64> {
    let t = s.trim();
    let inner = t
        .strip_prefix('(')
        .and_then(|r| r.strip_suffix(')'))
        .unwrap_or(t);
    split_step_args(inner).into_iter().filter_map(parse_ref).collect()
}

fn parse_step_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_uppercase().as_str() {
        ".T." => Some(true),
        ".F." => Some(false),
        _ => None,
    }
}

fn parse_vec3_tuple(s: &str) -> Option<Vec3> {
    let t = s.trim();
    let inner = t.strip_prefix('(')?.strip_suffix(')')?;
    let parts = split_step_args(inner);
    if parts.len() != 3 {
        return None;
    }
    let x = parts[0].trim().parse::<f64>().ok()?;
    let y = parts[1].trim().parse::<f64>().ok()?;
    let z = parts[2].trim().parse::<f64>().ok()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some(Vec3::new(x, y, z))
    } else {
        None
    }
}

fn eval_cartesian_point(entities: &HashMap<u64, StepEntity>, id: u64, scale: f64) -> Option<Vec3> {
    let ent = entities.get(&id)?;
    if ent.kind != "CARTESIAN_POINT" {
        return None;
    }
    let args = split_step_args(&ent.args);
    let p = parse_vec3_tuple(args.get(1)?)?;
    Some(p * scale)
}

fn eval_direction(entities: &HashMap<u64, StepEntity>, id: u64) -> Option<Vec3> {
    let ent = entities.get(&id)?;
    if ent.kind != "DIRECTION" {
        return None;
    }
    let args = split_step_args(&ent.args);
    let d = parse_vec3_tuple(args.get(1)?)?.normalized();
    if d.norm() > 0.5 { Some(d) } else { None }
}

fn eval_axis2_placement_3d(
    entities: &HashMap<u64, StepEntity>,
    id: u64,
    scale: f64,
) -> Option<Axis3D> {
    let ent = entities.get(&id)?;
    if ent.kind != "AXIS2_PLACEMENT_3D" {
        return None;
    }
    let args = split_step_args(&ent.args);
    let origin = eval_cartesian_point(entities, parse_ref(args.get(1)?)?, scale)?;
    let z_dir = args
        .get(2)
        .and_then(|s| parse_ref(s))
        .and_then(|did| eval_direction(entities, did))
        .unwrap_or(Vec3::new(0.0, 0.0, 1.0));
    let ref_x = args
        .get(3)
        .and_then(|s| parse_ref(s))
        .and_then(|did| eval_direction(entities, did));
    let x_raw = match ref_x {
        Some(rx) => rx - z_dir * rx.dot(z_dir),
        None => {
            let trial = if z_dir.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            trial - z_dir * trial.dot(z_dir)
        }
    };
    let x_dir = x_raw.normalized();
    let y_dir = z_dir.cross(x_dir).normalized();
    Some(Axis3D {
        origin,
        x_dir,
        y_dir,
        z_dir,
    })
}

fn eval_vertex_point(entities: &HashMap<u64, StepEntity>, id: u64, scale: f64) -> Option<Vec3> {
    let ent = entities.get(&id)?;
    if ent.kind != "VERTEX_POINT" {
        return None;
    }
    let args = split_step_args(&ent.args);
    eval_cartesian_point(entities, parse_ref(args.get(1)?)?, scale)
}

struct SampledEdge {
    points: Vec<Vec3>,
    circle_seam_pt: Option<Vec3>,
    is_full_circle: bool,
}

fn sample_oriented_edge(
    entities: &HashMap<u64, StepEntity>,
    oe_id: u64,
    scale: f64,
) -> Option<SampledEdge> {
    let oe = entities.get(&oe_id)?;
    if oe.kind != "ORIENTED_EDGE" {
        return None;
    }
    let oe_args = split_step_args(&oe.args);
    let ec_id = parse_ref(oe_args.get(3)?)?;
    let oe_orient = parse_step_bool(oe_args.get(4)?).unwrap_or(true);

    let ec = entities.get(&ec_id)?;
    if ec.kind != "EDGE_CURVE" {
        return None;
    }
    let ec_args = split_step_args(&ec.args);
    let v_start_id = parse_ref(ec_args.get(1)?)?;
    let v_end_id = parse_ref(ec_args.get(2)?)?;
    let geom_id = parse_ref(ec_args.get(3)?)?;
    let ec_same_sense = parse_step_bool(ec_args.get(4)?).unwrap_or(true);

    let p_start = eval_vertex_point(entities, v_start_id, scale)?;
    let p_end = eval_vertex_point(entities, v_end_id, scale)?;
    let geom = entities.get(&geom_id)?;

    let mut pts = Vec::new();
    let mut circle_seam_pt = None;
    let mut is_full_circle = false;

    if geom.kind == "CIRCLE" {
        let c_args = split_step_args(&geom.args);
        let ax = eval_axis2_placement_3d(entities, parse_ref(c_args.get(1)?)?, scale)?;
        let r = c_args.get(2)?.trim().parse::<f64>().ok()? * scale;
        let d0 = p_start - ax.origin;
        let d1 = p_end - ax.origin;
        let th0 = d0.dot(ax.y_dir).atan2(d0.dot(ax.x_dir));
        let th1 = d1.dot(ax.y_dir).atan2(d1.dot(ax.x_dir));

        if v_start_id == v_end_id || (p_start - p_end).norm() <= r * 1e-5 {
            is_full_circle = true;
            circle_seam_pt = Some(p_start);
            let dir = if ec_same_sense { 1.0 } else { -1.0 };
            for k in 0..=CIRCLE_SEGMENTS {
                let th = th0 + dir * TAU * (k as f64 / CIRCLE_SEGMENTS as f64);
                let (s, c) = th.sin_cos();
                pts.push(ax.origin + ax.x_dir * (r * c) + ax.y_dir * (r * s));
            }
        } else {
            let mut dth = if ec_same_sense { th1 - th0 } else { th0 - th1 };
            while dth <= 1e-9 {
                dth += TAU;
            }
            let n_seg = ((dth / TAU) * CIRCLE_SEGMENTS as f64).ceil().max(4.0) as usize;
            let dir = if ec_same_sense { 1.0 } else { -1.0 };
            for k in 0..=n_seg {
                let th = th0 + dir * dth * (k as f64 / n_seg as f64);
                let (s, c) = th.sin_cos();
                pts.push(ax.origin + ax.x_dir * (r * c) + ax.y_dir * (r * s));
            }
        }
    } else {
        pts.push(p_start);
        pts.push(p_end);
    }

    if !oe_orient {
        pts.reverse();
    }
    Some(SampledEdge {
        points: pts,
        circle_seam_pt,
        is_full_circle,
    })
}

struct FaceLoopData {
    is_outer_hint: bool,
    points: Vec<Vec3>,
    circle_seam_pt: Option<Vec3>,
    has_full_circle: bool,
}

fn extract_face_loops(
    entities: &HashMap<u64, StepEntity>,
    bound_ids: &[u64],
    scale: f64,
) -> Vec<FaceLoopData> {
    let mut loops = Vec::new();
    for &bid in bound_ids {
        let Some(b) = entities.get(&bid) else {
            continue;
        };
        let is_outer_hint = b.kind == "FACE_OUTER_BOUND";
        if !is_outer_hint && b.kind != "FACE_BOUND" {
            continue;
        }
        let b_args = split_step_args(&b.args);
        let Some(loop_id) = b_args.get(1).and_then(|s| parse_ref(s)) else {
            continue;
        };
        let bound_orient = b_args
            .get(2)
            .and_then(|s| parse_step_bool(s))
            .unwrap_or(true);
        let Some(eloop) = entities.get(&loop_id) else {
            continue;
        };
        if eloop.kind != "EDGE_LOOP" {
            continue;
        }
        let el_args = split_step_args(&eloop.args);
        let oe_ids = el_args.get(1).map(|s| parse_ref_list(s)).unwrap_or_default();

        let mut pts = Vec::new();
        let mut seam = None;
        let mut full_circle = false;
        for oe_id in oe_ids {
            if let Some(edge) = sample_oriented_edge(entities, oe_id, scale) {
                if edge.is_full_circle {
                    full_circle = true;
                }
                if seam.is_none() {
                    seam = edge.circle_seam_pt;
                }
                for p in edge.points {
                    let dup = pts
                        .last()
                        .map(|&prev: &Vec3| (prev - p).norm() < 1e-9)
                        .unwrap_or(false);
                    if !dup {
                        pts.push(p);
                    }
                }
            }
        }
        if pts.len() >= 2 && (pts[0] - pts[pts.len() - 1]).norm() < 1e-9 {
            pts.pop();
        }
        if !bound_orient {
            pts.reverse();
        }
        if pts.len() >= 3 {
            loops.push(FaceLoopData {
                is_outer_hint,
                points: pts,
                circle_seam_pt: seam,
                has_full_circle: full_circle,
            });
        }
    }
    loops
}

fn tessellate_planar_face(
    entities: &HashMap<u64, StepEntity>,
    scale: f64,
    bound_ids: &[u64],
    surf: &StepEntity,
    same_sense: bool,
    out_tris: &mut Vec<[Vec3; 3]>,
) -> Result<()> {
    let s_args = split_step_args(&surf.args);
    let Some(ax_id) = s_args.get(1).and_then(|s| parse_ref(s)) else {
        return Ok(());
    };
    let Some(ax) = eval_axis2_placement_3d(entities, ax_id, scale) else {
        return Ok(());
    };
    let target_n = if same_sense { ax.z_dir } else { -ax.z_dir };
    let u_dir = ax.x_dir;
    let v_dir = target_n.cross(u_dir).normalized();

    let loops = extract_face_loops(entities, bound_ids, scale);
    if loops.is_empty() {
        return Ok(());
    }

    type Poly2D = Vec<([f64; 2], Vec3)>;
    // Project all loops into plane's 2D (u, v) basis
    let mut polys_2d: Vec<(bool, Poly2D)> = loops
        .into_iter()
        .map(|l| {
            let pts: Vec<([f64; 2], Vec3)> = l
                .points
                .into_iter()
                .map(|p| {
                    let d = p - ax.origin;
                    ([d.dot(u_dir), d.dot(v_dir)], p)
                })
                .collect();
            (l.is_outer_hint, pts)
        })
        .collect();

    // Pick outer contour (explicit FACE_OUTER_BOUND or largest absolute 2D area)
    let outer_idx = polys_2d
        .iter()
        .position(|(hint, _)| *hint)
        .unwrap_or_else(|| {
            polys_2d
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    polygon_area_2d(&a.1)
                        .abs()
                        .total_cmp(&polygon_area_2d(&b.1).abs())
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        });

    let mut outer = polys_2d.remove(outer_idx).1;
    if polygon_area_2d(&outer) < 0.0 {
        outer.reverse();
    }

    // Orient inner holes CW and sort by rightmost u-coordinate descending for Eberly hole-bridging
    let mut inner_holes: Vec<Vec<([f64; 2], Vec3)>> = polys_2d
        .into_iter()
        .map(|(_, mut h)| {
            if polygon_area_2d(&h) > 0.0 {
                h.reverse();
            }
            h
        })
        .collect();
    inner_holes.sort_by(|a, b| {
        let ma = a
            .iter()
            .map(|(p, _)| p[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let mb = b
            .iter()
            .map(|(p, _)| p[0])
            .fold(f64::NEG_INFINITY, f64::max);
        mb.total_cmp(&ma)
    });

    for hole in inner_holes {
        outer = bridge_hole_into_outer(outer, hole);
    }

    let tris = ear_clip_triangulate(&outer);
    for [a, b, c] in tris {
        let n = (b - a).cross(c - a);
        if n.norm() <= 1e-18 {
            continue;
        }
        if n.dot(target_n) >= 0.0 {
            out_tris.push([a, b, c]);
        } else {
            out_tris.push([a, c, b]);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tessellate_cylindrical_face(
    entities: &HashMap<u64, StepEntity>,
    scale: f64,
    bound_ids: &[u64],
    surf: &StepEntity,
    same_sense: bool,
    face_name: &str,
    hole_counter: &mut usize,
    out_tris: &mut Vec<[Vec3; 3]>,
) -> Result<Option<NamedHole>> {
    let s_args = split_step_args(&surf.args);
    let Some(ax_id) = s_args.get(1).and_then(|s| parse_ref(s)) else {
        return Ok(None);
    };
    let Some(ax) = eval_axis2_placement_3d(entities, ax_id, scale) else {
        return Ok(None);
    };
    let Some(radius) = s_args
        .get(2)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|r| r * scale)
    else {
        return Ok(None);
    };

    let loops = extract_face_loops(entities, bound_ids, scale);
    if loops.is_empty() {
        return Ok(None);
    }

    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut seam_pt = None;
    let mut has_full_circle = false;
    for l in &loops {
        if l.has_full_circle {
            has_full_circle = true;
        }
        if seam_pt.is_none() {
            seam_pt = l.circle_seam_pt;
        }
        for &p in &l.points {
            let z = (p - ax.origin).dot(ax.z_dir);
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
    }
    let height = z_max - z_min;
    if !(height.is_finite() && height > 1e-9) {
        return Ok(None);
    }

    let is_full_360 = has_full_circle || loops.len() >= 2;
    if is_full_360 {
        let th0 = seam_pt
            .map(|p| {
                let d = p - ax.origin;
                d.dot(ax.y_dir).atan2(d.dot(ax.x_dir))
            })
            .unwrap_or(0.0);
        let mut bot = Vec::with_capacity(CIRCLE_SEGMENTS);
        let mut top = Vec::with_capacity(CIRCLE_SEGMENTS);
        for k in 0..CIRCLE_SEGMENTS {
            let th = th0 + TAU * (k as f64 / CIRCLE_SEGMENTS as f64);
            let (s, c) = th.sin_cos();
            let rad_v = ax.x_dir * (radius * c) + ax.y_dir * (radius * s);
            bot.push(ax.origin + rad_v + ax.z_dir * z_min);
            top.push(ax.origin + rad_v + ax.z_dir * z_max);
        }
        for k in 0..CIRCLE_SEGMENTS {
            let kn = (k + 1) % CIRCLE_SEGMENTS;
            if same_sense {
                // Outer cylindrical surface (+r outward)
                out_tris.push([bot[k], bot[kn], top[kn]]);
                out_tris.push([bot[k], top[kn], top[k]]);
            } else {
                // Internal cylindrical bore (-r pointing into hole = outward from solid)
                out_tris.push([bot[k], top[kn], bot[kn]]);
                out_tris.push([bot[k], top[k], top[kn]]);
            }
        }

        if !same_sense {
            *hole_counter += 1;
            let name = if !face_name.is_empty() {
                face_name.to_string()
            } else {
                format!("hole_{}", *hole_counter)
            };
            let axis_char = if ax.z_dir.x.abs() >= ax.z_dir.y.abs()
                && ax.z_dir.x.abs() >= ax.z_dir.z.abs()
            {
                'x'
            } else if ax.z_dir.y.abs() >= ax.z_dir.z.abs() {
                'y'
            } else {
                'z'
            };
            let center = ax.origin + ax.z_dir * (0.5 * (z_min + z_max));
            return Ok(Some(NamedHole {
                name,
                center,
                axis: axis_char,
                radius,
                length: height,
            }));
        }
    } else {
        // Partial cylindrical sector: unwrap (theta, z) continuously along loop and triangulate
        let pts = &loops[0].points;
        let mut poly_tz: Vec<([f64; 2], Vec3)> = Vec::with_capacity(pts.len());
        let mut prev_th: Option<f64> = None;
        for &p in pts {
            let d = p - ax.origin;
            let z = d.dot(ax.z_dir);
            let mut th = d.dot(ax.y_dir).atan2(d.dot(ax.x_dir));
            if let Some(pth) = prev_th {
                while th - pth > std::f64::consts::PI {
                    th -= TAU;
                }
                while th - pth < -std::f64::consts::PI {
                    th += TAU;
                }
            }
            prev_th = Some(th);
            poly_tz.push(([th * radius, z], p));
        }
        if polygon_area_2d(&poly_tz) < 0.0 {
            poly_tz.reverse();
        }
        for [a, b, c] in ear_clip_triangulate(&poly_tz) {
            let cent = (a + b + c) * (1.0 / 3.0);
            let d = cent - ax.origin;
            let rad_out = (d - ax.z_dir * d.dot(ax.z_dir)).normalized();
            let target_n = if same_sense { rad_out } else { -rad_out };
            let n = (b - a).cross(c - a);
            if n.norm() <= 1e-18 {
                continue;
            }
            if n.dot(target_n) >= 0.0 {
                out_tris.push([a, b, c]);
            } else {
                out_tris.push([a, c, b]);
            }
        }
    }

    Ok(None)
}

fn polygon_area_2d(poly: &[([f64; 2], Vec3)]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = poly[i].0;
        let b = poly[(i + 1) % n].0;
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

/// Eberly mutual-visibility hole bridging: splice a CW inner hole into a CCW outer polygon.
fn bridge_hole_into_outer(
    outer: Vec<([f64; 2], Vec3)>,
    hole: Vec<([f64; 2], Vec3)>,
) -> Vec<([f64; 2], Vec3)> {
    if hole.len() < 3 || outer.len() < 3 {
        return outer;
    }
    // 1. Find rightmost vertex M in the hole
    let mut m_idx = 0usize;
    for (i, &(p, _)) in hole.iter().enumerate() {
        if p[0] > hole[m_idx].0[0] {
            m_idx = i;
        }
    }
    let m = hole[m_idx].0;

    // 2. Shoot +u horizontal ray from M to find closest intersection with an outer edge
    let n = outer.len();
    let mut best_u = f64::INFINITY;
    let mut best_p_idx = 0usize;
    let mut found_ray = false;
    for i in 0..n {
        let a = outer[i].0;
        let b = outer[(i + 1) % n].0;
        let (ymin, ymax) = (a[1].min(b[1]), a[1].max(b[1]));
        if m[1] < ymin - 1e-12 || m[1] > ymax + 1e-12 || (b[1] - a[1]).abs() < 1e-14 {
            continue;
        }
        let t = (m[1] - a[1]) / (b[1] - a[1]);
        if !(0.0..=1.0).contains(&t) {
            continue;
        }
        let u_int = a[0] + t * (b[0] - a[0]);
        if u_int >= m[0] - 1e-12 && u_int < best_u {
            best_u = u_int;
            best_p_idx = if a[0] >= b[0] { i } else { (i + 1) % n };
            found_ray = true;
        }
    }
    if !found_ray {
        // Fallback: closest outer vertex to M
        let mut best_d2 = f64::INFINITY;
        for (i, &(p, _)) in outer.iter().enumerate() {
            let d2 = (p[0] - m[0]).powi(2) + (p[1] - m[1]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_p_idx = i;
            }
        }
    } else {
        // Check if any reflex outer vertex lies inside triangle (M, I, P)
        let inter = [best_u, m[1]];
        let p_cand = outer[best_p_idx].0;
        let mut best_ang = f64::INFINITY;
        for (i, &(q, _)) in outer.iter().enumerate() {
            if i == best_p_idx {
                continue;
            }
            if point_in_tri_2d(q, m, inter, p_cand) {
                let ang = (q[1] - m[1]).abs().atan2((q[0] - m[0]).max(1e-12));
                if ang < best_ang {
                    best_ang = ang;
                    best_p_idx = i;
                }
            }
        }
    }

    // 3. Splice bridge: outer[0..=best_p_idx] + hole[m_idx..m_idx+len] + hole[m_idx] + outer[best_p_idx..]
    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    merged.extend_from_slice(&outer[..=best_p_idx]);
    for k in 0..hole.len() {
        merged.push(hole[(m_idx + k) % hole.len()]);
    }
    merged.push(hole[m_idx]);
    merged.extend_from_slice(&outer[best_p_idx..]);
    merged
}

#[inline]
fn cross_2d(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross_2d(a, b, p);
    let c2 = cross_2d(b, c, p);
    let c3 = cross_2d(c, a, p);
    let has_neg = c1 < -1e-12 || c2 < -1e-12 || c3 < -1e-12;
    let has_pos = c1 > 1e-12 || c2 > 1e-12 || c3 > 1e-12;
    !(has_neg && has_pos)
}

fn ear_clip_triangulate(poly: &[([f64; 2], Vec3)]) -> Vec<[Vec3; 3]> {
    let mut idx: Vec<usize> = (0..poly.len()).collect();
    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    let mut guard = 0usize;
    let max_steps = poly.len().saturating_mul(poly.len()).max(16);

    while idx.len() > 3 && guard < max_steps {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let ip = idx[(i + m - 1) % m];
            let ic = idx[i];
            let inx = idx[(i + 1) % m];
            let a = poly[ip].0;
            let b = poly[ic].0;
            let c = poly[inx].0;
            if cross_2d(a, b, c) <= 1e-12 {
                continue;
            }
            let mut contains = false;
            for &other in &idx {
                if other == ip || other == ic || other == inx {
                    continue;
                }
                let q = poly[other].0;
                // Skip coincident bridge vertices
                if ((q[0] - a[0]).hypot(q[1] - a[1]) < 1e-11)
                    || ((q[0] - b[0]).hypot(q[1] - b[1]) < 1e-11)
                    || ((q[0] - c[0]).hypot(q[1] - c[1]) < 1e-11)
                {
                    continue;
                }
                if point_in_tri_2d(q, a, b, c) {
                    contains = true;
                    break;
                }
            }
            if !contains {
                tris.push([poly[ip].1, poly[ic].1, poly[inx].1]);
                idx.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback for near-collinear bridge vertex
            let mut best_i = 0usize;
            let mut best_area = -1.0_f64;
            for i in 0..m {
                let area = cross_2d(
                    poly[idx[(i + m - 1) % m]].0,
                    poly[idx[i]].0,
                    poly[idx[(i + 1) % m]].0,
                );
                if area > best_area {
                    best_area = area;
                    best_i = i;
                }
            }
            let ip = idx[(best_i + m - 1) % m];
            let ic = idx[best_i];
            let inx = idx[(best_i + 1) % m];
            tris.push([poly[ip].1, poly[ic].1, poly[inx].1]);
            idx.remove(best_i);
        }
    }
    if idx.len() == 3 {
        tris.push([poly[idx[0]].1, poly[idx[1]].1, poly[idx[2]].1]);
    }
    tris
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Authentic ISO-10303-21 STEP AP242 fixture: 100x60x20 mm plate with central R10 mm through-hole!
    pub fn sample_step_plate_with_hole() -> &'static str {
        r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Voigt AP242 Plate With Bolt Hole'),'2;1');
FILE_NAME('plate_hole.stp','2026-12-27T00:00:00',('Voigt'),('bary-lab'),'','','');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1 = (LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));
/* 8 outer box corners (mm): [0,100] x [0,60] x [0,20] */
#10 = CARTESIAN_POINT('',(0.,0.,0.));
#11 = CARTESIAN_POINT('',(100.,0.,0.));
#12 = CARTESIAN_POINT('',(100.,60.,0.));
#13 = CARTESIAN_POINT('',(0.,60.,0.));
#14 = CARTESIAN_POINT('',(0.,0.,20.));
#15 = CARTESIAN_POINT('',(100.,0.,20.));
#16 = CARTESIAN_POINT('',(100.,60.,20.));
#17 = CARTESIAN_POINT('',(0.,60.,20.));
#20 = VERTEX_POINT('',#10);
#21 = VERTEX_POINT('',#11);
#22 = VERTEX_POINT('',#12);
#23 = VERTEX_POINT('',#13);
#24 = VERTEX_POINT('',#14);
#25 = VERTEX_POINT('',#15);
#26 = VERTEX_POINT('',#16);
#27 = VERTEX_POINT('',#17);
/* Hole seam vertices at (60,30,0) and (60,30,20) for R=10 center (50,30) */
#18 = CARTESIAN_POINT('',(60.,30.,0.));
#19 = CARTESIAN_POINT('',(60.,30.,20.));
#28 = VERTEX_POINT('',#18);
#29 = VERTEX_POINT('',#19);
/* Directions & Axes */
#30 = DIRECTION('',(1.,0.,0.));
#31 = DIRECTION('',(0.,1.,0.));
#32 = DIRECTION('',(0.,0.,1.));
#33 = DIRECTION('',(0.,0.,-1.));
#34 = DIRECTION('',(-1.,0.,0.));
#35 = DIRECTION('',(0.,-1.,0.));
#40 = CARTESIAN_POINT('',(50.,30.,0.));
#41 = CARTESIAN_POINT('',(50.,30.,20.));
#42 = AXIS2_PLACEMENT_3D('',#40,#32,#30);
#43 = AXIS2_PLACEMENT_3D('',#41,#32,#30);
/* Box planes */
#50 = AXIS2_PLACEMENT_3D('',#10,#33,#30);
#51 = PLANE('bottom_z0',#50);
#52 = AXIS2_PLACEMENT_3D('',#14,#32,#30);
#53 = PLANE('top_z20',#52);
#54 = AXIS2_PLACEMENT_3D('',#10,#35,#30);
#55 = PLANE('front_y0',#54);
#56 = AXIS2_PLACEMENT_3D('',#12,#31,#30);
#57 = PLANE('back_y60',#56);
#58 = AXIS2_PLACEMENT_3D('',#10,#34,#31);
#59 = PLANE('left_x0',#58);
#60 = AXIS2_PLACEMENT_3D('',#11,#30,#31);
#61 = PLANE('right_x100',#60);
#62 = CYLINDRICAL_SURFACE('bolt_bore',#42,10.);
/* Line & circle geometries */
#70 = VECTOR('',#30,1.);
#71 = LINE('',#10,#70);
#72 = CIRCLE('',#42,10.);
#73 = CIRCLE('',#43,10.);
/* 12 box edge curves + 2 circle curves */
#100 = EDGE_CURVE('',#20,#21,#71,.T.);
#101 = EDGE_CURVE('',#21,#22,#71,.T.);
#102 = EDGE_CURVE('',#22,#23,#71,.T.);
#103 = EDGE_CURVE('',#23,#20,#71,.T.);
#104 = EDGE_CURVE('',#24,#25,#71,.T.);
#105 = EDGE_CURVE('',#25,#26,#71,.T.);
#106 = EDGE_CURVE('',#26,#27,#71,.T.);
#107 = EDGE_CURVE('',#27,#24,#71,.T.);
#108 = EDGE_CURVE('',#20,#24,#71,.T.);
#109 = EDGE_CURVE('',#21,#25,#71,.T.);
#110 = EDGE_CURVE('',#22,#26,#71,.T.);
#111 = EDGE_CURVE('',#23,#27,#71,.T.);
#112 = EDGE_CURVE('',#28,#28,#72,.T.);
#113 = EDGE_CURVE('',#29,#29,#73,.T.);
/* Bottom z=0 face with circular hole */
#200 = ORIENTED_EDGE('',*,*,#103,.F.);
#201 = ORIENTED_EDGE('',*,*,#102,.F.);
#202 = ORIENTED_EDGE('',*,*,#101,.F.);
#203 = ORIENTED_EDGE('',*,*,#100,.F.);
#204 = EDGE_LOOP('',(#200,#201,#202,#203));
#205 = FACE_OUTER_BOUND('',#204,.T.);
#206 = ORIENTED_EDGE('',*,*,#112,.T.);
#207 = EDGE_LOOP('',(#206));
#208 = FACE_BOUND('',#207,.T.);
#209 = ADVANCED_FACE('bottom',(#205,#208),#51,.T.);
/* Top z=20 face with circular hole */
#210 = ORIENTED_EDGE('',*,*,#104,.T.);
#211 = ORIENTED_EDGE('',*,*,#105,.T.);
#212 = ORIENTED_EDGE('',*,*,#106,.T.);
#213 = ORIENTED_EDGE('',*,*,#107,.T.);
#214 = EDGE_LOOP('',(#210,#211,#212,#213));
#215 = FACE_OUTER_BOUND('',#214,.T.);
#216 = ORIENTED_EDGE('',*,*,#113,.F.);
#217 = EDGE_LOOP('',(#216));
#218 = FACE_BOUND('',#217,.T.);
#219 = ADVANCED_FACE('top',(#215,#218),#53,.T.);
/* Side faces */
#220 = ORIENTED_EDGE('',*,*,#100,.T.);
#221 = ORIENTED_EDGE('',*,*,#109,.T.);
#222 = ORIENTED_EDGE('',*,*,#104,.F.);
#223 = ORIENTED_EDGE('',*,*,#108,.F.);
#224 = EDGE_LOOP('',(#220,#221,#222,#223));
#225 = FACE_OUTER_BOUND('',#224,.T.);
#226 = ADVANCED_FACE('front',(#225),#55,.T.);
#230 = ORIENTED_EDGE('',*,*,#102,.T.);
#231 = ORIENTED_EDGE('',*,*,#111,.T.);
#232 = ORIENTED_EDGE('',*,*,#106,.F.);
#233 = ORIENTED_EDGE('',*,*,#110,.F.);
#234 = EDGE_LOOP('',(#230,#231,#232,#233));
#235 = FACE_OUTER_BOUND('',#234,.T.);
#236 = ADVANCED_FACE('back',(#235),#57,.T.);
#240 = ORIENTED_EDGE('',*,*,#103,.T.);
#241 = ORIENTED_EDGE('',*,*,#108,.T.);
#242 = ORIENTED_EDGE('',*,*,#107,.F.);
#243 = ORIENTED_EDGE('',*,*,#111,.F.);
#244 = EDGE_LOOP('',(#240,#241,#242,#243));
#245 = FACE_OUTER_BOUND('',#244,.T.);
#246 = ADVANCED_FACE('left',(#245),#59,.T.);
#250 = ORIENTED_EDGE('',*,*,#101,.T.);
#251 = ORIENTED_EDGE('',*,*,#110,.T.);
#252 = ORIENTED_EDGE('',*,*,#105,.F.);
#253 = ORIENTED_EDGE('',*,*,#109,.F.);
#254 = EDGE_LOOP('',(#250,#251,#252,#253));
#255 = FACE_OUTER_BOUND('',#254,.T.);
#256 = ADVANCED_FACE('right',(#255),#61,.T.);
/* Internal cylindrical bolt hole (same_sense = .F.) */
#260 = FACE_BOUND('',#207,.T.);
#261 = FACE_BOUND('',#217,.T.);
#262 = ADVANCED_FACE('bolt_bore',(#260,#261),#62,.F.);
ENDSEC;
END-ISO-10303-21;
"#
    }

    #[test]
    fn test_step_ap242_plate_with_bolt_hole_watertight_and_volume() {
        let res = import_step_str(sample_step_plate_with_hole()).unwrap();
        assert!((res.unit_scale_to_m - 1e-3).abs() < 1e-12);
        assert_eq!(res.num_step_faces, 7);
        assert_eq!(res.holes.len(), 1);
        assert_eq!(res.holes[0].name, "bolt_bore");
        assert!((res.holes[0].radius - 0.010).abs() < 1e-6);
        assert_eq!(res.holes[0].axis, 'z');

        let audit = res.trimesh.audit();
        assert!(audit.is_watertight, "Imported STEP plate-with-hole must be watertight!");
        let exact_vol = 0.100 * 0.060 * 0.020 - std::f64::consts::PI * 0.010_f64.powi(2) * 0.020;
        let vol_err = (audit.signed_volume - exact_vol).abs() / exact_vol;
        assert!(
            vol_err < 0.01,
            "STEP volume={:.6e} vs exact={:.6e} (err={:.2}%)",
            audit.signed_volume,
            exact_vol,
            vol_err * 100.0
        );
    }
}
