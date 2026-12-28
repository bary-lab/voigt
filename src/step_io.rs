use std::f64::consts::{FRAC_PI_2, PI, TAU};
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

/// Zero-HashMap sorted entity lookup table (`binary_search_by_key`, O(log N)).
struct StepEntityTable(Vec<(u64, StepEntity)>);

impl StepEntityTable {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn get(&self, id: &u64) -> Option<&StepEntity> {
        self.0
            .binary_search_by_key(id, |&(k, _)| k)
            .ok()
            .map(|i| &self.0[i].1)
    }
    fn values(&self) -> impl Iterator<Item = &StepEntity> {
        self.0.iter().map(|(_, v)| v)
    }
    fn iter(&self) -> impl Iterator<Item = (&u64, &StepEntity)> {
        self.0.iter().map(|(k, v)| (k, v))
    }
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

/// Parse an ISO 10303-21 STEP AP242 ASCII string and tessellate planar, cylindrical, conical,
/// spherical, and toroidal B-Rep faces.
pub fn import_step_str(input: &str) -> Result<StepImportResult> {
    let stripped = strip_block_comments(input);
    let data_slice = extract_data_section(&stripped);
    let entities = parse_step_entities(data_slice)?;
    if entities.is_empty() {
        return Err(VoigtError::geom("STEP file contains zero recognizable ISO-10303-21 entities"));
    }

    let unit_scale = detect_step_unit_scale(&entities);

    // Collect ADVANCED_FACE ids sorted deterministically
    let mut face_ids: Vec<u64> = entities
        .iter()
        .filter(|(_, e)| e.kind == "ADVANCED_FACE")
        .map(|(&id, _)| id)
        .collect();
    crate::math::compact_sort_by(&mut face_ids, |a, b| a.cmp(b));
    if face_ids.is_empty() {
        return Err(VoigtError::geom("STEP file contains zero ADVANCED_FACE entities"));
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
            "CONICAL_SURFACE" => {
                tessellate_conical_face(
                    &entities,
                    unit_scale,
                    &bound_ids,
                    surf,
                    same_sense,
                    &mut raw_tris,
                )?;
            }
            "SPHERICAL_SURFACE" => {
                tessellate_spherical_face(
                    &entities,
                    unit_scale,
                    &bound_ids,
                    surf,
                    same_sense,
                    &mut raw_tris,
                )?;
            }
            "TOROIDAL_SURFACE" => {
                tessellate_toroidal_face(
                    &entities,
                    unit_scale,
                    &bound_ids,
                    surf,
                    same_sense,
                    &mut raw_tris,
                )?;
            }
            _ => {}
        }
    }

    if raw_tris.is_empty() {
        return Err(VoigtError::geom("STEP tessellator produced zero triangles (supported surfaces: PLANE, CYLINDRICAL_SURFACE, CONICAL_SURFACE, SPHERICAL_SURFACE, TOROIDAL_SURFACE)"));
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

fn parse_step_entities(data: &str) -> Result<StepEntityTable> {
    let mut entries: Vec<(u64, StepEntity)> = Vec::new();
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
                            entries.push((
                                id,
                                StepEntity {
                                    kind: "COMPLEX".into(),
                                    args: rhs[1..rhs.len() - 1].to_string(),
                                },
                            ));
                        } else if let Some(open) = rhs.find('(') {
                            if rhs.ends_with(')') {
                                let kind = rhs[..open].trim().to_ascii_uppercase();
                                let args = rhs[open + 1..rhs.len() - 1].trim().to_string();
                                entries.push((id, StepEntity { kind, args }));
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
    crate::math::compact_sort_by(&mut entries, |a, b| a.0.cmp(&b.0));
    entries.dedup_by_key(|e| e.0);
    Ok(StepEntityTable(entries))
}

fn detect_step_unit_scale(entities: &StepEntityTable) -> f64 {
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

fn eval_cartesian_point(entities: &StepEntityTable, id: u64, scale: f64) -> Option<Vec3> {
    let ent = entities.get(&id)?;
    if ent.kind != "CARTESIAN_POINT" {
        return None;
    }
    let args = split_step_args(&ent.args);
    let p = parse_vec3_tuple(args.get(1)?)?;
    Some(p * scale)
}

fn eval_direction(entities: &StepEntityTable, id: u64) -> Option<Vec3> {
    let ent = entities.get(&id)?;
    if ent.kind != "DIRECTION" {
        return None;
    }
    let args = split_step_args(&ent.args);
    let d = parse_vec3_tuple(args.get(1)?)?.normalized();
    if d.norm() > 0.5 { Some(d) } else { None }
}

fn eval_axis2_placement_3d(
    entities: &StepEntityTable,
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

fn eval_vertex_point(entities: &StepEntityTable, id: u64, scale: f64) -> Option<Vec3> {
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
    entities: &StepEntityTable,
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
    entities: &StepEntityTable,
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
    entities: &StepEntityTable,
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
    crate::math::compact_sort_by(&mut inner_holes, |a, b| {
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
    entities: &StepEntityTable,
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

#[inline]
fn push_oriented_tri(out_tris: &mut Vec<[Vec3; 3]>, a: Vec3, b: Vec3, c: Vec3, target_n: Vec3) {
    let n = (b - a).cross(c - a);
    if n.norm() <= 1e-18 {
        return;
    }
    if n.dot(target_n) >= 0.0 {
        out_tris.push([a, b, c]);
    } else {
        out_tris.push([a, c, b]);
    }
}

/// Tessellate ISO 10303-21 `CONICAL_SURFACE(name, #AXIS2_PLACEMENT_3D, radius, semi_angle)`
/// covering full 360° frustums, pointed cones, tapers/chamfers, and partial conical sectors.
fn tessellate_conical_face(
    entities: &StepEntityTable,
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
    let Some(r0) = s_args
        .get(2)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|r| r * scale)
    else {
        return Ok(());
    };
    let Some(semi_angle) = s_args.get(3).and_then(|s| s.trim().parse::<f64>().ok()) else {
        return Ok(());
    };

    let loops = extract_face_loops(entities, bound_ids, scale);
    if loops.is_empty() {
        return Ok(());
    }

    let tan_a = semi_angle.tan();
    let (sin_a, cos_a) = semi_angle.sin_cos();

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
        return Ok(());
    }

    let is_full_360 = has_full_circle || loops.len() >= 2;
    if is_full_360 {
        let th0 = seam_pt
            .map(|p| {
                let d = p - ax.origin;
                d.dot(ax.y_dir).atan2(d.dot(ax.x_dir))
            })
            .unwrap_or(0.0);

        let r_bot = (r0 + z_min * tan_a).max(0.0);
        let r_top = (r0 + z_max * tan_a).max(0.0);
        let eps_r = (r_bot.max(r_top) * 1e-6).max(1e-9);
        let bot_apex = ax.origin + ax.z_dir * z_min;
        let top_apex = ax.origin + ax.z_dir * z_max;

        let mut bot = Vec::with_capacity(CIRCLE_SEGMENTS);
        let mut top = Vec::with_capacity(CIRCLE_SEGMENTS);
        for k in 0..CIRCLE_SEGMENTS {
            let th = th0 + TAU * (k as f64 / CIRCLE_SEGMENTS as f64);
            let (s, c) = th.sin_cos();
            let er = ax.x_dir * c + ax.y_dir * s;
            bot.push(bot_apex + er * r_bot);
            top.push(top_apex + er * r_top);
        }

        for k in 0..CIRCLE_SEGMENTS {
            let kn = (k + 1) % CIRCLE_SEGMENTS;
            let th_mid = th0 + TAU * ((k as f64 + 0.5) / CIRCLE_SEGMENTS as f64);
            let (sm, cm) = th_mid.sin_cos();
            let er_mid = ax.x_dir * cm + ax.y_dir * sm;
            let n_out = (er_mid * cos_a - ax.z_dir * sin_a).normalized();
            let target_n = if same_sense { n_out } else { -n_out };

            if r_bot <= eps_r && r_top > eps_r {
                push_oriented_tri(out_tris, bot_apex, top[k], top[kn], target_n);
            } else if r_top <= eps_r && r_bot > eps_r {
                push_oriented_tri(out_tris, bot[k], bot[kn], top_apex, target_n);
            } else if r_bot > eps_r && r_top > eps_r {
                push_oriented_tri(out_tris, bot[k], bot[kn], top[kn], target_n);
                push_oriented_tri(out_tris, bot[k], top[kn], top[k], target_n);
            }
        }
    } else {
        // Partial conical sector: unwrap (theta * r_mid, z) and ear-clip triangulate
        let r_mid = (r0 + 0.5 * (z_min + z_max) * tan_a).abs().max(1e-4);
        let pts = &loops[0].points;
        let mut poly: Vec<([f64; 2], Vec3)> = Vec::with_capacity(pts.len());
        let mut prev_th: Option<f64> = None;
        for &p in pts {
            let d = p - ax.origin;
            let z = d.dot(ax.z_dir);
            let mut th = d.dot(ax.y_dir).atan2(d.dot(ax.x_dir));
            if let Some(pth) = prev_th {
                while th - pth > PI {
                    th -= TAU;
                }
                while th - pth < -PI {
                    th += TAU;
                }
            }
            prev_th = Some(th);
            poly.push(([th * r_mid, z], p));
        }
        if polygon_area_2d(&poly) < 0.0 {
            poly.reverse();
        }
        for [a, b, c] in ear_clip_triangulate(&poly) {
            let cent = (a + b + c) * (1.0 / 3.0);
            let d = cent - ax.origin;
            let er = (d - ax.z_dir * d.dot(ax.z_dir)).normalized();
            let n_out = (er * cos_a - ax.z_dir * sin_a).normalized();
            let target_n = if same_sense { n_out } else { -n_out };
            push_oriented_tri(out_tris, a, b, c, target_n);
        }
    }

    Ok(())
}

/// Tessellate ISO 10303-21 `SPHERICAL_SURFACE(name, #AXIS2_PLACEMENT_3D, radius)`
/// covering full spheres, hemispherical/partial domes, spherical zones, and curved patches.
fn tessellate_spherical_face(
    entities: &StepEntityTable,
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
    let Some(radius) = s_args
        .get(2)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|r| r * scale)
    else {
        return Ok(());
    };
    if !(radius.is_finite() && radius > 1e-12) {
        return Ok(());
    }

    let loops = extract_face_loops(entities, bound_ids, scale);
    let mut seam_pt = None;
    let mut has_full_circle = false;
    let mut circle_lats: Vec<(f64, f64)> = Vec::new(); // (latitude_phi, signed_xy_area)

    for l in &loops {
        if l.has_full_circle {
            has_full_circle = true;
        }
        if seam_pt.is_none() {
            seam_pt = l.circle_seam_pt;
        }
        if l.has_full_circle && l.points.len() >= 3 {
            let mut sum_phi = 0.0;
            let mut poly_xy = Vec::with_capacity(l.points.len());
            for &p in &l.points {
                let d = p - ax.origin;
                let sin_phi = (d.dot(ax.z_dir) / radius).clamp(-1.0, 1.0);
                sum_phi += sin_phi.asin();
                poly_xy.push(([d.dot(ax.x_dir), d.dot(ax.y_dir)], p));
            }
            let mean_phi = sum_phi / l.points.len() as f64;
            circle_lats.push((mean_phi, polygon_area_2d(&poly_xy)));
        }
    }

    let is_revolved_360 = loops.is_empty() || has_full_circle || loops.len() >= 2;
    if is_revolved_360 {
        let (phi_min, phi_max) = if circle_lats.len() >= 2 {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &(phi, _) in &circle_lats {
                lo = lo.min(phi);
                hi = hi.max(phi);
            }
            if (hi - lo) < 1e-5 {
                (-FRAC_PI_2, FRAC_PI_2)
            } else {
                (lo, hi)
            }
        } else if circle_lats.len() == 1 {
            let (phi0, area_xy) = circle_lats[0];
            // On an outward sphere (same_sense=.T.), CCW loop around +Z bounds the upper cap (phi >= phi0).
            let upper_cap = if same_sense {
                area_xy >= 0.0
            } else {
                area_xy < 0.0
            };
            if upper_cap {
                (phi0, FRAC_PI_2)
            } else {
                (-FRAC_PI_2, phi0)
            }
        } else {
            (-FRAC_PI_2, FRAC_PI_2)
        };

        let th0 = seam_pt
            .map(|p| {
                let d = p - ax.origin;
                d.dot(ax.y_dir).atan2(d.dot(ax.x_dir))
            })
            .unwrap_or(0.0);

        let n_lon = CIRCLE_SEGMENTS;
        let n_lat = (((phi_max - phi_min) / PI) * 16.0).ceil().clamp(4.0, 24.0) as usize;

        let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(n_lat + 1);
        let mut is_pole: Vec<bool> = Vec::with_capacity(n_lat + 1);

        for i in 0..=n_lat {
            let phi = phi_min + (phi_max - phi_min) * (i as f64 / n_lat as f64);
            let (sp, cp) = phi.sin_cos();
            if cp.abs() < 1e-6 {
                let pole = ax.origin + ax.z_dir * (radius * sp.signum());
                rings.push(vec![pole]);
                is_pole.push(true);
            } else {
                let mut ring = Vec::with_capacity(n_lon);
                for k in 0..n_lon {
                    let th = th0 + TAU * (k as f64 / n_lon as f64);
                    let (st, ct) = th.sin_cos();
                    let er = ax.x_dir * ct + ax.y_dir * st;
                    ring.push(ax.origin + er * (radius * cp) + ax.z_dir * (radius * sp));
                }
                rings.push(ring);
                is_pole.push(false);
            }
        }

        for i in 0..n_lat {
            let p_bot = is_pole[i];
            let p_top = is_pole[i + 1];
            if p_bot && p_top {
                continue;
            }
            for k in 0..n_lon {
                let kn = (k + 1) % n_lon;
                if p_bot {
                    let a = rings[i][0];
                    let b = rings[i + 1][k];
                    let c = rings[i + 1][kn];
                    let cent = (a + b + c) * (1.0 / 3.0);
                    let n_out = (cent - ax.origin).normalized();
                    let target_n = if same_sense { n_out } else { -n_out };
                    push_oriented_tri(out_tris, a, b, c, target_n);
                } else if p_top {
                    let a = rings[i][k];
                    let b = rings[i][kn];
                    let c = rings[i + 1][0];
                    let cent = (a + b + c) * (1.0 / 3.0);
                    let n_out = (cent - ax.origin).normalized();
                    let target_n = if same_sense { n_out } else { -n_out };
                    push_oriented_tri(out_tris, a, b, c, target_n);
                } else {
                    let a = rings[i][k];
                    let b = rings[i][kn];
                    let c = rings[i + 1][kn];
                    let d = rings[i + 1][k];
                    let cent1 = (a + b + c) * (1.0 / 3.0);
                    let n1 = (cent1 - ax.origin).normalized();
                    push_oriented_tri(out_tris, a, b, c, if same_sense { n1 } else { -n1 });
                    let cent2 = (a + c + d) * (1.0 / 3.0);
                    let n2 = (cent2 - ax.origin).normalized();
                    push_oriented_tri(out_tris, a, c, d, if same_sense { n2 } else { -n2 });
                }
            }
        }
    } else {
        // Partial spherical patch: unwrap (theta, phi) and ear-clip triangulate
        let pts = &loops[0].points;
        let mut poly: Vec<([f64; 2], Vec3)> = Vec::with_capacity(pts.len());
        let mut prev_th: Option<f64> = None;
        for &p in pts {
            let d = p - ax.origin;
            let phi = (d.dot(ax.z_dir) / radius).clamp(-1.0, 1.0).asin();
            let mut th = d.dot(ax.y_dir).atan2(d.dot(ax.x_dir));
            if let Some(pth) = prev_th {
                while th - pth > PI {
                    th -= TAU;
                }
                while th - pth < -PI {
                    th += TAU;
                }
            }
            prev_th = Some(th);
            poly.push(([th * radius, phi * radius], p));
        }
        if polygon_area_2d(&poly) < 0.0 {
            poly.reverse();
        }
        for [a, b, c] in ear_clip_triangulate(&poly) {
            let cent = (a + b + c) * (1.0 / 3.0);
            let n_out = (cent - ax.origin).normalized();
            push_oriented_tri(out_tris, a, b, c, if same_sense { n_out } else { -n_out });
        }
    }

    Ok(())
}

/// Tessellate ISO 10303-21 `TOROIDAL_SURFACE(name, #AXIS2_PLACEMENT_3D, major_radius, minor_radius)`
/// covering full closed tori, 360° revolved fillet bands, and partial pipe elbows/fillets.
fn tessellate_toroidal_face(
    entities: &StepEntityTable,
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
    let Some(maj_r) = s_args
        .get(2)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|r| r * scale)
    else {
        return Ok(());
    };
    let Some(min_r) = s_args
        .get(3)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|r| r * scale)
    else {
        return Ok(());
    };
    if !(maj_r.is_finite() && min_r.is_finite() && maj_r > 1e-12 && min_r > 1e-12) {
        return Ok(());
    }

    let torus_pt_and_n = |u: f64, v: f64| -> (Vec3, Vec3) {
        let (su, cu) = u.sin_cos();
        let (sv, cv) = v.sin_cos();
        let er = ax.x_dir * cu + ax.y_dir * su;
        let pt = ax.origin + er * (maj_r + min_r * cv) + ax.z_dir * (min_r * sv);
        let n_out = (er * cv + ax.z_dir * sv).normalized();
        (pt, n_out)
    };

    let loops = extract_face_loops(entities, bound_ids, scale);

    // Case 1: Full closed torus (empty bounds or degenerate seam-only loops)
    if loops.is_empty() {
        let n_u = CIRCLE_SEGMENTS;
        let n_v = 24usize;
        let mut grid = vec![vec![Vec3::ZERO; n_v]; n_u];
        for (iu, row) in grid.iter_mut().enumerate() {
            let u = TAU * (iu as f64 / n_u as f64);
            for (iv, slot) in row.iter_mut().enumerate() {
                let v = TAU * (iv as f64 / n_v as f64);
                *slot = torus_pt_and_n(u, v).0;
            }
        }
        for iu in 0..n_u {
            let iun = (iu + 1) % n_u;
            let u_mid = TAU * ((iu as f64 + 0.5) / n_u as f64);
            for iv in 0..n_v {
                let ivn = (iv + 1) % n_v;
                let v_mid = TAU * ((iv as f64 + 0.5) / n_v as f64);
                let n_out = torus_pt_and_n(u_mid, v_mid).1;
                let target_n = if same_sense { n_out } else { -n_out };
                let a = grid[iu][iv];
                let b = grid[iun][iv];
                let c = grid[iun][ivn];
                let d = grid[iu][ivn];
                push_oriented_tri(out_tris, a, b, c, target_n);
                push_oriented_tri(out_tris, a, c, d, target_n);
            }
        }
        return Ok(());
    }

    // Check for 360° coaxial fillet band (2 full circles around ax.z_dir at distinct minor angles v1, v2)
    let mut coaxial_vs: Vec<(f64, Option<Vec3>)> = Vec::new();
    for l in &loops {
        if l.has_full_circle && l.points.len() >= 3 {
            let mut z_lo = f64::INFINITY;
            let mut z_hi = f64::NEG_INFINITY;
            let mut v_sum_s = 0.0;
            let mut v_sum_c = 0.0;
            for &p in &l.points {
                let d = p - ax.origin;
                let z = d.dot(ax.z_dir);
                let rad = (d - ax.z_dir * z).norm();
                z_lo = z_lo.min(z);
                z_hi = z_hi.max(z);
                let v = z.atan2(rad - maj_r);
                v_sum_s += v.sin();
                v_sum_c += v.cos();
            }
            if (z_hi - z_lo) < min_r * 1e-2 {
                coaxial_vs.push((v_sum_s.atan2(v_sum_c), l.circle_seam_pt));
            }
        }
    }

    if coaxial_vs.len() >= 2 {
        let v0 = coaxial_vs[0].0;
        let mut dv = coaxial_vs[1].0 - v0;
        while dv <= -PI {
            dv += TAU;
        }
        while dv > PI {
            dv -= TAU;
        }
        if dv.abs() < 1e-6 {
            dv = TAU;
        }
        let u0 = coaxial_vs[0]
            .1
            .or(coaxial_vs[1].1)
            .map(|p| {
                let d = p - ax.origin;
                d.dot(ax.y_dir).atan2(d.dot(ax.x_dir))
            })
            .unwrap_or(0.0);

        let n_u = CIRCLE_SEGMENTS;
        let n_v = ((dv.abs() / TAU) * 24.0).ceil().clamp(4.0, 24.0) as usize;
        let mut grid = vec![vec![Vec3::ZERO; n_v + 1]; n_u];
        for (iu, row) in grid.iter_mut().enumerate() {
            let u = u0 + TAU * (iu as f64 / n_u as f64);
            for (iv, slot) in row.iter_mut().enumerate() {
                let v = v0 + dv * (iv as f64 / n_v as f64);
                *slot = torus_pt_and_n(u, v).0;
            }
        }
        for iu in 0..n_u {
            let iun = (iu + 1) % n_u;
            let u_mid = u0 + TAU * ((iu as f64 + 0.5) / n_u as f64);
            for iv in 0..n_v {
                let v_mid = v0 + dv * ((iv as f64 + 0.5) / n_v as f64);
                let n_out = torus_pt_and_n(u_mid, v_mid).1;
                let target_n = if same_sense { n_out } else { -n_out };
                let a = grid[iu][iv];
                let b = grid[iun][iv];
                let c = grid[iun][iv + 1];
                let d = grid[iu][iv + 1];
                push_oriented_tri(out_tris, a, b, c, target_n);
                push_oriented_tri(out_tris, a, c, d, target_n);
            }
        }
        return Ok(());
    }

    // General partial torus / pipe elbow: extract (u, v) bounds from loops and tessellate structured UV grid
    let mut u_lo = f64::INFINITY;
    let mut u_hi = f64::NEG_INFINITY;
    let mut v_lo = f64::INFINITY;
    let mut v_hi = f64::NEG_INFINITY;
    let mut all_v_full = false;
    for l in &loops {
        if l.has_full_circle {
            all_v_full = true;
        }
        let mut prev_u: Option<f64> = None;
        let mut prev_v: Option<f64> = None;
        for &p in &l.points {
            let d = p - ax.origin;
            let z = d.dot(ax.z_dir);
            let mut u = d.dot(ax.y_dir).atan2(d.dot(ax.x_dir));
            let rad = (d - ax.z_dir * z).norm();
            let mut v = z.atan2(rad - maj_r);
            if let Some(pu) = prev_u {
                while u - pu > PI {
                    u -= TAU;
                }
                while u - pu < -PI {
                    u += TAU;
                }
            }
            if let Some(pv) = prev_v {
                while v - pv > PI {
                    v -= TAU;
                }
                while v - pv < -PI {
                    v += TAU;
                }
            }
            prev_u = Some(u);
            prev_v = Some(v);
            u_lo = u_lo.min(u);
            u_hi = u_hi.max(u);
            v_lo = v_lo.min(v);
            v_hi = v_hi.max(v);
        }
    }

    let du = (u_hi - u_lo).clamp(1e-4, TAU);
    let (v_start, dv, wrap_v) = if all_v_full || (v_hi - v_lo) > TAU - 0.1 {
        (0.0, TAU, true)
    } else {
        (v_lo, (v_hi - v_lo).clamp(1e-4, TAU), false)
    };
    let wrap_u = du > TAU - 0.1;
    let n_u = ((du / TAU) * CIRCLE_SEGMENTS as f64).ceil().clamp(4.0, 32.0) as usize;
    let n_v = ((dv / TAU) * 24.0).ceil().clamp(4.0, 24.0) as usize;

    let nu_pts = if wrap_u { n_u } else { n_u + 1 };
    let nv_pts = if wrap_v { n_v } else { n_v + 1 };
    let mut grid = vec![vec![Vec3::ZERO; nv_pts]; nu_pts];
    for (iu, row) in grid.iter_mut().enumerate() {
        let u = u_lo + du * (iu as f64 / n_u as f64);
        for (iv, slot) in row.iter_mut().enumerate() {
            let v = v_start + dv * (iv as f64 / n_v as f64);
            *slot = torus_pt_and_n(u, v).0;
        }
    }
    for iu in 0..n_u {
        let iun = if wrap_u { (iu + 1) % n_u } else { iu + 1 };
        let u_mid = u_lo + du * ((iu as f64 + 0.5) / n_u as f64);
        for iv in 0..n_v {
            let ivn = if wrap_v { (iv + 1) % n_v } else { iv + 1 };
            let v_mid = v_start + dv * ((iv as f64 + 0.5) / n_v as f64);
            let n_out = torus_pt_and_n(u_mid, v_mid).1;
            let target_n = if same_sense { n_out } else { -n_out };
            let a = grid[iu][iv];
            let b = grid[iun][iv];
            let c = grid[iun][ivn];
            let d = grid[iu][ivn];
            push_oriented_tri(out_tris, a, b, c, target_n);
            push_oriented_tri(out_tris, a, c, d, target_n);
        }
    }

    Ok(())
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

    #[test]
    fn test_step_ap242_curved_surfaces_cone_sphere_torus_watertight_and_exact() {
        // 1. Conical frustum: r_bot = 20 mm (z=0), r_top = 10 mm (z=30 mm), semi_angle = -atan(10/30)
        //    Exact volume = (pi * h / 3) * (R^2 + R*r + r^2)
        //    Exact area   = pi * (R^2 + r^2 + (R + r) * sqrt(h^2 + (R - r)^2))
        let semi_angle = -(10.0_f64 / 30.0_f64).atan();
        let step_cone = format!(
            r#"ISO-10303-21;
HEADER;
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1 = (LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));
#10 = CARTESIAN_POINT('',(0.,0.,0.));
#11 = CARTESIAN_POINT('',(0.,0.,30.));
#12 = CARTESIAN_POINT('',(20.,0.,0.));
#13 = CARTESIAN_POINT('',(10.,0.,30.));
#14 = VERTEX_POINT('',#12);
#15 = VERTEX_POINT('',#13);
#20 = DIRECTION('',(1.,0.,0.));
#21 = DIRECTION('',(0.,0.,1.));
#22 = DIRECTION('',(0.,0.,-1.));
#30 = AXIS2_PLACEMENT_3D('',#10,#21,#20);
#31 = AXIS2_PLACEMENT_3D('',#11,#21,#20);
#32 = AXIS2_PLACEMENT_3D('',#10,#22,#20);
#40 = CONICAL_SURFACE('taper_wall',#30,20.,{semi_angle:.10});
#41 = PLANE('bot_cap',#32);
#42 = PLANE('top_cap',#31);
#50 = CIRCLE('',#30,20.);
#51 = CIRCLE('',#31,10.);
#60 = EDGE_CURVE('',#14,#14,#50,.T.);
#61 = EDGE_CURVE('',#15,#15,#51,.T.);
#70 = ORIENTED_EDGE('',*,*,#60,.T.);
#71 = ORIENTED_EDGE('',*,*,#61,.T.);
#72 = EDGE_LOOP('',(#70));
#73 = EDGE_LOOP('',(#71));
#80 = FACE_OUTER_BOUND('',#72,.T.);
#81 = FACE_OUTER_BOUND('',#73,.T.);
#90 = ADVANCED_FACE('cone_side',(#80,#81),#40,.T.);
#91 = ADVANCED_FACE('bot_cap',(#80),#41,.T.);
#92 = ADVANCED_FACE('top_cap',(#81),#42,.T.);
ENDSEC;
END-ISO-10303-21;"#
        );
        let cone_res = import_step_str(&step_cone).unwrap();
        let cone_audit = cone_res.trimesh.audit();
        assert!(
            cone_audit.is_watertight,
            "STEP conical frustum must be watertight (boundary={}, non_manifold={})",
            cone_audit.boundary_edges, cone_audit.non_manifold_edges
        );
        let (r1, r2, h) = (0.020_f64, 0.010_f64, 0.030_f64);
        let cone_vol_exact = PI * h / 3.0 * (r1 * r1 + r1 * r2 + r2 * r2);
        let cone_area_exact = PI * (r1 * r1 + r2 * r2 + (r1 + r2) * h.hypot(r1 - r2));
        let cone_vol_err = (cone_audit.signed_volume - cone_vol_exact).abs() / cone_vol_exact;
        let cone_area_err = (cone_audit.surface_area - cone_area_exact).abs() / cone_area_exact;
        assert!(cone_vol_err < 0.02, "Cone vol err {:.2}%", cone_vol_err * 100.0);
        assert!(cone_area_err < 0.02, "Cone area err {:.2}%", cone_area_err * 100.0);

        // 2. Hemispherical dome (R = 25 mm) closed by planar base at z=0
        //    Exact volume = (2/3) * pi * R^3; exact area = 3 * pi * R^2
        let step_dome = r#"ISO-10303-21;
HEADER;
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1 = (LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));
#10 = CARTESIAN_POINT('',(0.,0.,0.));
#11 = CARTESIAN_POINT('',(25.,0.,0.));
#12 = VERTEX_POINT('',#11);
#20 = DIRECTION('',(1.,0.,0.));
#21 = DIRECTION('',(0.,0.,1.));
#22 = DIRECTION('',(0.,0.,-1.));
#30 = AXIS2_PLACEMENT_3D('',#10,#21,#20);
#31 = AXIS2_PLACEMENT_3D('',#10,#22,#20);
#40 = SPHERICAL_SURFACE('dome',#30,25.);
#41 = PLANE('base',#31);
#50 = CIRCLE('',#30,25.);
#60 = EDGE_CURVE('',#12,#12,#50,.T.);
#70 = ORIENTED_EDGE('',*,*,#60,.T.);
#71 = EDGE_LOOP('',(#70));
#80 = FACE_OUTER_BOUND('',#71,.T.);
#90 = ADVANCED_FACE('dome',(#80),#40,.T.);
#91 = ADVANCED_FACE('base',(#80),#41,.T.);
ENDSEC;
END-ISO-10303-21;"#;
        let dome_res = import_step_str(step_dome).unwrap();
        let dome_audit = dome_res.trimesh.audit();
        assert!(
            dome_audit.is_watertight,
            "STEP hemispherical dome must be watertight (boundary={}, non_manifold={})",
            dome_audit.boundary_edges, dome_audit.non_manifold_edges
        );
        let rs = 0.025_f64;
        let dome_vol_exact = (2.0 / 3.0) * PI * rs.powi(3);
        let dome_area_exact = 3.0 * PI * rs * rs;
        let dome_vol_err = (dome_audit.signed_volume - dome_vol_exact).abs() / dome_vol_exact;
        let dome_area_err = (dome_audit.surface_area - dome_area_exact).abs() / dome_area_exact;
        assert!(dome_vol_err < 0.02, "Dome vol err {:.2}%", dome_vol_err * 100.0);
        assert!(dome_area_err < 0.02, "Dome area err {:.2}%", dome_area_err * 100.0);

        // 3. Full Toroidal Ring (R_major = 40 mm, r_minor = 10 mm)
        //    Exact volume = 2 * pi^2 * R * r^2; exact area = 4 * pi^2 * R * r
        let step_torus = r#"ISO-10303-21;
HEADER;
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1 = (LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));
#10 = CARTESIAN_POINT('',(0.,0.,0.));
#20 = DIRECTION('',(1.,0.,0.));
#21 = DIRECTION('',(0.,0.,1.));
#30 = AXIS2_PLACEMENT_3D('',#10,#21,#20);
#40 = TOROIDAL_SURFACE('torus_ring',#30,40.,10.);
#90 = ADVANCED_FACE('torus_ring',(),#40,.T.);
ENDSEC;
END-ISO-10303-21;"#;
        let torus_res = import_step_str(step_torus).unwrap();
        let torus_audit = torus_res.trimesh.audit();
        assert!(
            torus_audit.is_watertight,
            "STEP toroidal ring must be watertight (boundary={}, non_manifold={})",
            torus_audit.boundary_edges, torus_audit.non_manifold_edges
        );
        let (rmaj, rmin) = (0.040_f64, 0.010_f64);
        let torus_vol_exact = 2.0 * PI * PI * rmaj * rmin * rmin;
        let torus_area_exact = 4.0 * PI * PI * rmaj * rmin;
        let torus_vol_err = (torus_audit.signed_volume - torus_vol_exact).abs() / torus_vol_exact;
        let torus_area_err = (torus_audit.surface_area - torus_area_exact).abs() / torus_area_exact;
        assert!(torus_vol_err < 0.02, "Torus vol err {:.2}%", torus_vol_err * 100.0);
        assert!(torus_area_err < 0.02, "Torus area err {:.2}%", torus_area_err * 100.0);
    }
}
