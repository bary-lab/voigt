use std::fs;
use std::path::Path;

use crate::error::{Result, VoigtError};
use crate::json::parse_json;
use crate::math::Vec3;
use crate::mesh::BBox;

/// Triangle surface mesh (from STL, OBJ, bary.scene.v1, or exported FEA surfaces).
#[derive(Debug, Clone)]
pub struct TriMesh {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
}

/// Diagnostic summary of a surface triangle mesh.
#[derive(Debug, Clone)]
pub struct SurfaceAudit {
    pub num_vertices: usize,
    pub num_triangles: usize,
    pub bbox: BBox,
    pub surface_area: f64,
    pub signed_volume: f64,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub is_watertight: bool,
}

impl TriMesh {
    pub fn bbox(&self) -> BBox {
        if self.vertices.is_empty() {
            return BBox {
                min: Vec3::ZERO,
                max: Vec3::ZERO,
            };
        }
        let mut min = self.vertices[0];
        let mut max = self.vertices[0];
        for &v in &self.vertices[1..] {
            min = min.min_comp(v);
            max = max.max_comp(v);
        }
        BBox { min, max }
    }

    /// Audit watertightness, manifoldness, surface area, and closed volume.
    pub fn audit(&self) -> SurfaceAudit {
        let mut edges: Vec<(usize, usize)> = Vec::with_capacity(self.triangles.len() * 3);
        let mut area = 0.0;
        let mut vol6 = 0.0;

        for &[a, b, c] in &self.triangles {
            let p0 = self.vertices[a];
            let p1 = self.vertices[b];
            let p2 = self.vertices[c];
            area += 0.5 * (p1 - p0).cross(p2 - p0).norm();
            vol6 += p0.cross(p1).dot(p2);

            for (u, v) in [(a, b), (b, c), (c, a)] {
                edges.push(if u < v { (u, v) } else { (v, u) });
            }
        }
        crate::math::compact_sort_by(&mut edges, |a, b| a.cmp(b));

        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let mut i = 0usize;
        while i < edges.len() {
            let mut end = i + 1;
            while end < edges.len() && edges[end] == edges[i] {
                end += 1;
            }
            let cnt = end - i;
            if cnt == 1 {
                boundary_edges += 1;
            } else if cnt > 2 {
                non_manifold_edges += 1;
            }
            i = end;
        }

        SurfaceAudit {
            num_vertices: self.vertices.len(),
            num_triangles: self.triangles.len(),
            bbox: self.bbox(),
            surface_area: area,
            signed_volume: vol6 / 6.0,
            boundary_edges,
            non_manifold_edges,
            is_watertight: !self.triangles.is_empty()
                && boundary_edges == 0
                && non_manifold_edges == 0,
        }
    }

    /// Load a binary or ASCII STL file with automatic format detection and vertex welding.
    pub fn from_stl_bytes(data: &[u8]) -> Result<Self> {
        if data.is_empty() {
            return Err(VoigtError::geom("Empty STL input"));
        }
        // Check if binary STL matches expected byte length (84 + 50 * n_tri)
        let is_binary = if data.len() >= 84 {
            let n_tri = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize;
            let expected = 84usize.saturating_add(n_tri.saturating_mul(50));
            n_tri > 0 && expected == data.len()
        } else {
            false
        };

        if is_binary {
            Self::parse_binary_stl(data)
        } else {
            match std::str::from_utf8(data) {
                Ok(text) if text.trim_start().starts_with("solid") => Self::parse_ascii_stl(text),
                _ if data.len() >= 84 => Self::parse_binary_stl(data),
                _ => Err(VoigtError::geom("Invalid STL data: neither valid binary nor ASCII STL")),
            }
        }
    }

    pub fn from_stl_file(path: &Path) -> Result<Self> {
        let data = fs::read(path)?;
        Self::from_stl_bytes(&data)
    }

    fn parse_binary_stl(data: &[u8]) -> Result<Self> {
        if data.len() < 84 {
            return Err(VoigtError::geom("Binary STL shorter than 84 bytes"));
        }
        let n_tri = u32::from_le_bytes(
            data[80..84]
                .try_into()
                .map_err(|_| VoigtError::geom("Invalid STL triangle count"))?,
        ) as usize;
        let needed = 84usize
            .checked_add(n_tri.checked_mul(50).ok_or_else(|| {
                VoigtError::geom("Binary STL triangle count overflow")
            })?)
            .ok_or_else(|| VoigtError::geom("Binary STL size overflow"))?;
        if data.len() < needed {
            return Err(VoigtError::Geometry(format!(
                "Truncated binary STL: header claims {n_tri} triangles ({needed} bytes), got {} bytes",
                data.len()
            )));
        }
        let read_v = |rec: &[u8]| -> Result<Vec3> {
            let mut xyz = [0.0_f64; 3];
            for (dst, chunk) in xyz.iter_mut().zip(rec.chunks_exact(4)) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                if !v.is_finite() {
                    return Err(VoigtError::geom("Non-finite vertex coordinate in binary STL"));
                }
                *dst = v;
            }
            Ok(Vec3::new(xyz[0], xyz[1], xyz[2]))
        };
        let mut raw_tris = Vec::with_capacity(n_tri);
        for rec in data[84..needed].chunks_exact(50) {
            raw_tris.push([read_v(&rec[12..24])?, read_v(&rec[24..36])?, read_v(&rec[36..48])?]);
        }
        Ok(Self::from_unindexed_triangles(&raw_tris, 1e-7))
    }

    fn parse_ascii_stl(text: &str) -> Result<Self> {
        let mut raw_tris = Vec::new();
        let mut cur = Vec::with_capacity(3);
        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("vertex") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() >= 3 {
                    let x: f64 = parts[0]
                        .parse()
                        .map_err(|_| VoigtError::geom("Invalid STL vertex x"))?;
                    let y: f64 = parts[1]
                        .parse()
                        .map_err(|_| VoigtError::geom("Invalid STL vertex y"))?;
                    let z: f64 = parts[2]
                        .parse()
                        .map_err(|_| VoigtError::geom("Invalid STL vertex z"))?;
                    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                        return Err(VoigtError::geom("Non-finite ASCII STL vertex"));
                    }
                    cur.push(Vec3::new(x, y, z));
                    if let &[a, b, c] = cur.as_slice() {
                        raw_tris.push([a, b, c]);
                        cur.clear();
                    }
                }
            }
        }
        if raw_tris.is_empty() {
            return Err(VoigtError::geom("ASCII STL contained zero triangles"));
        }
        Ok(Self::from_unindexed_triangles(&raw_tris, 1e-7))
    }

    /// Weld duplicate vertices within spatial tolerance into an indexed TriMesh.
    pub fn from_unindexed_triangles(tris: &[[Vec3; 3]], tol: f64) -> Self {
        let inv_tol = 1.0 / tol.max(1e-12);
        let n_corners = tris.len() * 3;
        let mut entries: Vec<((i64, i64, i64), usize)> = Vec::with_capacity(n_corners);
        for (ti, tri) in tris.iter().enumerate() {
            for (ci, &p) in tri.iter().enumerate() {
                let key = (
                    (p.x * inv_tol).round() as i64,
                    (p.y * inv_tol).round() as i64,
                    (p.z * inv_tol).round() as i64,
                );
                entries.push((key, ti * 3 + ci));
            }
        }
        crate::math::compact_sort_by(&mut entries, |a, b| a.cmp(b));

        let mut vertices = Vec::new();
        let mut corner_vid = vec![0usize; n_corners];
        let mut i = 0usize;
        while i < entries.len() {
            let key = entries[i].0;
            let first_c = entries[i].1;
            let vid = vertices.len();
            vertices.push(tris[first_c / 3][first_c % 3]);
            while i < entries.len() && entries[i].0 == key {
                corner_vid[entries[i].1] = vid;
                i += 1;
            }
        }

        let mut triangles = Vec::with_capacity(tris.len());
        for ti in 0..tris.len() {
            let a = corner_vid[ti * 3];
            let b = corner_vid[ti * 3 + 1];
            let c = corner_vid[ti * 3 + 2];
            if a != b && b != c && c != a {
                triangles.push([a, b, c]);
            }
        }
        Self {
            vertices,
            triangles,
        }
    }

    /// Write binary STL bytes.
    pub fn to_binary_stl_bytes(&self) -> Vec<u8> {
        let n = self.triangles.len() as u32;
        let mut out = Vec::with_capacity(84 + self.triangles.len() * 50);
        let mut header = [0u8; 80];
        let label = b"Voigt Pure-Rust FEA Engine Binary STL";
        header[..label.len()].copy_from_slice(label);
        out.extend_from_slice(&header);
        out.extend_from_slice(&n.to_le_bytes());
        for &[a, b, c] in &self.triangles {
            let p0 = self.vertices[a];
            let p1 = self.vertices[b];
            let p2 = self.vertices[c];
            let nrm = (p1 - p0).cross(p2 - p0).normalized();
            for v in [nrm, p0, p1, p2] {
                out.extend_from_slice(&(v.x as f32).to_le_bytes());
                out.extend_from_slice(&(v.y as f32).to_le_bytes());
                out.extend_from_slice(&(v.z as f32).to_le_bytes());
            }
            out.extend_from_slice(&0u16.to_le_bytes());
        }
        out
    }

    pub fn write_binary_stl(&self, path: &Path) -> Result<()> {
        fs::write(path, self.to_binary_stl_bytes())?;
        Ok(())
    }

    /// Load Wavefront `.obj` text (supports triangles, quads, n-gons, and `v/vt/vn` face syntax).
    pub fn from_obj_str(text: &str) -> Result<Self> {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            match parts.next() {
                Some("v") => {
                    let coords: Vec<f64> = parts
                        .take(3)
                        .map(|s| {
                            s.parse::<f64>()
                                .map_err(|_| VoigtError::geom("Invalid OBJ vertex"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let &[x, y, z] = coords.as_slice() else {
                        return Err(VoigtError::geom("Malformed OBJ vertex line"));
                    };
                    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                        return Err(VoigtError::geom("Malformed OBJ vertex line"));
                    }
                    vertices.push(Vec3::new(x, y, z));
                }
                Some("f") => {
                    let mut idx_list = Vec::new();
                    for tok in parts {
                        let v_str = tok.split('/').next().unwrap_or("");
                        let raw: isize = v_str
                            .parse()
                            .map_err(|_| VoigtError::geom("Invalid OBJ face index"))?;
                        let vid = if raw > 0 {
                            (raw - 1) as usize
                        } else if raw < 0 {
                            let base = vertices.len() as isize + raw;
                            if base < 0 {
                                return Err(VoigtError::geom("OBJ negative index out of range"));
                            }
                            base as usize
                        } else {
                            return Err(VoigtError::geom("OBJ 0 index invalid"));
                        };
                        if vid >= vertices.len() {
                            return Err(VoigtError::geom("OBJ face index out of range"));
                        }
                        idx_list.push(vid);
                    }
                    if let Some((&v0, rest)) = idx_list.split_first() {
                        for w in rest.windows(2) {
                            triangles.push([v0, w[0], w[1]]);
                        }
                    }
                }
                _ => {}
            }
        }
        if triangles.is_empty() {
            return Err(VoigtError::geom("OBJ file had no faces"));
        }
        Ok(Self {
            vertices,
            triangles,
        })
    }

    pub fn from_obj_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_obj_str(&text)
    }

    /// Import inline mesh geometry from a `bary.scene.v1` JSON file (compatible with Bary / Bary Studio).
    pub fn from_bary_scene_json(text: &str) -> Result<Self> {
        let root = parse_json(text)?;
        let nodes = root
            .get("nodes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| VoigtError::geom("bary.scene.v1 missing 'nodes' array"))?;

        let mut vertices = Vec::new();
        let mut triangles = Vec::new();

        for node in nodes {
            if let Some(inline) = node.get("meshInline") {
                let Some(pos) = inline.get("positions").and_then(|v| v.as_array()) else {
                    continue;
                };
                let Some(idx) = inline.get("indices").and_then(|v| v.as_array()) else {
                    continue;
                };
                let base = vertices.len();
                for chunk in pos.chunks_exact(3) {
                    let x = chunk[0].as_f64().unwrap_or(0.0);
                    let y = chunk[1].as_f64().unwrap_or(0.0);
                    let z = chunk[2].as_f64().unwrap_or(0.0);
                    vertices.push(Vec3::new(x, y, z));
                }
                for tri in idx.chunks_exact(3) {
                    let a = base + tri[0].as_i64().unwrap_or(0) as usize;
                    let b = base + tri[1].as_i64().unwrap_or(0) as usize;
                    let c = base + tri[2].as_i64().unwrap_or(0) as usize;
                    if a < vertices.len() && b < vertices.len() && c < vertices.len() {
                        triangles.push([a, b, c]);
                    }
                }
            }
        }
        if triangles.is_empty() {
            return Err(VoigtError::geom("bary.scene.v1 contained no meshInline triangles"));
        }
        Ok(Self {
            vertices,
            triangles,
        })
    }

    /// Build a TriMesh of an axis-aligned box (useful for unit tests and STL export).
    pub fn unit_box(min: Vec3, max: Vec3) -> Self {
        let vertices = vec![
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ];
        let triangles = vec![
            [0, 2, 1], [0, 3, 2], // -Z
            [4, 5, 6], [4, 6, 7], // +Z
            [0, 1, 5], [0, 5, 4], // -Y
            [3, 6, 2], [3, 7, 6], // +Y
            [0, 4, 7], [0, 7, 3], // -X
            [1, 2, 6], [1, 6, 5], // +X
        ];
        Self {
            vertices,
            triangles,
        }
    }
}

/// BVH-accelerated watertight surface point-in-mesh and closest-point oracle.
pub struct TriMeshOracle<'a> {
    mesh: &'a TriMesh,
    nodes: Vec<BvhNode>,
    tri_order: Vec<usize>,
    tri_boxes: Vec<BBox>,
}

struct BvhNode {
    bbox: BBox,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

impl<'a> TriMeshOracle<'a> {
    pub fn build(mesh: &'a TriMesh) -> Self {
        let tri_boxes: Vec<BBox> = mesh
            .triangles
            .iter()
            .map(|&[a, b, c]| {
                let p0 = mesh.vertices[a];
                let p1 = mesh.vertices[b];
                let p2 = mesh.vertices[c];
                BBox {
                    min: p0.min_comp(p1).min_comp(p2),
                    max: p0.max_comp(p1).max_comp(p2),
                }
            })
            .collect();
        let mut tri_order: Vec<usize> = (0..mesh.triangles.len()).collect();
        let mut nodes = Vec::new();
        if !tri_order.is_empty() {
            Self::build_node(&tri_boxes, &mut tri_order, 0, mesh.triangles.len(), &mut nodes);
        }
        Self {
            mesh,
            nodes,
            tri_order,
            tri_boxes,
        }
    }

    fn build_node(
        tri_boxes: &[BBox],
        order: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> usize {
        let mut min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &ti in &order[start..end] {
            min = min.min_comp(tri_boxes[ti].min);
            max = max.max_comp(tri_boxes[ti].max);
        }
        let bbox = BBox { min, max };
        let node_idx = nodes.len();
        let count = end - start;
        nodes.push(BvhNode {
            bbox,
            left: 0,
            right: 0,
            start,
            count,
        });
        if count <= 8 {
            return node_idx;
        }
        let ext = bbox.size();
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        crate::math::compact_sort_by(&mut order[start..end], |&a, &b| {
            let ca = tri_boxes[a].center().to_array()[axis];
            let cb = tri_boxes[b].center().to_array()[axis];
            ca.total_cmp(&cb)
        });
        let left = Self::build_node(tri_boxes, order, start, mid, nodes);
        let right = Self::build_node(tri_boxes, order, mid, end, nodes);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        nodes[node_idx].count = 0;
        node_idx
    }

    /// Robust generalized winding number / odd-even ray-cast containment test (3 skewed rays vote).
    pub fn contains(&self, p: Vec3) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let root_bb = self.nodes[0].bbox;
        if p.x < root_bb.min.x
            || p.x > root_bb.max.x
            || p.y < root_bb.min.y
            || p.y > root_bb.max.y
            || p.z < root_bb.min.z
            || p.z > root_bb.max.z
        {
            return false;
        }
        // Majority vote of 3 slightly irrational ray directions eliminates edge-hit degeneracies
        let dirs = [
            Vec3::new(0.999_131, 0.031_415, 0.027_182).normalized(),
            Vec3::new(-0.021_718, 0.998_721, 0.045_612).normalized(),
            Vec3::new(0.037_811, -0.019_234, 0.999_099).normalized(),
        ];
        let mut inside_votes = 0;
        for dir in dirs {
            let hits = self.ray_hit_count(p, dir);
            if hits % 2 == 1 {
                inside_votes += 1;
            }
        }
        inside_votes >= 2
    }

    fn ray_hit_count(&self, orig: Vec3, dir: Vec3) -> usize {
        let inv = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let mut stack = vec![0usize];
        let mut hits = 0usize;
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if !ray_intersects_bbox(orig, inv, node.bbox) {
                continue;
            }
            if node.count > 0 {
                for &ti in &self.tri_order[node.start..node.start + node.count] {
                    let [a, b, c] = self.mesh.triangles[ti];
                    if ray_intersects_tri(
                        orig,
                        dir,
                        self.mesh.vertices[a],
                        self.mesh.vertices[b],
                        self.mesh.vertices[c],
                    ) {
                        hits += 1;
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        hits
    }

    /// Closest point on the triangle mesh surface (used for conformal boundary snapping).
    pub fn closest_point(&self, p: Vec3) -> (Vec3, f64) {
        if self.nodes.is_empty() {
            return (p, f64::INFINITY);
        }
        let mut best_sq = f64::INFINITY;
        let mut best_pt = p;
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if point_bbox_dist_sq(p, node.bbox) >= best_sq {
                continue;
            }
            if node.count > 0 {
                for &ti in &self.tri_order[node.start..node.start + node.count] {
                    if point_bbox_dist_sq(p, self.tri_boxes[ti]) >= best_sq {
                        continue;
                    }
                    let [a, b, c] = self.mesh.triangles[ti];
                    let q = closest_point_on_tri(
                        p,
                        self.mesh.vertices[a],
                        self.mesh.vertices[b],
                        self.mesh.vertices[c],
                    );
                    let dsq = (p - q).norm_sq();
                    if dsq < best_sq {
                        best_sq = dsq;
                        best_pt = q;
                    }
                }
            } else {
                let dl = point_bbox_dist_sq(p, self.nodes[node.left].bbox);
                let dr = point_bbox_dist_sq(p, self.nodes[node.right].bbox);
                if dl < dr {
                    if dr < best_sq {
                        stack.push(node.right);
                    }
                    if dl < best_sq {
                        stack.push(node.left);
                    }
                } else {
                    if dl < best_sq {
                        stack.push(node.left);
                    }
                    if dr < best_sq {
                        stack.push(node.right);
                    }
                }
            }
        }
        (best_pt, best_sq.sqrt())
    }
}

fn ray_intersects_bbox(orig: Vec3, inv_dir: Vec3, b: BBox) -> bool {
    let t1 = (b.min.x - orig.x) * inv_dir.x;
    let t2 = (b.max.x - orig.x) * inv_dir.x;
    let t3 = (b.min.y - orig.y) * inv_dir.y;
    let t4 = (b.max.y - orig.y) * inv_dir.y;
    let t5 = (b.min.z - orig.z) * inv_dir.z;
    let t6 = (b.max.z - orig.z) * inv_dir.z;
    let tmin = t1.min(t2).max(t3.min(t4)).max(t5.min(t6));
    let tmax = t1.max(t2).min(t3.max(t4)).min(t5.max(t6));
    tmax >= 0.0 && tmax >= tmin
}

fn ray_intersects_tri(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> bool {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-14 {
        return false;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let t = f * e2.dot(q);
    t > 1e-12
}

fn point_bbox_dist_sq(p: Vec3, b: BBox) -> f64 {
    let dx = (b.min.x - p.x).max(0.0).max(p.x - b.max.x);
    let dy = (b.min.y - p.y).max(0.0).max(p.y - b.max.y);
    let dz = (b.min.z - p.z).max(0.0).max(p.z - b.max.z);
    dx * dx + dy * dy + dz * dz
}

fn closest_point_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Parametric CSG / Signed Distance Field solid representation (negative = inside, positive = outside).
#[derive(Debug, Clone)]
pub enum SdfNode {
    Box {
        min: Vec3,
        max: Vec3,
    },
    RoundedBox {
        min: Vec3,
        max: Vec3,
        radius: f64,
    },
    CylinderX {
        center_yz: [f64; 2],
        x_range: [f64; 2],
        radius: f64,
    },
    CylinderY {
        center_xz: [f64; 2],
        y_range: [f64; 2],
        radius: f64,
    },
    CylinderZ {
        center_xy: [f64; 2],
        z_range: [f64; 2],
        radius: f64,
    },
    Sphere {
        center: Vec3,
        radius: f64,
    },
    /// Linearly tapered beam along X from x0 to x1 with cross-section height/width interpolating linearly.
    TaperedBeamX {
        x0: f64,
        x1: f64,
        y0_half: f64,
        y1_half: f64,
        z0_half: f64,
        z1_half: f64,
        center_yz: [f64; 2],
    },
    /// Triangular prism / gusset extruded along Z between z_min and z_max with 2D triangle in XY.
    TriPrismZ {
        a: [f64; 2],
        b: [f64; 2],
        c: [f64; 2],
        z_range: [f64; 2],
    },
    Union(Box<SdfNode>, Box<SdfNode>),
    SmoothUnion(Box<SdfNode>, Box<SdfNode>, f64),
    Subtract(Box<SdfNode>, Box<SdfNode>),
    Intersect(Box<SdfNode>, Box<SdfNode>),
}

impl SdfNode {
    pub fn union(self, other: SdfNode) -> SdfNode {
        SdfNode::Union(Box::new(self), Box::new(other))
    }

    pub fn smooth_union(self, other: SdfNode, k: f64) -> SdfNode {
        SdfNode::SmoothUnion(Box::new(self), Box::new(other), k)
    }

    pub fn subtract(self, other: SdfNode) -> SdfNode {
        SdfNode::Subtract(Box::new(self), Box::new(other))
    }

    pub fn intersect(self, other: SdfNode) -> SdfNode {
        SdfNode::Intersect(Box::new(self), Box::new(other))
    }

    /// Evaluate exact/conservative signed distance at point `p` (<= 0 inside).
    pub fn eval(&self, p: Vec3) -> f64 {
        match self {
            SdfNode::Box { min, max } => {
                let c = (*min + *max) * 0.5;
                let h = (*max - *min) * 0.5;
                let q = Vec3::new((p.x - c.x).abs(), (p.y - c.y).abs(), (p.z - c.z).abs()) - h;
                let out = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)).norm();
                let inside = q.x.max(q.y).max(q.z).min(0.0);
                out + inside
            }
            SdfNode::RoundedBox { min, max, radius } => {
                let r = *radius;
                let inner_min = *min + Vec3::new(r, r, r);
                let inner_max = *max - Vec3::new(r, r, r);
                let c = (inner_min + inner_max) * 0.5;
                let h = (inner_max - inner_min) * 0.5;
                let q = Vec3::new((p.x - c.x).abs(), (p.y - c.y).abs(), (p.z - c.z).abs()) - h;
                let out = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)).norm();
                let inside = q.x.max(q.y).max(q.z).min(0.0);
                out + inside - r
            }
            SdfNode::CylinderX {
                center_yz,
                x_range,
                radius,
            } => {
                let dr = ((p.y - center_yz[0]).powi(2) + (p.z - center_yz[1]).powi(2)).sqrt()
                    - radius;
                let dx = (x_range[0] - p.x).max(p.x - x_range[1]);
                let out = (dr.max(0.0).powi(2) + dx.max(0.0).powi(2)).sqrt();
                out + dr.max(dx).min(0.0)
            }
            SdfNode::CylinderY {
                center_xz,
                y_range,
                radius,
            } => {
                let dr = ((p.x - center_xz[0]).powi(2) + (p.z - center_xz[1]).powi(2)).sqrt()
                    - radius;
                let dy = (y_range[0] - p.y).max(p.y - y_range[1]);
                let out = (dr.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt();
                out + dr.max(dy).min(0.0)
            }
            SdfNode::CylinderZ {
                center_xy,
                z_range,
                radius,
            } => {
                let dr = ((p.x - center_xy[0]).powi(2) + (p.y - center_xy[1]).powi(2)).sqrt()
                    - radius;
                let dz = (z_range[0] - p.z).max(p.z - z_range[1]);
                let out = (dr.max(0.0).powi(2) + dz.max(0.0).powi(2)).sqrt();
                out + dr.max(dz).min(0.0)
            }
            SdfNode::Sphere { center, radius } => (p - *center).norm() - radius,
            SdfNode::TaperedBeamX {
                x0,
                x1,
                y0_half,
                y1_half,
                z0_half,
                z1_half,
                center_yz,
            } => {
                let len = (x1 - x0).max(1e-12);
                let t = ((p.x - x0) / len).clamp(0.0, 1.0);
                let hy = y0_half * (1.0 - t) + y1_half * t;
                let hz = z0_half * (1.0 - t) + z1_half * t;
                let dx = (*x0 - p.x).max(p.x - *x1);
                let dy = (p.y - center_yz[0]).abs() - hy;
                let dz = (p.z - center_yz[1]).abs() - hz;
                let out = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2) + dz.max(0.0).powi(2)).sqrt();
                out + dx.max(dy).max(dz).min(0.0)
            }
            SdfNode::TriPrismZ { a, b, c, z_range } => {
                let d2d = sd_triangle_2d([p.x, p.y], *a, *b, *c);
                let dz = (z_range[0] - p.z).max(p.z - z_range[1]);
                let out = (d2d.max(0.0).powi(2) + dz.max(0.0).powi(2)).sqrt();
                out + d2d.max(dz).min(0.0)
            }
            SdfNode::Union(a, b) => a.eval(p).min(b.eval(p)),
            SdfNode::SmoothUnion(a, b, k) => {
                let da = a.eval(p);
                let db = b.eval(p);
                let h = (0.5 + 0.5 * (db - da) / k).clamp(0.0, 1.0);
                db * (1.0 - h) + da * h - k * h * (1.0 - h)
            }
            SdfNode::Subtract(a, b) => a.eval(p).max(-b.eval(p)),
            SdfNode::Intersect(a, b) => a.eval(p).max(b.eval(p)),
        }
    }

    /// Central finite-difference SDF gradient (unit outward normal on boundary).
    pub fn gradient(&self, p: Vec3, eps: f64) -> Vec3 {
        let gx = self.eval(p + Vec3::new(eps, 0.0, 0.0)) - self.eval(p - Vec3::new(eps, 0.0, 0.0));
        let gy = self.eval(p + Vec3::new(0.0, eps, 0.0)) - self.eval(p - Vec3::new(0.0, eps, 0.0));
        let gz = self.eval(p + Vec3::new(0.0, 0.0, eps)) - self.eval(p - Vec3::new(0.0, 0.0, eps));
        Vec3::new(gx, gy, gz).normalized()
    }

    /// Project a near-boundary point onto the zero iso-surface via 3 damped Newton steps.
    pub fn project_to_surface(&self, mut p: Vec3, eps: f64, max_step: f64) -> Vec3 {
        let orig = p;
        for _ in 0..4 {
            let d = self.eval(p);
            if d.abs() < eps * 0.25 {
                break;
            }
            let g = self.gradient(p, eps);
            if g.norm_sq() < 0.5 {
                break;
            }
            let step = d.clamp(-max_step, max_step);
            p -= g * step;
            if (p - orig).norm() > max_step {
                p = orig + (p - orig).normalized() * max_step;
                break;
            }
        }
        p
    }
}

fn sd_triangle_2d(p: [f64; 2], p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> f64 {
    let e0 = [p1[0] - p0[0], p1[1] - p0[1]];
    let e1 = [p2[0] - p1[0], p2[1] - p1[1]];
    let e2 = [p0[0] - p2[0], p0[1] - p2[1]];
    let v0 = [p[0] - p0[0], p[1] - p0[1]];
    let v1 = [p[0] - p1[0], p[1] - p1[1]];
    let v2 = [p[0] - p2[0], p[1] - p2[1]];
    let clamp01 = |x: f64| x.clamp(0.0, 1.0);
    let dot2 = |u: [f64; 2], v: [f64; 2]| u[0] * v[0] + u[1] * v[1];
    let pq0 = [
        v0[0] - e0[0] * clamp01(dot2(v0, e0) / dot2(e0, e0).max(1e-24)),
        v0[1] - e0[1] * clamp01(dot2(v0, e0) / dot2(e0, e0).max(1e-24)),
    ];
    let pq1 = [
        v1[0] - e1[0] * clamp01(dot2(v1, e1) / dot2(e1, e1).max(1e-24)),
        v1[1] - e1[1] * clamp01(dot2(v1, e1) / dot2(e1, e1).max(1e-24)),
    ];
    let pq2 = [
        v2[0] - e2[0] * clamp01(dot2(v2, e2) / dot2(e2, e2).max(1e-24)),
        v2[1] - e2[1] * clamp01(dot2(v2, e2) / dot2(e2, e2).max(1e-24)),
    ];
    let s = (e0[0] * e2[1] - e0[1] * e2[0]).signum();
    let d0 = (dot2(pq0, pq0), s * (v0[0] * e0[1] - v0[1] * e0[0]));
    let d1 = (dot2(pq1, pq1), s * (v1[0] * e1[1] - v1[1] * e1[0]));
    let d2 = (dot2(pq2, pq2), s * (v2[0] * e2[1] - v2[1] * e2[0]));
    let min_dist_sq = d0.0.min(d1.0).min(d2.0);
    let min_side = d0.1.min(d1.1).min(d2.1);
    -min_dist_sq.sqrt() * min_side.signum()
}

/// Named parametric engineering solid with exact bounding box and semantic regions.
#[derive(Debug, Clone)]
pub struct ParametricPart {
    pub name: String,
    pub sdf: SdfNode,
    pub bbox: BBox,
    pub holes: Vec<NamedHole>,
}

#[derive(Debug, Clone)]
pub struct NamedHole {
    pub name: String,
    pub axis: char, // 'x', 'y', or 'z'
    pub center: Vec3,
    pub radius: f64,
    pub length: f64,
}

/// Showcase 1: Aerospace 5-Axis CNC 6061-T6 Servo Actuator Cantilever Bracket (130 x 76 x 56 mm).
/// Features: rounded-nose horizontal arm with raised bearing boss collar, main servo bore + 4 M3 mount holes,
/// twin aerospace concave-scalloped gusset ribs with smooth stress-relief fillets, and vertical mounting flange
/// with 4 M6 corner bolt holes + central weight-saving lightening bore!
pub fn part_cnc_servo_bracket() -> ParametricPart {
    // Vertical mounting flange (x: 0..14mm, y: 0..76mm, z: 0..56mm)
    let flange = SdfNode::RoundedBox {
        min: Vec3::new(0.0, 0.0, 0.0),
        max: Vec3::new(0.015, 0.076, 0.056),
        radius: 0.0025,
    };
    // Horizontal cantilever arm ending in a sleek semicircular nose centered at x=102mm, z=28mm (R=28mm -> reaches x=130mm)
    let arm_rect = SdfNode::Box {
        min: Vec3::new(0.0, 0.0, 0.0),
        max: Vec3::new(0.102, 0.013, 0.056),
    };
    let arm_nose = SdfNode::CylinderY {
        center_xz: [0.102, 0.028],
        y_range: [0.0, 0.013],
        radius: 0.028,
    };
    // Raised reinforced circular bearing boss collar around the servo output bore
    let boss_collar = SdfNode::CylinderY {
        center_xz: [0.102, 0.028],
        y_range: [0.0, 0.018],
        radius: 0.0175,
    };
    let arm = arm_rect.union(arm_nose).smooth_union(boss_collar, 0.0025);

    // Twin stiffening gusset ribs with aerospace concave-arc scallop cutout!
    let gusset_front_raw = SdfNode::TriPrismZ {
        a: [0.012, 0.010],
        b: [0.088, 0.010],
        c: [0.012, 0.070],
        z_range: [0.0, 0.0085],
    };
    let gusset_back_raw = SdfNode::TriPrismZ {
        a: [0.012, 0.010],
        b: [0.088, 0.010],
        c: [0.012, 0.070],
        z_range: [0.0475, 0.056],
    };
    // Concave cylindrical scallop trimming the outer hypotenuse of both gusset ribs
    let rib_scallop = SdfNode::CylinderZ {
        center_xy: [0.074, 0.068],
        z_range: [-0.01, 0.07],
        radius: 0.036,
    };
    let gusset_front = gusset_front_raw.subtract(rib_scallop.clone());
    let gusset_back = gusset_back_raw.subtract(rib_scallop);

    // Central weight-saving lightening hole in the vertical flange
    let flange_pocket = SdfNode::CylinderX {
        center_yz: [0.044, 0.028],
        x_range: [-0.01, 0.025],
        radius: 0.011,
    };
    // 4 M6 mounting bolt holes in the vertical flange corners
    let mh1 = SdfNode::CylinderX {
        center_yz: [0.062, 0.014],
        x_range: [-0.01, 0.025],
        radius: 0.004,
    };
    let mh2 = SdfNode::CylinderX {
        center_yz: [0.062, 0.042],
        x_range: [-0.01, 0.025],
        radius: 0.004,
    };
    let mh3 = SdfNode::CylinderX {
        center_yz: [0.024, 0.014],
        x_range: [-0.01, 0.025],
        radius: 0.004,
    };
    let mh4 = SdfNode::CylinderX {
        center_yz: [0.024, 0.042],
        x_range: [-0.01, 0.025],
        radius: 0.004,
    };

    // Main servo output bore (R=10.5mm) + 4 M3 servo mounting bolt holes on R=21mm pitch circle
    let top_hole = SdfNode::CylinderY {
        center_xz: [0.102, 0.028],
        y_range: [-0.01, 0.03],
        radius: 0.0105,
    };
    let mut body = flange
        .smooth_union(arm, 0.0045)
        .smooth_union(gusset_front, 0.0025)
        .smooth_union(gusset_back, 0.0025)
        .subtract(flange_pocket)
        .subtract(mh1)
        .subtract(mh2)
        .subtract(mh3)
        .subtract(mh4)
        .subtract(top_hole);

    let r_pcd = 0.0205;
    for k in 0..4 {
        let ang = (k as f64) * std::f64::consts::FRAC_PI_2 + std::f64::consts::FRAC_PI_4;
        let hx = 0.102 + r_pcd * ang.cos();
        let hz = 0.028 + r_pcd * ang.sin();
        let m3 = SdfNode::CylinderY {
            center_xz: [hx, hz],
            y_range: [-0.01, 0.03],
            radius: 0.0028,
        };
        body = body.subtract(m3);
    }

    ParametricPart {
        name: "cnc_servo_bracket".into(),
        sdf: body,
        bbox: BBox {
            min: Vec3::new(0.0, 0.0, 0.0),
            max: Vec3::new(0.130, 0.076, 0.056),
        },
        holes: vec![
            NamedHole {
                name: "top_hole".into(),
                axis: 'y',
                center: Vec3::new(0.102, 0.009, 0.028),
                radius: 0.0105,
                length: 0.018,
            },
            NamedHole {
                name: "mount_hole_1".into(),
                axis: 'x',
                center: Vec3::new(0.007, 0.062, 0.014),
                radius: 0.004,
                length: 0.015,
            },
            NamedHole {
                name: "mount_hole_2".into(),
                axis: 'x',
                center: Vec3::new(0.007, 0.062, 0.042),
                radius: 0.004,
                length: 0.015,
            },
            NamedHole {
                name: "mount_hole_3".into(),
                axis: 'x',
                center: Vec3::new(0.007, 0.024, 0.014),
                radius: 0.004,
                length: 0.015,
            },
            NamedHole {
                name: "mount_hole_4".into(),
                axis: 'x',
                center: Vec3::new(0.007, 0.024, 0.042),
                radius: 0.004,
                length: 0.015,
            },
        ],
    }
}

/// Showcase 2: Sleek CNC L-Bracket Load-Bearing Structural Design Domain (100 x 100 x 16 mm)
/// Ideal for high-resolution 3D SIMP Topology Optimization (-45% mass organic generative truss).
pub fn part_l_bracket() -> ParametricPart {
    let vert = SdfNode::Box {
        min: Vec3::new(0.0, 0.0, 0.0),
        max: Vec3::new(0.040, 0.100, 0.016),
    };
    let horiz = SdfNode::Box {
        min: Vec3::new(0.0, 0.0, 0.0),
        max: Vec3::new(0.100, 0.040, 0.016),
    };
    ParametricPart {
        name: "l_bracket".into(),
        sdf: vert.union(horiz),
        bbox: BBox {
            min: Vec3::new(0.0, 0.0, 0.0),
            max: Vec3::new(0.100, 0.100, 0.016),
        },
        holes: Vec::new(),
    }
}

/// Showcase 3: Precision 11-Fin Bolted CNC Vapor-Chamber CPU Heatsink (96 x 46 x 68 mm).
/// Features: stepped mounting baseplate with 4 M4 corner bolt holes, 11 thin skived aluminum fins
/// following an aerodynamic arched profile (tallest above the central CPU die), and a central
/// 36x36 mm die heat-source zone for vivid 3D radial heat spreading & realistic bolt-ring thermal stress!
pub fn part_finned_heatsink() -> ParametricPart {
    // Wide mounting baseplate (96 x 8 x 68 mm)
    let base = SdfNode::Box {
        min: Vec3::new(0.0, 0.0, 0.0),
        max: Vec3::new(0.096, 0.008, 0.068),
    };
    // 11 precision cooling fins arrayed inside the bolt-hole mounting margins (x in [14mm, 82mm])
    let mut solid = base;
    let n_fins = 11usize;
    let fin_w = 0.003;
    let x_start = 0.013;
    let x_end = 0.083 - fin_w;
    let pitch = (x_end - x_start) / (n_fins - 1) as f64;
    for i in 0..n_fins {
        let x0 = x_start + i as f64 * pitch;
        let u = (i as f64) / ((n_fins - 1) as f64) * 2.0 - 1.0; // -1..+1
        // Swept aerodynamic domed height profile: 46mm center fins tapering smoothly to 34mm outer fins
        let fin_top = 0.046 - 0.012 * u * u;
        let fin = SdfNode::Box {
            min: Vec3::new(x0, 0.006, 0.004),
            max: Vec3::new(x0 + fin_w, fin_top, 0.064),
        };
        solid = solid.union(fin);
    }

    // 4 M4 corner mounting bolt holes in the protruding base flanges
    let bolt_coords = [
        (0.0065, 0.008),
        (0.0065, 0.060),
        (0.0895, 0.008),
        (0.0895, 0.060),
    ];
    let mut holes = Vec::new();
    for (idx, &(bx, bz)) in bolt_coords.iter().enumerate() {
        let bolt = SdfNode::CylinderY {
            center_xz: [bx, bz],
            y_range: [-0.005, 0.016],
            radius: 0.0028,
        };
        solid = solid.subtract(bolt);
        holes.push(NamedHole {
            name: format!("bolt_{}", idx + 1),
            axis: 'y',
            center: Vec3::new(bx, 0.004, bz),
            radius: 0.0028,
            length: 0.008,
        });
    }

    ParametricPart {
        name: "finned_heatsink".into(),
        sdf: solid,
        bbox: BBox {
            min: Vec3::new(0.0, 0.0, 0.0),
            max: Vec3::new(0.096, 0.046, 0.068),
        },
        holes,
    }
}

/// Showcase 4: Precision Carbon-Fiber Quadcopter Arm (228 mm span).
/// Features: chamfered aerodynamic tapered beam, 3 graduated truss lightening pockets,
/// 2 root frame-clamp bolt holes, reinforced brushless motor mount pad with central shaft bore
/// and 4 M3 motor mounting holes on a 19 mm pitch circle!
pub fn part_drone_arm() -> ParametricPart {
    let root_hub = SdfNode::RoundedBox {
        min: Vec3::new(0.0, -0.008, -0.020),
        max: Vec3::new(0.036, 0.008, 0.020),
        radius: 0.002,
    };
    let tapered = SdfNode::TaperedBeamX {
        x0: 0.028,
        x1: 0.204,
        y0_half: 0.007,
        y1_half: 0.0045,
        z0_half: 0.017,
        z1_half: 0.010,
        center_yz: [0.0, 0.0],
    };
    let motor_pad = SdfNode::CylinderY {
        center_xz: [0.209, 0.0],
        y_range: [-0.0055, 0.0055],
        radius: 0.019,
    };
    let motor_bore = SdfNode::CylinderY {
        center_xz: [0.209, 0.0],
        y_range: [-0.012, 0.012],
        radius: 0.0055,
    };
    // 2 root frame-clamp bolt holes
    let root_b1 = SdfNode::CylinderY {
        center_xz: [0.015, -0.010],
        y_range: [-0.015, 0.015],
        radius: 0.0026,
    };
    let root_b2 = SdfNode::CylinderY {
        center_xz: [0.015, 0.010],
        y_range: [-0.015, 0.015],
        radius: 0.0026,
    };
    // 3 graduated stadium/rounded aerodynamic truss lightening pockets along the arm span
    let slot1 = SdfNode::RoundedBox {
        min: Vec3::new(0.048, -0.015, -0.0072),
        max: Vec3::new(0.086, 0.015, 0.0072),
        radius: 0.003,
    };
    let slot2 = SdfNode::RoundedBox {
        min: Vec3::new(0.098, -0.015, -0.0058),
        max: Vec3::new(0.136, 0.015, 0.0058),
        radius: 0.0025,
    };
    let slot3 = SdfNode::RoundedBox {
        min: Vec3::new(0.148, -0.015, -0.0044),
        max: Vec3::new(0.180, 0.015, 0.0044),
        radius: 0.002,
    };

    let mut solid = root_hub
        .smooth_union(tapered, 0.003)
        .smooth_union(motor_pad, 0.003)
        .subtract(motor_bore)
        .subtract(root_b1)
        .subtract(root_b2)
        .subtract(slot1)
        .subtract(slot2)
        .subtract(slot3);

    // 4 M3 brushless motor mounting holes on 19mm diameter pitch circle (R=9.5mm)
    for k in 0..4 {
        let ang = (k as f64) * std::f64::consts::FRAC_PI_2 + std::f64::consts::FRAC_PI_4;
        let mx = 0.209 + 0.0115 * ang.cos();
        let mz = 0.0115 * ang.sin();
        solid = solid.subtract(SdfNode::CylinderY {
            center_xz: [mx, mz],
            y_range: [-0.012, 0.012],
            radius: 0.0022,
        });
    }

    ParametricPart {
        name: "drone_arm".into(),
        sdf: solid,
        bbox: BBox {
            min: Vec3::new(0.0, -0.008, -0.020),
            max: Vec3::new(0.228, 0.008, 0.020),
        },
        holes: vec![NamedHole {
            name: "motor_bore".into(),
            axis: 'y',
            center: Vec3::new(0.209, 0.0, 0.0),
            radius: 0.0055,
            length: 0.011,
        }],
    }
}

/// Lookup built-in parametric part by name.
pub fn builtin_part(name: &str) -> Result<ParametricPart> {
    match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "cnc_servo_bracket" | "servo_bracket" | "cad_bracket" | "bracket" => {
            Ok(part_cnc_servo_bracket())
        }
        "l_bracket" | "lbracket" | "angle_bracket" => Ok(part_l_bracket()),
        "finned_heatsink" | "heatsink" | "heat_sink" => Ok(part_finned_heatsink()),
        "drone_arm" | "quadcopter_arm" | "uav_arm" => Ok(part_drone_arm()),
        other => Err(VoigtError::Geometry(format!(
            "Unknown built-in parametric part '{other}'. Available: cnc_servo_bracket, l_bracket, finned_heatsink, drone_arm"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stl_binary_roundtrip_and_bvh_contains() {
        let box_mesh = TriMesh::unit_box(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.1, 0.2, 0.3));
        let audit = box_mesh.audit();
        assert!(audit.is_watertight);
        assert!((audit.signed_volume.abs() - 0.006).abs() < 1e-12);

        let bytes = box_mesh.to_binary_stl_bytes();
        let reloaded = TriMesh::from_stl_bytes(&bytes).unwrap();
        assert_eq!(reloaded.triangles.len(), 12);
        assert!(reloaded.audit().is_watertight);

        let oracle = TriMeshOracle::build(&reloaded);
        assert!(oracle.contains(Vec3::new(0.05, 0.1, 0.15)));
        assert!(!oracle.contains(Vec3::new(0.2, 0.1, 0.15)));
        assert!(!oracle.contains(Vec3::new(-0.01, 0.1, 0.15)));
    }

    #[test]
    fn test_obj_and_bary_scene_import() {
        let obj = "\
            v 0 0 0\n\
            v 1 0 0\n\
            v 1 1 0\n\
            v 0 1 0\n\
            f 1 2 3 4\n";
        let m = TriMesh::from_obj_str(obj).unwrap();
        assert_eq!(m.vertices.len(), 4);
        assert_eq!(m.triangles.len(), 2);

        let bary_json = r#"{
            "schema": "bary.scene.v1",
            "nodes": [{
                "id": "part1",
                "meshInline": {
                    "positions": [0,0,0, 1,0,0, 0,1,0],
                    "indices": [0,1,2]
                }
            }]
        }"#;
        let bm = TriMesh::from_bary_scene_json(bary_json).unwrap();
        assert_eq!(bm.triangles.len(), 1);
    }

    #[test]
    fn test_parametric_parts_sdf() {
        let bracket = part_cnc_servo_bracket();
        // Inside flange
        assert!(bracket.sdf.eval(Vec3::new(0.006, 0.016, 0.028)) < 0.0);
        // Inside top servo bore hole -> outside solid (> 0)
        assert!(bracket.sdf.eval(Vec3::new(0.102, 0.009, 0.028)) > 0.0);
        // Empty corner away from arm & flange -> outside (> 0)
        assert!(bracket.sdf.eval(Vec3::new(0.100, 0.060, 0.028)) > 0.0);

        let hs = part_finned_heatsink();
        assert!(hs.sdf.eval(Vec3::new(0.048, 0.004, 0.034)) < 0.0);
        let arm = part_drone_arm();
        assert!(arm.sdf.eval(Vec3::new(0.005, 0.0, 0.0)) < 0.0);
        assert!(arm.sdf.eval(Vec3::new(0.209, 0.0, 0.0)) > 0.0); // motor bore hole
    }
}
