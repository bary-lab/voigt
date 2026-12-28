use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::Vec3;

/// Supported 3D solid finite element types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementKind {
    Tet4,
    Tet10,
    Hex8,
}

/// 3D solid element connectivity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    Tet4([usize; 4]),
    Tet10([usize; 10]),
    Hex8([usize; 8]),
}

impl Element {
    #[inline]
    pub fn kind(&self) -> ElementKind {
        match self {
            Element::Tet4(_) => ElementKind::Tet4,
            Element::Tet10(_) => ElementKind::Tet10,
            Element::Hex8(_) => ElementKind::Hex8,
        }
    }

    #[inline]
    pub fn nodes(&self) -> &[usize] {
        match self {
            Element::Tet4(n) => n,
            Element::Tet10(n) => n,
            Element::Hex8(n) => n,
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes().len()
    }
}

/// Extracted exterior boundary face (triangle or quad) for BCs, rendering, and STL export.
#[derive(Debug, Clone)]
pub struct SurfaceFace {
    /// Vertex node indices ordered counter-clockwise when viewed from outside.
    pub nodes: Vec<usize>,
    /// Parent solid element index.
    pub element_idx: usize,
    /// Outward unit normal.
    pub normal: Vec3,
    /// Surface area [m^2].
    pub area: f64,
    /// Face centroid [m].
    pub centroid: Vec3,
}

/// Axis-aligned bounding box.
#[derive(Debug, Clone, Copy)]
pub struct BBox {
    pub min: Vec3,
    pub max: Vec3,
}

impl BBox {
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn diagonal(&self) -> f64 {
        self.size().norm()
    }
}

/// Quality metrics for a 3D volumetric finite element mesh.
#[derive(Debug, Clone)]
pub struct MeshQuality {
    pub num_nodes: usize,
    pub num_elements: usize,
    pub num_surface_faces: usize,
    pub structural_dofs: usize,
    pub thermal_dofs: usize,
    pub total_volume: f64,
    pub min_jacobian: f64,
    pub min_scaled_jacobian: f64,
    pub avg_scaled_jacobian: f64,
    pub max_aspect_ratio: f64,
    pub degenerate_elements: usize,
    pub bbox: BBox,
}

/// Volumetric 3D finite element mesh.
#[derive(Debug, Clone)]
pub struct VolumeMesh {
    pub nodes: Vec<Vec3>,
    pub elements: Vec<Element>,
    pub surface_faces: Vec<SurfaceFace>,
    /// Optional per-element material density multiplier (used for SIMP topology optimization).
    pub element_densities: Option<Vec<f64>>,
    /// Optional per-element material IDs indexing into `materials` for multi-material assemblies.
    pub material_ids: Option<Vec<usize>>,
    /// Material palette for multi-material assemblies (when empty, solvers use `problem.material`).
    pub materials: Vec<Material>,
}

impl VolumeMesh {
    pub fn new(nodes: Vec<Vec3>, elements: Vec<Element>) -> Self {
        let mut mesh = Self {
            nodes,
            elements,
            surface_faces: Vec::new(),
            element_densities: None,
            material_ids: None,
            materials: Vec::new(),
        };
        mesh.rebuild_surface_faces();
        mesh
    }

    /// Resolve active material for element `ei` (multi-material safe, zero overhead on single-material meshes).
    #[inline]
    pub fn material_for_element<'a>(&'a self, ei: usize, default_mat: &'a Material) -> &'a Material {
        if let Some(ref ids) = self.material_ids {
            if let Some(&mid) = ids.get(ei) {
                if let Some(m) = self.materials.get(mid) {
                    return m;
                }
            }
        }
        default_mat
    }

    /// Resolve material index for element `ei` (0 if single-material).
    #[inline]
    pub fn material_index_for_element(&self, ei: usize) -> usize {
        self.material_ids
            .as_ref()
            .and_then(|ids| ids.get(ei).copied())
            .filter(|&mid| mid < self.materials.len())
            .unwrap_or(0)
    }

    /// True if this mesh has multiple distinct material regions assigned.
    pub fn is_multi_material(&self) -> bool {
        self.material_ids.is_some() && self.materials.len() > 1
    }

    /// Validate all materials in the assembly table (plus `default_mat`).
    pub fn validate_materials(&self, default_mat: &Material) -> Result<()> {
        default_mat.validate()?;
        for m in &self.materials {
            m.validate()?;
        }
        Ok(())
    }

    /// Assign `region_mat` to every element whose centroid falls inside axis-aligned box `[min, max]`.
    /// Returns the number of elements assigned.
    pub fn assign_material_box(
        &mut self,
        min: Vec3,
        max: Vec3,
        default_mat: &Material,
        region_mat: Material,
    ) -> usize {
        if self.materials.is_empty() {
            self.materials.push(default_mat.clone());
        }
        let n_elem = self.elements.len();
        let ids = self.material_ids.get_or_insert_with(|| vec![0usize; n_elem]);
        if ids.len() != n_elem {
            ids.resize(n_elem, 0);
        }
        let mat_idx = self.materials.len();
        self.materials.push(region_mat);
        let lo = min.min_comp(max);
        let hi = min.max_comp(max);
        let mut count = 0usize;
        for (ei, elem) in self.elements.iter().enumerate() {
            let en = elem.nodes();
            let mut c = Vec3::ZERO;
            for &ni in en {
                c += self.nodes[ni];
            }
            c = c * (1.0 / en.len().max(1) as f64);
            if c.x >= lo.x - 1e-9
                && c.x <= hi.x + 1e-9
                && c.y >= lo.y - 1e-9
                && c.y <= hi.y + 1e-9
                && c.z >= lo.z - 1e-9
                && c.z <= hi.z + 1e-9
            {
                ids[ei] = mat_idx;
                count += 1;
            }
        }
        count
    }

    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn num_elements(&self) -> usize {
        self.elements.len()
    }

    pub fn bbox(&self) -> BBox {
        if self.nodes.is_empty() {
            return BBox {
                min: Vec3::ZERO,
                max: Vec3::ZERO,
            };
        }
        let mut min = self.nodes[0];
        let mut max = self.nodes[0];
        for &p in &self.nodes[1..] {
            min = min.min_comp(p);
            max = max.max_comp(p);
        }
        BBox { min, max }
    }

    /// Extract exterior boundary faces by cancelling shared interior faces.
    pub fn rebuild_surface_faces(&mut self) {
        // Key: sorted corner node indices (padded with usize::MAX for 3-node faces -> zero heap Vec keys!)
        let mut raw_faces: Vec<([usize; 4], u8, [usize; 4], usize)> =
            Vec::with_capacity(self.elements.len() * 6);

        // Standard outward-pointing local face definitions:
        // TET4 / TET10 corners: (0,2,1), (0,1,3), (1,2,3), (2,0,3)
        let tet_faces: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        // HEX8 outward faces: -Z, +Z, -Y, +Y, -X, +X
        let hex_faces: [[usize; 4]; 6] = [
            [0, 3, 2, 1], // -Z
            [4, 5, 6, 7], // +Z
            [0, 1, 5, 4], // -Y
            [3, 7, 6, 2], // +Y
            [0, 4, 7, 3], // -X
            [1, 2, 6, 5], // +X
        ];

        for (ei, elem) in self.elements.iter().enumerate() {
            match elem {
                Element::Tet4(n) => {
                    for f in &tet_faces {
                        let ori = [n[f[0]], n[f[1]], n[f[2]], usize::MAX];
                        let mut k3 = [ori[0], ori[1], ori[2]];
                        crate::math::sort3_usize(&mut k3);
                        raw_faces.push(([k3[0], k3[1], k3[2], usize::MAX], 3, ori, ei));
                    }
                }
                Element::Tet10(n) => {
                    for f in &tet_faces {
                        let ori = [n[f[0]], n[f[1]], n[f[2]], usize::MAX];
                        let mut k3 = [ori[0], ori[1], ori[2]];
                        crate::math::sort3_usize(&mut k3);
                        raw_faces.push(([k3[0], k3[1], k3[2], usize::MAX], 3, ori, ei));
                    }
                }
                Element::Hex8(n) => {
                    for f in &hex_faces {
                        let ori: [usize; 4] = std::array::from_fn(|i| n[f[i]]);
                        let mut k4 = ori;
                        crate::math::sort4_usize(&mut k4);
                        raw_faces.push((k4, 4, ori, ei));
                    }
                }
            }
        }

        crate::math::compact_sort_by(&mut raw_faces, |a, b| a.0.cmp(&b.0));

        let mut faces = Vec::new();
        let mut idx = 0usize;
        while idx < raw_faces.len() {
            let mut end = idx + 1;
            while end < raw_faces.len() && raw_faces[end].0 == raw_faces[idx].0 {
                end += 1;
            }
            if end - idx == 1 {
                let (_, len, ori, ei) = raw_faces[idx];
                let mut oriented = ori[..len as usize].to_vec();
                let (mut normal, area, centroid) = compute_face_geom(&self.nodes, &oriented);
                // Ensure outward orientation relative to parent element centroid
                let elem_nodes = self.elements[ei].nodes();
                let mut elem_center = Vec3::ZERO;
                let corner_cnt = match self.elements[ei] {
                    Element::Tet10(_) => 4,
                    _ => elem_nodes.len(),
                };
                for &ni in &elem_nodes[..corner_cnt] {
                    elem_center += self.nodes[ni];
                }
                elem_center = elem_center * (1.0 / corner_cnt as f64);
                if (centroid - elem_center).dot(normal) < 0.0 {
                    oriented.reverse();
                    normal = -normal;
                }
                faces.push(SurfaceFace {
                    nodes: oriented,
                    element_idx: ei,
                    normal,
                    area,
                    centroid,
                });
            }
            idx = end;
        }
        // Deterministic ordering for reproducible reports & renders
        crate::math::compact_sort_by(&mut faces, |a, b| {
            (a.element_idx, a.nodes.first(), a.nodes.get(1))
                .cmp(&(b.element_idx, b.nodes.first(), b.nodes.get(1)))
        });
        self.surface_faces = faces;
    }

    /// Elevate a TET4 mesh into a quadratic TET10 mesh by inserting mid-edge nodes.
    /// Optional `surface_project` callback snaps boundary mid-edge nodes onto curved CAD surfaces!
    pub fn elevate_tet4_to_tet10<F>(&self, mut surface_project: Option<F>) -> Result<VolumeMesh>
    where
        F: FnMut(Vec3) -> Vec3,
    {
        let cb: Option<&mut dyn FnMut(Vec3) -> Vec3> = match surface_project.as_mut() {
            Some(f) => Some(f),
            None => None,
        };
        self.elevate_tet4_to_tet10_dyn(cb)
    }

    #[inline(never)]
    fn elevate_tet4_to_tet10_dyn(
        &self,
        mut surface_project: Option<&mut dyn FnMut(Vec3) -> Vec3>,
    ) -> Result<VolumeMesh> {
        // Identify boundary edges to project curved midpoints when requested
        let mut boundary_edges: Vec<(usize, usize)> = Vec::with_capacity(self.surface_faces.len() * 3);
        for f in &self.surface_faces {
            let k = f.nodes.len();
            for i in 0..k {
                let a = f.nodes[i];
                let b = f.nodes[(i + 1) % k];
                boundary_edges.push(if a < b { (a, b) } else { (b, a) });
            }
        }
        crate::math::compact_sort_by(&mut boundary_edges, |a, b| a.cmp(b));
        boundary_edges.dedup();

        // Collect all unique TET4 edges in one sorted pass (zero HashMap!)
        let mut unique_edges: Vec<(usize, usize)> = Vec::with_capacity(self.elements.len() * 6);
        let norm_edge = |a: usize, b: usize| if a < b { (a, b) } else { (b, a) };
        for elem in &self.elements {
            match *elem {
                Element::Tet4([n0, n1, n2, n3]) => {
                    unique_edges.push(norm_edge(n0, n1));
                    unique_edges.push(norm_edge(n1, n2));
                    unique_edges.push(norm_edge(n2, n0));
                    unique_edges.push(norm_edge(n0, n3));
                    unique_edges.push(norm_edge(n1, n3));
                    unique_edges.push(norm_edge(n2, n3));
                }
                _ => {
                    return Err(VoigtError::mesh("elevate_tet4_to_tet10 requires a pure TET4 mesh"));
                }
            }
        }
        crate::math::compact_sort_by(&mut unique_edges, |a, b| a.cmp(b));
        unique_edges.dedup();

        let n_orig = self.nodes.len();
        let mut nodes = Vec::with_capacity(n_orig + unique_edges.len());
        nodes.extend_from_slice(&self.nodes);
        for &(a, b) in &unique_edges {
            let mut mid = (self.nodes[a] + self.nodes[b]) * 0.5;
            if boundary_edges.binary_search(&(a, b)).is_ok() {
                if let Some(proj) = surface_project.as_mut() {
                    mid = proj(mid);
                }
            }
            nodes.push(mid);
        }

        let get_mid = |a: usize, b: usize| -> usize {
            let key = norm_edge(a, b);
            n_orig + unique_edges.binary_search(&key).unwrap_or(0)
        };

        let mut new_elems = Vec::with_capacity(self.elements.len());
        for elem in &self.elements {
            if let Element::Tet4([n0, n1, n2, n3]) = *elem {
                let m01 = get_mid(n0, n1);
                let m12 = get_mid(n1, n2);
                let m20 = get_mid(n2, n0);
                let m03 = get_mid(n0, n3);
                let m13 = get_mid(n1, n3);
                let m23 = get_mid(n2, n3);
                new_elems.push(Element::Tet10([
                    n0, n1, n2, n3, m01, m12, m20, m03, m13, m23,
                ]));
            }
        }
        Ok(VolumeMesh::new(nodes, new_elems))
    }

    /// Generate a structured HEX8 rectangular prism mesh covering [origin, origin + size].
    pub fn structured_hex8_box(
        origin: Vec3,
        size: Vec3,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> VolumeMesh {
        let nx = nx.max(1);
        let ny = ny.max(1);
        let nz = nz.max(1);
        let dx = size.x / nx as f64;
        let dy = size.y / ny as f64;
        let dz = size.z / nz as f64;

        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        for k in 0..=nz {
            for j in 0..=ny {
                for i in 0..=nx {
                    nodes.push(Vec3::new(
                        origin.x + i as f64 * dx,
                        origin.y + j as f64 * dy,
                        origin.z + k as f64 * dz,
                    ));
                }
            }
        }
        let nid = |i: usize, j: usize, k: usize| -> usize {
            k * (ny + 1) * (nx + 1) + j * (nx + 1) + i
        };

        let mut elements = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    elements.push(Element::Hex8([
                        nid(i, j, k),
                        nid(i + 1, j, k),
                        nid(i + 1, j + 1, k),
                        nid(i, j + 1, k),
                        nid(i, j, k + 1),
                        nid(i + 1, j, k + 1),
                        nid(i + 1, j + 1, k + 1),
                        nid(i, j + 1, k + 1),
                    ]));
                }
            }
        }
        VolumeMesh::new(nodes, elements)
    }

    /// Generate a parity-consistent conformal TET4 box mesh (5 tets per hex cell with alternating parity
    /// so shared face diagonals ALWAYS match across every neighboring cell!).
    pub fn structured_tet4_box(
        origin: Vec3,
        size: Vec3,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> VolumeMesh {
        let hex = Self::structured_hex8_box(origin, size, nx, ny, nz);
        let mut tets = Vec::with_capacity(hex.elements.len() * 5);
        for (idx, elem) in hex.elements.iter().enumerate() {
            let k = idx / (nx * ny);
            let rem = idx % (nx * ny);
            let j = rem / nx;
            let i = rem % nx;
            if let Element::Hex8(c) = *elem {
                let parity = (i + j + k) % 2 == 0;
                for t in hex_to_5_tets(c, parity) {
                    tets.push(Element::Tet4(orient_tet_positive(&hex.nodes, t)));
                }
            }
        }
        VolumeMesh::new(hex.nodes, tets)
    }

    /// Generate a structured quadratic TET10 box mesh.
    pub fn structured_tet10_box(
        origin: Vec3,
        size: Vec3,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> VolumeMesh {
        let tet4 = Self::structured_tet4_box(origin, size, nx, ny, nz);
        tet4.elevate_tet4_to_tet10::<fn(Vec3) -> Vec3>(None)
            .unwrap_or(tet4)
    }

    /// Generate a conformal body-fitted quarter-symmetry Plate-With-Circular-Hole HEX8 mesh!
    /// Plate occupies [0, half_w] x [0, half_h] x [0, thickness] with circular hole radius `r` at (0,0).
    /// Uses O-grid butterfly / transfinite mapping with radial grading toward the hole edge
    /// for pinpoint accuracy on the Kirsch stress concentration benchmark!
    pub fn quarter_plate_with_hole_hex8(
        hole_radius: f64,
        half_w: f64,
        half_h: f64,
        thickness: f64,
        n_radial: usize,
        n_theta_half: usize,
        n_thick: usize,
    ) -> VolumeMesh {
        let nr = n_radial.max(4);
        let nt = n_theta_half.max(4); // elements per 45-degree sector (total 2*nt along quarter arc)
        let nz = n_thick.max(1);

        // Total angular nodes: 2*nt + 1 (0..=nt maps to right edge x=half_w, nt..=2*nt maps to top edge y=half_h)
        let n_ang = 2 * nt;
        let mut nodes = Vec::with_capacity((nr + 1) * (n_ang + 1) * (nz + 1));

        for iz in 0..=nz {
            let z = thickness * (iz as f64) / (nz as f64);
            for ia in 0..=n_ang {
                let theta = std::f64::consts::FRAC_PI_2 * (ia as f64) / (n_ang as f64);
                let inner = Vec3::new(hole_radius * theta.cos(), hole_radius * theta.sin(), z);
                let outer = if ia <= nt {
                    let s = (ia as f64) / (nt as f64);
                    Vec3::new(half_w, half_h * s, z)
                } else {
                    let s = ((ia - nt) as f64) / (nt as f64);
                    Vec3::new(half_w * (1.0 - s), half_h, z)
                };

                for ir in 0..=nr {
                    // Geometric radial grading (denser near hole r = a where stress gradient is steepest)
                    let u = (ir as f64) / (nr as f64);
                    let t = u.powf(1.85);
                    let p = inner.lerp(outer, t);
                    nodes.push(p);
                }
            }
        }

        let nid = |ir: usize, ia: usize, iz: usize| -> usize {
            iz * (n_ang + 1) * (nr + 1) + ia * (nr + 1) + ir
        };

        let mut elements = Vec::with_capacity(nr * n_ang * nz);
        for iz in 0..nz {
            for ia in 0..n_ang {
                for ir in 0..nr {
                    elements.push(Element::Hex8([
                        nid(ir, ia, iz),
                        nid(ir + 1, ia, iz),
                        nid(ir + 1, ia + 1, iz),
                        nid(ir, ia + 1, iz),
                        nid(ir, ia, iz + 1),
                        nid(ir + 1, ia, iz + 1),
                        nid(ir + 1, ia + 1, iz + 1),
                        nid(ir, ia + 1, iz + 1),
                    ]));
                }
            }
        }
        VolumeMesh::new(nodes, elements)
    }

    /// Select all node indices satisfying predicate `pred(node_idx, position)`.
    pub fn select_nodes<F>(&self, mut pred: F) -> Vec<usize>
    where
        F: FnMut(usize, Vec3) -> bool,
    {
        self.select_nodes_dyn(&mut pred)
    }

    #[inline(never)]
    fn select_nodes_dyn(&self, pred: &mut dyn FnMut(usize, Vec3) -> bool) -> Vec<usize> {
        let mut out = Vec::new();
        for (i, &p) in self.nodes.iter().enumerate() {
            if pred(i, p) {
                out.push(i);
            }
        }
        out
    }

    /// Select boundary surface faces satisfying predicate `pred(&SurfaceFace)`.
    pub fn select_faces<F>(&self, mut pred: F) -> Vec<usize>
    where
        F: FnMut(&SurfaceFace) -> bool,
    {
        self.select_faces_dyn(&mut pred)
    }

    #[inline(never)]
    fn select_faces_dyn(&self, pred: &mut dyn FnMut(&SurfaceFace) -> bool) -> Vec<usize> {
        let mut out = Vec::new();
        for (i, f) in self.surface_faces.iter().enumerate() {
            if pred(f) {
                out.push(i);
            }
        }
        out
    }
}

/// Parity-consistent decomposition of a HEX8 cell into 5 non-overlapping tetrahedra.
/// Adjacent cells with opposite parity `(i + j + k) % 2` share identical face diagonals!
pub fn hex_to_5_tets(c: [usize; 8], even_parity: bool) -> [[usize; 4]; 5] {
    if even_parity {
        [
            [c[0], c[1], c[3], c[4]],
            [c[1], c[2], c[3], c[6]],
            [c[4], c[5], c[6], c[1]],
            [c[4], c[6], c[7], c[3]],
            [c[1], c[3], c[4], c[6]],
        ]
    } else {
        [
            [c[0], c[1], c[2], c[5]],
            [c[0], c[2], c[3], c[7]],
            [c[0], c[4], c[5], c[7]],
            [c[2], c[5], c[6], c[7]],
            [c[0], c[2], c[5], c[7]],
        ]
    }
}

/// Ensure a tetrahedron has strictly positive signed volume (swap vertices 1 & 2 if inverted).
pub fn orient_tet_positive(nodes: &[Vec3], mut t: [usize; 4]) -> [usize; 4] {
    let v0 = nodes[t[0]];
    let a = nodes[t[1]] - v0;
    let b = nodes[t[2]] - v0;
    let c = nodes[t[3]] - v0;
    if a.cross(b).dot(c) < 0.0 {
        t.swap(1, 2);
    }
    t
}

fn compute_face_geom(nodes: &[Vec3], face: &[usize]) -> (Vec3, f64, Vec3) {
    if face.len() == 3 {
        let p0 = nodes[face[0]];
        let p1 = nodes[face[1]];
        let p2 = nodes[face[2]];
        let cr = (p1 - p0).cross(p2 - p0);
        let area = 0.5 * cr.norm();
        let normal = cr.normalized();
        let centroid = (p0 + p1 + p2) * (1.0 / 3.0);
        (normal, area, centroid)
    } else {
        let p0 = nodes[face[0]];
        let p1 = nodes[face[1]];
        let p2 = nodes[face[2]];
        let p3 = nodes[face[3]];
        let c1 = (p1 - p0).cross(p2 - p0);
        let c2 = (p2 - p0).cross(p3 - p0);
        let cr = c1 + c2;
        let area = 0.5 * c1.norm() + 0.5 * c2.norm();
        let normal = cr.normalized();
        let centroid = (p0 + p1 + p2 + p3) * 0.25;
        (normal, area, centroid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_structured_meshes_and_faces() {
        let hex = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(1.0, 0.2, 0.1), 4, 2, 2);
        assert_eq!(hex.num_elements(), 16);
        // Exterior faces of 4x2x2 box: 2*(4*2 + 4*2 + 2*2) = 40
        assert_eq!(hex.surface_faces.len(), 40);

        let tet4 = VolumeMesh::structured_tet4_box(Vec3::ZERO, Vec3::new(1.0, 0.2, 0.1), 3, 2, 2);
        assert_eq!(tet4.num_elements(), 60);
        // Surface faces of 3x2x2 box = 2*(3*2+3*2+2*2)*2 = 64 triangles (verifies conformal shared diagonals!)
        assert_eq!(tet4.surface_faces.len(), 64);

        let tet10 = tet4.elevate_tet4_to_tet10::<fn(Vec3) -> Vec3>(None).unwrap();
        assert_eq!(tet10.num_elements(), 60);
        assert!(tet10.num_nodes() > tet4.num_nodes());
    }
}
