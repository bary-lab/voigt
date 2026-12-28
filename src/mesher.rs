use std::collections::VecDeque;

use crate::element::{HEX8_CORNERS, audit_mesh_quality, hex8_shape};
use crate::error::{Result, VoigtError};
use crate::geometry::{ParametricPart, SdfNode, TriMesh, TriMeshOracle};
use crate::math::{GAUSS_2_PTS, Mat3, Vec3};
use crate::mesh::{BBox, Element, ElementKind, VolumeMesh, hex_to_5_tets, orient_tet_positive};
use crate::parallel::parallel_range_map;

/// Volumetric mesher configuration.
#[derive(Debug, Clone)]
pub struct MesherConfig {
    pub element_kind: ElementKind,
    /// Target cell edge length [m]. If <= 0, auto-computed from bounding box.
    pub cell_size: f64,
    /// Enable conformal surface snapping onto exact CAD/STL boundary.
    pub surface_snap: bool,
    /// Number of Jacobian-guarded smoothing passes (0..5).
    pub smooth_iters: usize,
    /// Minimum allowed scaled Jacobian during snapping/smoothing.
    pub min_scaled_jacobian: f64,
    /// Keep only the largest connected voxel component (prevents floating singular islands).
    pub prune_islands: bool,
}

impl Default for MesherConfig {
    fn default() -> Self {
        Self {
            element_kind: ElementKind::Hex8,
            cell_size: 0.0,
            surface_snap: true,
            smooth_iters: 6,
            min_scaled_jacobian: 0.12,
            prune_islands: true,
        }
    }
}

/// Abstract volumetric geometry oracle supporting both analytic SDF solids and arbitrary STL/OBJ meshes.
pub trait SolidOracle: Sync {
    fn bbox(&self) -> BBox;
    fn contains(&self, p: Vec3) -> bool;
    fn project_surface(&self, p: Vec3, max_step: f64) -> Vec3;
    /// Signed distance estimate (<= 0 inside) for sub-cell boundary awareness.
    fn signed_distance(&self, p: Vec3) -> f64;
}

pub struct SdfOracle<'a> {
    pub sdf: &'a SdfNode,
    pub bounds: BBox,
}

impl<'a> SolidOracle for SdfOracle<'a> {
    fn bbox(&self) -> BBox {
        self.bounds
    }

    fn contains(&self, p: Vec3) -> bool {
        self.sdf.eval(p) <= 1e-9
    }

    fn project_surface(&self, p: Vec3, max_step: f64) -> Vec3 {
        let eps = (max_step * 0.01).max(1e-7);
        self.sdf.project_to_surface(p, eps, max_step)
    }

    fn signed_distance(&self, p: Vec3) -> f64 {
        self.sdf.eval(p)
    }
}

pub struct MeshSurfaceOracle<'a> {
    oracle: TriMeshOracle<'a>,
    bounds: BBox,
}

impl<'a> MeshSurfaceOracle<'a> {
    pub fn new(tri_mesh: &'a TriMesh) -> Self {
        Self {
            bounds: tri_mesh.bbox(),
            oracle: TriMeshOracle::build(tri_mesh),
        }
    }
}

impl<'a> SolidOracle for MeshSurfaceOracle<'a> {
    fn bbox(&self) -> BBox {
        self.bounds
    }

    fn contains(&self, p: Vec3) -> bool {
        self.oracle.contains(p)
    }

    fn project_surface(&self, p: Vec3, max_step: f64) -> Vec3 {
        let (q, dist) = self.oracle.closest_point(p);
        if dist <= max_step {
            q
        } else {
            p + (q - p).normalized() * max_step
        }
    }

    fn signed_distance(&self, p: Vec3) -> f64 {
        let (_, dist) = self.oracle.closest_point(p);
        if self.oracle.contains(p) { -dist } else { dist }
    }
}

/// Generate a high-quality conformal 3D volumetric mesh from a `ParametricPart`.
pub fn mesh_parametric_part(part: &ParametricPart, cfg: &MesherConfig) -> Result<VolumeMesh> {
    let oracle = SdfOracle {
        sdf: &part.sdf,
        bounds: part.bbox,
    };
    mesh_solid(&oracle, cfg)
}

/// Generate a high-quality conformal 3D volumetric mesh from a watertight `TriMesh` (STL/OBJ/bary).
pub fn mesh_trimesh(tri_mesh: &TriMesh, cfg: &MesherConfig) -> Result<VolumeMesh> {
    if tri_mesh.triangles.is_empty() {
        return Err(VoigtError::mesh("Cannot mesh empty surface TriMesh"));
    }
    let oracle = MeshSurfaceOracle::new(tri_mesh);
    mesh_solid(&oracle, cfg)
}

struct ClippedMeshOracle<'a> {
    inner: MeshSurfaceOracle<'a>,
    clip_box: SdfNode,
    bounds: BBox,
}

impl<'a> SolidOracle for ClippedMeshOracle<'a> {
    fn bbox(&self) -> BBox {
        self.bounds
    }

    fn contains(&self, p: Vec3) -> bool {
        self.clip_box.eval(p) <= 1e-9 && self.inner.contains(p)
    }

    fn project_surface(&self, p: Vec3, max_step: f64) -> Vec3 {
        let d_box = self.clip_box.eval(p);
        let d_mesh = self.inner.signed_distance(p);
        if d_box >= d_mesh {
            let eps = (max_step * 0.01).max(1e-7);
            self.clip_box.project_to_surface(p, eps, max_step)
        } else {
            self.inner.project_surface(p, max_step)
        }
    }

    fn signed_distance(&self, p: Vec3) -> f64 {
        self.clip_box.eval(p).max(self.inner.signed_distance(p))
    }
}

/// Generate a refined 3D submodel mesh clipped to `[clip_min, clip_max]` from a `TriMesh`.
pub fn mesh_trimesh_clipped(
    tri_mesh: &TriMesh,
    clip_min: Vec3,
    clip_max: Vec3,
    cfg: &MesherConfig,
) -> Result<VolumeMesh> {
    if tri_mesh.triangles.is_empty() {
        return Err(VoigtError::mesh("Cannot mesh empty surface TriMesh"));
    }
    let inner = MeshSurfaceOracle::new(tri_mesh);
    let bb = inner.bounds;
    let bmin = bb.min.max_comp(clip_min);
    let bmax = bb.max.min_comp(clip_max);
    if bmax.x <= bmin.x + 1e-9 || bmax.y <= bmin.y + 1e-9 || bmax.z <= bmin.z + 1e-9 {
        return Err(VoigtError::inv("Submodel box does not intersect geometry bounding box"));
    }
    let oracle = ClippedMeshOracle {
        inner,
        clip_box: SdfNode::Box {
            min: bmin,
            max: bmax,
        },
        bounds: BBox {
            min: bmin,
            max: bmax,
        },
    };
    mesh_solid(&oracle, cfg)
}

/// Core 3D Conformal Voxel-Hex / Parity-Tet4 / Curved-Tet10 Volume Mesher.
pub fn mesh_solid<O: SolidOracle>(oracle: &O, cfg: &MesherConfig) -> Result<VolumeMesh> {
    mesh_solid_dyn(oracle, cfg)
}

#[inline(never)]
fn mesh_solid_dyn(oracle: &dyn SolidOracle, cfg: &MesherConfig) -> Result<VolumeMesh> {
    let bb = oracle.bbox();
    let size = bb.size();
    let max_dim = size.x.max(size.y).max(size.z);
    if max_dim <= 1e-12 || !max_dim.is_finite() {
        return Err(VoigtError::mesh("Solid has degenerate zero-size bounding box"));
    }

    let h = if cfg.cell_size > 0.0 {
        cfg.cell_size
    } else {
        max_dim / 24.0
    };
    if !h.is_finite() || h <= 0.0 {
        return Err(VoigtError::inv("Mesher cell_size must be positive"));
    }

    // Snap grid resolution cleanly onto exact bounding box so flat outer faces align perfectly!
    let nx = ((size.x / h).round() as usize).max(1);
    let ny = ((size.y / h).round() as usize).max(1);
    let nz = ((size.z / h).round() as usize).max(1);

    let dx = size.x / nx as f64;
    let dy = size.y / ny as f64;
    let dz = size.z / nz as f64;
    let min_h = dx.min(dy).min(dz);

    // Parallel voxel occupancy sampling (center + slight negative SDF tolerance to preserve thin walls)
    let slice_active: Vec<Vec<(usize, usize, usize)>> = parallel_range_map(nz, 2, |kz_lo, kz_hi| {
        let mut cells = Vec::new();
        for kz in kz_lo..kz_hi {
            let cz = bb.min.z + (kz as f64 + 0.5) * dz;
            for ky in 0..ny {
                let cy = bb.min.y + (ky as f64 + 0.5) * dy;
                for kx in 0..nx {
                    let cx = bb.min.x + (kx as f64 + 0.5) * dx;
                    let p = Vec3::new(cx, cy, cz);
                    if oracle.contains(p) {
                        cells.push((kx, ky, kz));
                    }
                }
            }
        }
        cells
    });

    let mut grid = vec![false; nx * ny * nz];
    let gidx = |x: usize, y: usize, z: usize| -> usize { z * ny * nx + y * nx + x };
    let mut active_count = 0usize;
    for part in slice_active {
        for (x, y, z) in part {
            grid[gidx(x, y, z)] = true;
            active_count += 1;
        }
    }

    if active_count == 0 {
        return Err(VoigtError::Mesh(
            "No solid interior voxels found — decrease cell_size or verify geometry is watertight"
                .into(),
        ));
    }

    // Prune disconnected floating islands via 6-neighbor BFS
    if cfg.prune_islands {
        let mut comp_id = vec![0usize; nx * ny * nz];
        let mut cur_comp = 0usize;
        let mut best_comp = 0usize;
        let mut best_size = 0usize;
        let mut queue = VecDeque::new();

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let id = gidx(x, y, z);
                    if !grid[id] || comp_id[id] != 0 {
                        continue;
                    }
                    cur_comp += 1;
                    comp_id[id] = cur_comp;
                    queue.push_back((x, y, z));
                    let mut cnt = 0usize;
                    while let Some((cx, cy, cz)) = queue.pop_front() {
                        cnt += 1;
                        let dirs: [(isize, isize, isize); 6] = [
                            (-1, 0, 0),
                            (1, 0, 0),
                            (0, -1, 0),
                            (0, 1, 0),
                            (0, 0, -1),
                            (0, 0, 1),
                        ];
                        for (ox, oy, oz) in dirs {
                            let nx_i = cx as isize + ox;
                            let ny_i = cy as isize + oy;
                            let nz_i = cz as isize + oz;
                            if nx_i >= 0
                                && nx_i < nx as isize
                                && ny_i >= 0
                                && ny_i < ny as isize
                                && nz_i >= 0
                                && nz_i < nz as isize
                            {
                                let nid = gidx(nx_i as usize, ny_i as usize, nz_i as usize);
                                if grid[nid] && comp_id[nid] == 0 {
                                    comp_id[nid] = cur_comp;
                                    queue.push_back((nx_i as usize, ny_i as usize, nz_i as usize));
                                }
                            }
                        }
                    }
                    if cnt > best_size {
                        best_size = cnt;
                        best_comp = cur_comp;
                    }
                }
            }
        }
        for (g, &c) in grid.iter_mut().zip(comp_id.iter()) {
            if c != best_comp {
                *g = false;
            }
        }
    }

    // Materialize active nodes & HEX8 elements via O(1) flat grid-node index array
    let n_grid_nodes = (nx + 1) * (ny + 1) * (nz + 1);
    let mut node_map = vec![usize::MAX; n_grid_nodes];
    let mut nodes: Vec<Vec3> = Vec::new();
    let mut hex_elems: Vec<[usize; 8]> = Vec::new();
    let mut hex_coords: Vec<(usize, usize, usize)> = Vec::new();

    let mut get_node = |ix: usize, iy: usize, iz: usize| -> usize {
        let slot = (iz * (ny + 1) + iy) * (nx + 1) + ix;
        if node_map[slot] != usize::MAX {
            node_map[slot]
        } else {
            let id = nodes.len();
            nodes.push(Vec3::new(
                bb.min.x + ix as f64 * dx,
                bb.min.y + iy as f64 * dy,
                bb.min.z + iz as f64 * dz,
            ));
            node_map[slot] = id;
            id
        }
    };

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if !grid[gidx(x, y, z)] {
                    continue;
                }
                let c = [
                    get_node(x, y, z),
                    get_node(x + 1, y, z),
                    get_node(x + 1, y + 1, z),
                    get_node(x, y + 1, z),
                    get_node(x, y, z + 1),
                    get_node(x + 1, y, z + 1),
                    get_node(x + 1, y + 1, z + 1),
                    get_node(x, y + 1, z + 1),
                ];
                hex_elems.push(c);
                hex_coords.push((x, y, z));
            }
        }
    }

    let mut hex_mesh = VolumeMesh::new(
        nodes,
        hex_elems.iter().map(|&c| Element::Hex8(c)).collect(),
    );

    // Conformal boundary snapping & Jacobian-safe smoothing (preserves exact bbox planar faces!)
    if cfg.surface_snap || cfg.smooth_iters > 0 {
        snap_and_smooth_hex_mesh(
            &mut hex_mesh,
            &hex_elems,
            oracle,
            bb,
            min_h,
            cfg.surface_snap,
            cfg.smooth_iters,
            cfg.min_scaled_jacobian,
        );
    }

    // Convert to requested element kind
    let final_mesh = match cfg.element_kind {
        ElementKind::Hex8 => hex_mesh,
        ElementKind::Tet4 => {
            let mut tets = Vec::with_capacity(hex_elems.len() * 5);
            for (&c, &(x, y, z)) in hex_elems.iter().zip(hex_coords.iter()) {
                let parity = (x + y + z) % 2 == 0;
                for t in hex_to_5_tets(c, parity) {
                    tets.push(Element::Tet4(orient_tet_positive(&hex_mesh.nodes, t)));
                }
            }
            VolumeMesh::new(hex_mesh.nodes, tets)
        }
        ElementKind::Tet10 => {
            let mut tets = Vec::with_capacity(hex_elems.len() * 5);
            for (&c, &(x, y, z)) in hex_elems.iter().zip(hex_coords.iter()) {
                let parity = (x + y + z) % 2 == 0;
                for t in hex_to_5_tets(c, parity) {
                    tets.push(Element::Tet4(orient_tet_positive(&hex_mesh.nodes, t)));
                }
            }
            let tet4_mesh = VolumeMesh::new(hex_mesh.nodes, tets);
            let mut tet10 = tet4_mesh.elevate_tet4_to_tet10::<fn(Vec3) -> Vec3>(None)?;
            if cfg.surface_snap {
                snap_tet10_midedges_guarded(&mut tet10, &tet4_mesh, oracle, min_h * 0.20);
            }
            tet10
        }
    };

    let q = audit_mesh_quality(&final_mesh);
    if q.degenerate_elements > 0 {
        return Err(VoigtError::Mesh(format!(
            "Generated mesh has {} degenerate/inverted elements (min_jac={:.3e})",
            q.degenerate_elements, q.min_jacobian
        )));
    }
    Ok(final_mesh)
}

#[allow(clippy::too_many_arguments)]
fn snap_and_smooth_hex_mesh(
    mesh: &mut VolumeMesh,
    hex_elems: &[[usize; 8]],
    oracle: &dyn SolidOracle,
    bb: BBox,
    min_h: f64,
    surface_snap: bool,
    smooth_iters: usize,
    min_sj: f64,
) {
    let n_nodes = mesh.nodes.len();
    let mut is_boundary = vec![false; n_nodes];
    for f in &mesh.surface_faces {
        for &ni in &f.nodes {
            is_boundary[ni] = true;
        }
    }

    // Build node -> incident elements, interior neighbor nodes, AND strict 2D manifold surface neighbors!
    // Using strictly `surf_nbrs` (edges of boundary faces) prevents opposite sides of thin ribs/walls
    // from pulling toward each other and eliminates diagonal staircase ripples on 35-45 deg gussets & bores!
    let mut node_elems: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut node_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut surf_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let hex_edges: [(usize, usize); 12] = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    for (ei, c) in hex_elems.iter().enumerate() {
        for &ni in c {
            node_elems[ni].push(ei);
        }
        for &(a, b) in &hex_edges {
            let u = c[a];
            let v = c[b];
            if !node_nbrs[u].contains(&v) {
                node_nbrs[u].push(v);
            }
            if !node_nbrs[v].contains(&u) {
                node_nbrs[v].push(u);
            }
        }
    }
    for f in &mesh.surface_faces {
        let k = f.nodes.len();
        for i in 0..k {
            let u = f.nodes[i];
            let v = f.nodes[(i + 1) % k];
            if !surf_nbrs[u].contains(&v) {
                surf_nbrs[u].push(v);
            }
            if !surf_nbrs[v].contains(&u) {
                surf_nbrs[v].push(u);
            }
        }
    }

    // Helper: check if candidate position for node `ni` keeps all incident hexes healthy
    let check_node_move = |nodes: &[Vec3], ni: usize, cand: Vec3| -> bool {
        for &ei in &node_elems[ni] {
            let c = hex_elems[ei];
            let p: [Vec3; 8] = std::array::from_fn(|k| if c[k] == ni { cand } else { nodes[c[k]] });
            if hex8_min_scaled_jacobian(&p) < min_sj {
                return false;
            }
        }
        true
    };

    // Pin nodes lying flush on outer bounding-box planes along their plane coordinate so flat mounting faces stay razor-flat!
    let plane_tol = min_h * 0.03;
    let clamp_to_bbox_planes = |orig: Vec3, mut target: Vec3| -> Vec3 {
        if (orig.x - bb.min.x).abs() < plane_tol {
            target.x = bb.min.x;
        } else if (orig.x - bb.max.x).abs() < plane_tol {
            target.x = bb.max.x;
        }
        if (orig.y - bb.min.y).abs() < plane_tol {
            target.y = bb.min.y;
        } else if (orig.y - bb.max.y).abs() < plane_tol {
            target.y = bb.max.y;
        }
        if (orig.z - bb.min.z).abs() < plane_tol {
            target.z = bb.min.z;
        } else if (orig.z - bb.max.z).abs() < plane_tol {
            target.z = bb.max.z;
        }
        target
    };

    // Helper: move a single node with binary backtracking under strict positive-Jacobian guard
    let try_move = |nodes: &mut [Vec3], ni: usize, target: Vec3| {
        let orig = nodes[ni];
        let delta = target - orig;
        if delta.norm_sq() < 1e-22 {
            return;
        }
        let mut alpha = 1.0;
        for _ in 0..6 {
            let cand = orig + delta * alpha;
            if check_node_move(nodes, ni, cand) {
                nodes[ni] = cand;
                break;
            }
            alpha *= 0.5;
        }
    };

    // Keep track of original grid positions for outer bbox plane pinning
    let orig_grid = mesh.nodes.clone();

    // Multi-pass coupled 2D-manifold surface smoothing + exact analytical SDF zero-set projection + interior relaxation!
    // When `surface_snap` is active, exact SDF projection guarantees zero volume shrinkage without needing a
    // ripple-amplifying negative Taubin step -> CNC-mirror-smooth slanted gusset ridges, concave fillets & bores!
    let passes = if surface_snap {
        smooth_iters.max(8)
    } else {
        smooth_iters
    };
    let snap_step = min_h * 0.78;
    for _pass in 0..passes {
        // (a) Pure 2D manifold surface smoothing on `surf_nbrs` -> straightens diagonal voxel staircases!
        let snap1 = mesh.nodes.clone();
        for (ni, &bnd) in is_boundary.iter().enumerate() {
            if !bnd {
                continue;
            }
            let nbrs = &surf_nbrs[ni];
            if nbrs.len() >= 2 {
                let mut avg = Vec3::ZERO;
                for &nb in nbrs {
                    avg += snap1[nb];
                }
                let smoothed = snap1[ni].lerp(avg * (1.0 / nbrs.len() as f64), 0.52);
                let target = if surface_snap {
                    let proj = oracle.project_surface(smoothed, snap_step);
                    clamp_to_bbox_planes(orig_grid[ni], proj)
                } else {
                    clamp_to_bbox_planes(orig_grid[ni], smoothed)
                };
                try_move(&mut mesh.nodes, ni, target);
            }
        }

        // (b) When no analytical SDF oracle is used, apply Taubin anti-shrinkage step on `surf_nbrs`
        if !surface_snap {
            let snap2 = mesh.nodes.clone();
            for (ni, &bnd) in is_boundary.iter().enumerate() {
                if !bnd {
                    continue;
                }
                let nbrs = &surf_nbrs[ni];
                if nbrs.len() >= 2 {
                    let mut avg = Vec3::ZERO;
                    for &nb in nbrs {
                        avg += snap2[nb];
                    }
                    let inflated = snap2[ni] + (snap2[ni] - avg * (1.0 / nbrs.len() as f64)) * 0.50;
                    let target = clamp_to_bbox_planes(orig_grid[ni], inflated);
                    try_move(&mut mesh.nodes, ni, target);
                }
            }
        }

        // (c) Interior volumetric Laplacian relaxation (keeps boundary hex Jacobians ultra-healthy!)
        let snap_int = mesh.nodes.clone();
        for (ni, &bnd) in is_boundary.iter().enumerate() {
            if bnd {
                continue;
            }
            let nbrs = &node_nbrs[ni];
            if nbrs.is_empty() {
                continue;
            }
            let mut avg = Vec3::ZERO;
            for &nb in nbrs {
                avg += snap_int[nb];
            }
            let cand = snap_int[ni].lerp(avg * (1.0 / nbrs.len() as f64), 0.60);
            try_move(&mut mesh.nodes, ni, cand);
        }
    }

    // Recompute exact surface normals/areas/centroids after conformal fairing
    mesh.rebuild_surface_faces();
}

/// Jacobian-guarded Taubin organic surface fairing for SIMP Topology-Optimized HEX8 meshes!
/// Keeps flat bounding-box outer faces and constrained/loaded BC nodes razor-flat while melting away
/// stepped voxel staircases on carved internal ribs, arches, and cutouts into smooth bionic geometry!
pub fn fair_organic_hex_mesh(
    mesh: &mut VolumeMesh,
    pinned_nodes: &[bool],
    orig_bbox: BBox,
    iters: usize,
) {
    let n_nodes = mesh.num_nodes();
    if n_nodes == 0 || iters == 0 {
        return;
    }
    let hex_elems: Vec<[usize; 8]> = mesh
        .elements
        .iter()
        .filter_map(|e| match *e {
            Element::Hex8(c) => Some(c),
            _ => None,
        })
        .collect();
    if hex_elems.len() != mesh.num_elements() {
        return;
    }

    let mut is_boundary = vec![false; n_nodes];
    for f in &mesh.surface_faces {
        for &ni in &f.nodes {
            is_boundary[ni] = true;
        }
    }

    let mut node_elems: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut node_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut surf_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let hex_edges: [(usize, usize); 12] = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    for (ei, c) in hex_elems.iter().enumerate() {
        for &ni in c {
            node_elems[ni].push(ei);
        }
        for &(a, b) in &hex_edges {
            let u = c[a];
            let v = c[b];
            if !node_nbrs[u].contains(&v) {
                node_nbrs[u].push(v);
            }
            if !node_nbrs[v].contains(&u) {
                node_nbrs[v].push(u);
            }
        }
    }
    for f in &mesh.surface_faces {
        let k = f.nodes.len();
        for i in 0..k {
            let u = f.nodes[i];
            let v = f.nodes[(i + 1) % k];
            if !surf_nbrs[u].contains(&v) {
                surf_nbrs[u].push(v);
            }
            if !surf_nbrs[v].contains(&u) {
                surf_nbrs[v].push(u);
            }
        }
    }

    let orig_pos = mesh.nodes.clone();
    let sz = orig_bbox.size();
    let tol = sz.x.min(sz.y).min(sz.z) * 0.008;

    // Keep outer CNC bounding planes planar (allows sliding IN-PLANE while locking plane normal!)
    let constrain_planes = |ni: usize, mut cand: Vec3| -> Vec3 {
        let o = orig_pos[ni];
        if (o.x - orig_bbox.min.x).abs() < tol {
            cand.x = orig_bbox.min.x;
        } else if (o.x - orig_bbox.max.x).abs() < tol {
            cand.x = orig_bbox.max.x;
        }
        if (o.y - orig_bbox.min.y).abs() < tol {
            cand.y = orig_bbox.min.y;
        } else if (o.y - orig_bbox.max.y).abs() < tol {
            cand.y = orig_bbox.max.y;
        }
        if (o.z - orig_bbox.min.z).abs() < tol {
            cand.z = orig_bbox.min.z;
        } else if (o.z - orig_bbox.max.z).abs() < tol {
            cand.z = orig_bbox.max.z;
        }
        cand
    };

    let min_sj = if hex_elems.len() >= 2500 { 0.12 } else { 0.24 };
    let try_move = |nodes: &mut [Vec3], ni: usize, target: Vec3| {
        let orig = nodes[ni];
        let delta = target - orig;
        if delta.norm_sq() < 1e-22 {
            return;
        }
        let mut alpha = 1.0;
        for _ in 0..6 {
            let cand = orig + delta * alpha;
            let mut ok = true;
            for &ei in &node_elems[ni] {
                let c = hex_elems[ei];
                let p: [Vec3; 8] =
                    std::array::from_fn(|k| if c[k] == ni { cand } else { nodes[c[k]] });
                if hex8_min_scaled_jacobian(&p) < min_sj {
                    ok = false;
                    break;
                }
            }
            if ok {
                nodes[ni] = cand;
                break;
            }
            alpha *= 0.5;
        }
    };

    for _ in 0..iters {
        // Step 1: Pure 2D manifold Taubin smoothing (lambda = +0.50) strictly on `surf_nbrs`
        // (never pulls across thin strut thickness; melts staircase corners into smooth bionic curves!)
        let snap1 = mesh.nodes.clone();
        for (ni, &bnd) in is_boundary.iter().enumerate() {
            if !bnd || pinned_nodes.get(ni).copied().unwrap_or(false) {
                continue;
            }
            let nbrs = &surf_nbrs[ni];
            if nbrs.len() >= 2 {
                let mut avg = Vec3::ZERO;
                for &nb in nbrs {
                    avg += snap1[nb];
                }
                let cand = constrain_planes(ni, snap1[ni].lerp(avg * (1.0 / nbrs.len() as f64), 0.50));
                try_move(&mut mesh.nodes, ni, cand);
            }
        }
        // Step 2: Taubin exact shrinkage-free anti-shrinkage (mu = -0.52, |mu| > lambda) on `surf_nbrs`
        let snap2 = mesh.nodes.clone();
        for (ni, &bnd) in is_boundary.iter().enumerate() {
            if !bnd || pinned_nodes.get(ni).copied().unwrap_or(false) {
                continue;
            }
            let nbrs = &surf_nbrs[ni];
            if nbrs.len() >= 2 {
                let mut avg = Vec3::ZERO;
                for &nb in nbrs {
                    avg += snap2[nb];
                }
                let inflated = snap2[ni] + (snap2[ni] - avg * (1.0 / nbrs.len() as f64)) * 0.52;
                let cand = constrain_planes(ni, inflated);
                try_move(&mut mesh.nodes, ni, cand);
            }
        }
        // Step 3: Relax interior nodes to preserve element quality
        let snap3 = mesh.nodes.clone();
        for (ni, &bnd) in is_boundary.iter().enumerate() {
            if bnd || pinned_nodes.get(ni).copied().unwrap_or(false) {
                continue;
            }
            let nbrs = &node_nbrs[ni];
            if !nbrs.is_empty() {
                let mut avg = Vec3::ZERO;
                for &nb in nbrs {
                    avg += snap3[nb];
                }
                let cand = snap3[ni].lerp(avg * (1.0 / nbrs.len() as f64), 0.58);
                try_move(&mut mesh.nodes, ni, cand);
            }
        }
    }

    mesh.rebuild_surface_faces();
}

fn snap_tet10_midedges_guarded(
    tet10: &mut VolumeMesh,
    tet4: &VolumeMesh,
    oracle: &dyn SolidOracle,
    snap_limit: f64,
) {
    let n_corner = tet4.num_nodes();
    let n_total = tet10.num_nodes();
    if n_total <= n_corner {
        return;
    }

    // Find boundary edges from tet4 surface faces (sorted Vec + binary_search, zero HashMap!)
    let mut boundary_edges: Vec<(usize, usize)> = Vec::with_capacity(tet4.surface_faces.len() * 3);
    for f in &tet4.surface_faces {
        for i in 0..3 {
            let a = f.nodes[i];
            let b = f.nodes[(i + 1) % 3];
            boundary_edges.push(if a < b { (a, b) } else { (b, a) });
        }
    }
    crate::math::compact_sort_by(&mut boundary_edges, |a, b| a.cmp(b));
    boundary_edges.dedup();

    let mut is_boundary_mid = vec![false; n_total];
    let mut node_elems: Vec<Vec<usize>> = vec![Vec::new(); n_total];
    let local_edges = [(0, 1, 4), (1, 2, 5), (2, 0, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9)];
    for (ei, elem) in tet10.elements.iter().enumerate() {
        if let Element::Tet10(n) = *elem {
            for &(ea, eb, mid_slot) in &local_edges {
                let mid_id = n[mid_slot];
                node_elems[mid_id].push(ei);
                let key = if n[ea] < n[eb] {
                    (n[ea], n[eb])
                } else {
                    (n[eb], n[ea])
                };
                if boundary_edges.binary_search(&key).is_ok() {
                    is_boundary_mid[mid_id] = true;
                }
            }
        }
    }

    let q4 = crate::math::tet_gauss_4();
    let tet10_min_det = |nodes: &[Vec3], n: [usize; 10], replace_id: usize, cand: Vec3| -> f64 {
        let p: [Vec3; 10] = std::array::from_fn(|k| {
            if n[k] == replace_id {
                cand
            } else {
                nodes[n[k]]
            }
        });
        let mut min_d = f64::INFINITY;
        for (gp, _) in q4 {
            let (_, dn) = crate::element::tet10_shape(gp[0], gp[1], gp[2]);
            let mut j = [[0.0; 3]; 3];
            for (pt, d) in p.iter().zip(dn.iter()) {
                j[0][0] += d[0] * pt.x;
                j[0][1] += d[0] * pt.y;
                j[0][2] += d[0] * pt.z;
                j[1][0] += d[1] * pt.x;
                j[1][1] += d[1] * pt.y;
                j[1][2] += d[1] * pt.z;
                j[2][0] += d[2] * pt.x;
                j[2][1] += d[2] * pt.y;
                j[2][2] += d[2] * pt.z;
            }
            min_d = min_d.min(Mat3(j).det());
        }
        min_d
    };

    for mid_id in n_corner..n_total {
        if !is_boundary_mid[mid_id] {
            continue;
        }
        let orig = tet10.nodes[mid_id];
        let d = oracle.signed_distance(orig).abs();
        if d < snap_limit * 0.05 || d > snap_limit * 1.5 {
            continue;
        }
        let target = oracle.project_surface(orig, snap_limit);
        let delta = target - orig;
        if delta.norm() < 1e-12 {
            continue;
        }
        // Baseline min Jacobian across incident TET10 elements
        let mut orig_min_det = f64::INFINITY;
        for &ei in &node_elems[mid_id] {
            if let Element::Tet10(n) = tet10.elements[ei] {
                orig_min_det = orig_min_det.min(tet10_min_det(&tet10.nodes, n, mid_id, orig));
            }
        }
        let thresh = (orig_min_det * 0.35).max(1e-20);
        let mut alpha = 1.0;
        for _ in 0..5 {
            let cand = orig + delta * alpha;
            let mut ok = true;
            for &ei in &node_elems[mid_id] {
                if let Element::Tet10(n) = tet10.elements[ei] {
                    if tet10_min_det(&tet10.nodes, n, mid_id, cand) < thresh {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                tet10.nodes[mid_id] = cand;
                break;
            }
            alpha *= 0.5;
        }
    }
}

fn hex8_min_scaled_jacobian(p: &[Vec3; 8]) -> f64 {
    let mut min_sj = 1.0_f64;
    for &xi in &GAUSS_2_PTS {
        for &eta in &GAUSS_2_PTS {
            for &zeta in &GAUSS_2_PTS {
                let (_, dn) = hex8_shape(xi, eta, zeta);
                let mut j = [[0.0; 3]; 3];
                for (pt, d) in p.iter().zip(dn.iter()) {
                    j[0][0] += d[0] * pt.x;
                    j[0][1] += d[0] * pt.y;
                    j[0][2] += d[0] * pt.z;
                    j[1][0] += d[1] * pt.x;
                    j[1][1] += d[1] * pt.y;
                    j[1][2] += d[1] * pt.z;
                    j[2][0] += d[2] * pt.x;
                    j[2][1] += d[2] * pt.y;
                    j[2][2] += d[2] * pt.z;
                }
                let det = Mat3(j).det();
                if det <= 0.0 || !det.is_finite() {
                    return -1.0;
                }
                let r0 = Vec3::from_array(j[0]).norm();
                let r1 = Vec3::from_array(j[1]).norm();
                let r2 = Vec3::from_array(j[2]).norm();
                let denom = (r0 * r1 * r2).max(1e-30);
                min_sj = min_sj.min((det / denom).clamp(-1.0, 1.0));
            }
        }
    }
    // Also check all 8 corners to prevent corner inversion
    for &[xi, eta, zeta] in &HEX8_CORNERS {
        let (_, dn) = hex8_shape(xi, eta, zeta);
        let mut j = [[0.0; 3]; 3];
        for (pt, d) in p.iter().zip(dn.iter()) {
            j[0][0] += d[0] * pt.x;
            j[0][1] += d[0] * pt.y;
            j[0][2] += d[0] * pt.z;
            j[1][0] += d[1] * pt.x;
            j[1][1] += d[1] * pt.y;
            j[1][2] += d[1] * pt.z;
            j[2][0] += d[2] * pt.x;
            j[2][1] += d[2] * pt.y;
            j[2][2] += d[2] * pt.z;
        }
        if Mat3(j).det() <= 0.0 {
            return -1.0;
        }
    }
    min_sj
}

/// Extract the exterior surface of a `VolumeMesh` as a watertight `TriMesh` (for STL export).
pub fn volume_mesh_to_trimesh(mesh: &VolumeMesh, displacement_scale: Option<(&[Vec3], f64)>) -> TriMesh {
    let mut node_remap = vec![usize::MAX; mesh.num_nodes()];
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();

    let mut get_v = |ni: usize| -> usize {
        if node_remap[ni] != usize::MAX {
            node_remap[ni]
        } else {
            let mut p = mesh.nodes[ni];
            if let Some((disp, scale)) = displacement_scale {
                p += disp[ni] * scale;
            }
            let id = vertices.len();
            vertices.push(p);
            node_remap[ni] = id;
            id
        }
    };

    for f in &mesh.surface_faces {
        if f.nodes.len() == 3 {
            let a = get_v(f.nodes[0]);
            let b = get_v(f.nodes[1]);
            let c = get_v(f.nodes[2]);
            triangles.push([a, b, c]);
        } else if f.nodes.len() == 4 {
            let a = get_v(f.nodes[0]);
            let b = get_v(f.nodes[1]);
            let c = get_v(f.nodes[2]);
            let d = get_v(f.nodes[3]);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    TriMesh {
        vertices,
        triangles,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{
        part_cnc_servo_bracket, part_drone_arm, part_finned_heatsink, part_l_bracket,
    };

    #[test]
    fn test_mesh_all_four_parametric_parts_zero_degenerates() {
        let cases = [
            (part_cnc_servo_bracket(), 0.005, ElementKind::Hex8),
            (part_l_bracket(), 0.006, ElementKind::Hex8),
            (part_finned_heatsink(), 0.004, ElementKind::Hex8),
            (part_drone_arm(), 0.005, ElementKind::Hex8),
        ];
        for (part, h, kind) in cases {
            let cfg = MesherConfig {
                element_kind: kind,
                cell_size: h,
                ..Default::default()
            };
            let mesh = mesh_parametric_part(&part, &cfg).expect(&part.name);
            let q = audit_mesh_quality(&mesh);
            assert!(q.num_elements > 50, "{} too few elements", part.name);
            assert_eq!(q.degenerate_elements, 0, "{} had degenerate elements", part.name);
            assert!(
                q.min_scaled_jacobian >= 0.14,
                "{} min_scaled_jac too low: {}",
                part.name,
                q.min_scaled_jacobian
            );
        }
    }

    #[test]
    fn test_mesh_from_stl_roundtrip_and_tet10() {
        // Export CNC servo bracket to binary STL, re-import STL, then volume-mesh into TET10!
        let part = part_cnc_servo_bracket();
        let hex = mesh_parametric_part(
            &part,
            &MesherConfig {
                cell_size: 0.008,
                ..Default::default()
            },
        )
        .unwrap();
        let stl_tri = volume_mesh_to_trimesh(&hex, None);
        assert!(stl_tri.audit().is_watertight);
        let stl_bytes = stl_tri.to_binary_stl_bytes();
        let loaded_stl = TriMesh::from_stl_bytes(&stl_bytes).unwrap();

        let tet10 = mesh_trimesh(
            &loaded_stl,
            &MesherConfig {
                element_kind: ElementKind::Tet10,
                cell_size: 0.010,
                surface_snap: true,
                smooth_iters: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let q = audit_mesh_quality(&tet10);
        assert_eq!(q.degenerate_elements, 0);
        assert!(q.num_elements > 100);
    }
}
