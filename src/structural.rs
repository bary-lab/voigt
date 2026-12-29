use crate::parallel::Timer;

use crate::amg::AmgPreconditioner;
use crate::element::{
    compute_zz_error_estimator, element_centrifugal_load, element_pore_pressure_load,
    element_stress_recovery, element_structural_stiffness, element_thermal_load, hex8_shape,
    jacobian_from_dn, tet10_shape,
};
use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::{GAUSS_2_PTS, Mat3, StressTensor, Vec3};
use crate::mesh::{Element, VolumeMesh};
use crate::parallel::parallel_range_map;
use crate::sparse::{
    BlockJacobi3Preconditioner, CsrMatrix, Ic0Preconditioner, PcgConfig, SkylineLdlt,
    TripletBuilder, pcg_solve,
};

/// Dirichlet displacement constraint on a node.
#[derive(Debug, Clone, Copy)]
pub struct NodeConstraint {
    pub node: usize,
    /// Which axes [x, y, z] are fixed.
    pub mask: [bool; 3],
    /// Prescribed displacement values [m] for constrained axes.
    pub values: [f64; 3],
}

impl NodeConstraint {
    pub fn fixed_all(node: usize) -> Self {
        Self {
            node,
            mask: [true, true, true],
            values: [0.0, 0.0, 0.0],
        }
    }

    pub fn roller_x(node: usize) -> Self {
        Self {
            node,
            mask: [true, false, false],
            values: [0.0, 0.0, 0.0],
        }
    }

    pub fn roller_y(node: usize) -> Self {
        Self {
            node,
            mask: [false, true, false],
            values: [0.0, 0.0, 0.0],
        }
    }

    pub fn roller_z(node: usize) -> Self {
        Self {
            node,
            mask: [false, false, true],
            values: [0.0, 0.0, 0.0],
        }
    }

    pub fn prescribed(node: usize, mask: [bool; 3], values: [f64; 3]) -> Self {
        Self { node, mask, values }
    }

    pub fn prescribed_all(node: usize, disp: Vec3) -> Self {
        Self {
            node,
            mask: [true, true, true],
            values: disp.to_array(),
        }
    }
}

/// Structural load definitions.
#[derive(Debug, Clone)]
pub enum StructuralLoad {
    /// Concentrated nodal force [N].
    PointForce { node: usize, force: Vec3 },
    /// Uniform traction vector [Pa = N/m^2] applied on listed surface faces.
    SurfaceTraction {
        face_indices: Vec<usize>,
        traction: Vec3,
    },
    /// Total force vector [N] distributed uniformly by area across listed surface faces.
    TotalFaceForce {
        face_indices: Vec<usize>,
        total_force: Vec3,
    },
    /// Normal pressure [Pa] on listed surface faces (positive = inward compression along -normal).
    SurfacePressure {
        face_indices: Vec<usize>,
        pressure: f64,
    },
    /// Linearly varying hydrostatic fluid pressure `p(x) = rho * g * max(0, surface_level - x . up_hat)`
    /// applied inward along `-face.normal` on wetted faces via exact surface Gauss quadrature.
    Hydrostatic {
        face_indices: Vec<usize>,
        fluid_density: f64,
        gravity: f64,
        surface_level: f64,
        up_axis: Vec3,
    },
    /// Cosine-distributed cylindrical pin/bearing load [N]: applies radial compressive pressure
    /// p(theta) = p_0 * cos(theta) strictly on the loaded compression semicircle (-normal . dir > 0).
    BearingLoad {
        face_indices: Vec<usize>,
        total_force: Vec3,
    },
    /// Bolt clamping preload / axial pretension [N]: applies compressive clamping pressure on a
    /// planar washer face or self-equilibrated axial clamping pressure around both rims of a bolt bore.
    BoltPreload {
        face_indices: Vec<usize>,
        preload_n: f64,
    },
    /// Uniform gravitational / inertial acceleration [m/s^2], e.g. (0, -9.81, 0).
    Gravity(Vec3),
    /// Centrifugal / rotational body force: `f_c(x) = rho * omega^2 * r_perp` [N/m^3]
    /// where `r_perp` is the perpendicular vector from the rotation axis through `origin`.
    Centrifugal {
        omega_rad_s: f64,
        axis: Vec3,
        origin: Vec3,
    },
    /// Nodal temperature field [degC] relative to stress-free reference temperature [degC].
    ThermalField {
        nodal_temp_c: Vec<f64>,
        ref_temp_c: f64,
    },
    /// Biot poroelastic internal pore-pressure volumetric load: F_pore = int B^T * (alpha_B * p * m) dV.
    PorePressure {
        nodal_pressure_pa: Vec<f64>,
        biot_alpha: f64,
    },
}

/// Linear solver backend preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearSolverChoice {
    Auto,
    DirectLdlt,
    PcgIc0,
    PcgBlockJacobi,
    PcgAmg,
}

/// Nonlinear unilateral compression-only support on a boundary surface (nodes in compression
/// carry load against a rigid foundation; nodes pulling into tension detach freely).
#[derive(Debug, Clone)]
pub struct CompressionSupport {
    pub face_indices: Vec<usize>,
    /// Dimensionless penalty stiffness multiplier relative to local structural diagonal (default 1e4).
    pub penalty_factor: f64,
}

impl CompressionSupport {
    pub fn new(face_indices: Vec<usize>) -> Self {
        Self {
            face_indices,
            penalty_factor: 1.0e4,
        }
    }
}

/// Named fixed boundary group used to audit per-anchor 6-DOF reaction forces and moments.
#[derive(Debug, Clone)]
pub struct ReactionGroup {
    pub name: String,
    pub nodes: Vec<usize>,
}

/// Exact 6-DOF reaction wrench `[Fx, Fy, Fz, Mx, My, Mz]` summed over a fixed boundary anchor
/// (forces in N, moments in N*m about the global origin `[0, 0, 0]`).
#[derive(Debug, Clone)]
pub struct AnchorReaction {
    pub anchor: String,
    pub node_count: usize,
    pub force_n: Vec3,
    pub moment_nm: Vec3,
    pub centroid_m: Vec3,
}

impl AnchorReaction {
    pub fn wrench_6dof(&self) -> [f64; 6] {
        [
            self.force_n.x,
            self.force_n.y,
            self.force_n.z,
            self.moment_nm.x,
            self.moment_nm.y,
            self.moment_nm.z,
        ]
    }
}

/// Winkler elastic foundation / consistent surface spring support on boundary faces:
/// `K_f = int_Gamma N^T (k_n * (n x n) + k_t * (I - n x n)) N dGamma`.
/// Naturally stabilizes rigid-body modes without infinitely rigid Dirichlet clamps.
#[derive(Debug, Clone)]
pub struct ElasticFoundation {
    pub face_indices: Vec<usize>,
    /// Normal spring stiffness per unit area [N/m^3 = Pa/m].
    pub k_normal: f64,
    /// Tangential shear spring stiffness per unit area [N/m^3 = Pa/m] (default 0.0).
    pub k_tangent: f64,
}

impl ElasticFoundation {
    pub fn new(face_indices: Vec<usize>, k_normal: f64, k_tangent: f64) -> Self {
        Self {
            face_indices,
            k_normal,
            k_tangent,
        }
    }
}

/// Complete specification for a 3D linear static structural simulation.
#[derive(Debug, Clone)]
pub struct StaticProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    /// Optional named boundary groups (e.g. from DSL `fix(face="...")`) for per-anchor 6-DOF reaction audit.
    pub reaction_groups: Vec<ReactionGroup>,
    /// Optional nonlinear compression-only unilateral supports (active-set penalty contact).
    pub compression_supports: Vec<CompressionSupport>,
    /// Optional Winkler elastic foundations / surface spring supports.
    pub foundations: Vec<ElasticFoundation>,
    pub loads: Vec<StructuralLoad>,
    /// Enable Wilson-Taylor-Beresford C3D8I incompatible modes for HEX8 elements (default: true).
    pub incompatible_modes: bool,
    pub solver: LinearSolverChoice,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
    /// Optional per-element stiffness multiplier (e.g. SIMP rho^p) during topology optimization.
    pub element_stiffness_scale: Option<Vec<f64>>,
    /// Optional initial displacement guess for warm-starting PCG.
    pub initial_guess: Option<Vec<f64>>,
}

impl StaticProblem {
    pub fn new(material: Material) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            reaction_groups: Vec::new(),
            compression_supports: Vec::new(),
            foundations: Vec::new(),
            loads: Vec::new(),
            incompatible_modes: true,
            solver: LinearSolverChoice::Auto,
            pcg_tol: 1e-8,
            pcg_max_iters: 12_000,
            element_stiffness_scale: None,
            initial_guess: None,
        }
    }

    pub fn fix_nodes(&mut self, nodes: &[usize]) {
        for &n in nodes {
            self.constraints.push(NodeConstraint::fixed_all(n));
        }
    }

    pub fn fix_named_nodes(&mut self, name: impl Into<String>, nodes: &[usize]) {
        self.fix_nodes(nodes);
        self.reaction_groups.push(ReactionGroup {
            name: name.into(),
            nodes: nodes.to_vec(),
        });
    }
}

/// Per-material-region mass, volume, peak stress, and true per-material Safety Factor summary.
#[derive(Debug, Clone)]
pub struct MaterialRegionSummary {
    pub material_index: usize,
    pub material_id: String,
    pub element_count: usize,
    pub volume_m3: f64,
    pub mass_kg: f64,
    pub yield_strength_mpa: f64,
    pub max_von_mises_mpa: f64,
    pub min_safety_factor: f64,
}

/// Complete post-processed results of a 3D linear static structural solve.
#[derive(Debug, Clone)]
pub struct StaticResult {
    pub displacements: Vec<Vec3>,
    pub raw_u: Vec<f64>,
    pub nodal_stresses: Vec<StressTensor>,
    pub nodal_von_mises: Vec<f64>,
    pub element_stresses: Vec<StressTensor>,
    pub element_von_mises: Vec<f64>,
    pub max_displacement: f64,
    pub max_displacement_node: usize,
    pub max_von_mises: f64,
    pub max_von_mises_node: usize,
    pub max_von_mises_pos: Vec3,
    pub max_principal_stress: f64,
    pub min_principal_stress: f64,
    pub min_safety_factor: f64,
    pub yield_ratio: f64,
    /// Optional 3D Tsai-Wu composite failure index per node (present for orthotropic composites).
    pub nodal_tsai_wu: Option<Vec<f64>>,
    /// Peak 3D Tsai-Wu failure index (>= 1.0 indicates failure).
    pub max_tsai_wu_index: Option<f64>,
    /// Minimum Tsai-Wu Strength Ratio (composite Factor of Safety).
    pub min_tsai_wu_fos: Option<f64>,
    /// Zienkiewicz-Zhu (ZZ) global relative stress energy-norm discretization error eta [%].
    pub zz_error_pct: f64,
    /// Per-element ZZ local relative discretization error indicator [%].
    pub element_zz_error_pct: Vec<f64>,
    /// Active compression-only contact node count (0 if no unilateral supports).
    pub contact_active_nodes: usize,
    /// Detached (tension-released) compression-only contact node count.
    pub contact_detached_nodes: usize,
    /// Active-set nonlinear contact iterations (0 if purely linear).
    pub contact_iterations: usize,
    pub compliance: f64,
    pub total_volume: f64,
    pub total_mass_kg: f64,
    pub applied_force_sum: Vec3,
    pub reaction_force_sum: Vec3,
    /// Total applied external moment about the global origin [N*m].
    pub applied_moment_sum: Vec3,
    /// Total reaction moment about the global origin [N*m].
    pub reaction_moment_sum: Vec3,
    /// Per-boundary-anchor 6-DOF reaction forces and moments `[Fx, Fy, Fz, Mx, My, Mz]`.
    pub anchor_reactions: Vec<AnchorReaction>,
    /// Per-material-region summary (populated for multi-material assemblies).
    pub material_regions: Vec<MaterialRegionSummary>,
    pub assembly_time_ms: f64,
    pub solve_time_ms: f64,
    pub iterations: usize,
    pub relative_residual: f64,
    pub solver_name: String,
}

/// Assemble global structural stiffness matrix K (in CSR) and element volumes with low memory footprint.
/// Pre-builds the exact nodal CSR sparsity graph first (eliminating tens of millions of duplicate triplets
/// on 50k-200k+ DOF meshes!), then scatters parallel-computed element stiffness blocks directly into CSR!
pub fn assemble_structural_stiffness(
    mesh: &VolumeMesh,
    mat: &Material,
    incompatible_modes: bool,
    scale_per_elem: Option<&[f64]>,
) -> Result<(CsrMatrix, f64)> {
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    let multi = mesh.is_multi_material();
    let d_table: Vec<[[f64; 6]; 6]> = if multi {
        mesh.materials
            .iter()
            .map(Material::elasticity_matrix_voigt)
            .collect()
    } else {
        vec![mat.elasticity_matrix_voigt()]
    };
    let n_elem = mesh.num_elements();
    if n_elem == 0 || n_nodes == 0 {
        return Err(VoigtError::mesh("Cannot assemble stiffness for empty mesh"));
    }

    // 1. Build nodal adjacency pattern directly from element connectivity (O(elems * m^2) tiny integers!)
    let mut node_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for elem in &mesh.elements {
        let en = elem.nodes();
        for &a in en {
            node_nbrs[a].extend_from_slice(en);
        }
    }
    for nbrs in &mut node_nbrs {
        crate::math::compact_sort_usize(nbrs);
        nbrs.dedup();
    }

    // Expand nodal graph into 3-DOF CSR structure
    let mut row_ptr = Vec::with_capacity(n_dof + 1);
    let mut running = 0usize;
    row_ptr.push(0usize);
    for nbrs in &node_nbrs {
        let row_len = nbrs.len() * 3;
        for _ in 0..3 {
            running += row_len;
            row_ptr.push(running);
        }
    }
    let nnz = running;
    let mut col_idx = Vec::with_capacity(nnz);
    for nbrs in &node_nbrs {
        for _ in 0..3 {
            for &nb in nbrs {
                col_idx.push(3 * nb);
                col_idx.push(3 * nb + 1);
                col_idx.push(3 * nb + 2);
            }
        }
    }
    let mut values = vec![0.0_f64; nnz];

    // 2. Compute element stiffness matrices in parallel chunks, then scatter directly into pre-allocated CSR!
    // Process in bounded batches so peak temporary memory stays tiny even at 200k+ DOF.
    let batch_size = 4096usize;
    let mut total_vol = 0.0;
    let mut batch_start = 0usize;
    while batch_start < n_elem {
        let batch_end = (batch_start + batch_size).min(n_elem);
        let batch_len = batch_end - batch_start;
        type BatchChunk = Result<(Vec<(usize, Vec<f64>, usize)>, f64)>;
        let chunks: Vec<BatchChunk> = parallel_range_map(batch_len, 64, |lo, hi| {
            let mut local = Vec::with_capacity(hi - lo);
            let mut v_sum = 0.0;
            for off in lo..hi {
                let ei = batch_start + off;
                let elem = &mesh.elements[ei];
                let d_e = if multi {
                    &d_table[mesh.material_index_for_element(ei)]
                } else {
                    &d_table[0]
                };
                let est =
                    element_structural_stiffness(elem, &mesh.nodes, d_e, incompatible_modes)?;
                v_sum += est.volume;
                local.push((ei, est.ke, est.dim));
            }
            Ok((local, v_sum))
        });

        for ch in chunks {
            let (elem_mats, v_sum) = ch?;
            total_vol += v_sum;
            for (ei, ke, dim) in elem_mats {
                let scale = scale_per_elem.map(|s| s[ei]).unwrap_or(1.0);
                let enodes = mesh.elements[ei].nodes();
                for (a, &na) in enodes.iter().enumerate() {
                    let nbrs_a = &node_nbrs[na];
                    for (b, &nb) in enodes.iter().enumerate() {
                        let Ok(pos) = nbrs_a.binary_search(&nb) else {
                            continue;
                        };
                        crate::sparse::scatter_3x3_scaled(
                            &mut values,
                            &row_ptr,
                            na,
                            3 * pos,
                            &ke,
                            a,
                            b,
                            dim,
                            scale,
                        );
                    }
                }
            }
        }
        batch_start = batch_end;
    }

    Ok((
        CsrMatrix {
            nrows: n_dof,
            ncols: n_dof,
            row_ptr,
            col_idx,
            values,
        },
        total_vol,
    ))
}

/// Assemble the global external structural load vector F [N] and optional nodal delta-T [K].
pub fn assemble_structural_rhs(
    mesh: &VolumeMesh,
    mat: &Material,
    loads: &[StructuralLoad],
    scale_per_elem: Option<&[f64]>,
) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
    let n_nodes = mesh.num_nodes();
    let mut rhs = vec![0.0; 3 * n_nodes];
    let mut nodal_dt: Option<Vec<f64>> = None;

    for load in loads {
        match load {
            StructuralLoad::PointForce { node, force } => {
                if *node >= n_nodes {
                    return Err(VoigtError::InvalidInput(format!(
                        "PointForce node {node} out of range (num_nodes={n_nodes})"
                    )));
                }
                rhs[3 * node] += force.x;
                rhs[3 * node + 1] += force.y;
                rhs[3 * node + 2] += force.z;
            }
            StructuralLoad::SurfaceTraction {
                face_indices,
                traction,
            } => {
                apply_face_traction(mesh, face_indices, *traction, &mut rhs)?;
            }
            StructuralLoad::TotalFaceForce {
                face_indices,
                total_force,
            } => {
                let mut total_area = 0.0;
                for &fi in face_indices {
                    let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                        VoigtError::InvalidInput(format!("Surface face index {fi} out of range"))
                    })?;
                    total_area += face.area;
                }
                if total_area <= 1e-20 {
                    return Err(VoigtError::inv("TotalFaceForce applied to zero-area face selection"));
                }
                let traction = *total_force * (1.0 / total_area);
                apply_face_traction(mesh, face_indices, traction, &mut rhs)?;
            }
            StructuralLoad::SurfacePressure {
                face_indices,
                pressure,
            } => {
                for &fi in face_indices {
                    let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                        VoigtError::InvalidInput(format!("Surface face index {fi} out of range"))
                    })?;
                    let traction = face.normal * (-*pressure);
                    distribute_single_face_traction(mesh, face, traction, &mut rhs);
                }
            }
            StructuralLoad::Hydrostatic {
                face_indices,
                fluid_density,
                gravity,
                surface_level,
                up_axis,
            } => {
                let up_hat = up_axis.normalized();
                if up_hat.norm() < 0.5 {
                    return Err(VoigtError::inv("Hydrostatic up_axis must be non-zero"));
                }
                let rho_g = fluid_density * gravity;
                for &fi in face_indices {
                    let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                        VoigtError::InvalidInput(format!("Surface face index {fi} out of range"))
                    })?;
                    apply_hydrostatic_face(mesh, face, rho_g, *surface_level, up_hat, &mut rhs);
                }
            }
            StructuralLoad::BearingLoad {
                face_indices,
                total_force,
            } => {
                let f_mag = total_force.norm();
                if f_mag > 1e-20 {
                    let dir = *total_force * (1.0 / f_mag);
                    // Only compression semicircle faces (-normal . dir > 0) carry radial bearing pressure p = p0 * cos(theta)
                    let mut denom = 0.0;
                    for &fi in face_indices {
                        let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                            VoigtError::InvalidInput(format!(
                                "BearingLoad surface face index {fi} out of range"
                            ))
                        })?;
                        let cos_th = -face.normal.dot(dir);
                        if cos_th > 0.0 {
                            denom += face.area * cos_th * cos_th;
                        }
                    }
                    if denom <= 1e-20 {
                        return Err(VoigtError::InvalidInput(
                            "BearingLoad matched 0 compression-semicircle faces along force direction"
                                .into(),
                        ));
                    }
                    let p0 = f_mag / denom;
                    for &fi in face_indices {
                        let face = &mesh.surface_faces[fi];
                        let cos_th = -face.normal.dot(dir);
                        if cos_th > 0.0 {
                            let traction = face.normal * (-(p0 * cos_th));
                            distribute_single_face_traction(mesh, face, traction, &mut rhs);
                        }
                    }
                }
            }
            StructuralLoad::BoltPreload {
                face_indices,
                preload_n,
            } => {
                if face_indices.is_empty() {
                    return Err(VoigtError::inv("BoltPreload applied to empty face selection"));
                }
                let mut total_area = 0.0;
                let mut sum_n = Vec3::ZERO;
                let mut center = Vec3::ZERO;
                for &fi in face_indices {
                    let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                        VoigtError::InvalidInput(format!(
                            "BoltPreload surface face index {fi} out of range"
                        ))
                    })?;
                    total_area += face.area;
                    sum_n += face.normal * face.area;
                    center += face.centroid * face.area;
                }
                if total_area <= 1e-20 {
                    return Err(VoigtError::inv("BoltPreload applied to zero-area selection"));
                }
                center = center * (1.0 / total_area);
                let align_ratio = sum_n.norm() / total_area;
                if align_ratio >= 0.35 {
                    // Planar washer/flange face: uniform inward compressive clamping pressure p = F / A
                    let p = *preload_n / total_area;
                    for &fi in face_indices {
                        let face = &mesh.surface_faces[fi];
                        distribute_single_face_traction(mesh, face, face.normal * (-p), &mut rhs);
                    }
                } else {
                    // Cylindrical bolt bore: infer bolt axis (direction with minimal normal component),
                    // then apply self-equilibrated axial clamping pressure on both washer annular rings!
                    let mut n_abs = Vec3::ZERO;
                    for &fi in face_indices {
                        let f = &mesh.surface_faces[fi];
                        n_abs.x += f.normal.x.abs() * f.area;
                        n_abs.y += f.normal.y.abs() * f.area;
                        n_abs.z += f.normal.z.abs() * f.area;
                    }
                    let axis = if n_abs.x <= n_abs.y && n_abs.x <= n_abs.z {
                        Vec3::new(1.0, 0.0, 0.0)
                    } else if n_abs.y <= n_abs.x && n_abs.y <= n_abs.z {
                        Vec3::new(0.0, 1.0, 0.0)
                    } else {
                        Vec3::new(0.0, 0.0, 1.0)
                    };
                    let mut r_sum = 0.0;
                    let mut half_len = 0.0_f64;
                    for &fi in face_indices {
                        let f = &mesh.surface_faces[fi];
                        let d = f.centroid - center;
                        let ax_d = d.dot(axis);
                        let rad = (d - axis * ax_d).norm();
                        r_sum += rad * f.area;
                        half_len = half_len.max(ax_d.abs());
                    }
                    let r_bore = (r_sum / total_area).max(1e-5);
                    let r_outer = r_bore * 1.9;
                    let mut pos_washer = Vec::new();
                    let mut neg_washer = Vec::new();
                    let mut pos_area = 0.0;
                    let mut neg_area = 0.0;
                    for (fi, f) in mesh.surface_faces.iter().enumerate() {
                        let d = f.centroid - center;
                        let ax_d = d.dot(axis);
                        let rad = (d - axis * ax_d).norm();
                        if rad >= r_bore * 0.85 && rad <= r_outer && ax_d.abs() <= half_len * 1.6 + r_bore {
                            let ndot = f.normal.dot(axis);
                            if ndot > 0.75 && ax_d > 0.0 {
                                pos_washer.push(fi);
                                pos_area += f.area;
                            } else if ndot < -0.75 && ax_d < 0.0 {
                                neg_washer.push(fi);
                                neg_area += f.area;
                            }
                        }
                    }
                    if pos_area > 1e-18 && neg_area > 1e-18 {
                        let t_pos = axis * (-(*preload_n) / pos_area);
                        let t_neg = axis * (*preload_n / neg_area);
                        for fi in pos_washer {
                            let f = &mesh.surface_faces[fi];
                            distribute_single_face_traction(mesh, f, t_pos, &mut rhs);
                        }
                        for fi in neg_washer {
                            let f = &mesh.surface_faces[fi];
                            distribute_single_face_traction(mesh, f, t_neg, &mut rhs);
                        }
                    } else {
                        // Fallback for open sleeve without end flanges: axial clamping toward bore midplane
                        let mut pos_b = Vec::new();
                        let mut neg_b = Vec::new();
                        let mut a_pos = 0.0;
                        let mut a_neg = 0.0;
                        for &fi in face_indices {
                            let f = &mesh.surface_faces[fi];
                            if (f.centroid - center).dot(axis) >= 0.0 {
                                pos_b.push(fi);
                                a_pos += f.area;
                            } else {
                                neg_b.push(fi);
                                a_neg += f.area;
                            }
                        }
                        if a_pos > 1e-18 {
                            let t = axis * (-(*preload_n) / a_pos);
                            for fi in pos_b {
                                distribute_single_face_traction(mesh, &mesh.surface_faces[fi], t, &mut rhs);
                            }
                        }
                        if a_neg > 1e-18 {
                            let t = axis * (*preload_n / a_neg);
                            for fi in neg_b {
                                distribute_single_face_traction(mesh, &mesh.surface_faces[fi], t, &mut rhs);
                            }
                        }
                    }
                }
            }
            StructuralLoad::Gravity(g) => {
                for (ei, elem) in mesh.elements.iter().enumerate() {
                    let density_scale = scale_per_elem.map(|s| s[ei]).unwrap_or(1.0);
                    let mat_e = mesh.material_for_element(ei, mat);
                    let (diag_mass, _vol) = crate::element::element_structural_mass(
                        elem,
                        &mesh.nodes,
                        mat_e.density * density_scale,
                        true,
                    )?;
                    for (local_i, &ni) in elem.nodes().iter().enumerate() {
                        add_vec3_rhs(&mut rhs, ni, *g * diag_mass[3 * local_i]);
                    }
                }
            }
            StructuralLoad::Centrifugal {
                omega_rad_s,
                axis,
                origin,
            } => {
                for (ei, elem) in mesh.elements.iter().enumerate() {
                    let density_scale = scale_per_elem.map(|s| s[ei]).unwrap_or(1.0);
                    let mat_e = mesh.material_for_element(ei, mat);
                    let f_c = element_centrifugal_load(
                        elem,
                        &mesh.nodes,
                        mat_e.density * density_scale,
                        *omega_rad_s,
                        *axis,
                        *origin,
                    )?;
                    for (&ni, fc_blk) in elem.nodes().iter().zip(f_c.chunks_exact(3)) {
                        add_slice3_rhs(&mut rhs, ni, fc_blk, 1.0);
                    }
                }
            }
            StructuralLoad::ThermalField {
                nodal_temp_c,
                ref_temp_c,
            } => {
                if nodal_temp_c.len() != n_nodes {
                    return Err(VoigtError::InvalidInput(format!(
                        "ThermalField length {} != num_nodes {}",
                        nodal_temp_c.len(),
                        n_nodes
                    )));
                }
                let dt: Vec<f64> = nodal_temp_c.iter().map(|&t| t - *ref_temp_c).collect();
                for (ei, elem) in mesh.elements.iter().enumerate() {
                    let scale = scale_per_elem.map(|s| s[ei]).unwrap_or(1.0);
                    let mat_e = mesh.material_for_element(ei, mat);
                    let f_th = element_thermal_load(elem, &mesh.nodes, mat_e, &dt)?;
                    for (&ni, ft_blk) in elem.nodes().iter().zip(f_th.chunks_exact(3)) {
                        add_slice3_rhs(&mut rhs, ni, ft_blk, scale);
                    }
                }
                nodal_dt = Some(dt);
            }
            StructuralLoad::PorePressure {
                nodal_pressure_pa,
                biot_alpha,
            } => {
                if nodal_pressure_pa.len() != n_nodes {
                    return Err(VoigtError::InvalidInput(format!(
                        "PorePressure length {} != num_nodes {}",
                        nodal_pressure_pa.len(),
                        n_nodes
                    )));
                }
                for (ei, elem) in mesh.elements.iter().enumerate() {
                    let scale = scale_per_elem.map(|s| s[ei]).unwrap_or(1.0);
                    let f_p =
                        element_pore_pressure_load(elem, &mesh.nodes, *biot_alpha, nodal_pressure_pa)?;
                    for (&ni, fp_blk) in elem.nodes().iter().zip(f_p.chunks_exact(3)) {
                        add_slice3_rhs(&mut rhs, ni, fp_blk, scale);
                    }
                }
            }
        }
    }

    Ok((rhs, nodal_dt))
}

#[inline(never)]
fn add_slice3_rhs(rhs: &mut [f64], ni: usize, src: &[f64], scale: f64) {
    for (dst, &sv) in rhs[3 * ni..3 * ni + 3].iter_mut().zip(src.iter()) {
        *dst += sv * scale;
    }
}

#[inline(never)]
fn add_vec3_rhs(rhs: &mut [f64], ni: usize, v: Vec3) {
    let dst = &mut rhs[3 * ni..3 * ni + 3];
    dst[0] += v.x;
    dst[1] += v.y;
    dst[2] += v.z;
}

fn apply_face_traction(
    mesh: &VolumeMesh,
    face_indices: &[usize],
    traction: Vec3,
    rhs: &mut [f64],
) -> Result<()> {
    for &fi in face_indices {
        let face = mesh.surface_faces.get(fi).ok_or_else(|| {
            VoigtError::InvalidInput(format!("Surface face index {fi} out of range"))
        })?;
        distribute_single_face_traction(mesh, face, traction, rhs);
    }
    Ok(())
}

/// Consistent surface traction distribution for linear tri/quad AND quadratic TET10 faces!
/// For a 6-node quadratic triangle (TET10 face), consistent integration of uniform traction assigns
/// 0 to the 3 corner nodes and 1/3 of face force to each of the 3 mid-edge nodes!
fn distribute_single_face_traction(
    mesh: &VolumeMesh,
    face: &crate::mesh::SurfaceFace,
    traction: Vec3,
    rhs: &mut [f64],
) {
    let total_f = traction * face.area;
    if let Element::Tet10(en) = mesh.elements[face.element_idx] {
        // Find the 3 mid-edge nodes belonging to this triangular face
        let corners = &face.nodes;
        if corners.len() == 3 {
            let edges = [(0usize, 1usize, 4usize), (1, 2, 5), (2, 0, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9)];
            let mut mid_nodes = [0usize; 3];
            let mut found = 0;
            for (ea, eb, mid_slot) in edges {
                let na = en[ea];
                let nb = en[eb];
                if corners.contains(&na) && corners.contains(&nb) && found < 3 {
                    mid_nodes[found] = en[mid_slot];
                    found += 1;
                }
            }
            if found == 3 {
                // Exact consistent integral of N_i over a 6-node quadratic triangle:
                // corners = 0, mid-edges = Area/3
                let w = 1.0 / 3.0;
                for &m in &mid_nodes {
                    add_vec3_rhs(rhs, m, total_f * w);
                }
                return;
            }
        }
    }
    let k = face.nodes.len() as f64;
    let f_node = total_f * (1.0 / k);
    for &ni in &face.nodes {
        add_vec3_rhs(rhs, ni, f_node);
    }
}

/// Exact surface Gauss quadrature for linearly varying hydrostatic pressure
/// `p(x) = rho * g * max(0, surface_level - x . up_hat)` along `-face.normal`.
fn apply_hydrostatic_face(
    mesh: &VolumeMesh,
    face: &crate::mesh::SurfaceFace,
    rho_g: f64,
    surface_level: f64,
    up_hat: Vec3,
    rhs: &mut [f64],
) {
    let dir = -face.normal;
    let eval_p = |x: Vec3| -> f64 { rho_g * (surface_level - x.dot(up_hat)).max(0.0) };

    if let &[n0, n1, n2, n3] = face.nodes.as_slice() {
        let n = [n0, n1, n2, n3];
        let p: [Vec3; 4] = std::array::from_fn(|i| mesh.nodes[n[i]]);
        const QUAD_CORNERS: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        for &xi in &GAUSS_2_PTS {
            for &eta in &GAUSS_2_PTS {
                let mut sf = [0.0; 4];
                let mut x = Vec3::ZERO;
                let mut dx_dxi = Vec3::ZERO;
                let mut dx_deta = Vec3::ZERO;
                for (a, &[si, ei]) in QUAD_CORNERS.iter().enumerate() {
                    let s = 0.25 * (1.0 + si * xi) * (1.0 + ei * eta);
                    let ds_dxi = 0.25 * si * (1.0 + ei * eta);
                    let ds_deta = 0.25 * (1.0 + si * xi) * ei;
                    sf[a] = s;
                    x += p[a] * s;
                    dx_dxi += p[a] * ds_dxi;
                    dx_deta += p[a] * ds_deta;
                }
                let da = dx_dxi.cross(dx_deta).norm();
                let press = eval_p(x);
                if press <= 0.0 || da <= 1e-24 {
                    continue;
                }
                let t_da = dir * (press * da);
                for (&ni, &w) in n.iter().zip(sf.iter()) {
                    add_vec3_rhs(rhs, ni, t_da * w);
                }
            }
        }
        return;
    }

    if let &[c0, c1, c2] = face.nodes.as_slice() {
        let p0 = mesh.nodes[c0];
        let p1 = mesh.nodes[c1];
        let p2 = mesh.nodes[c2];
        let area = face.area;

        if let Element::Tet10(en) = mesh.elements[face.element_idx] {
            if let Some(n6) = crate::element::tet10_face_nodes(en, [c0, c1, c2]) {
                let p6: [Vec3; 6] = std::array::from_fn(|i| mesh.nodes[n6[i]]);
                const TRI_4: [([f64; 3], f64); 4] = [
                    ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], -27.0 / 48.0),
                    ([0.6, 0.2, 0.2], 25.0 / 48.0),
                    ([0.2, 0.6, 0.2], 25.0 / 48.0),
                    ([0.2, 0.2, 0.6], 25.0 / 48.0),
                ];
                for ([l0, l1, l2], w) in TRI_4 {
                    let sf6 = [
                        l0 * (2.0 * l0 - 1.0),
                        l1 * (2.0 * l1 - 1.0),
                        l2 * (2.0 * l2 - 1.0),
                        4.0 * l0 * l1,
                        4.0 * l1 * l2,
                        4.0 * l2 * l0,
                    ];
                    let mut x = Vec3::ZERO;
                    for (&s, &pi) in sf6.iter().zip(p6.iter()) {
                        x += pi * s;
                    }
                    let press = eval_p(x);
                    if press <= 0.0 {
                        continue;
                    }
                    let t_wt = dir * (press * area * w);
                    for (&ni, &s) in n6.iter().zip(sf6.iter()) {
                        add_vec3_rhs(rhs, ni, t_wt * s);
                    }
                }
                return;
            }
        }

        const TRI_3: [[f64; 3]; 3] = [
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
        ];
        let tri_nodes = [c0, c1, c2];
        for [l0, l1, l2] in TRI_3 {
            let x = p0 * l0 + p1 * l1 + p2 * l2;
            let press = eval_p(x);
            if press <= 0.0 {
                continue;
            }
            let t_wt = dir * (press * area / 3.0);
            for (&ni, &s) in tri_nodes.iter().zip([l0, l1, l2].iter()) {
                rhs[3 * ni] += t_wt.x * s;
                rhs[3 * ni + 1] += t_wt.y * s;
                rhs[3 * ni + 2] += t_wt.z * s;
            }
        }
    }
}

/// Pre-factored / pre-built sparse linear solver reusable across multiple right-hand sides (loadcases / creep steps).
pub(crate) enum PreparedLinearSolver {
    DirectLdlt(SkylineLdlt),
    PcgIc0(Ic0Preconditioner),
    PcgBlockJacobi(BlockJacobi3Preconditioner, &'static str),
    PcgAmg(AmgPreconditioner, usize),
}

#[inline(never)]
fn direct_rel_residual(k: &CsrMatrix, u: &[f64], rhs: &[f64]) -> f64 {
    let res_vec = k.mul_vec(u);
    let mut r_sq = 0.0;
    let mut b_sq = 0.0;
    for (&b, &ku) in rhs.iter().zip(res_vec.iter()) {
        let diff = b - ku;
        r_sq += diff * diff;
        b_sq += b * b;
    }
    if b_sq > 1e-30 {
        (r_sq / b_sq).sqrt()
    } else {
        0.0
    }
}

impl PreparedLinearSolver {
    pub(crate) fn build(k: &CsrMatrix, solver: LinearSolverChoice) -> Result<Self> {
        let n_dof = k.nrows;
        let chosen = match solver {
            LinearSolverChoice::Auto => {
                if n_dof <= 1800 {
                    LinearSolverChoice::DirectLdlt
                } else if n_dof <= 8000 {
                    LinearSolverChoice::PcgIc0
                } else {
                    LinearSolverChoice::PcgAmg
                }
            }
            other => other,
        };
        match chosen {
            LinearSolverChoice::DirectLdlt => Ok(Self::DirectLdlt(SkylineLdlt::factorize(k)?)),
            LinearSolverChoice::PcgIc0 => {
                if let Some(ic0) = Ic0Preconditioner::build(k) {
                    Ok(Self::PcgIc0(ic0))
                } else {
                    Ok(Self::PcgBlockJacobi(
                        BlockJacobi3Preconditioner::build(k),
                        "PCG + Block-Jacobi(3x3) fallback",
                    ))
                }
            }
            LinearSolverChoice::PcgBlockJacobi => Ok(Self::PcgBlockJacobi(
                BlockJacobi3Preconditioner::build(k),
                "PCG + Block-Jacobi(3x3)",
            )),
            LinearSolverChoice::PcgAmg => {
                let amg = AmgPreconditioner::build(k, 3);
                let lvls = amg.num_levels();
                Ok(Self::PcgAmg(amg, lvls))
            }
            LinearSolverChoice::Auto => unreachable!(),
        }
    }

    pub(crate) fn name(&self) -> String {
        match self {
            Self::DirectLdlt(_) => "Direct RCM Skyline LDLT".to_string(),
            Self::PcgIc0(_) => "PCG + IC(0)".to_string(),
            Self::PcgBlockJacobi(_, label) => (*label).to_string(),
            Self::PcgAmg(_, n_lvls) => format!("PCG + AMG({n_lvls}-level Block-GS)"),
        }
    }

    pub(crate) fn solve(
        &self,
        k: &CsrMatrix,
        rhs: &[f64],
        u: &mut Vec<f64>,
        pcg_tol: f64,
        pcg_max_iters: usize,
    ) -> Result<(usize, f64, String)> {
        let name = self.name();
        match self {
            Self::DirectLdlt(factor) => {
                *u = factor.solve(rhs);
                Ok((1, direct_rel_residual(k, u, rhs), name))
            }
            Self::PcgIc0(ic0) => {
                let cfg = PcgConfig {
                    tol: pcg_tol,
                    max_iters: pcg_max_iters,
                };
                let stats = pcg_solve(k, rhs, u, ic0, cfg)?;
                Ok((stats.iterations, stats.relative_residual, name))
            }
            Self::PcgBlockJacobi(bj, _) => {
                let cfg = PcgConfig {
                    tol: pcg_tol,
                    max_iters: pcg_max_iters,
                };
                let stats = pcg_solve(k, rhs, u, bj, cfg)?;
                Ok((stats.iterations, stats.relative_residual, name))
            }
            Self::PcgAmg(amg, _) => {
                let cfg = PcgConfig {
                    tol: pcg_tol,
                    max_iters: pcg_max_iters,
                };
                let stats = pcg_solve(k, rhs, u, amg, cfg)?;
                Ok((stats.iterations, stats.relative_residual, name))
            }
        }
    }
}

/// Named loadcase for multi-loadcase envelope analysis (shares assembled K & preconditioner!).
#[derive(Debug, Clone)]
pub struct LoadcaseSpec {
    pub name: String,
    pub loads: Vec<StructuralLoad>,
    /// Optional per-loadcase prescribed displacement overrides/additions.
    pub prescribed_displacements: Vec<NodeConstraint>,
}

/// Individual solved loadcase entry inside a multi-loadcase envelope result.
#[derive(Debug, Clone)]
pub struct LoadcaseEntry {
    pub name: String,
    pub result: StaticResult,
}

/// Combined worst-case envelope across M static loadcases solved with shared K & preconditioner.
#[derive(Debug, Clone)]
pub struct LoadcaseEnvelopeResult {
    pub cases: Vec<LoadcaseEntry>,
    pub envelope_nodal_von_mises: Vec<f64>,
    pub envelope_governing_case_idx: Vec<usize>,
    pub envelope_max_von_mises: f64,
    pub envelope_max_von_mises_node: usize,
    pub envelope_max_von_mises_pos: Vec3,
    pub envelope_min_safety_factor: f64,
    pub envelope_max_displacement: f64,
    pub governing_loadcase: String,
    pub governing_loadcase_idx: usize,
    pub shared_setup_time_ms: f64,
    pub total_time_ms: f64,
    pub solver_name: String,
}

/// Solve a symmetric positive-definite linear system `K * u = rhs` using the selected Voigt backend.
pub(crate) fn solve_linear_system(
    k: &CsrMatrix,
    rhs: &[f64],
    u: &mut Vec<f64>,
    solver: LinearSolverChoice,
    pcg_tol: f64,
    pcg_max_iters: usize,
) -> Result<(usize, f64, String)> {
    let n_dof = k.nrows;
    let chosen = match solver {
        LinearSolverChoice::Auto => {
            if n_dof <= 1800 {
                LinearSolverChoice::DirectLdlt
            } else if n_dof <= 8000 {
                LinearSolverChoice::PcgIc0
            } else {
                LinearSolverChoice::PcgAmg
            }
        }
        other => other,
    };

    let result = match chosen {
        LinearSolverChoice::DirectLdlt => {
            let factor = SkylineLdlt::factorize(k)?;
            *u = factor.solve(rhs);
            (1, direct_rel_residual(k, u, rhs), "Direct RCM Skyline LDLT".to_string())
        }
        LinearSolverChoice::PcgIc0 => {
            let cfg = PcgConfig {
                tol: pcg_tol,
                max_iters: pcg_max_iters,
            };
            if let Some(ic0) = Ic0Preconditioner::build(k) {
                let stats = pcg_solve(k, rhs, u, &ic0, cfg)?;
                (
                    stats.iterations,
                    stats.relative_residual,
                    "PCG + IC(0)".to_string(),
                )
            } else {
                let bj = BlockJacobi3Preconditioner::build(k);
                let stats = pcg_solve(k, rhs, u, &bj, cfg)?;
                (
                    stats.iterations,
                    stats.relative_residual,
                    "PCG + Block-Jacobi(3x3) fallback".to_string(),
                )
            }
        }
        LinearSolverChoice::PcgBlockJacobi => {
            let cfg = PcgConfig {
                tol: pcg_tol,
                max_iters: pcg_max_iters,
            };
            let bj = BlockJacobi3Preconditioner::build(k);
            let stats = pcg_solve(k, rhs, u, &bj, cfg)?;
            (
                stats.iterations,
                stats.relative_residual,
                "PCG + Block-Jacobi(3x3)".to_string(),
            )
        }
        LinearSolverChoice::PcgAmg => {
            let cfg = PcgConfig {
                tol: pcg_tol,
                max_iters: pcg_max_iters,
            };
            let amg = AmgPreconditioner::build(k, 3);
            let n_lvls = amg.num_levels();
            let stats = pcg_solve(k, rhs, u, &amg, cfg)?;
            (
                stats.iterations,
                stats.relative_residual,
                format!("PCG + AMG({n_lvls}-level Block-GS)"),
            )
        }
        LinearSolverChoice::Auto => unreachable!(),
    };
    Ok(result)
}

/// Extract unique unilateral contact nodes with area-weighted unit outward normals and penalty stiffness.
struct ContactNodeSpec {
    node: usize,
    normal: Vec3,
    penalty_k: f64,
}

fn build_compression_contact_nodes(
    mesh: &VolumeMesh,
    supports: &[CompressionSupport],
    k_orig: &CsrMatrix,
) -> Result<Vec<ContactNodeSpec>> {
    let n_nodes = mesh.num_nodes();
    let mut normal_acc = vec![Vec3::ZERO; n_nodes];
    let mut pen_factor = vec![0.0_f64; n_nodes];
    let mut touched = vec![false; n_nodes];

    for sup in supports {
        let pf = sup.penalty_factor.max(10.0);
        for &fi in &sup.face_indices {
            let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                VoigtError::InvalidInput(format!("CompressionSupport face {fi} out of range"))
            })?;
            let w_n = face.normal * face.area.max(1e-18);
            for &ni in &face.nodes {
                normal_acc[ni] += w_n;
                pen_factor[ni] = pen_factor[ni].max(pf);
                touched[ni] = true;
            }
        }
    }

    let diag = k_orig.diagonal();
    let mut avg_d = 0.0;
    let mut cnt_d = 0usize;
    for (ni, &is_t) in touched.iter().enumerate() {
        if is_t {
            for axis in 0..3 {
                let dv = diag[3 * ni + axis];
                if dv > 0.0 && dv.is_finite() {
                    avg_d += dv;
                    cnt_d += 1;
                }
            }
        }
    }
    let ref_diag = if cnt_d > 0 {
        avg_d / cnt_d as f64
    } else {
        1.0e9
    };

    let mut out = Vec::new();
    for (ni, &is_t) in touched.iter().enumerate() {
        if is_t {
            let n_dir = normal_acc[ni].normalized();
            if n_dir.norm() > 0.5 {
                out.push(ContactNodeSpec {
                    node: ni,
                    normal: n_dir,
                    penalty_k: ref_diag * pen_factor[ni],
                });
            }
        }
    }
    Ok(out)
}

/// Assemble exact Gauss-integrated Winkler elastic foundation surface spring stiffness matrix
/// `K_f = int_Gamma N^T (k_n * (n x n) + k_t * (I - n x n)) N dGamma` across HEX8, TET4, and TET10 faces.
/// Returns `(K_f, stabilized_dofs, is_foundation_node)`.
pub fn assemble_foundation_stiffness(
    mesh: &VolumeMesh,
    foundations: &[ElasticFoundation],
) -> Result<(CsrMatrix, Vec<usize>, Vec<bool>)> {
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    let mut is_found_node = vec![false; n_nodes];
    if foundations.is_empty() {
        return Ok((
            CsrMatrix {
                nrows: n_dof,
                ncols: n_dof,
                row_ptr: vec![0; n_dof + 1],
                col_idx: Vec::new(),
                values: Vec::new(),
            },
            Vec::new(),
            is_found_node,
        ));
    }

    let est_entries: usize = foundations.iter().map(|f| f.face_indices.len() * 144).sum();
    let mut builder = TripletBuilder::with_capacity(n_dof, n_dof, est_entries.max(64));
    let mut stabilized_mask = vec![false; n_dof];

    for fd in foundations {
        if !(fd.k_normal.is_finite()
            && fd.k_tangent.is_finite()
            && fd.k_normal >= 0.0
            && fd.k_tangent >= 0.0)
        {
            return Err(VoigtError::InvalidInput(
                "Elastic foundation stiffness k_normal and k_tangent must be finite non-negative"
                    .into(),
            ));
        }
        if fd.k_normal == 0.0 && fd.k_tangent == 0.0 {
            continue;
        }
        let kn = fd.k_normal;
        let kt = fd.k_tangent;

        for &fi in &fd.face_indices {
            let face = mesh.surface_faces.get(fi).ok_or_else(|| {
                VoigtError::InvalidInput(format!("ElasticFoundation face {fi} out of range"))
            })?;
            let n = face.normal.to_array();
            // 3x3 symmetric surface spring tensor D_s = k_n (n x n) + k_t (I - n x n)
            let mut ds = [[0.0; 3]; 3];
            for (i, row) in ds.iter_mut().enumerate() {
                for (j, slot) in row.iter_mut().enumerate() {
                    let delta = if i == j { 1.0 } else { 0.0 };
                    *slot = (kn - kt) * n[i] * n[j] + kt * delta;
                }
            }

            let mark_node = |ni: usize, mask: &mut [bool], fnode: &mut [bool]| {
                fnode[ni] = true;
                for (ax, &nc) in n.iter().enumerate() {
                    if kt > 0.0 || (kn > 0.0 && nc.abs() > 0.1) {
                        mask[3 * ni + ax] = true;
                    }
                }
            };

            if let &[n0, n1, n2, n3] = face.nodes.as_slice() {
                let fnodes = [n0, n1, n2, n3];
                let pts: [Vec3; 4] = std::array::from_fn(|i| mesh.nodes[fnodes[i]]);
                for &ni in &fnodes {
                    mark_node(ni, &mut stabilized_mask, &mut is_found_node);
                }
                const QUAD_CORNERS: [[f64; 2]; 4] =
                    [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
                let mut m_ab = [[0.0; 4]; 4];
                for &xi in &GAUSS_2_PTS {
                    for &eta in &GAUSS_2_PTS {
                        let mut sf = [0.0; 4];
                        let mut dx_dxi = Vec3::ZERO;
                        let mut dx_deta = Vec3::ZERO;
                        for (a, &[si, ei]) in QUAD_CORNERS.iter().enumerate() {
                            sf[a] = 0.25 * (1.0 + si * xi) * (1.0 + ei * eta);
                            dx_dxi += pts[a] * (0.25 * si * (1.0 + ei * eta));
                            dx_deta += pts[a] * (0.25 * (1.0 + si * xi) * ei);
                        }
                        let da = dx_dxi.cross(dx_deta).norm();
                        for (a, &sa) in sf.iter().enumerate() {
                            for (b, &sb) in sf.iter().enumerate() {
                                m_ab[a][b] += sa * sb * da;
                            }
                        }
                    }
                }
                for (a, &na) in fnodes.iter().enumerate() {
                    for (b, &nb) in fnodes.iter().enumerate() {
                        let c = m_ab[a][b];
                        if c.abs() <= 1e-30 {
                            continue;
                        }
                        for (ia, row) in ds.iter().enumerate() {
                            for (ib, &dval) in row.iter().enumerate() {
                                let v = c * dval;
                                if v != 0.0 {
                                    builder.add(3 * na + ia, 3 * nb + ib, v);
                                }
                            }
                        }
                    }
                }
            } else if let &[c0, c1, c2] = face.nodes.as_slice() {
                let area = face.area;

                if let Element::Tet10(en) = mesh.elements[face.element_idx] {
                    if let Some(n6) = crate::element::tet10_face_nodes(en, [c0, c1, c2]) {
                        for &ni in &n6 {
                            mark_node(ni, &mut stabilized_mask, &mut is_found_node);
                        }
                        // Exact 7-point degree-5 symmetric Cowper/Dunavant triangle quadrature rule
                        const A1: f64 = 0.059_715_871_789_770;
                        const B1: f64 = 0.470_142_064_105_115;
                        const A2: f64 = 0.797_426_985_353_087;
                        const B2: f64 = 0.101_286_507_323_456;
                        const W0: f64 = 0.225;
                        const W1: f64 = 0.132_394_152_788_506;
                        const W2: f64 = 0.125_939_180_544_827;
                        const TRI_7: [([f64; 3], f64); 7] = [
                            ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], W0),
                            ([A1, B1, B1], W1),
                            ([B1, A1, B1], W1),
                            ([B1, B1, A1], W1),
                            ([A2, B2, B2], W2),
                            ([B2, A2, B2], W2),
                            ([B2, B2, A2], W2),
                        ];
                        let mut m_ab = [[0.0; 6]; 6];
                        for ([l0, l1, l2], w) in TRI_7 {
                            let sf6 = [
                                l0 * (2.0 * l0 - 1.0),
                                l1 * (2.0 * l1 - 1.0),
                                l2 * (2.0 * l2 - 1.0),
                                4.0 * l0 * l1,
                                4.0 * l1 * l2,
                                4.0 * l2 * l0,
                            ];
                            let da = area * w;
                            for (a, &sa) in sf6.iter().enumerate() {
                                for (b, &sb) in sf6.iter().enumerate() {
                                    m_ab[a][b] += sa * sb * da;
                                }
                            }
                        }
                        for (a, &na) in n6.iter().enumerate() {
                            for (b, &nb) in n6.iter().enumerate() {
                                let c = m_ab[a][b];
                                if c.abs() <= 1e-30 {
                                    continue;
                                }
                                for (ia, row) in ds.iter().enumerate() {
                                    for (ib, &dval) in row.iter().enumerate() {
                                        let v = c * dval;
                                        if v != 0.0 {
                                            builder.add(3 * na + ia, 3 * nb + ib, v);
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }

                // Exact analytical integral of N_a * N_b on a linear triangle: A/12 * (1 + delta_ab)
                let tri = [c0, c1, c2];
                for &ni in &tri {
                    mark_node(ni, &mut stabilized_mask, &mut is_found_node);
                }
                for (a, &na) in tri.iter().enumerate() {
                    for (b, &nb) in tri.iter().enumerate() {
                        let c = if a == b { area / 6.0 } else { area / 12.0 };
                        for (ia, row) in ds.iter().enumerate() {
                            for (ib, &dval) in row.iter().enumerate() {
                                let v = c * dval;
                                if v != 0.0 {
                                    builder.add(3 * na + ia, 3 * nb + ib, v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let stabilized_dofs: Vec<usize> = stabilized_mask
        .iter()
        .enumerate()
        .filter_map(|(d, &s)| if s { Some(d) } else { None })
        .collect();
    Ok((builder.build_csr(), stabilized_dofs, is_found_node))
}

/// Solve a 3D static structural problem (linear elastic, orthotropic composite, or unilateral
/// compression-only active-set contact) end-to-end with ZZ error estimation & Tsai-Wu failure evaluation.
pub fn solve_static(mesh: &VolumeMesh, problem: &StaticProblem) -> Result<StaticResult> {
    mesh.validate_materials(&problem.material)?;
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;

    let t_asm = Timer::now();
    let (k_struct, total_volume) = assemble_structural_stiffness(
        mesh,
        &problem.material,
        problem.incompatible_modes,
        problem.element_stiffness_scale.as_deref(),
    )?;
    let (k_found, found_dofs, is_found_node) =
        assemble_foundation_stiffness(mesh, &problem.foundations)?;
    let k_orig = if problem.foundations.is_empty() {
        k_struct.clone()
    } else {
        k_struct.add_scaled(1.0, &k_found, 1.0)
    };
    let (f_orig, nodal_dt) = assemble_structural_rhs(
        mesh,
        &problem.material,
        &problem.loads,
        problem.element_stiffness_scale.as_deref(),
    )?;

    // Build Dirichlet fixed DOF list (deduplicated)
    let mut fixed_map = vec![None::<f64>; n_dof];
    for c in &problem.constraints {
        if c.node >= n_nodes {
            return Err(VoigtError::InvalidInput(format!(
                "Constraint node {} out of range (num_nodes={n_nodes})",
                c.node
            )));
        }
        for axis in 0..3 {
            if c.mask[axis] {
                fixed_map[3 * c.node + axis] = Some(c.values[axis]);
            }
        }
    }
    let mut fixed_pairs = Vec::new();
    let mut fixed_dofs = Vec::new();
    for (dof, val) in fixed_map.iter().enumerate() {
        if let Some(v) = *val {
            fixed_pairs.push((dof, v));
            fixed_dofs.push(dof);
        }
    }

    let contact_nodes = if problem.compression_supports.is_empty() {
        Vec::new()
    } else {
        build_compression_contact_nodes(mesh, &problem.compression_supports, &k_orig)?
    };

    // Singularity & rigid-body constraint check BEFORE solving (including foundation & active contact DOFs)
    let mut check_dofs = fixed_dofs.clone();
    check_dofs.extend_from_slice(&found_dofs);
    for cn in &contact_nodes {
        let n_arr = cn.normal.to_array();
        for (axis, &nc) in n_arr.iter().enumerate() {
            if nc.abs() > 0.25 {
                check_dofs.push(3 * cn.node + axis);
            }
        }
    }
    crate::math::compact_sort_usize(&mut check_dofs);
    check_dofs.dedup();
    k_orig.check_constraint_sufficiency(3, &check_dofs)?;

    let assembly_time_ms = t_asm.elapsed_ms();

    // Solve linear system (or iterative active-set unilateral compression-only contact)
    let t_solve = Timer::now();
    let mut u = problem
        .initial_guess
        .clone()
        .filter(|g| g.len() == n_dof)
        .unwrap_or_else(|| vec![0.0; n_dof]);
    for &(dof, val) in &fixed_pairs {
        u[dof] = val;
    }

    let mut total_iters = 0usize;
    let mut relative_residual = 0.0;
    let mut solver_name = String::new();
    let mut active_contact = vec![true; contact_nodes.len()];
    let mut contact_iterations = 0usize;

    if contact_nodes.is_empty() {
        let mut k = k_orig.clone();
        let mut rhs = f_orig.clone();
        k.apply_dirichlet(&mut rhs, &fixed_pairs);
        let (iters, rel, name) = solve_linear_system(
            &k,
            &rhs,
            &mut u,
            problem.solver,
            problem.pcg_tol,
            problem.pcg_max_iters,
        )?;
        total_iters = iters;
        relative_residual = rel;
        solver_name = name;
    } else {
        let max_contact_iters = 30usize;
        for c_iter in 0..max_contact_iters {
            contact_iterations = c_iter + 1;
            let mut k = k_orig.clone();
            let mut rhs = f_orig.clone();
            for (cn, &is_act) in contact_nodes.iter().zip(active_contact.iter()) {
                if is_act {
                    let nv = cn.normal.to_array();
                    let kp = cn.penalty_k;
                    for a in 0..3 {
                        for b in 0..3 {
                            let val = kp * nv[a] * nv[b];
                            if val.abs() > 0.0 {
                                k.add_in_place(3 * cn.node + a, 3 * cn.node + b, val);
                            }
                        }
                    }
                }
            }
            k.apply_dirichlet(&mut rhs, &fixed_pairs);
            let (iters, rel, name) = solve_linear_system(
                &k,
                &rhs,
                &mut u,
                problem.solver,
                problem.pcg_tol,
                problem.pcg_max_iters,
            )?;
            total_iters += iters;
            relative_residual = rel;
            solver_name = format!("{name} + Active-Set Contact");

            // Signorini complementarity update:
            // u_n = u_i . n_outward > 0 => penetrating into rigid base (compression -> ACTIVE)
            // u_n < 0 => lifting off rigid base (tension -> DETACHED)
            let u_max = u.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())).max(1e-12);
            let tol_n = 1e-13 * u_max;
            let mut changed = 0usize;
            for (cn, act) in contact_nodes.iter().zip(active_contact.iter_mut()) {
                let ui = crate::element::dof_vec3(&u, cn.node);
                let u_n = ui.dot(cn.normal);
                let next_act = if *act { u_n >= -tol_n } else { u_n > tol_n };
                if next_act != *act {
                    *act = next_act;
                    changed += 1;
                }
            }
            if changed == 0 {
                break;
            }
        }
    }
    let solve_time_ms = t_solve.elapsed_ms();

    let contact_active_nodes = active_contact.iter().filter(|&&a| a).count();
    let contact_detached_nodes = active_contact.len() - contact_active_nodes;

    let mut is_active_contact_node = vec![false; n_nodes];
    for (cn, &is_act) in contact_nodes.iter().zip(active_contact.iter()) {
        if is_act {
            is_active_contact_node[cn.node] = true;
        }
    }
    for (ni, &is_f) in is_found_node.iter().enumerate() {
        if is_f {
            is_active_contact_node[ni] = true;
        }
    }

    postprocess_static_solution(
        mesh,
        problem,
        &k_struct,
        &f_orig,
        nodal_dt.as_deref(),
        &fixed_map,
        &is_active_contact_node,
        contact_active_nodes,
        contact_detached_nodes,
        contact_iterations,
        u,
        total_volume,
        assembly_time_ms,
        solve_time_ms,
        total_iters,
        relative_residual,
        solver_name,
    )
}

/// Solve multiple static loadcases on the same mesh and boundary conditions while assembling
/// the global stiffness matrix `K` and building the AMG / IC(0) / Skyline LDL^T preconditioner
/// **EXACTLY ONCE**, returning both per-loadcase results and the worst-case structural envelope!
pub fn solve_static_loadcases(
    mesh: &VolumeMesh,
    base_problem: &StaticProblem,
    loadcases: &[LoadcaseSpec],
) -> Result<LoadcaseEnvelopeResult> {
    if loadcases.is_empty() {
        return Err(VoigtError::inv("solve_static_loadcases requires at least 1 loadcase"));
    }
    mesh.validate_materials(&base_problem.material)?;
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;

    let t_total = Timer::now();
    let t_setup = Timer::now();

    let mut cases = Vec::with_capacity(loadcases.len());
    let shared_setup_time_ms;
    let solver_name;

    if !base_problem.compression_supports.is_empty() {
        shared_setup_time_ms = t_setup.elapsed_ms();
        for lc in loadcases {
            let mut prob = base_problem.clone();
            prob.loads.extend(lc.loads.iter().cloned());
            prob.constraints
                .extend(lc.prescribed_displacements.iter().copied());
            let res = solve_static(mesh, &prob)?;
            cases.push(LoadcaseEntry {
                name: lc.name.clone(),
                result: res,
            });
        }
        solver_name = cases[0].result.solver_name.clone();
    } else {
        let (k_struct, total_volume) = assemble_structural_stiffness(
            mesh,
            &base_problem.material,
            base_problem.incompatible_modes,
            base_problem.element_stiffness_scale.as_deref(),
        )?;
        let (k_found, found_dofs, is_found_node) =
            assemble_foundation_stiffness(mesh, &base_problem.foundations)?;
        let k_orig = if base_problem.foundations.is_empty() {
            k_struct.clone()
        } else {
            k_struct.add_scaled(1.0, &k_found, 1.0)
        };

        let mut fixed_map = vec![None::<f64>; n_dof];
        for c in &base_problem.constraints {
            if c.node >= n_nodes {
                return Err(VoigtError::InvalidInput(format!(
                    "Constraint node {} out of range (num_nodes={n_nodes})",
                    c.node
                )));
            }
            for axis in 0..3 {
                if c.mask[axis] {
                    fixed_map[3 * c.node + axis] = Some(c.values[axis]);
                }
            }
        }
        let mut fixed_pairs = Vec::new();
        let mut fixed_dofs = Vec::new();
        for (dof, val) in fixed_map.iter().enumerate() {
            if let Some(v) = *val {
                fixed_pairs.push((dof, v));
                fixed_dofs.push(dof);
            }
        }

        let mut check_dofs = fixed_dofs.clone();
        check_dofs.extend_from_slice(&found_dofs);
        k_orig.check_constraint_sufficiency(3, &check_dofs)?;

        // Apply Dirichlet elimination to K ONCE and pre-build the reusable solver/preconditioner!
        let mut k_bc = k_orig.clone();
        let mut dummy_rhs = vec![0.0; n_dof];
        k_bc.apply_dirichlet(&mut dummy_rhs, &fixed_pairs);
        let k_bc_diag = k_bc.diagonal();
        let prepared = PreparedLinearSolver::build(&k_bc, base_problem.solver)?;
        solver_name = prepared.name();
        shared_setup_time_ms = t_setup.elapsed_ms();

        let base_has_nonzero_bc = fixed_pairs.iter().any(|&(_, v)| v != 0.0);
        let base_nonzero_bc_shift = if base_has_nonzero_bc {
            let mut u_bc = vec![0.0; n_dof];
            for &(dof, v) in &fixed_pairs {
                u_bc[dof] = v;
            }
            k_orig.mul_vec(&u_bc)
        } else {
            Vec::new()
        };

        for lc in loadcases {
            // Check whether this loadcase introduces constrained DOFs outside the shared Dirichlet mask
            let mut introduces_new_dof = false;
            for c in &lc.prescribed_displacements {
                if c.node >= n_nodes {
                    return Err(VoigtError::InvalidInput(format!(
                        "Loadcase '{}' constraint node {} out of range (num_nodes={n_nodes})",
                        lc.name, c.node
                    )));
                }
                for axis in 0..3 {
                    if c.mask[axis] && fixed_map[3 * c.node + axis].is_none() {
                        introduces_new_dof = true;
                    }
                }
            }
            if introduces_new_dof {
                let mut prob = base_problem.clone();
                prob.loads.extend(lc.loads.iter().cloned());
                prob.constraints
                    .extend(lc.prescribed_displacements.iter().copied());
                let res = solve_static(mesh, &prob)?;
                cases.push(LoadcaseEntry {
                    name: lc.name.clone(),
                    result: res,
                });
                continue;
            }

            let t_case = Timer::now();
            let mut combined_loads = base_problem.loads.clone();
            combined_loads.extend(lc.loads.iter().cloned());
            let (f_orig, nodal_dt) = assemble_structural_rhs(
                mesh,
                &base_problem.material,
                &combined_loads,
                base_problem.element_stiffness_scale.as_deref(),
            )?;

            let (lc_fixed_map, lc_fixed_pairs, lc_shift_owned) =
                if lc.prescribed_displacements.is_empty() {
                    (None, None, None)
                } else {
                    let mut map = fixed_map.clone();
                    for c in &lc.prescribed_displacements {
                        for axis in 0..3 {
                            if c.mask[axis] {
                                map[3 * c.node + axis] = Some(c.values[axis]);
                            }
                        }
                    }
                    let mut pairs = Vec::with_capacity(fixed_pairs.len());
                    let mut u_bc = vec![0.0; n_dof];
                    let mut any_nz = false;
                    for (dof, val) in map.iter().enumerate() {
                        if let Some(v) = *val {
                            pairs.push((dof, v));
                            if v != 0.0 {
                                u_bc[dof] = v;
                                any_nz = true;
                            }
                        }
                    }
                    let shift = if any_nz {
                        Some(k_orig.mul_vec(&u_bc))
                    } else {
                        None
                    };
                    (Some(map), Some(pairs), shift)
                };

            let eff_fixed_map = lc_fixed_map.as_deref().unwrap_or(&fixed_map);
            let eff_fixed_pairs = lc_fixed_pairs.as_deref().unwrap_or(&fixed_pairs);
            let eff_shift = if lc.prescribed_displacements.is_empty() {
                if base_has_nonzero_bc {
                    Some(base_nonzero_bc_shift.as_slice())
                } else {
                    None
                }
            } else {
                lc_shift_owned.as_deref()
            };

            let mut rhs = f_orig.clone();
            if let Some(shift) = eff_shift {
                for (r, &s) in rhs.iter_mut().zip(shift.iter()) {
                    *r -= s;
                }
            }
            for &(dof, v) in eff_fixed_pairs {
                rhs[dof] = k_bc_diag[dof] * v;
            }

            let mut u = vec![0.0; n_dof];
            for &(dof, v) in eff_fixed_pairs {
                u[dof] = v;
            }
            let (iters, rel, s_name) = prepared.solve(
                &k_bc,
                &rhs,
                &mut u,
                base_problem.pcg_tol,
                base_problem.pcg_max_iters,
            )?;
            let case_solve_ms = t_case.elapsed_ms();

            let res = postprocess_static_solution(
                mesh,
                base_problem,
                &k_struct,
                &f_orig,
                nodal_dt.as_deref(),
                eff_fixed_map,
                &is_found_node,
                0,
                0,
                0,
                u,
                total_volume,
                0.0,
                case_solve_ms,
                iters,
                rel,
                s_name,
            )?;
            cases.push(LoadcaseEntry {
                name: lc.name.clone(),
                result: res,
            });
        }
    }

    let mut env_vm = vec![0.0_f64; n_nodes];
    let mut env_gov = vec![0usize; n_nodes];
    let mut env_max_vm = 0.0_f64;
    let mut env_max_vm_node = 0usize;
    let mut env_min_fos = f64::INFINITY;
    let mut env_max_disp = 0.0_f64;
    let mut gov_idx = 0usize;

    for (ci, entry) in cases.iter().enumerate() {
        let r = &entry.result;
        if r.min_safety_factor < env_min_fos {
            env_min_fos = r.min_safety_factor;
            gov_idx = ci;
        }
        if r.max_displacement > env_max_disp {
            env_max_disp = r.max_displacement;
        }
        for (ni, &vm) in r.nodal_von_mises.iter().enumerate() {
            if vm > env_vm[ni] {
                env_vm[ni] = vm;
                env_gov[ni] = ci;
            }
            if vm > env_max_vm {
                env_max_vm = vm;
                env_max_vm_node = ni;
            }
        }
    }
    if !env_min_fos.is_finite() {
        env_min_fos = 999.0;
    }

    let governing_loadcase = cases[gov_idx].name.clone();

    Ok(LoadcaseEnvelopeResult {
        cases,
        envelope_nodal_von_mises: env_vm,
        envelope_governing_case_idx: env_gov,
        envelope_max_von_mises: env_max_vm,
        envelope_max_von_mises_node: env_max_vm_node,
        envelope_max_von_mises_pos: mesh.nodes[env_max_vm_node],
        envelope_min_safety_factor: env_min_fos,
        envelope_max_displacement: env_max_disp,
        governing_loadcase,
        governing_loadcase_idx: gov_idx,
        shared_setup_time_ms,
        total_time_ms: t_total.elapsed_ms(),
        solver_name,
    })
}

/// Shared nodal displacement, reaction force/moment, compliance & per-anchor 6-DOF reaction post-processor
/// reused across linear static, J2 plasticity, Norton creep, and Total Lagrangian / hyperelastic solvers.
pub(crate) struct DispReactionSummary {
    pub displacements: Vec<Vec3>,
    pub max_disp: f64,
    pub max_disp_node: usize,
    pub applied_sum: Vec3,
    pub applied_moment_sum: Vec3,
    pub reaction_sum: Vec3,
    pub reaction_moment_sum: Vec3,
    pub compliance: f64,
    pub anchor_reactions: Vec<AnchorReaction>,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_displacements_and_reactions(
    nodes: &[Vec3],
    u: &[f64],
    f_ext: &[f64],
    f_int: &[f64],
    fixed_map: &[Option<f64>],
    extra_reaction_nodes: &[bool],
    reaction_groups: &[ReactionGroup],
) -> DispReactionSummary {
    let n_nodes = nodes.len();
    let mut displacements = Vec::with_capacity(n_nodes);
    let mut max_disp = 0.0_f64;
    let mut max_disp_node = 0usize;
    let mut applied_sum = Vec3::ZERO;
    let mut applied_moment_sum = Vec3::ZERO;
    let mut reaction_sum = Vec3::ZERO;
    let mut reaction_moment_sum = Vec3::ZERO;
    let mut nodal_reactions = vec![Vec3::ZERO; n_nodes];
    let mut is_reaction_node = vec![false; n_nodes];
    let mut compliance = 0.0;

    for (i, (((((uc, fe), fi), fm), (&pos, &ex_r)), (ir, nr))) in u
        .chunks_exact(3)
        .zip(f_ext.chunks_exact(3))
        .zip(f_int.chunks_exact(3))
        .zip(fixed_map.chunks_exact(3))
        .zip(nodes.iter().zip(extra_reaction_nodes.iter()))
        .zip(is_reaction_node.iter_mut().zip(nodal_reactions.iter_mut()))
        .enumerate()
    {
        let &[ux, uy, uz] = uc else { continue };
        let d = Vec3::new(ux, uy, uz);
        let mag = d.norm();
        if mag > max_disp {
            max_disp = mag;
            max_disp_node = i;
        }
        displacements.push(d);

        let &[fx, fy, fz] = fe else { continue };
        let fi_ext = Vec3::new(fx, fy, fz);
        applied_sum += fi_ext;
        applied_moment_sum += pos.cross(fi_ext);
        let mut r_arr = [0.0; 3];
        let mut any_rx = false;
        for axis in 0..3 {
            compliance += uc[axis] * fe[axis];
            if fm[axis].is_some() || ex_r {
                r_arr[axis] = fi[axis] - fe[axis];
                any_rx = true;
            }
        }
        if any_rx {
            let r_node = Vec3::new(r_arr[0], r_arr[1], r_arr[2]);
            *ir = true;
            *nr = r_node;
            reaction_sum += r_node;
            reaction_moment_sum += pos.cross(r_node);
        }
    }

    let anchor_reactions = compute_anchor_reactions(
        nodes,
        &nodal_reactions,
        &is_reaction_node,
        extra_reaction_nodes,
        reaction_groups,
    );
    DispReactionSummary {
        displacements,
        max_disp,
        max_disp_node,
        applied_sum,
        applied_moment_sum,
        reaction_sum,
        reaction_moment_sum,
        compliance,
        anchor_reactions,
    }
}

#[allow(clippy::too_many_arguments)]
fn postprocess_static_solution(
    mesh: &VolumeMesh,
    problem: &StaticProblem,
    k_orig: &CsrMatrix,
    f_orig: &[f64],
    nodal_dt: Option<&[f64]>,
    fixed_map: &[Option<f64>],
    is_active_contact_node: &[bool],
    contact_active_nodes: usize,
    contact_detached_nodes: usize,
    contact_iterations: usize,
    u: Vec<f64>,
    total_volume: f64,
    assembly_time_ms: f64,
    solve_time_ms: f64,
    total_iters: usize,
    relative_residual: f64,
    solver_name: String,
) -> Result<StaticResult> {
    let n_nodes = mesh.num_nodes();
    let ku = k_orig.mul_vec(&u);
    let DispReactionSummary {
        displacements,
        max_disp,
        max_disp_node,
        applied_sum,
        applied_moment_sum,
        reaction_sum,
        reaction_moment_sum,
        compliance,
        anchor_reactions,
    } = compute_displacements_and_reactions(
        &mesh.nodes,
        &u,
        f_orig,
        &ku,
        fixed_map,
        is_active_contact_node,
        &problem.reaction_groups,
    );

    // Stress recovery with volume-weighted nodal averaging (multi-material exact!)
    let multi = mesh.is_multi_material();
    let d_table: Vec<[[f64; 6]; 6]> = if multi {
        mesh.materials
            .iter()
            .map(Material::elasticity_matrix_voigt)
            .collect()
    } else {
        vec![problem.material.elasticity_matrix_voigt()]
    };
    let d_mat = d_table[0];
    let n_elem = mesh.num_elements();
    let mut elem_stresses = Vec::with_capacity(n_elem);
    let mut elem_vm = Vec::with_capacity(n_elem);
    let mut nodal_acc = vec![[0.0; 6]; n_nodes];
    let mut nodal_wt = vec![0.0; n_nodes];
    let mut exact_mass_kg = 0.0;
    let n_mats = if multi { mesh.materials.len() } else { 1 };
    let mut reg_elems = vec![0usize; n_mats];
    let mut reg_vol = vec![0.0_f64; n_mats];
    let mut reg_mass = vec![0.0_f64; n_mats];
    let mut reg_max_vm = vec![0.0_f64; n_mats];

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let scale = problem
            .element_stiffness_scale
            .as_ref()
            .map(|s| s[ei])
            .unwrap_or(1.0);
        let mi = if multi {
            mesh.material_index_for_element(ei)
        } else {
            0
        };
        let mat_e = mesh.material_for_element(ei, &problem.material);
        let d_e = &d_table[mi];
        let (center_s, node_s_list, vol) = element_stress_recovery(
            elem,
            &mesh.nodes,
            mat_e,
            d_e,
            &u,
            nodal_dt,
            problem.incompatible_modes,
        )?;
        let e_mass = vol * mat_e.density * scale;
        exact_mass_kg += e_mass;
        let scaled_center = StressTensor::from_voigt(center_s.voigt.map(|v| v * scale));
        let c_vm = scaled_center.von_mises();
        if multi {
            reg_elems[mi] += 1;
            reg_vol[mi] += vol;
            reg_mass[mi] += e_mass;
            let mut local_peak = c_vm;
            for ns in &node_s_list {
                local_peak = local_peak.max(ns.von_mises() * scale);
            }
            reg_max_vm[mi] = reg_max_vm[mi].max(local_peak);
        }
        elem_vm.push(c_vm);
        elem_stresses.push(scaled_center);

        let w = vol.max(1e-24);
        for (&ni, ns) in elem.nodes().iter().zip(node_s_list.iter()) {
            for (acc, &sv) in nodal_acc[ni].iter_mut().zip(ns.voigt.iter()) {
                *acc += sv * scale * w;
            }
            nodal_wt[ni] += w;
        }
    }

    let mut nodal_stresses = Vec::with_capacity(n_nodes);
    let mut nodal_vm = Vec::with_capacity(n_nodes);
    let mut max_vm = 0.0;
    let mut max_vm_node = 0usize;
    let mut max_p1 = f64::NEG_INFINITY;
    let mut min_p3 = f64::INFINITY;

    let has_tw = problem.material.ortho_strength.is_some();
    let mut nodal_tw_vec = if has_tw {
        Vec::with_capacity(n_nodes)
    } else {
        Vec::new()
    };
    let mut max_tw_fi = 0.0_f64;
    let mut min_tw_sr = 999.0_f64;

    for i in 0..n_nodes {
        let inv_w = if nodal_wt[i] > 1e-30 {
            1.0 / nodal_wt[i]
        } else {
            0.0
        };
        let v = nodal_acc[i].map(|x| x * inv_w);
        let st = StressTensor::from_voigt(v);
        let vm = st.von_mises();
        let [p1, _, p3] = st.principal_stresses();
        if vm > max_vm {
            max_vm = vm;
            max_vm_node = i;
        }
        max_p1 = max_p1.max(p1);
        min_p3 = min_p3.min(p3);
        if let Some((fi, sr)) = problem.material.tsai_wu_eval(&st) {
            max_tw_fi = max_tw_fi.max(fi);
            min_tw_sr = min_tw_sr.min(sr);
            nodal_tw_vec.push(fi);
        }
        nodal_stresses.push(st);
        nodal_vm.push(vm);
    }

    let (nodal_tsai_wu, max_tsai_wu_index, min_tsai_wu_fos) = if has_tw {
        (Some(nodal_tw_vec), Some(max_tw_fi), Some(min_tw_sr))
    } else {
        (None, None, None)
    };

    // Zienkiewicz-Zhu (ZZ) energy-norm discretization error estimator
    let (zz_error_pct, element_zz_error_pct) = compute_zz_error_estimator(
        mesh,
        &problem.material,
        &d_mat,
        &u,
        &nodal_stresses,
        nodal_dt,
        problem.incompatible_modes,
        problem.element_stiffness_scale.as_deref(),
    )?;

    let mut material_regions = Vec::new();
    let mut multi_min_fos = 999.0_f64;
    if multi {
        for (mi, mat_m) in mesh.materials.iter().enumerate() {
            if reg_elems[mi] == 0 {
                continue;
            }
            let r_fos = if reg_max_vm[mi] > 1e-6 {
                (mat_m.yield_strength / reg_max_vm[mi]).min(999.0)
            } else {
                999.0
            };
            multi_min_fos = multi_min_fos.min(r_fos);
            material_regions.push(MaterialRegionSummary {
                material_index: mi,
                material_id: mat_m.id.clone(),
                element_count: reg_elems[mi],
                volume_m3: reg_vol[mi],
                mass_kg: reg_mass[mi],
                yield_strength_mpa: mat_m.yield_strength * 1e-6,
                max_von_mises_mpa: reg_max_vm[mi] * 1e-6,
                min_safety_factor: r_fos,
            });
        }
    }

    let yield_s = problem.material.yield_strength;
    let vm_fos = if max_vm > 1e-6 {
        yield_s / max_vm
    } else {
        999.0
    };
    let min_safety_factor = if let Some(tw_fos) = min_tsai_wu_fos {
        tw_fos
    } else if multi && !material_regions.is_empty() {
        multi_min_fos
    } else {
        vm_fos
    };
    let yield_ratio = if let Some(tw_fi) = max_tsai_wu_index {
        tw_fi.sqrt()
    } else if multi && min_safety_factor > 1e-6 {
        1.0 / min_safety_factor
    } else {
        max_vm / yield_s
    };

    let effective_mass = exact_mass_kg;

    Ok(StaticResult {
        displacements,
        raw_u: u,
        nodal_stresses,
        nodal_von_mises: nodal_vm,
        element_stresses: elem_stresses,
        element_von_mises: elem_vm,
        max_displacement: max_disp,
        max_displacement_node: max_disp_node,
        max_von_mises: max_vm,
        max_von_mises_node: max_vm_node,
        max_von_mises_pos: mesh.nodes[max_vm_node],
        max_principal_stress: max_p1,
        min_principal_stress: min_p3,
        min_safety_factor,
        yield_ratio,
        nodal_tsai_wu,
        max_tsai_wu_index,
        min_tsai_wu_fos,
        zz_error_pct,
        element_zz_error_pct,
        contact_active_nodes,
        contact_detached_nodes,
        contact_iterations,
        compliance,
        total_volume,
        total_mass_kg: effective_mass,
        applied_force_sum: applied_sum,
        reaction_force_sum: reaction_sum,
        applied_moment_sum,
        reaction_moment_sum,
        anchor_reactions,
        material_regions,
        assembly_time_ms,
        solve_time_ms,
        iterations: total_iters,
        relative_residual,
        solver_name,
    })
}

/// Partition nodal reaction forces and moments about the global origin across named boundary
/// reaction groups without double-counting shared corner/edge nodes so that
/// `sum(anchor.force_n) == reaction_force_sum` and `sum(anchor.moment_nm) == reaction_moment_sum`.
pub(crate) fn compute_anchor_reactions(
    nodes: &[Vec3],
    nodal_reactions: &[Vec3],
    is_reaction_node: &[bool],
    is_contact_node: &[bool],
    groups: &[ReactionGroup],
) -> Vec<AnchorReaction> {
    let n_nodes = nodes.len();
    let mut dedup_groups: Vec<(String, Vec<usize>)> = Vec::new();
    let mut claim_count = vec![0usize; n_nodes];

    for g in groups {
        let mut uniq: Vec<usize> = g
            .nodes
            .iter()
            .copied()
            .filter(|&ni| ni < n_nodes && is_reaction_node[ni])
            .collect();
        crate::math::compact_sort_usize(&mut uniq);
        uniq.dedup();
        if uniq.is_empty() {
            continue;
        }
        for &ni in &uniq {
            claim_count[ni] += 1;
        }
        dedup_groups.push((g.name.clone(), uniq));
    }

    let mut out = Vec::with_capacity(dedup_groups.len() + 2);
    for (name, g_nodes) in dedup_groups {
        let mut f_sum = Vec3::ZERO;
        let mut m_sum = Vec3::ZERO;
        let mut c_sum = Vec3::ZERO;
        for &ni in &g_nodes {
            let share = 1.0 / claim_count[ni].max(1) as f64;
            let r = nodal_reactions[ni] * share;
            f_sum += r;
            m_sum += nodes[ni].cross(r);
            c_sum += nodes[ni];
        }
        let cnt = g_nodes.len();
        out.push(AnchorReaction {
            anchor: name,
            node_count: cnt,
            force_n: f_sum,
            moment_nm: m_sum,
            centroid_m: c_sum * (1.0 / cnt.max(1) as f64),
        });
    }

    // Account for any remaining constrained or active compression-contact nodes not covered by a named group
    let mut rem_contact = Vec::new();
    let mut rem_fixed = Vec::new();
    for ni in 0..n_nodes {
        if is_reaction_node[ni] && claim_count[ni] == 0 {
            if is_contact_node.get(ni).copied().unwrap_or(false) {
                rem_contact.push(ni);
            } else {
                rem_fixed.push(ni);
            }
        }
    }
    for (label, list) in [("fixed_boundary", rem_fixed), ("compression_contact", rem_contact)] {
        if list.is_empty() {
            continue;
        }
        let mut f_sum = Vec3::ZERO;
        let mut m_sum = Vec3::ZERO;
        let mut c_sum = Vec3::ZERO;
        for &ni in &list {
            let r = nodal_reactions[ni];
            f_sum += r;
            m_sum += nodes[ni].cross(r);
            c_sum += nodes[ni];
        }
        let cnt = list.len();
        out.push(AnchorReaction {
            anchor: label.into(),
            node_count: cnt,
            force_n: f_sum,
            moment_nm: m_sum,
            centroid_m: c_sum * (1.0 / cnt.max(1) as f64),
        });
    }

    out
}

/// Specification for an ASME BPVC Section VIII Division 2 3D Stress Classification Line (SCL).
#[derive(Debug, Clone)]
pub struct SclSpec {
    pub name: String,
    pub p0: Vec3,
    pub p1: Vec3,
    /// Number of sample points along `[p0, p1]` (forced odd >= 5 for exact Simpson integration; default 21).
    pub num_samples: usize,
}

/// ASME BPVC Section VIII Division 2 3D Stress Linearization output along a thickness line `p0 -> p1`.
#[derive(Debug, Clone)]
pub struct StressLinearizationResult {
    pub name: String,
    pub p0: Vec3,
    pub p1: Vec3,
    pub thickness_m: f64,
    pub num_samples: usize,
    /// Membrane stress tensor [Pa] (thickness average).
    pub membrane_tensor: StressTensor,
    /// Linearized bending stress tensor [Pa] at end `p1` (negated at `p0`).
    pub bending_tensor: StressTensor,
    /// Membrane equivalent (Von Mises) stress P_m [MPa].
    pub membrane_vm_mpa: f64,
    /// Linearized bending equivalent (Von Mises) stress P_b [MPa].
    pub bending_vm_mpa: f64,
    /// Combined Membrane + Bending equivalent stress at `p0` [MPa].
    pub membrane_plus_bending_p0_mpa: f64,
    /// Combined Membrane + Bending equivalent stress at `p1` [MPa].
    pub membrane_plus_bending_p1_mpa: f64,
    /// Maximum Membrane + Bending equivalent stress `max(p0, p1)` [MPa].
    pub membrane_plus_bending_max_mpa: f64,
    /// Peak (nonlinear residual F = sigma_total - (sigma_m +/- sigma_b)) equivalent stress [MPa].
    pub peak_vm_mpa: f64,
    /// ASME VIII-2 design allowable S_m = min(2/3 * Sy, Su / 2.4) [MPa].
    pub allowable_sm_mpa: f64,
    /// Membrane safety factor S_m / P_m.
    pub membrane_fos: f64,
    /// Membrane + Bending safety factor (1.5 * S_m) / (P_m + P_b).
    pub membrane_bending_fos: f64,
    pub asme_passes: bool,
}

/// Locate point `x` inside `mesh` using exact isoparametric element inversion (TET4 barycentric,
/// TET10 quadratic with Newton polish, HEX8 trilinear with Newton polish).
/// Returns `(element_index, shape_weights, num_element_nodes)` for the best-containing element.
fn locate_point_in_mesh(mesh: &VolumeMesh, x: Vec3) -> Option<(usize, [f64; 10], usize)> {
    let bb = mesh.bbox();
    let pad = (bb.diagonal() * 1e-4).max(1e-7);

    let mut best_violation = f64::INFINITY;
    let mut best_match: Option<(usize, [f64; 10], usize)> = None;

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let en = elem.nodes();
        let mut emin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut emax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &ni in en {
            let p = mesh.nodes[ni];
            emin = emin.min_comp(p);
            emax = emax.max_comp(p);
        }
        if x.x < emin.x - pad
            || x.x > emax.x + pad
            || x.y < emin.y - pad
            || x.y > emax.y + pad
            || x.z < emin.z - pad
            || x.z > emax.z + pad
        {
            continue;
        }

        match *elem {
            Element::Tet4(n) => {
                let p0 = mesh.nodes[n[0]];
                let d1 = mesh.nodes[n[1]] - p0;
                let d2 = mesh.nodes[n[2]] - p0;
                let d3 = mesh.nodes[n[3]] - p0;
                let mat = Mat3([[d1.x, d2.x, d3.x], [d1.y, d2.y, d3.y], [d1.z, d2.z, d3.z]]);
                if let Some((inv, _)) = mat.inverse() {
                    let rhs = (x - p0).to_array();
                    let [r, s, t] = inv.mul_vec(rhs);
                    let l0 = 1.0 - r - s - t;
                    let lam = [l0, r, s, t];
                    let viol = lam.iter().map(|&v| (-v).max(0.0)).fold(0.0_f64, f64::max);
                    if viol < best_violation {
                        best_violation = viol;
                        let mut w = [0.0; 10];
                        w[0] = lam[0];
                        w[1] = lam[1];
                        w[2] = lam[2];
                        w[3] = lam[3];
                        best_match = Some((ei, w, 4));
                        if viol <= 1e-6 {
                            return best_match;
                        }
                    }
                }
            }
            Element::Tet10(n) => {
                let p0 = mesh.nodes[n[0]];
                let d1 = mesh.nodes[n[1]] - p0;
                let d2 = mesh.nodes[n[2]] - p0;
                let d3 = mesh.nodes[n[3]] - p0;
                let mat = Mat3([[d1.x, d2.x, d3.x], [d1.y, d2.y, d3.y], [d1.z, d2.z, d3.z]]);
                if let Some((inv, _)) = mat.inverse() {
                    let rhs = (x - p0).to_array();
                    let [mut r, mut s, mut t] = inv.mul_vec(rhs);
                    let pts: [Vec3; 10] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                    for _ in 0..4 {
                        let (sf, dn) = tet10_shape(r, s, t);
                        let mut x_est = Vec3::ZERO;
                        for (&wt, &pi) in sf.iter().zip(pts.iter()) {
                            x_est += pi * wt;
                        }
                        let err = x - x_est;
                        if err.norm() <= 1e-12 {
                            break;
                        }
                        let jac = jacobian_from_dn(&pts, &dn);
                        if let Some((j_inv, _)) = jac.inverse() {
                            let delta = j_inv.mul_vec(err.to_array());
                            r += delta[0];
                            s += delta[1];
                            t += delta[2];
                        } else {
                            break;
                        }
                    }
                    let l0 = 1.0 - r - s - t;
                    let viol = [l0, r, s, t]
                        .iter()
                        .map(|&v| (-v).max(0.0))
                        .fold(0.0_f64, f64::max);
                    if viol < best_violation {
                        best_violation = viol;
                        let (sf, _) = tet10_shape(r, s, t);
                        best_match = Some((ei, sf, 10));
                        if viol <= 1e-6 {
                            return best_match;
                        }
                    }
                }
            }
            Element::Hex8(n) => {
                let pts: [Vec3; 8] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let mut xi = 0.0_f64;
                let mut eta = 0.0_f64;
                let mut zeta = 0.0_f64;
                let mut converged = false;
                for _ in 0..8 {
                    let (sf, dn) = hex8_shape(xi, eta, zeta);
                    let mut x_est = Vec3::ZERO;
                    for (&wt, &pi) in sf.iter().zip(pts.iter()) {
                        x_est += pi * wt;
                    }
                    let err = x - x_est;
                    if err.norm() <= 1e-12 {
                        converged = true;
                        break;
                    }
                    let jac = jacobian_from_dn(&pts, &dn);
                    if let Some((j_inv, _)) = jac.inverse() {
                        let d = j_inv.mul_vec(err.to_array());
                        xi = (xi + d[0]).clamp(-3.0, 3.0);
                        eta = (eta + d[1]).clamp(-3.0, 3.0);
                        zeta = (zeta + d[2]).clamp(-3.0, 3.0);
                    } else {
                        break;
                    }
                }
                if converged || (xi.abs().max(eta.abs()).max(zeta.abs()) <= 1.05) {
                    let viol = (xi.abs() - 1.0)
                        .max(eta.abs() - 1.0)
                        .max(zeta.abs() - 1.0)
                        .max(0.0);
                    if viol < best_violation {
                        best_violation = viol;
                        let (sf, _) = hex8_shape(
                            xi.clamp(-1.0, 1.0),
                            eta.clamp(-1.0, 1.0),
                            zeta.clamp(-1.0, 1.0),
                        );
                        let mut w = [0.0; 10];
                        w[..8].copy_from_slice(&sf);
                        best_match = Some((ei, w, 8));
                        if viol <= 1e-6 {
                            return best_match;
                        }
                    }
                }
            }
        }
    }

    best_match
}

/// Interpolate the 3D Voigt stress tensor at an arbitrary point `x` inside `mesh` using exact
/// element isoparametric shape functions (TET4 barycentric, TET10 quadratic, HEX8 trilinear Newton).
pub fn sample_stress_at_point(
    mesh: &VolumeMesh,
    nodal_stresses: &[StressTensor],
    x: Vec3,
) -> StressTensor {
    if let Some((ei, w, cnt)) = locate_point_in_mesh(mesh, x) {
        let en = mesh.elements[ei].nodes();
        let mut v = [0.0; 6];
        for (&ni, &wt) in en.iter().take(cnt).zip(w.iter()) {
            for (dst, &sv) in v.iter_mut().zip(nodal_stresses[ni].voigt.iter()) {
                *dst += wt * sv;
            }
        }
        return StressTensor::from_voigt(v);
    }

    // Fallback: nearest mesh node stress
    let nearest = mesh
        .nodes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (**a - x).norm_sq().total_cmp(&(**b - x).norm_sq()))
        .map(|(i, _)| i)
        .unwrap_or(0);
    nodal_stresses
        .get(nearest)
        .copied()
        .unwrap_or_else(|| StressTensor::from_voigt([0.0; 6]))
}

/// Interpolate the 3D displacement vector `u(x)` from a global FEA solution vector `global_u`
/// (`len == 3 * global_mesh.num_nodes()`) at point `x` using exact isoparametric shape functions.
pub fn sample_displacement_at_point(
    global_mesh: &VolumeMesh,
    global_u: &[f64],
    x: Vec3,
) -> Vec3 {
    if let Some((ei, w, cnt)) = locate_point_in_mesh(global_mesh, x) {
        let en = global_mesh.elements[ei].nodes();
        let mut u = Vec3::ZERO;
        for (&ni, &wt) in en.iter().take(cnt).zip(w.iter()) {
            if 3 * ni + 2 < global_u.len() {
                u += crate::element::dof_vec3(global_u, ni) * wt;
            }
        }
        return u;
    }

    let nearest = global_mesh
        .nodes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (**a - x).norm_sq().total_cmp(&(**b - x).norm_sq()))
        .map(|(i, _)| i)
        .unwrap_or(0);
    if 3 * nearest + 2 < global_u.len() {
        crate::element::dof_vec3(global_u, nearest)
    } else {
        Vec3::ZERO
    }
}

/// Specification for a 3D local FEA submodel (`submodel(box=[x0,y0,z0, x1,y1,z1], size=...)`).
#[derive(Debug, Clone)]
pub struct SubmodelSpec {
    pub min: Vec3,
    pub max: Vec3,
    pub cell_size_m: f64,
}

/// Results of a 3D FEA cut-boundary submodeling solve.
#[derive(Debug, Clone)]
pub struct SubmodelResult {
    pub sub_mesh: VolumeMesh,
    pub static_result: StaticResult,
    pub cut_boundary_faces: usize,
    pub cut_boundary_nodes: usize,
    pub max_cut_disp_mismatch_m: f64,
    pub global_max_von_mises: f64,
    pub submodel_max_von_mises: f64,
}

/// Extract prescribed displacement constraints on all nodes belonging to `cut_faces` of `sub_mesh`
/// (including quadratic mid-edge nodes on TET10 faces!) by exact isoparametric interpolation of
/// `global_u` on `global_mesh`.
pub fn extract_cut_boundary_displacements(
    global_mesh: &VolumeMesh,
    global_u: &[f64],
    sub_mesh: &VolumeMesh,
    cut_faces: &[usize],
) -> Result<Vec<NodeConstraint>> {
    if global_u.len() != 3 * global_mesh.num_nodes() {
        return Err(VoigtError::InvalidInput(format!(
            "global_u length {} != 3 * global_mesh.num_nodes() ({})",
            global_u.len(),
            3 * global_mesh.num_nodes()
        )));
    }
    let n_sub = sub_mesh.num_nodes();
    let mut seen = vec![false; n_sub];
    let mut cut_nodes = Vec::new();
    for &fi in cut_faces {
        let face = sub_mesh.surface_faces.get(fi).ok_or_else(|| {
            VoigtError::InvalidInput(format!("Submodel cut face index {fi} out of range"))
        })?;
        for &ni in &face.nodes {
            if !seen[ni] {
                seen[ni] = true;
                cut_nodes.push(ni);
            }
        }
        // Also collect mid-edge nodes for TET10 faces so quadratic faces stay strictly C0-continuous
        if let Element::Tet10(en) = sub_mesh.elements[face.element_idx] {
            let corners = &face.nodes;
            let edges = [
                (0usize, 1usize, 4usize),
                (1, 2, 5),
                (2, 0, 6),
                (0, 3, 7),
                (1, 3, 8),
                (2, 3, 9),
            ];
            for (ea, eb, ms) in edges {
                let na = en[ea];
                let nb = en[eb];
                if corners.contains(&na) && corners.contains(&nb) {
                    let mid = en[ms];
                    if !seen[mid] {
                        seen[mid] = true;
                        cut_nodes.push(mid);
                    }
                }
            }
        }
    }
    crate::math::compact_sort_usize(&mut cut_nodes);

    let mut constraints = Vec::with_capacity(cut_nodes.len());
    for ni in cut_nodes {
        let u_interp = sample_displacement_at_point(global_mesh, global_u, sub_mesh.nodes[ni]);
        constraints.push(NodeConstraint::prescribed_all(ni, u_interp));
    }
    Ok(constraints)
}

/// Automatically detect all surface faces of `sub_mesh` that lie on cut planes of `[box_min, box_max]`
/// strictly inside the global mesh bounding box (excluding original free exterior faces).
pub fn detect_submodel_cut_faces(
    global_mesh: &VolumeMesh,
    sub_mesh: &VolumeMesh,
    box_min: Vec3,
    box_max: Vec3,
) -> Vec<usize> {
    let g_bb = global_mesh.bbox();
    let g_sz = g_bb.size();
    let s_bb = sub_mesh.bbox();
    let s_sz = s_bb.size();
    let tol_x = (s_sz.x * 0.03).max(g_sz.x * 0.005).max(1e-5);
    let tol_y = (s_sz.y * 0.03).max(g_sz.y * 0.005).max(1e-5);
    let tol_z = (s_sz.z * 0.03).max(g_sz.z * 0.005).max(1e-5);

    let cut_min_x = box_min.x > g_bb.min.x + tol_x;
    let cut_max_x = box_max.x < g_bb.max.x - tol_x;
    let cut_min_y = box_min.y > g_bb.min.y + tol_y;
    let cut_max_y = box_max.y < g_bb.max.y - tol_y;
    let cut_min_z = box_min.z > g_bb.min.z + tol_z;
    let cut_max_z = box_max.z < g_bb.max.z - tol_z;

    sub_mesh.select_faces(|f| {
        (cut_min_x && (f.centroid.x - s_bb.min.x).abs() <= tol_x && f.normal.x < -0.5)
            || (cut_max_x && (f.centroid.x - s_bb.max.x).abs() <= tol_x && f.normal.x > 0.5)
            || (cut_min_y && (f.centroid.y - s_bb.min.y).abs() <= tol_y && f.normal.y < -0.5)
            || (cut_max_y && (f.centroid.y - s_bb.max.y).abs() <= tol_y && f.normal.y > 0.5)
            || (cut_min_z && (f.centroid.z - s_bb.min.z).abs() <= tol_z && f.normal.z < -0.5)
            || (cut_max_z && (f.centroid.z - s_bb.max.z).abs() <= tol_z && f.normal.z > 0.5)
    })
}

/// Solve a refined 3D local FEA submodel driven by exact isoparametric cut-boundary displacements
/// transferred from a global `StaticResult`.
pub fn solve_submodel(
    global_mesh: &VolumeMesh,
    global_result: &StaticResult,
    sub_mesh: VolumeMesh,
    material: Material,
    cut_faces: &[usize],
    local_loads: Vec<StructuralLoad>,
    extra_constraints: Vec<NodeConstraint>,
) -> Result<SubmodelResult> {
    if cut_faces.is_empty() && extra_constraints.is_empty() {
        return Err(VoigtError::inv("Submodel requires at least one cut-boundary face or constraint"));
    }
    let cut_constraints =
        extract_cut_boundary_displacements(global_mesh, &global_result.raw_u, &sub_mesh, cut_faces)?;
    let cut_nodes: Vec<usize> = cut_constraints.iter().map(|c| c.node).collect();

    let mut prob = StaticProblem::new(material);
    prob.constraints = extra_constraints;
    prob.constraints.extend(cut_constraints.iter().copied());
    prob.reaction_groups.push(ReactionGroup {
        name: "cut_boundary".into(),
        nodes: cut_nodes.clone(),
    });
    prob.loads = local_loads;

    let sub_res = solve_static(&sub_mesh, &prob)?;
    let mut max_mismatch = 0.0_f64;
    for c in &cut_constraints {
        let u_sub = sub_res.displacements[c.node];
        let u_ref = Vec3::new(c.values[0], c.values[1], c.values[2]);
        max_mismatch = max_mismatch.max((u_sub - u_ref).norm());
    }

    Ok(SubmodelResult {
        sub_mesh,
        cut_boundary_faces: cut_faces.len(),
        cut_boundary_nodes: cut_nodes.len(),
        max_cut_disp_mismatch_m: max_mismatch,
        global_max_von_mises: global_result.max_von_mises,
        submodel_max_von_mises: sub_res.max_von_mises,
        static_result: sub_res,
    })
}

/// Evaluate ASME BPVC Section VIII Division 2 3D Stress Linearization along a Stress Classification Line (SCL).
/// Decomposes sampled 3D stress tensors into Membrane (`P_m`), Linearized Bending (`P_b`),
/// Combined (`P_m + P_b`), and nonlinear Peak (`F`) equivalent stresses via composite Simpson integration.
pub fn linearize_stress_line(
    mesh: &VolumeMesh,
    mat: &Material,
    nodal_stresses: &[StressTensor],
    spec: &SclSpec,
) -> Result<StressLinearizationResult> {
    let thickness = (spec.p1 - spec.p0).norm();
    if !(thickness.is_finite() && thickness > 1e-9) {
        return Err(VoigtError::InvalidInput(format!(
            "SCL '{}' requires distinct endpoints p0 != p1",
            spec.name
        )));
    }
    let raw_n = spec.num_samples.max(5);
    let n = if raw_n % 2 == 0 { raw_n + 1 } else { raw_n }; // odd for exact composite Simpson
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let u = i as f64 / (n - 1) as f64;
        let pt = spec.p0 + (spec.p1 - spec.p0) * u;
        samples.push(sample_stress_at_point(mesh, nodal_stresses, pt));
    }

    // Composite Simpson integration over xi in [-1, 1] (step dxi = 2 / (n - 1)):
    //   sigma_m = (1/2) * int_{-1}^{1} sigma(xi) dxi
    //   sigma_b = (3/2) * int_{-1}^{1} sigma(xi) * xi dxi
    let dxi = 2.0 / (n - 1) as f64;
    let mut sig_m = [0.0; 6];
    let mut sig_b = [0.0; 6];
    for (i, st) in samples.iter().enumerate() {
        let xi = -1.0 + i as f64 * dxi;
        let simp_w = if i == 0 || i + 1 == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let w = simp_w * (dxi / 3.0);
        for c in 0..6 {
            sig_m[c] += 0.5 * w * st.voigt[c];
            sig_b[c] += 1.5 * w * st.voigt[c] * xi;
        }
    }

    let mut sig_mb0 = [0.0; 6];
    let mut sig_mb1 = [0.0; 6];
    for ((dst0, dst1), (&m, &b)) in sig_mb0
        .iter_mut()
        .zip(sig_mb1.iter_mut())
        .zip(sig_m.iter().zip(sig_b.iter()))
    {
        *dst0 = m - b;
        *dst1 = m + b;
    }

    // Nonlinear peak residual F(xi) = sigma_total(xi) - (sigma_m + xi * sigma_b)
    let mut max_peak_pa = 0.0_f64;
    for (i, st) in samples.iter().enumerate() {
        let xi = -1.0 + i as f64 * dxi;
        let f_voigt = std::array::from_fn(|c| st.voigt[c] - (sig_m[c] + xi * sig_b[c]));
        max_peak_pa = max_peak_pa.max(StressTensor::from_voigt(f_voigt).von_mises());
    }

    let membrane_tensor = StressTensor::from_voigt(sig_m);
    let bending_tensor = StressTensor::from_voigt(sig_b);
    let pm_mpa = membrane_tensor.von_mises() * 1e-6;
    let pb_mpa = bending_tensor.von_mises() * 1e-6;
    let mb0_mpa = StressTensor::from_voigt(sig_mb0).von_mises() * 1e-6;
    let mb1_mpa = StressTensor::from_voigt(sig_mb1).von_mises() * 1e-6;
    let mb_max_mpa = mb0_mpa.max(mb1_mpa);
    let peak_mpa = max_peak_pa * 1e-6;

    // ASME Section VIII Div 2 design stress intensity S_m = min(2/3 * Sy, Su / 2.4)
    let sm_mpa = ((2.0 / 3.0) * mat.yield_strength)
        .min(mat.ultimate_strength / 2.4)
        .max(1.0)
        * 1e-6;
    let membrane_fos = if pm_mpa > 1e-6 {
        (sm_mpa / pm_mpa).min(999.0)
    } else {
        999.0
    };
    let membrane_bending_fos = if mb_max_mpa > 1e-6 {
        ((1.5 * sm_mpa) / mb_max_mpa).min(999.0)
    } else {
        999.0
    };
    let asme_passes = pm_mpa <= sm_mpa && mb_max_mpa <= 1.5 * sm_mpa;

    Ok(StressLinearizationResult {
        name: spec.name.clone(),
        p0: spec.p0,
        p1: spec.p1,
        thickness_m: thickness,
        num_samples: n,
        membrane_tensor,
        bending_tensor,
        membrane_vm_mpa: pm_mpa,
        bending_vm_mpa: pb_mpa,
        membrane_plus_bending_p0_mpa: mb0_mpa,
        membrane_plus_bending_p1_mpa: mb1_mpa,
        membrane_plus_bending_max_mpa: mb_max_mpa,
        peak_vm_mpa: peak_mpa,
        allowable_sm_mpa: sm_mpa,
        membrane_fos,
        membrane_bending_fos,
        asme_passes,
    })
}

/// Specification for 6-DOF Superelement Port Compliance & Stiffness Matrix extraction
/// (`C_6x6` and `K_6x6 = C^-1`) at a named interface face using a single pre-factored `K`.
#[derive(Debug, Clone)]
pub struct PortStiffnessProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub foundations: Vec<ElasticFoundation>,
    pub port_name: String,
    pub port_face_indices: Vec<usize>,
    pub incompatible_modes: bool,
    pub solver: LinearSolverChoice,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
}

impl PortStiffnessProblem {
    pub fn new(material: Material, port_name: impl Into<String>, port_face_indices: Vec<usize>) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            foundations: Vec::new(),
            port_name: port_name.into(),
            port_face_indices,
            incompatible_modes: true,
            solver: LinearSolverChoice::Auto,
            pcg_tol: 1e-11,
            pcg_max_iters: 12_000,
        }
    }

    pub fn fix_nodes(&mut self, nodes: &[usize]) {
        for &n in nodes {
            self.constraints.push(NodeConstraint::fixed_all(n));
        }
    }
}

/// Complete 6-DOF Superelement Port Compliance (`C_6x6`) & Stiffness (`K_6x6 = C^-1`) result
/// in generalized order `[Fx, Fy, Fz, Mx, My, Mz]` <-> `[ux, uy, uz, rx, ry, rz]` (SI: m, rad, N, N*m).
#[derive(Debug, Clone)]
pub struct PortStiffnessResult {
    pub port_name: String,
    pub port_centroid_m: Vec3,
    pub port_area_m2: f64,
    pub port_node_count: usize,
    /// Symmetrized 6x6 compliance matrix C [m/N, m/(N*m), rad/N, rad/(N*m)].
    pub compliance_6x6: [[f64; 6]; 6],
    /// Exact inverse 6x6 superelement stiffness matrix K = C^-1 [N/m, N/rad, N*m/m, N*m/rad].
    pub stiffness_6x6: [[f64; 6]; 6],
    /// Direct unconstrained translational stiffnesses `[1/C_xx, 1/C_yy, 1/C_zz]` in [N/mm].
    pub direct_stiffness_n_per_mm: [f64; 3],
    /// Direct unconstrained rotational stiffnesses `[(pi/180)/C_rx, ...]` in [N*m/deg].
    pub rotational_stiffness_nm_per_deg: [f64; 3],
    /// Minimum principal translational stiffness [N/mm] and unit direction vector.
    pub min_trans_stiffness_n_per_mm: f64,
    pub min_trans_stiffness_dir: [f64; 3],
    /// Maxwell-Betti reciprocity relative asymmetry `||C_raw - C_raw^T||_F / ||C_raw||_F`.
    pub reciprocity_rel_err: f64,
    /// Inversion accuracy residual `||K * C - I_6||_F`.
    pub inversion_residual: f64,
    /// Unit-load displacement fields for each of the 6 generalized unit loads (for VTU / HTML5).
    pub unit_displacements: [Vec<Vec3>; 6],
    pub total_mass_kg: f64,
    pub solver_name: String,
    pub assembly_time_ms: f64,
    pub solve_time_ms: f64,
}

/// Invert a symmetric 6x6 matrix with diagonal equilibration (handles mixed m/N vs rad/(N*m) scaling!).
fn invert_6x6_scaled(a: &[[f64; 6]; 6]) -> Result<[[f64; 6]; 6]> {
    let mut scale = [1.0; 6];
    for i in 0..6 {
        let d = a[i][i].abs();
        if !(d.is_finite() && d > 1e-30) {
            return Err(VoigtError::sing("6x6 port compliance matrix has zero/non-finite diagonal"));
        }
        scale[i] = d.sqrt();
    }
    let mut aug = [[0.0; 12]; 6];
    for i in 0..6 {
        for j in 0..6 {
            aug[i][j] = a[i][j] / (scale[i] * scale[j]);
        }
        aug[i][6 + i] = 1.0;
    }
    // Gauss-Jordan elimination with partial pivoting
    for col in 0..6 {
        let mut piv = col;
        let mut best = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-14 {
            return Err(VoigtError::sing("6x6 port compliance matrix is singular (port may be collinear or constrained)"));
        }
        if piv != col {
            aug.swap(col, piv);
        }
        let diag = aug[col][col];
        for cell in aug[col].iter_mut().skip(col) {
            *cell /= diag;
        }
        let piv_row = aug[col];
        for (r, row) in aug.iter_mut().enumerate() {
            if r == col {
                continue;
            }
            let f = row[col];
            if f != 0.0 {
                for (dst, &pv) in row.iter_mut().zip(piv_row.iter()).skip(col) {
                    *dst -= f * pv;
                }
            }
        }
    }
    let mut inv = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            inv[i][j] = aug[i][6 + j] / (scale[i] * scale[j]);
        }
    }
    Ok(inv)
}

/// Extract exact 6-DOF Superelement Compliance (`C_6x6`) & Stiffness (`K_6x6 = C^-1`) matrix at a
/// port interface using a variational RBE3 coupling operator `W = M_w H G^-1` and ONE pre-factored `K`.
pub fn solve_port_stiffness(
    mesh: &VolumeMesh,
    problem: &PortStiffnessProblem,
) -> Result<PortStiffnessResult> {
    mesh.validate_materials(&problem.material)?;
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    if n_nodes == 0 || mesh.num_elements() == 0 {
        return Err(VoigtError::mesh("Cannot extract port stiffness on empty mesh"));
    }
    if problem.port_face_indices.is_empty() {
        return Err(VoigtError::InvalidInput(format!(
            "Port '{}' selected zero surface faces",
            problem.port_name
        )));
    }

    // 1. Build consistent positive nodal area weights on the port surface (HEX8, TET4, TET10)
    let mut node_w = vec![0.0_f64; n_nodes];
    let mut total_area = 0.0;
    for &fi in &problem.port_face_indices {
        let face = mesh.surface_faces.get(fi).ok_or_else(|| {
            VoigtError::InvalidInput(format!("Port face index {fi} out of range"))
        })?;
        total_area += face.area;
        if face.nodes.len() == 3 {
            if let Element::Tet10(en) = mesh.elements[face.element_idx] {
                let c0 = face.nodes[0];
                let c1 = face.nodes[1];
                let c2 = face.nodes[2];
                let edges = [
                    (0usize, 1usize, 4usize),
                    (1, 2, 5),
                    (2, 0, 6),
                    (0, 3, 7),
                    (1, 3, 8),
                    (2, 3, 9),
                ];
                let find_mid = |u: usize, v: usize| -> Option<usize> {
                    for (ea, eb, ms) in edges {
                        let na = en[ea];
                        let nb = en[eb];
                        if (na == u && nb == v) || (na == v && nb == u) {
                            return Some(en[ms]);
                        }
                    }
                    None
                };
                if let (Some(m01), Some(m12), Some(m20)) =
                    (find_mid(c0, c1), find_mid(c1, c2), find_mid(c2, c0))
                {
                    let wc = face.area / 12.0;
                    let wm = face.area * 0.25;
                    for ni in [c0, c1, c2] {
                        node_w[ni] += wc;
                    }
                    for ni in [m01, m12, m20] {
                        node_w[ni] += wm;
                    }
                    continue;
                }
            }
        }
        let w_each = face.area / face.nodes.len().max(1) as f64;
        for &ni in &face.nodes {
            node_w[ni] += w_each;
        }
    }
    if total_area <= 1e-20 {
        return Err(VoigtError::InvalidInput(format!(
            "Port '{}' has zero total area",
            problem.port_name
        )));
    }

    let mut port_nodes = Vec::new();
    let mut centroid = Vec3::ZERO;
    for (ni, &w) in node_w.iter().enumerate() {
        if w > 0.0 {
            port_nodes.push((ni, w));
            centroid += mesh.nodes[ni] * w;
        }
    }
    centroid = centroid * (1.0 / total_area);

    // 2. Assemble 6x6 port area-inertia Gram matrix G = sum_i w_i H_i^T H_i and invert G
    let h_block = |r: Vec3| -> [[f64; 6]; 3] {
        [
            [1.0, 0.0, 0.0, 0.0, r.z, -r.y],
            [0.0, 1.0, 0.0, -r.z, 0.0, r.x],
            [0.0, 0.0, 1.0, r.y, -r.x, 0.0],
        ]
    };
    let mut gram = [[0.0; 6]; 6];
    for &(ni, w) in &port_nodes {
        let hi = h_block(mesh.nodes[ni] - centroid);
        for (p, grow) in gram.iter_mut().enumerate() {
            for (q, cell) in grow.iter_mut().enumerate() {
                let dot = hi[0][p] * hi[0][q] + hi[1][p] * hi[1][q] + hi[2][p] * hi[2][q];
                *cell += w * dot;
            }
        }
    }
    let gram_inv = invert_6x6_scaled(&gram)?;

    // Build variational RBE3 operator W (6 load vectors in R^{3N}): W_i = w_i * H_i * G^{-1}
    let mut w_cols = vec![vec![0.0; n_dof]; 6];
    for &(ni, w) in &port_nodes {
        let hi = h_block(mesh.nodes[ni] - centroid);
        for col in 0..6 {
            for axis in 0..3 {
                let mut val = 0.0;
                for k in 0..6 {
                    val += hi[axis][k] * gram_inv[k][col];
                }
                w_cols[col][3 * ni + axis] = w * val;
            }
        }
    }

    // 3. Assemble K (+ elastic foundations) & pre-factor ONCE via PreparedLinearSolver
    let t_asm = Timer::now();
    let (k_struct, total_volume) =
        assemble_structural_stiffness(mesh, &problem.material, problem.incompatible_modes, None)?;
    let (k_found, found_dofs, _) = assemble_foundation_stiffness(mesh, &problem.foundations)?;
    let mut k_bc = if problem.foundations.is_empty() {
        k_struct
    } else {
        k_struct.add_scaled(1.0, &k_found, 1.0)
    };

    let mut fixed_dofs = Vec::new();
    let mut fixed_pairs = Vec::new();
    let mut is_fixed = vec![false; n_dof];
    for c in &problem.constraints {
        if c.node >= n_nodes {
            return Err(VoigtError::inv("Constraint node out of range"));
        }
        for axis in 0..3 {
            if c.mask[axis] {
                let dof = 3 * c.node + axis;
                if !is_fixed[dof] {
                    is_fixed[dof] = true;
                    fixed_dofs.push(dof);
                    fixed_pairs.push((dof, 0.0));
                }
            }
        }
    }
    let mut check_dofs = fixed_dofs.clone();
    check_dofs.extend_from_slice(&found_dofs);
    k_bc.check_constraint_sufficiency(3, &check_dofs)?;

    let mut dummy_rhs = vec![0.0; n_dof];
    k_bc.apply_dirichlet(&mut dummy_rhs, &fixed_pairs);
    let prepared = PreparedLinearSolver::build(&k_bc, problem.solver)?;
    let solver_name = format!("6-DOF Superelement ({})", prepared.name());
    let assembly_time_ms = t_asm.elapsed_ms();

    // 4. Solve K * U^{(j)} = W^{(j)} for all 6 generalized unit loads reusing ONE factorization!
    let t_solve = Timer::now();
    let mut u_cols = Vec::with_capacity(6);
    for w_col in &w_cols {
        let mut rhs = w_col.clone();
        for &dof in &fixed_dofs {
            rhs[dof] = 0.0;
        }
        let mut u = vec![0.0; n_dof];
        prepared.solve(&k_bc, &rhs, &mut u, problem.pcg_tol, problem.pcg_max_iters)?;
        u_cols.push(u);
    }
    let solve_time_ms = t_solve.elapsed_ms();

    // 5. Compute raw compliance C_raw[i][j] = W^{(i)T} * U^{(j)} and audit Maxwell-Betti reciprocity!
    let mut c_raw = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut s = 0.0;
            for (&wi, &uj) in w_cols[i].iter().zip(u_cols[j].iter()) {
                if wi != 0.0 {
                    s += wi * uj;
                }
            }
            c_raw[i][j] = s;
        }
    }
    let mut asym_sq = 0.0;
    let mut norm_sq = 0.0;
    let mut c_sym = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let diff = c_raw[i][j] - c_raw[j][i];
            asym_sq += diff * diff;
            norm_sq += c_raw[i][j] * c_raw[i][j];
            c_sym[i][j] = 0.5 * (c_raw[i][j] + c_raw[j][i]);
        }
    }
    let reciprocity_rel_err = (asym_sq / norm_sq.max(1e-30)).sqrt();

    let k_6x6 = invert_6x6_scaled(&c_sym)?;
    let mut inv_res_sq = 0.0;
    for (i, k_row) in k_6x6.iter().enumerate() {
        for j in 0..6 {
            let prod: f64 = k_row
                .iter()
                .zip(c_sym.iter())
                .map(|(&kik, c_row)| kik * c_row[j])
                .sum();
            let target = if i == j { 1.0 } else { 0.0 };
            inv_res_sq += (prod - target).powi(2);
        }
    }
    let inversion_residual = inv_res_sq.sqrt();

    let direct_stiffness_n_per_mm = [
        1.0 / (c_sym[0][0].abs().max(1e-30) * 1e3),
        1.0 / (c_sym[1][1].abs().max(1e-30) * 1e3),
        1.0 / (c_sym[2][2].abs().max(1e-30) * 1e3),
    ];
    let deg_to_rad = std::f64::consts::PI / 180.0;
    let rotational_stiffness_nm_per_deg = [
        deg_to_rad / c_sym[3][3].abs().max(1e-30),
        deg_to_rad / c_sym[4][4].abs().max(1e-30),
        deg_to_rad / c_sym[5][5].abs().max(1e-30),
    ];

    // Principal minimum translational stiffness from 3x3 translational compliance block C[0..3, 0..3]
    let c_trans = vec![
        c_sym[0][0], c_sym[0][1], c_sym[0][2],
        c_sym[1][0], c_sym[1][1], c_sym[1][2],
        c_sym[2][0], c_sym[2][1], c_sym[2][2],
    ];
    let (evals_t, evecs_t) = crate::math::dense_symmetric_eigen(3, c_trans);
    // Largest compliance eigenvalue (index 2, ascending) -> minimum stiffness direction!
    let max_c_t = evals_t[2].abs().max(1e-30);
    let min_trans_stiffness_n_per_mm = 1.0 / (max_c_t * 1e3);
    let min_trans_stiffness_dir = match evecs_t.as_slice() {
        &[_, _, e2, _, _, e5, _, _, e8] => [e2, e5, e8],
        _ => [0.0, 0.0, 1.0],
    };

    let unit_displacements: [Vec<Vec3>; 6] = std::array::from_fn(|j| {
        u_cols[j]
            .chunks_exact(3)
            .map(|c| Vec3::new(c[0], c[1], c[2]))
            .collect()
    });

    Ok(PortStiffnessResult {
        port_name: problem.port_name.clone(),
        port_centroid_m: centroid,
        port_area_m2: total_area,
        port_node_count: port_nodes.len(),
        compliance_6x6: c_sym,
        stiffness_6x6: k_6x6,
        direct_stiffness_n_per_mm,
        rotational_stiffness_nm_per_deg,
        min_trans_stiffness_n_per_mm,
        min_trans_stiffness_dir,
        reciprocity_rel_err,
        inversion_residual,
        unit_displacements,
        total_mass_kg: total_volume * problem.material.density,
        solver_name,
        assembly_time_ms,
        solve_time_ms,
    })
}

/// Rigid frictionless unilateral obstacle plane for 3D Augmented Lagrangian contact.
/// Feasible (non-penetrating) half-space: `(x + u - point) . normal + gap_offset >= 0`.
/// `normal` is the unit vector pointing FROM the rigid obstacle INTO the feasible elastic domain.
#[derive(Debug, Clone)]
pub struct ContactPlane {
    pub name: String,
    pub point: Vec3,
    pub normal: Vec3,
    pub gap_offset: f64,
    /// Optional subset of `mesh.surface_faces` indices to test against this plane.
    /// When empty, all boundary surface nodes of the mesh are evaluated.
    pub candidate_faces: Vec<usize>,
}

impl ContactPlane {
    pub fn new(point: Vec3, normal: Vec3) -> Self {
        Self {
            name: String::new(),
            point,
            normal: normal.normalized(),
            gap_offset: 0.0,
            candidate_faces: Vec::new(),
        }
    }

    pub fn with_gap(mut self, gap_offset: f64) -> Self {
        self.gap_offset = gap_offset;
        self
    }

    pub fn with_faces(mut self, faces: Vec<usize>) -> Self {
        self.candidate_faces = faces;
        self
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Construct a rigid obstacle plane offset by `gap` outside the given mesh surface faces,
    /// with unit normal automatically pointing from the rigid obstacle back into the elastic body.
    #[inline(never)]
    pub fn from_surface_faces(
        mesh: &VolumeMesh,
        face_indices: &[usize],
        gap: f64,
        name: impl Into<String>,
    ) -> Result<Self> {
        if face_indices.is_empty() {
            return Err(VoigtError::inv("ContactPlane face set is empty"));
        }
        let mut area_sum = 0.0;
        let mut center_acc = Vec3::ZERO;
        let mut normal_acc = Vec3::ZERO;
        for &fi in face_indices {
            let face = mesh
                .surface_faces
                .get(fi)
                .ok_or_else(|| VoigtError::inv("ContactPlane face index out of range"))?;
            let a = face.area.max(1e-18);
            area_sum += a;
            center_acc += face.centroid * a;
            normal_acc += face.normal * a;
        }
        let n_out = normal_acc.normalized();
        if n_out.norm() < 0.5 {
            return Err(VoigtError::inv(
                "ContactPlane surface faces have degenerate net normal",
            ));
        }
        let c_f = center_acc * (1.0 / area_sum.max(1e-30));
        // Wall sits at distance `gap` outside the face along `n_out`; feasible normal points inward `-n_out`.
        Ok(Self {
            name: name.into(),
            point: c_f + n_out * gap,
            normal: -n_out,
            gap_offset: 0.0,
            candidate_faces: face_indices.to_vec(),
        })
    }
}

/// Complete specification for a 3D frictionless unilateral Augmented Lagrangian contact analysis.
#[derive(Debug, Clone)]
pub struct ContactProblem {
    pub structural: StaticProblem,
    pub planes: Vec<ContactPlane>,
    /// Dimensionless penalty multiplier applied to mean candidate diagonal stiffness (default: 1000.0).
    pub penalty_factor: f64,
    /// Maximum outer Augmented Lagrangian (Uzawa) iterations (default: 40).
    pub max_iters: usize,
    /// Maximum permissible residual penetration tolerance [m] (default: 1e-11).
    pub penetration_tol_m: f64,
}

impl ContactProblem {
    pub fn new(material: Material) -> Self {
        Self {
            structural: StaticProblem::new(material),
            planes: Vec::new(),
            penalty_factor: 1000.0,
            max_iters: 40,
            penetration_tol_m: 1e-11,
        }
    }
}

/// Per-plane contact summary breakdown.
#[derive(Debug, Clone)]
pub struct ContactPlaneSummary {
    pub name: String,
    pub active_nodes: usize,
    pub candidate_nodes: usize,
    pub normal_force_n: f64,
    pub force_vec_n: Vec3,
    pub max_pressure_pa: f64,
    pub min_gap_m: f64,
}

/// Result of a 3D frictionless unilateral Augmented Lagrangian contact analysis.
#[derive(Debug, Clone)]
pub struct ContactResult {
    pub static_result: StaticResult,
    /// Per-node contact pressure [Pa] (0.0 for non-contact nodes).
    pub nodal_contact_pressure_pa: Vec<f64>,
    /// Per-node normal contact reaction magnitude `|-lambda_i|` [N].
    pub nodal_contact_force_n: Vec<f64>,
    /// Per-node final Lagrange multiplier `lambda_i <= 0` [N] (0.0 when detached).
    pub nodal_lambda_n: Vec<f64>,
    /// Per-node minimum signed gap [m] (`>= 0` when feasible; `f64::INFINITY` if not a candidate).
    pub nodal_gap_m: Vec<f64>,
    pub active_contact_nodes: usize,
    pub total_candidate_nodes: usize,
    pub total_contact_force_n: f64,
    pub net_contact_force_vec_n: Vec3,
    pub max_contact_pressure_pa: f64,
    pub min_gap_m: f64,
    pub max_penetration_m: f64,
    pub max_complementarity_err: f64,
    pub outer_iterations: usize,
    pub total_linear_solves: usize,
    pub converged: bool,
    pub plane_summaries: Vec<ContactPlaneSummary>,
    pub total_time_ms: f64,
}

struct AlContactCandidate {
    plane_idx: usize,
    node: usize,
    normal: Vec3,
    g0: f64,
    area: f64,
    penalty_k: f64,
    lambda: f64,
    active: bool,
}

#[inline(never)]
fn collect_al_contact_candidates(
    mesh: &VolumeMesh,
    planes: &[ContactPlane],
    fixed_map: &[Option<f64>],
    k_orig: &CsrMatrix,
    penalty_factor: f64,
) -> Result<Vec<AlContactCandidate>> {
    let n_nodes = mesh.num_nodes();
    let diag = k_orig.diagonal();
    let mut out = Vec::new();
    let mut touched = vec![false; n_nodes];
    let mut proj_area = vec![0.0_f64; n_nodes];
    let mut raw_area = vec![0.0_f64; n_nodes];

    for (pi, plane) in planes.iter().enumerate() {
        let n_hat = plane.normal.normalized();
        if n_hat.norm() < 0.5 || !n_hat.x.is_finite() || !n_hat.y.is_finite() || !n_hat.z.is_finite()
        {
            return Err(VoigtError::inv("ContactPlane normal must be finite non-zero"));
        }
        touched.fill(false);
        proj_area.fill(0.0);
        raw_area.fill(0.0);

        let all_faces = plane.candidate_faces.is_empty();
        let face_count = if all_faces {
            mesh.surface_faces.len()
        } else {
            plane.candidate_faces.len()
        };

        for idx in 0..face_count {
            let fi = if all_faces {
                idx
            } else {
                match plane.candidate_faces.get(idx) {
                    Some(&v) => v,
                    None => continue,
                }
            };
            let face = mesh
                .surface_faces
                .get(fi)
                .ok_or_else(|| VoigtError::inv("ContactPlane face index out of range"))?;
            let cos_opp = (-face.normal.dot(n_hat)).max(0.0);
            let a_proj = face.area * cos_opp;
            let a_raw = face.area;

            let mut add_node = |ni: usize, w_div: f64| {
                if let (Some(t), Some(pa), Some(ra)) = (
                    touched.get_mut(ni),
                    proj_area.get_mut(ni),
                    raw_area.get_mut(ni),
                ) {
                    *t = true;
                    *pa += a_proj / w_div;
                    *ra += a_raw / w_div;
                }
            };

            if let &[c0, c1, c2] = face.nodes.as_slice() {
                if let Some(&Element::Tet10(en)) = mesh.elements.get(face.element_idx) {
                    if let Some(n6) = crate::element::tet10_face_nodes(en, [c0, c1, c2]) {
                        for &ni in &n6 {
                            add_node(ni, 3.0);
                        }
                        continue;
                    }
                }
                for &ni in &[c0, c1, c2] {
                    add_node(ni, 3.0);
                }
            } else {
                let n_fn = face.nodes.len().max(1) as f64;
                for &ni in &face.nodes {
                    add_node(ni, n_fn);
                }
            }
        }

        // Compute mean positive diagonal stiffness across candidate nodes of this plane
        let mut d_sum = 0.0;
        let mut d_cnt = 0usize;
        let n_arr = n_hat.to_array();
        for (ni, &is_t) in touched.iter().enumerate() {
            if !is_t {
                continue;
            }
            if let Some(dc) = diag.get(3 * ni..3 * ni + 3) {
                for &dv in dc {
                    if dv > 0.0 && dv.is_finite() {
                        d_sum += dv;
                        d_cnt += 1;
                    }
                }
            }
        }
        let ref_diag = if d_cnt > 0 {
            d_sum / d_cnt as f64
        } else {
            1.0e9
        };
        let kp = ref_diag * penalty_factor.max(10.0);

        for (ni, (&is_t, (&pa, &ra))) in touched
            .iter()
            .zip(proj_area.iter().zip(raw_area.iter()))
            .enumerate()
        {
            if !is_t {
                continue;
            }
            // Skip nodes whose DOF along every non-zero component of n_hat is already Dirichlet-fixed
            if let Some(fm) = fixed_map.get(3 * ni..3 * ni + 3) {
                let mut all_dirichlet = true;
                for (&nc, fval) in n_arr.iter().zip(fm.iter()) {
                    if nc.abs() > 1e-9 && fval.is_none() {
                        all_dirichlet = false;
                        break;
                    }
                }
                if all_dirichlet {
                    continue;
                }
            }
            let pos = match mesh.nodes.get(ni) {
                Some(&p) => p,
                None => continue,
            };
            let g0 = (pos - plane.point).dot(n_hat) + plane.gap_offset;
            let area = if pa > 1e-18 { pa } else { ra.max(1e-18) };
            out.push(AlContactCandidate {
                plane_idx: pi,
                node: ni,
                normal: n_hat,
                g0,
                area,
                penalty_k: kp,
                lambda: 0.0,
                active: false,
            });
        }
    }
    Ok(out)
}

/// Solve a 3D frictionless unilateral Augmented Lagrangian contact problem enforcing the exact
/// Signorini-Kuhn-Tucker complementarity conditions:
/// `g_i = (x_i + u_i - p_0) . n + gap >= 0`, `lambda_i <= 0`, `lambda_i * g_i = 0`.
#[inline(never)]
pub fn solve_contact(mesh: &VolumeMesh, problem: &ContactProblem) -> Result<ContactResult> {
    if problem.planes.is_empty() {
        return Err(VoigtError::inv(
            "ContactProblem requires at least one ContactPlane",
        ));
    }
    let st_prob = &problem.structural;
    mesh.validate_materials(&st_prob.material)?;
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;

    let t_total = Timer::now();
    let t_asm = Timer::now();
    let (k_struct, total_volume) = assemble_structural_stiffness(
        mesh,
        &st_prob.material,
        st_prob.incompatible_modes,
        st_prob.element_stiffness_scale.as_deref(),
    )?;
    let (k_found, found_dofs, is_found_node) =
        assemble_foundation_stiffness(mesh, &st_prob.foundations)?;
    let k_orig = if st_prob.foundations.is_empty() {
        k_struct.clone()
    } else {
        k_struct.add_scaled(1.0, &k_found, 1.0)
    };
    let (f_orig, nodal_dt) = assemble_structural_rhs(
        mesh,
        &st_prob.material,
        &st_prob.loads,
        st_prob.element_stiffness_scale.as_deref(),
    )?;

    // Build Dirichlet fixed DOF map
    let mut fixed_map = vec![None::<f64>; n_dof];
    for c in &st_prob.constraints {
        if c.node >= n_nodes {
            return Err(VoigtError::inv("Contact constraint node out of range"));
        }
        if let Some(slot) = fixed_map.get_mut(3 * c.node..3 * c.node + 3) {
            for ((s, &m), &v) in slot.iter_mut().zip(c.mask.iter()).zip(c.values.iter()) {
                if m {
                    *s = Some(v);
                }
            }
        }
    }
    let mut fixed_pairs = Vec::new();
    let mut fixed_dofs = Vec::new();
    for (dof, val) in fixed_map.iter().enumerate() {
        if let Some(v) = *val {
            fixed_pairs.push((dof, v));
            fixed_dofs.push(dof);
        }
    }

    let mut candidates = collect_al_contact_candidates(
        mesh,
        &problem.planes,
        &fixed_map,
        &k_orig,
        problem.penalty_factor,
    )?;
    if candidates.is_empty() {
        return Err(VoigtError::inv(
            "ContactProblem produced zero free candidate contact nodes",
        ));
    }

    // Check whether base problem (without contact) is already statically determinate
    let mut base_check = fixed_dofs.clone();
    base_check.extend_from_slice(&found_dofs);
    crate::math::compact_sort_usize(&mut base_check);
    base_check.dedup();
    let base_sufficient = k_orig.check_constraint_sufficiency(3, &base_check).is_ok();

    if !base_sufficient {
        let mut full_check = base_check;
        for c in &candidates {
            let nv = c.normal.to_array();
            for (ax, &nc) in nv.iter().enumerate() {
                if nc.abs() > 0.25 {
                    full_check.push(3 * c.node + ax);
                }
            }
        }
        crate::math::compact_sort_usize(&mut full_check);
        full_check.dedup();
        k_orig.check_constraint_sufficiency(3, &full_check)?;
    }

    let assembly_time_ms = t_asm.elapsed_ms();
    let t_solve = Timer::now();

    let bb = mesh.bbox();
    let char_len = (bb.max - bb.min).norm().max(1e-3);
    let f_norm = f_orig.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let f_ref = f_norm.max(1.0);
    let tol = problem.penetration_tol_m.max(1e-14);
    let gap_hyst = (1e-13 * char_len).min(0.05 * tol);
    let force_hyst = 1e-12 * f_ref;
    let linear_tol = st_prob.pcg_tol.min(1e-11);

    // Initialize active set: if body needs contact to suppress rigid-body motion, activate nodes on
    // minimum-gap face(s) so solve 0 is SPD; otherwise activate only initially penetrating nodes.
    let min_g0 = candidates
        .iter()
        .map(|c| c.g0)
        .fold(f64::INFINITY, f64::min);
    for c in &mut candidates {
        c.active = if !base_sufficient {
            c.g0 <= min_g0 + 1e-6 * char_len
        } else {
            c.g0 < -gap_hyst
        };
    }

    let mut u = st_prob
        .initial_guess
        .clone()
        .filter(|g| g.len() == n_dof)
        .unwrap_or_else(|| vec![0.0; n_dof]);
    for &(dof, val) in &fixed_pairs {
        if let Some(slot) = u.get_mut(dof) {
            *slot = val;
        }
    }

    let max_outer = problem.max_iters.max(1);
    let mut outer_iterations = 0usize;
    let mut total_linear_solves = 0usize;
    let mut total_pcg_iters = 0usize;
    let mut relative_residual = 0.0;
    let mut solver_name = String::new();
    let mut converged = false;
    let mut prev_max_pen = f64::INFINITY;

    for outer in 0..max_outer {
        outer_iterations = outer + 1;
        let mut inner_converged = false;

        for _inner in 0..20 {
            let any_active = candidates.iter().any(|c| c.active);
            if !any_active && !base_sufficient {
                return Err(VoigtError::SingularMatrix(
                    "All contact nodes detached; body has unconstrained rigid-body motion".into(),
                ));
            }

            let mut k_t = k_orig.clone();
            let mut rhs = f_orig.clone();
            for c in &candidates {
                if !c.active {
                    continue;
                }
                let nv = c.normal.to_array();
                let kp = c.penalty_k;
                let base = 3 * c.node;
                for (a, &na) in nv.iter().enumerate() {
                    if let Some(r_slot) = rhs.get_mut(base + a) {
                        *r_slot -= (c.lambda + kp * c.g0) * na;
                    }
                    for (b, &nb) in nv.iter().enumerate() {
                        let val = kp * na * nb;
                        if val != 0.0 {
                            k_t.add_in_place(base + a, base + b, val);
                        }
                    }
                }
            }

            k_t.apply_dirichlet(&mut rhs, &fixed_pairs);
            let (iters, rel, name) = solve_linear_system(
                &k_t,
                &rhs,
                &mut u,
                st_prob.solver,
                linear_tol,
                st_prob.pcg_max_iters,
            )?;
            total_linear_solves += 1;
            total_pcg_iters += iters;
            relative_residual = rel;
            solver_name = format!("{name} + Augmented Lagrangian Contact");

            // Active-set semi-smooth Newton update at fixed outer multiplier lambda
            let mut changed = 0usize;
            for c in &mut candidates {
                let ui = crate::element::dof_vec3(&u, c.node);
                let g = c.g0 + ui.dot(c.normal);
                let lam_hat = c.lambda + c.penalty_k * g;
                let next_act = if c.active {
                    lam_hat <= force_hyst
                } else {
                    lam_hat < -force_hyst || g < -gap_hyst
                };
                if next_act != c.active {
                    c.active = next_act;
                    changed += 1;
                }
            }
            if changed == 0 {
                inner_converged = true;
                break;
            }
        }

        // Outer Uzawa / Augmented Lagrangian multiplier update: lambda^{k+1} = min(0, lambda^k + k_p * g)
        let mut max_pen = 0.0_f64;
        let mut max_dlam = 0.0_f64;
        let mut total_lam = 0.0_f64;
        for c in &mut candidates {
            let ui = crate::element::dof_vec3(&u, c.node);
            let g = c.g0 + ui.dot(c.normal);
            let lam_new = (c.lambda + c.penalty_k * g).min(0.0);
            let pen = (-g).max(0.0);
            max_pen = max_pen.max(pen);
            max_dlam = max_dlam.max((lam_new - c.lambda).abs());
            total_lam += -lam_new;
            c.lambda = lam_new;
            c.active = lam_new < 0.0 || g < -gap_hyst;
        }

        let lam_tol = 1e-9 * total_lam.max(f_ref);
        if inner_converged && max_pen <= tol && max_dlam <= lam_tol {
            converged = true;
            break;
        }

        // Gentle penalty augmentation if penetration stalls on very stiff systems
        if outer >= 4 && max_pen > 0.25 * prev_max_pen && max_pen > tol {
            for c in &mut candidates {
                c.penalty_k = (c.penalty_k * 4.0).min(1e18);
            }
        }
        prev_max_pen = max_pen;
    }

    let solve_time_ms = t_solve.elapsed_ms();

    // Final exact contact telemetry & nodal fields
    let mut nodal_contact_pressure_pa = vec![0.0_f64; n_nodes];
    let mut nodal_contact_force_n = vec![0.0_f64; n_nodes];
    let mut nodal_lambda_n = vec![0.0_f64; n_nodes];
    let mut nodal_gap_m = vec![f64::INFINITY; n_nodes];
    let mut is_active_node = vec![false; n_nodes];
    let mut plane_summaries: Vec<ContactPlaneSummary> = problem
        .planes
        .iter()
        .enumerate()
        .map(|(pi, p)| ContactPlaneSummary {
            name: if p.name.is_empty() {
                format!("plane_{}", pi + 1)
            } else {
                p.name.clone()
            },
            active_nodes: 0,
            candidate_nodes: 0,
            normal_force_n: 0.0,
            force_vec_n: Vec3::ZERO,
            max_pressure_pa: 0.0,
            min_gap_m: f64::INFINITY,
        })
        .collect();

    let mut active_contact_nodes = 0usize;
    let mut total_contact_force_n = 0.0_f64;
    let mut net_contact_force_vec_n = Vec3::ZERO;
    let mut max_contact_pressure_pa = 0.0_f64;
    let mut min_gap_m = f64::INFINITY;
    let mut max_penetration_m = 0.0_f64;
    let mut max_complementarity_err = 0.0_f64;

    for c in &candidates {
        let ui = crate::element::dof_vec3(&u, c.node);
        let g = c.g0 + ui.dot(c.normal);
        let lam = if c.active {
            (c.lambda + c.penalty_k * g).min(0.0)
        } else {
            0.0
        };
        let fn_mag = -lam; // >= 0
        let f_vec = c.normal * fn_mag;
        let press = fn_mag / c.area.max(1e-18);

        min_gap_m = min_gap_m.min(g);
        max_penetration_m = max_penetration_m.max((-g).max(0.0));
        max_complementarity_err = max_complementarity_err.max((lam * g).abs());

        if let Some(ng) = nodal_gap_m.get_mut(c.node) {
            *ng = ng.min(g);
        }
        if let Some(ps) = plane_summaries.get_mut(c.plane_idx) {
            ps.candidate_nodes += 1;
            ps.min_gap_m = ps.min_gap_m.min(g);
            if fn_mag > 0.0 {
                ps.active_nodes += 1;
                ps.normal_force_n += fn_mag;
                ps.force_vec_n += f_vec;
                ps.max_pressure_pa = ps.max_pressure_pa.max(press);
            }
        }

        if fn_mag > 0.0 {
            if let Some(act_slot) = is_active_node.get_mut(c.node) {
                if !*act_slot {
                    *act_slot = true;
                    active_contact_nodes += 1;
                }
            }
            if let Some(nf) = nodal_contact_force_n.get_mut(c.node) {
                *nf += fn_mag;
            }
            if let Some(nl) = nodal_lambda_n.get_mut(c.node) {
                *nl += lam;
            }
            if let Some(np) = nodal_contact_pressure_pa.get_mut(c.node) {
                *np += press;
                max_contact_pressure_pa = max_contact_pressure_pa.max(*np);
            }
            total_contact_force_n += fn_mag;
            net_contact_force_vec_n += f_vec;
        }
    }

    let mut extra_rx_nodes = is_active_node;
    for (er, &is_f) in extra_rx_nodes.iter_mut().zip(is_found_node.iter()) {
        if is_f {
            *er = true;
        }
    }
    let detached_nodes = candidates.len().saturating_sub(active_contact_nodes);

    let static_result = postprocess_static_solution(
        mesh,
        st_prob,
        &k_struct,
        &f_orig,
        nodal_dt.as_deref(),
        &fixed_map,
        &extra_rx_nodes,
        active_contact_nodes,
        detached_nodes,
        outer_iterations,
        u,
        total_volume,
        assembly_time_ms,
        solve_time_ms,
        total_pcg_iters,
        relative_residual,
        solver_name,
    )?;

    Ok(ContactResult {
        static_result,
        nodal_contact_pressure_pa,
        nodal_contact_force_n,
        nodal_lambda_n,
        nodal_gap_m,
        active_contact_nodes,
        total_candidate_nodes: candidates.len(),
        total_contact_force_n,
        net_contact_force_vec_n,
        max_contact_pressure_pa,
        min_gap_m: if min_gap_m.is_finite() { min_gap_m } else { 0.0 },
        max_penetration_m,
        max_complementarity_err,
        outer_iterations,
        total_linear_solves,
        converged,
        plane_summaries,
        total_time_ms: t_total.elapsed_ms(),
    })
}
