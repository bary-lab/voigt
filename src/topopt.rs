use std::collections::VecDeque;
use crate::parallel::Timer;

use crate::amg::AmgPreconditioner;
use crate::element::element_structural_stiffness;
use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::Vec3;
use crate::mesh::{Element, VolumeMesh};
use crate::mesher::fair_organic_hex_mesh;
use crate::parallel::parallel_range_map;
use crate::sparse::{
    BlockJacobi3Preconditioner, CsrMatrix, Ic0Preconditioner, PcgConfig, SkylineLdlt, pcg_solve,
};
use crate::structural::{
    NodeConstraint, StaticProblem, StaticResult, StructuralLoad, assemble_structural_rhs,
    solve_static,
};

/// Configuration for 3D SIMP Topology Optimization.
#[derive(Debug, Clone)]
pub struct TopOptConfig {
    /// Target remaining solid volume fraction in (0.15, 0.95], e.g. 0.55 = 45% weight reduction.
    pub volume_fraction: f64,
    /// SIMP penalization exponent (typically 3.0).
    pub penalty: f64,
    /// Sensitivity filter radius [m] (if <= 0, auto-set to 1.65 * average element size).
    pub filter_radius: f64,
    /// Maximum OC iterations (typically 25..50).
    pub max_iters: usize,
    /// Convergence tolerance on max density change.
    pub change_tol: f64,
    /// Preserve elements touching boundary constraints or loads as solid passive regions.
    pub preserve_bc_elements: bool,
}

impl Default for TopOptConfig {
    fn default() -> Self {
        Self {
            volume_fraction: 0.55,
            penalty: 3.0,
            filter_radius: 0.0,
            max_iters: 30,
            change_tol: 0.01,
            preserve_bc_elements: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TopOptIteration {
    pub iter: usize,
    pub compliance: f64,
    pub volume_fraction: f64,
    pub max_change: f64,
}

/// Complete result of 3D SIMP Topology Optimization, including true FEA verification on both
/// the initial full design domain and the final hollowed lightweight part!
#[derive(Debug, Clone)]
pub struct TopOptResult {
    /// Final per-element continuous densities [0.001, 1.0] on the original design domain mesh.
    pub densities: Vec<f64>,
    /// Extracted hollowed lightweight volumetric mesh (only retained solid elements, island-pruned).
    pub optimized_mesh: VolumeMesh,
    /// True linear static FEA result on the original solid design domain.
    pub baseline_static: StaticResult,
    /// True linear static FEA result re-solved on the extracted hollowed lightweight mesh!
    pub optimized_static: StaticResult,
    /// Actual achieved mass reduction percentage (e.g. 45.2 means 45.2% lighter).
    pub mass_reduction_pct: f64,
    pub history: Vec<TopOptIteration>,
    pub total_time_ms: f64,
}

/// Run 3D SIMP Topology Optimization to minimize structural compliance subject to a volume fraction constraint.
pub fn run_topology_optimization(
    mesh: &VolumeMesh,
    material: &Material,
    constraints: &[NodeConstraint],
    loads: &[StructuralLoad],
    cfg: &TopOptConfig,
) -> Result<TopOptResult> {
    material.validate()?;
    if !(0.15..=0.95).contains(&cfg.volume_fraction) {
        return Err(VoigtError::InvalidInput(format!(
            "SIMP volume_fraction must be in [0.15, 0.95], got {}",
            cfg.volume_fraction
        )));
    }
    let t_start = Timer::now();
    let n_elem = mesh.num_elements();
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;

    // 1. Run baseline full-solid FEA for apples-to-apples before/after comparison
    let mut base_prob = StaticProblem::new(material.clone());
    base_prob.constraints = constraints.to_vec();
    base_prob.loads = loads.to_vec();
    let baseline_static = solve_static(mesh, &base_prob)?;

    // 2. Precompute unit element stiffness matrices K_e0, volumes, and centroids ONCE in parallel!
    let d_mat = material.elasticity_matrix_voigt();
    type KeItem = Result<Vec<(Vec<f64>, f64, Vec3)>>;
    let ke_chunks: Vec<KeItem> = parallel_range_map(n_elem, 64, |lo, hi| {
        let mut out = Vec::with_capacity(hi - lo);
        for ei in lo..hi {
            let elem = &mesh.elements[ei];
            let est = element_structural_stiffness(elem, &mesh.nodes, &d_mat, true)?;
            let en = elem.nodes();
            let mut c = Vec3::ZERO;
            for &ni in en {
                c += mesh.nodes[ni];
            }
            out.push((est.ke, est.volume, c * (1.0 / en.len() as f64)));
        }
        Ok(out)
    });
    let mut ke_list = Vec::with_capacity(n_elem);
    let mut elem_vols = Vec::with_capacity(n_elem);
    let mut centroids = Vec::with_capacity(n_elem);
    let mut total_vol = 0.0;
    for ch in ke_chunks {
        for (ke, vol, c) in ch? {
            total_vol += vol;
            elem_vols.push(vol);
            ke_list.push(ke);
            centroids.push(c);
        }
    }

    // Pre-build reusable nodal CSR sparsity graph ONCE (eliminates per-iteration TripletBuilder allocation!)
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
    let mut base_row_ptr = Vec::with_capacity(n_dof + 1);
    let mut running = 0usize;
    base_row_ptr.push(0usize);
    for nbrs in &node_nbrs {
        let rlen = nbrs.len() * 3;
        for _ in 0..3 {
            running += rlen;
            base_row_ptr.push(running);
        }
    }
    let nnz = running;
    let mut base_col_idx = Vec::with_capacity(nnz);
    for nbrs in &node_nbrs {
        for _ in 0..3 {
            for &nb in nbrs {
                base_col_idx.push(3 * nb);
                base_col_idx.push(3 * nb + 1);
                base_col_idx.push(3 * nb + 2);
            }
        }
    }
    // Precompute CSR value-index scatter offsets for every element's (a, b) nodal pair!
    let mut elem_scatter: Vec<Vec<usize>> = Vec::with_capacity(n_elem);
    for elem in &mesh.elements {
        let en = elem.nodes();
        let m = en.len();
        let mut offsets = Vec::with_capacity(m * m);
        for &na in en {
            let nbrs_a = &node_nbrs[na];
            for &nb in en {
                let pos = nbrs_a.binary_search(&nb).map_err(|_| {
                    VoigtError::mesh("Element node missing from CSR sparsity pattern")
                })?;
                offsets.push(3 * pos);
            }
        }
        elem_scatter.push(offsets);
    }

    // 3. Identify passive solid elements (touching constrained nodes or loaded faces/nodes)
    let mut passive_solid = vec![false; n_elem];
    if cfg.preserve_bc_elements {
        let mut protected_nodes = vec![false; n_nodes];
        for c in constraints {
            if c.node < n_nodes {
                protected_nodes[c.node] = true;
            }
        }
        for l in loads {
            match l {
                StructuralLoad::PointForce { node, .. } => {
                    if *node < n_nodes {
                        protected_nodes[*node] = true;
                    }
                }
                StructuralLoad::SurfaceTraction { face_indices, .. }
                | StructuralLoad::TotalFaceForce { face_indices, .. }
                | StructuralLoad::SurfacePressure { face_indices, .. }
                | StructuralLoad::Hydrostatic { face_indices, .. }
                | StructuralLoad::BearingLoad { face_indices, .. }
                | StructuralLoad::BoltPreload { face_indices, .. } => {
                    for &fi in face_indices {
                        if let Some(f) = mesh.surface_faces.get(fi) {
                            for &ni in &f.nodes {
                                protected_nodes[ni] = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        for (ei, elem) in mesh.elements.iter().enumerate() {
            if elem.nodes().iter().any(|&ni| protected_nodes[ni]) {
                passive_solid[ei] = true;
            }
        }
    }

    // 4. Precompute normalized spatial conic DENSITY filter weights W_ef = H_ef * V_f / sum(H_ek * V_k)
    //    (Bourdin 2001 + Wang-Lazarov-Sigmund Heaviside 0/1 projection -> crisp, truss-like load paths!)
    let avg_h = (total_vol / n_elem.max(1) as f64).cbrt();
    let r_min = if cfg.filter_radius > 0.0 {
        cfg.filter_radius
    } else if n_elem > 6000 {
        2.45 * avg_h
    } else if n_elem > 2500 {
        1.95 * avg_h
    } else {
        1.45 * avg_h
    };
    let filter_nbrs = build_filter_neighbors(&centroids, &elem_vols, r_min);
    let mut filter_transpose: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_elem];
    for (ei, nbrs) in filter_nbrs.iter().enumerate() {
        for &(ej, w) in nbrs {
            filter_transpose[ej].push((ei, w));
        }
    }

    // 5. Assemble RHS and Dirichlet BCs once
    let (f_orig, _) = assemble_structural_rhs(mesh, material, loads, None)?;
    let mut fixed_pairs = Vec::new();
    let mut fixed_map = vec![None::<f64>; n_dof];
    for c in constraints {
        for axis in 0..3 {
            if c.mask[axis] {
                fixed_map[3 * c.node + axis] = Some(c.values[axis]);
            }
        }
    }
    for (dof, val) in fixed_map.iter().enumerate() {
        if let Some(v) = *val {
            fixed_pairs.push((dof, v));
        }
    }

    // 6. SIMP Optimality Criteria Iteration Loop
    let e_min_ratio = 1e-4;
    let rho_min = 1e-3;
    let p = cfg.penalty;
    let mut rho = vec![cfg.volume_fraction; n_elem];
    for (ei, &pass) in passive_solid.iter().enumerate() {
        if pass {
            rho[ei] = 1.0;
        }
    }
    let mut rho_tilde = vec![cfg.volume_fraction; n_elem];
    let mut rho_phys = vec![cfg.volume_fraction; n_elem];

    let heaviside = |x: f64, beta: f64| -> (f64, f64) {
        let eta = 0.5;
        let t_lo = (beta * eta).tanh();
        let t_hi = (beta * (1.0 - eta)).tanh();
        let denom = (t_lo + t_hi).max(1e-12);
        let t_x = (beta * (x - eta)).tanh();
        let val = (t_lo + t_x) / denom;
        let sech2 = 1.0 - t_x * t_x;
        let deriv = beta * sech2 / denom;
        (val.clamp(rho_min, 1.0), deriv)
    };

    let mut u = baseline_static.raw_u.clone();
    let mut history = Vec::with_capacity(cfg.max_iters);

    for iter in 1..=cfg.max_iters {
        // Continuation on Heaviside beta: smooth early -> crisp 0/1 struts late!
        let frac = (iter as f64) / (cfg.max_iters.max(1) as f64);
        let beta = if frac < 0.35 {
            1.0
        } else if frac < 0.65 {
            2.5
        } else if frac < 0.85 {
            5.0
        } else {
            10.0
        };

        // Compute filtered rho_tilde = W * rho and Heaviside-projected physical density rho_phys
        let mut d_phys_d_tilde = vec![1.0; n_elem];
        for (ei, nbrs) in filter_nbrs.iter().enumerate() {
            if passive_solid[ei] {
                rho_tilde[ei] = 1.0;
                rho_phys[ei] = 1.0;
                d_phys_d_tilde[ei] = 0.0;
            } else {
                let mut val = 0.0;
                for &(ej, w) in nbrs {
                    val += w * rho[ej];
                }
                let rt = val.clamp(rho_min, 1.0);
                rho_tilde[ei] = rt;
                let (rp, drp) = heaviside(rt, beta);
                rho_phys[ei] = rp;
                d_phys_d_tilde[ei] = drp;
            }
        }

        // Assemble scaled stiffness K(rho_phys) directly into pre-built CSR pattern (zero triplet overhead!)
        let mut values = vec![0.0_f64; nnz];
        for (ei, elem) in mesh.elements.iter().enumerate() {
            let scale = e_min_ratio + rho_phys[ei].powf(p) * (1.0 - e_min_ratio);
            let ke = &ke_list[ei];
            let en = elem.nodes();
            let m = en.len();
            let dim = 3 * m;
            let sc = &elem_scatter[ei];
            for (a, &na) in en.iter().enumerate() {
                let r0_base = base_row_ptr[3 * na];
                let r1_base = base_row_ptr[3 * na + 1];
                let r2_base = base_row_ptr[3 * na + 2];
                for b in 0..m {
                    let c_off = sc[a * m + b];
                    let k0 = (3 * a) * dim + 3 * b;
                    let k1 = (3 * a + 1) * dim + 3 * b;
                    let k2 = (3 * a + 2) * dim + 3 * b;
                    values[r0_base + c_off] += ke[k0] * scale;
                    values[r0_base + c_off + 1] += ke[k0 + 1] * scale;
                    values[r0_base + c_off + 2] += ke[k0 + 2] * scale;
                    values[r1_base + c_off] += ke[k1] * scale;
                    values[r1_base + c_off + 1] += ke[k1 + 1] * scale;
                    values[r1_base + c_off + 2] += ke[k1 + 2] * scale;
                    values[r2_base + c_off] += ke[k2] * scale;
                    values[r2_base + c_off + 1] += ke[k2 + 1] * scale;
                    values[r2_base + c_off + 2] += ke[k2 + 2] * scale;
                }
            }
        }
        let mut k = CsrMatrix {
            nrows: n_dof,
            ncols: n_dof,
            row_ptr: base_row_ptr.clone(),
            col_idx: base_col_idx.clone(),
            values,
        };
        let mut rhs = f_orig.clone();
        k.apply_dirichlet(&mut rhs, &fixed_pairs);

        // Solve K(rho_phys) * u = rhs (warm-starting PCG from previous iteration u!)
        if n_dof <= 1800 {
            let fac = SkylineLdlt::factorize(&k)?;
            u = fac.solve(&rhs);
        } else if n_dof <= 7500 {
            let pcg_cfg = PcgConfig {
                tol: 1e-5,
                max_iters: 3000,
            };
            if let Some(ic0) = Ic0Preconditioner::build(&k) {
                let _ = pcg_solve(&k, &rhs, &mut u, &ic0, pcg_cfg)?;
            } else {
                let bj = BlockJacobi3Preconditioner::build(&k);
                let _ = pcg_solve(&k, &rhs, &mut u, &bj, pcg_cfg)?;
            }
        } else {
            let amg = AmgPreconditioner::build(&k, 3);
            let _ = pcg_solve(
                &k,
                &rhs,
                &mut u,
                &amg,
                PcgConfig {
                    tol: 1e-5,
                    max_iters: 800,
                },
            )?;
        }

        // Compute compliance and physical sensitivities dc/drho_phys in parallel
        let comp_chunks: Vec<(f64, Vec<f64>)> = parallel_range_map(n_elem, 128, |lo, hi| {
            let mut local_c = 0.0;
            let mut local_dc = Vec::with_capacity(hi - lo);
            for ei in lo..hi {
                let en = mesh.elements[ei].nodes();
                let dim = 3 * en.len();
                let mut ue = [0.0_f64; 30];
                for (a, &na) in en.iter().enumerate() {
                    ue[3 * a] = u[3 * na];
                    ue[3 * a + 1] = u[3 * na + 1];
                    ue[3 * a + 2] = u[3 * na + 2];
                }
                let ke = &ke_list[ei];
                let mut ce = 0.0;
                for r in 0..dim {
                    let ur = ue[r];
                    let mut row_dot = 0.0;
                    for (c, &uc) in ue.iter().enumerate().take(dim) {
                        row_dot += ke[r * dim + c] * uc;
                    }
                    ce += ur * row_dot;
                }
                let scale = e_min_ratio + rho_phys[ei].powf(p) * (1.0 - e_min_ratio);
                local_c += scale * ce;
                local_dc.push(-p * rho_phys[ei].powf(p - 1.0) * (1.0 - e_min_ratio) * ce);
            }
            (local_c, local_dc)
        });
        let mut compliance = 0.0;
        let mut dc_phys = Vec::with_capacity(n_elem);
        for (lc, ldc) in comp_chunks {
            compliance += lc;
            dc_phys.extend(ldc);
        }

        // Exact chain rule through Heaviside + density filter
        let mut dc_filt = vec![0.0; n_elem];
        let mut dv_filt = vec![0.0; n_elem];
        for (ei, nbrs) in filter_transpose.iter().enumerate() {
            let mut sum_c = 0.0;
            let mut sum_v = 0.0;
            for &(ef, w) in nbrs {
                if !passive_solid[ef] {
                    let dh = d_phys_d_tilde[ef];
                    sum_c += w * dc_phys[ef] * dh;
                    sum_v += w * elem_vols[ef] * dh;
                }
            }
            dc_filt[ei] = sum_c;
            dv_filt[ei] = sum_v.max(elem_vols[ei] * 1e-8);
        }

        // Optimality Criteria (OC) bisection update enforcing exact Heaviside physical volume fraction
        let target_vol = cfg.volume_fraction * total_vol;
        let mut l1 = 0.0_f64;
        let mut l2 = 1e9_f64;
        let move_lim = 0.18;
        let mut rho_new = rho.clone();
        let mut rho_phys_cand = vec![0.0; n_elem];

        while (l2 - l1) / (l1 + l2 + 1e-18) > 1e-4 {
            let lmid = 0.5 * (l1 + l2);
            for ei in 0..n_elem {
                if passive_solid[ei] {
                    rho_new[ei] = 1.0;
                } else {
                    let b_e = (-dc_filt[ei] / (lmid * dv_filt[ei]).max(1e-30)).max(1e-12);
                    rho_new[ei] = (rho[ei] * b_e.sqrt())
                        .clamp((rho[ei] - move_lim).max(rho_min), (rho[ei] + move_lim).min(1.0));
                }
            }
            let mut cur_vol = 0.0;
            for (ei, nbrs) in filter_nbrs.iter().enumerate() {
                let rp = if passive_solid[ei] {
                    1.0
                } else {
                    let mut val = 0.0;
                    for &(ej, w) in nbrs {
                        val += w * rho_new[ej];
                    }
                    heaviside(val.clamp(rho_min, 1.0), beta).0
                };
                rho_phys_cand[ei] = rp;
                cur_vol += rp * elem_vols[ei];
            }
            if cur_vol > target_vol {
                l1 = lmid;
            } else {
                l2 = lmid;
            }
        }

        let mut max_chg = 0.0_f64;
        let mut vf_sum = 0.0;
        for ei in 0..n_elem {
            max_chg = max_chg.max((rho_new[ei] - rho[ei]).abs());
            vf_sum += rho_phys_cand[ei] * elem_vols[ei];
        }
        rho = rho_new;
        rho_phys = rho_phys_cand;
        let cur_vf = vf_sum / total_vol;
        history.push(TopOptIteration {
            iter,
            compliance,
            volume_fraction: cur_vf,
            max_change: max_chg,
        });

        if iter >= cfg.max_iters.saturating_sub(2) && max_chg < cfg.change_tol {
            break;
        }
    }

    // 7. Extract clean hollowed solid mesh from smooth physical densities `rho_phys`
    let (mut opt_mesh, old_to_new_node) =
        extract_thresholded_mesh(mesh, &rho_phys, &elem_vols, &passive_solid, cfg.volume_fraction)?;

    // 7b. Apply Jacobian-guarded Taubin organic surface fairing to melt away voxel staircases
    //     on carved struts & cavities while pinning support/load BC nodes!
    let mut pinned = vec![false; opt_mesh.num_nodes()];
    for c in constraints {
        let new_n = old_to_new_node[c.node];
        if new_n != usize::MAX {
            pinned[new_n] = true;
        }
    }
    for l in loads {
        match l {
            StructuralLoad::PointForce { node, .. } => {
                let new_n = old_to_new_node[*node];
                if new_n != usize::MAX {
                    pinned[new_n] = true;
                }
            }
            StructuralLoad::TotalFaceForce { face_indices, .. }
            | StructuralLoad::SurfaceTraction { face_indices, .. }
            | StructuralLoad::SurfacePressure { face_indices, .. }
            | StructuralLoad::BearingLoad { face_indices, .. }
            | StructuralLoad::BoltPreload { face_indices, .. } => {
                for &fi in face_indices {
                    if let Some(f) = mesh.surface_faces.get(fi) {
                        for &ni in &f.nodes {
                            let new_n = old_to_new_node[ni];
                            if new_n != usize::MAX {
                                pinned[new_n] = true;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let fair_iters = if opt_mesh.num_elements() >= 3000 {
        22
    } else if opt_mesh.num_elements() >= 1000 {
        10
    } else {
        4
    };
    fair_organic_hex_mesh(&mut opt_mesh, &pinned, mesh.bbox(), fair_iters);

    // 8. Re-map constraints & loads onto the extracted hollowed lightweight mesh and run TRUE FEA!
    let mut opt_prob = StaticProblem::new(material.clone());
    for c in constraints {
        let new_n = old_to_new_node[c.node];
        if new_n != usize::MAX {
            opt_prob.constraints.push(NodeConstraint {
                node: new_n,
                mask: c.mask,
                values: c.values,
            });
        }
    }
    for l in loads {
        match l {
            StructuralLoad::PointForce { node, force } => {
                let new_n = old_to_new_node[*node];
                if new_n != usize::MAX {
                    opt_prob.loads.push(StructuralLoad::PointForce {
                        node: new_n,
                        force: *force,
                    });
                }
            }
            StructuralLoad::Gravity(g) => opt_prob.loads.push(StructuralLoad::Gravity(*g)),
            StructuralLoad::Centrifugal {
                omega_rad_s,
                axis,
                origin,
            } => opt_prob.loads.push(StructuralLoad::Centrifugal {
                omega_rad_s: *omega_rad_s,
                axis: *axis,
                origin: *origin,
            }),
            StructuralLoad::TotalFaceForce {
                face_indices,
                total_force,
            } => {
                let mapped = map_surface_faces(mesh, &opt_mesh, face_indices, &old_to_new_node);
                if !mapped.is_empty() {
                    opt_prob.loads.push(StructuralLoad::TotalFaceForce {
                        face_indices: mapped,
                        total_force: *total_force,
                    });
                }
            }
            StructuralLoad::SurfaceTraction {
                face_indices,
                traction,
            } => {
                let mapped = map_surface_faces(mesh, &opt_mesh, face_indices, &old_to_new_node);
                if !mapped.is_empty() {
                    opt_prob.loads.push(StructuralLoad::SurfaceTraction {
                        face_indices: mapped,
                        traction: *traction,
                    });
                }
            }
            StructuralLoad::SurfacePressure {
                face_indices,
                pressure,
            } => {
                let mapped = map_surface_faces(mesh, &opt_mesh, face_indices, &old_to_new_node);
                if !mapped.is_empty() {
                    opt_prob.loads.push(StructuralLoad::SurfacePressure {
                        face_indices: mapped,
                        pressure: *pressure,
                    });
                }
            }
            StructuralLoad::Hydrostatic {
                face_indices,
                fluid_density,
                gravity,
                surface_level,
                up_axis,
            } => {
                let mapped = map_surface_faces(mesh, &opt_mesh, face_indices, &old_to_new_node);
                if !mapped.is_empty() {
                    opt_prob.loads.push(StructuralLoad::Hydrostatic {
                        face_indices: mapped,
                        fluid_density: *fluid_density,
                        gravity: *gravity,
                        surface_level: *surface_level,
                        up_axis: *up_axis,
                    });
                }
            }
            StructuralLoad::BearingLoad {
                face_indices,
                total_force,
            } => {
                let mapped = map_surface_faces(mesh, &opt_mesh, face_indices, &old_to_new_node);
                if !mapped.is_empty() {
                    opt_prob.loads.push(StructuralLoad::BearingLoad {
                        face_indices: mapped,
                        total_force: *total_force,
                    });
                }
            }
            StructuralLoad::BoltPreload {
                face_indices,
                preload_n,
            } => {
                let mapped = map_surface_faces(mesh, &opt_mesh, face_indices, &old_to_new_node);
                if !mapped.is_empty() {
                    opt_prob.loads.push(StructuralLoad::BoltPreload {
                        face_indices: mapped,
                        preload_n: *preload_n,
                    });
                }
            }
            StructuralLoad::ThermalField { .. } | StructuralLoad::PorePressure { .. } => {}
        }
    }

    let optimized_static = solve_static(&opt_mesh, &opt_prob)?;
    let mass_reduction_pct = (1.0 - optimized_static.total_mass_kg / baseline_static.total_mass_kg) * 100.0;

    Ok(TopOptResult {
        densities: rho_phys,
        optimized_mesh: opt_mesh,
        baseline_static,
        optimized_static,
        mass_reduction_pct,
        history,
        total_time_ms: t_start.elapsed_ms(),
    })
}

fn build_filter_neighbors(
    centroids: &[Vec3],
    elem_vols: &[f64],
    r_min: f64,
) -> Vec<Vec<(usize, f64)>> {
    let cell = r_min.max(1e-9);
    let mut grid: Vec<((i64, i64, i64), usize)> = Vec::with_capacity(centroids.len());
    for (ei, &c) in centroids.iter().enumerate() {
        let key = (
            (c.x / cell).floor() as i64,
            (c.y / cell).floor() as i64,
            (c.z / cell).floor() as i64,
        );
        grid.push((key, ei));
    }
    crate::math::compact_sort_by(&mut grid, |a, b| a.cmp(b));

    let mut nbrs = Vec::with_capacity(centroids.len());
    for &c in centroids {
        let gx = (c.x / cell).floor() as i64;
        let gy = (c.y / cell).floor() as i64;
        let gz = (c.z / cell).floor() as i64;
        let mut list = Vec::new();
        let mut w_sum = 0.0;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let target = (gx + dx, gy + dy, gz + dz);
                    let mut pos = grid.partition_point(|&(k, _)| k < target);
                    while pos < grid.len() && grid[pos].0 == target {
                        let ej = grid[pos].1;
                        let d = (c - centroids[ej]).norm();
                        if d < r_min {
                            let w = (r_min - d) * elem_vols[ej];
                            list.push((ej, w));
                            w_sum += w;
                        }
                        pos += 1;
                    }
                }
            }
        }
        let inv = 1.0 / w_sum.max(1e-30);
        for (_, w) in &mut list {
            *w *= inv;
        }
        nbrs.push(list);
    }
    nbrs
}

fn extract_thresholded_mesh(
    orig: &VolumeMesh,
    rho: &[f64],
    elem_vols: &[f64],
    passive_solid: &[bool],
    target_vf: f64,
) -> Result<(VolumeMesh, Vec<usize>)> {
    let n_elem = orig.num_elements();
    let total_vol: f64 = elem_vols.iter().sum();
    let target_vol = target_vf * total_vol;

    // Sort elements by density descending (passive solid always ranked first)
    let mut order: Vec<usize> = (0..n_elem).collect();
    crate::math::compact_sort_by(&mut order, |&a, &b| {
        let ra = if passive_solid[a] { 2.0 } else { rho[a] };
        let rb = if passive_solid[b] { 2.0 } else { rho[b] };
        rb.total_cmp(&ra)
    });

    let mut keep = vec![false; n_elem];
    let mut acc_vol = 0.0;
    let mut cursor = 0usize;
    while cursor < order.len() {
        let ei = order[cursor];
        if passive_solid[ei] || acc_vol < target_vol {
            keep[ei] = true;
            acc_vol += elem_vols[ei];
            cursor += 1;
        } else {
            break;
        }
    }

    // Build full mesh face-adjacency graph (>= 3 shared nodes) via O(1) node->elem adjacency
    let mut all_node_to_elems: Vec<Vec<usize>> = vec![Vec::new(); orig.num_nodes()];
    for (ei, elem) in orig.elements.iter().enumerate() {
        for &ni in elem.nodes() {
            all_node_to_elems[ni].push(ei);
        }
    }
    let mut elem_adj: Vec<Vec<usize>> = vec![Vec::new(); n_elem];
    let mut scratch_nbrs: Vec<usize> = Vec::with_capacity(64);
    for (u, elem) in orig.elements.iter().enumerate() {
        scratch_nbrs.clear();
        for &ni in elem.nodes() {
            for &v in &all_node_to_elems[ni] {
                if v != u {
                    scratch_nbrs.push(v);
                }
            }
        }
        crate::math::compact_sort_usize(&mut scratch_nbrs);
        let mut i = 0usize;
        while i < scratch_nbrs.len() {
            let v = scratch_nbrs[i];
            let mut end = i + 1;
            while end < scratch_nbrs.len() && scratch_nbrs[end] == v {
                end += 1;
            }
            if end - i >= 3 {
                elem_adj[u].push(v);
            }
            i = end;
        }
    }

    let passive_indices: Vec<usize> = passive_solid
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| if p { Some(i) } else { None })
        .collect();

    // Helper: BFS component containing `seed` within current `keep` mask
    let component_of = |keep_mask: &[bool], seed: usize| -> Vec<usize> {
        let mut vis = vec![false; n_elem];
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        if !keep_mask[seed] {
            return comp;
        }
        vis[seed] = true;
        q.push_back(seed);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &elem_adj[u] {
                if keep_mask[v] && !vis[v] {
                    vis[v] = true;
                    q.push_back(v);
                }
            }
        }
        comp
    };

    // If passive BC elements are split across components, add highest-density remaining elements
    // in small batches until all passive support & load regions form a single load path!
    if let Some(&first_passive) = passive_indices.first() {
        while cursor < order.len() {
            let comp = component_of(&keep, first_passive);
            let mut in_comp = vec![false; n_elem];
            for &e in &comp {
                in_comp[e] = true;
            }
            if passive_indices.iter().all(|&pi| in_comp[pi]) {
                break;
            }
            let batch = (n_elem / 40).max(1);
            for _ in 0..batch {
                if cursor < order.len() {
                    keep[order[cursor]] = true;
                    cursor += 1;
                }
            }
        }
    }

    // Keep the connected component containing the passive BC regions (or largest component overall)
    let best_comp = if let Some(&first_passive) = passive_indices.first() {
        component_of(&keep, first_passive)
    } else {
        let mut visited = vec![false; n_elem];
        let mut best = Vec::new();
        for start in 0..n_elem {
            if !keep[start] || visited[start] {
                continue;
            }
            let comp = component_of(&keep, start);
            for &e in &comp {
                visited[e] = true;
            }
            if comp.len() > best.len() {
                best = comp;
            }
        }
        best
    };

    if best_comp.is_empty() {
        return Err(VoigtError::mesh("Topology optimization produced empty solid component"));
    }

    let mut old_to_new = vec![usize::MAX; orig.num_nodes()];
    let mut new_nodes = Vec::new();
    let mut new_elems = Vec::with_capacity(best_comp.len());
    let mut new_dens = Vec::with_capacity(best_comp.len());

    let mut map_node = |old: usize| -> usize {
        if old_to_new[old] != usize::MAX {
            old_to_new[old]
        } else {
            let id = new_nodes.len();
            new_nodes.push(orig.nodes[old]);
            old_to_new[old] = id;
            id
        }
    };

    for ei in best_comp {
        let elem = match orig.elements[ei] {
            Element::Tet4(n) => Element::Tet4(n.map(&mut map_node)),
            Element::Tet10(n) => Element::Tet10(n.map(&mut map_node)),
            Element::Hex8(n) => Element::Hex8(n.map(&mut map_node)),
        };
        new_elems.push(elem);
        new_dens.push(rho[ei]);
    }

    let mut mesh = VolumeMesh::new(new_nodes, new_elems);
    mesh.element_densities = Some(new_dens);
    Ok((mesh, old_to_new))
}

fn face_key4(nodes: &[usize]) -> [usize; 4] {
    let mut k = [usize::MAX; 4];
    for (dst, &src) in k.iter_mut().zip(nodes.iter()) {
        *dst = src;
    }
    crate::math::sort4_usize(&mut k);
    k
}

fn map_surface_faces(
    orig: &VolumeMesh,
    opt: &VolumeMesh,
    orig_faces: &[usize],
    old_to_new: &[usize],
) -> Vec<usize> {
    let mut target_keys: Vec<[usize; 4]> = Vec::with_capacity(orig_faces.len());
    for &fi in orig_faces {
        if let Some(f) = orig.surface_faces.get(fi) {
            let mut k = [usize::MAX; 4];
            let mut all_ok = true;
            for (slot, &ni) in f.nodes.iter().enumerate().take(4) {
                let mapped = old_to_new[ni];
                if mapped != usize::MAX {
                    k[slot] = mapped;
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                crate::math::sort4_usize(&mut k);
                target_keys.push(k);
            }
        }
    }
    crate::math::compact_sort_by(&mut target_keys, |a, b| a.cmp(b));
    target_keys.dedup();
    let mut mapped = Vec::new();
    for (fi, f) in opt.surface_faces.iter().enumerate() {
        let key = face_key4(&f.nodes);
        if target_keys.binary_search(&key).is_ok() {
            mapped.push(fi);
        }
    }
    mapped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::part_l_bracket;
    use crate::material::lookup_material;
    use crate::mesher::{MesherConfig, mesh_parametric_part};

    #[test]
    fn test_simp_l_bracket_45_percent_weight_reduction() {
        let part = part_l_bracket();
        let mesh = mesh_parametric_part(
            &part,
            &MesherConfig {
                cell_size: 0.006, // fast unit test (~480 HEX8, 3 voxels through 16mm thickness)
                surface_snap: false,
                smooth_iters: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let mat = lookup_material("Al6061_T6").unwrap();
        let fixed: Vec<NodeConstraint> = mesh
            .select_nodes(|_, p| (p.y - 0.100).abs() < 1e-4)
            .into_iter()
            .map(NodeConstraint::fixed_all)
            .collect();
        let load_faces = mesh.select_faces(|f| {
            (f.centroid.x - 0.100).abs() < 1e-4 && f.centroid.y > 0.015 && f.centroid.y < 0.040
        });
        let loads = vec![StructuralLoad::TotalFaceForce {
            face_indices: load_faces,
            total_force: Vec3::new(0.0, -1200.0, 0.0),
        }];

        let res = run_topology_optimization(
            &mesh,
            &mat,
            &fixed,
            &loads,
            &TopOptConfig {
                volume_fraction: 0.55,
                max_iters: 24,
                ..Default::default()
            },
        )
        .unwrap();

        println!(
            "[TopOpt L-Bracket] mass_reduction={:.1}% | elems {}->{} | hist_c: {:.4} -> {:.4} | baseline_c={:.4} opt_c={:.4} | baseline_VM={:.1} MPa (FoS={:.2}, u={:.3}mm) -> opt_VM={:.1} MPa (FoS={:.2}, u={:.3}mm) | hotspot={:?}",
            res.mass_reduction_pct,
            mesh.num_elements(),
            res.optimized_mesh.num_elements(),
            res.history.first().unwrap().compliance,
            res.history.last().unwrap().compliance,
            res.baseline_static.compliance,
            res.optimized_static.compliance,
            res.baseline_static.max_von_mises * 1e-6,
            res.baseline_static.min_safety_factor,
            res.baseline_static.max_displacement * 1e3,
            res.optimized_static.max_von_mises * 1e-6,
            res.optimized_static.min_safety_factor,
            res.optimized_static.max_displacement * 1e3,
            res.optimized_static.max_von_mises_pos
        );
        let mut r_sorted = res.densities.clone();
        crate::math::compact_sort_f64(&mut r_sorted);
        println!(
            "[TopOpt rho_phys percentiles] min={:.3} p25={:.3} p50={:.3} p75={:.3} max={:.3}",
            r_sorted[0],
            r_sorted[r_sorted.len() / 4],
            r_sorted[r_sorted.len() / 2],
            r_sorted[3 * r_sorted.len() / 4],
            *r_sorted.last().unwrap()
        );
        assert!(
            res.mass_reduction_pct >= 35.0 && res.mass_reduction_pct <= 52.0,
            "Unexpected mass reduction: {:.1}%",
            res.mass_reduction_pct
        );
        assert!(res.history.last().unwrap().compliance < res.history.first().unwrap().compliance);
        assert!(res.optimized_static.max_von_mises > 0.0);
        assert!(res.optimized_static.min_safety_factor > 1.5);
    }
}
