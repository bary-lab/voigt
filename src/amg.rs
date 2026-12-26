use crate::math::Mat3;
use crate::sparse::{CsrMatrix, Preconditioner, SkylineLdlt, TripletBuilder};

/// One level in the Multi-Level Aggregation Algebraic Multigrid (AMG) hierarchy.
struct AmgLevel {
    a: CsrMatrix,
    /// Inverse diagonal (or 3x3 block inverse) for smoothing.
    diag: Vec<f64>,
    block_inv: Vec<Mat3>,
    block_size: usize,
    /// Map from fine node index -> coarse aggregate index (`usize::MAX` if Dirichlet/unaggregated).
    agg_of_node: Vec<usize>,
    n_coarse_dofs: usize,
}

/// Multi-Level Symmetric Aggregation Algebraic Multigrid (AMG) V-Cycle Preconditioner.
///
/// Guarantees a symmetric positive definite preconditioner `B` for PCG by pairing:
///   - Pre-smoother: `nu` forward Gauss-Seidel (or 3x3 block-GS) sweeps
///   - Galerkin coarse grid correction: `A_c = P^T A P` (O(nnz) exact aggregation)
///   - Exact coarsest-grid solve via RCM Skyline `SkylineLdlt`
///   - Post-smoother: `nu` backward Gauss-Seidel (or 3x3 block-GS) sweeps
pub struct AmgPreconditioner {
    levels: Vec<AmgLevel>,
    coarse_solver: Option<SkylineLdlt>,
    coarse_matrix: CsrMatrix,
    coarse_diag: Vec<f64>,
    smooth_sweeps: usize,
}

impl AmgPreconditioner {
    /// Build a multi-level AMG hierarchy for an SPD CSR matrix with `block_size` DOFs per node (1 or 3).
    pub fn build(a: &CsrMatrix, block_size: usize) -> Self {
        let block_size = if block_size == 3 && a.nrows % 3 == 0 {
            3
        } else {
            1
        };
        let max_levels = 6;
        let min_coarse_dofs = if block_size == 3 { 900 } else { 400 };

        let mut levels = Vec::new();
        let mut current = a.clone();

        for _lvl in 0..max_levels {
            if current.nrows <= min_coarse_dofs {
                break;
            }
            let (agg_of_node, n_aggs) = aggregate_nodes(&current, block_size);
            let n_coarse_dofs = n_aggs * block_size;
            // Stop coarsening if ratio is too weak (< 1.8x reduction) or empty
            if n_coarse_dofs == 0 || n_coarse_dofs * 9 >= current.nrows * 5 {
                break;
            }
            let next_a = galerkin_coarsen(&current, &agg_of_node, block_size, n_aggs);
            let diag = current.diagonal();
            let block_inv = if block_size == 3 {
                extract_block3_inverses(&current)
            } else {
                Vec::new()
            };
            levels.push(AmgLevel {
                a: current,
                diag,
                block_inv,
                block_size,
                agg_of_node,
                n_coarse_dofs,
            });
            current = next_a;
        }

        let coarse_diag = current.diagonal();
        let coarse_solver = if current.nrows > 0 && current.nrows <= 3000 {
            SkylineLdlt::factorize(&current).ok()
        } else {
            None
        };

        Self {
            levels,
            coarse_solver,
            coarse_matrix: current,
            coarse_diag,
            smooth_sweeps: 1,
        }
    }

    pub fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    fn v_cycle(&self, level_idx: usize, rhs: &[f64], x: &mut [f64]) {
        if level_idx >= self.levels.len() {
            // Coarsest level exact solve
            if let Some(ref solver) = self.coarse_solver {
                let sol = solver.solve(rhs);
                x.copy_from_slice(&sol);
            } else {
                // Fallback symmetric GS on coarsest grid
                for _ in 0..10 {
                    gs_forward_scalar(&self.coarse_matrix, &self.coarse_diag, rhs, x);
                }
                for _ in 0..10 {
                    gs_backward_scalar(&self.coarse_matrix, &self.coarse_diag, rhs, x);
                }
            }
            return;
        }

        let lvl = &self.levels[level_idx];
        // 1. Pre-smoothing (forward Gauss-Seidel)
        for _ in 0..self.smooth_sweeps {
            if lvl.block_size == 3 {
                gs_forward_block3(&lvl.a, &lvl.block_inv, rhs, x);
            } else {
                gs_forward_scalar(&lvl.a, &lvl.diag, rhs, x);
            }
        }

        // 2. Compute residual r = rhs - A * x and restrict r_c = P^T * r
        let n = lvl.a.nrows;
        let mut r_c = vec![0.0; lvl.n_coarse_dofs];
        let b = lvl.block_size;
        let n_nodes = n / b;
        for node in 0..n_nodes {
            let agg = lvl.agg_of_node[node];
            if agg == usize::MAX {
                continue;
            }
            let base = node * b;
            let c_base = agg * b;
            for k in 0..b {
                let r = base + k;
                let mut ax = 0.0;
                for idx in lvl.a.row_ptr[r]..lvl.a.row_ptr[r + 1] {
                    ax += lvl.a.values[idx] * x[lvl.a.col_idx[idx]];
                }
                r_c[c_base + k] += rhs[r] - ax;
            }
        }

        // 3. Recursive coarse-grid correction
        let mut e_c = vec![0.0; lvl.n_coarse_dofs];
        self.v_cycle(level_idx + 1, &r_c, &mut e_c);

        // 4. Prolongate x += P * e_c
        for (node, &agg) in lvl.agg_of_node.iter().enumerate() {
            if agg == usize::MAX {
                continue;
            }
            let base = node * b;
            let c_base = agg * b;
            for k in 0..b {
                x[base + k] += e_c[c_base + k];
            }
        }

        // 5. Post-smoothing (backward Gauss-Seidel — transpose of pre-smoother -> exact symmetry!)
        for _ in 0..self.smooth_sweeps {
            if lvl.block_size == 3 {
                gs_backward_block3(&lvl.a, &lvl.block_inv, rhs, x);
            } else {
                gs_backward_scalar(&lvl.a, &lvl.diag, rhs, x);
            }
        }
    }
}

impl Preconditioner for AmgPreconditioner {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        z.fill(0.0);
        self.v_cycle(0, r, z);
    }
}

/// Strength-of-connection greedy nodal aggregation (forms compact ~6-12 node 3D aggregates).
fn aggregate_nodes(a: &CsrMatrix, b: usize) -> (Vec<usize>, usize) {
    let n_nodes = a.nrows / b;
    // Build nodal strength graph and identify pure-Dirichlet nodes (no off-diagonal nonzeros)
    let mut node_diag_norm = vec![0.0_f64; n_nodes];
    let mut nbrs: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes];
    let mut is_dirichlet_node = vec![true; n_nodes];

    for node in 0..n_nodes {
        let base = node * b;
        let mut d_sq = 0.0;
        let mut row_map: Vec<(usize, f64)> = Vec::new();
        for k in 0..b {
            let r = base + k;
            for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
                let v = a.values[idx];
                if v == 0.0 {
                    continue;
                }
                let col_node = a.col_idx[idx] / b;
                if col_node == node {
                    d_sq += v * v;
                } else {
                    is_dirichlet_node[node] = false;
                    if let Some(entry) = row_map.iter_mut().find(|(cn, _)| *cn == col_node) {
                        entry.1 += v * v;
                    } else {
                        row_map.push((col_node, v * v));
                    }
                }
            }
        }
        node_diag_norm[node] = d_sq.sqrt().max(1e-30);
        nbrs[node] = row_map;
    }

    // Filter strong connections: ||A_ij||_F >= theta * sqrt(||A_ii|| * ||A_jj||)
    let theta = 0.05;
    let mut strong: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for i in 0..n_nodes {
        if is_dirichlet_node[i] {
            continue;
        }
        for &(j, f_sq) in &nbrs[i] {
            if is_dirichlet_node[j] {
                continue;
            }
            let strength = f_sq.sqrt() / (node_diag_norm[i] * node_diag_norm[j]).sqrt();
            if strength >= theta {
                strong[i].push(j);
            }
        }
    }

    // Pass 1: Greedy unaggregated seed + its unaggregated strong neighbors
    let mut agg = vec![usize::MAX; n_nodes];
    let mut agg_sizes: Vec<usize> = Vec::new();
    let max_agg_size = if b == 3 { 12 } else { 10 };

    for seed in 0..n_nodes {
        if is_dirichlet_node[seed] || agg[seed] != usize::MAX {
            continue;
        }
        // Only start a new aggregate if all strong neighbors are unaggregated (MIS-like spacing)
        let free_strong = strong[seed]
            .iter()
            .filter(|&&nb| agg[nb] == usize::MAX)
            .count();
        if free_strong == 0 {
            continue;
        }
        let aid = agg_sizes.len();
        agg[seed] = aid;
        let mut sz = 1usize;
        for &nb in &strong[seed] {
            if agg[nb] == usize::MAX && sz < max_agg_size {
                agg[nb] = aid;
                sz += 1;
            }
        }
        agg_sizes.push(sz);
    }

    // Pass 2: Attach leftover unaggregated nodes to smallest neighboring aggregate (or start new one)
    for i in 0..n_nodes {
        if is_dirichlet_node[i] || agg[i] != usize::MAX {
            continue;
        }
        let mut best_agg = None;
        let mut best_sz = usize::MAX;
        for &nb in &strong[i] {
            let a_nb = agg[nb];
            if a_nb != usize::MAX && agg_sizes[a_nb] < best_sz {
                best_sz = agg_sizes[a_nb];
                best_agg = Some(a_nb);
            }
        }
        if let Some(a_nb) = best_agg {
            agg[i] = a_nb;
            agg_sizes[a_nb] += 1;
        } else {
            let aid = agg_sizes.len();
            agg[i] = aid;
            agg_sizes.push(1);
        }
    }

    (agg, agg_sizes.len())
}

/// Galerkin coarse-grid operator A_c = P^T A P for piecewise-constant block prolongation P.
/// Runs in O(nnz(A)) time!
fn galerkin_coarsen(a: &CsrMatrix, agg: &[usize], b: usize, n_aggs: usize) -> CsrMatrix {
    let n_coarse = n_aggs * b;
    let mut tb = TripletBuilder::with_capacity(n_coarse, n_coarse, a.nnz() / 2 + n_coarse);
    let n_nodes = a.nrows / b;
    for node_i in 0..n_nodes {
        let ai = agg[node_i];
        if ai == usize::MAX {
            continue;
        }
        for ki in 0..b {
            let r = node_i * b + ki;
            let cr = ai * b + ki;
            for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
                let v = a.values[idx];
                if v == 0.0 {
                    continue;
                }
                let col = a.col_idx[idx];
                let node_j = col / b;
                let aj = agg[node_j];
                if aj == usize::MAX {
                    continue;
                }
                let kj = col % b;
                tb.add(cr, aj * b + kj, v);
            }
        }
    }
    tb.build_csr()
}

fn extract_block3_inverses(a: &CsrMatrix) -> Vec<Mat3> {
    let n_nodes = a.nrows / 3;
    (0..n_nodes)
        .map(|node| {
            let base = node * 3;
            let mut m = [[0.0; 3]; 3];
            for (i, row_m) in m.iter_mut().enumerate() {
                let r = base + i;
                for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
                    let c = a.col_idx[idx];
                    if c >= base && c < base + 3 {
                        row_m[c - base] = a.values[idx];
                    }
                }
            }
            if let Some((inv, det)) = Mat3(m).inverse() {
                if det > 0.0 {
                    return inv;
                }
            }
            let mut fb = [[0.0; 3]; 3];
            for i in 0..3 {
                fb[i][i] = if m[i][i].abs() > 1e-20 {
                    1.0 / m[i][i]
                } else {
                    1.0
                };
            }
            Mat3(fb)
        })
        .collect()
}

fn gs_forward_scalar(a: &CsrMatrix, diag: &[f64], rhs: &[f64], x: &mut [f64]) {
    for r in 0..a.nrows {
        let d = diag[r];
        if d.abs() <= 1e-24 {
            continue;
        }
        let mut sum = rhs[r];
        for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
            let c = a.col_idx[idx];
            if c != r {
                sum -= a.values[idx] * x[c];
            }
        }
        x[r] = sum / d;
    }
}

fn gs_backward_scalar(a: &CsrMatrix, diag: &[f64], rhs: &[f64], x: &mut [f64]) {
    for r in (0..a.nrows).rev() {
        let d = diag[r];
        if d.abs() <= 1e-24 {
            continue;
        }
        let mut sum = rhs[r];
        for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
            let c = a.col_idx[idx];
            if c != r {
                sum -= a.values[idx] * x[c];
            }
        }
        x[r] = sum / d;
    }
}

fn gs_forward_block3(a: &CsrMatrix, inv_blocks: &[Mat3], rhs: &[f64], x: &mut [f64]) {
    for (node, inv_b) in inv_blocks.iter().enumerate() {
        let base = node * 3;
        let mut res = [rhs[base], rhs[base + 1], rhs[base + 2]];
        for (i, slot) in res.iter_mut().enumerate() {
            let r = base + i;
            for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
                let c = a.col_idx[idx];
                if c < base || c >= base + 3 {
                    *slot -= a.values[idx] * x[c];
                }
            }
        }
        let sol = inv_b.mul_vec(res);
        x[base] = sol[0];
        x[base + 1] = sol[1];
        x[base + 2] = sol[2];
    }
}

fn gs_backward_block3(a: &CsrMatrix, inv_blocks: &[Mat3], rhs: &[f64], x: &mut [f64]) {
    let n_nodes = a.nrows / 3;
    for node in (0..n_nodes).rev() {
        let base = node * 3;
        let mut res = [rhs[base], rhs[base + 1], rhs[base + 2]];
        for (i, slot) in res.iter_mut().enumerate() {
            let r = base + i;
            for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
                let c = a.col_idx[idx];
                if c < base || c >= base + 3 {
                    *slot -= a.values[idx] * x[c];
                }
            }
        }
        let sol = inv_blocks[node].mul_vec(res);
        x[base] = sol[0];
        x[base + 1] = sol[1];
        x[base + 2] = sol[2];
    }
}

#[cfg(test)]
mod tests {
    use crate::material::lookup_material;
    use crate::math::Vec3;
    use crate::mesh::VolumeMesh;
    use crate::structural::{LinearSolverChoice, StaticProblem, StructuralLoad, solve_static};

    #[test]
    fn test_amg_pcg_beats_ic0_on_3d_beam() {
        let mat = lookup_material("Al6061_T6").unwrap();
        // 24 x 6 x 4 HEX8 = 576 elements, 25*7*5 = 875 nodes = 2625 DOFs
        let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(1.0, 0.12, 0.08), 24, 6, 4);
        let mut prob = StaticProblem::new(mat);
        let fixed = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
        prob.fix_nodes(&fixed);
        let tip = mesh.select_faces(|f| (f.centroid.x - 1.0).abs() < 1e-6);
        prob.loads.push(StructuralLoad::TotalFaceForce {
            face_indices: tip,
            total_force: Vec3::new(0.0, -1000.0, 0.0),
        });

        prob.solver = LinearSolverChoice::PcgIc0;
        let res_ic0 = solve_static(&mesh, &prob).unwrap();

        prob.solver = LinearSolverChoice::PcgAmg;
        let res_amg = solve_static(&mesh, &prob).unwrap();

        // Solutions must match to high precision
        let rel_diff = (res_amg.max_displacement - res_ic0.max_displacement).abs()
            / res_ic0.max_displacement;
        assert!(
            rel_diff < 1e-5,
            "AMG vs IC0 displacement mismatch: {rel_diff:.3e}"
        );
        // AMG should take significantly fewer iterations than IC(0)
        assert!(
            res_amg.iterations < res_ic0.iterations,
            "Expected AMG ({}) < IC0 ({}) iterations",
            res_amg.iterations,
            res_ic0.iterations
        );
    }
}
