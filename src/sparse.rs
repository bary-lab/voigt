use std::collections::VecDeque;

use crate::error::{Result, VoigtError};
use crate::math::{Mat3, dot_slice, norm2};
use crate::parallel::{parallel_fill_mut, parallel_range_map};

/// Compressed Sparse Row (CSR) matrix with sorted column indices per row.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<f64>,
}

/// Compressed Sparse Column (CSC) matrix with sorted row indices per column.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<f64>,
}

/// Sparse triplet accumulator.
#[derive(Debug, Clone, Default)]
pub struct TripletBuilder {
    pub nrows: usize,
    pub ncols: usize,
    pub entries: Vec<(usize, usize, f64)>,
}

impl TripletBuilder {
    pub fn with_capacity(nrows: usize, ncols: usize, cap: usize) -> Self {
        Self {
            nrows,
            ncols,
            entries: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn add(&mut self, r: usize, c: usize, v: f64) {
        if v != 0.0 {
            self.entries.push((r, c, v));
        }
    }

    pub fn extend_from(&mut self, other: Vec<(usize, usize, f64)>) {
        self.entries.extend(other);
    }

    /// Assemble into CSR by counting rows, bucketing, sorting columns per row in parallel, and summing duplicates.
    pub fn build_csr(self) -> CsrMatrix {
        let nrows = self.nrows;
        let ncols = self.ncols;
        let mut counts = vec![0usize; nrows];
        for &(r, _, _) in &self.entries {
            if r < nrows {
                counts[r] += 1;
            }
        }
        let mut offsets = vec![0usize; nrows + 1];
        for r in 0..nrows {
            offsets[r + 1] = offsets[r] + counts[r];
        }
        let total = offsets[nrows];
        let mut buckets: Vec<(usize, f64)> = vec![(0, 0.0); total];
        let mut cursor = offsets[..nrows].to_vec();
        for (r, c, v) in self.entries {
            if r < nrows && c < ncols {
                let pos = cursor[r];
                buckets[pos] = (c, v);
                cursor[r] = pos + 1;
            }
        }

        // Compress each row in parallel chunks
        let chunks = parallel_range_map(nrows, 512, |r_lo, r_hi| {
            let mut local_lens = Vec::with_capacity(r_hi - r_lo);
            let mut local_cols = Vec::new();
            let mut local_vals = Vec::new();
            let mut row_tmp: Vec<(usize, f64)> = Vec::new();

            for r in r_lo..r_hi {
                let slice = &buckets[offsets[r]..offsets[r + 1]];
                if slice.is_empty() {
                    local_lens.push(0usize);
                    continue;
                }
                row_tmp.clear();
                row_tmp.extend_from_slice(slice);
                crate::math::compact_sort_by(&mut row_tmp, |&(ca, _), &(cb, _)| ca.cmp(&cb));

                let start_len = local_cols.len();
                let mut cur_c = row_tmp[0].0;
                let mut cur_v = row_tmp[0].1;
                for &(c, v) in &row_tmp[1..] {
                    if c == cur_c {
                        cur_v += v;
                    } else {
                        local_cols.push(cur_c);
                        local_vals.push(cur_v);
                        cur_c = c;
                        cur_v = v;
                    }
                }
                local_cols.push(cur_c);
                local_vals.push(cur_v);
                local_lens.push(local_cols.len() - start_len);
            }
            (local_lens, local_cols, local_vals)
        });

        let nnz: usize = chunks.iter().map(|(_, c, _)| c.len()).sum();
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        let mut running = 0usize;
        row_ptr.push(0);
        for (lens, cols, vals) in chunks {
            for len in lens {
                running += len;
                row_ptr.push(running);
            }
            col_idx.extend(cols);
            values.extend(vals);
        }

        CsrMatrix {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        }
    }
}

impl CsrMatrix {
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn from_triplets(nrows: usize, ncols: usize, entries: Vec<(usize, usize, f64)>) -> Self {
        let mut tb = TripletBuilder {
            nrows,
            ncols,
            entries,
        };
        tb.entries.retain(|&(_, _, v)| v != 0.0);
        tb.build_csr()
    }

    /// Convert CSR to CSC format.
    pub fn to_csc(&self) -> CscMatrix {
        let mut col_counts = vec![0usize; self.ncols];
        for &c in &self.col_idx {
            col_counts[c] += 1;
        }
        let mut col_ptr = vec![0usize; self.ncols + 1];
        for c in 0..self.ncols {
            col_ptr[c + 1] = col_ptr[c] + col_counts[c];
        }
        let mut row_idx = vec![0usize; self.nnz()];
        let mut values = vec![0.0; self.nnz()];
        let mut next = col_ptr[..self.ncols].to_vec();
        for r in 0..self.nrows {
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                let c = self.col_idx[idx];
                let pos = next[c];
                row_idx[pos] = r;
                values[pos] = self.values[idx];
                next[c] = pos + 1;
            }
        }
        CscMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            col_ptr,
            row_idx,
            values,
        }
    }

    /// Multi-threaded y = A * x.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(y.len(), self.nrows);
        let row_ptr = &self.row_ptr;
        let col_idx = &self.col_idx;
        let values = &self.values;

        parallel_fill_mut(y, 1024, |r_offset, y_chunk| {
            for (local_r, slot) in y_chunk.iter_mut().enumerate() {
                let r = r_offset + local_r;
                let start = row_ptr[r];
                let end = row_ptr[r + 1];
                let mut sum = 0.0;
                for idx in start..end {
                    sum += values[idx] * x[col_idx[idx]];
                }
                *slot = sum;
            }
        });
    }

    /// Compute y = A * x allocating a new vector.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.nrows];
        self.spmv(x, &mut y);
        y
    }

    /// Extract main diagonal entries.
    pub fn diagonal(&self) -> Vec<f64> {
        let n = self.nrows.min(self.ncols);
        let mut d = vec![0.0; n];
        for (r, slot) in d.iter_mut().enumerate() {
            let cols = &self.col_idx[self.row_ptr[r]..self.row_ptr[r + 1]];
            if let Ok(off) = cols.binary_search(&r) {
                *slot = self.values[self.row_ptr[r] + off];
            }
        }
        d
    }

    /// Lookup entry (r, c), returning 0.0 if absent.
    pub fn get(&self, r: usize, c: usize) -> f64 {
        let start = self.row_ptr[r];
        let end = self.row_ptr[r + 1];
        if let Ok(off) = self.col_idx[start..end].binary_search(&c) {
            self.values[start + off]
        } else {
            0.0
        }
    }

    /// Add `delta` to an existing CSR entry `(r, c)`. Returns true if found.
    pub fn add_in_place(&mut self, r: usize, c: usize, delta: f64) -> bool {
        let start = self.row_ptr[r];
        let end = self.row_ptr[r + 1];
        if let Ok(off) = self.col_idx[start..end].binary_search(&c) {
            self.values[start + off] += delta;
            true
        } else {
            false
        }
    }

    /// Apply symmetric Dirichlet boundary conditions: x[dof] = val.
    /// Preserves matrix symmetry and keeps diagonal scaling well-conditioned.
    pub fn apply_dirichlet(&mut self, rhs: &mut [f64], fixed: &[(usize, f64)]) {
        if fixed.is_empty() {
            return;
        }
        let n = self.nrows;
        let mut is_fixed = vec![false; n];
        let mut fixed_val = vec![0.0; n];
        for &(dof, val) in fixed {
            if dof < n {
                is_fixed[dof] = true;
                fixed_val[dof] = val;
            }
        }

        // Compute average positive diagonal scale for clean conditioning
        let diag = self.diagonal();
        let (sum_d, cnt_d) = diag
            .iter()
            .filter(|&&v| v > 0.0 && v.is_finite())
            .fold((0.0, 0usize), |(s, c), &v| (s + v, c + 1));
        let avg_diag = if cnt_d > 0 {
            sum_d / (cnt_d as f64)
        } else {
            1.0
        };

        for (r, (w, ((&fix_r, &fval_r), (&diag_r, rhs_r)))) in self
            .row_ptr
            .windows(2)
            .zip(
                is_fixed
                    .iter()
                    .zip(fixed_val.iter())
                    .zip(diag.iter().zip(rhs.iter_mut())),
            )
            .enumerate()
        {
            let (start, end) = (w[0], w[1]);
            let cols = &self.col_idx[start..end];
            let vals = &mut self.values[start..end];
            if fix_r {
                let scale = if diag_r > 1e-12 * avg_diag {
                    diag_r
                } else {
                    avg_diag
                };
                for (&c, v) in cols.iter().zip(vals.iter_mut()) {
                    *v = if c == r { scale } else { 0.0 };
                }
                *rhs_r = scale * fval_r;
            } else {
                for (&c, v) in cols.iter().zip(vals.iter_mut()) {
                    if is_fixed[c] {
                        if fixed_val[c] != 0.0 {
                            *rhs_r -= *v * fixed_val[c];
                        }
                        *v = 0.0;
                    }
                }
            }
        }
    }

    /// Form linear combination alpha * self + beta * other (for transient thermal or shift-invert).
    pub fn add_scaled(&self, alpha: f64, other: &CsrMatrix, beta: f64) -> CsrMatrix {
        let nrows = self.nrows.min(other.nrows);
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::with_capacity(self.nnz().max(other.nnz()));
        let mut values = Vec::with_capacity(self.nnz().max(other.nnz()));
        row_ptr.push(0);

        for (wa, wb) in self
            .row_ptr
            .windows(2)
            .zip(other.row_ptr.windows(2))
            .take(nrows)
        {
            let (ac, av) = (&self.col_idx[wa[0]..wa[1]], &self.values[wa[0]..wa[1]]);
            let (bc, bv) = (&other.col_idx[wb[0]..wb[1]], &other.values[wb[0]..wb[1]]);
            let (mut i, mut j) = (0usize, 0usize);
            while i < ac.len() && j < bc.len() {
                if ac[i] < bc[j] {
                    col_idx.push(ac[i]);
                    values.push(alpha * av[i]);
                    i += 1;
                } else if bc[j] < ac[i] {
                    col_idx.push(bc[j]);
                    values.push(beta * bv[j]);
                    j += 1;
                } else {
                    col_idx.push(ac[i]);
                    values.push(alpha * av[i] + beta * bv[j]);
                    i += 1;
                    j += 1;
                }
            }
            for (&c, &v) in ac[i..].iter().zip(av[i..].iter()) {
                col_idx.push(c);
                values.push(alpha * v);
            }
            for (&c, &v) in bc[j..].iter().zip(bv[j..].iter()) {
                col_idx.push(c);
                values.push(beta * v);
            }
            row_ptr.push(col_idx.len());
        }

        CsrMatrix {
            nrows,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Detect disconnected floating components that lack sufficient Dirichlet constraints.
    /// `dof_per_node`: 3 for 3D elasticity (requires >= 6 fixed DOFs per component), 1 for thermal (>= 1).
    pub fn check_constraint_sufficiency(
        &self,
        dof_per_node: usize,
        fixed_dofs: &[usize],
    ) -> Result<()> {
        let n_nodes = self.nrows / dof_per_node;
        if n_nodes == 0 {
            return Err(VoigtError::sing("Empty linear system"));
        }
        let mut fixed_mask = vec![false; self.nrows];
        for &d in fixed_dofs {
            if d < self.nrows {
                fixed_mask[d] = true;
            }
        }
        let min_fixed = if dof_per_node == 3 { 6 } else { 1 };

        // Check zero diagonal on unconstrained DOFs
        let diag = self.diagonal();
        for (dof, &dval) in diag.iter().enumerate() {
            if !fixed_mask[dof] && (!dval.is_finite() || dval <= 1e-20) {
                return Err(VoigtError::SingularMatrix(format!(
                    "Unconstrained DOF {dof} has non-positive or degenerate diagonal {dval:.3e}"
                )));
            }
        }

        // BFS over nodal adjacency
        let mut visited = vec![false; n_nodes];
        let mut queue = VecDeque::new();
        let mut comp_id = 0usize;
        for start_node in 0..n_nodes {
            if visited[start_node] {
                continue;
            }
            comp_id += 1;
            visited[start_node] = true;
            queue.push_back(start_node);
            let mut comp_nodes = 0usize;
            let mut comp_fixed_dofs = 0usize;
            let mut comp_fixed_axes = [0usize; 3];

            while let Some(u) = queue.pop_front() {
                comp_nodes += 1;
                for (k, axis_cnt) in comp_fixed_axes
                    .iter_mut()
                    .enumerate()
                    .take(dof_per_node)
                {
                    let dof = u * dof_per_node + k;
                    if fixed_mask[dof] {
                        comp_fixed_dofs += 1;
                        *axis_cnt += 1;
                    }
                    for idx in self.row_ptr[dof]..self.row_ptr[dof + 1] {
                        if self.values[idx].abs() > 0.0 {
                            let v = self.col_idx[idx] / dof_per_node;
                            if v < n_nodes && !visited[v] {
                                visited[v] = true;
                                queue.push_back(v);
                            }
                        }
                    }
                }
            }

            if comp_fixed_dofs < min_fixed {
                return Err(VoigtError::SingularMatrix(format!(
                    "Connected component #{comp_id} ({comp_nodes} nodes) is under-constrained: \
                     has {comp_fixed_dofs} fixed DOFs (requires >= {min_fixed} to prevent rigid-body motion)"
                )));
            }
            if dof_per_node == 3
                && (comp_fixed_axes[0] == 0 || comp_fixed_axes[1] == 0 || comp_fixed_axes[2] == 0)
            {
                return Err(VoigtError::SingularMatrix(format!(
                    "Connected component #{comp_id} ({comp_nodes} nodes) is unconstrained along at least one X/Y/Z axis (fixed per axis: {:?})",
                    comp_fixed_axes
                )));
            }
        }
        Ok(())
    }
}

/// Preconditioner interface for PCG.
pub trait Preconditioner: Sync {
    fn apply(&self, r: &[f64], z: &mut [f64]);
}

/// Scalar Jacobi diagonal preconditioner.
pub struct JacobiPreconditioner {
    inv_diag: Vec<f64>,
}

impl JacobiPreconditioner {
    pub fn build(a: &CsrMatrix) -> Self {
        let inv_diag = a
            .diagonal()
            .into_iter()
            .map(|d| if d.abs() > 1e-20 { 1.0 / d } else { 1.0 })
            .collect();
        Self { inv_diag }
    }
}

impl Preconditioner for JacobiPreconditioner {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        for ((zi, &ri), &id) in z.iter_mut().zip(r.iter()).zip(self.inv_diag.iter()) {
            *zi = ri * id;
        }
    }
}

/// 3x3 Nodal Block-Jacobi preconditioner for 3D elasticity.
pub struct BlockJacobi3Preconditioner {
    inv_blocks: Vec<Mat3>,
}

impl BlockJacobi3Preconditioner {
    pub fn build(a: &CsrMatrix) -> Self {
        assert_eq!(a.nrows % 3, 0);
        let n_nodes = a.nrows / 3;
        let inv_blocks: Vec<Mat3> = (0..n_nodes)
            .map(|node| {
                let base = node * 3;
                let mut m = [[0.0; 3]; 3];
                for (i, row_m) in m.iter_mut().enumerate() {
                    let r = base + i;
                    let start = a.row_ptr[r];
                    let end = a.row_ptr[r + 1];
                    for idx in start..end {
                        let c = a.col_idx[idx];
                        if c >= base && c < base + 3 {
                            row_m[c - base] = a.values[idx];
                        }
                    }
                }
                let mat = Mat3(m);
                if let Some((inv, det)) = mat.inverse() {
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
            .collect();
        Self { inv_blocks }
    }
}

impl Preconditioner for BlockJacobi3Preconditioner {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        let blocks = &self.inv_blocks;
        parallel_fill_mut(z, 3072, |offset, z_slice| {
            // Note: offset may not be multiple of 3 if chunk isn't aligned; handle arbitrary offset cleanly.
            let mut idx = 0;
            while idx < z_slice.len() {
                let global = offset + idx;
                let node = global / 3;
                let comp = global % 3;
                let base = node * 3;
                let row = blocks[node].0[comp];
                z_slice[idx] = row[0] * r[base] + row[1] * r[base + 1] + row[2] * r[base + 2];
                idx += 1;
            }
        });
    }
}

/// Incomplete Cholesky IC(0) preconditioner with automatic shifted Manteuffel stabilization.
pub struct Ic0Preconditioner {
    /// Lower triangular L stored by rows (diagonal is last entry of each row).
    l_row_ptr: Vec<usize>,
    l_col_idx: Vec<usize>,
    l_val: Vec<f64>,
    /// Transpose L^T stored by rows for fast backward solve.
    lt_row_ptr: Vec<usize>,
    lt_col_idx: Vec<usize>,
    lt_val: Vec<f64>,
}

impl Ic0Preconditioner {
    pub fn build(a: &CsrMatrix) -> Option<Self> {
        let n = a.nrows;
        let shifts = [0.0, 1e-4, 1e-3, 1e-2, 5e-2, 2e-1, 5e-1];

        // Extract lower triangle pattern once
        let mut l_row_ptr = Vec::with_capacity(n + 1);
        let mut l_col_idx = Vec::with_capacity(a.nnz() / 2 + n);
        let mut a_lower = Vec::with_capacity(a.nnz() / 2 + n);
        l_row_ptr.push(0);
        for r in 0..n {
            for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
                let c = a.col_idx[idx];
                if c <= r {
                    l_col_idx.push(c);
                    a_lower.push(a.values[idx]);
                }
            }
            if l_col_idx.last().copied() != Some(r) {
                l_col_idx.push(r);
                a_lower.push(0.0);
            }
            l_row_ptr.push(l_col_idx.len());
        }

        for &shift in &shifts {
            let mut l_val = a_lower.clone();
            if shift > 0.0 {
                for r in 0..n {
                    let d_idx = l_row_ptr[r + 1] - 1;
                    l_val[d_idx] *= 1.0 + shift;
                }
            }
            let mut ok = true;
            for i in 0..n {
                let i_start = l_row_ptr[i];
                let i_end = l_row_ptr[i + 1];
                let i_diag = i_end - 1;

                for p in i_start..i_diag {
                    let j = l_col_idx[p];
                    let j_start = l_row_ptr[j];
                    let j_diag = l_row_ptr[j + 1] - 1;

                    // Dot product of L[i, 0..j) and L[j, 0..j)
                    let mut sum = l_val[p];
                    let mut pi = i_start;
                    let mut pj = j_start;
                    while pi < p && pj < j_diag {
                        let ci = l_col_idx[pi];
                        let cj = l_col_idx[pj];
                        if ci == cj {
                            sum -= l_val[pi] * l_val[pj];
                            pi += 1;
                            pj += 1;
                        } else if ci < cj {
                            pi += 1;
                        } else {
                            pj += 1;
                        }
                    }
                    let ljj = l_val[j_diag];
                    if ljj.abs() < 1e-20 {
                        ok = false;
                        break;
                    }
                    l_val[p] = sum / ljj;
                }
                if !ok {
                    break;
                }

                let mut diag_sum = l_val[i_diag];
                for &v in &l_val[i_start..i_diag] {
                    diag_sum -= v * v;
                }
                if diag_sum <= 1e-18 || !diag_sum.is_finite() {
                    ok = false;
                    break;
                }
                l_val[i_diag] = diag_sum.sqrt();
            }

            if ok {
                // Build L^T CSR for fast cache-friendly backward substitution
                let mut lt_counts = vec![0usize; n];
                for &c in &l_col_idx {
                    lt_counts[c] += 1;
                }
                let mut lt_row_ptr = vec![0usize; n + 1];
                for r in 0..n {
                    lt_row_ptr[r + 1] = lt_row_ptr[r] + lt_counts[r];
                }
                let nnz = l_val.len();
                let mut lt_col_idx = vec![0usize; nnz];
                let mut lt_val = vec![0.0; nnz];
                let mut next = lt_row_ptr[..n].to_vec();
                for r in 0..n {
                    for idx in l_row_ptr[r]..l_row_ptr[r + 1] {
                        let c = l_col_idx[idx];
                        let pos = next[c];
                        lt_col_idx[pos] = r;
                        lt_val[pos] = l_val[idx];
                        next[c] = pos + 1;
                    }
                }
                return Some(Self {
                    l_row_ptr,
                    l_col_idx,
                    l_val,
                    lt_row_ptr,
                    lt_col_idx,
                    lt_val,
                });
            }
        }
        None
    }
}

impl Preconditioner for Ic0Preconditioner {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        // Forward substitution: L * y = r (store y in z)
        for (i, (&ri, w)) in r.iter().zip(self.l_row_ptr.windows(2)).enumerate() {
            let (start, diag) = (w[0], w[1] - 1);
            let mut sum = ri;
            for (&lv, &c) in self.l_val[start..diag]
                .iter()
                .zip(self.l_col_idx[start..diag].iter())
            {
                sum -= lv * z[c];
            }
            z[i] = sum / self.l_val[diag];
        }
        // Backward substitution: L^T * z = y
        for (i, w) in self.lt_row_ptr.windows(2).enumerate().rev() {
            let (start, end) = (w[0], w[1]);
            let mut sum = z[i];
            for (&lv, &c) in self.lt_val[start + 1..end]
                .iter()
                .zip(self.lt_col_idx[start + 1..end].iter())
            {
                sum -= lv * z[c];
            }
            z[i] = sum / self.lt_val[start];
        }
    }
}

/// Reverse Cuthill-McKee (RCM) bandwidth-minimizing permutation for a symmetric CSR matrix.
pub fn rcm_permutation(a: &CsrMatrix) -> Vec<usize> {
    let n = a.nrows;
    let mut degrees: Vec<usize> = (0..n)
        .map(|r| a.row_ptr[r + 1] - a.row_ptr[r])
        .collect();
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut queue = VecDeque::new();
    let mut neighbors = Vec::new();

    while order.len() < n {
        // Pick unvisited vertex of minimum degree (pseudo-peripheral seed)
        let mut seed = None;
        let mut best_deg = usize::MAX;
        for (i, &vis) in visited.iter().enumerate() {
            if !vis && degrees[i] < best_deg {
                best_deg = degrees[i];
                seed = Some(i);
            }
        }
        let Some(start) = seed else { break };
        visited[start] = true;
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            order.push(u);
            neighbors.clear();
            for idx in a.row_ptr[u]..a.row_ptr[u + 1] {
                let v = a.col_idx[idx];
                if !visited[v] && a.values[idx] != 0.0 {
                    neighbors.push(v);
                }
            }
            crate::math::compact_sort_by(&mut neighbors, |&a, &b| degrees[a].cmp(&degrees[b]));
            for &v in &neighbors {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }
    // Reverse Cuthill-McKee
    order.reverse();
    degrees.clear();
    order
}

/// Direct Sparse Skyline (Profile) LDL^T Factorization with RCM Reordering.
/// Ideal for exact solves (machine precision), coarse AMG grids, and shift-invert modal inner solves!
#[derive(Debug, Clone)]
pub struct SkylineLdlt {
    n: usize,
    perm: Vec<usize>,
    /// Start column index (first nonzero) of each reordered row i.
    first_col: Vec<usize>,
    /// Offset in `profile` where row i begins (stores columns first_col[i]..i).
    row_offset: Vec<usize>,
    /// Lower triangular L entries (unit diagonal implicit).
    l_profile: Vec<f64>,
    /// Diagonal D entries.
    d: Vec<f64>,
}

impl SkylineLdlt {
    /// Factorize a symmetric (SPD or symmetric indefinite with shift) CSR matrix.
    pub fn factorize(a: &CsrMatrix) -> Result<Self> {
        let n = a.nrows;
        let perm = rcm_permutation(a);
        let mut inv_perm = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_perm[old_i] = new_i;
        }

        // Determine skyline profile (first nonzero column in each reordered lower-triangle row)
        let mut first_col: Vec<usize> = (0..n).collect();
        for (new_i, &old_i) in perm.iter().enumerate() {
            let mut min_c = new_i;
            for idx in a.row_ptr[old_i]..a.row_ptr[old_i + 1] {
                if a.values[idx] != 0.0 {
                    let new_j = inv_perm[a.col_idx[idx]];
                    if new_j < min_c {
                        min_c = new_j;
                    }
                }
            }
            first_col[new_i] = min_c;
        }

        let mut row_offset = Vec::with_capacity(n + 1);
        let mut total_profile = 0usize;
        row_offset.push(0);
        for (i, &fc) in first_col.iter().enumerate() {
            total_profile += i - fc;
            row_offset.push(total_profile);
        }
        let mut l_profile = vec![0.0; total_profile];
        let mut d = vec![0.0; n];

        // Populate reordered matrix entries into skyline
        for (new_i, &old_i) in perm.iter().enumerate() {
            let fc = first_col[new_i];
            let off = row_offset[new_i];
            for idx in a.row_ptr[old_i]..a.row_ptr[old_i + 1] {
                let v = a.values[idx];
                if v == 0.0 {
                    continue;
                }
                let new_j = inv_perm[a.col_idx[idx]];
                if new_j == new_i {
                    d[new_i] = v;
                } else if new_j < new_i {
                    l_profile[off + (new_j - fc)] = v;
                }
            }
        }

        // In-place skyline LDL^T factorization
        for i in 0..n {
            let fc_i = first_col[i];
            let off_i = row_offset[i];
            for j in fc_i..i {
                let fc_j = first_col[j];
                let off_j = row_offset[j];
                let k_start = fc_i.max(fc_j);
                let mut sum = l_profile[off_i + (j - fc_i)];
                for k in k_start..j {
                    sum -= l_profile[off_i + (k - fc_i)] * l_profile[off_j + (k - fc_j)] * d[k];
                }
                l_profile[off_i + (j - fc_i)] = sum / d[j];
            }
            let mut diag = d[i];
            for k in fc_i..i {
                let lik = l_profile[off_i + (k - fc_i)];
                diag -= lik * lik * d[k];
            }
            if !diag.is_finite() || diag.abs() < 1e-22 {
                return Err(VoigtError::SingularMatrix(format!(
                    "Zero or singular pivot ({diag:.3e}) at reordered row {i} (original DOF {})",
                    perm[i]
                )));
            }
            d[i] = diag;
        }

        Ok(Self {
            n,
            perm,
            first_col,
            row_offset,
            l_profile,
            d,
        })
    }

    pub fn profile_nnz(&self) -> usize {
        self.l_profile.len() + self.n
    }

    /// Solve A * x = b using the precomputed LDL^T factors.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        // Forward: L * y = P * b
        for i in 0..n {
            let fc = self.first_col[i];
            let off = self.row_offset[i];
            let len = i - fc;
            let mut sum = y[i];
            for (&lv, &yk) in self.l_profile[off..off + len].iter().zip(y[fc..i].iter()) {
                sum -= lv * yk;
            }
            y[i] = sum;
        }
        // Diagonal: D * z = y
        for (yi, &di) in y.iter_mut().zip(self.d.iter()) {
            *yi /= di;
        }
        // Backward: L^T * w = z
        for i in (0..n).rev() {
            let yi = y[i];
            if yi == 0.0 {
                continue;
            }
            let fc = self.first_col[i];
            let off = self.row_offset[i];
            let len = i - fc;
            for (&lv, yk) in self.l_profile[off..off + len]
                .iter()
                .zip(y[fc..i].iter_mut())
            {
                *yk -= lv * yi;
            }
        }
        let mut x = vec![0.0; n];
        for (&p, &yi) in self.perm.iter().zip(y.iter()) {
            x[p] = yi;
        }
        x
    }
}

/// Configuration for iterative PCG solver.
#[derive(Debug, Clone, Copy)]
pub struct PcgConfig {
    pub tol: f64,
    pub max_iters: usize,
}

impl Default for PcgConfig {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iters: 10_000,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SolveStats {
    pub iterations: usize,
    pub relative_residual: f64,
    pub converged: bool,
}

/// Multi-threaded Preconditioned Conjugate Gradient (PCG) solver for SPD systems A * x = b.
pub fn pcg_solve<P: Preconditioner>(
    a: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    precond: &P,
    cfg: PcgConfig,
) -> Result<SolveStats> {
    pcg_solve_dyn(a, b, x, precond, cfg)
}

#[inline(never)]
fn pcg_solve_dyn(
    a: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    precond: &dyn Preconditioner,
    cfg: PcgConfig,
) -> Result<SolveStats> {
    let n = a.nrows;
    assert_eq!(b.len(), n);
    assert_eq!(x.len(), n);

    let b_norm = norm2(b);
    if b_norm <= 1e-30 {
        x.fill(0.0);
        return Ok(SolveStats {
            iterations: 0,
            relative_residual: 0.0,
            converged: true,
        });
    }

    let mut r = vec![0.0; n];
    let mut ap = vec![0.0; n];
    if x.iter().any(|&v| v != 0.0) {
        a.spmv(x, &mut ap);
        for i in 0..n {
            r[i] = b[i] - ap[i];
        }
    } else {
        r.copy_from_slice(b);
    }

    let init_res = norm2(&r) / b_norm;
    if init_res <= cfg.tol {
        return Ok(SolveStats {
            iterations: 0,
            relative_residual: init_res,
            converged: true,
        });
    }

    let mut z = vec![0.0; n];
    precond.apply(&r, &mut z);
    let mut p = z.clone();
    let mut rz_old = dot_slice(&r, &z);

    if !rz_old.is_finite() || rz_old <= 0.0 {
        return Err(VoigtError::sing("Preconditioner inner product r^T z <= 0 (system may be singular or indefinite)"));
    }

    let mut rel_res = init_res;
    for iter in 1..=cfg.max_iters {
        a.spmv(&p, &mut ap);
        let p_ap = dot_slice(&p, &ap);
        if !p_ap.is_finite() || p_ap <= 0.0 {
            return Err(VoigtError::SingularMatrix(format!(
                "Non-positive curvature p^T A p = {p_ap:.3e} at PCG iter {iter} (check boundary constraints)"
            )));
        }

        let alpha = rz_old / p_ap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        rel_res = norm2(&r) / b_norm;
        if !rel_res.is_finite() {
            return Err(VoigtError::SolverDiverged {
                iterations: iter,
                residual: rel_res,
                reason: "Residual became NaN/Inf".into(),
            });
        }
        if rel_res <= cfg.tol {
            return Ok(SolveStats {
                iterations: iter,
                relative_residual: rel_res,
                converged: true,
            });
        }

        precond.apply(&r, &mut z);
        let rz_new = dot_slice(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(VoigtError::SolverDiverged {
                iterations: iter,
                residual: rel_res,
                reason: "Preconditioned inner product lost positivity".into(),
            });
        }
        let beta = rz_new / rz_old;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }

    Err(VoigtError::SolverDiverged {
        iterations: cfg.max_iters,
        residual: rel_res,
        reason: "Exceeded maximum PCG iterations without reaching tolerance".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poisson_1d_matrix(n: usize) -> CsrMatrix {
        let mut tb = TripletBuilder::with_capacity(n, n, 3 * n);
        for i in 0..n {
            tb.add(i, i, 2.0);
            if i > 0 {
                tb.add(i, i - 1, -1.0);
            }
            if i + 1 < n {
                tb.add(i, i + 1, -1.0);
            }
        }
        tb.build_csr()
    }

    #[test]
    fn test_csr_csc_and_pcg_ic0() {
        let n = 200;
        let a = poisson_1d_matrix(n);
        let csc = a.to_csc();
        assert_eq!(csc.values.len(), a.nnz());

        let x_true: Vec<f64> = (0..n).map(|i| ((i + 1) as f64).sin()).collect();
        let b = a.mul_vec(&x_true);

        let ic0 = Ic0Preconditioner::build(&a).expect("IC(0) should succeed");
        let mut x = vec![0.0; n];
        let stats = pcg_solve(&a, &b, &mut x, &ic0, PcgConfig::default()).unwrap();
        assert!(stats.converged);
        // For tridiagonal SPD, IC(0) IS exact Cholesky -> converges in 1 iteration!
        assert!(stats.iterations <= 2);
        for (xi, xt) in x.iter().zip(x_true.iter()) {
            assert!((xi - xt).abs() < 1e-8);
        }
    }

    #[test]
    fn test_skyline_ldlt_rcm_exact() {
        let n = 120;
        let a = poisson_1d_matrix(n);
        let x_true: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1 + 1.0).collect();
        let b = a.mul_vec(&x_true);

        let factor = SkylineLdlt::factorize(&a).unwrap();
        let x = factor.solve(&b);
        for (xi, xt) in x.iter().zip(x_true.iter()) {
            assert!((xi - xt).abs() < 1e-10);
        }
    }

    #[test]
    fn test_singularity_detection() {
        let a = poisson_1d_matrix(12);
        // 3D elasticity with only 2 fixed DOFs should trigger singularity guard
        let err = a.check_constraint_sufficiency(3, &[0, 1]).unwrap_err();
        assert!(matches!(err, VoigtError::SingularMatrix(_)));
        // Sufficient constraints on all 3 axes should pass
        a.check_constraint_sufficiency(3, &[0, 1, 2, 3, 4, 5])
            .unwrap();
    }
}
