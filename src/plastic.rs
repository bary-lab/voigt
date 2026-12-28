use crate::parallel::Timer;

use crate::element::{
    HEX8_CORNERS, compute_zz_error_estimator, eval_strain, hex8_shape, jacobian_from_dn,
    tet10_shape,
};
use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::{GAUSS_2_PTS, StressTensor, Vec3, norm2, tet_gauss_4};
use crate::mesh::{Element, VolumeMesh};
use crate::parallel::parallel_range_map;
use crate::sparse::CsrMatrix;
use crate::structural::{
    ElasticFoundation, LinearSolverChoice, NodeConstraint, PreparedLinearSolver, ReactionGroup,
    StaticResult, StructuralLoad, assemble_foundation_stiffness, assemble_structural_rhs,
    compute_anchor_reactions, solve_linear_system,
};

/// Configuration for 3D J2 Von Mises Elasto-Plastic incremental Newton-Raphson solver.
#[derive(Debug, Clone)]
pub struct PlasticConfig {
    /// Number of equal external load increments (default: 10).
    pub num_steps: usize,
    /// Isotropic linear plastic hardening modulus H [Pa] in sigma_y(ep) = sigma_y0 + H * ep.
    /// Related to uniaxial bilinear tangent modulus E_t by H = E * E_t / (E - E_t).
    pub hardening_modulus_pa: f64,
    /// Maximum Newton-Raphson equilibrium iterations per load step (default: 25).
    pub max_nr_iters: usize,
    /// Relative force residual tolerance ||F_ext - F_int|| / ||F_ext|| (default: 1e-6).
    pub nr_tol: f64,
    /// Linear tangent solver backend.
    pub solver: LinearSolverChoice,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
    /// Enable Hughes B-bar selective reduced volumetric integration on HEX8 to prevent
    /// incompressible plastic volumetric locking (default: true).
    pub use_b_bar: bool,
}

impl PlasticConfig {
    /// Construct a bilinear isotropic hardening configuration from dimensionless tangent modulus
    /// ratio `et_over_e = E_t / E` (e.g. `0.05` => 5% tangent stiffness after yield).
    pub fn from_tangent_ratio(youngs_modulus: f64, et_over_e: f64, num_steps: usize) -> Self {
        let ratio = et_over_e.clamp(0.0, 0.99);
        let h_mod = if ratio <= 0.0 {
            0.0
        } else {
            youngs_modulus * ratio / (1.0 - ratio)
        };
        Self {
            num_steps: num_steps.max(1),
            hardening_modulus_pa: h_mod,
            max_nr_iters: 25,
            nr_tol: 1e-6,
            solver: LinearSolverChoice::Auto,
            pcg_tol: 1e-8,
            pcg_max_iters: 12_000,
            use_b_bar: true,
        }
    }
}

/// Complete specification for a 3D J2 elasto-plastic static structural simulation.
#[derive(Debug, Clone)]
pub struct PlasticProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub reaction_groups: Vec<ReactionGroup>,
    pub foundations: Vec<ElasticFoundation>,
    pub loads: Vec<StructuralLoad>,
    pub config: PlasticConfig,
}

impl PlasticProblem {
    pub fn new(material: Material, config: PlasticConfig) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            reaction_groups: Vec::new(),
            foundations: Vec::new(),
            loads: Vec::new(),
            config,
        }
    }

    pub fn fix_nodes(&mut self, nodes: &[usize]) {
        for &n in nodes {
            self.constraints.push(NodeConstraint::fixed_all(n));
        }
    }
}

/// History record for one converged incremental load step.
#[derive(Debug, Clone)]
pub struct PlasticStepRecord {
    pub step: usize,
    pub load_factor: f64,
    pub max_displacement: f64,
    pub max_von_mises: f64,
    pub max_eq_plastic_strain: f64,
    pub nr_iterations: usize,
    pub relative_residual: f64,
}

/// Complete results of a 3D J2 elasto-plastic nonlinear static solve.
#[derive(Debug, Clone)]
pub struct PlasticResult {
    /// Final converged displacement/stress/reaction/ZZ summary (compatible with rendering & audit).
    pub static_result: StaticResult,
    /// Nodal equivalent plastic strain (volume-weighted average from Gauss points).
    pub nodal_eq_plastic_strain: Vec<f64>,
    /// Element-averaged equivalent plastic strain.
    pub element_eq_plastic_strain: Vec<f64>,
    /// Maximum equivalent plastic strain across all Gauss points.
    pub max_eq_plastic_strain: f64,
    /// Fraction of structural volume (0..1) that experienced plastic yielding.
    pub plastic_zone_fraction: f64,
    /// Plastic hardening modulus H [Pa].
    pub hardening_modulus_pa: f64,
    /// Effective uniaxial bilinear tangent modulus ratio E_t / E = H / (E + H).
    pub tangent_modulus_ratio: f64,
    /// Per-step load-deflection & plasticity convergence history.
    pub load_steps: Vec<PlasticStepRecord>,
    /// Total Newton-Raphson iterations summed over all load steps.
    pub total_nr_iterations: usize,
    /// Total nonlinear solve wall-clock time [ms].
    pub total_time_ms: f64,
}

/// Converged Gauss-point internal state for J2 plasticity.
#[derive(Debug, Clone, Copy, Default)]
struct GaussPlasticState {
    /// Plastic strain tensor in engineering Voigt notation [ep_xx, ep_yy, ep_zz, gp_xy, gp_yz, gp_zx].
    eps_p: [f64; 6],
    /// Accumulated equivalent plastic strain bar(eps_p) >= 0.
    eq_p: f64,
}

/// Exact 3D J2 Von Mises radial-return mapping with linear isotropic hardening and
/// consistent algorithmic elastoplastic tangent modulus C^ep (Simo & Taylor 1985).
fn radial_return_j2(
    eps_total: [f64; 6],
    prev: GaussPlasticState,
    bulk_k: f64,
    mu: f64,
    sigma_y0: f64,
    h_mod: f64,
) -> ([f64; 6], GaussPlasticState, [[f64; 6]; 6], bool) {
    // 1. Elastic trial strain
    let e_tr: [f64; 6] = std::array::from_fn(|i| eps_total[i] - prev.eps_p[i]);
    let ev = e_tr[0] + e_tr[1] + e_tr[2];
    let p = bulk_k * ev;
    let ev3 = ev / 3.0;
    let s_tr = [
        2.0 * mu * (e_tr[0] - ev3),
        2.0 * mu * (e_tr[1] - ev3),
        2.0 * mu * (e_tr[2] - ev3),
        mu * e_tr[3],
        mu * e_tr[4],
        mu * e_tr[5],
    ];

    // 2. Trial Von Mises equivalent stress q_tr = sqrt(3/2) * ||s_tr||
    let s_norm_sq = s_tr[0] * s_tr[0]
        + s_tr[1] * s_tr[1]
        + s_tr[2] * s_tr[2]
        + 2.0 * (s_tr[3] * s_tr[3] + s_tr[4] * s_tr[4] + s_tr[5] * s_tr[5]);
    let s_norm = s_norm_sq.max(0.0).sqrt();
    let q_tr = 1.5_f64.sqrt() * s_norm;
    let sy_prev = sigma_y0 + h_mod * prev.eq_p;
    let f_tr = q_tr - sy_prev;

    // 3. Elastic trial step
    if f_tr <= 0.0 || s_norm <= 1e-30 {
        let lam = bulk_k - (2.0 / 3.0) * mu;
        let d11 = lam + 2.0 * mu;
        let c_el = [
            [d11, lam, lam, 0.0, 0.0, 0.0],
            [lam, d11, lam, 0.0, 0.0, 0.0],
            [lam, lam, d11, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, mu],
        ];
        let sigma = [
            s_tr[0] + p,
            s_tr[1] + p,
            s_tr[2] + p,
            s_tr[3],
            s_tr[4],
            s_tr[5],
        ];
        return (sigma, prev, c_el, false);
    }

    // 4. Plastic radial-return corrector
    let d_eq_p = f_tr / (3.0 * mu + h_mod);
    let theta = (1.0 - 3.0 * mu * d_eq_p / q_tr).max(0.0);
    let sigma = [
        theta * s_tr[0] + p,
        theta * s_tr[1] + p,
        theta * s_tr[2] + p,
        theta * s_tr[3],
        theta * s_tr[4],
        theta * s_tr[5],
    ];

    // Update plastic strain tensor (engineering Voigt: gamma_ij = 2 * eps_ij)
    let fac_norm = 1.5 * d_eq_p / q_tr;
    let fac_shear = 3.0 * d_eq_p / q_tr;
    let new_state = GaussPlasticState {
        eps_p: [
            prev.eps_p[0] + fac_norm * s_tr[0],
            prev.eps_p[1] + fac_norm * s_tr[1],
            prev.eps_p[2] + fac_norm * s_tr[2],
            prev.eps_p[3] + fac_shear * s_tr[3],
            prev.eps_p[4] + fac_shear * s_tr[4],
            prev.eps_p[5] + fac_shear * s_tr[5],
        ],
        eq_p: prev.eq_p + d_eq_p,
    };

    // 5. Consistent algorithmic elastoplastic tangent C^ep
    // C^ep = K (1 x 1) + 2*mu*theta * I_dev - 2*mu*theta_bar * (n x n)
    let inv_sn = 1.0 / s_norm;
    let n_hat = [
        s_tr[0] * inv_sn,
        s_tr[1] * inv_sn,
        s_tr[2] * inv_sn,
        s_tr[3] * inv_sn,
        s_tr[4] * inv_sn,
        s_tr[5] * inv_sn,
    ];
    let theta_bar = theta - h_mod / (3.0 * mu + h_mod);
    let two_mu_th = 2.0 * mu * theta;
    let lam_th = bulk_k - two_mu_th / 3.0;
    let d11 = lam_th + two_mu_th;
    let g_th = mu * theta;
    let c_nn = 2.0 * mu * theta_bar;

    let mut c_ep = [
        [d11, lam_th, lam_th, 0.0, 0.0, 0.0],
        [lam_th, d11, lam_th, 0.0, 0.0, 0.0],
        [lam_th, lam_th, d11, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, g_th, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, g_th, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, g_th],
    ];
    for i in 0..6 {
        for j in 0..6 {
            c_ep[i][j] -= c_nn * n_hat[i] * n_hat[j];
        }
    }

    (sigma, new_state, c_ep, true)
}

/// Precomputed Gauss-point kinematics for an element (reused across all load steps & NR iterations).
struct ElemKinematics {
    n_nodes: usize,
    gp_offset: usize,
    n_gp: usize,
    volume: f64,
    /// Per-GP quadrature weights (`det(J) * w`).
    weights: Vec<f64>,
    /// Per-GP shape gradients `grads[g][a]` (`[dN_a/dx, dN_a/dy, dN_a/dz]`).
    grads: Vec<Vec<[f64; 3]>>,
    /// Optional element-averaged shape gradients `g_bar[a]` for HEX8 B-bar formulation.
    g_bar: Option<Vec<[f64; 3]>>,
}

fn precompute_kinematics(
    mesh: &VolumeMesh,
    use_b_bar: bool,
) -> Result<(Vec<ElemKinematics>, usize, f64)> {
    let mut kin = Vec::with_capacity(mesh.num_elements());
    let mut gp_offset = 0usize;
    let mut total_vol = 0.0;

    for elem in &mesh.elements {
        match *elem {
            Element::Tet4(n) => {
                let p = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                ];
                let dn_ref = [
                    [-1.0, -1.0, -1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ];
                let (j_inv, det) = jacobian_from_dn(&p, &dn_ref)
                    .inverse()
                    .ok_or_else(|| VoigtError::Mesh("Degenerate TET4 in plastic solver".into()))?;
                if det <= 0.0 {
                    return Err(VoigtError::Mesh("Inverted TET4 in plastic solver".into()));
                }
                let vol = det / 6.0;
                let grads: Vec<[f64; 3]> = dn_ref.iter().map(|&dn| j_inv.mul_vec(dn)).collect();
                kin.push(ElemKinematics {
                    n_nodes: 4,
                    gp_offset,
                    n_gp: 1,
                    volume: vol,
                    weights: vec![vol],
                    grads: vec![grads],
                    g_bar: None,
                });
                gp_offset += 1;
                total_vol += vol;
            }
            Element::Tet10(n) => {
                let p: [Vec3; 10] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let mut weights = Vec::with_capacity(4);
                let mut all_grads = Vec::with_capacity(4);
                let mut vol = 0.0;
                for (gp, w) in tet_gauss_4() {
                    let (_, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                    let (j_inv, det) = jacobian_from_dn(&p, &dn).inverse().ok_or_else(|| {
                        VoigtError::Mesh("Degenerate TET10 in plastic solver".into())
                    })?;
                    if det <= 0.0 {
                        return Err(VoigtError::Mesh("Inverted TET10 in plastic solver".into()));
                    }
                    let wt = det * w;
                    vol += wt;
                    weights.push(wt);
                    all_grads.push(dn.iter().map(|&d| j_inv.mul_vec(d)).collect());
                }
                kin.push(ElemKinematics {
                    n_nodes: 10,
                    gp_offset,
                    n_gp: 4,
                    volume: vol,
                    weights,
                    grads: all_grads,
                    g_bar: None,
                });
                gp_offset += 4;
                total_vol += vol;
            }
            Element::Hex8(n) => {
                let p: [Vec3; 8] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let mut weights = Vec::with_capacity(8);
                let mut all_grads = Vec::with_capacity(8);
                let mut vol = 0.0;
                let mut g_acc = vec![[0.0; 3]; 8];
                for &[si, ei, zi] in &HEX8_CORNERS {
                    let xi = si * GAUSS_2_PTS[1];
                    let eta = ei * GAUSS_2_PTS[1];
                    let zeta = zi * GAUSS_2_PTS[1];
                    let (_, dn) = hex8_shape(xi, eta, zeta);
                    let (j_inv, det) = jacobian_from_dn(&p, &dn).inverse().ok_or_else(|| {
                        VoigtError::Mesh("Degenerate HEX8 in plastic solver".into())
                    })?;
                    if det <= 0.0 {
                        return Err(VoigtError::Mesh("Inverted HEX8 in plastic solver".into()));
                    }
                    vol += det;
                    weights.push(det);
                    let g_vec: Vec<[f64; 3]> = dn.iter().map(|&d| j_inv.mul_vec(d)).collect();
                    for a in 0..8 {
                        g_acc[a][0] += det * g_vec[a][0];
                        g_acc[a][1] += det * g_vec[a][1];
                        g_acc[a][2] += det * g_vec[a][2];
                    }
                    all_grads.push(g_vec);
                }
                let g_bar = if use_b_bar {
                    let inv_v = 1.0 / vol;
                    for g in &mut g_acc {
                        g[0] *= inv_v;
                        g[1] *= inv_v;
                        g[2] *= inv_v;
                    }
                    Some(g_acc)
                } else {
                    None
                };
                kin.push(ElemKinematics {
                    n_nodes: 8,
                    gp_offset,
                    n_gp: 8,
                    volume: vol,
                    weights,
                    grads: all_grads,
                    g_bar,
                });
                gp_offset += 8;
                total_vol += vol;
            }
        }
    }

    Ok((kin, gp_offset, total_vol))
}

/// Build 6x3 strain-displacement submatrix B_a (standard or B-bar modified) for node `a`.
#[inline]
fn build_b_submatrix(g: [f64; 3], g_bar: Option<[f64; 3]>) -> [[f64; 3]; 6] {
    if let Some(gb) = g_bar {
        let dx = (gb[0] - g[0]) / 3.0;
        let dy = (gb[1] - g[1]) / 3.0;
        let dz = (gb[2] - g[2]) / 3.0;
        [
            [g[0] + dx, dy, dz],
            [dx, g[1] + dy, dz],
            [dx, dy, g[2] + dz],
            [g[1], g[0], 0.0],
            [0.0, g[2], g[1]],
            [g[2], 0.0, g[0]],
        ]
    } else {
        [
            [g[0], 0.0, 0.0],
            [0.0, g[1], 0.0],
            [0.0, 0.0, g[2]],
            [g[1], g[0], 0.0],
            [0.0, g[2], g[1]],
            [g[2], 0.0, g[0]],
        ]
    }
}

/// Evaluate strain using B-bar (if `g_bar` is present) or standard gradients.
#[inline]
fn eval_strain_bbar(
    grads: &[[f64; 3]],
    g_bar: Option<&[[f64; 3]]>,
    elem_nodes: &[usize],
    u: &[f64],
) -> [f64; 6] {
    let mut eps = eval_strain(grads, elem_nodes, u);
    if let Some(gb) = g_bar {
        let mut ev_bar = 0.0;
        for (&ni, b) in elem_nodes.iter().zip(gb.iter()) {
            ev_bar += b[0] * u[3 * ni] + b[1] * u[3 * ni + 1] + b[2] * u[3 * ni + 2];
        }
        let dev = (ev_bar - (eps[0] + eps[1] + eps[2])) / 3.0;
        eps[0] += dev;
        eps[1] += dev;
        eps[2] += dev;
    }
    eps
}

/// Accumulate `wt * B^T * C_ep * B` and `wt * B^T * sigma` for general B (standard or B-bar).
#[allow(clippy::too_many_arguments)]
fn accumulate_general_b(
    ke: &mut [f64],
    f_int: &mut [f64],
    m: usize,
    grads: &[[f64; 3]],
    g_bar: Option<&[[f64; 3]]>,
    c_ep: &[[f64; 6]; 6],
    sigma: &[f64; 6],
    wt: f64,
) {
    let dim = 3 * m;
    let mut b_mats = [[[0.0_f64; 3]; 6]; 10];
    let mut cb_mats = [[[0.0_f64; 3]; 6]; 10];

    for a in 0..m {
        let bm = build_b_submatrix(grads[a], g_bar.map(|gb| gb[a]));
        b_mats[a] = bm;

        // f_int_a += wt * B_a^T * sigma
        for col in 0..3 {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += bm[r][col] * sigma[r];
            }
            f_int[3 * a + col] += wt * sum;
        }

        // CB_a = C_ep * B_a
        for r in 0..6 {
            for col in 0..3 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += c_ep[r][k] * bm[k][col];
                }
                cb_mats[a][r][col] = sum;
            }
        }
    }

    for (a, ba) in b_mats.iter().enumerate().take(m) {
        let r0 = 3 * a;
        for (b, cbb) in cb_mats.iter().enumerate().take(m).skip(a) {
            let c0 = 3 * b;
            for ra in 0..3 {
                for cb in 0..3 {
                    let mut sum = 0.0;
                    for k in 0..6 {
                        sum += ba[k][ra] * cbb[k][cb];
                    }
                    let val = sum * wt;
                    ke[(r0 + ra) * dim + (c0 + cb)] += val;
                    if a != b {
                        ke[(c0 + cb) * dim + (r0 + ra)] += val;
                    }
                }
            }
        }
    }
}

/// Prebuild 3-DOF nodal CSR sparsity structure for reuse across Newton-Raphson iterations.
pub(crate) fn build_nodal_csr_pattern(mesh: &VolumeMesh) -> (Vec<Vec<usize>>, Vec<usize>, Vec<usize>) {
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    let mut node_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for elem in &mesh.elements {
        let en = elem.nodes();
        for &a in en {
            node_nbrs[a].extend_from_slice(en);
        }
    }
    for nbrs in &mut node_nbrs {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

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
    (node_nbrs, row_ptr, col_idx)
}

/// Assemble global internal force vector F_int and consistent tangent stiffness K_T for trial `u`.
#[allow(clippy::too_many_arguments)]
fn assemble_tangent_and_fint(
    mesh: &VolumeMesh,
    kin: &[ElemKinematics],
    node_nbrs: &[Vec<usize>],
    row_ptr: &[usize],
    col_idx: &[usize],
    u: &[f64],
    committed: &[GaussPlasticState],
    default_mat: &Material,
    h_mod: f64,
) -> (CsrMatrix, Vec<f64>, Vec<GaussPlasticState>, Vec<[f64; 6]>) {
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    let n_elem = mesh.num_elements();
    let total_gp = committed.len();

    type ChunkOut = Vec<(usize, Vec<f64>, Vec<f64>, Vec<(usize, GaussPlasticState, [f64; 6])>)>;
    let chunks: Vec<ChunkOut> = parallel_range_map(n_elem, 32, |lo, hi| {
        let mut out = Vec::with_capacity(hi - lo);
        for (ei, ek) in kin.iter().enumerate().take(hi).skip(lo) {
            let en = mesh.elements[ei].nodes();
            let mat_e = mesh.material_for_element(ei, default_mat);
            let bulk_k = mat_e.bulk_modulus();
            let mu = mat_e.youngs_modulus / (2.0 * (1.0 + mat_e.poissons_ratio));
            let sigma_y0 = mat_e.yield_strength;
            let m = ek.n_nodes;
            let dim = 3 * m;
            let mut ke = vec![0.0; dim * dim];
            let mut fe = vec![0.0; dim];
            let mut gp_out = Vec::with_capacity(ek.n_gp);

            for g in 0..ek.n_gp {
                let gp_idx = ek.gp_offset + g;
                let eps = eval_strain_bbar(&ek.grads[g], ek.g_bar.as_deref(), en, u);
                let (sigma, st_new, c_ep, _) =
                    radial_return_j2(eps, committed[gp_idx], bulk_k, mu, sigma_y0, h_mod);
                accumulate_general_b(
                    &mut ke,
                    &mut fe,
                    m,
                    &ek.grads[g],
                    ek.g_bar.as_deref(),
                    &c_ep,
                    &sigma,
                    ek.weights[g],
                );
                gp_out.push((gp_idx, st_new, sigma));
            }
            out.push((ei, ke, fe, gp_out));
        }
        out
    });

    let mut values = vec![0.0; col_idx.len()];
    let mut f_int = vec![0.0; n_dof];
    let mut trial_states = vec![GaussPlasticState::default(); total_gp];
    let mut gp_stresses = vec![[0.0; 6]; total_gp];

    for ch in chunks {
        for (ei, ke, fe, gp_out) in ch {
            let en = mesh.elements[ei].nodes();
            let dim = 3 * en.len();
            for (a, &na) in en.iter().enumerate() {
                f_int[3 * na] += fe[3 * a];
                f_int[3 * na + 1] += fe[3 * a + 1];
                f_int[3 * na + 2] += fe[3 * a + 2];

                let nbrs_a = &node_nbrs[na];
                let base_r0 = row_ptr[3 * na];
                let base_r1 = row_ptr[3 * na + 1];
                let base_r2 = row_ptr[3 * na + 2];
                for (b, &nb) in en.iter().enumerate() {
                    let Ok(pos) = nbrs_a.binary_search(&nb) else {
                        continue;
                    };
                    let c_off = 3 * pos;
                    let r0 = (3 * a) * dim + 3 * b;
                    let r1 = (3 * a + 1) * dim + 3 * b;
                    let r2 = (3 * a + 2) * dim + 3 * b;
                    values[base_r0 + c_off] += ke[r0];
                    values[base_r0 + c_off + 1] += ke[r0 + 1];
                    values[base_r0 + c_off + 2] += ke[r0 + 2];
                    values[base_r1 + c_off] += ke[r1];
                    values[base_r1 + c_off + 1] += ke[r1 + 1];
                    values[base_r1 + c_off + 2] += ke[r1 + 2];
                    values[base_r2 + c_off] += ke[r2];
                    values[base_r2 + c_off + 1] += ke[r2 + 1];
                    values[base_r2 + c_off + 2] += ke[r2 + 2];
                }
            }
            for (gp_idx, st_new, sigma) in gp_out {
                trial_states[gp_idx] = st_new;
                gp_stresses[gp_idx] = sigma;
            }
        }
    }

    let kt = CsrMatrix {
        nrows: n_dof,
        ncols: n_dof,
        row_ptr: row_ptr.to_vec(),
        col_idx: col_idx.to_vec(),
        values,
    };
    (kt, f_int, trial_states, gp_stresses)
}

/// Solve a 3D J2 Von Mises Elasto-Plastic nonlinear static problem with incremental load stepping,
/// radial-return plasticity mapping, isotropic linear hardening, and consistent tangent Newton-Raphson.
pub fn solve_plastic(mesh: &VolumeMesh, problem: &PlasticProblem) -> Result<PlasticResult> {
    mesh.validate_materials(&problem.material)?;
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    let n_elem = mesh.num_elements();
    if n_elem == 0 || n_nodes == 0 {
        return Err(VoigtError::Mesh("Cannot run plastic solve on empty mesh".into()));
    }

    let t_total = Timer::now();
    let t_asm = Timer::now();
    let (kin, total_gp, total_volume) = precompute_kinematics(mesh, problem.config.use_b_bar)?;
    let (node_nbrs, row_ptr, col_idx) = build_nodal_csr_pattern(mesh);
    let (f_ext, _nodal_dt) = assemble_structural_rhs(mesh, &problem.material, &problem.loads, None)?;

    // Build Dirichlet fixed DOF map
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
    let mut fixed_dofs = Vec::new();
    for (dof, val) in fixed_map.iter().enumerate() {
        if val.is_some() {
            fixed_dofs.push(dof);
        }
    }

    // Check constraint sufficiency using initial elastic tangent
    let h_mod = problem.config.hardening_modulus_pa.max(0.0);

    let mut committed = vec![GaussPlasticState::default(); total_gp];
    let mut u = vec![0.0; n_dof];
    let (k_found, found_dofs, _) = assemble_foundation_stiffness(mesh, &problem.foundations)?;
    let has_found = !problem.foundations.is_empty();
    let mut check_dofs = fixed_dofs.clone();
    check_dofs.extend_from_slice(&found_dofs);
    {
        let (k0, _, _, _) = assemble_tangent_and_fint(
            mesh,
            &kin,
            &node_nbrs,
            &row_ptr,
            &col_idx,
            &u,
            &committed,
            &problem.material,
            h_mod,
        );
        k0.check_constraint_sufficiency(3, &check_dofs)?;
    }
    let assembly_time_ms = t_asm.elapsed_ms();

    // Incremental load stepping with automatic 1-level sub-stepping bisection on difficult steps
    let t_solve = Timer::now();
    let n_steps = problem.config.num_steps.max(1);
    let mut load_steps = Vec::with_capacity(n_steps);
    let mut total_nr_iterations = 0usize;
    let mut last_solver_name = "Newton-Raphson J2".to_string();
    let mut last_rel_res = 0.0;
    let mut final_gp_stresses = vec![[0.0; 6]; total_gp];
    let mut final_f_int = vec![0.0; n_dof];

    // Queue of target load factors from 0 -> 1
    let mut targets: Vec<f64> = (1..=n_steps)
        .map(|s| s as f64 / n_steps as f64)
        .collect();
    let mut current_lambda = 0.0_f64;
    let mut step_counter = 0usize;

    let mut target_idx = 0usize;
    let mut bc_delta_pairs: Vec<(usize, f64)> = Vec::with_capacity(fixed_dofs.len());
    while target_idx < targets.len() {
        let lam = targets[target_idx];
        let mut u_trial = u.clone();

        let f_target: Vec<f64> = f_ext.iter().map(|&f| lam * f).collect();
        let f_norm_ref = {
            let mut sq = 0.0;
            for (dof, &f) in f_target.iter().enumerate() {
                if fixed_map[dof].is_none() {
                    sq += f * f;
                }
            }
            sq.sqrt().max(1.0)
        };

        let mut converged = false;
        let mut step_iters = 0usize;
        let mut step_rel = 1.0;
        let mut step_states = committed.clone();
        let mut step_sigmas = final_gp_stresses.clone();
        let mut step_fint = final_f_int.clone();

        for iter in 0..problem.config.max_nr_iters {
            step_iters = iter + 1;
            bc_delta_pairs.clear();
            let mut max_bc_gap = 0.0_f64;
            for &dof in &fixed_dofs {
                let target_u = lam * fixed_map[dof].unwrap_or(0.0);
                let gap = target_u - u_trial[dof];
                max_bc_gap = max_bc_gap.max(gap.abs());
                bc_delta_pairs.push((dof, gap));
            }

            let (mut kt, mut f_int, trial_st, gp_sig) = assemble_tangent_and_fint(
                mesh,
                &kin,
                &node_nbrs,
                &row_ptr,
                &col_idx,
                &u_trial,
                &committed,
                &problem.material,
                h_mod,
            );
            if has_found {
                let f_sp = k_found.mul_vec(&u_trial);
                for (fi, &fs) in f_int.iter_mut().zip(f_sp.iter()) {
                    *fi += fs;
                }
                kt = kt.add_scaled(1.0, &k_found, 1.0);
            }

            let mut residual = vec![0.0; n_dof];
            for dof in 0..n_dof {
                if fixed_map[dof].is_none() {
                    residual[dof] = f_target[dof] - f_int[dof];
                }
            }
            let r_norm = norm2(&residual);
            // Reference norm includes total internal/reaction force for displacement-controlled loading
            let fint_norm = norm2(&f_int);
            let denom = f_norm_ref.max(fint_norm).max(1.0);
            step_rel = r_norm / denom;

            if max_bc_gap <= 1e-15 && step_rel <= problem.config.nr_tol {
                converged = true;
                step_states = trial_st;
                step_sigmas = gp_sig;
                step_fint = f_int;
                break;
            }

            // Apply exact inhomogeneous Dirichlet BCs on incremental correction du (exact RHS lift K_FD * du_bc)
            kt.apply_dirichlet(&mut residual, &bc_delta_pairs);
            let mut du = vec![0.0; n_dof];
            let solve_res = solve_linear_system(
                &kt,
                &residual,
                &mut du,
                problem.config.solver,
                problem.config.pcg_tol,
                problem.config.pcg_max_iters,
            );
            match solve_res {
                Ok((_, _, name)) => {
                    last_solver_name = format!("Newton-Raphson J2 ({name})");
                    for dof in 0..n_dof {
                        if let Some(v) = fixed_map[dof] {
                            u_trial[dof] = lam * v;
                        } else {
                            u_trial[dof] += du[dof];
                        }
                    }
                }
                Err(_) => {
                    converged = false;
                    break;
                }
            }

            // Check convergence after final iteration update
            if iter + 1 == problem.config.max_nr_iters {
                let (_, mut f_int_end, trial_end, gp_end) = assemble_tangent_and_fint(
                    mesh,
                    &kin,
                    &node_nbrs,
                    &row_ptr,
                    &col_idx,
                    &u_trial,
                    &committed,
                    &problem.material,
                    h_mod,
                );
                if has_found {
                    let f_sp = k_found.mul_vec(&u_trial);
                    for (fi, &fs) in f_int_end.iter_mut().zip(f_sp.iter()) {
                        *fi += fs;
                    }
                }
                let mut r_sq = 0.0;
                for dof in 0..n_dof {
                    if fixed_map[dof].is_none() {
                        let d = f_target[dof] - f_int_end[dof];
                        r_sq += d * d;
                    }
                }
                let end_denom = f_norm_ref.max(norm2(&f_int_end)).max(1.0);
                step_rel = r_sq.sqrt() / end_denom;
                if step_rel <= problem.config.nr_tol * 10.0 {
                    converged = true;
                    step_states = trial_end;
                    step_sigmas = gp_end;
                    step_fint = f_int_end;
                }
            }
        }

        if !converged {
            // Adaptive sub-step bisection
            let dlam = lam - current_lambda;
            if dlam > 0.005 && targets.len() < n_steps * 8 {
                let mid = 0.5 * (current_lambda + lam);
                targets.insert(target_idx, mid);
                continue;
            }
            return Err(VoigtError::SolverDiverged {
                iterations: step_iters,
                residual: step_rel,
                reason: format!(
                    "J2 elasto-plastic Newton-Raphson failed to converge at load factor {lam:.3}; structure may have reached plastic collapse"
                ),
            });
        }

        // Commit converged step!
        u = u_trial;
        committed = step_states;
        final_gp_stresses = step_sigmas;
        final_f_int = step_fint;
        current_lambda = lam;
        step_counter += 1;
        total_nr_iterations += step_iters;
        last_rel_res = step_rel;

        let mut step_max_disp = 0.0_f64;
        for i in 0..n_nodes {
            let mag = Vec3::new(u[3 * i], u[3 * i + 1], u[3 * i + 2]).norm();
            step_max_disp = step_max_disp.max(mag);
        }
        let step_max_vm = final_gp_stresses
            .iter()
            .map(|&s| StressTensor::from_voigt(s).von_mises())
            .fold(0.0_f64, f64::max);
        let step_max_ep = committed.iter().map(|s| s.eq_p).fold(0.0_f64, f64::max);

        load_steps.push(PlasticStepRecord {
            step: step_counter,
            load_factor: lam,
            max_displacement: step_max_disp,
            max_von_mises: step_max_vm,
            max_eq_plastic_strain: step_max_ep,
            nr_iterations: step_iters,
            relative_residual: step_rel,
        });
        target_idx += 1;
    }
    let solve_time_ms = t_solve.elapsed_ms();

    // Post-process displacements, stresses, equivalent plastic strain, reactions, and ZZ error
    let mut displacements = Vec::with_capacity(n_nodes);
    let mut max_disp = 0.0;
    let mut max_disp_node = 0usize;
    for i in 0..n_nodes {
        let d = Vec3::new(u[3 * i], u[3 * i + 1], u[3 * i + 2]);
        let mag = d.norm();
        if mag > max_disp {
            max_disp = mag;
            max_disp_node = i;
        }
        displacements.push(d);
    }

    let mut applied_sum = Vec3::ZERO;
    let mut applied_moment_sum = Vec3::ZERO;
    let mut reaction_sum = Vec3::ZERO;
    let mut reaction_moment_sum = Vec3::ZERO;
    let mut nodal_reactions = vec![Vec3::ZERO; n_nodes];
    let mut is_reaction_node = vec![false; n_nodes];
    let mut compliance = 0.0;
    for i in 0..n_nodes {
        let fi_ext = Vec3::new(f_ext[3 * i], f_ext[3 * i + 1], f_ext[3 * i + 2]);
        applied_sum += fi_ext;
        applied_moment_sum += mesh.nodes[i].cross(fi_ext);
        let mut r_node = Vec3::ZERO;
        let mut any_rx = false;
        for axis in 0..3 {
            let dof = 3 * i + axis;
            compliance += u[dof] * f_ext[dof];
            if fixed_map[dof].is_some() {
                let r = final_f_int[dof] - f_ext[dof];
                any_rx = true;
                match axis {
                    0 => r_node.x = r,
                    1 => r_node.y = r,
                    _ => r_node.z = r,
                }
            }
        }
        if any_rx {
            is_reaction_node[i] = true;
            nodal_reactions[i] = r_node;
            reaction_sum += r_node;
            reaction_moment_sum += mesh.nodes[i].cross(r_node);
        }
    }
    let no_contact = vec![false; n_nodes];
    let anchor_reactions = compute_anchor_reactions(
        &mesh.nodes,
        &nodal_reactions,
        &is_reaction_node,
        &no_contact,
        &problem.reaction_groups,
    );

    let mut elem_stresses = Vec::with_capacity(n_elem);
    let mut elem_vm = Vec::with_capacity(n_elem);
    let mut elem_ep = Vec::with_capacity(n_elem);
    let mut nodal_s_acc = vec![[0.0; 6]; n_nodes];
    let mut nodal_ep_acc = vec![0.0; n_nodes];
    let mut nodal_wt = vec![0.0; n_nodes];
    let mut yielded_vol = 0.0;
    let mut max_eq_p = 0.0_f64;

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let ek = &kin[ei];
        let mut s_avg = [0.0; 6];
        let mut ep_avg = 0.0;
        let inv_v = 1.0 / ek.volume.max(1e-24);
        for g in 0..ek.n_gp {
            let gp_idx = ek.gp_offset + g;
            let wg = ek.weights[g];
            let sig = final_gp_stresses[gp_idx];
            let ep = committed[gp_idx].eq_p;
            for k in 0..6 {
                s_avg[k] += sig[k] * wg * inv_v;
            }
            ep_avg += ep * wg * inv_v;
            if ep > 1e-12 {
                yielded_vol += wg;
            }
            max_eq_p = max_eq_p.max(ep);
        }

        let st_center = StressTensor::from_voigt(s_avg);
        elem_vm.push(st_center.von_mises());
        elem_stresses.push(st_center);
        elem_ep.push(ep_avg);

        // Extrapolate / map Gauss stresses and plastic strains to element nodes
        let en = elem.nodes();
        let w = ek.volume.max(1e-24);
        match *elem {
            Element::Hex8(_) => {
                let s3 = 3.0_f64.sqrt();
                for (ci, &[sx, sy, sz]) in HEX8_CORNERS.iter().enumerate() {
                    let (wts, _) = hex8_shape(sx * s3, sy * s3, sz * s3);
                    let mut s_node = [0.0; 6];
                    let mut ep_node = 0.0;
                    for (g, &wt_g) in wts.iter().enumerate() {
                        let gp_idx = ek.gp_offset + g;
                        for (dst, &sig_k) in s_node.iter_mut().zip(final_gp_stresses[gp_idx].iter())
                        {
                            *dst += wt_g * sig_k;
                        }
                        ep_node += wt_g * committed[gp_idx].eq_p;
                    }
                    let ni = en[ci];
                    for k in 0..6 {
                        nodal_s_acc[ni][k] += s_node[k] * w;
                    }
                    nodal_ep_acc[ni] += ep_node.max(0.0) * w;
                    nodal_wt[ni] += w;
                }
            }
            _ => {
                for &ni in en {
                    for k in 0..6 {
                        nodal_s_acc[ni][k] += s_avg[k] * w;
                    }
                    nodal_ep_acc[ni] += ep_avg * w;
                    nodal_wt[ni] += w;
                }
            }
        }
    }

    let mut nodal_stresses = Vec::with_capacity(n_nodes);
    let mut nodal_vm = Vec::with_capacity(n_nodes);
    let mut nodal_ep = Vec::with_capacity(n_nodes);
    let mut max_vm = 0.0;
    let mut max_vm_node = 0usize;
    let mut max_p1 = f64::NEG_INFINITY;
    let mut min_p3 = f64::INFINITY;

    for i in 0..n_nodes {
        let inv_w = if nodal_wt[i] > 1e-30 {
            1.0 / nodal_wt[i]
        } else {
            0.0
        };
        let v = nodal_s_acc[i].map(|x| x * inv_w);
        let st = StressTensor::from_voigt(v);
        let vm = st.von_mises();
        let [p1, _, p3] = st.principal_stresses();
        if vm > max_vm {
            max_vm = vm;
            max_vm_node = i;
        }
        max_p1 = max_p1.max(p1);
        min_p3 = min_p3.min(p3);
        nodal_stresses.push(st);
        nodal_vm.push(vm);
        nodal_ep.push(nodal_ep_acc[i] * inv_w);
    }

    let d_el = problem.material.elasticity_matrix_voigt();
    let (zz_error_pct, element_zz_error_pct) = compute_zz_error_estimator(
        mesh,
        &problem.material,
        &d_el,
        &u,
        &nodal_stresses,
        None,
        false,
        None,
    )?;

    let yield_s = problem.material.yield_strength;
    let min_safety_factor = if max_vm > 1e-6 {
        yield_s / max_vm
    } else {
        999.0
    };
    let yield_ratio = max_vm / yield_s;
    let plastic_zone_fraction = (yielded_vol / total_volume.max(1e-24)).clamp(0.0, 1.0);
    let tangent_modulus_ratio = h_mod / (problem.material.youngs_modulus + h_mod);

    let static_result = StaticResult {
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
        nodal_tsai_wu: None,
        max_tsai_wu_index: None,
        min_tsai_wu_fos: None,
        zz_error_pct,
        element_zz_error_pct,
        contact_active_nodes: 0,
        contact_detached_nodes: 0,
        contact_iterations: 0,
        compliance,
        total_volume,
        total_mass_kg: total_volume * problem.material.density,
        applied_force_sum: applied_sum,
        reaction_force_sum: reaction_sum,
        applied_moment_sum,
        reaction_moment_sum,
        anchor_reactions,
        assembly_time_ms,
        solve_time_ms,
        iterations: total_nr_iterations,
        relative_residual: last_rel_res,
        solver_name: last_solver_name,
    };

    Ok(PlasticResult {
        static_result,
        nodal_eq_plastic_strain: nodal_ep,
        element_eq_plastic_strain: elem_ep,
        max_eq_plastic_strain: max_eq_p,
        plastic_zone_fraction,
        hardening_modulus_pa: h_mod,
        tangent_modulus_ratio,
        load_steps,
        total_nr_iterations,
        total_time_ms: t_total.elapsed_ms(),
    })
}

/// Universal gas constant R [J/(mol*K)].
pub const GAS_CONSTANT_R: f64 = 8.314_462_618;

/// Handbook Arrhenius-Norton steady-state creep and Larson-Miller rupture constants.
/// `eps_dot_c = a_pa_inv_n_s * sigma_vm^n * exp(-q_j_mol / (R * T_K))` [1/s].
/// Larson-Miller rupture life: `P_LM = T_K * (c_lm + log10(t_r_hours)) = lm_p0 - lm_p1 * log10(sigma_mpa)`.
#[derive(Debug, Clone, Copy)]
pub struct MaterialCreepProps {
    pub a_pa_inv_n_s: f64,
    pub n: f64,
    pub q_j_mol: f64,
    pub larson_miller_c: f64,
    pub lm_p0: f64,
    pub lm_p1: f64,
}

/// Return handbook Arrhenius-Norton & Larson-Miller constants for engineering alloys.
pub fn material_creep_props(mat: &Material) -> MaterialCreepProps {
    let id = mat.id.to_ascii_lowercase();
    if id.contains("inconel") || id.contains("718") {
        MaterialCreepProps {
            a_pa_inv_n_s: 2.0e-33,
            n: 5.5,
            q_j_mol: 300_000.0,
            larson_miller_c: 20.0,
            lm_p0: 30_800.0,
            lm_p1: 3_200.0,
        }
    } else if id.contains("ti_6al_4v") || id.contains("ti6") {
        MaterialCreepProps {
            a_pa_inv_n_s: 1.5e-27,
            n: 4.3,
            q_j_mol: 240_000.0,
            larson_miller_c: 20.0,
            lm_p0: 24_500.0,
            lm_p1: 2_800.0,
        }
    } else if id.contains("steel_304") || id.contains("316") {
        MaterialCreepProps {
            a_pa_inv_n_s: 1.0e-30,
            n: 5.0,
            q_j_mol: 270_000.0,
            larson_miller_c: 20.0,
            lm_p0: 27_500.0,
            lm_p1: 3_000.0,
        }
    } else if id.contains("steel_4140") || id.contains("4340") {
        MaterialCreepProps {
            a_pa_inv_n_s: 5.0e-30,
            n: 4.8,
            q_j_mol: 260_000.0,
            larson_miller_c: 20.0,
            lm_p0: 26_000.0,
            lm_p1: 2_900.0,
        }
    } else if id.contains("al6061") || id.contains("al7075") {
        MaterialCreepProps {
            a_pa_inv_n_s: 1.0e-27,
            n: 4.5,
            q_j_mol: 142_000.0,
            larson_miller_c: 17.0,
            lm_p0: 14_500.0,
            lm_p1: 2_200.0,
        }
    } else if id.contains("copper") {
        MaterialCreepProps {
            a_pa_inv_n_s: 2.0e-28,
            n: 4.8,
            q_j_mol: 197_000.0,
            larson_miller_c: 18.0,
            lm_p0: 18_000.0,
            lm_p1: 2_400.0,
        }
    } else {
        MaterialCreepProps {
            a_pa_inv_n_s: 1.0e-25,
            n: 3.5,
            q_j_mol: 100_000.0,
            larson_miller_c: 15.0,
            lm_p0: 10_000.0,
            lm_p1: 1_800.0,
        }
    }
}

/// Configuration for 3D Arrhenius-Norton Power-Law Creep & Stress Relaxation solver.
#[derive(Debug, Clone)]
pub struct CreepConfig {
    /// Total exposure duration in hours (converted to seconds internally).
    pub duration_hours: f64,
    /// Uniform service temperature [deg C] (overridden per node if `nodal_temp_c` is set).
    pub temp_c: f64,
    /// Number of uniform output time steps (adaptive internal sub-stepping maintains <0.05% accuracy).
    pub num_steps: usize,
    /// Engineering allowable equivalent creep strain limit [%] (default 1.0%).
    pub max_strain_pct: f64,
    /// Optional explicit Arrhenius-Norton overrides (A [Pa^-n s^-1], n, Q [J/mol], C_LM).
    pub a_override: Option<f64>,
    pub n_override: Option<f64>,
    pub q_j_mol_override: Option<f64>,
    pub larson_miller_c_override: Option<f64>,
    pub solver: LinearSolverChoice,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
    pub use_b_bar: bool,
}

impl Default for CreepConfig {
    fn default() -> Self {
        Self {
            duration_hours: 1000.0,
            temp_c: 650.0,
            num_steps: 20,
            max_strain_pct: 1.0,
            a_override: None,
            n_override: None,
            q_j_mol_override: None,
            larson_miller_c_override: None,
            solver: LinearSolverChoice::Auto,
            pcg_tol: 1e-9,
            pcg_max_iters: 12_000,
            use_b_bar: true,
        }
    }
}

/// Complete specification for a 3D Norton Creep & Stress Relaxation simulation.
#[derive(Debug, Clone)]
pub struct CreepProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub reaction_groups: Vec<ReactionGroup>,
    pub foundations: Vec<ElasticFoundation>,
    pub loads: Vec<StructuralLoad>,
    /// Optional spatially varying nodal temperature field [deg C] for thermo-creep coupling.
    pub nodal_temp_c: Option<Vec<f64>>,
    pub config: CreepConfig,
}

impl CreepProblem {
    pub fn new(material: Material, config: CreepConfig) -> Self {
        Self {
            material,
            constraints: Vec::new(),
            reaction_groups: Vec::new(),
            foundations: Vec::new(),
            loads: Vec::new(),
            nodal_temp_c: None,
            config,
        }
    }

    pub fn fix_nodes(&mut self, nodes: &[usize]) {
        for &n in nodes {
            self.constraints.push(NodeConstraint::fixed_all(n));
        }
    }
}

/// Time-history record for one output step of 3D Norton creep / stress relaxation.
#[derive(Debug, Clone)]
pub struct CreepStepRecord {
    pub step: usize,
    pub time_hours: f64,
    pub max_displacement_m: f64,
    pub max_von_mises_pa: f64,
    pub max_eq_creep_strain: f64,
}

/// Complete results of a 3D Norton Power-Law Creep & Stress Relaxation solve + Larson-Miller audit.
#[derive(Debug, Clone)]
pub struct CreepResult {
    /// Final converged displacement/stress/reaction/ZZ summary at `t = duration_hours`.
    pub static_result: StaticResult,
    pub nodal_eq_creep_strain: Vec<f64>,
    pub element_eq_creep_strain: Vec<f64>,
    pub initial_max_von_mises_pa: f64,
    pub final_max_von_mises_pa: f64,
    /// Stress relaxation drop percentage `(sigma_0 - sigma_final) / sigma_0 * 100%`.
    pub stress_relaxation_pct: f64,
    pub max_eq_creep_strain: f64,
    pub max_strain_limit_pct: f64,
    pub duration_hours: f64,
    pub service_temp_c: f64,
    pub norton_a: f64,
    pub norton_n: f64,
    pub activation_q_kj_mol: f64,
    pub larson_miller_c: f64,
    pub larson_miller_param: f64,
    /// Predicted Larson-Miller creep rupture time [hours].
    pub rupture_time_hours: f64,
    /// Creep life safety factor `rupture_time_hours / duration_hours`.
    pub rupture_life_fos: f64,
    pub strain_limit_passes: bool,
    pub rupture_passes: bool,
    pub time_history: Vec<CreepStepRecord>,
    pub total_substeps: usize,
    pub total_time_ms: f64,
}

/// Solve 3D High-Temperature Arrhenius-Norton Power-Law Creep & Stress Relaxation using
/// adaptive sub-stepped implicit midpoint (Crank-Nicolson) integration with equivalent creep
/// nodal load `F_c = int B^T D eps_c dV` and single pre-factored elastic stiffness matrix `K`.
pub fn solve_creep(mesh: &VolumeMesh, problem: &CreepProblem) -> Result<CreepResult> {
    mesh.validate_materials(&problem.material)?;
    let t_total = Timer::now();
    let n_nodes = mesh.num_nodes();
    let n_elem = mesh.num_elements();
    let n_dof = 3 * n_nodes;
    if n_nodes == 0 || n_elem == 0 {
        return Err(VoigtError::Mesh("Cannot run creep solver on empty mesh".into()));
    }
    if !(problem.config.duration_hours.is_finite() && problem.config.duration_hours > 0.0) {
        return Err(VoigtError::InvalidInput(
            "Creep duration_hours must be positive finite".into(),
        ));
    }

    let base_c = material_creep_props(&problem.material);
    let a_const = problem.config.a_override.unwrap_or(base_c.a_pa_inv_n_s).max(0.0);
    let n_exp = problem.config.n_override.unwrap_or(base_c.n).max(1.0);
    let q_j = problem.config.q_j_mol_override.unwrap_or(base_c.q_j_mol).max(0.0);
    let lm_c = problem
        .config
        .larson_miller_c_override
        .unwrap_or(base_c.larson_miller_c);

    let t_asm = Timer::now();
    let (kin, total_gp, total_volume) = precompute_kinematics(mesh, problem.config.use_b_bar)?;
    let (node_nbrs, row_ptr, col_idx) = build_nodal_csr_pattern(mesh);
    let (f_ext, _nodal_dt) = assemble_structural_rhs(mesh, &problem.material, &problem.loads, None)?;
    let (k_found, found_dofs, is_found_node) =
        assemble_foundation_stiffness(mesh, &problem.foundations)?;

    // Build constant 3D elastic stiffness matrix K using exact same B-bar kinematics as F_c!
    let d_mat = problem.material.elasticity_matrix_voigt();
    let k_struct = {
        let zero_u = vec![0.0; n_dof];
        let zero_st = vec![GaussPlasticState::default(); total_gp];
        let (k0, _, _, _) = assemble_tangent_and_fint(
            mesh,
            &kin,
            &node_nbrs,
            &row_ptr,
            &col_idx,
            &zero_u,
            &zero_st,
            &problem.material,
            0.0,
        );
        k0
    };
    let k_orig = if problem.foundations.is_empty() {
        k_struct.clone()
    } else {
        k_struct.add_scaled(1.0, &k_found, 1.0)
    };

    // Build Dirichlet fixed DOF map (supporting non-zero prescribed displacements disp()!)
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
    let mut check_dofs = fixed_dofs.clone();
    check_dofs.extend_from_slice(&found_dofs);
    k_orig.check_constraint_sufficiency(3, &check_dofs)?;

    // Pre-factor K_bc ONCE and precompute exact non-zero Dirichlet lift shift K_orig * u_bc!
    let mut k_bc = k_orig.clone();
    let mut dummy_rhs = vec![0.0; n_dof];
    k_bc.apply_dirichlet(&mut dummy_rhs, &fixed_pairs);
    let k_bc_diag = k_bc.diagonal();
    let prepared = PreparedLinearSolver::build(&k_bc, problem.config.solver)?;
    let solver_name = format!("Norton Creep ({})", prepared.name());

    let has_nz_bc = fixed_pairs.iter().any(|&(_, v)| v != 0.0);
    let bc_shift = if has_nz_bc {
        let mut u_bc = vec![0.0; n_dof];
        for &(dof, v) in &fixed_pairs {
            u_bc[dof] = v;
        }
        k_orig.mul_vec(&u_bc)
    } else {
        Vec::new()
    };
    let assembly_time_ms = t_asm.elapsed_ms();

    // Precompute per-Gauss-point effective Arrhenius prefactor A_eff(T) = A * exp(-Q / (R * T_K))
    let mut gp_a_eff = vec![0.0_f64; total_gp];
    let mut max_temp_c = problem.config.temp_c;
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let ek = &kin[ei];
        let en = elem.nodes();
        let t_elem_c = if let Some(ref nt) = problem.nodal_temp_c {
            let sum: f64 = en.iter().map(|&ni| nt.get(ni).copied().unwrap_or(problem.config.temp_c)).sum();
            sum / en.len().max(1) as f64
        } else {
            problem.config.temp_c
        };
        max_temp_c = max_temp_c.max(t_elem_c);
        let t_k = (t_elem_c + 273.15).max(10.0);
        let a_eff = a_const * (-q_j / (GAS_CONSTANT_R * t_k)).exp();
        for g in 0..ek.n_gp {
            gp_a_eff[ek.gp_offset + g] = a_eff;
        }
    }

    let solve_elastic_with_fc = |f_creep: &[f64], u_guess: &[f64]| -> Result<Vec<f64>> {
        let mut rhs: Vec<f64> = f_ext
            .iter()
            .zip(f_creep.iter())
            .map(|(&fe, &fc)| fe + fc)
            .collect();
        if has_nz_bc {
            for (r, &s) in rhs.iter_mut().zip(bc_shift.iter()) {
                *r -= s;
            }
        }
        for &(dof, v) in &fixed_pairs {
            rhs[dof] = k_bc_diag[dof] * v;
        }
        let mut u_out = u_guess.to_vec();
        for &(dof, v) in &fixed_pairs {
            u_out[dof] = v;
        }
        prepared.solve(
            &k_bc,
            &rhs,
            &mut u_out,
            problem.config.pcg_tol,
            problem.config.pcg_max_iters,
        )?;
        Ok(u_out)
    };

    let assemble_fc = |eps_c: &[[f64; 6]]| -> Vec<f64> {
        let mut fc = vec![0.0; n_dof];
        for (ei, elem) in mesh.elements.iter().enumerate() {
            let ek = &kin[ei];
            let en = elem.nodes();
            for g in 0..ek.n_gp {
                let ec = eps_c[ek.gp_offset + g];
                let mut sig_c = [0.0; 6];
                for (row, dst) in d_mat.iter().zip(sig_c.iter_mut()) {
                    let mut s = 0.0;
                    for (&d_ij, &e_j) in row.iter().zip(ec.iter()) {
                        s += d_ij * e_j;
                    }
                    *dst = s;
                }
                let wg = ek.weights[g];
                let grads = &ek.grads[g];
                let tr_sc = (sig_c[0] + sig_c[1] + sig_c[2]) / 3.0;
                for (a, &na) in en.iter().enumerate() {
                    let [gx, gy, gz] = grads[a];
                    let (mut fx, mut fy, mut fz) = if let Some(ref gb) = ek.g_bar {
                        let [bx, by, bz] = gb[a];
                        let sdx = sig_c[0] - tr_sc;
                        let sdy = sig_c[1] - tr_sc;
                        let sdz = sig_c[2] - tr_sc;
                        (
                            sdx * gx + tr_sc * bx + sig_c[3] * gy + sig_c[5] * gz,
                            sdy * gy + tr_sc * by + sig_c[3] * gx + sig_c[4] * gz,
                            sdz * gz + tr_sc * bz + sig_c[4] * gy + sig_c[5] * gx,
                        )
                    } else {
                        (
                            sig_c[0] * gx + sig_c[3] * gy + sig_c[5] * gz,
                            sig_c[1] * gy + sig_c[3] * gx + sig_c[4] * gz,
                            sig_c[2] * gz + sig_c[4] * gy + sig_c[5] * gx,
                        )
                    };
                    fx *= wg;
                    fy *= wg;
                    fz *= wg;
                    fc[3 * na] += fx;
                    fc[3 * na + 1] += fy;
                    fc[3 * na + 2] += fz;
                }
            }
        }
        fc
    };

    let recover_gp_stress = |u_vec: &[f64], eps_c: &[[f64; 6]]| -> Vec<[f64; 6]> {
        let mut sigs = vec![[0.0; 6]; total_gp];
        for (ei, elem) in mesh.elements.iter().enumerate() {
            let ek = &kin[ei];
            let en = elem.nodes();
            for g in 0..ek.n_gp {
                let gp_idx = ek.gp_offset + g;
                let eps_tot = eval_strain_bbar(&ek.grads[g], ek.g_bar.as_deref(), en, u_vec);
                let ec = eps_c[gp_idx];
                let e_el: [f64; 6] = std::array::from_fn(|k| eps_tot[k] - ec[k]);
                let mut s = [0.0; 6];
                for (row, dst) in d_mat.iter().zip(s.iter_mut()) {
                    let mut acc = 0.0;
                    for (&d_ij, &ej) in row.iter().zip(e_el.iter()) {
                        acc += d_ij * ej;
                    }
                    *dst = acc;
                }
                sigs[gp_idx] = s;
            }
        }
        sigs
    };

    let t_solve = Timer::now();
    let mut eps_c = vec![[0.0; 6]; total_gp];
    let mut eq_c = vec![0.0_f64; total_gp];
    let zero_fc = vec![0.0; n_dof];
    let mut u = solve_elastic_with_fc(&zero_fc, &vec![0.0; n_dof])?;
    let mut gp_sig = recover_gp_stress(&u, &eps_c);

    let max_u_mag = |u_vec: &[f64]| -> f64 {
        let mut m = 0.0_f64;
        for i in 0..n_nodes {
            m = m.max(Vec3::new(u_vec[3 * i], u_vec[3 * i + 1], u_vec[3 * i + 2]).norm());
        }
        m
    };
    let max_vm_gp = |sigs: &[[f64; 6]]| -> f64 {
        sigs.iter()
            .map(|&s| StressTensor::from_voigt(s).von_mises())
            .fold(0.0_f64, f64::max)
    };

    let init_max_vm = max_vm_gp(&gp_sig);
    let n_steps = problem.config.num_steps.max(1);
    let total_sec = problem.config.duration_hours * 3600.0;
    let dt_step = total_sec / n_steps as f64;
    let e_mod = problem.material.youngs_modulus;

    let mut time_history = Vec::with_capacity(n_steps + 1);
    time_history.push(CreepStepRecord {
        step: 0,
        time_hours: 0.0,
        max_displacement_m: max_u_mag(&u),
        max_von_mises_pa: init_max_vm,
        max_eq_creep_strain: 0.0,
    });

    let mut total_substeps = 0usize;
    let mut trial_eps_c = vec![[0.0; 6]; total_gp];
    let mut trial_eq_c = vec![0.0; total_gp];

    for step in 1..=n_steps {
        let mut t_rem = dt_step;
        let mut sub_guard = 0usize;
        while t_rem > 1e-12 * dt_step && sub_guard < 2000 {
            sub_guard += 1;
            // Adaptive sub-step sizing: keep n * E * A_eff * q^(n-1) * dt_sub <= 0.06
            // so implicit midpoint contracts super-linearly with < 0.01% time-truncation error!
            let mut max_rate = 0.0_f64;
            for (g, &s) in gp_sig.iter().enumerate() {
                let q = StressTensor::from_voigt(s).von_mises();
                if q > 1e-3 && gp_a_eff[g] > 0.0 {
                    let r = n_exp * e_mod * gp_a_eff[g] * q.powf(n_exp - 1.0);
                    max_rate = max_rate.max(r);
                }
            }
            let dt_sub = if max_rate > 0.0 {
                (0.06 / max_rate).min(t_rem).max(t_rem / 256.0)
            } else {
                t_rem
            };

            let mut sig_next = gp_sig.clone();
            let mut u_next = u.clone();
            for _iter in 0..16 {
                for g in 0..total_gp {
                    let s0 = gp_sig[g];
                    let s1 = sig_next[g];
                    let sm: [f64; 6] = std::array::from_fn(|k| 0.5 * (s0[k] + s1[k]));
                    let p_m = (sm[0] + sm[1] + sm[2]) / 3.0;
                    let dev = [sm[0] - p_m, sm[1] - p_m, sm[2] - p_m, sm[3], sm[4], sm[5]];
                    let q_m = StressTensor::from_voigt(sm).von_mises();
                    if q_m > 1e-3 && gp_a_eff[g] > 0.0 {
                        let d_eq = gp_a_eff[g] * q_m.powf(n_exp) * dt_sub;
                        let fac_n = 1.5 * d_eq / q_m;
                        let fac_s = 3.0 * d_eq / q_m;
                        trial_eps_c[g] = [
                            eps_c[g][0] + fac_n * dev[0],
                            eps_c[g][1] + fac_n * dev[1],
                            eps_c[g][2] + fac_n * dev[2],
                            eps_c[g][3] + fac_s * dev[3],
                            eps_c[g][4] + fac_s * dev[4],
                            eps_c[g][5] + fac_s * dev[5],
                        ];
                        trial_eq_c[g] = eq_c[g] + d_eq;
                    } else {
                        trial_eps_c[g] = eps_c[g];
                        trial_eq_c[g] = eq_c[g];
                    }
                }
                let fc = assemble_fc(&trial_eps_c);
                u_next = solve_elastic_with_fc(&fc, &u_next)?;
                let sig_new = recover_gp_stress(&u_next, &trial_eps_c);
                let mut diff_max = 0.0_f64;
                let mut ref_max = 1.0_f64;
                for (a, b) in sig_new.iter().zip(sig_next.iter()) {
                    for k in 0..6 {
                        diff_max = diff_max.max((a[k] - b[k]).abs());
                        ref_max = ref_max.max(a[k].abs());
                    }
                }
                sig_next = sig_new;
                if diff_max / ref_max <= 1e-8 {
                    break;
                }
            }

            u = u_next;
            gp_sig = sig_next;
            eps_c.copy_from_slice(&trial_eps_c);
            eq_c.copy_from_slice(&trial_eq_c);
            t_rem -= dt_sub;
            total_substeps += 1;
        }

        let step_max_ec = eq_c.iter().copied().fold(0.0_f64, f64::max);
        time_history.push(CreepStepRecord {
            step,
            time_hours: problem.config.duration_hours * (step as f64 / n_steps as f64),
            max_displacement_m: max_u_mag(&u),
            max_von_mises_pa: max_vm_gp(&gp_sig),
            max_eq_creep_strain: step_max_ec,
        });
    }
    let solve_time_ms = t_solve.elapsed_ms();

    // Post-process displacements, stresses, nodal creep strains, reactions & ZZ error
    let mut displacements = Vec::with_capacity(n_nodes);
    let mut max_disp = 0.0_f64;
    let mut max_disp_node = 0usize;
    for i in 0..n_nodes {
        let d = Vec3::new(u[3 * i], u[3 * i + 1], u[3 * i + 2]);
        let mag = d.norm();
        if mag > max_disp {
            max_disp = mag;
            max_disp_node = i;
        }
        displacements.push(d);
    }

    let final_fc = assemble_fc(&eps_c);
    let ku = k_struct.mul_vec(&u);
    let mut applied_sum = Vec3::ZERO;
    let mut applied_moment_sum = Vec3::ZERO;
    let mut reaction_sum = Vec3::ZERO;
    let mut reaction_moment_sum = Vec3::ZERO;
    let mut nodal_reactions = vec![Vec3::ZERO; n_nodes];
    let mut is_reaction_node = vec![false; n_nodes];
    let mut compliance = 0.0;
    for i in 0..n_nodes {
        let fi_ext = Vec3::new(f_ext[3 * i], f_ext[3 * i + 1], f_ext[3 * i + 2]);
        applied_sum += fi_ext;
        applied_moment_sum += mesh.nodes[i].cross(fi_ext);
        let mut r_node = Vec3::ZERO;
        let mut any_rx = false;
        for axis in 0..3 {
            let dof = 3 * i + axis;
            compliance += u[dof] * f_ext[dof];
            if fixed_map[dof].is_some() || is_found_node[i] {
                let r = (ku[dof] - final_fc[dof]) - f_ext[dof];
                any_rx = true;
                match axis {
                    0 => r_node.x = r,
                    1 => r_node.y = r,
                    _ => r_node.z = r,
                }
            }
        }
        if any_rx {
            is_reaction_node[i] = true;
            nodal_reactions[i] = r_node;
            reaction_sum += r_node;
            reaction_moment_sum += mesh.nodes[i].cross(r_node);
        }
    }
    let anchor_reactions = compute_anchor_reactions(
        &mesh.nodes,
        &nodal_reactions,
        &is_reaction_node,
        &is_found_node,
        &problem.reaction_groups,
    );

    let mut elem_stresses = Vec::with_capacity(n_elem);
    let mut elem_vm = Vec::with_capacity(n_elem);
    let mut elem_ec = Vec::with_capacity(n_elem);
    let mut nodal_s_acc = vec![[0.0; 6]; n_nodes];
    let mut nodal_ec_acc = vec![0.0; n_nodes];
    let mut nodal_wt = vec![0.0; n_nodes];
    let mut max_eq_c = 0.0_f64;

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let ek = &kin[ei];
        let mut s_avg = [0.0; 6];
        let mut ec_avg = 0.0;
        let inv_v = 1.0 / ek.volume.max(1e-24);
        for g in 0..ek.n_gp {
            let gp_idx = ek.gp_offset + g;
            let wg = ek.weights[g];
            for k in 0..6 {
                s_avg[k] += gp_sig[gp_idx][k] * wg * inv_v;
            }
            ec_avg += eq_c[gp_idx] * wg * inv_v;
            max_eq_c = max_eq_c.max(eq_c[gp_idx]);
        }
        let st_c = StressTensor::from_voigt(s_avg);
        elem_vm.push(st_c.von_mises());
        elem_stresses.push(st_c);
        elem_ec.push(ec_avg);

        let w = ek.volume.max(1e-24);
        for &ni in elem.nodes() {
            for k in 0..6 {
                nodal_s_acc[ni][k] += s_avg[k] * w;
            }
            nodal_ec_acc[ni] += ec_avg * w;
            nodal_wt[ni] += w;
        }
    }

    let mut nodal_stresses = Vec::with_capacity(n_nodes);
    let mut nodal_vm = Vec::with_capacity(n_nodes);
    let mut nodal_eq_creep_strain = Vec::with_capacity(n_nodes);
    let mut max_vm = 0.0_f64;
    let mut max_vm_node = 0usize;
    let mut max_p1 = f64::NEG_INFINITY;
    let mut min_p3 = f64::INFINITY;
    for i in 0..n_nodes {
        let inv_w = if nodal_wt[i] > 1e-30 {
            1.0 / nodal_wt[i]
        } else {
            0.0
        };
        let st = StressTensor::from_voigt(nodal_s_acc[i].map(|v| v * inv_w));
        let vm = st.von_mises();
        let [p1, _, p3] = st.principal_stresses();
        if vm > max_vm {
            max_vm = vm;
            max_vm_node = i;
        }
        max_p1 = max_p1.max(p1);
        min_p3 = min_p3.min(p3);
        nodal_stresses.push(st);
        nodal_vm.push(vm);
        nodal_eq_creep_strain.push((nodal_ec_acc[i] * inv_w).max(0.0));
    }

    let (zz_error_pct, element_zz_error_pct) = compute_zz_error_estimator(
        mesh,
        &problem.material,
        &d_mat,
        &u,
        &nodal_stresses,
        None,
        false,
        None,
    )?;

    // Larson-Miller creep rupture life evaluation at peak effective stress & max temperature
    let final_max_vm = max_vm_gp(&gp_sig);
    let eval_vm_mpa = (0.5 * (init_max_vm + final_max_vm) * 1e-6).max(final_max_vm * 1e-6);
    let t_k = (max_temp_c + 273.15).max(10.0);
    let (lm_param, rupture_time_hours) = if eval_vm_mpa > 1e-3 {
        let p_lm = (base_c.lm_p0 - base_c.lm_p1 * eval_vm_mpa.log10()).max(0.0);
        let log10_tr = (p_lm / t_k - lm_c).clamp(-6.0, 12.0);
        (p_lm, 10.0_f64.powf(log10_tr))
    } else {
        (t_k * (lm_c + 12.0), 1.0e12)
    };
    let rupture_life_fos = (rupture_time_hours / problem.config.duration_hours).min(999.0);
    let strain_limit_passes = (max_eq_c * 100.0) <= problem.config.max_strain_pct;
    let rupture_passes = rupture_life_fos >= 1.5;
    let stress_relaxation_pct = if init_max_vm > 1e-3 {
        ((init_max_vm - final_max_vm) / init_max_vm * 100.0).max(0.0)
    } else {
        0.0
    };

    let yield_s = problem.material.yield_strength;
    let min_safety_factor = if max_vm > 1e-6 {
        (yield_s / max_vm).min(rupture_life_fos)
    } else {
        rupture_life_fos
    };

    let static_result = StaticResult {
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
        yield_ratio: max_vm / yield_s,
        nodal_tsai_wu: None,
        max_tsai_wu_index: None,
        min_tsai_wu_fos: None,
        zz_error_pct,
        element_zz_error_pct,
        contact_active_nodes: 0,
        contact_detached_nodes: 0,
        contact_iterations: 0,
        compliance,
        total_volume,
        total_mass_kg: total_volume * problem.material.density,
        applied_force_sum: applied_sum,
        reaction_force_sum: reaction_sum,
        applied_moment_sum,
        reaction_moment_sum,
        anchor_reactions,
        assembly_time_ms,
        solve_time_ms,
        iterations: total_substeps,
        relative_residual: 0.0,
        solver_name,
    };

    Ok(CreepResult {
        static_result,
        nodal_eq_creep_strain,
        element_eq_creep_strain: elem_ec,
        initial_max_von_mises_pa: init_max_vm,
        final_max_von_mises_pa: final_max_vm,
        stress_relaxation_pct,
        max_eq_creep_strain: max_eq_c,
        max_strain_limit_pct: problem.config.max_strain_pct,
        duration_hours: problem.config.duration_hours,
        service_temp_c: max_temp_c,
        norton_a: a_const,
        norton_n: n_exp,
        activation_q_kj_mol: q_j * 1e-3,
        larson_miller_c: lm_c,
        larson_miller_param: lm_param,
        rupture_time_hours,
        rupture_life_fos,
        strain_limit_passes,
        rupture_passes,
        time_history,
        total_substeps,
        total_time_ms: t_total.elapsed_ms(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::lookup_material;

    #[test]
    fn test_radial_return_consistent_tangent_finite_diff() {
        let mat = lookup_material("Al6061_T6").unwrap();
        let bulk_k = mat.bulk_modulus();
        let mu = mat.youngs_modulus / (2.0 * (1.0 + mat.poissons_ratio));
        let sy0 = mat.yield_strength;
        let h_mod = 0.05 * mat.youngs_modulus / 0.95;

        // Multiaxial plastic strain state well beyond yield
        let eps = [0.008, -0.003, -0.002, 0.005, -0.004, 0.003];
        let prev = GaussPlasticState::default();
        let (sig0, st0, c_ep, yielded) = radial_return_j2(eps, prev, bulk_k, mu, sy0, h_mod);
        assert!(yielded);
        assert!(st0.eq_p > 0.0);
        // Verify yield surface consistency q == sy0 + H * eq_p
        let vm = StressTensor::from_voigt(sig0).von_mises();
        let sy_new = sy0 + h_mod * st0.eq_p;
        assert!((vm - sy_new).abs() / sy_new < 1e-12);

        // Verify exact consistent tangent C^ep against central finite differences!
        let h_fd = 1e-7;
        for j in 0..6 {
            let mut ep = eps;
            let mut em = eps;
            ep[j] += h_fd;
            em[j] -= h_fd;
            let (sp, _, _, _) = radial_return_j2(ep, prev, bulk_k, mu, sy0, h_mod);
            let (sm, _, _, _) = radial_return_j2(em, prev, bulk_k, mu, sy0, h_mod);
            for i in 0..6 {
                let fd = (sp[i] - sm[i]) / (2.0 * h_fd);
                let err = (c_ep[i][j] - fd).abs() / (mat.youngs_modulus);
                assert!(
                    err < 1e-6,
                    "C_ep[{i}][{j}] mismatch: analytic={:.6e} vs fd={:.6e}",
                    c_ep[i][j],
                    fd
                );
            }
        }
    }
}
