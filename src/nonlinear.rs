use crate::parallel::Timer;

use crate::element::{HEX8_CORNERS, hex8_shape, jacobian_from_dn, tet10_shape};
use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::{GAUSS_2_PTS, Mat3, StressTensor, Vec3, norm2, tet_gauss_4};
use crate::mesh::{Element, VolumeMesh};
use crate::parallel::parallel_range_map;
use crate::plastic::build_nodal_csr_pattern;
use crate::sparse::CsrMatrix;
use crate::structural::{
    ElasticFoundation, LinearSolverChoice, NodeConstraint, ReactionGroup, StaticResult,
    StructuralLoad, assemble_foundation_stiffness, assemble_structural_rhs,
    compute_anchor_reactions, solve_linear_system,
};

/// Finite-strain hyperelastic / nonlinear constitutive model for Total Lagrangian FEA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConstitutiveModel {
    /// Saint Venant-Kirchhoff (SVK): `S = C : E` (isotropic or 3D orthotropic, ideal for large rotations & moderate strains).
    SaintVenantKirchhoff,
    /// Compressible Neo-Hookean hyperelasticity:
    /// `W(F) = (mu/2)*(I1 - 3 - 2*ln J) + (lambda/2)*(ln J)^2`.
    NeoHookean {
        mu_override: Option<f64>,
        lambda_override: Option<f64>,
    },
    /// Compressible 2-parameter Mooney-Rivlin hyperelasticity:
    /// `W(F) = C10*(I1 - 3 - 2*ln J) + C01*(I2 - 3 - 4*ln J) + (lambda_eff/2)*(ln J)^2`
    /// with initial shear modulus `mu_0 = 2*(C10 + C01)` (exact Neo-Hookean limit when `C01 = 0`).
    MooneyRivlin {
        c10_override: Option<f64>,
        c01_override: Option<f64>,
        lambda_override: Option<f64>,
    },
}

impl ConstitutiveModel {
    pub fn is_hyperelastic(self) -> bool {
        matches!(
            self,
            ConstitutiveModel::NeoHookean { .. } | ConstitutiveModel::MooneyRivlin { .. }
        )
    }

    pub fn model_name(self) -> &'static str {
        match self {
            ConstitutiveModel::SaintVenantKirchhoff => "svk",
            ConstitutiveModel::NeoHookean { .. } => "neo_hookean",
            ConstitutiveModel::MooneyRivlin { .. } => "mooney_rivlin",
        }
    }
}

/// Configuration for 3D Total Lagrangian Geometrically Nonlinear Large-Deformation Static Solver.
#[derive(Debug, Clone)]
pub struct NonlinearStaticConfig {
    /// Number of equal incremental external load steps (default: 10).
    pub num_steps: usize,
    /// Maximum Newton-Raphson iterations per load step (default: 25).
    pub max_nr_iters: usize,
    /// Relative force residual tolerance ||F_ext - F_int|| / ||F_ext|| (default: 1e-6).
    pub nr_tol: f64,
    /// Constitutive law (SVK or compressible Neo-Hookean hyperelasticity).
    pub constitutive: ConstitutiveModel,
    /// Sparse linear tangent solver backend.
    pub solver: LinearSolverChoice,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
}

impl Default for NonlinearStaticConfig {
    fn default() -> Self {
        Self {
            num_steps: 10,
            max_nr_iters: 25,
            nr_tol: 1e-6,
            constitutive: ConstitutiveModel::SaintVenantKirchhoff,
            solver: LinearSolverChoice::Auto,
            pcg_tol: 1e-8,
            pcg_max_iters: 12_000,
        }
    }
}

/// Complete specification for a 3D Total Lagrangian geometrically nonlinear static solve.
#[derive(Debug, Clone)]
pub struct NonlinearStaticProblem {
    pub material: Material,
    pub constraints: Vec<NodeConstraint>,
    pub reaction_groups: Vec<ReactionGroup>,
    pub foundations: Vec<ElasticFoundation>,
    pub loads: Vec<StructuralLoad>,
    pub config: NonlinearStaticConfig,
}

impl NonlinearStaticProblem {
    pub fn new(material: Material, config: NonlinearStaticConfig) -> Self {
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

/// Convergence & deformation history for one incremental Total Lagrangian load step.
#[derive(Debug, Clone)]
pub struct NonlinearStepRecord {
    pub step: usize,
    pub load_factor: f64,
    pub max_displacement: f64,
    pub max_von_mises: f64,
    pub max_green_strain: f64,
    pub min_det_f: f64,
    pub nr_iterations: usize,
    pub relative_residual: f64,
}

/// Complete results of a 3D Total Lagrangian Geometrically Nonlinear / Hyperelastic Static FEA solve.
#[derive(Debug, Clone)]
pub struct NonlinearStaticResult {
    /// Final converged true Cauchy stress / finite displacement summary.
    pub static_result: StaticResult,
    /// True if solved with compressible hyperelastic constitutive law (Neo-Hookean or Mooney-Rivlin).
    pub is_hyperelastic: bool,
    /// Constitutive model identifier: `"svk"`, `"neo_hookean"`, or `"mooney_rivlin"`.
    pub hyperelastic_model: &'static str,
    /// Effective hyperelastic constant C10 [Pa] (present for Neo-Hookean & Mooney-Rivlin).
    pub c10_pa: Option<f64>,
    /// Effective hyperelastic constant C01 [Pa] (0.0 for Neo-Hookean; >= 0 for Mooney-Rivlin).
    pub c01_pa: Option<f64>,
    /// Maximum norm of Green-Lagrange strain across all Gauss points.
    pub max_green_strain: f64,
    /// Maximum principal stretch ratio lambda_max across all Gauss points.
    pub max_principal_stretch: f64,
    /// Maximum true logarithmic (Hencky) strain `max |ln(lambda_i)|` across all Gauss points.
    pub max_log_strain: f64,
    /// Minimum deformation gradient Jacobian det(F) across all Gauss points (must remain > 0).
    pub min_det_f: f64,
    /// Per-step load-deflection convergence history.
    pub load_steps: Vec<NonlinearStepRecord>,
    /// Total Newton-Raphson iterations summed over all steps.
    pub total_nr_iterations: usize,
    /// Total wall-clock solve time [ms].
    pub total_time_ms: f64,
}

/// Precomputed reference-configuration kinematics for Total Lagrangian elements.
struct TlElemKinematics {
    n_nodes: usize,
    gp_offset: usize,
    n_gp: usize,
    volume0: f64,
    weights0: Vec<f64>,
    grads0: Vec<Vec<[f64; 3]>>,
}

fn precompute_tl_kinematics(mesh: &VolumeMesh) -> Result<(Vec<TlElemKinematics>, usize, f64)> {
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
                let (j_inv, det) = jacobian_from_dn(&p, &dn_ref).inverse().ok_or_else(|| {
                    VoigtError::mesh("Degenerate TET4 in nonlinear static solver")
                })?;
                if det <= 0.0 {
                    return Err(VoigtError::mesh("Inverted TET4 in nonlinear static solver"));
                }
                let vol = det / 6.0;
                let grads: Vec<[f64; 3]> = dn_ref.iter().map(|&dn| j_inv.mul_vec(dn)).collect();
                kin.push(TlElemKinematics {
                    n_nodes: 4,
                    gp_offset,
                    n_gp: 1,
                    volume0: vol,
                    weights0: vec![vol],
                    grads0: vec![grads],
                });
                gp_offset += 1;
                total_vol += vol;
            }
            Element::Tet10(n) => {
                let p: [Vec3; 10] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let mut weights0 = Vec::with_capacity(4);
                let mut grads0 = Vec::with_capacity(4);
                let mut vol = 0.0;
                for (gp, w) in tet_gauss_4() {
                    let (_, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                    let (j_inv, det) = jacobian_from_dn(&p, &dn).inverse().ok_or_else(|| {
                        VoigtError::mesh("Degenerate TET10 in nonlinear static solver")
                    })?;
                    if det <= 0.0 {
                        return Err(VoigtError::mesh("Inverted TET10 in nonlinear static solver"));
                    }
                    let wt = det * w;
                    vol += wt;
                    weights0.push(wt);
                    grads0.push(dn.iter().map(|&d| j_inv.mul_vec(d)).collect());
                }
                kin.push(TlElemKinematics {
                    n_nodes: 10,
                    gp_offset,
                    n_gp: 4,
                    volume0: vol,
                    weights0,
                    grads0,
                });
                gp_offset += 4;
                total_vol += vol;
            }
            Element::Hex8(n) => {
                let p: [Vec3; 8] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let mut weights0 = Vec::with_capacity(8);
                let mut grads0 = Vec::with_capacity(8);
                let mut vol = 0.0;
                for &[si, ei, zi] in &HEX8_CORNERS {
                    let xi = si * GAUSS_2_PTS[1];
                    let eta = ei * GAUSS_2_PTS[1];
                    let zeta = zi * GAUSS_2_PTS[1];
                    let (_, dn) = hex8_shape(xi, eta, zeta);
                    let (j_inv, det) = jacobian_from_dn(&p, &dn).inverse().ok_or_else(|| {
                        VoigtError::mesh("Degenerate HEX8 in nonlinear static solver")
                    })?;
                    if det <= 0.0 {
                        return Err(VoigtError::mesh("Inverted HEX8 in nonlinear static solver"));
                    }
                    vol += det;
                    weights0.push(det);
                    grads0.push(dn.iter().map(|&d| j_inv.mul_vec(d)).collect());
                }
                kin.push(TlElemKinematics {
                    n_nodes: 8,
                    gp_offset,
                    n_gp: 8,
                    volume0: vol,
                    weights0,
                    grads0,
                });
                gp_offset += 8;
                total_vol += vol;
            }
        }
    }

    Ok((kin, gp_offset, total_vol))
}

struct TlGaussEval {
    f: [[f64; 3]; 3],
    det_f: f64,
    max_stretch: f64,
    max_log_strain: f64,
    e_voigt: [f64; 6],
    s_voigt: [f64; 6],
    c_tangent: [[f64; 6]; 6],
    cauchy_voigt: [f64; 6],
}

/// Per-material constitutive entry for Total Lagrangian assembly.
#[derive(Debug, Clone)]
enum TlMatEntry {
    Svk(Box<[[f64; 6]; 6]>),
    /// Unified compressible 2-parameter Mooney-Rivlin (reduces identically to Neo-Hookean when `c01 == 0`).
    Hyperelastic { c10: f64, c01: f64, lambda: f64 },
}

/// Evaluate Total Lagrangian constitutive response at a single Gauss point:
/// - SVK: `S = C : E`, constant material tangent `C`
/// - Compressible 2-parameter Mooney-Rivlin (exact Neo-Hookean when `c01 = 0, c10 = mu/2`):
///   `W = C10*(I1 - 3 - 2*ln J) + C01*(I2 - 3 - 4*ln J) + (lambda/2)*(ln J)^2`,
///   `S = 2*C10*I + 2*C01*(I1*I - C) + (lambda*ln J - 2*C10 - 4*C01)*C^-1`,
///   `C_IJKL = lambda*C^-1_IJ*C^-1_KL + (2*C10 + 4*C01 - lambda*ln J)*(C^-1_IK*C^-1_JL + C^-1_IL*C^-1_JK)`
///   `+ 4*C01*(delta_IJ*delta_KL - 0.5*(delta_IK*delta_JL + delta_IL*delta_JK))`.
#[inline]
fn eval_tl_gauss_point(
    grads0: &[[f64; 3]],
    elem_nodes: &[usize],
    u: &[f64],
    mat_entry: &TlMatEntry,
) -> TlGaussEval {
    let mut f = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (&ni, g) in elem_nodes.iter().zip(grads0.iter()) {
        let ux = u[3 * ni];
        let uy = u[3 * ni + 1];
        let uz = u[3 * ni + 2];
        f[0][0] += ux * g[0];
        f[0][1] += ux * g[1];
        f[0][2] += ux * g[2];
        f[1][0] += uy * g[0];
        f[1][1] += uy * g[1];
        f[1][2] += uy * g[2];
        f[2][0] += uz * g[0];
        f[2][1] += uz * g[1];
        f[2][2] += uz * g[2];
    }

    let det_f = Mat3(f).det();

    // Right Cauchy-Green tensor C_rcg = F^T * F -> Green-Lagrange strain E = 0.5*(C_rcg - I)
    // Engineering Voigt: [E00, E11, E22, 2*E01, 2*E12, 2*E20]
    let c00 = f[0][0] * f[0][0] + f[1][0] * f[1][0] + f[2][0] * f[2][0];
    let c11 = f[0][1] * f[0][1] + f[1][1] * f[1][1] + f[2][1] * f[2][1];
    let c22 = f[0][2] * f[0][2] + f[1][2] * f[1][2] + f[2][2] * f[2][2];
    let c01_c = f[0][0] * f[0][1] + f[1][0] * f[1][1] + f[2][0] * f[2][1];
    let c12 = f[0][1] * f[0][2] + f[1][1] * f[1][2] + f[2][1] * f[2][2];
    let c20 = f[0][2] * f[0][0] + f[1][2] * f[1][0] + f[2][2] * f[2][0];
    let e_voigt = [0.5 * (c00 - 1.0), 0.5 * (c11 - 1.0), 0.5 * (c22 - 1.0), c01_c, c12, c20];

    let [c_ev1, _, c_ev3] = StressTensor::from_voigt([c00, c11, c22, c01_c, c12, c20]).principal_stresses();
    let lam_max = c_ev1.max(1e-12).sqrt();
    let lam_min = c_ev3.max(1e-12).sqrt();
    let max_log_strain = lam_max.ln().abs().max(lam_min.ln().abs());

    let (s_voigt, c_tangent) = match mat_entry {
        TlMatEntry::Svk(d_box) => {
            let d = **d_box;
            let mut s = [0.0; 6];
            for (dst, d_row) in s.iter_mut().zip(d.iter()) {
                let mut sum = 0.0;
                for (&dij, &ej) in d_row.iter().zip(e_voigt.iter()) {
                    sum += dij * ej;
                }
                *dst = sum;
            }
            (s, d)
        }
        &TlMatEntry::Hyperelastic { c10, c01, lambda } => {
            if det_f <= 1e-12 {
                ([0.0; 6], [[0.0; 6]; 6])
            } else {
                let c_mat = Mat3([[c00, c01_c, c20], [c01_c, c11, c12], [c20, c12, c22]]);
                let ci = c_mat
                    .inverse()
                    .map(|(inv, _)| inv.0)
                    .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                let i1 = c00 + c11 + c22;
                let ln_j = det_f.ln();
                let a_iso = 2.0 * c10 + 2.0 * c01 * i1;
                let b_c = -2.0 * c01;
                let coeff = lambda * ln_j - 2.0 * c10 - 4.0 * c01;
                let s = [
                    a_iso + b_c * c00 + coeff * ci[0][0],
                    a_iso + b_c * c11 + coeff * ci[1][1],
                    a_iso + b_c * c22 + coeff * ci[2][2],
                    b_c * c01_c + coeff * ci[0][1],
                    b_c * c12 + coeff * ci[1][2],
                    b_c * c20 + coeff * ci[2][0],
                ];
                // Exact consistent algorithmic material tangent C_IJKL in Voigt order [00,11,22,01,12,20]
                const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];
                let mu_eff = 2.0 * c10 + 4.0 * c01 - lambda * ln_j;
                let mut ct = [[0.0; 6]; 6];
                for p in 0..6 {
                    let (i, j) = PAIRS[p];
                    let ci_ij = ci[i][j];
                    let dij = if i == j { 1.0 } else { 0.0 };
                    for q in p..6 {
                        let (k, l) = PAIRS[q];
                        let dkl = if k == l { 1.0 } else { 0.0 };
                        let dik = if i == k { 1.0 } else { 0.0 };
                        let djl = if j == l { 1.0 } else { 0.0 };
                        let dil = if i == l { 1.0 } else { 0.0 };
                        let djk = if j == k { 1.0 } else { 0.0 };
                        let mr_term = 4.0 * c01 * (dij * dkl - 0.5 * (dik * djl + dil * djk));
                        let val = lambda * ci_ij * ci[k][l]
                            + mu_eff * (ci[i][k] * ci[j][l] + ci[i][l] * ci[j][k])
                            + mr_term;
                        ct[p][q] = val;
                        ct[q][p] = val;
                    }
                }
                (s, ct)
            }
        }
    };

    // Push forward to true Cauchy stress: sigma = (1/J) * F * S * F^T
    let s_mat = [
        [s_voigt[0], s_voigt[3], s_voigt[5]],
        [s_voigt[3], s_voigt[1], s_voigt[4]],
        [s_voigt[5], s_voigt[4], s_voigt[2]],
    ];
    let mut fs = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            fs[i][j] = f[i][0] * s_mat[0][j] + f[i][1] * s_mat[1][j] + f[i][2] * s_mat[2][j];
        }
    }
    let inv_j = if det_f.abs() > 1e-12 { 1.0 / det_f } else { 0.0 };
    let sig_ij = |i: usize, j: usize| -> f64 {
        (fs[i][0] * f[j][0] + fs[i][1] * f[j][1] + fs[i][2] * f[j][2]) * inv_j
    };
    let cauchy_voigt = [
        sig_ij(0, 0),
        sig_ij(1, 1),
        sig_ij(2, 2),
        sig_ij(0, 1),
        sig_ij(1, 2),
        sig_ij(2, 0),
    ];

    TlGaussEval {
        f,
        det_f,
        max_stretch: lam_max,
        max_log_strain,
        e_voigt,
        s_voigt,
        c_tangent,
        cauchy_voigt,
    }
}

/// Accumulate Total Lagrangian internal force f_int and exact tangent stiffness K_T = (K_0 + K_L) + K_sigma
/// at one Gauss point.
#[allow(clippy::too_many_arguments)]
fn accumulate_tl_element(
    ke: &mut [f64],
    f_int: &mut [f64],
    m: usize,
    grads0: &[[f64; 3]],
    f: &[[f64; 3]; 3],
    d: &[[f64; 6]; 6],
    s_voigt: &[f64; 6],
    wt0: f64,
) {
    let dim = 3 * m;
    let s_mat = [
        [s_voigt[0], s_voigt[3], s_voigt[5]],
        [s_voigt[3], s_voigt[1], s_voigt[4]],
        [s_voigt[5], s_voigt[4], s_voigt[2]],
    ];

    // Unified Total Lagrangian B_TL = B_0 + B_L (6x3 per node) and DB = D * B_TL
    let mut b_tl = [[[0.0_f64; 3]; 6]; 10];
    let mut db_tl = [[[0.0_f64; 3]; 6]; 10];
    for a in 0..m {
        let [gx, gy, gz] = grads0[a];
        let mut ba = [[0.0; 3]; 6];
        for k in 0..3 {
            ba[0][k] = f[k][0] * gx;
            ba[1][k] = f[k][1] * gy;
            ba[2][k] = f[k][2] * gz;
            ba[3][k] = f[k][0] * gy + f[k][1] * gx;
            ba[4][k] = f[k][1] * gz + f[k][2] * gy;
            ba[5][k] = f[k][2] * gx + f[k][0] * gz;
        }
        b_tl[a] = ba;

        // f_int_a += wt0 * B_TL_a^T * S
        for k in 0..3 {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += ba[r][k] * s_voigt[r];
            }
            f_int[3 * a + k] += wt0 * sum;
        }

        // DB_a = D * B_TL_a
        for r in 0..6 {
            for k in 0..3 {
                let mut sum = 0.0;
                for c in 0..6 {
                    sum += d[r][c] * ba[c][k];
                }
                db_tl[a][r][k] = sum;
            }
        }
    }

    // K_T = (K_0 + K_L) + K_sigma = B_TL^T * D * B_TL + (G_a^T * S * G_b) * I_3
    for (a, ba) in b_tl.iter().enumerate().take(m) {
        let r0 = 3 * a;
        let ga = grads0[a];
        let s_ga = [
            s_mat[0][0] * ga[0] + s_mat[0][1] * ga[1] + s_mat[0][2] * ga[2],
            s_mat[1][0] * ga[0] + s_mat[1][1] * ga[1] + s_mat[1][2] * ga[2],
            s_mat[2][0] * ga[0] + s_mat[2][1] * ga[1] + s_mat[2][2] * ga[2],
        ];
        for (b, dbb) in db_tl.iter().enumerate().take(m).skip(a) {
            let c0 = 3 * b;
            let gb = grads0[b];
            let k_geo = (gb[0] * s_ga[0] + gb[1] * s_ga[1] + gb[2] * s_ga[2]) * wt0;

            for ra in 0..3 {
                for cb in 0..3 {
                    let mut sum = 0.0;
                    for k in 0..6 {
                        sum += ba[k][ra] * dbb[k][cb];
                    }
                    let mut val = sum * wt0;
                    if ra == cb {
                        val += k_geo;
                    }
                    ke[(r0 + ra) * dim + (c0 + cb)] += val;
                    if a != b {
                        ke[(c0 + cb) * dim + (r0 + ra)] += val;
                    }
                }
            }
        }
    }
}

struct TlAssembly {
    kt: CsrMatrix,
    f_int: Vec<f64>,
    gp_cauchy: Vec<[f64; 6]>,
    max_green_strain: f64,
    max_principal_stretch: f64,
    max_log_strain: f64,
    min_det_f: f64,
}

#[allow(clippy::too_many_arguments)]
fn assemble_tl_system(
    mesh: &VolumeMesh,
    kin: &[TlElemKinematics],
    node_nbrs: &[Vec<usize>],
    row_ptr: &[usize],
    col_idx: &[usize],
    u: &[f64],
    mat_table: &[TlMatEntry],
    total_gp: usize,
) -> TlAssembly {
    let n_dof = 3 * mesh.num_nodes();
    let n_elem = mesh.num_elements();
    let multi = mesh.is_multi_material() && mat_table.len() > 1;

    type ChunkOut = (
        Vec<(usize, Vec<f64>, Vec<f64>, Vec<(usize, [f64; 6])>)>,
        f64,
        f64,
        f64,
        f64,
    );
    let chunks: Vec<ChunkOut> = parallel_range_map(n_elem, 32, |lo, hi| {
        let mut out = Vec::with_capacity(hi - lo);
        let mut local_max_e = 0.0_f64;
        let mut local_max_stretch = 1.0_f64;
        let mut local_max_log = 0.0_f64;
        let mut local_min_j = f64::INFINITY;
        for (ei, ek) in kin.iter().enumerate().take(hi).skip(lo) {
            let en = mesh.elements[ei].nodes();
            let mat_entry = if multi {
                &mat_table[mesh.material_index_for_element(ei)]
            } else {
                &mat_table[0]
            };
            let m = ek.n_nodes;
            let dim = 3 * m;
            let mut ke = vec![0.0; dim * dim];
            let mut fe = vec![0.0; dim];
            let mut gp_out = Vec::with_capacity(ek.n_gp);

            for g in 0..ek.n_gp {
                let ev = eval_tl_gauss_point(&ek.grads0[g], en, u, mat_entry);
                local_min_j = local_min_j.min(ev.det_f);
                local_max_stretch = local_max_stretch.max(ev.max_stretch);
                local_max_log = local_max_log.max(ev.max_log_strain);
                let e_v = ev.e_voigt;
                let e_norm = (e_v[0] * e_v[0]
                    + e_v[1] * e_v[1]
                    + e_v[2] * e_v[2]
                    + 0.5 * (e_v[3] * e_v[3] + e_v[4] * e_v[4] + e_v[5] * e_v[5]))
                    .sqrt();
                local_max_e = local_max_e.max(e_norm);
                accumulate_tl_element(
                    &mut ke,
                    &mut fe,
                    m,
                    &ek.grads0[g],
                    &ev.f,
                    &ev.c_tangent,
                    &ev.s_voigt,
                    ek.weights0[g],
                );
                gp_out.push((ek.gp_offset + g, ev.cauchy_voigt));
            }
            out.push((ei, ke, fe, gp_out));
        }
        (out, local_max_e, local_max_stretch, local_max_log, local_min_j)
    });

    let mut values = vec![0.0; col_idx.len()];
    let mut f_int = vec![0.0; n_dof];
    let mut gp_cauchy = vec![[0.0; 6]; total_gp];
    let mut max_green_strain = 0.0_f64;
    let mut max_principal_stretch = 1.0_f64;
    let mut max_log_strain = 0.0_f64;
    let mut min_det_f = f64::INFINITY;

    for (ch, me, ms, ml, mj) in chunks {
        max_green_strain = max_green_strain.max(me);
        max_principal_stretch = max_principal_stretch.max(ms);
        max_log_strain = max_log_strain.max(ml);
        min_det_f = min_det_f.min(mj);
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
            for (gp_idx, c_sig) in gp_out {
                gp_cauchy[gp_idx] = c_sig;
            }
        }
    }

    TlAssembly {
        kt: CsrMatrix {
            nrows: n_dof,
            ncols: n_dof,
            row_ptr: row_ptr.to_vec(),
            col_idx: col_idx.to_vec(),
            values,
        },
        f_int,
        gp_cauchy,
        max_green_strain,
        max_principal_stretch,
        max_log_strain,
        min_det_f,
    }
}

/// Solve a 3D Total Lagrangian Geometrically Nonlinear Large-Deformation Static FEA problem
/// with Saint Venant-Kirchhoff constitutive law (isotropic or 3D orthotropic), exact tangent
/// K_T = K_0 + K_L + K_sigma, and incremental Newton-Raphson with automatic step bisection.
pub fn solve_nonlinear_static(
    mesh: &VolumeMesh,
    problem: &NonlinearStaticProblem,
) -> Result<NonlinearStaticResult> {
    mesh.validate_materials(&problem.material)?;
    let n_nodes = mesh.num_nodes();
    let n_dof = 3 * n_nodes;
    let n_elem = mesh.num_elements();
    if n_elem == 0 || n_nodes == 0 {
        return Err(VoigtError::mesh("Cannot run nonlinear static solve on empty mesh"));
    }

    let t_total = Timer::now();
    let t_asm = Timer::now();
    let (kin, total_gp, total_volume) = precompute_tl_kinematics(mesh)?;
    let (node_nbrs, row_ptr, col_idx) = build_nodal_csr_pattern(mesh);
    let (f_ext, _nodal_dt) = assemble_structural_rhs(mesh, &problem.material, &problem.loads, None)?;
    let is_hyperelastic = problem.config.constitutive.is_hyperelastic();
    let hyperelastic_model = problem.config.constitutive.model_name();
    let make_entry = |m: &Material| -> Result<TlMatEntry> {
        match problem.config.constitutive {
            ConstitutiveModel::SaintVenantKirchhoff => {
                Ok(TlMatEntry::Svk(Box::new(m.elasticity_matrix_voigt())))
            }
            ConstitutiveModel::NeoHookean {
                mu_override,
                lambda_override,
            } => {
                let (lam_def, mu_def) = m.lame_constants();
                let mu = mu_override.unwrap_or(mu_def);
                let lambda = lambda_override.unwrap_or(lam_def);
                if mu <= 0.0 || lambda <= 0.0 {
                    return Err(VoigtError::inv("Neo-Hookean requires mu > 0 and lambda > 0"));
                }
                Ok(TlMatEntry::Hyperelastic {
                    c10: 0.5 * mu,
                    c01: 0.0,
                    lambda,
                })
            }
            ConstitutiveModel::MooneyRivlin {
                c10_override,
                c01_override,
                lambda_override,
            } => {
                let (lam_def, mu_def) = m.lame_constants();
                let c10 = c10_override.unwrap_or(0.4 * mu_def);
                let c01 = c01_override.unwrap_or(0.1 * mu_def);
                if c10 < 0.0 || c01 < 0.0 || (c10 + c01) <= 0.0 {
                    return Err(VoigtError::inv(
                        "Mooney-Rivlin requires c10 >= 0, c01 >= 0, and c10 + c01 > 0",
                    ));
                }
                let lambda = lambda_override.unwrap_or_else(|| (lam_def - 4.0 * c01).max(0.1 * lam_def));
                if lambda <= 0.0 {
                    return Err(VoigtError::inv("Mooney-Rivlin requires lambda > 0"));
                }
                Ok(TlMatEntry::Hyperelastic { c10, c01, lambda })
            }
        }
    };
    let d_table: Vec<TlMatEntry> = if mesh.is_multi_material() {
        mesh.materials
            .iter()
            .map(make_entry)
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![make_entry(&problem.material)?]
    };
    let (c10_pa, c01_pa) = match d_table[0] {
        TlMatEntry::Hyperelastic { c10, c01, .. } => (Some(c10), Some(c01)),
        TlMatEntry::Svk(_) => (None, None),
    };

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

    let (k_found, found_dofs, _) = assemble_foundation_stiffness(mesh, &problem.foundations)?;
    let has_found = !problem.foundations.is_empty();
    let mut u = vec![0.0; n_dof];
    {
        let init_asm = assemble_tl_system(
            mesh, &kin, &node_nbrs, &row_ptr, &col_idx, &u, &d_table, total_gp,
        );
        let mut check_dofs = fixed_dofs.clone();
        check_dofs.extend_from_slice(&found_dofs);
        init_asm.kt.check_constraint_sufficiency(3, &check_dofs)?;
    }
    let assembly_time_ms = t_asm.elapsed_ms();

    let t_solve = Timer::now();
    let n_steps = problem.config.num_steps.max(1);
    let mut targets: Vec<f64> = (1..=n_steps)
        .map(|s| s as f64 / n_steps as f64)
        .collect();
    let mut current_lambda = 0.0_f64;
    let mut step_counter = 0usize;
    let mut total_nr_iterations = 0usize;
    let mut load_steps = Vec::with_capacity(n_steps);
    let mut last_solver_name = "Total-Lagrangian NR".to_string();
    let mut last_rel_res = 0.0;
    let mut final_gp_cauchy = vec![[0.0; 6]; total_gp];
    let mut final_f_int = vec![0.0; n_dof];
    let mut final_max_e = 0.0_f64;
    let mut final_max_stretch = 1.0_f64;
    let mut final_max_log = 0.0_f64;
    let mut final_min_j = 1.0_f64;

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
        let mut step_asm_out: Option<TlAssembly> = None;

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

            let mut asm = assemble_tl_system(
                mesh, &kin, &node_nbrs, &row_ptr, &col_idx, &u_trial, &d_table, total_gp,
            );
            if has_found {
                let f_sp = k_found.mul_vec(&u_trial);
                for (fi, &fs) in asm.f_int.iter_mut().zip(f_sp.iter()) {
                    *fi += fs;
                }
                asm.kt = asm.kt.add_scaled(1.0, &k_found, 1.0);
            }
            if asm.min_det_f <= 1e-6 || !asm.min_det_f.is_finite() {
                converged = false;
                break;
            }

            let mut residual = vec![0.0; n_dof];
            for dof in 0..n_dof {
                if fixed_map[dof].is_none() {
                    residual[dof] = f_target[dof] - asm.f_int[dof];
                }
            }
            let r_norm = norm2(&residual);
            let fint_norm = norm2(&asm.f_int);
            let denom = f_norm_ref.max(fint_norm).max(1.0);
            step_rel = r_norm / denom;

            if max_bc_gap <= 1e-15 && step_rel <= problem.config.nr_tol {
                converged = true;
                step_asm_out = Some(asm);
                break;
            }

            asm.kt.apply_dirichlet(&mut residual, &bc_delta_pairs);
            let mut du = vec![0.0; n_dof];
            match solve_linear_system(
                &asm.kt,
                &residual,
                &mut du,
                problem.config.solver,
                problem.config.pcg_tol,
                problem.config.pcg_max_iters,
            ) {
                Ok((_, _, name)) => {
                    last_solver_name = format!("Total-Lagrangian NR ({name})");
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

            if iter + 1 == problem.config.max_nr_iters {
                let mut asm_end = assemble_tl_system(
                    mesh, &kin, &node_nbrs, &row_ptr, &col_idx, &u_trial, &d_table, total_gp,
                );
                if has_found {
                    let f_sp = k_found.mul_vec(&u_trial);
                    for (fi, &fs) in asm_end.f_int.iter_mut().zip(f_sp.iter()) {
                        *fi += fs;
                    }
                }
                let mut r_sq = 0.0;
                for dof in 0..n_dof {
                    if fixed_map[dof].is_none() {
                        let diff = f_target[dof] - asm_end.f_int[dof];
                        r_sq += diff * diff;
                    }
                }
                let end_denom = f_norm_ref.max(norm2(&asm_end.f_int)).max(1.0);
                step_rel = r_sq.sqrt() / end_denom;
                if step_rel <= problem.config.nr_tol * 10.0 && asm_end.min_det_f > 1e-6 {
                    converged = true;
                    step_asm_out = Some(asm_end);
                }
            }
        }

        if !converged {
            let dlam = lam - current_lambda;
            if dlam > 0.002 && targets.len() < n_steps * 16 {
                let mid = 0.5 * (current_lambda + lam);
                targets.insert(target_idx, mid);
                continue;
            }
            return Err(VoigtError::SolverDiverged {
                iterations: step_iters,
                residual: step_rel,
                reason: format!(
                    "Total Lagrangian Newton-Raphson failed to converge at load factor {lam:.3} (possible buckling or snap-through)"
                ),
            });
        }

        let Some(asm) = step_asm_out else {
            return Err(VoigtError::SolverDiverged {
                iterations: step_iters,
                residual: step_rel,
                reason: "Missing converged Total Lagrangian assembly state".into(),
            });
        };
        u = u_trial;
        final_gp_cauchy = asm.gp_cauchy;
        final_f_int = asm.f_int;
        final_max_e = asm.max_green_strain;
        final_max_stretch = asm.max_principal_stretch;
        final_max_log = asm.max_log_strain;
        final_min_j = asm.min_det_f;
        current_lambda = lam;
        step_counter += 1;
        total_nr_iterations += step_iters;
        last_rel_res = step_rel;

        let mut step_max_disp = 0.0_f64;
        for i in 0..n_nodes {
            step_max_disp =
                step_max_disp.max(Vec3::new(u[3 * i], u[3 * i + 1], u[3 * i + 2]).norm());
        }
        let step_max_vm = final_gp_cauchy
            .iter()
            .map(|&s| StressTensor::from_voigt(s).von_mises())
            .fold(0.0_f64, f64::max);
        load_steps.push(NonlinearStepRecord {
            step: step_counter,
            load_factor: lam,
            max_displacement: step_max_disp,
            max_von_mises: step_max_vm,
            max_green_strain: final_max_e,
            min_det_f: final_min_j,
            nr_iterations: step_iters,
            relative_residual: step_rel,
        });
        target_idx += 1;
    }
    let solve_time_ms = t_solve.elapsed_ms();

    // Post-process displacements, reactions, Cauchy stresses, Tsai-Wu & ZZ error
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
    let mut nodal_s_acc = vec![[0.0; 6]; n_nodes];
    let mut nodal_wt = vec![0.0; n_nodes];

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let ek = &kin[ei];
        let mut s_avg = [0.0; 6];
        let inv_v = 1.0 / ek.volume0.max(1e-24);
        for g in 0..ek.n_gp {
            let wg = ek.weights0[g];
            let sig = final_gp_cauchy[ek.gp_offset + g];
            for k in 0..6 {
                s_avg[k] += sig[k] * wg * inv_v;
            }
        }
        let st_center = StressTensor::from_voigt(s_avg);
        elem_vm.push(st_center.von_mises());
        elem_stresses.push(st_center);

        let en = elem.nodes();
        let w = ek.volume0.max(1e-24);
        match *elem {
            Element::Hex8(_) => {
                let s3 = 3.0_f64.sqrt();
                for (ci, &[sx, sy, sz]) in HEX8_CORNERS.iter().enumerate() {
                    let (wts, _) = hex8_shape(sx * s3, sy * s3, sz * s3);
                    let mut s_node = [0.0; 6];
                    for (g, &wt_g) in wts.iter().enumerate() {
                        let sig = final_gp_cauchy[ek.gp_offset + g];
                        for (dst, &sk) in s_node.iter_mut().zip(sig.iter()) {
                            *dst += wt_g * sk;
                        }
                    }
                    let ni = en[ci];
                    for (acc, &sk) in nodal_s_acc[ni].iter_mut().zip(s_node.iter()) {
                        *acc += sk * w;
                    }
                    nodal_wt[ni] += w;
                }
            }
            _ => {
                for &ni in en {
                    for (acc, &sk) in nodal_s_acc[ni].iter_mut().zip(s_avg.iter()) {
                        *acc += sk * w;
                    }
                    nodal_wt[ni] += w;
                }
            }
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
        if let Some((fi, sr)) = problem.material.tsai_wu_eval(&st) {
            max_tw_fi = max_tw_fi.max(fi);
            min_tw_sr = min_tw_sr.min(sr);
            nodal_tw_vec.push(fi);
        }
        nodal_stresses.push(st);
        nodal_vm.push(vm);
    }

    // ZZ energy-norm error directly comparing recovered nodal Cauchy stress vs GP Cauchy stress
    let s_comp = problem.material.compliance_matrix_voigt();
    let mut elem_e_sq = vec![0.0; n_elem];
    let mut tot_e_sq = 0.0;
    let mut tot_u_sq = 0.0;
    let quad_e = |v: &[f64; 6]| -> f64 {
        let mut sum = 0.0;
        for (i, s_row) in s_comp.iter().enumerate() {
            let mut r = 0.0;
            for (j, &sij) in s_row.iter().enumerate() {
                r += sij * v[j];
            }
            sum += v[i] * r;
        }
        sum.max(0.0)
    };
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let ek = &kin[ei];
        let en = elem.nodes();
        let mut e_sq = 0.0;
        let mut u_sq = 0.0;
        for g in 0..ek.n_gp {
            let sh = final_gp_cauchy[ek.gp_offset + g];
            let mut s_star = [0.0; 6];
            match *elem {
                Element::Hex8(_) => {
                    let [sx, sy, sz] = HEX8_CORNERS[g];
                    let (sf, _) = hex8_shape(sx * GAUSS_2_PTS[1], sy * GAUSS_2_PTS[1], sz * GAUSS_2_PTS[1]);
                    for a in 0..8 {
                        for (dst, &sv) in s_star.iter_mut().zip(nodal_stresses[en[a]].voigt.iter()) {
                            *dst += sf[a] * sv;
                        }
                    }
                }
                Element::Tet10(_) => {
                    let (gp, _) = tet_gauss_4()[g];
                    let (sf, _) = tet10_shape(gp[0], gp[1], gp[2]);
                    for a in 0..10 {
                        for (dst, &sv) in s_star.iter_mut().zip(nodal_stresses[en[a]].voigt.iter()) {
                            *dst += sf[a] * sv;
                        }
                    }
                }
                Element::Tet4(_) => {
                    for &na in en {
                        for (dst, &sv) in s_star.iter_mut().zip(nodal_stresses[na].voigt.iter()) {
                            *dst += 0.25 * sv;
                        }
                    }
                }
            }
            let diff: [f64; 6] = std::array::from_fn(|k| s_star[k] - sh[k]);
            let wg = ek.weights0[g];
            e_sq += wg * quad_e(&diff);
            u_sq += wg * quad_e(&sh);
        }
        elem_e_sq[ei] = e_sq;
        tot_e_sq += e_sq;
        tot_u_sq += u_sq;
    }
    let denom_sq = tot_u_sq + tot_e_sq;
    let (zz_error_pct, element_zz_error_pct) = if denom_sq > 1e-30 {
        let avg_u = (denom_sq / n_elem.max(1) as f64).max(1e-30);
        (
            (tot_e_sq / denom_sq).sqrt() * 100.0,
            elem_e_sq.into_iter().map(|es| (es / avg_u).sqrt() * 100.0).collect(),
        )
    } else {
        (0.0, vec![0.0; n_elem])
    };

    let (nodal_tsai_wu, max_tsai_wu_index, min_tsai_wu_fos) = if has_tw {
        (Some(nodal_tw_vec), Some(max_tw_fi), Some(min_tw_sr))
    } else {
        (None, None, None)
    };
    let yield_s = problem.material.yield_strength;
    let vm_fos = if max_vm > 1e-6 {
        yield_s / max_vm
    } else {
        999.0
    };
    let min_safety_factor = min_tsai_wu_fos.unwrap_or(vm_fos);
    let yield_ratio = max_tsai_wu_index.map(f64::sqrt).unwrap_or(max_vm / yield_s);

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
        nodal_tsai_wu,
        max_tsai_wu_index,
        min_tsai_wu_fos,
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
        material_regions: Vec::new(),
        assembly_time_ms,
        solve_time_ms,
        iterations: total_nr_iterations,
        relative_residual: last_rel_res,
        solver_name: last_solver_name,
    };

    Ok(NonlinearStaticResult {
        static_result,
        is_hyperelastic,
        hyperelastic_model,
        c10_pa,
        c01_pa,
        max_green_strain: final_max_e,
        max_principal_stretch: final_max_stretch,
        max_log_strain: final_max_log,
        min_det_f: final_min_j,
        load_steps,
        total_nr_iterations,
        total_time_ms: t_total.elapsed_ms(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::lookup_material;

    #[test]
    fn test_tl_tangent_exact_finite_diff_and_rotation_invariance() {
        let mat = lookup_material("CFRP").unwrap().with_fiber_angle_deg(30.0);
        let d = [TlMatEntry::Svk(Box::new(mat.elasticity_matrix_voigt()))];
        let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.2, 0.1, 0.15), 1, 1, 1);
        let (kin, total_gp, _) = precompute_tl_kinematics(&mesh).unwrap();
        let (nbrs, row_ptr, col_idx) = build_nodal_csr_pattern(&mesh);

        // 1. Exact finite rigid-body rotation (45 deg around Z) -> ZERO Green-Lagrange strain & ZERO internal force!
        let ang = 45.0_f64.to_radians();
        let (s, c) = ang.sin_cos();
        let mut u_rot = vec![0.0; mesh.num_nodes() * 3];
        for (i, p) in mesh.nodes.iter().enumerate() {
            let rx = c * p.x - s * p.y;
            let ry = s * p.x + c * p.y;
            u_rot[3 * i] = rx - p.x;
            u_rot[3 * i + 1] = ry - p.y;
            u_rot[3 * i + 2] = 0.0;
        }
        let asm_rot = assemble_tl_system(&mesh, &kin, &nbrs, &row_ptr, &col_idx, &u_rot, &d, total_gp);
        assert!(
            asm_rot.max_green_strain < 1e-13,
            "Rigid rotation produced non-zero Green strain: {}",
            asm_rot.max_green_strain
        );
        assert!(norm2(&asm_rot.f_int) < 1e-3, "Rigid rotation internal force non-zero");

        // 2. Finite deformation + rotation -> exact K_T = K_0 + K_L + K_sigma vs central finite differences!
        let mut u_def = u_rot;
        for (i, p) in mesh.nodes.iter().enumerate() {
            u_def[3 * i] += 0.12 * p.x + 0.05 * p.y;
            u_def[3 * i + 1] += -0.04 * p.y + 0.06 * p.z;
            u_def[3 * i + 2] += 0.08 * p.z - 0.03 * p.x;
        }
        let asm0 = assemble_tl_system(&mesh, &kin, &nbrs, &row_ptr, &col_idx, &u_def, &d, total_gp);
        let h_fd = 1e-7;
        let k_scale = asm0.kt.diagonal().into_iter().fold(0.0_f64, f64::max).max(1.0);
        for col in 0..u_def.len() {
            let mut up = u_def.clone();
            let mut um = u_def.clone();
            up[col] += h_fd;
            um[col] -= h_fd;
            let ap = assemble_tl_system(&mesh, &kin, &nbrs, &row_ptr, &col_idx, &up, &d, total_gp);
            let am = assemble_tl_system(&mesh, &kin, &nbrs, &row_ptr, &col_idx, &um, &d, total_gp);
            for row in 0..u_def.len() {
                let fd = (ap.f_int[row] - am.f_int[row]) / (2.0 * h_fd);
                let an = asm0.kt.get(row, col);
                let err = (an - fd).abs() / k_scale;
                assert!(
                    err < 1e-6,
                    "TL tangent K_T[{row},{col}] mismatch: an={an:.6e}, fd={fd:.6e}"
                );
            }
        }

        // 3. Compressible Neo-Hookean & 2-parameter Mooney-Rivlin exact consistent tangent K_T vs central finite differences!
        let sil = lookup_material("Silicone_60A").unwrap();
        let (lam, mu) = sil.lame_constants();
        let cases: [(&str, TlMatEntry); 2] = [
            ("Neo-Hookean", TlMatEntry::Hyperelastic { c10: 0.5 * mu, c01: 0.0, lambda: lam }),
            ("Mooney-Rivlin", TlMatEntry::Hyperelastic { c10: 0.35 * mu, c01: 0.15 * mu, lambda: lam }),
        ];
        for (label, entry) in cases {
            let tbl = [entry];
            let asm_h = assemble_tl_system(&mesh, &kin, &nbrs, &row_ptr, &col_idx, &u_def, &tbl, total_gp);
            let k_scale_h = asm_h.kt.diagonal().into_iter().fold(0.0_f64, f64::max).max(1.0);
            for col in 0..u_def.len() {
                let mut up = u_def.clone();
                let mut um = u_def.clone();
                up[col] += h_fd;
                um[col] -= h_fd;
                let ap = assemble_tl_system(&mesh, &kin, &nbrs, &row_ptr, &col_idx, &up, &tbl, total_gp);
                let am = assemble_tl_system(&mesh, &kin, &nbrs, &row_ptr, &col_idx, &um, &tbl, total_gp);
                for row in 0..u_def.len() {
                    let fd = (ap.f_int[row] - am.f_int[row]) / (2.0 * h_fd);
                    let an = asm_h.kt.get(row, col);
                    let err = (an - fd).abs() / k_scale_h;
                    assert!(
                        err < 1e-6,
                        "{label} tangent K_T[{row},{col}] mismatch: an={an:.6e}, fd={fd:.6e}"
                    );
                }
            }
        }
    }
}
