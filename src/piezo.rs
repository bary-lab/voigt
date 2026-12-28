use crate::element::{hex8_shape, jacobian_from_dn, tet10_shape};
use crate::error::{Result, VoigtError};
use crate::material::{Material, PiezoelectricProps, VACUUM_PERMITTIVITY};
use crate::math::{GAUSS_2_PTS, StressTensor, Vec3, dot_slice, norm2, tet_gauss_4};
use crate::mesh::{Element, VolumeMesh};
use crate::parallel::Timer;
use crate::sparse::{CsrMatrix, TripletBuilder};
use crate::structural::{
    AnchorReaction, ElasticFoundation, LinearSolverChoice, NodeConstraint, PreparedLinearSolver,
    ReactionGroup, StaticResult, StructuralLoad, assemble_foundation_stiffness,
    assemble_structural_rhs,
};
use crate::thermal::add_isostatic_321_pins;

/// Principal piezoelectric poling axis direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolingAxis {
    X,
    NegX,
    Y,
    NegY,
    Z,
    NegZ,
}

impl PolingAxis {
    pub fn as_str(self) -> &'static str {
        match self {
            PolingAxis::X => "+x",
            PolingAxis::NegX => "-x",
            PolingAxis::Y => "+y",
            PolingAxis::NegY => "-y",
            PolingAxis::Z => "+z",
            PolingAxis::NegZ => "-z",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "x" | "+x" => Some(PolingAxis::X),
            "-x" => Some(PolingAxis::NegX),
            "y" | "+y" => Some(PolingAxis::Y),
            "-y" => Some(PolingAxis::NegY),
            "z" | "+z" => Some(PolingAxis::Z),
            "-z" => Some(PolingAxis::NegZ),
            _ => None,
        }
    }

    /// 3x3 orthogonal rotation matrix R mapping local poling frame (axis 3 = poling) to global XYZ.
    fn rotation_matrix(self) -> [[f64; 3]; 3] {
        match self {
            PolingAxis::Z => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            PolingAxis::NegZ => [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            PolingAxis::X => [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            PolingAxis::NegX => [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            PolingAxis::Y => [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            PolingAxis::NegY => [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
        }
    }
}

/// Electrical boundary condition for 3D bidirectional piezoelectric FEA.
#[derive(Debug, Clone)]
pub enum PiezoElectricalBC {
    /// Prescribed Dirichlet electric potential phi [V] on listed electrode nodes.
    FixedVoltage {
        name: String,
        nodes: Vec<usize>,
        volts: f64,
    },
    /// Floating equipotential electrode: all listed nodes share one unknown scalar potential
    /// (open-circuit sensor / energy harvester collector).
    FloatingElectrode { name: String, nodes: Vec<usize> },
}

/// Complete specification for a 3D Bidirectional Piezoelectric Electro-Mechanical Coupled solve.
#[derive(Debug, Clone)]
pub struct PiezoProblem {
    pub material: Material,
    pub poling: PolingAxis,
    pub constraints: Vec<NodeConstraint>,
    pub reaction_groups: Vec<ReactionGroup>,
    pub foundations: Vec<ElasticFoundation>,
    pub loads: Vec<StructuralLoad>,
    pub electrical_bcs: Vec<PiezoElectricalBC>,
    pub solver: LinearSolverChoice,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
}

impl PiezoProblem {
    pub fn new(material: Material, poling: PolingAxis) -> Self {
        Self {
            material,
            poling,
            constraints: Vec::new(),
            reaction_groups: Vec::new(),
            foundations: Vec::new(),
            loads: Vec::new(),
            electrical_bcs: Vec::new(),
            solver: LinearSolverChoice::Auto,
            pcg_tol: 1e-11,
            pcg_max_iters: 8000,
        }
    }
}

/// Complete results of a 3D Bidirectional Piezoelectric Electro-Mechanical Coupled FEA solve.
#[derive(Debug, Clone)]
pub struct PiezoResult {
    /// Converged mechanical displacement & true piezoelectric Cauchy stress (`C^E * eps - e^T * E`).
    pub static_result: StaticResult,
    /// Nodal electric potential phi [V].
    pub voltages_v: Vec<f64>,
    /// Maximum electric field magnitude across all elements [kV/mm].
    pub max_electric_field_kv_mm: f64,
    /// Material depoling coercive field limit [kV/mm].
    pub depoling_limit_kv_mm: f64,
    /// True if `max_electric_field_kv_mm > 0.7 * depoling_limit_kv_mm`.
    pub depoling_risk: bool,
    /// Poling direction string (`"+z"`, `"+x"`, etc.).
    pub poling_axis: String,
    /// Peak displacement magnitude [micrometers].
    pub max_disp_um: f64,
    /// Open-circuit / peak-to-peak voltage `phi_max - phi_min` [V].
    pub open_circuit_voltage_v: f64,
    /// Peak anchor reaction force magnitude (equals Blocked Force for clamped actuators) [N].
    pub blocked_force_n: f64,
    /// Total induced/supplied electrode charge [nC].
    pub total_charge_nc: f64,
    /// Effective capacitance `|Q| / dV` [nF] (when `dV > 0`).
    pub capacitance_nf: f64,
    /// Effective electromechanical coupling factor `k_eff` in [0, 1).
    pub coupling_k_eff: f64,
    /// Schur-complement PCG outer iterations.
    pub schur_iterations: usize,
    /// Total wall-clock solve time [ms].
    pub total_time_ms: f64,
}

type PiezoTensors = ([[f64; 6]; 6], [[f64; 6]; 3], [[f64; 3]; 3]);
type ElemQuadGrads = (Vec<(f64, Vec<[f64; 3]>)>, f64);

/// Build global rotated piezoelectric constitutive matrices `(C^E [6x6], e [3x6], eps^S [3x3])`.
fn build_piezo_tensors(
    mat: &Material,
    pz: &PiezoelectricProps,
    poling: PolingAxis,
) -> Result<PiezoTensors> {
    // 1. Local C^E in poling frame (axis 3 = poling)
    let c_loc = if let Some(ortho) = mat.orthotropic {
        ortho.local_stiffness_voigt()
    } else {
        let mut iso = mat.clone();
        iso.orientation_deg = [0.0; 3];
        iso.elasticity_matrix_voigt()
    };
    let d_loc = pz.d_matrix_local();
    // 2. Local e_loc = d_loc * C^E_loc (3x6)
    let mut e_loc = [[0.0; 6]; 3];
    for i in 0..3 {
        for j in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += d_loc[i][k] * c_loc[k][j];
            }
            e_loc[i][j] = s;
        }
    }
    // 3. Local eps^S_loc = eps^T_loc - e_loc * d_loc^T (3x3 SPD)
    let eps_t = [
        pz.eps_r_11_t * VACUUM_PERMITTIVITY,
        pz.eps_r_11_t * VACUUM_PERMITTIVITY,
        pz.eps_r_33_t * VACUUM_PERMITTIVITY,
    ];
    let mut eps_s_loc = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut ed = 0.0;
            for k in 0..6 {
                ed += e_loc[i][k] * d_loc[j][k];
            }
            eps_s_loc[i][j] = (if i == j { eps_t[i] } else { 0.0 }) - ed;
        }
        if eps_s_loc[i][i] <= 0.0 {
            return Err(VoigtError::inv(
                "Thermodynamically invalid piezo constants: clamped permittivity eps^S <= 0 (k^2 >= 1)",
            ));
        }
    }

    // 4. Rotate from local poling frame (axis 3 = poling) into global XYZ via R = poling.rotation_matrix()
    let r = poling.rotation_matrix();
    let q = [
        [r[0][0], r[1][0], r[2][0]],
        [r[0][1], r[1][1], r[2][1]],
        [r[0][2], r[1][2], r[2][2]],
    ];
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];
    let mut t_eps = [[0.0; 6]; 6];
    for (p, &(a, b)) in PAIRS.iter().enumerate() {
        let sp = if p < 3 { 1.0 } else { 2.0 };
        for (col, &(i, j)) in PAIRS.iter().enumerate() {
            t_eps[p][col] = if col < 3 {
                sp * q[a][i] * q[b][i]
            } else {
                0.5 * sp * (q[a][i] * q[b][j] + q[a][j] * q[b][i])
            };
        }
    }

    // C_global = T_eps^T * C_loc * T_eps
    let mut tmp_c = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += c_loc[i][k] * t_eps[k][j];
            }
            tmp_c[i][j] = s;
        }
    }
    let mut c_glob = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += t_eps[k][i] * tmp_c[k][j];
            }
            c_glob[i][j] = s;
        }
    }

    // e_global = R * e_loc * T_eps (3x6)
    let mut re = [[0.0; 6]; 3];
    for i in 0..3 {
        for j in 0..6 {
            re[i][j] = r[i][0] * e_loc[0][j] + r[i][1] * e_loc[1][j] + r[i][2] * e_loc[2][j];
        }
    }
    let mut e_glob = [[0.0; 6]; 3];
    for i in 0..3 {
        for j in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += re[i][k] * t_eps[k][j];
            }
            e_glob[i][j] = s;
        }
    }

    // eps_s_global = R * eps_s_loc * R^T (3x3)
    let mut reps = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            reps[i][j] =
                r[i][0] * eps_s_loc[0][j] + r[i][1] * eps_s_loc[1][j] + r[i][2] * eps_s_loc[2][j];
        }
    }
    let mut eps_glob = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            eps_glob[i][j] =
                reps[i][0] * r[j][0] + reps[i][1] * r[j][1] + reps[i][2] * r[j][2];
        }
    }

    Ok((c_glob, e_glob, eps_glob))
}

/// Evaluate element gradients & quadrature weights for TET4, TET10, or HEX8.
fn elem_quadrature_grads(
    elem: &Element,
    nodes: &[Vec3],
) -> Result<ElemQuadGrads> {
    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let (j_inv, det) = jacobian_from_dn(&p, &dn)
                .inverse()
                .ok_or_else(|| VoigtError::mesh("Degenerate TET4 in piezo solve"))?;
            if det <= 0.0 {
                return Err(VoigtError::mesh("Inverted TET4 in piezo solve"));
            }
            let vol = det / 6.0;
            let grads = dn.iter().map(|&d| j_inv.mul_vec(d)).collect();
            Ok((vec![(vol, grads)], vol))
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            let mut gps = Vec::with_capacity(4);
            let mut vol = 0.0;
            for (gp, w) in tet_gauss_4() {
                let (_, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                let (j_inv, det) = jacobian_from_dn(&p, &dn)
                    .inverse()
                    .ok_or_else(|| VoigtError::mesh("Degenerate TET10 in piezo solve"))?;
                if det <= 0.0 {
                    return Err(VoigtError::mesh("Inverted TET10 in piezo solve"));
                }
                let wt = det * w;
                vol += wt;
                gps.push((wt, dn.iter().map(|&d| j_inv.mul_vec(d)).collect()));
            }
            Ok((gps, vol))
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            let mut gps = Vec::with_capacity(8);
            let mut vol = 0.0;
            for &xi in &GAUSS_2_PTS {
                for &eta in &GAUSS_2_PTS {
                    for &zeta in &GAUSS_2_PTS {
                        let (_, dn) = hex8_shape(xi, eta, zeta);
                        let (j_inv, det) = jacobian_from_dn(&p, &dn)
                            .inverse()
                            .ok_or_else(|| VoigtError::mesh("Degenerate HEX8 in piezo solve"))?;
                        if det <= 0.0 {
                            return Err(VoigtError::mesh("Inverted HEX8 in piezo solve"));
                        }
                        vol += det;
                        gps.push((det, dn.iter().map(|&d| j_inv.mul_vec(d)).collect()));
                    }
                }
            }
            Ok((gps, vol))
        }
    }
}

/// Apply B_u^T * sig6 for a node with shape gradient `g = [gx, gy, gz]`.
#[inline]
fn bt_mul_vec6(g: [f64; 3], s: [f64; 6]) -> [f64; 3] {
    [
        g[0] * s[0] + g[1] * s[3] + g[2] * s[5],
        g[1] * s[1] + g[0] * s[3] + g[2] * s[4],
        g[2] * s[2] + g[1] * s[4] + g[0] * s[5],
    ]
}

#[inline(never)]
fn solve_phi(k_pp: &CsrMatrix, pre: &PreparedLinearSolver, rhs: &[f64]) -> Result<Vec<f64>> {
    let mut x = vec![0.0; k_pp.nrows];
    let _ = pre.solve(k_pp, rhs, &mut x, 1e-13, 8000)?;
    Ok(x)
}

/// Solve 3D Bidirectional Piezoelectric Electro-Mechanical Coupled FEA via exact SPD Schur-Complement PCG:
///   [ K_uu   K_up ] [ u   ] = [ F ]
///   [ K_up^T -K_pp] [ phi ]   [ 0 ]
/// Eliminating free potentials `phi_f` yields the strictly SPD stiffened system:
///   `(K_uu + K_up_f * K_pp_ff^-1 * K_up_f^T) * u = F_eff`
/// preconditioned by `PreparedLinearSolver(&K_uu_bc)` (eigenvalues in `[1, 1/(1-k^2)]`, converges in ~5-12 iters!).
#[inline(never)]
pub fn solve_piezoelectric(mesh: &VolumeMesh, problem: &PiezoProblem) -> Result<PiezoResult> {
    let n_nodes = mesh.num_nodes();
    let n_elem = mesh.num_elements();
    if n_nodes == 0 || n_elem == 0 {
        return Err(VoigtError::mesh("Cannot run piezoelectric solve on empty mesh"));
    }
    let pz = problem.material.piezo.ok_or_else(|| {
        VoigtError::inv(
            "Selected material has no piezoelectric constants (use PZT_5H, PZT_4, PVDF, or supply d33/d31/eps_r)",
        )
    })?;
    problem.material.validate()?;
    let (c_e, e_mat, eps_s) = build_piezo_tensors(&problem.material, &pz, problem.poling)?;

    let t_total = Timer::now();
    let t_asm = Timer::now();
    let n_dof = 3 * n_nodes;

    // 1. Resolve electrical BCs: fixed voltages & floating equipotential electrode groups
    let mut fixed_phi: Vec<Option<f64>> = vec![None; n_nodes];
    let mut rep_node: Vec<usize> = (0..n_nodes).collect();
    for bc in &problem.electrical_bcs {
        if let PiezoElectricalBC::FixedVoltage { nodes, volts, .. } = bc {
            if !volts.is_finite() {
                return Err(VoigtError::inv("Non-finite prescribed voltage"));
            }
            for &ni in nodes {
                if ni >= n_nodes {
                    return Err(VoigtError::inv("Voltage BC node out of range"));
                }
                fixed_phi[ni] = Some(*volts);
            }
        }
    }
    for bc in &problem.electrical_bcs {
        if let PiezoElectricalBC::FloatingElectrode { nodes, .. } = bc {
            if nodes.is_empty() {
                continue;
            }
            let mut fixed_val = None;
            let mut min_n = usize::MAX;
            for &ni in nodes {
                if ni >= n_nodes {
                    return Err(VoigtError::inv("Electrode node out of range"));
                }
                min_n = min_n.min(ni);
                if fixed_phi[ni].is_some() {
                    fixed_val = fixed_phi[ni];
                }
            }
            if let Some(v) = fixed_val {
                for &ni in nodes {
                    fixed_phi[ni] = Some(v);
                }
            } else {
                for &ni in nodes {
                    rep_node[ni] = min_n;
                }
            }
        }
    }
    let mut has_grounded = fixed_phi.iter().any(|v| v.is_some());
    if !has_grounded {
        // Ground node 0 as zero-potential reference if user omitted explicit ground
        fixed_phi[0] = Some(0.0);
        has_grounded = true;
    }
    let _ = has_grounded;

    // Assign compacted reduced indices 0..n_phi_free for all free potential DOFs
    let mut rep_to_free = vec![usize::MAX; n_nodes];
    let mut n_phi_free = 0usize;
    for i in 0..n_nodes {
        if fixed_phi[i].is_none() {
            let r = rep_node[i];
            if rep_to_free[r] == usize::MAX {
                rep_to_free[r] = n_phi_free;
                n_phi_free += 1;
            }
        }
    }
    let node_phi_free: Vec<Option<usize>> = (0..n_nodes)
        .map(|i| {
            if fixed_phi[i].is_some() {
                None
            } else {
                Some(rep_to_free[rep_node[i]])
            }
        })
        .collect();

    // 2. Assemble K_uu (3N x 3N), full K_up (3N x N), full K_pp (N x N), plus reduced K_up_f & K_pp_ff
    let mut k_uu_b = TripletBuilder::with_capacity(n_dof, n_dof, n_elem * 256);
    let mut k_up_full_b = TripletBuilder::with_capacity(n_dof, n_nodes, n_elem * 96);
    let mut k_pp_full_b = TripletBuilder::with_capacity(n_nodes, n_nodes, n_elem * 48);
    let mut k_up_f_b = TripletBuilder::with_capacity(n_dof, n_phi_free.max(1), n_elem * 96);
    let mut k_pp_ff_b =
        TripletBuilder::with_capacity(n_phi_free.max(1), n_phi_free.max(1), n_elem * 48);
    let mut f_u_from_phi_d = vec![0.0; n_dof];
    let mut r_phi_from_d = vec![0.0; n_phi_free];
    let mut total_volume = 0.0;

    for elem in &mesh.elements {
        let en = elem.nodes();
        let m = en.len();
        let (gps, vol) = elem_quadrature_grads(elem, &mesh.nodes)?;
        total_volume += vol;

        let dim = 3 * m;
        let mut ke_uu = vec![0.0; dim * dim];
        let mut ke_up = vec![0.0; dim * m];
        let mut ke_pp = vec![0.0; m * m];

        for (wt, grads) in &gps {
            for a in 0..m {
                let ga = grads[a];
                // Columns of C^E * B_{u,a} (3 columns of length 6)
                let mut cb_a = [[0.0; 6]; 3];
                for c in 0..6 {
                    cb_a[0][c] = c_e[c][0] * ga[0] + c_e[c][3] * ga[1] + c_e[c][5] * ga[2];
                    cb_a[1][c] = c_e[c][1] * ga[1] + c_e[c][3] * ga[0] + c_e[c][4] * ga[2];
                    cb_a[2][c] = c_e[c][2] * ga[2] + c_e[c][4] * ga[1] + c_e[c][5] * ga[0];
                }
                for b in 0..m {
                    let gb = grads[b];
                    // K_uu(a, b) += wt * B_{u,b}^T * (C^E * B_{u,a}) -> symmetric
                    if b >= a {
                        for ca in 0..3 {
                            let col_v = bt_mul_vec6(gb, cb_a[ca]);
                            for rb in 0..3 {
                                let val = wt * col_v[rb];
                                ke_uu[(3 * a + ca) * dim + (3 * b + rb)] += val;
                                if a != b {
                                    ke_uu[(3 * b + rb) * dim + (3 * a + ca)] += val;
                                }
                            }
                        }
                    }
                    // K_up(a, b) += wt * B_{u,a}^T * e^T * B_{phi,b}
                    let mut et_gb = [0.0; 6];
                    for r in 0..6 {
                        et_gb[r] = e_mat[0][r] * gb[0] + e_mat[1][r] * gb[1] + e_mat[2][r] * gb[2];
                    }
                    let kup_vec = bt_mul_vec6(ga, et_gb);
                    for ra in 0..3 {
                        ke_up[(3 * a + ra) * m + b] += wt * kup_vec[ra];
                    }
                    // K_pp(a, b) += wt * ga^T * eps^S * gb
                    let eps_gb0 = eps_s[0][0] * gb[0] + eps_s[0][1] * gb[1] + eps_s[0][2] * gb[2];
                    let eps_gb1 = eps_s[1][0] * gb[0] + eps_s[1][1] * gb[1] + eps_s[1][2] * gb[2];
                    let eps_gb2 = eps_s[2][0] * gb[0] + eps_s[2][1] * gb[1] + eps_s[2][2] * gb[2];
                    ke_pp[a * m + b] += wt * (ga[0] * eps_gb0 + ga[1] * eps_gb1 + ga[2] * eps_gb2);
                }
            }
        }

        for (a, &na) in en.iter().enumerate() {
            for (b, &nb) in en.iter().enumerate() {
                for ra in 0..3 {
                    for cb in 0..3 {
                        let v = ke_uu[(3 * a + ra) * dim + (3 * b + cb)];
                        if v != 0.0 {
                            k_uu_b.add(3 * na + ra, 3 * nb + cb, v);
                        }
                    }
                }
                for ra in 0..3 {
                    let v = ke_up[(3 * a + ra) * m + b];
                    if v != 0.0 {
                        k_up_full_b.add(3 * na + ra, nb, v);
                        if let Some(pf_b) = node_phi_free[nb] {
                            k_up_f_b.add(3 * na + ra, pf_b, v);
                        } else if let Some(v_d) = fixed_phi[nb] {
                            f_u_from_phi_d[3 * na + ra] -= v * v_d;
                        }
                    }
                }
                let vp = ke_pp[a * m + b];
                if vp != 0.0 {
                    k_pp_full_b.add(na, nb, vp);
                    if let Some(pf_a) = node_phi_free[na] {
                        if let Some(pf_b) = node_phi_free[nb] {
                            k_pp_ff_b.add(pf_a, pf_b, vp);
                        } else if let Some(v_d) = fixed_phi[nb] {
                            r_phi_from_d[pf_a] -= vp * v_d;
                        }
                    }
                }
            }
        }
    }

    let mut k_uu_orig = k_uu_b.build_csr();
    let k_up_full = k_up_full_b.build_csr();
    let k_pp_full = k_pp_full_b.build_csr();
    let k_up_f_raw = k_up_f_b.build_csr();
    let k_pp_ff = k_pp_ff_b.build_csr();

    // Optional Winkler elastic foundations
    let (k_found, found_dofs, _) = assemble_foundation_stiffness(mesh, &problem.foundations)?;
    if !problem.foundations.is_empty() {
        k_uu_orig = k_uu_orig.add_scaled(1.0, &k_found, 1.0);
    }

    // Mechanical constraints (auto 3-2-1 isostatic pinning if completely unconstrained)
    let mut constraints = problem.constraints.clone();
    if constraints.is_empty() && problem.foundations.is_empty() {
        add_isostatic_321_pins(mesh, &mut constraints);
    }
    let mut fixed_u_map: Vec<Option<f64>> = vec![None; n_dof];
    for c in &constraints {
        if c.node >= n_nodes {
            return Err(VoigtError::inv("Piezo constraint node out of range"));
        }
        for ax in 0..3 {
            if c.mask[ax] {
                fixed_u_map[3 * c.node + ax] = Some(c.values[ax]);
            }
        }
    }
    let mut fixed_u_pairs = Vec::new();
    let mut fixed_u_dofs = Vec::new();
    for (dof, &val) in fixed_u_map.iter().enumerate() {
        if let Some(v) = val {
            fixed_u_pairs.push((dof, v));
            fixed_u_dofs.push(dof);
        }
    }
    let mut check_dofs = fixed_u_dofs.clone();
    check_dofs.extend_from_slice(&found_dofs);
    k_uu_orig.check_constraint_sufficiency(3, &check_dofs)?;

    let (f_ext, _) = assemble_structural_rhs(mesh, &problem.material, &problem.loads, None)?;
    let assembly_time_ms = t_asm.elapsed_ms();

    let t_solve = Timer::now();
    // 3. Build inner SPD electrical solver for K_pp_ff (reusing PreparedLinearSolver!)
    let phi_pre = if n_phi_free > 0 {
        let choice = if k_pp_ff.nrows <= 2000 {
            LinearSolverChoice::DirectLdlt
        } else {
            LinearSolverChoice::PcgIc0
        };
        Some(PreparedLinearSolver::build(&k_pp_ff, choice)?)
    } else {
        None
    };

    // Transpose K_up_f (n_phi_free x n_dof) with fixed mechanical rows zeroed so Schur acts cleanly on free u
    let mut k_up_f_free_b = TripletBuilder::with_capacity(n_dof, n_phi_free.max(1), k_up_f_raw.nnz());
    let mut k_pu_f_free_b = TripletBuilder::with_capacity(n_phi_free.max(1), n_dof, k_up_f_raw.nnz());
    let mut u_prescribed = vec![0.0; n_dof];
    let mut has_nz_u = false;
    for &(dof, v) in &fixed_u_pairs {
        u_prescribed[dof] = v;
        if v != 0.0 {
            has_nz_u = true;
        }
    }
    let mut r_phi_eff = r_phi_from_d;
    for r in 0..k_up_f_raw.nrows {
        for idx in k_up_f_raw.row_ptr[r]..k_up_f_raw.row_ptr[r + 1] {
            let c = k_up_f_raw.col_idx[idx];
            let v = k_up_f_raw.values[idx];
            if fixed_u_map[r].is_none() {
                k_up_f_free_b.add(r, c, v);
                k_pu_f_free_b.add(c, r, v);
            } else if has_nz_u && u_prescribed[r] != 0.0 {
                r_phi_eff[c] += v * u_prescribed[r];
            }
        }
    }
    let k_up_f = k_up_f_free_b.build_csr();
    let k_pu_f = k_pu_f_free_b.build_csr();

    // Pre-factor mechanical K_uu_bc ONCE via PreparedLinearSolver
    let mut k_uu_bc = k_uu_orig.clone();
    let mut rhs_eff: Vec<f64> = f_ext
        .iter()
        .zip(f_u_from_phi_d.iter())
        .map(|(&a, &b)| a + b)
        .collect();
    if let Some(ref ps) = phi_pre {
        let phi_from_d = solve_phi(&k_pp_ff, ps, &r_phi_eff)?;
        let kup_phi = k_up_f.mul_vec(&phi_from_d);
        for (dst, &v) in rhs_eff.iter_mut().zip(kup_phi.iter()) {
            *dst -= v;
        }
    }
    k_uu_bc.apply_dirichlet(&mut rhs_eff, &fixed_u_pairs);
    let mech_pre = PreparedLinearSolver::build(&k_uu_bc, problem.solver)?;

    // 4. Solve strictly SPD Schur-complement system K_eff * u = rhs_eff via Preconditioned CG
    let mut u = vec![0.0; n_dof];
    let mut schur_iters = 0usize;
    let mut rel_res = 0.0;
    if phi_pre.is_none() || k_up_f.nnz() == 0 {
        let (iters, rr, _) =
            mech_pre.solve(&k_uu_bc, &rhs_eff, &mut u, problem.pcg_tol, problem.pcg_max_iters)?;
        schur_iters = iters.max(1);
        rel_res = rr;
    } else if let Some(ref ps) = phi_pre {
        // Matrix-free SPD operator: A(v) = K_uu_bc * v + K_up_f * (K_pp_ff^-1 * (K_pu_f * v))
        let apply_keff = |v: &[f64]| -> Result<Vec<f64>> {
            let mut out = k_uu_bc.mul_vec(v);
            let q = k_pu_f.mul_vec(v);
            let phi_q = solve_phi(&k_pp_ff, ps, &q)?;
            let corr = k_up_f.mul_vec(&phi_q);
            for (dst, &c) in out.iter_mut().zip(corr.iter()) {
                *dst += c;
            }
            Ok(out)
        };
        let b_norm = norm2(&rhs_eff);
        if b_norm > 1e-30 {
            let mut r = rhs_eff.clone();
            let mut z = vec![0.0; n_dof];
            let _ = mech_pre.solve(&k_uu_bc, &r, &mut z, 1e-13, problem.pcg_max_iters)?;
            let mut p = z.clone();
            let mut rz_old = dot_slice(&r, &z);
            for iter in 1..=80 {
                schur_iters = iter;
                let ap = apply_keff(&p)?;
                let p_ap = dot_slice(&p, &ap);
                if p_ap <= 1e-30 {
                    break;
                }
                let alpha = rz_old / p_ap;
                for ((ui, ri), (&pi, &api)) in u
                    .iter_mut()
                    .zip(r.iter_mut())
                    .zip(p.iter().zip(ap.iter()))
                {
                    *ui += alpha * pi;
                    *ri -= alpha * api;
                }
                rel_res = norm2(&r) / b_norm;
                if rel_res <= problem.pcg_tol.max(1e-12) {
                    break;
                }
                z.fill(0.0);
                let _ = mech_pre.solve(&k_uu_bc, &r, &mut z, 1e-13, problem.pcg_max_iters)?;
                let rz_new = dot_slice(&r, &z);
                let beta = rz_new / rz_old.max(1e-30);
                for (pi, &zi) in p.iter_mut().zip(z.iter()) {
                    *pi = zi + beta * *pi;
                }
                rz_old = rz_new;
            }
        }
    }
    for &(dof, v) in &fixed_u_pairs {
        u[dof] = v;
    }

    // 5. Recover exact nodal electric potentials phi [V]
    let phi_free_sol = if let Some(ref ps) = phi_pre {
        let mut rhs_p = r_phi_eff;
        let kpu_u = k_pu_f.mul_vec(&u);
        for (dst, &v) in rhs_p.iter_mut().zip(kpu_u.iter()) {
            *dst += v;
        }
        solve_phi(&k_pp_ff, ps, &rhs_p)?
    } else {
        Vec::new()
    };
    let voltages_v: Vec<f64> = fixed_phi
        .iter()
        .zip(node_phi_free.iter())
        .map(|(&fp, &np)| {
            fp.or_else(|| np.map(|pf| phi_free_sol[pf])).unwrap_or(0.0)
        })
        .collect();
    let solve_time_ms = t_solve.elapsed_ms();

    // 6. Recover true piezoelectric Cauchy stresses (sigma = C^E * eps - e^T * E) & electric field E = -grad(phi)
    let mut elem_stresses = Vec::with_capacity(n_elem);
    let mut elem_vm = Vec::with_capacity(n_elem);
    let mut nodal_sum = vec![[0.0_f64; 6]; n_nodes];
    let mut nodal_cnt = vec![0usize; n_nodes];
    let mut max_e_field_v_m = 0.0_f64;

    for elem in &mesh.elements {
        let en = elem.nodes();
        let (gps, _) = elem_quadrature_grads(elem, &mesh.nodes)?;
        let mut s_acc = [0.0; 6];
        for (_, grads) in &gps {
            let mut eps = [0.0; 6];
            let mut grad_phi = [0.0; 3];
            for (a, &ni) in en.iter().enumerate() {
                let g = grads[a];
                let (ux, uy, uz) = (u[3 * ni], u[3 * ni + 1], u[3 * ni + 2]);
                eps[0] += g[0] * ux;
                eps[1] += g[1] * uy;
                eps[2] += g[2] * uz;
                eps[3] += g[1] * ux + g[0] * uy;
                eps[4] += g[2] * uy + g[1] * uz;
                eps[5] += g[2] * ux + g[0] * uz;
                let ph = voltages_v[ni];
                grad_phi[0] += g[0] * ph;
                grad_phi[1] += g[1] * ph;
                grad_phi[2] += g[2] * ph;
            }
            let ef = [-grad_phi[0], -grad_phi[1], -grad_phi[2]];
            let e_mag = (ef[0] * ef[0] + ef[1] * ef[1] + ef[2] * ef[2]).sqrt();
            max_e_field_v_m = max_e_field_v_m.max(e_mag);
            for r in 0..6 {
                let mut sr = 0.0;
                for c in 0..6 {
                    sr += c_e[r][c] * eps[c];
                }
                sr -= e_mat[0][r] * ef[0] + e_mat[1][r] * ef[1] + e_mat[2][r] * ef[2];
                s_acc[r] += sr;
            }
        }
        let inv_gp = 1.0 / gps.len().max(1) as f64;
        for v in &mut s_acc {
            *v *= inv_gp;
        }
        let st = StressTensor::from_voigt(s_acc);
        elem_vm.push(st.von_mises());
        elem_stresses.push(st);
        for &ni in en {
            for c in 0..6 {
                nodal_sum[ni][c] += s_acc[c];
            }
            nodal_cnt[ni] += 1;
        }
    }

    let mut nodal_stresses = Vec::with_capacity(n_nodes);
    let mut nodal_vm = Vec::with_capacity(n_nodes);
    let mut max_vm = 0.0_f64;
    let mut max_vm_node = 0usize;
    let mut max_p1 = f64::NEG_INFINITY;
    let mut min_p3 = f64::INFINITY;
    for (i, (ns, &cnt)) in nodal_sum.iter().zip(nodal_cnt.iter()).enumerate() {
        let inv = 1.0 / cnt.max(1) as f64;
        let st = StressTensor::from_voigt(ns.map(|v| v * inv));
        let vm = st.von_mises();
        if vm > max_vm {
            max_vm = vm;
            max_vm_node = i;
        }
        let ps = st.principal_stresses();
        max_p1 = max_p1.max(ps[0]);
        min_p3 = min_p3.min(ps[2]);
        nodal_vm.push(vm);
        nodal_stresses.push(st);
    }

    let mut displacements = Vec::with_capacity(n_nodes);
    let mut max_disp = 0.0_f64;
    let mut max_disp_node = 0usize;
    for (i, ch) in u.chunks_exact(3).enumerate() {
        let d = Vec3::new(ch[0], ch[1], ch[2]);
        let dm = d.norm();
        if dm > max_disp {
            max_disp = dm;
            max_disp_node = i;
        }
        displacements.push(d);
    }

    // 7. Exact coupled mechanical reactions R = K_uu*u + K_up*phi - F_ext & electrode charge Q = K_pp*phi - K_up^T*u
    let kuu_u = k_uu_orig.mul_vec(&u);
    let kup_phi = k_up_full.mul_vec(&voltages_v);
    let mut anchor_reactions = Vec::with_capacity(problem.reaction_groups.len());
    let mut blocked_force_n = 0.0_f64;
    for g in &problem.reaction_groups {
        let mut f_sum = Vec3::ZERO;
        let mut m_sum = Vec3::ZERO;
        let mut c_sum = Vec3::ZERO;
        for &ni in &g.nodes {
            let b = 3 * ni;
            let rf = Vec3::new(
                kuu_u[b] + kup_phi[b] - f_ext[b],
                kuu_u[b + 1] + kup_phi[b + 1] - f_ext[b + 1],
                kuu_u[b + 2] + kup_phi[b + 2] - f_ext[b + 2],
            );
            f_sum += rf;
            m_sum += mesh.nodes[ni].cross(rf);
            c_sum += mesh.nodes[ni];
        }
        blocked_force_n = blocked_force_n.max(f_sum.norm());
        anchor_reactions.push(AnchorReaction {
            anchor: g.name.clone(),
            node_count: g.nodes.len(),
            centroid_m: c_sum * (1.0 / g.nodes.len().max(1) as f64),
            force_n: f_sum,
            moment_nm: m_sum,
        });
    }

    // Nodal charge Q_i = (K_pp * phi - K_up^T * u)_i -> sum positive electrode charges
    let kpp_phi = k_pp_full.mul_vec(&voltages_v);
    let mut kpu_u_full = vec![0.0; n_nodes];
    for (r, &ur) in u.iter().enumerate().take(k_up_full.nrows) {
        if ur != 0.0 {
            let rng = k_up_full.row_ptr[r]..k_up_full.row_ptr[r + 1];
            for (&c, &v) in k_up_full.col_idx[rng.clone()]
                .iter()
                .zip(k_up_full.values[rng].iter())
            {
                kpu_u_full[c] += v * ur;
            }
        }
    }
    let mut q_pos = 0.0_f64;
    let mut q_neg = 0.0_f64;
    for ((&fp, &kp), &ku) in fixed_phi
        .iter()
        .zip(kpp_phi.iter())
        .zip(kpu_u_full.iter())
    {
        if fp.is_some() {
            let qi = kp - ku;
            if qi > 0.0 {
                q_pos += qi;
            } else {
                q_neg -= qi;
            }
        }
    }
    let total_charge_c = q_pos.max(q_neg);

    let v_min = voltages_v.iter().copied().fold(f64::INFINITY, f64::min);
    let v_max = voltages_v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let open_circuit_voltage_v = (v_max - v_min).max(0.0);
    let capacitance_f = if open_circuit_voltage_v > 1e-9 {
        total_charge_c / open_circuit_voltage_v
    } else {
        0.0
    };

    // Material longitudinal coupling factor k_eff = sqrt(d33^2 * E_3 / eps_33^T)
    let e3_mod = problem
        .material
        .orthotropic
        .map(|o| o.e3)
        .unwrap_or(problem.material.youngs_modulus);
    let k_eff_sq = (pz.d33 * pz.d33 * e3_mod / (pz.eps_r_33_t * VACUUM_PERMITTIVITY)).clamp(0.0, 0.999);
    let coupling_k_eff = k_eff_sq.sqrt();

    let max_electric_field_kv_mm = max_e_field_v_m * 1e-6;
    let depoling_limit_kv_mm = pz.depoling_field_v_m * 1e-6;
    let depoling_risk = max_electric_field_kv_mm > 0.7 * depoling_limit_kv_mm;

    let sy = problem.material.yield_strength;
    let min_safety_factor = if max_vm > 1e-3 {
        (sy / max_vm).min(999.0)
    } else {
        999.0
    };

    let compliance = dot_slice(&f_ext, &u).abs();
    let static_result = StaticResult {
        displacements,
        raw_u: u,
        max_displacement: max_disp,
        max_displacement_node: max_disp_node,
        nodal_stresses,
        nodal_von_mises: nodal_vm,
        element_stresses: elem_stresses,
        element_von_mises: elem_vm,
        max_von_mises: max_vm,
        max_von_mises_node: max_vm_node,
        max_von_mises_pos: mesh.nodes[max_vm_node],
        max_principal_stress: max_p1,
        min_principal_stress: min_p3,
        min_safety_factor,
        yield_ratio: max_vm / sy.max(1.0),
        nodal_tsai_wu: None,
        max_tsai_wu_index: None,
        min_tsai_wu_fos: None,
        zz_error_pct: 0.0,
        element_zz_error_pct: Vec::new(),
        contact_active_nodes: 0,
        contact_detached_nodes: 0,
        contact_iterations: 0,
        compliance,
        total_volume,
        total_mass_kg: total_volume * problem.material.density,
        applied_force_sum: Vec3::ZERO,
        reaction_force_sum: Vec3::ZERO,
        applied_moment_sum: Vec3::ZERO,
        reaction_moment_sum: Vec3::ZERO,
        anchor_reactions,
        material_regions: Vec::new(),
        assembly_time_ms,
        solve_time_ms,
        iterations: schur_iters,
        relative_residual: rel_res,
        solver_name: "Piezo Schur-PCG".into(),
    };

    Ok(PiezoResult {
        static_result,
        voltages_v,
        max_electric_field_kv_mm,
        depoling_limit_kv_mm,
        depoling_risk,
        poling_axis: problem.poling.as_str().into(),
        max_disp_um: max_disp * 1e6,
        open_circuit_voltage_v,
        blocked_force_n,
        total_charge_nc: total_charge_c * 1e9,
        capacitance_nf: capacitance_f * 1e9,
        coupling_k_eff,
        schur_iterations: schur_iters,
        total_time_ms: t_total.elapsed_ms(),
    })
}
