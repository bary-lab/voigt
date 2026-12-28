use crate::error::{Result, VoigtError};
use crate::material::Material;
use crate::math::{
    GAUSS_2_PTS, GAUSS_2_WTS, Mat3, StressTensor, Vec3, dense_cholesky_solve, tet_gauss_4,
    tet_gauss_11,
};
use crate::mesh::{Element, MeshQuality, VolumeMesh};

/// HEX8 reference corner coordinates in natural space [-1, 1]^3.
pub const HEX8_CORNERS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Evaluate HEX8 shape functions N_i(xi, eta, zeta) and derivatives dN/d(xi, eta, zeta).
#[inline]
pub fn hex8_shape(xi: f64, eta: f64, zeta: f64) -> ([f64; 8], [[f64; 3]; 8]) {
    let mut n = [0.0; 8];
    let mut dn = [[0.0; 3]; 8];
    for (i, &[si, ei, zi]) in HEX8_CORNERS.iter().enumerate() {
        let ax = 1.0 + si * xi;
        let ay = 1.0 + ei * eta;
        let az = 1.0 + zi * zeta;
        n[i] = 0.125 * ax * ay * az;
        dn[i] = [
            0.125 * si * ay * az,
            0.125 * ei * ax * az,
            0.125 * zi * ax * ay,
        ];
    }
    (n, dn)
}

/// Evaluate TET10 shape functions N_i(xi, eta, zeta) and natural derivatives dN/d(xi, eta, zeta).
/// Barycentric coordinates: L0 = 1 - xi - eta - zeta, L1 = xi, L2 = eta, L3 = zeta.
#[inline]
pub fn tet10_shape(xi: f64, eta: f64, zeta: f64) -> ([f64; 10], [[f64; 3]; 10]) {
    let l0 = 1.0 - xi - eta - zeta;
    let l1 = xi;
    let l2 = eta;
    let l3 = zeta;
    let n = [
        l0 * (2.0 * l0 - 1.0), // 0
        l1 * (2.0 * l1 - 1.0), // 1
        l2 * (2.0 * l2 - 1.0), // 2
        l3 * (2.0 * l3 - 1.0), // 3
        4.0 * l0 * l1,         // 4 (0-1)
        4.0 * l1 * l2,         // 5 (1-2)
        4.0 * l2 * l0,         // 6 (2-0)
        4.0 * l0 * l3,         // 7 (0-3)
        4.0 * l1 * l3,         // 8 (1-3)
        4.0 * l2 * l3,         // 9 (2-3)
    ];
    let dl0 = 4.0 * l0 - 1.0;
    let dn = [
        [-dl0, -dl0, -dl0],                                // 0
        [4.0 * l1 - 1.0, 0.0, 0.0],                        // 1
        [0.0, 4.0 * l2 - 1.0, 0.0],                        // 2
        [0.0, 0.0, 4.0 * l3 - 1.0],                        // 3
        [4.0 * (l0 - l1), -4.0 * l1, -4.0 * l1],           // 4
        [4.0 * l2, 4.0 * l1, 0.0],                         // 5
        [-4.0 * l2, 4.0 * (l0 - l2), -4.0 * l2],           // 6
        [-4.0 * l3, -4.0 * l3, 4.0 * (l0 - l3)],           // 7
        [4.0 * l3, 0.0, 4.0 * l1],                         // 8
        [0.0, 4.0 * l3, 4.0 * l2],                         // 9
    ];
    (n, dn)
}

/// Compute 3x3 Jacobian matrix J = [dx/dxi, dy/dxi, dz/dxi; dx/deta, ...; dx/dzeta, ...]
/// so that dN/d(xi,eta,zeta) = J * dN/d(x,y,z) => dN/d(x,y,z) = J^{-1} * dN/d(xi,eta,zeta).
#[inline]
pub(crate) fn jacobian_from_dn(coords: &[Vec3], dn: &[[f64; 3]]) -> Mat3 {
    let mut j = [[0.0; 3]; 3];
    for (p, d) in coords.iter().zip(dn.iter()) {
        j[0][0] += d[0] * p.x;
        j[0][1] += d[0] * p.y;
        j[0][2] += d[0] * p.z;
        j[1][0] += d[1] * p.x;
        j[1][1] += d[1] * p.y;
        j[1][2] += d[1] * p.z;
        j[2][0] += d[2] * p.x;
        j[2][1] += d[2] * p.y;
        j[2][2] += d[2] * p.z;
    }
    Mat3(j)
}

/// Accumulate `w * B^T * D * B` into a flat row-major symmetric element stiffness matrix `ke` (size (3*m) x (3*m))
/// for ANY general symmetric 6x6 constitutive matrix `d` (isotropic, 3D orthotropic, rotated anisotropic, or J2 tangent C^ep).
/// `grads` holds `[dN_a/dx, dN_a/dy, dN_a/dz]` for each shape function `a` (0..m, m <= 11).
#[inline]
pub(crate) fn accumulate_btdb(
    ke: &mut [f64],
    m: usize,
    grads: &[[f64; 3]],
    d: &[[f64; 6]; 6],
    weight: f64,
) {
    debug_assert!(m <= 11);
    let dim = 3 * m;
    // Precompute DB_b = D * B_b (6x3) for each shape function b in 0..m.
    // B_b = [ gx  0   0  ]
    //       [ 0   gy  0  ]
    //       [ 0   0   gz ]
    //       [ gy  gx  0  ]
    //       [ 0   gz  gy ]
    //       [ gz  0   gx ]
    let mut db = [[[0.0_f64; 3]; 6]; 11];
    for (b, &[gx, gy, gz]) in grads.iter().enumerate().take(m) {
        for r in 0..6 {
            let dr = &d[r];
            db[b][r][0] = dr[0] * gx + dr[3] * gy + dr[5] * gz;
            db[b][r][1] = dr[1] * gy + dr[3] * gx + dr[4] * gz;
            db[b][r][2] = dr[2] * gz + dr[4] * gy + dr[5] * gx;
        }
    }

    for (a, &[gax, gay, gaz]) in grads.iter().enumerate().take(m) {
        let r0 = 3 * a;
        for (b, dbb) in db.iter().enumerate().take(m).skip(a) {
            let c0 = 3 * b;
            let k00 = (gax * dbb[0][0] + gay * dbb[3][0] + gaz * dbb[5][0]) * weight;
            let k01 = (gax * dbb[0][1] + gay * dbb[3][1] + gaz * dbb[5][1]) * weight;
            let k02 = (gax * dbb[0][2] + gay * dbb[3][2] + gaz * dbb[5][2]) * weight;

            let k10 = (gay * dbb[1][0] + gax * dbb[3][0] + gaz * dbb[4][0]) * weight;
            let k11 = (gay * dbb[1][1] + gax * dbb[3][1] + gaz * dbb[4][1]) * weight;
            let k12 = (gay * dbb[1][2] + gax * dbb[3][2] + gaz * dbb[4][2]) * weight;

            let k20 = (gaz * dbb[2][0] + gay * dbb[4][0] + gax * dbb[5][0]) * weight;
            let k21 = (gaz * dbb[2][1] + gay * dbb[4][1] + gax * dbb[5][1]) * weight;
            let k22 = (gaz * dbb[2][2] + gay * dbb[4][2] + gax * dbb[5][2]) * weight;

            ke[r0 * dim + c0] += k00;
            ke[r0 * dim + c0 + 1] += k01;
            ke[r0 * dim + c0 + 2] += k02;
            ke[(r0 + 1) * dim + c0] += k10;
            ke[(r0 + 1) * dim + c0 + 1] += k11;
            ke[(r0 + 1) * dim + c0 + 2] += k12;
            ke[(r0 + 2) * dim + c0] += k20;
            ke[(r0 + 2) * dim + c0 + 1] += k21;
            ke[(r0 + 2) * dim + c0 + 2] += k22;

            if a != b {
                ke[c0 * dim + r0] += k00;
                ke[c0 * dim + r0 + 1] += k10;
                ke[c0 * dim + r0 + 2] += k20;
                ke[(c0 + 1) * dim + r0] += k01;
                ke[(c0 + 1) * dim + r0 + 1] += k11;
                ke[(c0 + 1) * dim + r0 + 2] += k21;
                ke[(c0 + 2) * dim + r0] += k02;
                ke[(c0 + 2) * dim + r0 + 1] += k12;
                ke[(c0 + 2) * dim + r0 + 2] += k22;
            }
        }
    }
}

/// Element stiffness matrix and volume result.
pub struct ElemStiffness {
    pub ke: Vec<f64>,
    pub dim: usize,
    pub volume: f64,
}

/// Compute element structural stiffness matrix K_e for TET4, TET10, or HEX8 (Wilson-Taylor C3D8I).
/// When `incompatible_modes` is true for HEX8, statically condenses the 9 Wilson-Taylor-Beresford
/// incompatible bubble modes to eliminate parasitic shear locking while passing the 3D patch test!
pub fn element_structural_stiffness(
    elem: &Element,
    nodes: &[Vec3],
    d: &[[f64; 6]; 6],
    incompatible_modes: bool,
) -> Result<ElemStiffness> {
    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn_ref = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let j = jacobian_from_dn(&p, &dn_ref);
            let Some((j_inv, det)) = j.inverse() else {
                return Err(VoigtError::mesh("Degenerate zero-volume TET4 element"));
            };
            if det <= 0.0 {
                return Err(VoigtError::Mesh(format!(
                    "Inverted TET4 element (det J = {det:.3e} <= 0)"
                )));
            }
            let vol = det / 6.0;
            let mut grads = [[0.0; 3]; 4];
            for i in 0..4 {
                grads[i] = j_inv.mul_vec(dn_ref[i]);
            }
            let mut ke = vec![0.0; 12 * 12];
            accumulate_btdb(&mut ke, 4, &grads, d, vol);
            Ok(ElemStiffness {
                ke,
                dim: 12,
                volume: vol,
            })
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            let mut ke = vec![0.0; 30 * 30];
            let mut vol = 0.0;
            for (gp, w) in tet_gauss_4() {
                let (_, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                let j = jacobian_from_dn(&p, &dn);
                let Some((j_inv, det)) = j.inverse() else {
                    return Err(VoigtError::mesh("Degenerate zero-Jacobian TET10 element"));
                };
                if det <= 0.0 {
                    return Err(VoigtError::Mesh(format!(
                        "Inverted TET10 element at Gauss point (det J = {det:.3e} <= 0)"
                    )));
                }
                let mut grads = [[0.0; 3]; 10];
                for i in 0..10 {
                    grads[i] = j_inv.mul_vec(dn[i]);
                }
                let wt = det * w;
                vol += wt;
                accumulate_btdb(&mut ke, 10, &grads, d, wt);
            }
            Ok(ElemStiffness {
                ke,
                dim: 30,
                volume: vol,
            })
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            if !incompatible_modes {
                let mut ke = vec![0.0; 24 * 24];
                let mut vol = 0.0;
                for &xi in &GAUSS_2_PTS {
                    for &eta in &GAUSS_2_PTS {
                        for &zeta in &GAUSS_2_PTS {
                            let (_, dn) = hex8_shape(xi, eta, zeta);
                            let j = jacobian_from_dn(&p, &dn);
                            let Some((j_inv, det)) = j.inverse() else {
                                return Err(VoigtError::mesh("Degenerate zero-Jacobian HEX8 element"));
                            };
                            if det <= 0.0 {
                                return Err(VoigtError::Mesh(format!(
                                    "Inverted HEX8 element (det J = {det:.3e} <= 0)"
                                )));
                            }
                            let mut grads = [[0.0; 3]; 8];
                            for i in 0..8 {
                                grads[i] = j_inv.mul_vec(dn[i]);
                            }
                            vol += det;
                            accumulate_btdb(&mut ke, 8, &grads, d, det);
                        }
                    }
                }
                return Ok(ElemStiffness {
                    ke,
                    dim: 24,
                    volume: vol,
                });
            }

            // Wilson-Taylor-Beresford C3D8I Incompatible Modes (Taylor et al. 1976):
            // 8 standard nodes + 3 incompatible bubble modes (1-xi^2, 1-eta^2, 1-zeta^2) = 11 shape funcs (33 DOFs).
            // Bubble gradients use J0^{-1} * (det(J0) / det(J)) so integral(B_a) = 0 -> exact 3D Patch Test!
            let (_, dn0) = hex8_shape(0.0, 0.0, 0.0);
            let j0 = jacobian_from_dn(&p, &dn0);
            let Some((j0_inv, det0)) = j0.inverse() else {
                return Err(VoigtError::mesh("Degenerate center Jacobian in HEX8 element"));
            };
            if det0 <= 0.0 {
                return Err(VoigtError::Mesh(format!(
                    "Inverted HEX8 element center (det J0 = {det0:.3e} <= 0)"
                )));
            }

            let mut k_full = vec![0.0; 33 * 33];
            let mut vol = 0.0;
            for (ix, &xi) in GAUSS_2_PTS.iter().enumerate() {
                for (iy, &eta) in GAUSS_2_PTS.iter().enumerate() {
                    for (iz, &zeta) in GAUSS_2_PTS.iter().enumerate() {
                        let w = GAUSS_2_WTS[ix] * GAUSS_2_WTS[iy] * GAUSS_2_WTS[iz];
                        let (_, dn) = hex8_shape(xi, eta, zeta);
                        let j = jacobian_from_dn(&p, &dn);
                        let Some((j_inv, det)) = j.inverse() else {
                            return Err(VoigtError::mesh("Degenerate HEX8 Gauss Jacobian"));
                        };
                        if det <= 0.0 {
                            return Err(VoigtError::Mesh(format!(
                                "Inverted HEX8 Gauss Jacobian (det J = {det:.3e} <= 0)"
                            )));
                        }
                        let mut grads = [[0.0; 3]; 11];
                        for i in 0..8 {
                            grads[i] = j_inv.mul_vec(dn[i]);
                        }
                        // Taylor-Beresford patch-test-consistent bubble gradients
                        let scale = det0 / det;
                        let dm = [[-2.0 * xi, 0.0, 0.0], [0.0, -2.0 * eta, 0.0], [0.0, 0.0, -2.0 * zeta]];
                        for b in 0..3 {
                            let g = j0_inv.mul_vec(dm[b]);
                            grads[8 + b] = [g[0] * scale, g[1] * scale, g[2] * scale];
                        }
                        let wt = det * w;
                        vol += wt;
                        accumulate_btdb(&mut k_full, 11, &grads, d, wt);
                    }
                }
            }

            // Static condensation: K_eff = K_uu - K_ua * K_aa^{-1} * K_au
            let mut k_aa = vec![0.0; 9 * 9];
            for i in 0..9 {
                for j in 0..9 {
                    k_aa[i * 9 + j] = k_full[(24 + i) * 33 + (24 + j)];
                }
            }
            let mut ke = vec![0.0; 24 * 24];
            for i in 0..24 {
                for j in 0..24 {
                    ke[i * 24 + j] = k_full[i * 33 + j];
                }
            }

            // Solve K_aa * X = K_au column by column (24 columns)
            let mut rhs_col = [0.0; 9];
            for col in 0..24 {
                for i in 0..9 {
                    rhs_col[i] = k_full[(24 + i) * 33 + col];
                }
                if let Some(x_col) = dense_cholesky_solve(9, &k_aa, &rhs_col) {
                    for row in 0..24 {
                        let mut sub = 0.0;
                        for k in 0..9 {
                            sub += k_full[row * 33 + (24 + k)] * x_col[k];
                        }
                        ke[row * 24 + col] -= sub;
                    }
                }
            }

            // Symmetrize floating-point rounding residuals
            for i in 0..24 {
                for j in (i + 1)..24 {
                    let avg = 0.5 * (ke[i * 24 + j] + ke[j * 24 + i]);
                    ke[i * 24 + j] = avg;
                    ke[j * 24 + i] = avg;
                }
            }

            Ok(ElemStiffness {
                ke,
                dim: 24,
                volume: vol,
            })
        }
    }
}

/// Compute element structural thermal load vector f_th = integral(B^T * D * eps_th) dV
/// where eps_th = alpha * (T - T_ref) * [1, 1, 1, 0, 0, 0]^T. Works for isotropic and orthotropic D!
pub fn element_thermal_load(
    elem: &Element,
    nodes: &[Vec3],
    mat: &Material,
    nodal_delta_t: &[f64],
) -> Result<Vec<f64>> {
    let d = mat.elasticity_matrix_voigt();
    let alpha = mat.thermal_expansion;
    let s_unit: [f64; 6] = std::array::from_fn(|r| (d[r][0] + d[r][1] + d[r][2]) * alpha);
    element_scalar_stress_load(elem, nodes, s_unit, nodal_delta_t)
}

/// Compute Biot poroelastic volumetric pore-pressure load f_pore = integral(B^T * (alpha_B * p * m)) dV.
pub fn element_pore_pressure_load(
    elem: &Element,
    nodes: &[Vec3],
    biot_alpha: f64,
    nodal_pressure_pa: &[f64],
) -> Result<Vec<f64>> {
    element_scalar_stress_load(
        elem,
        nodes,
        [biot_alpha, biot_alpha, biot_alpha, 0.0, 0.0, 0.0],
        nodal_pressure_pa,
    )
}

#[inline(never)]
fn element_scalar_stress_load(
    elem: &Element,
    nodes: &[Vec3],
    s_unit: [f64; 6],
    nodal_scalar: &[f64],
) -> Result<Vec<f64>> {
    let accum_bts = |f: &mut [f64], i: usize, g: [f64; 3], scale: f64| {
        f[3 * i] += (g[0] * s_unit[0] + g[1] * s_unit[3] + g[2] * s_unit[5]) * scale;
        f[3 * i + 1] += (g[1] * s_unit[1] + g[0] * s_unit[3] + g[2] * s_unit[4]) * scale;
        f[3 * i + 2] += (g[2] * s_unit[2] + g[1] * s_unit[4] + g[0] * s_unit[5]) * scale;
    };
    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn_ref = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let (j_inv, det) = jacobian_from_dn(&p, &dn_ref)
                .inverse()
                .ok_or_else(|| VoigtError::mesh("Degenerate TET4 in scalar stress load"))?;
            let vol = det / 6.0;
            let avg =
                0.25 * (nodal_scalar[n[0]] + nodal_scalar[n[1]] + nodal_scalar[n[2]] + nodal_scalar[n[3]]);
            let scale = avg * vol;
            let mut f = vec![0.0; 12];
            for (i, dn) in dn_ref.iter().enumerate() {
                accum_bts(&mut f, i, j_inv.mul_vec(*dn), scale);
            }
            Ok(f)
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            let mut f = vec![0.0; 30];
            for (gp, w) in tet_gauss_4() {
                let (sf, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                let (j_inv, det) = jacobian_from_dn(&p, &dn)
                    .inverse()
                    .ok_or_else(|| VoigtError::mesh("Degenerate TET10 in scalar stress load"))?;
                let mut val = 0.0;
                for (&sfi, &ni) in sf.iter().zip(n.iter()) {
                    val += sfi * nodal_scalar[ni];
                }
                let scale = val * det * w;
                for (i, dnv) in dn.iter().enumerate() {
                    accum_bts(&mut f, i, j_inv.mul_vec(*dnv), scale);
                }
            }
            Ok(f)
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            let mut f = vec![0.0; 24];
            for &xi in &GAUSS_2_PTS {
                for &eta in &GAUSS_2_PTS {
                    for &zeta in &GAUSS_2_PTS {
                        let (sf, dn) = hex8_shape(xi, eta, zeta);
                        let (j_inv, det) = jacobian_from_dn(&p, &dn)
                            .inverse()
                            .ok_or_else(|| {
                                VoigtError::mesh("Degenerate HEX8 in scalar stress load")
                            })?;
                        let mut val = 0.0;
                        for (&sfi, &ni) in sf.iter().zip(n.iter()) {
                            val += sfi * nodal_scalar[ni];
                        }
                        let scale = val * det;
                        for (i, dnv) in dn.iter().enumerate() {
                            accum_bts(&mut f, i, j_inv.mul_vec(*dnv), scale);
                        }
                    }
                }
            }
            Ok(f)
        }
    }
}

/// Compute element consistent and/or lumped structural mass matrix (3 DOF per node) and gravity vector.
/// Returns `(mass_matrix_flat_or_diag, is_lumped, volume)`.
pub fn element_structural_mass(
    elem: &Element,
    nodes: &[Vec3],
    rho: f64,
    lumped: bool,
) -> Result<(Vec<f64>, f64)> {
    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn_ref = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let det = jacobian_from_dn(&p, &dn_ref).det();
            if det <= 0.0 {
                return Err(VoigtError::mesh("Invalid TET4 volume in mass matrix"));
            }
            let vol = det / 6.0;
            let mass = rho * vol;
            if lumped {
                return Ok((vec![0.25 * mass; 12], vol));
            }
            let mut m = vec![0.0; 12 * 12];
            for a in 0..4 {
                for b in 0..4 {
                    let c = if a == b { mass / 10.0 } else { mass / 20.0 };
                    for d in 0..3 {
                        m[(3 * a + d) * 12 + (3 * b + d)] = c;
                    }
                }
            }
            Ok((m, vol))
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            let mut m_scalar = [[0.0; 10]; 10];
            let mut vol = 0.0;
            for (gp, w) in tet_gauss_11() {
                let (sf, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                let det = jacobian_from_dn(&p, &dn).det();
                if det <= 0.0 {
                    return Err(VoigtError::mesh("Invalid TET10 Jacobian in mass matrix"));
                }
                let wt = rho * det * w;
                vol += det * w;
                for a in 0..10 {
                    for b in 0..10 {
                        m_scalar[a][b] += wt * sf[a] * sf[b];
                    }
                }
            }
            if lumped {
                // HRZ (Hinton-Rock-Zienkiewicz) positive diagonal scaling for quadratic TET10
                let total_mass = rho * vol;
                let diag_sum: f64 = (0..10).map(|i| m_scalar[i][i].max(0.0)).sum();
                let scale = if diag_sum > 1e-30 {
                    total_mass / diag_sum
                } else {
                    0.0
                };
                let mut diag = vec![0.0; 30];
                for i in 0..10 {
                    let mi = m_scalar[i][i].max(0.0) * scale;
                    diag[3 * i] = mi;
                    diag[3 * i + 1] = mi;
                    diag[3 * i + 2] = mi;
                }
                return Ok((diag, vol));
            }
            let mut m = vec![0.0; 30 * 30];
            for a in 0..10 {
                for b in 0..10 {
                    let val = m_scalar[a][b];
                    for d in 0..3 {
                        m[(3 * a + d) * 30 + (3 * b + d)] = val;
                    }
                }
            }
            Ok((m, vol))
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            let mut m_scalar = [[0.0; 8]; 8];
            let mut vol = 0.0;
            for &xi in &GAUSS_2_PTS {
                for &eta in &GAUSS_2_PTS {
                    for &zeta in &GAUSS_2_PTS {
                        let (sf, dn) = hex8_shape(xi, eta, zeta);
                        let det = jacobian_from_dn(&p, &dn).det();
                        if det <= 0.0 {
                            return Err(VoigtError::mesh("Invalid HEX8 Jacobian in mass matrix"));
                        }
                        let wt = rho * det;
                        vol += det;
                        for a in 0..8 {
                            for b in 0..8 {
                                m_scalar[a][b] += wt * sf[a] * sf[b];
                            }
                        }
                    }
                }
            }
            if lumped {
                let mut diag = vec![0.0; 24];
                for a in 0..8 {
                    let row_sum: f64 = m_scalar[a].iter().sum();
                    diag[3 * a] = row_sum;
                    diag[3 * a + 1] = row_sum;
                    diag[3 * a + 2] = row_sum;
                }
                return Ok((diag, vol));
            }
            let mut m = vec![0.0; 24 * 24];
            for a in 0..8 {
                for b in 0..8 {
                    let val = m_scalar[a][b];
                    for d in 0..3 {
                        m[(3 * a + d) * 24 + (3 * b + d)] = val;
                    }
                }
            }
            Ok((m, vol))
        }
    }
}

/// Compute consistent element nodal centrifugal body force vector `f_c = int N^T * rho * omega^2 * r_perp dOmega`
/// where `r_perp = (x - origin) - ((x - origin) . axis_hat) * axis_hat` (outward radial direction).
/// Exact for linear displacement fields across TET4 (4-pt), TET10 (11-pt), and HEX8 (2x2x2 Gauss).
pub fn element_centrifugal_load(
    elem: &Element,
    nodes: &[Vec3],
    rho: f64,
    omega_rad_s: f64,
    axis: Vec3,
    origin: Vec3,
) -> Result<Vec<f64>> {
    let a_hat = axis.normalized();
    if a_hat.norm() < 0.5 {
        return Err(VoigtError::inv("Centrifugal rotation axis must be non-zero"));
    }
    let coeff = rho * omega_rad_s * omega_rad_s;
    let body_at = |x: Vec3| -> Vec3 {
        let r = x - origin;
        let r_perp = r - a_hat * r.dot(a_hat);
        r_perp * coeff
    };

    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn_ref = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let det = jacobian_from_dn(&p, &dn_ref).det();
            if det <= 0.0 {
                return Err(VoigtError::mesh("Invalid TET4 Jacobian in centrifugal load"));
            }
            let mut f = vec![0.0; 12];
            for (gp, w) in tet_gauss_4() {
                let sf = [1.0 - gp[0] - gp[1] - gp[2], gp[0], gp[1], gp[2]];
                let mut x = Vec3::ZERO;
                for (&s, &pi) in sf.iter().zip(p.iter()) {
                    x += pi * s;
                }
                let b = body_at(x);
                let wt = det * w;
                for (a, &sa) in sf.iter().enumerate() {
                    let s_wt = sa * wt;
                    f[3 * a] += s_wt * b.x;
                    f[3 * a + 1] += s_wt * b.y;
                    f[3 * a + 2] += s_wt * b.z;
                }
            }
            Ok(f)
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            let mut f = vec![0.0; 30];
            for (gp, w) in tet_gauss_11() {
                let (sf, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                let det = jacobian_from_dn(&p, &dn).det();
                if det <= 0.0 {
                    return Err(VoigtError::mesh("Invalid TET10 Jacobian in centrifugal load"));
                }
                let mut x = Vec3::ZERO;
                for (&s, &pi) in sf.iter().zip(p.iter()) {
                    x += pi * s;
                }
                let b = body_at(x);
                let wt = det * w;
                for (a, &sa) in sf.iter().enumerate() {
                    let s_wt = sa * wt;
                    f[3 * a] += s_wt * b.x;
                    f[3 * a + 1] += s_wt * b.y;
                    f[3 * a + 2] += s_wt * b.z;
                }
            }
            Ok(f)
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            let mut f = vec![0.0; 24];
            for &xi in &GAUSS_2_PTS {
                for &eta in &GAUSS_2_PTS {
                    for &zeta in &GAUSS_2_PTS {
                        let (sf, dn) = hex8_shape(xi, eta, zeta);
                        let det = jacobian_from_dn(&p, &dn).det();
                        if det <= 0.0 {
                            return Err(VoigtError::mesh("Invalid HEX8 Jacobian in centrifugal load"));
                        }
                        let mut x = Vec3::ZERO;
                        for (&s, &pi) in sf.iter().zip(p.iter()) {
                            x += pi * s;
                        }
                        let b = body_at(x);
                        for (a, &sa) in sf.iter().enumerate() {
                            let s_wt = sa * det;
                            f[3 * a] += s_wt * b.x;
                            f[3 * a + 1] += s_wt * b.y;
                            f[3 * a + 2] += s_wt * b.z;
                        }
                    }
                }
            }
            Ok(f)
        }
    }
}

/// Compute element scalar thermal conductivity matrix K_th and capacitance matrix C_th (1 DOF per node)
/// with isotropic conductivity `k_cond`.
pub fn element_thermal_matrices(
    elem: &Element,
    nodes: &[Vec3],
    k_cond: f64,
    rho_cp: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    let k_iso = [[k_cond, 0.0, 0.0], [0.0, k_cond, 0.0], [0.0, 0.0, k_cond]];
    element_thermal_matrices_aniso(elem, nodes, &k_iso, rho_cp)
}

/// Compute element scalar thermal conductivity matrix K_th = int B^T K B dV and capacitance matrix C_th
/// with full 3x3 symmetric orthotropic/rotated conductivity tensor `k_tensor` [W/(m*K)].
pub fn element_thermal_matrices_aniso(
    elem: &Element,
    nodes: &[Vec3],
    k_tensor: &[[f64; 3]; 3],
    rho_cp: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    let gkg = |ga: [f64; 3], gb: [f64; 3]| -> f64 {
        let kb0 = k_tensor[0][0] * gb[0] + k_tensor[0][1] * gb[1] + k_tensor[0][2] * gb[2];
        let kb1 = k_tensor[1][0] * gb[0] + k_tensor[1][1] * gb[1] + k_tensor[1][2] * gb[2];
        let kb2 = k_tensor[2][0] * gb[0] + k_tensor[2][1] * gb[1] + k_tensor[2][2] * gb[2];
        ga[0] * kb0 + ga[1] * kb1 + ga[2] * kb2
    };
    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn_ref = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let (j_inv, det) = jacobian_from_dn(&p, &dn_ref)
                .inverse()
                .ok_or_else(|| VoigtError::mesh("Degenerate TET4 in thermal solve"))?;
            if det <= 0.0 {
                return Err(VoigtError::mesh("Inverted TET4 in thermal solve"));
            }
            let vol = det / 6.0;
            let mut grads = [[0.0; 3]; 4];
            for i in 0..4 {
                grads[i] = j_inv.mul_vec(dn_ref[i]);
            }
            let mut kth = vec![0.0; 16];
            let mut cth = vec![0.0; 16];
            let cap = rho_cp * vol;
            for a in 0..4 {
                for b in 0..4 {
                    kth[a * 4 + b] = vol * gkg(grads[a], grads[b]);
                    cth[a * 4 + b] = if a == b { cap / 10.0 } else { cap / 20.0 };
                }
            }
            Ok((kth, cth, vol))
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            let mut kth = vec![0.0; 100];
            let mut cth = vec![0.0; 100];
            let mut vol = 0.0;
            for (gp, w) in tet_gauss_4() {
                let (sf, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                let (j_inv, det) = jacobian_from_dn(&p, &dn)
                    .inverse()
                    .ok_or_else(|| VoigtError::mesh("Degenerate TET10 in thermal solve"))?;
                if det <= 0.0 {
                    return Err(VoigtError::mesh("Inverted TET10 in thermal solve"));
                }
                let wt = det * w;
                vol += wt;
                let mut grads = [[0.0; 3]; 10];
                for i in 0..10 {
                    grads[i] = j_inv.mul_vec(dn[i]);
                }
                for a in 0..10 {
                    for b in 0..10 {
                        kth[a * 10 + b] += wt * gkg(grads[a], grads[b]);
                        cth[a * 10 + b] += rho_cp * wt * sf[a] * sf[b];
                    }
                }
            }
            Ok((kth, cth, vol))
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            let mut kth = vec![0.0; 64];
            let mut cth = vec![0.0; 64];
            let mut vol = 0.0;
            for &xi in &GAUSS_2_PTS {
                for &eta in &GAUSS_2_PTS {
                    for &zeta in &GAUSS_2_PTS {
                        let (sf, dn) = hex8_shape(xi, eta, zeta);
                        let (j_inv, det) = jacobian_from_dn(&p, &dn)
                            .inverse()
                            .ok_or_else(|| {
                                VoigtError::mesh("Degenerate HEX8 in thermal solve")
                            })?;
                        if det <= 0.0 {
                            return Err(VoigtError::mesh("Inverted HEX8 in thermal solve"));
                        }
                        vol += det;
                        let mut grads = [[0.0; 3]; 8];
                        for i in 0..8 {
                            grads[i] = j_inv.mul_vec(dn[i]);
                        }
                        for a in 0..8 {
                            for b in 0..8 {
                                kth[a * 8 + b] += det * gkg(grads[a], grads[b]);
                                cth[a * 8 + b] += rho_cp * det * sf[a] * sf[b];
                            }
                        }
                    }
                }
            }
            Ok((kth, cth, vol))
        }
    }
}

/// Compute maximum spatial scalar gradient magnitude `max ||grad T||` [degC/m] across all elements.
pub fn compute_max_scalar_gradient(mesh: &VolumeMesh, field: &[f64]) -> f64 {
    let mut max_g = 0.0_f64;
    for elem in &mesh.elements {
        let g = match *elem {
            Element::Tet4(n) => {
                let p = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                ];
                let dn = [
                    [-1.0, -1.0, -1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ];
                if let Some((j_inv, _)) = jacobian_from_dn(&p, &dn).inverse() {
                    let mut gr = [0.0; 3];
                    for i in 0..4 {
                        let gi = j_inv.mul_vec(dn[i]);
                        let ti = field[n[i]];
                        gr[0] += gi[0] * ti;
                        gr[1] += gi[1] * ti;
                        gr[2] += gi[2] * ti;
                    }
                    (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]).sqrt()
                } else {
                    0.0
                }
            }
            Element::Tet10(n) => {
                let p: [Vec3; 10] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let (_, dn) = tet10_shape(0.25, 0.25, 0.25);
                if let Some((j_inv, _)) = jacobian_from_dn(&p, &dn).inverse() {
                    let mut gr = [0.0; 3];
                    for i in 0..10 {
                        let gi = j_inv.mul_vec(dn[i]);
                        let ti = field[n[i]];
                        gr[0] += gi[0] * ti;
                        gr[1] += gi[1] * ti;
                        gr[2] += gi[2] * ti;
                    }
                    (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]).sqrt()
                } else {
                    0.0
                }
            }
            Element::Hex8(n) => {
                let p: [Vec3; 8] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let mut emax = 0.0_f64;
                for &xi in &GAUSS_2_PTS {
                    for &eta in &GAUSS_2_PTS {
                        for &zeta in &GAUSS_2_PTS {
                            let (_, dn) = hex8_shape(xi, eta, zeta);
                            if let Some((j_inv, _)) = jacobian_from_dn(&p, &dn).inverse() {
                                let mut gr = [0.0; 3];
                                for i in 0..8 {
                                    let gi = j_inv.mul_vec(dn[i]);
                                    let ti = field[n[i]];
                                    gr[0] += gi[0] * ti;
                                    gr[1] += gi[1] * ti;
                                    gr[2] += gi[2] * ti;
                                }
                                emax = emax.max(
                                    (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]).sqrt(),
                                );
                            }
                        }
                    }
                }
                emax
            }
        };
        max_g = max_g.max(g);
    }
    max_g
}

/// Consistent nodal scalar load vector `q_a = int_Omega N_a * q_vol dOmega` for uniform element source `q_vol`.
/// Exact for TET4, quadratic TET10 (4-pt Gauss), and HEX8 (2x2x2 Gauss).
pub fn element_scalar_volumetric_load(
    elem: &Element,
    nodes: &[Vec3],
    q_vol: f64,
) -> Result<(Vec<f64>, f64)> {
    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn_ref = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let det = jacobian_from_dn(&p, &dn_ref).det();
            if det <= 0.0 {
                return Err(VoigtError::mesh("Invalid TET4 Jacobian in volumetric scalar load"));
            }
            let vol = det / 6.0;
            let q_each = 0.25 * q_vol * vol;
            Ok((vec![q_each; 4], vol))
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            let mut f = vec![0.0; 10];
            let mut vol = 0.0;
            for (gp, w) in tet_gauss_4() {
                let (sf, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                let det = jacobian_from_dn(&p, &dn).det();
                if det <= 0.0 {
                    return Err(VoigtError::mesh("Invalid TET10 Jacobian in volumetric scalar load"));
                }
                let wt = det * w;
                vol += wt;
                for (dst, &s) in f.iter_mut().zip(sf.iter()) {
                    *dst += s * q_vol * wt;
                }
            }
            Ok((f, vol))
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            let mut f = vec![0.0; 8];
            let mut vol = 0.0;
            for &xi in &GAUSS_2_PTS {
                for &eta in &GAUSS_2_PTS {
                    for &zeta in &GAUSS_2_PTS {
                        let (sf, dn) = hex8_shape(xi, eta, zeta);
                        let det = jacobian_from_dn(&p, &dn).det();
                        if det <= 0.0 {
                            return Err(VoigtError::mesh("Invalid HEX8 Jacobian in volumetric scalar load"));
                        }
                        vol += det;
                        for (dst, &s) in f.iter_mut().zip(sf.iter()) {
                            *dst += s * q_vol * det;
                        }
                    }
                }
            }
            Ok((f, vol))
        }
    }
}

/// Evaluate element volume-averaged electric field `E = -grad(V)`, exact Gauss-integrated
/// Joule heating power `P_e = int sigma_e * ||grad(V)||^2 dV`, and element volume `V_e`.
pub fn element_electric_field_and_joule(
    elem: &Element,
    nodes: &[Vec3],
    voltages: &[f64],
    sigma_e: f64,
) -> Result<(Vec3, f64, f64)> {
    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn_ref = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let (j_inv, det) = jacobian_from_dn(&p, &dn_ref)
                .inverse()
                .ok_or_else(|| VoigtError::mesh("Degenerate TET4 in electric solve"))?;
            if det <= 0.0 {
                return Err(VoigtError::mesh("Inverted TET4 in electric solve"));
            }
            let vol = det / 6.0;
            let mut grad_v = Vec3::ZERO;
            for (&ni, &dn) in n.iter().zip(dn_ref.iter()) {
                let g = j_inv.mul_vec(dn);
                let v = voltages[ni];
                grad_v += Vec3::new(g[0] * v, g[1] * v, g[2] * v);
            }
            let e_field = grad_v * -1.0;
            let power = sigma_e * grad_v.norm_sq() * vol;
            Ok((e_field, power, vol))
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            let mut e_sum = Vec3::ZERO;
            let mut power = 0.0;
            let mut vol = 0.0;
            for (gp, w) in tet_gauss_4() {
                let (_, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                let (j_inv, det) = jacobian_from_dn(&p, &dn)
                    .inverse()
                    .ok_or_else(|| VoigtError::mesh("Degenerate TET10 in electric solve"))?;
                if det <= 0.0 {
                    return Err(VoigtError::mesh("Inverted TET10 in electric solve"));
                }
                let wt = det * w;
                vol += wt;
                let mut grad_v = Vec3::ZERO;
                for (&ni, &dni) in n.iter().zip(dn.iter()) {
                    let g = j_inv.mul_vec(dni);
                    let v = voltages[ni];
                    grad_v += Vec3::new(g[0] * v, g[1] * v, g[2] * v);
                }
                e_sum += grad_v * (-wt);
                power += sigma_e * grad_v.norm_sq() * wt;
            }
            Ok((e_sum * (1.0 / vol.max(1e-30)), power, vol))
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            let mut e_sum = Vec3::ZERO;
            let mut power = 0.0;
            let mut vol = 0.0;
            for &xi in &GAUSS_2_PTS {
                for &eta in &GAUSS_2_PTS {
                    for &zeta in &GAUSS_2_PTS {
                        let (_, dn) = hex8_shape(xi, eta, zeta);
                        let (j_inv, det) = jacobian_from_dn(&p, &dn)
                            .inverse()
                            .ok_or_else(|| {
                                VoigtError::mesh("Degenerate HEX8 in electric solve")
                            })?;
                        if det <= 0.0 {
                            return Err(VoigtError::mesh("Inverted HEX8 in electric solve"));
                        }
                        vol += det;
                        let mut grad_v = Vec3::ZERO;
                        for (&ni, &dni) in n.iter().zip(dn.iter()) {
                            let g = j_inv.mul_vec(dni);
                            let v = voltages[ni];
                            grad_v += Vec3::new(g[0] * v, g[1] * v, g[2] * v);
                        }
                        e_sum += grad_v * (-det);
                        power += sigma_e * grad_v.norm_sq() * det;
                    }
                }
            }
            Ok((e_sum * (1.0 / vol.max(1e-30)), power, vol))
        }
    }
}

/// Evaluate strain [exx, eyy, ezz, gxy, gyz, gzx] from nodal displacements `u` and shape gradients.
#[inline]
pub(crate) fn eval_strain(grads: &[[f64; 3]], elem_nodes: &[usize], u: &[f64]) -> [f64; 6] {
    let mut eps = [0.0; 6];
    for (&ni, g) in elem_nodes.iter().zip(grads.iter()) {
        let ux = u[3 * ni];
        let uy = u[3 * ni + 1];
        let uz = u[3 * ni + 2];
        eps[0] += g[0] * ux;
        eps[1] += g[1] * uy;
        eps[2] += g[2] * uz;
        eps[3] += g[1] * ux + g[0] * uy;
        eps[4] += g[2] * uy + g[1] * uz;
        eps[5] += g[2] * ux + g[0] * uz;
    }
    eps
}

#[inline]
fn stress_from_strain(d: &[[f64; 6]; 6], eps: [f64; 6], thermal_eps: f64) -> StressTensor {
    let e_mech = [
        eps[0] - thermal_eps,
        eps[1] - thermal_eps,
        eps[2] - thermal_eps,
        eps[3],
        eps[4],
        eps[5],
    ];
    let mut s = [0.0; 6];
    for i in 0..6 {
        let mut sum = 0.0;
        for j in 0..6 {
            sum += d[i][j] * e_mech[j];
        }
        s[i] = sum;
    }
    StressTensor::from_voigt(s)
}

/// Recover element-centroid Cauchy stress AND per-node extrapolated/evaluated stresses for nodal averaging!
/// For HEX8 with incompatible modes, recovers internal bubble DOFs `a = -K_aa^{-1} K_au u_e`
/// before computing bending stress so surface bending stress is exact!
pub fn element_stress_recovery(
    elem: &Element,
    nodes: &[Vec3],
    mat: &Material,
    d: &[[f64; 6]; 6],
    u: &[f64],
    nodal_delta_t: Option<&[f64]>,
    incompatible_modes: bool,
) -> Result<(StressTensor, Vec<StressTensor>, f64)> {
    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn_ref = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let (j_inv, det) = jacobian_from_dn(&p, &dn_ref)
                .inverse()
                .ok_or_else(|| VoigtError::mesh("Degenerate TET4 in stress recovery"))?;
            let vol = det / 6.0;
            let mut grads = [[0.0; 3]; 4];
            for i in 0..4 {
                grads[i] = j_inv.mul_vec(dn_ref[i]);
            }
            let eps = eval_strain(&grads, &n, u);
            let dt = nodal_delta_t
                .map(|t| 0.25 * (t[n[0]] + t[n[1]] + t[n[2]] + t[n[3]]))
                .unwrap_or(0.0);
            let s = stress_from_strain(d, eps, mat.thermal_expansion * dt);
            Ok((s, vec![s; 4], vol))
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            // Centroid stress at (0.25, 0.25, 0.25)
            let (sf_c, dn_c) = tet10_shape(0.25, 0.25, 0.25);
            let (j_inv_c, det_c) = jacobian_from_dn(&p, &dn_c)
                .inverse()
                .ok_or_else(|| VoigtError::mesh("Degenerate TET10 in stress recovery"))?;
            let mut grads_c = [[0.0; 3]; 10];
            for i in 0..10 {
                grads_c[i] = j_inv_c.mul_vec(dn_c[i]);
            }
            let dt_c = nodal_delta_t
                .map(|t| (0..10).map(|i| sf_c[i] * t[n[i]]).sum())
                .unwrap_or(0.0);
            let center_stress =
                stress_from_strain(d, eval_strain(&grads_c, &n, u), mat.thermal_expansion * dt_c);

            // Evaluate directly at all 10 nodal reference coordinates (exact for quadratic fields!)
            let ref_pts: [[f64; 3]; 10] = [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 0.5],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ];
            let mut nodal_s = Vec::with_capacity(10);
            for (idx, pt) in ref_pts.iter().enumerate() {
                let (_, dn) = tet10_shape(pt[0], pt[1], pt[2]);
                if let Some((j_inv, _)) = jacobian_from_dn(&p, &dn).inverse() {
                    let mut grads = [[0.0; 3]; 10];
                    for i in 0..10 {
                        grads[i] = j_inv.mul_vec(dn[i]);
                    }
                    let dt = nodal_delta_t.map(|t| t[n[idx]]).unwrap_or(0.0);
                    nodal_s.push(stress_from_strain(
                        d,
                        eval_strain(&grads, &n, u),
                        mat.thermal_expansion * dt,
                    ));
                } else {
                    nodal_s.push(center_stress);
                }
            }
            let vol = det_c.abs() / 6.0;
            Ok((center_stress, nodal_s, vol))
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            let (_, dn0) = hex8_shape(0.0, 0.0, 0.0);
            let (j0_inv, det0) = jacobian_from_dn(&p, &dn0)
                .inverse()
                .ok_or_else(|| VoigtError::mesh("Degenerate HEX8 in stress recovery"))?;

            // Recover internal incompatible DOFs `a` if enabled
            let mut a_dofs = [0.0; 9];
            if incompatible_modes {
                let mut k_full = vec![0.0; 33 * 33];
                for &xi in &GAUSS_2_PTS {
                    for &eta in &GAUSS_2_PTS {
                        for &zeta in &GAUSS_2_PTS {
                            let (_, dn) = hex8_shape(xi, eta, zeta);
                            if let Some((j_inv, det)) = jacobian_from_dn(&p, &dn).inverse() {
                                let mut grads = [[0.0; 3]; 11];
                                for i in 0..8 {
                                    grads[i] = j_inv.mul_vec(dn[i]);
                                }
                                let scale = det0 / det;
                                let dm = [
                                    [-2.0 * xi, 0.0, 0.0],
                                    [0.0, -2.0 * eta, 0.0],
                                    [0.0, 0.0, -2.0 * zeta],
                                ];
                                for b in 0..3 {
                                    let g = j0_inv.mul_vec(dm[b]);
                                    grads[8 + b] = [g[0] * scale, g[1] * scale, g[2] * scale];
                                }
                                accumulate_btdb(&mut k_full, 11, &grads, d, det);
                            }
                        }
                    }
                }
                let mut k_aa = vec![0.0; 9 * 9];
                let mut rhs = [0.0; 9];
                for i in 0..9 {
                    for j in 0..9 {
                        k_aa[i * 9 + j] = k_full[(24 + i) * 33 + (24 + j)];
                    }
                    let mut sum = 0.0;
                    for c in 0..8 {
                        let base = 3 * c;
                        sum += k_full[(24 + i) * 33 + base] * u[3 * n[c]]
                            + k_full[(24 + i) * 33 + base + 1] * u[3 * n[c] + 1]
                            + k_full[(24 + i) * 33 + base + 2] * u[3 * n[c] + 2];
                    }
                    rhs[i] = -sum;
                }
                if let Some(sol) = dense_cholesky_solve(9, &k_aa, &rhs) {
                    a_dofs.copy_from_slice(&sol);
                }
            }

            // Evaluate stress at the 8 Gauss points, then trilinearly extrapolate to the 8 corners
            // (exact superconvergent Gauss-point extrapolation by factor sqrt(3)!)
            let mut gp_stresses = [[0.0; 6]; 8];
            let mut center_voigt = [0.0; 6];
            let mut vol = 0.0;
            for (g_idx, &[si, ei, zi]) in HEX8_CORNERS.iter().enumerate() {
                let xi = si * GAUSS_2_PTS[1];
                let eta = ei * GAUSS_2_PTS[1];
                let zeta = zi * GAUSS_2_PTS[1];
                let (sf, dn) = hex8_shape(xi, eta, zeta);
                let (j_inv, det) = jacobian_from_dn(&p, &dn)
                    .inverse()
                    .unwrap_or((j0_inv, det0));
                vol += det.abs();
                let mut grads = [[0.0; 3]; 8];
                for i in 0..8 {
                    grads[i] = j_inv.mul_vec(dn[i]);
                }
                let mut eps = eval_strain(&grads, &n, u);
                if incompatible_modes {
                    let scale = det0 / det;
                    let dm = [
                        [-2.0 * xi, 0.0, 0.0],
                        [0.0, -2.0 * eta, 0.0],
                        [0.0, 0.0, -2.0 * zeta],
                    ];
                    for b in 0..3 {
                        let g = j0_inv.mul_vec(dm[b]);
                        let gx = g[0] * scale;
                        let gy = g[1] * scale;
                        let gz = g[2] * scale;
                        let ax = a_dofs[3 * b];
                        let ay = a_dofs[3 * b + 1];
                        let az = a_dofs[3 * b + 2];
                        eps[0] += gx * ax;
                        eps[1] += gy * ay;
                        eps[2] += gz * az;
                        eps[3] += gy * ax + gx * ay;
                        eps[4] += gz * ay + gy * az;
                        eps[5] += gz * ax + gx * az;
                    }
                }
                let dt = nodal_delta_t
                    .map(|t| (0..8).map(|i| sf[i] * t[n[i]]).sum())
                    .unwrap_or(0.0);
                let st = stress_from_strain(d, eps, mat.thermal_expansion * dt);
                gp_stresses[g_idx] = st.voigt;
                for (cv, &sv) in center_voigt.iter_mut().zip(st.voigt.iter()) {
                    *cv += 0.125 * sv;
                }
            }

            // Extrapolate Gauss stresses to corners using natural coordinates ±sqrt(3)
            let s3 = 3.0_f64.sqrt();
            let mut nodal_s = Vec::with_capacity(8);
            for &[ci, ce, cz] in &HEX8_CORNERS {
                let (weights, _) = hex8_shape(ci * s3, ce * s3, cz * s3);
                let mut v = [0.0; 6];
                for g in 0..8 {
                    for k in 0..6 {
                        v[k] += weights[g] * gp_stresses[g][k];
                    }
                }
                nodal_s.push(StressTensor::from_voigt(v));
            }
            Ok((StressTensor::from_voigt(center_voigt), nodal_s, vol))
        }
    }
}

/// Evaluate full volumetric mesh quality (Jacobians, scaled Jacobians, aspect ratios, degenerate count).
pub fn audit_mesh_quality(mesh: &VolumeMesh) -> MeshQuality {
    let mut total_vol = 0.0;
    let mut min_jac = f64::INFINITY;
    let mut min_scaled_jac = f64::INFINITY;
    let mut sum_scaled_jac = 0.0;
    let mut max_ar = 1.0_f64;
    let mut degen = 0usize;

    for elem in &mesh.elements {
        match *elem {
            Element::Tet4(n) => {
                let p = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                ];
                let e1 = p[1] - p[0];
                let e2 = p[2] - p[0];
                let e3 = p[3] - p[0];
                let det = e1.cross(e2).dot(e3);
                let vol = det / 6.0;
                min_jac = min_jac.min(det);
                if det <= 1e-24 {
                    degen += 1;
                } else {
                    total_vol += vol;
                }
                let edges = [
                    e1.norm(),
                    e2.norm(),
                    e3.norm(),
                    (p[2] - p[1]).norm(),
                    (p[3] - p[1]).norm(),
                    (p[3] - p[2]).norm(),
                ];
                let lmin = edges.iter().copied().fold(f64::INFINITY, f64::min);
                let lmax = edges.iter().copied().fold(0.0_f64, f64::max);
                if lmin > 1e-18 {
                    max_ar = max_ar.max(lmax / lmin);
                }
                let denom = (e1.norm() * e2.norm() * e3.norm()).max(1e-30);
                // Regular tet has det / (l^3) = sqrt(2)/2 ≈ 0.7071 -> normalize by sqrt(2)/2
                let sj = (det / denom / (0.5 * 2.0_f64.sqrt())).clamp(-1.0, 1.0);
                min_scaled_jac = min_scaled_jac.min(sj);
                sum_scaled_jac += sj;
            }
            Element::Tet10(n) => {
                let p: [Vec3; 10] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let mut elem_min_det = f64::INFINITY;
                let mut elem_vol = 0.0;
                for (gp, w) in tet_gauss_4() {
                    let (_, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                    let det = jacobian_from_dn(&p, &dn).det();
                    elem_min_det = elem_min_det.min(det);
                    elem_vol += det * w;
                }
                min_jac = min_jac.min(elem_min_det);
                if elem_min_det <= 1e-24 {
                    degen += 1;
                } else {
                    total_vol += elem_vol;
                }
                let e1 = p[1] - p[0];
                let e2 = p[2] - p[0];
                let e3 = p[3] - p[0];
                let denom = (e1.norm() * e2.norm() * e3.norm()).max(1e-30);
                let sj = (elem_min_det / denom / (0.5 * 2.0_f64.sqrt())).clamp(-1.0, 1.0);
                min_scaled_jac = min_scaled_jac.min(sj);
                sum_scaled_jac += sj;
            }
            Element::Hex8(n) => {
                let p: [Vec3; 8] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let mut elem_min_det = f64::INFINITY;
                let mut elem_min_sj = 1.0_f64;
                let mut elem_vol = 0.0;
                for &xi in &GAUSS_2_PTS {
                    for &eta in &GAUSS_2_PTS {
                        for &zeta in &GAUSS_2_PTS {
                            let (_, dn) = hex8_shape(xi, eta, zeta);
                            let j = jacobian_from_dn(&p, &dn);
                            let det = j.det();
                            elem_min_det = elem_min_det.min(det);
                            elem_vol += det;
                            let r0 = Vec3::from_array(j.0[0]).norm();
                            let r1 = Vec3::from_array(j.0[1]).norm();
                            let r2 = Vec3::from_array(j.0[2]).norm();
                            let denom = (r0 * r1 * r2).max(1e-30);
                            elem_min_sj = elem_min_sj.min((det / denom).clamp(-1.0, 1.0));
                        }
                    }
                }
                min_jac = min_jac.min(elem_min_det);
                if elem_min_det <= 1e-24 {
                    degen += 1;
                } else {
                    total_vol += elem_vol;
                }
                let lx = (p[1] - p[0]).norm();
                let ly = (p[3] - p[0]).norm();
                let lz = (p[4] - p[0]).norm();
                let lmin = lx.min(ly).min(lz);
                let lmax = lx.max(ly).max(lz);
                if lmin > 1e-18 {
                    max_ar = max_ar.max(lmax / lmin);
                }
                min_scaled_jac = min_scaled_jac.min(elem_min_sj);
                sum_scaled_jac += elem_min_sj;
            }
        }
    }

    let n_elem = mesh.num_elements();
    MeshQuality {
        num_nodes: mesh.num_nodes(),
        num_elements: n_elem,
        num_surface_faces: mesh.surface_faces.len(),
        structural_dofs: mesh.num_nodes() * 3,
        thermal_dofs: mesh.num_nodes(),
        total_volume: total_vol,
        min_jacobian: if n_elem > 0 { min_jac } else { 0.0 },
        min_scaled_jacobian: if n_elem > 0 { min_scaled_jac } else { 0.0 },
        avg_scaled_jacobian: if n_elem > 0 {
            sum_scaled_jac / n_elem as f64
        } else {
            0.0
        },
        max_aspect_ratio: max_ar,
        degenerate_elements: degen,
        bbox: mesh.bbox(),
    }
}

/// Compute element geometric stiffness matrix K_G (for linear buckling K * phi = -lambda * K_G * phi)
/// from initial Cauchy stress tensor `sigma`.
pub fn element_geometric_stiffness(
    elem: &Element,
    nodes: &[Vec3],
    sigma: &StressTensor,
) -> Result<Vec<f64>> {
    let [sxx, syy, szz, txy, tyz, tzx] = sigma.voigt;
    let s_mat = [[sxx, txy, tzx], [txy, syy, tyz], [tzx, tyz, szz]];

    let accumulate_kg = |kg: &mut [f64], m: usize, grads: &[[f64; 3]], wt: f64| {
        let dim = 3 * m;
        for a in 0..m {
            let ga = grads[a];
            let s_ga = [
                s_mat[0][0] * ga[0] + s_mat[0][1] * ga[1] + s_mat[0][2] * ga[2],
                s_mat[1][0] * ga[0] + s_mat[1][1] * ga[1] + s_mat[1][2] * ga[2],
                s_mat[2][0] * ga[0] + s_mat[2][1] * ga[1] + s_mat[2][2] * ga[2],
            ];
            for b in a..m {
                let gb = grads[b];
                let val = (gb[0] * s_ga[0] + gb[1] * s_ga[1] + gb[2] * s_ga[2]) * wt;
                for d in 0..3 {
                    kg[(3 * a + d) * dim + (3 * b + d)] += val;
                    if a != b {
                        kg[(3 * b + d) * dim + (3 * a + d)] += val;
                    }
                }
            }
        }
    };

    match *elem {
        Element::Tet4(n) => {
            let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
            let dn_ref = [
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let (j_inv, det) = jacobian_from_dn(&p, &dn_ref)
                .inverse()
                .ok_or_else(|| VoigtError::mesh("Degenerate TET4 in K_G"))?;
            let mut grads = [[0.0; 3]; 4];
            for i in 0..4 {
                grads[i] = j_inv.mul_vec(dn_ref[i]);
            }
            let mut kg = vec![0.0; 12 * 12];
            accumulate_kg(&mut kg, 4, &grads, det / 6.0);
            Ok(kg)
        }
        Element::Tet10(n) => {
            let p: [Vec3; 10] = std::array::from_fn(|i| nodes[n[i]]);
            let mut kg = vec![0.0; 30 * 30];
            for (gp, w) in tet_gauss_4() {
                let (_, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                let (j_inv, det) = jacobian_from_dn(&p, &dn)
                    .inverse()
                    .ok_or_else(|| VoigtError::mesh("Degenerate TET10 in K_G"))?;
                let mut grads = [[0.0; 3]; 10];
                for i in 0..10 {
                    grads[i] = j_inv.mul_vec(dn[i]);
                }
                accumulate_kg(&mut kg, 10, &grads, det * w);
            }
            Ok(kg)
        }
        Element::Hex8(n) => {
            let p: [Vec3; 8] = std::array::from_fn(|i| nodes[n[i]]);
            let mut kg = vec![0.0; 24 * 24];
            for &xi in &GAUSS_2_PTS {
                for &eta in &GAUSS_2_PTS {
                    for &zeta in &GAUSS_2_PTS {
                        let (_, dn) = hex8_shape(xi, eta, zeta);
                        let (j_inv, det) = jacobian_from_dn(&p, &dn)
                            .inverse()
                            .ok_or_else(|| VoigtError::mesh("Degenerate HEX8 in K_G"))?;
                        let mut grads = [[0.0; 3]; 8];
                        for i in 0..8 {
                            grads[i] = j_inv.mul_vec(dn[i]);
                        }
                        accumulate_kg(&mut kg, 8, &grads, det);
                    }
                }
            }
            Ok(kg)
        }
    }
}

/// Evaluate quadratic form v^T * S * v for a 6-component Voigt stress vector and 6x6 compliance S.
#[inline]
fn energy_density_voigt(v: &[f64; 6], s: &[[f64; 6]; 6]) -> f64 {
    let mut sum = 0.0;
    for i in 0..6 {
        let mut row = 0.0;
        for j in 0..6 {
            row += s[i][j] * v[j];
        }
        sum += v[i] * row;
    }
    sum.max(0.0)
}

/// Zienkiewicz-Zhu (ZZ) Superconvergent Patch / Nodal-Averaging Stress Energy-Norm Error Estimator.
/// Integrates ||sigma* - sigma_h||_E over all elements using exact compliance S = D^{-1} (isotropic or orthotropic).
/// Returns `(global_eta_pct, element_eta_pct)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_zz_error_estimator(
    mesh: &VolumeMesh,
    mat: &Material,
    d: &[[f64; 6]; 6],
    u: &[f64],
    nodal_stresses: &[StressTensor],
    nodal_delta_t: Option<&[f64]>,
    incompatible_modes: bool,
    scale_per_elem: Option<&[f64]>,
) -> Result<(f64, Vec<f64>)> {
    let n_elem = mesh.num_elements();
    let mut elem_e_sq = vec![0.0; n_elem];
    let mut total_e_sq = 0.0;
    let mut total_u_sq = 0.0;

    let multi = mesh.is_multi_material();
    let d_table: Vec<[[f64; 6]; 6]> = if multi {
        mesh.materials
            .iter()
            .map(Material::elasticity_matrix_voigt)
            .collect()
    } else {
        vec![*d]
    };
    let s_table: Vec<[[f64; 6]; 6]> = if multi {
        mesh.materials
            .iter()
            .map(Material::compliance_matrix_voigt)
            .collect()
    } else {
        vec![mat.compliance_matrix_voigt()]
    };

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let scale = scale_per_elem.map(|s| s[ei]).unwrap_or(1.0);
        if scale <= 1e-12 {
            continue;
        }
        let mat_e = mesh.material_for_element(ei, mat);
        let mid = if multi {
            mesh.material_index_for_element(ei)
        } else {
            0
        };
        let d_e = &d_table[mid];
        let s_comp = &s_table[mid];
        let inv_scale = 1.0 / scale;
        let mut e_sq = 0.0;
        let mut u_sq = 0.0;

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
                if let Some((j_inv, det)) = jacobian_from_dn(&p, &dn_ref).inverse() {
                    let mut grads = [[0.0; 3]; 4];
                    for i in 0..4 {
                        grads[i] = j_inv.mul_vec(dn_ref[i]);
                    }
                    let eps = eval_strain(&grads, &n, u);
                    let dt = nodal_delta_t
                        .map(|t| 0.25 * (t[n[0]] + t[n[1]] + t[n[2]] + t[n[3]]))
                        .unwrap_or(0.0);
                    let sh = stress_from_strain(d_e, eps, mat_e.thermal_expansion * dt)
                        .voigt
                        .map(|v| v * scale);
                    // Integrate linear sigma* over tet using 4-pt Gauss quadrature
                    for (gp, w) in tet_gauss_4() {
                        let l = [1.0 - gp[0] - gp[1] - gp[2], gp[0], gp[1], gp[2]];
                        let mut s_star = [0.0; 6];
                        for a in 0..4 {
                            for (dst, &sv) in s_star.iter_mut().zip(nodal_stresses[n[a]].voigt.iter())
                            {
                                *dst += l[a] * sv;
                            }
                        }
                        let diff: [f64; 6] = std::array::from_fn(|k| s_star[k] - sh[k]);
                        let wt = det.abs() * w * inv_scale;
                        e_sq += wt * energy_density_voigt(&diff, s_comp);
                        u_sq += wt * energy_density_voigt(&sh, s_comp);
                    }
                }
            }
            Element::Tet10(n) => {
                let p: [Vec3; 10] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                for (gp, w) in tet_gauss_4() {
                    let (sf, dn) = tet10_shape(gp[0], gp[1], gp[2]);
                    if let Some((j_inv, det)) = jacobian_from_dn(&p, &dn).inverse() {
                        let mut grads = [[0.0; 3]; 10];
                        for i in 0..10 {
                            grads[i] = j_inv.mul_vec(dn[i]);
                        }
                        let dt = nodal_delta_t
                            .map(|t| (0..10).map(|i| sf[i] * t[n[i]]).sum())
                            .unwrap_or(0.0);
                        let sh = stress_from_strain(
                            d_e,
                            eval_strain(&grads, &n, u),
                            mat_e.thermal_expansion * dt,
                        )
                        .voigt
                        .map(|v| v * scale);
                        let mut s_star = [0.0; 6];
                        for a in 0..10 {
                            for (dst, &sv) in s_star.iter_mut().zip(nodal_stresses[n[a]].voigt.iter())
                            {
                                *dst += sf[a] * sv;
                            }
                        }
                        let diff: [f64; 6] = std::array::from_fn(|k| s_star[k] - sh[k]);
                        let wt = det.abs() * w * inv_scale;
                        e_sq += wt * energy_density_voigt(&diff, s_comp);
                        u_sq += wt * energy_density_voigt(&sh, s_comp);
                    }
                }
            }
            Element::Hex8(n) => {
                let p: [Vec3; 8] = std::array::from_fn(|i| mesh.nodes[n[i]]);
                let (_, dn0) = hex8_shape(0.0, 0.0, 0.0);
                let Some((j0_inv, det0)) = jacobian_from_dn(&p, &dn0).inverse() else {
                    continue;
                };
                let mut a_dofs = [0.0; 9];
                if incompatible_modes {
                    let mut k_full = vec![0.0; 33 * 33];
                    for &xi in &GAUSS_2_PTS {
                        for &eta in &GAUSS_2_PTS {
                            for &zeta in &GAUSS_2_PTS {
                                let (_, dn) = hex8_shape(xi, eta, zeta);
                                if let Some((j_inv, det)) = jacobian_from_dn(&p, &dn).inverse() {
                                    let mut grads = [[0.0; 3]; 11];
                                    for i in 0..8 {
                                        grads[i] = j_inv.mul_vec(dn[i]);
                                    }
                                    let sc = det0 / det;
                                    let dm = [
                                        [-2.0 * xi, 0.0, 0.0],
                                        [0.0, -2.0 * eta, 0.0],
                                        [0.0, 0.0, -2.0 * zeta],
                                    ];
                                    for b in 0..3 {
                                        let g = j0_inv.mul_vec(dm[b]);
                                        grads[8 + b] = [g[0] * sc, g[1] * sc, g[2] * sc];
                                    }
                                    accumulate_btdb(&mut k_full, 11, &grads, d_e, det);
                                }
                            }
                        }
                    }
                    let mut k_aa = vec![0.0; 9 * 9];
                    let mut rhs = [0.0; 9];
                    for i in 0..9 {
                        for j in 0..9 {
                            k_aa[i * 9 + j] = k_full[(24 + i) * 33 + (24 + j)];
                        }
                        let mut sum = 0.0;
                        for c in 0..8 {
                            let base = 3 * c;
                            sum += k_full[(24 + i) * 33 + base] * u[3 * n[c]]
                                + k_full[(24 + i) * 33 + base + 1] * u[3 * n[c] + 1]
                                + k_full[(24 + i) * 33 + base + 2] * u[3 * n[c] + 2];
                        }
                        rhs[i] = -sum;
                    }
                    if let Some(sol) = dense_cholesky_solve(9, &k_aa, &rhs) {
                        a_dofs.copy_from_slice(&sol);
                    }
                }

                for &[si, ei_s, zi] in &HEX8_CORNERS {
                    let xi = si * GAUSS_2_PTS[1];
                    let eta = ei_s * GAUSS_2_PTS[1];
                    let zeta = zi * GAUSS_2_PTS[1];
                    let (sf, dn) = hex8_shape(xi, eta, zeta);
                    let (j_inv, det) = jacobian_from_dn(&p, &dn)
                        .inverse()
                        .unwrap_or((j0_inv, det0));
                    let mut grads = [[0.0; 3]; 8];
                    for i in 0..8 {
                        grads[i] = j_inv.mul_vec(dn[i]);
                    }
                    let mut eps = eval_strain(&grads, &n, u);
                    if incompatible_modes {
                        let sc = det0 / det;
                        let dm = [
                            [-2.0 * xi, 0.0, 0.0],
                            [0.0, -2.0 * eta, 0.0],
                            [0.0, 0.0, -2.0 * zeta],
                        ];
                        for b in 0..3 {
                            let g = j0_inv.mul_vec(dm[b]);
                            let gx = g[0] * sc;
                            let gy = g[1] * sc;
                            let gz = g[2] * sc;
                            let ax = a_dofs[3 * b];
                            let ay = a_dofs[3 * b + 1];
                            let az = a_dofs[3 * b + 2];
                            eps[0] += gx * ax;
                            eps[1] += gy * ay;
                            eps[2] += gz * az;
                            eps[3] += gy * ax + gx * ay;
                            eps[4] += gz * ay + gy * az;
                            eps[5] += gz * ax + gx * az;
                        }
                    }
                    let dt = nodal_delta_t
                        .map(|t| (0..8).map(|i| sf[i] * t[n[i]]).sum())
                        .unwrap_or(0.0);
                    let sh = stress_from_strain(d_e, eps, mat_e.thermal_expansion * dt)
                        .voigt
                        .map(|v| v * scale);
                    let mut s_star = [0.0; 6];
                    for a in 0..8 {
                        for (dst, &sv) in s_star.iter_mut().zip(nodal_stresses[n[a]].voigt.iter()) {
                            *dst += sf[a] * sv;
                        }
                    }
                    let diff: [f64; 6] = std::array::from_fn(|k| s_star[k] - sh[k]);
                    let wt = det.abs() * inv_scale;
                    e_sq += wt * energy_density_voigt(&diff, s_comp);
                    u_sq += wt * energy_density_voigt(&sh, s_comp);
                }
            }
        }
        elem_e_sq[ei] = e_sq;
        total_e_sq += e_sq;
        total_u_sq += u_sq;
    }

    let denom_sq = total_u_sq + total_e_sq;
    if denom_sq <= 1e-30 {
        return Ok((0.0, vec![0.0; n_elem]));
    }
    let global_eta_pct = (total_e_sq / denom_sq).sqrt() * 100.0;
    let avg_elem_u = (denom_sq / n_elem.max(1) as f64).max(1e-30);
    let elem_eta_pct = elem_e_sq
        .into_iter()
        .map(|es| (es / avg_elem_u).sqrt() * 100.0)
        .collect();
    Ok((global_eta_pct, elem_eta_pct))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::lookup_material;

    #[test]
    fn test_element_rigid_body_nullspace() {
        let mat = lookup_material("Al6061_T6").unwrap();
        let d = mat.elasticity_matrix_voigt();

        // Check HEX8 C3D8I rigid translation gives K*u = 0
        let hex_mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.1, 0.2, 0.3), 1, 1, 1);
        let st = element_structural_stiffness(&hex_mesh.elements[0], &hex_mesh.nodes, &d, true)
            .unwrap();
        assert!((st.volume - 0.006).abs() < 1e-12);
        // Rigid translation u = [1, 2, 3, 1, 2, 3, ...]
        let u: Vec<f64> = (0..8).flat_map(|_| [1.0, 2.0, 3.0]).collect();
        for r in 0..24 {
            let mut sum = 0.0;
            for (c, &uc) in u.iter().enumerate() {
                sum += st.ke[r * 24 + c] * uc;
            }
            assert!(sum.abs() < 1e-3, "rigid body residual too high: {sum}");
        }

        // Check TET10 rigid translation gives K*u = 0
        let tet10_mesh =
            VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(0.1, 0.1, 0.1), 1, 1, 1);
        let st10 =
            element_structural_stiffness(&tet10_mesh.elements[0], &tet10_mesh.nodes, &d, true)
                .unwrap();
        let u10: Vec<f64> = (0..10).flat_map(|_| [0.5, -1.0, 2.0]).collect();
        for r in 0..30 {
            let mut sum = 0.0;
            for (c, &uc) in u10.iter().enumerate() {
                sum += st10.ke[r * 30 + c] * uc;
            }
            assert!(sum.abs() < 1e-3, "TET10 rigid body residual: {sum}");
        }
    }

    #[test]
    fn test_mesh_quality_audit() {
        let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(2.0, 1.0, 0.5), 4, 2, 2);
        let q = audit_mesh_quality(&mesh);
        assert_eq!(q.degenerate_elements, 0);
        assert!((q.total_volume - 1.0).abs() < 1e-12);
        assert!((q.min_scaled_jacobian - 1.0).abs() < 1e-12);
    }
}
