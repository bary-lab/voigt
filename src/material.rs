use crate::error::{Result, VoigtError};
use crate::math::{Mat3, StressTensor};

/// Full 3D orthotropic elastic constants in principal material axes (1, 2, 3), SI units [Pa].
#[derive(Debug, Clone, Copy)]
pub struct OrthotropicElastic {
    /// Longitudinal / fiber modulus E1 [Pa]
    pub e1: f64,
    /// Transverse in-plane modulus E2 [Pa]
    pub e2: f64,
    /// Through-thickness / build-Z modulus E3 [Pa]
    pub e3: f64,
    /// Major Poisson's ratio nu_12 (-eps_2 / eps_1 under uniaxial sigma_1)
    pub nu12: f64,
    /// Transverse Poisson's ratio nu_23 (-eps_3 / eps_2 under uniaxial sigma_2)
    pub nu23: f64,
    /// Out-of-plane Poisson's ratio nu_13 (-eps_3 / eps_1 under uniaxial sigma_1)
    pub nu13: f64,
    /// In-plane shear modulus G12 [Pa]
    pub g12: f64,
    /// Transverse shear modulus G23 [Pa]
    pub g23: f64,
    /// Interlaminar shear modulus G13 [Pa]
    pub g13: f64,
}

impl OrthotropicElastic {
    /// Build 3x3 symmetric compliance submatrix S_normal for [s11, s22, s33].
    #[inline]
    pub fn compliance_normal_3x3(&self) -> Mat3 {
        let s11 = 1.0 / self.e1;
        let s22 = 1.0 / self.e2;
        let s33 = 1.0 / self.e3;
        let s12 = -self.nu12 / self.e1;
        let s23 = -self.nu23 / self.e2;
        let s13 = -self.nu13 / self.e1;
        Mat3([[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]])
    }

    /// Validate thermodynamic positive-definiteness of the 3D orthotropic compliance tensor.
    pub fn validate(&self, mat_id: &str) -> Result<()> {
        let pos_vals = [self.e1, self.e2, self.e3, self.g12, self.g23, self.g13];
        if pos_vals.iter().any(|&v| !(v.is_finite() && v > 0.0)) {
            return Err(VoigtError::InvalidInput(format!(
                "Material '{mat_id}' orthotropic moduli (E1..E3, G12..G13) must be positive finite"
            )));
        }
        let nus = [self.nu12, self.nu23, self.nu13];
        if nus.iter().any(|&v| !v.is_finite()) {
            return Err(VoigtError::InvalidInput(format!(
                "Material '{mat_id}' orthotropic Poisson ratios must be finite"
            )));
        }
        let nu21 = self.nu12 * (self.e2 / self.e1);
        let nu32 = self.nu23 * (self.e3 / self.e2);
        let nu31 = self.nu13 * (self.e3 / self.e1);
        let c12 = 1.0 - self.nu12 * nu21;
        let c23 = 1.0 - self.nu23 * nu32;
        let c13 = 1.0 - self.nu13 * nu31;
        let delta =
            1.0 - self.nu12 * nu21 - self.nu23 * nu32 - self.nu13 * nu31 - 2.0 * nu21 * nu32 * self.nu13;
        if !(c12 > 1e-6 && c23 > 1e-6 && c13 > 1e-6 && delta > 1e-6) {
            return Err(VoigtError::InvalidInput(format!(
                "Material '{mat_id}' orthotropic compliance violates thermodynamic positive-definiteness (delta={delta:.4e})"
            )));
        }
        Ok(())
    }

    /// Local 6x6 stiffness matrix C_local in principal material axes (1, 2, 3), Voigt order [11, 22, 33, 12, 23, 31].
    pub fn local_stiffness_voigt(&self) -> [[f64; 6]; 6] {
        // Scale S_normal by geometric mean modulus e_ref so det(e_ref * S) ~ O(1) (avoids 1/E^3 ~ 1e-32 underflow!)
        let e_ref = (self.e1 * self.e2 * self.e3).cbrt();
        let s_raw = self.compliance_normal_3x3().0;
        let s_scaled = Mat3(s_raw.map(|row| row.map(|v| v * e_ref)));
        let m = if let Some((c_scaled, _)) = s_scaled.inverse() {
            c_scaled.0.map(|row| row.map(|v| v * e_ref))
        } else {
            [[self.e1, 0.0, 0.0], [0.0, self.e2, 0.0], [0.0, 0.0, self.e3]]
        };
        [
            [m[0][0], m[0][1], m[0][2], 0.0, 0.0, 0.0],
            [m[1][0], m[1][1], m[1][2], 0.0, 0.0, 0.0],
            [m[2][0], m[2][1], m[2][2], 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, self.g12, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, self.g23, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, self.g13],
        ]
    }

    /// Local 6x6 compliance matrix S_local in principal material axes (1, 2, 3).
    pub fn local_compliance_voigt(&self) -> [[f64; 6]; 6] {
        let m = self.compliance_normal_3x3().0;
        [
            [m[0][0], m[0][1], m[0][2], 0.0, 0.0, 0.0],
            [m[1][0], m[1][1], m[1][2], 0.0, 0.0, 0.0],
            [m[2][0], m[2][1], m[2][2], 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / self.g12, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0 / self.g23, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / self.g13],
        ]
    }
}

/// Directional strength allowables in principal material axes (1, 2, 3) for 3D Tsai-Wu failure criterion [Pa].
/// Compressive strengths (xc, yc, zc) are stored as positive magnitudes.
#[derive(Debug, Clone, Copy)]
pub struct OrthotropicStrength {
    pub xt: f64,
    pub xc: f64,
    pub yt: f64,
    pub yc: f64,
    pub zt: f64,
    pub zc: f64,
    pub s12: f64,
    pub s23: f64,
    pub s13: f64,
}

impl OrthotropicStrength {
    pub fn validate(&self, mat_id: &str) -> Result<()> {
        let all = [
            self.xt, self.xc, self.yt, self.yc, self.zt, self.zc, self.s12, self.s23, self.s13,
        ];
        if all.iter().any(|&v| !(v.is_finite() && v > 0.0)) {
            return Err(VoigtError::InvalidInput(format!(
                "Material '{mat_id}' directional strengths must all be positive finite"
            )));
        }
        Ok(())
    }

    /// Evaluate 3D Tsai-Wu composite failure index FI and exact Strength Ratio (FoS = SR)
    /// for a Cauchy stress tensor already expressed in local material axes [s1, s2, s3, t12, t23, t13].
    /// Failure occurs when FI >= 1.0 (equivalently SR <= 1.0).
    pub fn tsai_wu_local(&self, local: &StressTensor) -> (f64, f64) {
        let [s1, s2, s3, t12, t23, t13] = local.voigt;
        let f1 = 1.0 / self.xt - 1.0 / self.xc;
        let f2 = 1.0 / self.yt - 1.0 / self.yc;
        let f3 = 1.0 / self.zt - 1.0 / self.zc;
        let f11 = 1.0 / (self.xt * self.xc);
        let f22 = 1.0 / (self.yt * self.yc);
        let f33 = 1.0 / (self.zt * self.zc);
        let f44 = 1.0 / (self.s12 * self.s12);
        let f55 = 1.0 / (self.s23 * self.s23);
        let f66 = 1.0 / (self.s13 * self.s13);
        let f12 = -0.5 * (f11 * f22).sqrt();
        let f23 = -0.5 * (f22 * f33).sqrt();
        let f13 = -0.5 * (f11 * f33).sqrt();

        let b = f1 * s1 + f2 * s2 + f3 * s3;
        let a = f11 * s1 * s1
            + f22 * s2 * s2
            + f33 * s3 * s3
            + f44 * t12 * t12
            + f55 * t23 * t23
            + f66 * t13 * t13
            + 2.0 * f12 * s1 * s2
            + 2.0 * f23 * s2 * s3
            + 2.0 * f13 * s1 * s3;

        let fi = (a + b).max(0.0);
        let sr = if a > 1e-30 {
            let disc = (b * b + 4.0 * a).max(0.0).sqrt();
            ((-b + disc) / (2.0 * a)).min(999.0)
        } else if b > 1e-12 {
            (1.0 / b).min(999.0)
        } else {
            999.0
        };
        (fi, sr)
    }
}

/// Engineering material properties in SI units (Pa, kg/m^3, W/(m*K), J/(kg*K), 1/K, degC).
#[derive(Debug, Clone)]
pub struct Material {
    pub id: String,
    pub name: String,
    pub category: String,
    /// Young's modulus E [Pa] (for orthotropic materials, longitudinal E1)
    pub youngs_modulus: f64,
    /// Poisson's ratio nu [dimensionless] (for orthotropic materials, nu12)
    pub poissons_ratio: f64,
    /// Yield (or design allowable) strength [Pa]
    pub yield_strength: f64,
    /// Ultimate tensile strength [Pa]
    pub ultimate_strength: f64,
    /// Mass density rho [kg/m^3]
    pub density: f64,
    /// Thermal conductivity k [W/(m*K)]
    pub thermal_conductivity: f64,
    /// Specific heat capacity cp [J/(kg*K)]
    pub specific_heat: f64,
    /// Coefficient of linear thermal expansion alpha [1/K]
    pub thermal_expansion: f64,
    /// Maximum continuous service temperature [deg C]
    pub max_service_temp_c: f64,
    /// Relative material + machining cost factor (Al6061 = 1.0)
    pub relative_cost: f64,
    /// Optional 3D orthotropic elastic tensor in principal material frame (1, 2, 3).
    pub orthotropic: Option<OrthotropicElastic>,
    /// Optional 3D directional strengths for Tsai-Wu composite failure index.
    pub ortho_strength: Option<OrthotropicStrength>,
    /// Material orientation Euler angles [rx, ry, rz] in degrees (R = Rz(rz) * Ry(ry) * Rx(rx)).
    /// Setting rz = theta rotates principal fiber axis 1 by theta degrees in the XY plane.
    pub orientation_deg: [f64; 3],
}

impl Material {
    pub fn is_orthotropic(&self) -> bool {
        self.orthotropic.is_some()
    }

    pub fn with_orientation_deg(mut self, orientation_deg: [f64; 3]) -> Self {
        self.orientation_deg = orientation_deg;
        self
    }

    pub fn with_fiber_angle_deg(mut self, angle_z_deg: f64) -> Self {
        self.orientation_deg = [0.0, 0.0, angle_z_deg];
        self
    }

    pub fn validate(&self) -> Result<()> {
        if !(self.youngs_modulus.is_finite() && self.youngs_modulus > 0.0) {
            return Err(VoigtError::InvalidInput(format!(
                "Material '{}' Young's modulus must be positive finite, got {}",
                self.id, self.youngs_modulus
            )));
        }
        if !(self.poissons_ratio.is_finite()
            && self.poissons_ratio > -1.0
            && self.poissons_ratio < 0.4999)
        {
            return Err(VoigtError::InvalidInput(format!(
                "Material '{}' Poisson's ratio must be in (-1, 0.4999), got {}",
                self.id, self.poissons_ratio
            )));
        }
        if !(self.density.is_finite() && self.density > 0.0) {
            return Err(VoigtError::InvalidInput(format!(
                "Material '{}' density must be positive finite",
                self.id
            )));
        }
        if !(self.thermal_conductivity.is_finite() && self.thermal_conductivity > 0.0) {
            return Err(VoigtError::InvalidInput(format!(
                "Material '{}' thermal conductivity must be positive finite",
                self.id
            )));
        }
        if let Some(ortho) = &self.orthotropic {
            ortho.validate(&self.id)?;
        }
        if let Some(str_o) = &self.ortho_strength {
            str_o.validate(&self.id)?;
        }
        if self.orientation_deg.iter().any(|&a| !a.is_finite()) {
            return Err(VoigtError::InvalidInput(format!(
                "Material '{}' orientation angles must be finite",
                self.id
            )));
        }
        Ok(())
    }

    /// Shear modulus G = E / (2 * (1 + nu)) [Pa] (or G12 for orthotropic materials).
    pub fn shear_modulus(&self) -> f64 {
        if let Some(o) = self.orthotropic {
            o.g12
        } else {
            self.youngs_modulus / (2.0 * (1.0 + self.poissons_ratio))
        }
    }

    /// Bulk modulus K = E / (3 * (1 - 2*nu)) [Pa].
    pub fn bulk_modulus(&self) -> f64 {
        self.youngs_modulus / (3.0 * (1.0 - 2.0 * self.poissons_ratio))
    }

    /// Lamé's first parameter lambda [Pa].
    pub fn lame_lambda(&self) -> f64 {
        let e = self.youngs_modulus;
        let nu = self.poissons_ratio;
        e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    }

    /// 3x3 orthogonal orientation matrix R whose columns are the material axes [e1, e2, e3] in global XYZ.
    /// R = Rz(rz) * Ry(ry) * Rx(rx).
    pub fn rotation_matrix(&self) -> [[f64; 3]; 3] {
        let [rx, ry, rz] = self.orientation_deg.map(f64::to_radians);
        let (sx, cx) = rx.sin_cos();
        let (sy, cy) = ry.sin_cos();
        let (sz, cz) = rz.sin_cos();
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ]
    }

    /// 6x6 Voigt strain transformation matrix T_eps mapping global engineering strain to local material strain:
    /// eps_local = T_eps * eps_global.
    pub fn voigt_strain_transform(&self) -> [[f64; 6]; 6] {
        let r = self.rotation_matrix();
        // Q = R^T maps global vector -> local vector: Q[a][i] = R[i][a]
        let q = [
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ];
        const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];
        let mut t = [[0.0; 6]; 6];
        for (p, &(a, b)) in PAIRS.iter().enumerate() {
            let sp = if p < 3 { 1.0 } else { 2.0 };
            for (col, &(i, j)) in PAIRS.iter().enumerate() {
                t[p][col] = if col < 3 {
                    sp * q[a][i] * q[b][i]
                } else {
                    0.5 * sp * (q[a][i] * q[b][j] + q[a][j] * q[b][i])
                };
            }
        }
        t
    }

    /// 6x6 Voigt stress transformation matrix T_sigma mapping global Cauchy stress to local material stress:
    /// sigma_local = T_sigma * sigma_global.
    pub fn voigt_stress_transform(&self) -> [[f64; 6]; 6] {
        let r = self.rotation_matrix();
        let q = [
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ];
        const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];
        let mut t = [[0.0; 6]; 6];
        for (p, &(a, b)) in PAIRS.iter().enumerate() {
            for (col, &(i, j)) in PAIRS.iter().enumerate() {
                t[p][col] = if col < 3 {
                    q[a][i] * q[b][i]
                } else {
                    q[a][i] * q[b][j] + q[a][j] * q[b][i]
                };
            }
        }
        t
    }

    /// Rotate a global Cauchy stress tensor into principal material axes (1, 2, 3).
    pub fn stress_to_local(&self, sigma_global: &StressTensor) -> StressTensor {
        if self.orientation_deg == [0.0, 0.0, 0.0] {
            return *sigma_global;
        }
        let ts = self.voigt_stress_transform();
        let mut out = [0.0; 6];
        for (row, dst) in ts.iter().zip(out.iter_mut()) {
            let mut sum = 0.0;
            for (&a, &s) in row.iter().zip(sigma_global.voigt.iter()) {
                sum += a * s;
            }
            *dst = sum;
        }
        StressTensor::from_voigt(out)
    }

    /// Evaluate 3D Tsai-Wu composite failure index & strength ratio (FoS) for global Cauchy stress.
    /// Returns `None` for isotropic materials without directional allowables.
    pub fn tsai_wu_eval(&self, sigma_global: &StressTensor) -> Option<(f64, f64)> {
        let strength = self.ortho_strength?;
        let local = self.stress_to_local(sigma_global);
        Some(strength.tsai_wu_local(&local))
    }

    /// 6x6 symmetric elasticity matrix D in global coordinates, Voigt order:
    /// [xx, yy, zz, xy, yz, zx] with engineering shear strains [gamma_xy, gamma_yz, gamma_zx].
    /// Supports both isotropic and arbitrarily 3D-rotated orthotropic materials via C_global = T^T C_local T.
    pub fn elasticity_matrix_voigt(&self) -> [[f64; 6]; 6] {
        if let Some(ortho) = self.orthotropic {
            let c_loc = ortho.local_stiffness_voigt();
            if self.orientation_deg == [0.0, 0.0, 0.0] {
                return c_loc;
            }
            let t = self.voigt_strain_transform();
            return rotate_voigt_6x6(&t, &c_loc);
        }
        let e = self.youngs_modulus;
        let nu = self.poissons_ratio;
        let c = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let d11 = c * (1.0 - nu);
        let d12 = c * nu;
        let g = e / (2.0 * (1.0 + nu));
        [
            [d11, d12, d12, 0.0, 0.0, 0.0],
            [d12, d11, d12, 0.0, 0.0, 0.0],
            [d12, d12, d11, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, g, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, g, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, g],
        ]
    }

    /// Exact 6x6 symmetric compliance matrix S = D^{-1} in global coordinates.
    pub fn compliance_matrix_voigt(&self) -> [[f64; 6]; 6] {
        if let Some(ortho) = self.orthotropic {
            let s_loc = ortho.local_compliance_voigt();
            if self.orientation_deg == [0.0, 0.0, 0.0] {
                return s_loc;
            }
            let ts = self.voigt_stress_transform();
            return rotate_voigt_6x6(&ts, &s_loc);
        }
        let e = self.youngs_modulus;
        let nu = self.poissons_ratio;
        let s11 = 1.0 / e;
        let s12 = -nu / e;
        let sg = 2.0 * (1.0 + nu) / e;
        [
            [s11, s12, s12, 0.0, 0.0, 0.0],
            [s12, s11, s12, 0.0, 0.0, 0.0],
            [s12, s12, s11, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, sg, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, sg, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, sg],
        ]
    }
}

/// Compute symmetric congruent transform M_out = T^T * M_in * T for 6x6 Voigt matrices.
fn rotate_voigt_6x6(t: &[[f64; 6]; 6], m: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut mt = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += m[i][k] * t[k][j];
            }
            mt[i][j] = sum;
        }
    }
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in i..6 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += t[k][i] * mt[k][j];
            }
            out[i][j] = sum;
            out[j][i] = sum;
        }
    }
    out
}

/// Built-in engineering materials library (CNC metals, orthotropic composites, anisotropic FDM & isotropic polymers).
pub fn builtin_materials() -> Vec<Material> {
    vec![
        Material {
            id: "Al6061_T6".into(),
            name: "Aluminum 6061-T6".into(),
            category: "CNC Metal".into(),
            youngs_modulus: 68.9e9,
            poissons_ratio: 0.33,
            yield_strength: 276.0e6,
            ultimate_strength: 310.0e6,
            density: 2700.0,
            thermal_conductivity: 167.0,
            specific_heat: 896.0,
            thermal_expansion: 23.6e-6,
            max_service_temp_c: 150.0,
            relative_cost: 1.0,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "Al7075_T6".into(),
            name: "Aluminum 7075-T6".into(),
            category: "Aerospace Metal".into(),
            youngs_modulus: 71.7e9,
            poissons_ratio: 0.33,
            yield_strength: 503.0e6,
            ultimate_strength: 572.0e6,
            density: 2810.0,
            thermal_conductivity: 130.0,
            specific_heat: 960.0,
            thermal_expansion: 23.4e-6,
            max_service_temp_c: 120.0,
            relative_cost: 1.6,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "Steel_304".into(),
            name: "Stainless Steel 304".into(),
            category: "CNC Metal".into(),
            youngs_modulus: 193.0e9,
            poissons_ratio: 0.29,
            yield_strength: 215.0e6,
            ultimate_strength: 505.0e6,
            density: 8000.0,
            thermal_conductivity: 16.2,
            specific_heat: 500.0,
            thermal_expansion: 17.3e-6,
            max_service_temp_c: 800.0,
            relative_cost: 1.4,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "Steel_4140".into(),
            name: "Chromoly Steel 4140".into(),
            category: "CNC Metal".into(),
            youngs_modulus: 205.0e9,
            poissons_ratio: 0.29,
            yield_strength: 655.0e6,
            ultimate_strength: 1020.0e6,
            density: 7850.0,
            thermal_conductivity: 42.6,
            specific_heat: 473.0,
            thermal_expansion: 12.2e-6,
            max_service_temp_c: 450.0,
            relative_cost: 1.35,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "Ti_6Al_4V".into(),
            name: "Titanium Ti-6Al-4V (Grade 5)".into(),
            category: "Aerospace Metal".into(),
            youngs_modulus: 113.8e9,
            poissons_ratio: 0.342,
            yield_strength: 880.0e6,
            ultimate_strength: 950.0e6,
            density: 4430.0,
            thermal_conductivity: 6.7,
            specific_heat: 526.3,
            thermal_expansion: 8.6e-6,
            max_service_temp_c: 400.0,
            relative_cost: 4.5,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "Copper_C110".into(),
            name: "Copper C11000 (ETP)".into(),
            category: "Thermal Metal".into(),
            youngs_modulus: 117.0e9,
            poissons_ratio: 0.34,
            yield_strength: 220.0e6,
            ultimate_strength: 260.0e6,
            density: 8940.0,
            thermal_conductivity: 388.0,
            specific_heat: 385.0,
            thermal_expansion: 16.5e-6,
            max_service_temp_c: 200.0,
            relative_cost: 2.2,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "CFRP".into(),
            name: "Carbon Fiber UD Orthotropic (T300/Epoxy)".into(),
            category: "Orthotropic Composite".into(),
            youngs_modulus: 135.0e9,
            poissons_ratio: 0.28,
            yield_strength: 1500.0e6,
            ultimate_strength: 1500.0e6,
            density: 1580.0,
            thermal_conductivity: 7.0,
            specific_heat: 900.0,
            thermal_expansion: 2.1e-6,
            max_service_temp_c: 120.0,
            relative_cost: 3.4,
            orthotropic: Some(OrthotropicElastic {
                e1: 135.0e9,
                e2: 10.0e9,
                e3: 10.0e9,
                nu12: 0.28,
                nu23: 0.40,
                nu13: 0.28,
                g12: 5.0e9,
                g23: 3.57e9,
                g13: 5.0e9,
            }),
            ortho_strength: Some(OrthotropicStrength {
                xt: 1500.0e6,
                xc: 1200.0e6,
                yt: 50.0e6,
                yc: 200.0e6,
                zt: 50.0e6,
                zc: 200.0e6,
                s12: 70.0e6,
                s23: 50.0e6,
                s13: 70.0e6,
            }),
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "CFRP_Woven".into(),
            name: "Carbon Fiber 2x2 Twill Woven (T300/Epoxy)".into(),
            category: "Orthotropic Composite".into(),
            youngs_modulus: 70.0e9,
            poissons_ratio: 0.05,
            yield_strength: 600.0e6,
            ultimate_strength: 600.0e6,
            density: 1550.0,
            thermal_conductivity: 6.5,
            specific_heat: 900.0,
            thermal_expansion: 2.5e-6,
            max_service_temp_c: 120.0,
            relative_cost: 3.2,
            orthotropic: Some(OrthotropicElastic {
                e1: 70.0e9,
                e2: 70.0e9,
                e3: 10.0e9,
                nu12: 0.05,
                nu23: 0.30,
                nu13: 0.30,
                g12: 5.0e9,
                g23: 3.8e9,
                g13: 3.8e9,
            }),
            ortho_strength: Some(OrthotropicStrength {
                xt: 600.0e6,
                xc: 570.0e6,
                yt: 600.0e6,
                yc: 570.0e6,
                zt: 45.0e6,
                zc: 220.0e6,
                s12: 90.0e6,
                s23: 55.0e6,
                s13: 55.0e6,
            }),
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "PLA".into(),
            name: "PLA (3D Printed, Isotropic Tough)".into(),
            category: "3D Printing".into(),
            youngs_modulus: 3.5e9,
            poissons_ratio: 0.36,
            yield_strength: 50.0e6,
            ultimate_strength: 60.0e6,
            density: 1240.0,
            thermal_conductivity: 0.13,
            specific_heat: 1800.0,
            thermal_expansion: 68.0e-6,
            max_service_temp_c: 55.0,
            relative_cost: 0.15,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "PLA_FDM".into(),
            name: "PLA FDM Anisotropic (XY Raster / Weak Z-Layer)".into(),
            category: "Orthotropic 3D Printing".into(),
            youngs_modulus: 3.2e9,
            poissons_ratio: 0.35,
            yield_strength: 52.0e6,
            ultimate_strength: 52.0e6,
            density: 1200.0,
            thermal_conductivity: 0.13,
            specific_heat: 1800.0,
            thermal_expansion: 68.0e-6,
            max_service_temp_c: 55.0,
            relative_cost: 0.15,
            orthotropic: Some(OrthotropicElastic {
                e1: 3.2e9,
                e2: 3.2e9,
                e3: 1.9e9,
                nu12: 0.35,
                nu23: 0.32,
                nu13: 0.32,
                g12: 1.18e9,
                g23: 0.72e9,
                g13: 0.72e9,
            }),
            ortho_strength: Some(OrthotropicStrength {
                xt: 52.0e6,
                xc: 68.0e6,
                yt: 52.0e6,
                yc: 68.0e6,
                zt: 22.0e6,
                zc: 55.0e6,
                s12: 28.0e6,
                s23: 18.0e6,
                s13: 18.0e6,
            }),
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "PETG".into(),
            name: "PETG (3D Printed, Isotropic)".into(),
            category: "3D Printing".into(),
            youngs_modulus: 2.1e9,
            poissons_ratio: 0.37,
            yield_strength: 45.0e6,
            ultimate_strength: 53.0e6,
            density: 1270.0,
            thermal_conductivity: 0.20,
            specific_heat: 1200.0,
            thermal_expansion: 60.0e-6,
            max_service_temp_c: 75.0,
            relative_cost: 0.18,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "PETG_FDM".into(),
            name: "PETG FDM Anisotropic (XY Raster / Weak Z-Layer)".into(),
            category: "Orthotropic 3D Printing".into(),
            youngs_modulus: 2.0e9,
            poissons_ratio: 0.37,
            yield_strength: 46.0e6,
            ultimate_strength: 46.0e6,
            density: 1230.0,
            thermal_conductivity: 0.20,
            specific_heat: 1200.0,
            thermal_expansion: 60.0e-6,
            max_service_temp_c: 75.0,
            relative_cost: 0.18,
            orthotropic: Some(OrthotropicElastic {
                e1: 2.0e9,
                e2: 2.0e9,
                e3: 1.25e9,
                nu12: 0.37,
                nu23: 0.33,
                nu13: 0.33,
                g12: 0.73e9,
                g23: 0.47e9,
                g13: 0.47e9,
            }),
            ortho_strength: Some(OrthotropicStrength {
                xt: 46.0e6,
                xc: 58.0e6,
                yt: 46.0e6,
                yc: 58.0e6,
                zt: 24.0e6,
                zc: 48.0e6,
                s12: 26.0e6,
                s23: 17.0e6,
                s13: 17.0e6,
            }),
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "ABS".into(),
            name: "ABS (3D Printed / Injection)".into(),
            category: "3D Printing".into(),
            youngs_modulus: 2.3e9,
            poissons_ratio: 0.35,
            yield_strength: 40.0e6,
            ultimate_strength: 46.0e6,
            density: 1040.0,
            thermal_conductivity: 0.17,
            specific_heat: 1400.0,
            thermal_expansion: 90.0e-6,
            max_service_temp_c: 95.0,
            relative_cost: 0.20,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
        Material {
            id: "Nylon_PA12".into(),
            name: "Nylon PA12 (SLS / MJF)".into(),
            category: "3D Printing".into(),
            youngs_modulus: 1.75e9,
            poissons_ratio: 0.39,
            yield_strength: 48.0e6,
            ultimate_strength: 52.0e6,
            density: 1010.0,
            thermal_conductivity: 0.24,
            specific_heat: 1700.0,
            thermal_expansion: 105.0e-6,
            max_service_temp_c: 110.0,
            relative_cost: 0.35,
            orthotropic: None,
            ortho_strength: None,
            orientation_deg: [0.0; 3],
        },
    ]
}

/// Resolve material by ID or common engineering alias (case-insensitive).
pub fn lookup_material(query: &str) -> Result<Material> {
    let norm = query.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    let canonical = match norm.as_str() {
        "al6061" | "al6061_t6" | "6061" | "6061_t6" | "aluminum" | "aluminium" | "alu" => {
            "Al6061_T6"
        }
        "al7075" | "al7075_t6" | "7075" | "7075_t6" => "Al7075_T6",
        "steel304" | "steel_304" | "304" | "ss304" | "stainless" | "stainless_304" => "Steel_304",
        "steel4140" | "steel_4140" | "4140" | "chromoly" | "steel" => "Steel_4140",
        "ti6al4v" | "ti_6al_4v" | "ti64" | "titanium" | "ti" => "Ti_6Al_4V",
        "copper" | "cu" | "copper_c110" | "c110" => "Copper_C110",
        "cfrp" | "cfrp_ud" | "carbon" | "carbon_fiber" | "carbon_fibre" | "cf" => "CFRP",
        "cfrp_woven" | "woven_cfrp" | "carbon_woven" | "cf_woven" => "CFRP_Woven",
        "pla" => "PLA",
        "pla_fdm" | "fdm_pla" | "pla_anisotropic" => "PLA_FDM",
        "petg" => "PETG",
        "petg_fdm" | "fdm_petg" | "petg_anisotropic" => "PETG_FDM",
        "abs" => "ABS",
        "nylon" | "pa12" | "nylon_pa12" | "pa_12" => "Nylon_PA12",
        _ => "",
    };

    let all = builtin_materials();
    if !canonical.is_empty() {
        if let Some(m) = all.into_iter().find(|m| m.id == canonical) {
            return Ok(m);
        }
    }
    let all = builtin_materials();
    if let Some(m) = all
        .into_iter()
        .find(|m| m.id.to_ascii_lowercase() == norm || m.name.to_ascii_lowercase() == norm)
    {
        return Ok(m);
    }
    Err(VoigtError::MaterialNotFound(query.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_builtin_materials_valid() {
        let mats = builtin_materials();
        assert!(mats.len() >= 14);
        for m in &mats {
            m.validate().expect("builtin material valid");
            assert!(m.shear_modulus() > 0.0);
            assert!(m.bulk_modulus() > 0.0);
            let d = m.elasticity_matrix_voigt();
            let s = m.compliance_matrix_voigt();
            // Verify symmetry and exact D * S = I_6
            for (i, d_row) in d.iter().enumerate() {
                for j in 0..6 {
                    assert!((d_row[j] - d[j][i]).abs() < 1e-3);
                    let mut prod = 0.0;
                    for (k, &dk) in d_row.iter().enumerate() {
                        prod += dk * s[k][j];
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (prod - expected).abs() < 1e-10,
                        "D*S != I for {} at ({i},{j}): {prod}",
                        m.id
                    );
                }
            }
        }
    }

    #[test]
    fn test_orthotropic_rotation_and_tsai_wu() {
        let cfrp45 = lookup_material("CFRP").unwrap().with_fiber_angle_deg(45.0);
        cfrp45.validate().unwrap();
        let d = cfrp45.elasticity_matrix_voigt();
        let s = cfrp45.compliance_matrix_voigt();
        // Verify rotated D * S = I_6 and shear-extension coupling D[0][3] != 0 at 45 deg
        assert!(d[0][3].abs() > 1e9, "45-deg UD CFRP must have shear-extension coupling");
        for (i, d_row) in d.iter().enumerate() {
            for (j, s_row) in s.iter().enumerate() {
                let prod: f64 = d_row.iter().zip(s_row.iter()).map(|(&a, &b)| a * b).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((prod - expected).abs() < 1e-9);
            }
        }
        // Check exact 45-deg off-axis effective modulus 1/S_xx = 4 / (1/E1 + 1/E2 + 1/G12 - 2*nu12/E1)
        let o = cfrp45.orthotropic.unwrap();
        let s_xx_exact = 0.25 * (1.0 / o.e1 + 1.0 / o.e2 + 1.0 / o.g12 - 2.0 * o.nu12 / o.e1);
        assert!((s[0][0] - s_xx_exact).abs() / s_xx_exact < 1e-12);

        // Tsai-Wu exactness on PLA_FDM Z-layer tension (zt = 22 MPa)
        let pla = lookup_material("PLA_FDM").unwrap();
        let (fi_z, sr_z) = pla
            .tsai_wu_eval(&StressTensor::from_voigt([0.0, 0.0, 22.0e6, 0.0, 0.0, 0.0]))
            .unwrap();
        assert!((fi_z - 1.0).abs() < 1e-10);
        assert!((sr_z - 1.0).abs() < 1e-10);
        // Same 22 MPa along X raster (xt = 52 MPa) should have FoS = 52/22 = 2.3636
        let (fi_x, sr_x) = pla
            .tsai_wu_eval(&StressTensor::from_voigt([22.0e6, 0.0, 0.0, 0.0, 0.0, 0.0]))
            .unwrap();
        assert!(fi_x < 0.3);
        assert!((sr_x - 52.0 / 22.0).abs() < 1e-6);
    }

    #[test]
    fn test_material_aliases() {
        assert_eq!(lookup_material("6061-T6").unwrap().id, "Al6061_T6");
        assert_eq!(lookup_material("Ti-6Al-4V").unwrap().id, "Ti_6Al_4V");
        assert_eq!(lookup_material("carbon fiber").unwrap().id, "CFRP");
        assert_eq!(lookup_material("pla-fdm").unwrap().id, "PLA_FDM");
        assert_eq!(lookup_material("petg_fdm").unwrap().id, "PETG_FDM");
        assert_eq!(lookup_material("Nylon").unwrap().id, "Nylon_PA12");
        assert!(lookup_material("unobtanium").is_err());
    }
}
