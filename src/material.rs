use crate::error::{Result, VoigtError};

/// Engineering material properties in SI units (Pa, kg/m^3, W/(m*K), J/(kg*K), 1/K, degC).
#[derive(Debug, Clone)]
pub struct Material {
    pub id: String,
    pub name: String,
    pub category: String,
    /// Young's modulus E [Pa]
    pub youngs_modulus: f64,
    /// Poisson's ratio nu [dimensionless]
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
}

impl Material {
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
        Ok(())
    }

    /// Shear modulus G = E / (2 * (1 + nu)) [Pa]
    pub fn shear_modulus(&self) -> f64 {
        self.youngs_modulus / (2.0 * (1.0 + self.poissons_ratio))
    }

    /// Bulk modulus K = E / (3 * (1 - 2*nu)) [Pa]
    pub fn bulk_modulus(&self) -> f64 {
        self.youngs_modulus / (3.0 * (1.0 - 2.0 * self.poissons_ratio))
    }

    /// Lamé's first parameter lambda [Pa]
    pub fn lame_lambda(&self) -> f64 {
        let e = self.youngs_modulus;
        let nu = self.poissons_ratio;
        e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    }

    /// 6x6 symmetric isotropic elasticity matrix D in Voigt order:
    /// [xx, yy, zz, xy, yz, zx] with engineering shear strains [gamma_xy, gamma_yz, gamma_zx].
    pub fn elasticity_matrix_voigt(&self) -> [[f64; 6]; 6] {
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
}

/// Built-in engineering materials library (CNC metals, composites, 3D-printing polymers).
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
        },
        Material {
            id: "CFRP".into(),
            name: "Carbon Fiber Quasi-Isotropic (T300/Epoxy)".into(),
            category: "Composite".into(),
            youngs_modulus: 70.0e9,
            poissons_ratio: 0.30,
            yield_strength: 550.0e6,
            ultimate_strength: 600.0e6,
            density: 1550.0,
            thermal_conductivity: 7.0,
            specific_heat: 900.0,
            thermal_expansion: 2.1e-6,
            max_service_temp_c: 120.0,
            relative_cost: 3.2,
        },
        Material {
            id: "PLA".into(),
            name: "PLA (3D Printed, Tough)".into(),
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
        },
        Material {
            id: "PETG".into(),
            name: "PETG (3D Printed)".into(),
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
        },
    ]
}

/// Resolve material by ID or common engineering alias (case-insensitive).
pub fn lookup_material(query: &str) -> Result<Material> {
    let norm = query
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_");
    let canonical = match norm.as_str() {
        "al6061" | "al6061_t6" | "6061" | "6061_t6" | "aluminum" | "aluminium" | "alu" => {
            "Al6061_T6"
        }
        "al7075" | "al7075_t6" | "7075" | "7075_t6" => "Al7075_T6",
        "steel304" | "steel_304" | "304" | "ss304" | "stainless" | "stainless_304" => "Steel_304",
        "steel4140" | "steel_4140" | "4140" | "chromoly" | "steel" => "Steel_4140",
        "ti6al4v" | "ti_6al_4v" | "ti64" | "titanium" | "ti" => "Ti_6Al_4V",
        "copper" | "cu" | "copper_c110" | "c110" => "Copper_C110",
        "cfrp" | "carbon" | "carbon_fiber" | "carbon_fibre" | "cf" => "CFRP",
        "pla" => "PLA",
        "petg" => "PETG",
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
        assert!(mats.len() >= 10);
        for m in &mats {
            m.validate().expect("builtin material valid");
            assert!(m.shear_modulus() > 0.0);
            assert!(m.bulk_modulus() > 0.0);
            let d = m.elasticity_matrix_voigt();
            for (i, row) in d.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    assert!((val - d[j][i]).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn test_material_aliases() {
        assert_eq!(lookup_material("6061-T6").unwrap().id, "Al6061_T6");
        assert_eq!(lookup_material("Ti-6Al-4V").unwrap().id, "Ti_6Al_4V");
        assert_eq!(lookup_material("carbon fiber").unwrap().id, "CFRP");
        assert_eq!(lookup_material("Nylon").unwrap().id, "Nylon_PA12");
        assert!(lookup_material("unobtanium").is_err());
    }
}
