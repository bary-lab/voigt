use voigt::error::VoigtError;
use voigt::material::lookup_material;
use voigt::math::Vec3;
use voigt::mesh::VolumeMesh;
use voigt::structural::{
    LinearSolverChoice, NodeConstraint, StaticProblem, StructuralLoad, solve_static,
};

/// Golden Benchmark 1: 3D Uniaxial Tension Patch Test (HEX8 C3D8I, TET4, TET10).
/// Exact analytical solution:
///   sigma_xx = sigma_0 = 100 MPa (everywhere, relative error < 1e-4)
///   sigma_vm = 100 MPa
///   u_x(L)   = sigma_0 * L / E
///   u_y(W)   = -nu * (sigma_0 / E) * W
#[test]
fn golden_uniaxial_tension_exact_hex8_tet4_tet10() {
    let mat = lookup_material("Al6061_T6").unwrap();
    let l = 1.0;
    let w = 0.2;
    let h = 0.1;
    let sigma0 = 100.0e6; // 100 MPa

    let expected_ux = sigma0 * l / mat.youngs_modulus;
    let expected_uy = -mat.poissons_ratio * (sigma0 / mat.youngs_modulus) * w;

    let meshes = [
        ("HEX8", VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, w, h), 4, 2, 2)),
        ("TET4", VolumeMesh::structured_tet4_box(Vec3::ZERO, Vec3::new(l, w, h), 3, 2, 2)),
        ("TET10", VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(l, w, h), 2, 1, 1)),
    ];

    for (label, mesh) in meshes {
        let mut prob = StaticProblem::new(mat.clone());
        // Symmetry/roller constraints allowing free lateral Poisson contraction:
        // x=0 -> ux=0; y=0 -> uy=0; z=0 -> uz=0
        for (i, p) in mesh.nodes.iter().enumerate() {
            if p.x.abs() < 1e-9 {
                prob.constraints.push(NodeConstraint::roller_x(i));
            }
            if p.y.abs() < 1e-9 {
                prob.constraints.push(NodeConstraint::roller_y(i));
            }
            if p.z.abs() < 1e-9 {
                prob.constraints.push(NodeConstraint::roller_z(i));
            }
        }
        let right_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
        assert!(!right_faces.is_empty());
        prob.loads.push(StructuralLoad::SurfaceTraction {
            face_indices: right_faces,
            traction: Vec3::new(sigma0, 0.0, 0.0),
        });

        let res = solve_static(&mesh, &prob).expect(label);

        // Verify uniform axial elongation at x = L
        let mut tip_ux_sum = 0.0;
        let mut tip_cnt = 0;
        for (i, p) in mesh.nodes.iter().enumerate() {
            if (p.x - l).abs() < 1e-9 {
                tip_ux_sum += res.displacements[i].x;
                tip_cnt += 1;
            }
        }
        let avg_ux = tip_ux_sum / tip_cnt as f64;
        let err_ux = (avg_ux - expected_ux).abs() / expected_ux;
        assert!(
            err_ux < 1e-4,
            "[{label}] Uniaxial ux error {err_ux:.3e} >= 1e-4 (got {avg_ux:.6e}, expected {expected_ux:.6e})"
        );

        // Verify lateral Poisson contraction at y = W
        let mut lat_uy_sum = 0.0;
        let mut lat_cnt = 0;
        for (i, p) in mesh.nodes.iter().enumerate() {
            if (p.y - w).abs() < 1e-9 {
                lat_uy_sum += res.displacements[i].y;
                lat_cnt += 1;
            }
        }
        let avg_uy = lat_uy_sum / lat_cnt as f64;
        let err_uy = (avg_uy - expected_uy).abs() / expected_uy.abs();
        assert!(
            err_uy < 1e-4,
            "[{label}] Poisson contraction error {err_uy:.3e} >= 1e-4"
        );

        // Verify exact uniform stress = 100 MPa across all nodes
        for (i, st) in res.nodal_stresses.iter().enumerate() {
            let err_s = (st.voigt[0] - sigma0).abs() / sigma0;
            let err_vm = (st.von_mises() - sigma0).abs() / sigma0;
            assert!(
                err_s < 1e-4 && err_vm < 1e-4,
                "[{label}] Node {i} stress err_s={err_s:.3e}, err_vm={err_vm:.3e}"
            );
        }
    }
}

/// Golden Benchmark 2: Cantilever Beam Tip-Loaded Bending (Euler-Bernoulli & Timoshenko Exact).
/// Beam: L = 1.0 m, b = 0.05 m (z), h = 0.10 m (y), Al6061-T6, clamped at x = 0, tip load P = -1000 N (y).
/// Verify BOTH HEX8 (C3D8I incompatible modes) AND quadratic TET10 achieve < 2% error!
#[test]
fn golden_cantilever_beam_bending_exact_hex8_and_tet10() {
    let mat = lookup_material("Al6061_T6").unwrap();
    let l: f64 = 1.0;
    let h: f64 = 0.10;
    let b: f64 = 0.05;
    let p_load: f64 = 1000.0; // N downward (-Y)

    let i_zz = b * h.powi(3) / 12.0;
    let area = b * h;
    let delta_eb = p_load * l.powi(3) / (3.0 * mat.youngs_modulus * i_zz);
    let kappa = 10.0 * (1.0 + mat.poissons_ratio) / (12.0 + 11.0 * mat.poissons_ratio);
    let delta_timoshenko = delta_eb + p_load * l / (kappa * mat.shear_modulus() * area);

    // 1. HEX8 C3D8I test (16x4x2 = 128 elements -> blazing fast and lock-free!)
    let hex_mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 16, 4, 2);
    let mut prob_hex = StaticProblem::new(mat.clone());
    let clamped = hex_mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    prob_hex.fix_nodes(&clamped);
    let tip_faces = hex_mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
    prob_hex.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip_faces,
        total_force: Vec3::new(0.0, -p_load, 0.0),
    });

    let res_hex = solve_static(&hex_mesh, &prob_hex).unwrap();
    let tip_nodes = hex_mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
    let avg_tip_uy: f64 = tip_nodes
        .iter()
        .map(|&ni| -res_hex.displacements[ni].y)
        .sum::<f64>()
        / tip_nodes.len() as f64;

    let err_eb_hex = (avg_tip_uy - delta_eb).abs() / delta_eb;
    let err_tim_hex = (avg_tip_uy - delta_timoshenko).abs() / delta_timoshenko;
    assert!(
        err_eb_hex < 0.02 && err_tim_hex < 0.02,
        "HEX8 C3D8I cantilever deflection={avg_tip_uy:.6e} m vs EB={delta_eb:.6e} (err={:.2}%), Tim={delta_timoshenko:.6e} (err={:.2}%)",
        err_eb_hex * 100.0,
        err_tim_hex * 100.0
    );

    // Check force equilibrium: sum(F_ext) + sum(R) == 0
    let eq_err = (res_hex.applied_force_sum + res_hex.reaction_force_sum).norm();
    assert!(eq_err < 1e-4, "Force equilibrium violated: {eq_err:.3e} N");

    // 2. TET10 quadratic tetrahedron test (12x3x2 cells = 360 TET10 elements)
    let tet10_mesh = VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(l, h, b), 12, 3, 2);
    let mut prob_tet = StaticProblem::new(mat.clone());
    let clamped_t = tet10_mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    prob_tet.fix_nodes(&clamped_t);
    let tip_faces_t = tet10_mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
    prob_tet.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip_faces_t,
        total_force: Vec3::new(0.0, -p_load, 0.0),
    });
    prob_tet.solver = LinearSolverChoice::PcgIc0;

    let res_tet = solve_static(&tet10_mesh, &prob_tet).unwrap();
    let tip_nodes_t = tet10_mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
    let avg_tip_uy_t: f64 = tip_nodes_t
        .iter()
        .map(|&ni| -res_tet.displacements[ni].y)
        .sum::<f64>()
        / tip_nodes_t.len() as f64;
    let err_eb_tet = (avg_tip_uy_t - delta_eb).abs() / delta_eb;
    let err_tim_tet = (avg_tip_uy_t - delta_timoshenko).abs() / delta_timoshenko;
    println!(
        "[Cantilever] EB={delta_eb:.6e} Tim={delta_timoshenko:.6e} | HEX8-C3D8I={avg_tip_uy:.6e} (err_EB={:.2}%, err_Tim={:.2}%) | TET10={avg_tip_uy_t:.6e} (err_EB={:.2}%, err_Tim={:.2}%)",
        err_eb_hex * 100.0,
        err_tim_hex * 100.0,
        err_eb_tet * 100.0,
        err_tim_tet * 100.0
    );
    assert!(
        err_eb_tet < 0.02 && err_tim_tet < 0.02,
        "TET10 cantilever deflection={avg_tip_uy_t:.6e} m vs Timoshenko={delta_timoshenko:.6e} (err={:.2}%)",
        err_tim_tet * 100.0
    );
}

/// Golden Benchmark 3: Plate with Circular Hole — Kirsch Exact Stress Concentration Solution!
/// Quarter-symmetry plate: half_w = 0.10 m, half_h = 0.10 m, hole radius a = 0.01 m (d/W = 0.10),
/// thickness t = 0.004 m, remote tension p = 100 MPa along X.
/// Exact Kirsch infinite-plate Kt = 3.00 (Howland finite-width d/W=0.10 Kt ≈ 3.03).
/// Also verifies compressive stress at hole equator (x=a, y=0): sigma_yy / p ≈ -1.00!
#[test]
fn golden_plate_with_hole_kirsch_stress_concentration() {
    let mat = lookup_material("Steel_304").unwrap();
    let a = 0.010; // 10 mm hole radius
    let half_w = 0.100; // 100 mm half-width (2a/W = 0.10)
    let half_h = 0.100;
    let thick = 0.004;
    let p_remote = 100.0e6; // 100 MPa

    let mesh = VolumeMesh::quarter_plate_with_hole_hex8(a, half_w, half_h, thick, 14, 10, 1);
    let mut prob = StaticProblem::new(mat);
    for (i, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            prob.constraints.push(NodeConstraint::roller_x(i));
        }
        if p.y.abs() < 1e-9 {
            prob.constraints.push(NodeConstraint::roller_y(i));
        }
        if p.z.abs() < 1e-9 {
            prob.constraints.push(NodeConstraint::roller_z(i));
        }
    }
    let right_faces = mesh.select_faces(|f| (f.centroid.x - half_w).abs() < 1e-6);
    assert!(!right_faces.is_empty());
    prob.loads.push(StructuralLoad::SurfaceTraction {
        face_indices: right_faces,
        traction: Vec3::new(p_remote, 0.0, 0.0),
    });

    let res = solve_static(&mesh, &prob).unwrap();

    // Find stress at top of hole (x = 0, y = a)
    let top_hole_nodes = mesh.select_nodes(|_, p| p.x.abs() < 1e-6 && (p.y - a).abs() < 1e-6);
    assert!(!top_hole_nodes.is_empty());
    let max_sxx_top: f64 = top_hole_nodes
        .iter()
        .map(|&ni| res.nodal_stresses[ni].voigt[0])
        .sum::<f64>()
        / top_hole_nodes.len() as f64;
    let kt = max_sxx_top / p_remote;

    // Howland finite-width (d/W=0.10) exact Kt ≈ 3.03; Kirsch infinite plate = 3.00.
    // Assert within 3% of 3.03!
    assert!(
        (kt - 3.03).abs() / 3.03 < 0.03,
        "Kirsch Kt={kt:.4} outside 3% of exact Howland/Kirsch (~3.03)"
    );

    // Check compressive hoop stress at equator (x = a, y = 0): Kirsch exact sigma_yy = -1.0 * p
    let eq_nodes = mesh.select_nodes(|_, p| (p.x - a).abs() < 1e-6 && p.y.abs() < 1e-6);
    let syy_eq: f64 = eq_nodes
        .iter()
        .map(|&ni| res.nodal_stresses[ni].voigt[1])
        .sum::<f64>()
        / eq_nodes.len() as f64;
    let kt_comp = syy_eq / p_remote;
    assert!(
        (kt_comp + 1.0).abs() < 0.08,
        "Kirsch equator compressive ratio={kt_comp:.4} expected ~ -1.0"
    );
}

/// Chaos Guard: Unconstrained and under-constrained rigid-body modes MUST fail deterministically.
#[test]
fn guard_unconstrained_rigid_body_singularity() {
    let mat = lookup_material("PLA").unwrap();
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.1, 0.1, 0.1), 2, 2, 2);

    // Case 1: Zero constraints
    let mut prob_free = StaticProblem::new(mat.clone());
    prob_free.loads.push(StructuralLoad::PointForce {
        node: 0,
        force: Vec3::new(10.0, 0.0, 0.0),
    });
    assert!(matches!(
        solve_static(&mesh, &prob_free),
        Err(VoigtError::SingularMatrix(_))
    ));

    // Case 2: Only 1 node fixed (3 DOFs -> still has 3 rotational rigid-body modes)
    let mut prob_pin = StaticProblem::new(mat);
    prob_pin.fix_nodes(&[0]);
    prob_pin.loads.push(StructuralLoad::PointForce {
        node: mesh.num_nodes() - 1,
        force: Vec3::new(0.0, -10.0, 0.0),
    });
    assert!(matches!(
        solve_static(&mesh, &prob_pin),
        Err(VoigtError::SingularMatrix(_))
    ));
}

/// Golden Benchmark 4: 1D Steady-State Heat Conduction + Convection (Robin BC) & 2D Analytical Harmonic Plate.
#[test]
fn golden_thermal_1d_and_2d_exact() {
    use voigt::thermal::{ThermalBC, ThermalProblem, solve_thermal_steady, solve_thermal_transient};

    let mat = lookup_material("Al6061_T6").unwrap();

    // 4a. 1D Conduction + Convection bar: x in [0, L], q'' at x=0, convection (h, T_inf) at x=L
    let l = 0.20;
    let q_flux = 5000.0; // W/m^2
    let h_conv = 100.0; // W/(m^2*K)
    let t_inf = 25.0; // deg C
    let bar = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, 0.04, 0.04), 10, 2, 2);
    let mut th1 = ThermalProblem::new(mat.clone());
    let left_faces = bar.select_faces(|f| f.centroid.x.abs() < 1e-6);
    let right_faces = bar.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
    th1.bcs.push(ThermalBC::HeatFlux {
        face_indices: left_faces,
        flux_w_m2: q_flux,
    });
    th1.bcs.push(ThermalBC::Convection {
        face_indices: right_faces,
        h_w_m2k: h_conv,
        ambient_c: t_inf,
    });
    let res1 = solve_thermal_steady(&bar, &th1).unwrap();
    let exact_t_right = t_inf + q_flux / h_conv; // 75.0 C
    let exact_t_left = exact_t_right + q_flux * l / mat.thermal_conductivity;
    assert!(
        (res1.min_temp_c - exact_t_right).abs() / exact_t_right < 1e-4,
        "1D Robin T_right={} vs exact={}",
        res1.min_temp_c,
        exact_t_right
    );
    assert!(
        (res1.max_temp_c - exact_t_left).abs() / exact_t_left < 1e-4,
        "1D Robin T_left={} vs exact={}",
        res1.max_temp_c,
        exact_t_left
    );
    // Exact energy conservation: heat in == heat convected out
    assert!(
        (res1.total_heat_in_w - res1.total_heat_convected_w).abs() / res1.total_heat_in_w < 1e-4
    );

    // 4b. 2D Steady-State Harmonic Plate: [0,1]x[0,1], T=0 on x=0, x=1, y=0; T=100*sin(pi*x) on y=1
    let plate = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(1.0, 1.0, 0.05), 16, 16, 1);
    let mut th2 = ThermalProblem::new(mat.clone());
    let zero_nodes = plate.select_nodes(|_, p| {
        p.x.abs() < 1e-9 || (p.x - 1.0).abs() < 1e-9 || p.y.abs() < 1e-9
    });
    th2.bcs.push(ThermalBC::FixedTemp {
        nodes: zero_nodes,
        temp_c: 0.0,
    });
    for (i, p) in plate.nodes.iter().enumerate() {
        if (p.y - 1.0).abs() < 1e-9 && p.x > 1e-9 && (1.0 - p.x) > 1e-9 {
            th2.bcs.push(ThermalBC::FixedTemp {
                nodes: vec![i],
                temp_c: 100.0 * (std::f64::consts::PI * p.x).sin(),
            });
        }
    }
    let res2 = solve_thermal_steady(&plate, &th2).unwrap();
    // Exact center temperature at (0.5, 0.5): 100 * sinh(pi/2) / sinh(pi)
    let t_exact_mid = 100.0 * (std::f64::consts::FRAC_PI_2).sinh() / (std::f64::consts::PI).sinh();
    let mid_nodes =
        plate.select_nodes(|_, p| (p.x - 0.5).abs() < 1e-6 && (p.y - 0.5).abs() < 1e-6);
    let t_num_mid: f64 = mid_nodes
        .iter()
        .map(|&ni| res2.temperatures_c[ni])
        .sum::<f64>()
        / mid_nodes.len() as f64;
    let err_2d = (t_num_mid - t_exact_mid).abs() / t_exact_mid;
    assert!(
        err_2d < 0.01,
        "2D thermal exact={t_exact_mid:.4} C vs FEM={t_num_mid:.4} C (err={:.2}%)",
        err_2d * 100.0
    );

    // 4c. Transient cooling of low-Biot aluminum cube (lumped capacitance exact exponential)
    let cube = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.02, 0.02, 0.02), 2, 2, 2);
    let mut th_tr = ThermalProblem::new(mat.clone());
    let all_faces: Vec<usize> = (0..cube.surface_faces.len()).collect();
    let h_cool = 50.0; // Biot = h*L_c/k = 50*(0.02/6)/167 = 0.001 << 0.1!
    th_tr.bcs.push(ThermalBC::Convection {
        face_indices: all_faces,
        h_w_m2k: h_cool,
        ambient_c: 20.0,
    });
    let tr_res = solve_thermal_transient(&cube, &th_tr, 120.0, 2.0, 20, 0.5).unwrap();
    let t_end = 40.0; // seconds
    let vol = 0.02_f64.powi(3);
    let area = 6.0 * 0.02_f64.powi(2);
    let tau = mat.density * mat.specific_heat * vol / (h_cool * area);
    let t_exact_end = 20.0 + (120.0 - 20.0) * (-t_end / tau).exp();
    let err_tr = (tr_res.final_result.avg_temp_c - t_exact_end).abs() / t_exact_end;
    assert!(
        err_tr < 0.01,
        "Transient thermal exact={t_exact_end:.3} C vs FEM={:.3} C (err={:.2}%)",
        tr_res.final_result.avg_temp_c,
        err_tr * 100.0
    );
}

/// Golden Benchmark 5: Constrained Thermo-Elastic Expansion Exact Stress (sigma_xx = -E * alpha * dT).
#[test]
fn golden_thermo_elastic_constrained_bar_exact() {
    let mat = lookup_material("Steel_304").unwrap();
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.5, 0.05, 0.05), 5, 2, 2);
    let dt = 100.0; // +100 K uniform heating
    let mut prob = StaticProblem::new(mat.clone());
    // Constrain X at BOTH ends (x=0 and x=0.5), leave Y & Z free to expand transversely (roller on y=0, z=0)
    for (i, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 || (p.x - 0.5).abs() < 1e-9 {
            prob.constraints.push(NodeConstraint::roller_x(i));
        }
        if p.y.abs() < 1e-9 {
            prob.constraints.push(NodeConstraint::roller_y(i));
        }
        if p.z.abs() < 1e-9 {
            prob.constraints.push(NodeConstraint::roller_z(i));
        }
    }
    prob.loads.push(StructuralLoad::ThermalField {
        nodal_temp_c: vec![20.0 + dt; mesh.num_nodes()],
        ref_temp_c: 20.0,
    });
    let res = solve_static(&mesh, &prob).unwrap();
    let expected_sxx = -mat.youngs_modulus * mat.thermal_expansion * dt;
    let expected_vm = expected_sxx.abs();
    let err_vm = (res.max_von_mises - expected_vm).abs() / expected_vm;
    assert!(
        err_vm < 1e-4,
        "Thermo-elastic bar VM={:.3e} vs exact={:.3e} (err={err_vm:.3e})",
        res.max_von_mises,
        expected_vm
    );
}

/// Golden Benchmark 6: Cantilever Beam Natural Frequencies (1st & 2nd Bending Modes vs Euler-Bernoulli Exact).
#[test]
fn golden_cantilever_modal_frequencies_exact() {
    use voigt::modal::{ModalProblem, solve_modal};

    let mat = lookup_material("Al6061_T6").unwrap();
    let l: f64 = 1.0;
    let h: f64 = 0.04; // slender L/h = 25 (Euler-Bernoulli matches 3D continuum very tightly!)
    let b: f64 = 0.06; // b != h so Y-bending (f1) and Z-bending (f2) are distinct!
    let area = b * h;
    let i_y_bend = b * h.powi(3) / 12.0; // weaker axis (bending in Y)
    let i_z_bend = h * b.powi(3) / 12.0; // stiffer axis (bending in Z)

    let beta1: f64 = 1.875_104_07;
    let beta2: f64 = 4.694_091_13;
    let f1_exact = (beta1 * beta1) / (2.0 * std::f64::consts::PI * l * l)
        * (mat.youngs_modulus * i_y_bend / (mat.density * area)).sqrt();
    let f2_z_exact = (beta1 * beta1) / (2.0 * std::f64::consts::PI * l * l)
        * (mat.youngs_modulus * i_z_bend / (mat.density * area)).sqrt();
    let f3_y2_exact = (beta2 * beta2) / (2.0 * std::f64::consts::PI * l * l)
        * (mat.youngs_modulus * i_y_bend / (mat.density * area)).sqrt();

    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 20, 2, 2);
    let mut prob = ModalProblem::new(mat, 4);
    let fixed = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    prob.fix_nodes(&fixed);

    let res = solve_modal(&mesh, &prob).unwrap();
    let f1_num = res.modes[0].frequency_hz;
    let f2_num = res.modes[1].frequency_hz;
    let f3_num = res.modes[2].frequency_hz;

    let err1 = (f1_num - f1_exact).abs() / f1_exact;
    let err2 = (f2_num - f2_z_exact).abs() / f2_z_exact;
    let err3 = (f3_num - f3_y2_exact).abs() / f3_y2_exact;
    println!(
        "[Modal] Mode1={f1_num:.2}Hz (exact {f1_exact:.2}Hz, err={:.2}%) | Mode2={f2_num:.2}Hz (exact {f2_z_exact:.2}Hz, err={:.2}%) | Mode3={f3_num:.2}Hz (exact {f3_y2_exact:.2}Hz, err={:.2}%)",
        err1 * 100.0,
        err2 * 100.0,
        err3 * 100.0
    );
    assert!(err1 < 0.02, "Mode 1 freq error {:.2}% >= 2%", err1 * 100.0);
    assert!(err2 < 0.02, "Mode 2 freq error {:.2}% >= 2%", err2 * 100.0);
    assert!(err3 < 0.03, "Mode 3 freq error {:.2}% >= 3%", err3 * 100.0);
}

/// Golden Benchmark 7: Euler Column Linear Buckling Exact Critical Load P_cr = pi^2 * E * I / (4 * L^2).
#[test]
fn golden_euler_column_linear_buckling() {
    use voigt::modal::solve_buckling;

    let mat = lookup_material("Steel_304").unwrap();
    let l: f64 = 1.0;
    let h: f64 = 0.04;
    let b: f64 = 0.06;
    let i_min = b * h.powi(3) / 12.0;
    let p_cr_exact = std::f64::consts::PI.powi(2) * mat.youngs_modulus * i_min / (4.0 * l * l);

    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 16, 2, 2);
    let fixed: Vec<NodeConstraint> = mesh
        .select_nodes(|_, p| p.x.abs() < 1e-9)
        .into_iter()
        .map(NodeConstraint::fixed_all)
        .collect();
    let tip_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
    let p_ref = 1000.0; // 1 kN reference compressive load
    let loads = vec![StructuralLoad::TotalFaceForce {
        face_indices: tip_faces,
        total_force: Vec3::new(-p_ref, 0.0, 0.0),
    }];

    let res = solve_buckling(&mesh, mat, fixed, loads, 2).unwrap();
    assert!(!res.modes.is_empty());
    let p_cr_num = res.modes[0].load_factor * p_ref;
    let err = (p_cr_num - p_cr_exact).abs() / p_cr_exact;
    println!(
        "[Buckling] P_cr_num={p_cr_num:.1} N vs Euler P_cr_exact={p_cr_exact:.1} N (err={:.2}%)",
        err * 100.0
    );
    assert!(err < 0.03, "Euler buckling error {:.2}% >= 3%", err * 100.0);
}
