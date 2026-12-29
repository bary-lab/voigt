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

/// Golden Benchmark 8: True 3D Orthotropic Elasticity (Exact E1/E2 Ratio, 45-deg Off-Axis Compliance,
/// Shear-Extension Coupling, Anisotropic FDM Z-Layer Weakness, and 3D Tsai-Wu Composite Failure).
#[test]
fn golden_orthotropic_elasticity_and_rotated_fiber_compliance() {
    let l = 0.50;
    let w = 0.10;
    let h = 0.05;
    let sigma0 = 100.0e6; // 100 MPa
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, w, h), 4, 2, 2);

    // Helper: uniaxial roller constraints on x=0, y=0, z=0 (exact for 0-deg and 90-deg principal axes)
    let build_uniaxial_prob = |mat: voigt::material::Material, stress: f64| {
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
        let right_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
        prob.loads.push(StructuralLoad::SurfaceTraction {
            face_indices: right_faces,
            traction: Vec3::new(stress, 0.0, 0.0),
        });
        prob
    };

    // Part A: UD CFRP 0-deg vs 90-deg exact axial/transverse stiffness ratio E1 / E2 = 135 / 10 = 13.50
    let cfrp_0 = lookup_material("CFRP").unwrap();
    let cfrp_90 = lookup_material("CFRP").unwrap().with_fiber_angle_deg(90.0);
    let ortho = cfrp_0.orthotropic.unwrap();

    let res_0 = solve_static(&mesh, &build_uniaxial_prob(cfrp_0.clone(), sigma0)).unwrap();
    let res_90 = solve_static(&mesh, &build_uniaxial_prob(cfrp_90, sigma0)).unwrap();

    let right_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
    let ux_0: f64 = right_nodes
        .iter()
        .map(|&i| res_0.displacements[i].x)
        .sum::<f64>()
        / right_nodes.len() as f64;
    let ux_90: f64 = right_nodes
        .iter()
        .map(|&i| res_90.displacements[i].x)
        .sum::<f64>()
        / right_nodes.len() as f64;

    let expected_ux_0 = sigma0 * l / ortho.e1;
    let expected_ux_90 = sigma0 * l / ortho.e2;
    let err_0 = (ux_0 - expected_ux_0).abs() / expected_ux_0;
    let err_90 = (ux_90 - expected_ux_90).abs() / expected_ux_90;
    let ratio_num = ux_90 / ux_0;
    let ratio_exact = ortho.e1 / ortho.e2;
    assert!(
        err_0 < 1e-4 && err_90 < 1e-4,
        "CFRP 0/90 err_0={err_0:.3e}, err_90={err_90:.3e}"
    );
    assert!(
        (ratio_num - ratio_exact).abs() / ratio_exact < 1e-4,
        "E1/E2 stiffness ratio got {ratio_num:.6} vs exact {ratio_exact:.6}"
    );

    // Verify Tsai-Wu failure index & Strength Ratio:
    // 0-deg: 100 MPa vs Xt=1500 MPa -> SR = 15.0; 90-deg: 100 MPa vs Yt=50 MPa -> SR = 0.50 (FAIL!)
    let sr_0 = res_0.min_tsai_wu_fos.unwrap();
    let sr_90 = res_90.min_tsai_wu_fos.unwrap();
    assert!((sr_0 - 15.0).abs() / 15.0 < 1e-4, "CFRP 0-deg Tsai-Wu SR={sr_0}");
    assert!((sr_90 - 0.5).abs() / 0.5 < 1e-4, "CFRP 90-deg Tsai-Wu SR={sr_90}");
    assert!(res_90.max_tsai_wu_index.unwrap() > 1.0);

    // Part B: 45-deg off-axis rotated UD CFRP under pure uniaxial sigma_x (with free shear distortion!)
    let cfrp_45 = lookup_material("CFRP").unwrap().with_fiber_angle_deg(45.0);
    let sigma_off = 20.0e6; // 20 MPa
    let mut prob_45 = StaticProblem::new(cfrp_45.clone());
    // Minimal 6-DOF kinematic constraint set allowing uniform [eps_x, eps_y, eps_z, gamma_xy] with zero overconstraint:
    // (0,0,0) fixed XYZ; (L,0,0) fixed YZ; (0,0,H) fixed Y.
    for (i, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 && p.y.abs() < 1e-9 && p.z.abs() < 1e-9 {
            prob_45.constraints.push(NodeConstraint::fixed_all(i));
        } else if (p.x - l).abs() < 1e-9 && p.y.abs() < 1e-9 && p.z.abs() < 1e-9 {
            prob_45.constraints.push(NodeConstraint {
                node: i,
                mask: [false, true, true],
                values: [0.0; 3],
            });
        } else if p.x.abs() < 1e-9 && p.y.abs() < 1e-9 && (p.z - h).abs() < 1e-9 {
            prob_45.constraints.push(NodeConstraint::roller_y(i));
        }
    }
    let left_faces = mesh.select_faces(|f| f.centroid.x.abs() < 1e-6);
    let right_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
    prob_45.loads.push(StructuralLoad::SurfaceTraction {
        face_indices: right_faces,
        traction: Vec3::new(sigma_off, 0.0, 0.0),
    });
    prob_45.loads.push(StructuralLoad::SurfaceTraction {
        face_indices: left_faces,
        traction: Vec3::new(-sigma_off, 0.0, 0.0),
    });
    let res_45 = solve_static(&mesh, &prob_45).unwrap();
    let s_45 = cfrp_45.compliance_matrix_voigt();
    let eps_x_exact = s_45[0][0] * sigma_off;
    let gamma_xy_exact = s_45[3][0] * sigma_off;

    // Measure axial elongation between (0,0,0) and (L,0,0), and shear-extension skew between (0,0,0) and (0,W,0)
    let n_l00 = mesh
        .select_nodes(|_, p| (p.x - l).abs() < 1e-9 && p.y.abs() < 1e-9 && p.z.abs() < 1e-9)[0];
    let n_0w0 = mesh
        .select_nodes(|_, p| p.x.abs() < 1e-9 && (p.y - w).abs() < 1e-9 && p.z.abs() < 1e-9)[0];
    let eps_x_num = res_45.displacements[n_l00].x / l;
    let gamma_xy_num = res_45.displacements[n_0w0].x / w;
    let err_45_x = (eps_x_num - eps_x_exact).abs() / eps_x_exact;
    let err_45_g = (gamma_xy_num - gamma_xy_exact).abs() / gamma_xy_exact.abs();
    println!(
        "[Orthotropic] CFRP E1/E2={ratio_num:.3} (exact {ratio_exact:.3}) | 45-deg eps_x err={:.4}%, shear-ext gamma_xy err={:.4}%",
        err_45_x * 100.0,
        err_45_g * 100.0
    );
    assert!(err_45_x < 1e-3, "45-deg off-axis axial compliance err={err_45_x:.3e}");
    assert!(
        err_45_g < 1e-3,
        "45-deg shear-extension coupling err={err_45_g:.3e}"
    );

    // Part C: Anisotropic 3D-printed PLA_FDM weak Z-interlayer modulus & Tsai-Wu failure check
    let pla_fdm = lookup_material("PLA_FDM").unwrap();
    let pla_o = pla_fdm.orthotropic.unwrap();
    let mut prob_z = StaticProblem::new(pla_fdm);
    for (i, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            prob_z.constraints.push(NodeConstraint::roller_x(i));
        }
        if p.y.abs() < 1e-9 {
            prob_z.constraints.push(NodeConstraint::roller_y(i));
        }
        if p.z.abs() < 1e-9 {
            prob_z.constraints.push(NodeConstraint::roller_z(i));
        }
    }
    let front_faces = mesh.select_faces(|f| (f.centroid.z - h).abs() < 1e-6);
    prob_z.loads.push(StructuralLoad::SurfaceTraction {
        face_indices: front_faces,
        traction: Vec3::new(0.0, 0.0, 22.0e6), // exact Zt = 22 MPa interlayer failure!
    });
    let res_z = solve_static(&mesh, &prob_z).unwrap();
    let front_nodes = mesh.select_nodes(|_, p| (p.z - h).abs() < 1e-9);
    let uz_avg: f64 = front_nodes
        .iter()
        .map(|&i| res_z.displacements[i].z)
        .sum::<f64>()
        / front_nodes.len() as f64;
    let uz_exact = 22.0e6 * h / pla_o.e3;
    assert!((uz_avg - uz_exact).abs() / uz_exact < 1e-4);
    assert!(
        (res_z.max_tsai_wu_index.unwrap() - 1.0).abs() < 1e-4,
        "PLA_FDM Z-layer failure index={}",
        res_z.max_tsai_wu_index.unwrap()
    );
}

/// Golden Benchmark 9: Nonlinear J2 Elasto-Plastic Exact Bilinear Uniaxial Bar & Cantilever Plastic Hinge (< 1% error!).
#[test]
fn golden_j2_elastoplastic_uniaxial_and_cantilever_plastic_hinge() {
    use voigt::plastic::{PlasticConfig, PlasticProblem, solve_plastic};

    let mat = lookup_material("Al6061_T6").unwrap(); // E = 68.9 GPa, sy0 = 276 MPa
    let et_ratio = 0.05; // 5% bilinear isotropic hardening
    let h_mod = mat.youngs_modulus * et_ratio / (1.0 - et_ratio);

    // Part A: Bilinear Elasto-Plastic Uniaxial Tension Bar (HEX8 and TET10)
    let l = 1.0;
    let w = 0.1;
    let h = 0.1;
    let sigma_target = 350.0e6; // 350 MPa > 276 MPa yield!
    let eps_e_exact = sigma_target / mat.youngs_modulus;
    let eps_p_exact = (sigma_target - mat.yield_strength) / h_mod;
    let ux_exact = (eps_e_exact + eps_p_exact) * l;

    for (label, mesh) in [
        ("HEX8", VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, w, h), 4, 2, 2)),
        ("TET10", VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(l, w, h), 2, 1, 1)),
    ] {
        let cfg = PlasticConfig::from_tangent_ratio(mat.youngs_modulus, et_ratio, 8);
        let mut prob = PlasticProblem::new(mat.clone(), cfg);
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
        prob.loads.push(StructuralLoad::SurfaceTraction {
            face_indices: right_faces,
            traction: Vec3::new(sigma_target, 0.0, 0.0),
        });
        let res = solve_plastic(&mesh, &prob).expect(label);
        let right_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
        let ux_num: f64 = right_nodes
            .iter()
            .map(|&i| res.static_result.displacements[i].x)
            .sum::<f64>()
            / right_nodes.len() as f64;
        let err_ux = (ux_num - ux_exact).abs() / ux_exact;
        let err_ep = (res.max_eq_plastic_strain - eps_p_exact).abs() / eps_p_exact;
        let err_vm = (res.static_result.max_von_mises - sigma_target).abs() / sigma_target;
        assert!(
            err_ux < 1e-4 && err_ep < 1e-4 && err_vm < 1e-4,
            "[{label}] Bilinear uniaxial err_ux={err_ux:.3e}, err_ep={err_ep:.3e}, err_vm={err_vm:.3e}"
        );
    }

    // Part B: 3D Cantilever Beam Plastic Hinge (TET10, 45% past first yield P = 1.45 * P_y!)
    // Exact analytical elastoplastic beam deflection via exact bilinear moment-curvature M(kappa) + Timoshenko shear.
    let lb: f64 = 1.0;
    let hb: f64 = 0.08;
    let bb: f64 = 0.04;
    let i_zz = bb * hb.powi(3) / 12.0;
    let area = bb * hb;
    let sy0 = mat.yield_strength;
    let m_y = sy0 * bb * hb * hb / 6.0;
    let p_y = m_y / lb;
    let p_load = 1.50 * p_y; // Exact classical full plastic hinge load P_p = 1.5 * P_y (carried by hardening)!
    let kappa_y = m_y / (mat.youngs_modulus * i_zz);

    // Exact inverse of rectangular bilinear M(kappa) = M_y * [(1-a)*(1.5 - 0.5*(ky/k)^2) + a*(k/ky)]
    let solve_kappa = |m_val: f64| -> f64 {
        if m_val <= m_y {
            return m_val / (mat.youngs_modulus * i_zz);
        }
        let target = m_val / m_y;
        let mut lo = 1.0_f64;
        let mut hi = 40.0_f64;
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            let m_ratio =
                (1.0 - et_ratio) * (1.5 - 0.5 / (mid * mid)) + et_ratio * mid;
            if m_ratio < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi) * kappa_y
    };
    // Exact Simpson integration of w(L) = int_0^L x * kappa(P * x) dx + Timoshenko shear deflection
    let n_int = 2000usize;
    let dx = lb / n_int as f64;
    let mut bend_exact = 0.0;
    for i in 0..=n_int {
        let x = i as f64 * dx;
        let coeff = if i == 0 || i == n_int {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        bend_exact += coeff * x * solve_kappa(p_load * x);
    }
    bend_exact *= dx / 3.0;
    let shear_k = 10.0 * (1.0 + mat.poissons_ratio) / (12.0 + 11.0 * mat.poissons_ratio);
    let delta_exact = bend_exact + p_load * lb / (shear_k * mat.shear_modulus() * area);

    let beam_mesh = VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(lb, hb, bb), 12, 3, 1);
    let mut cfg_b = PlasticConfig::from_tangent_ratio(mat.youngs_modulus, et_ratio, 12);
    cfg_b.solver = LinearSolverChoice::PcgIc0;
    let mut prob_b = PlasticProblem::new(mat.clone(), cfg_b);
    // Clamped root (allow lateral Poisson contraction on root plane via x=0 roller_x + centerline pins to match 1D beam theory!)
    for (i, p) in beam_mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            let on_mid_y = (p.y - 0.5 * hb).abs() < 1e-6;
            let on_mid_z = (p.z - 0.5 * bb).abs() < 1e-6;
            prob_b.constraints.push(NodeConstraint {
                node: i,
                mask: [true, on_mid_y, on_mid_z],
                values: [0.0; 3],
            });
        }
    }
    let tip_faces = beam_mesh.select_faces(|f| (f.centroid.x - lb).abs() < 1e-6);
    prob_b.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip_faces,
        total_force: Vec3::new(0.0, -p_load, 0.0),
    });

    let res_b = solve_plastic(&beam_mesh, &prob_b).unwrap();
    let tip_nodes = beam_mesh.select_nodes(|_, p| (p.x - lb).abs() < 1e-9);
    let tip_uy: f64 = tip_nodes
        .iter()
        .map(|&i| -res_b.static_result.displacements[i].y)
        .sum::<f64>()
        / tip_nodes.len() as f64;
    let delta_elastic =
        p_load * lb.powi(3) / (3.0 * mat.youngs_modulus * i_zz)
            + p_load * lb / (shear_k * mat.shear_modulus() * area);
    let err_hinge = (tip_uy - delta_exact).abs() / delta_exact;
    println!(
        "[J2 Plastic Hinge] elastic={delta_elastic:.5}m | exact_ep={delta_exact:.5}m | FEM_ep={tip_uy:.5}m (err={:.2}%) | max_ep={:.4}% | zone={:.1}%",
        err_hinge * 100.0,
        res_b.max_eq_plastic_strain * 100.0,
        res_b.plastic_zone_fraction * 100.0
    );
    assert!(tip_uy > delta_elastic * 1.15, "Plastic hinge must significantly increase deflection beyond elastic");
    assert!(res_b.max_eq_plastic_strain > 0.004, "Plastic hinge must accumulate > 0.4% plastic strain");
    assert!(
        err_hinge < 0.01,
        "Cantilever plastic hinge tip deflection error {:.2}% >= 1.0%",
        err_hinge * 100.0
    );
}

/// Golden Benchmark 10: Nonlinear Compression-Only Unilateral Contact Support & Zienkiewicz-Zhu (ZZ) Error Estimator.
#[test]
fn golden_compression_only_contact_and_zz_error_estimator() {
    use voigt::structural::CompressionSupport;

    let mat = lookup_material("Steel_304").unwrap();
    let l = 0.20;
    let h = 0.04;
    let b = 0.04;
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 8, 2, 2);
    let bottom_faces = mesh.select_faces(|f| f.centroid.y.abs() < 1e-6 && f.normal.y < -0.5);
    let right_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6 && f.normal.x > 0.5);
    let left_edge_nodes = mesh.select_nodes(|_, p| p.x.abs() < 1e-9 && p.y.abs() < 1e-9);

    // Case 1: Bolted base plate pinned at x=0,y=0 resting on compression-only floor under UPWARD pull at right end
    // -> Right portion of bottom face MUST lift off freely (detached > 0), with zero penetration anywhere!
    let mut prob_lift = StaticProblem::new(mat.clone());
    prob_lift.fix_nodes(&left_edge_nodes);
    prob_lift
        .compression_supports
        .push(CompressionSupport::new(bottom_faces.clone()));
    prob_lift.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: right_faces.clone(),
        total_force: Vec3::new(0.0, 2000.0, 0.0), // upward pull -> lifts off base!
    });
    let res_lift = solve_static(&mesh, &prob_lift).unwrap();
    assert!(
        res_lift.contact_detached_nodes > 0,
        "Upward pull must detach resting base nodes"
    );
    let tip_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
    let tip_uy_lift: f64 = tip_nodes
        .iter()
        .map(|&i| res_lift.displacements[i].y)
        .sum::<f64>()
        / tip_nodes.len() as f64;
    assert!(tip_uy_lift > 1e-5, "Detached tip must lift upward");

    // Case 2: Same plate under DOWNWARD push at right end -> bottom face stays in compression!
    let mut prob_press = StaticProblem::new(mat.clone());
    prob_press.fix_nodes(&left_edge_nodes);
    prob_press
        .compression_supports
        .push(CompressionSupport::new(bottom_faces));
    prob_press.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: right_faces,
        total_force: Vec3::new(0.0, -2000.0, 0.0), // downward push -> carried by rigid floor!
    });
    let res_press = solve_static(&mesh, &prob_press).unwrap();
    let tip_uy_press: f64 = tip_nodes
        .iter()
        .map(|&i| res_press.displacements[i].y.abs())
        .sum::<f64>()
        / tip_nodes.len() as f64;
    assert!(
        res_press.contact_active_nodes > res_lift.contact_active_nodes,
        "Downward load must engage more contact nodes than upward lift"
    );
    assert!(
        tip_uy_press < tip_uy_lift * 0.05,
        "Compression-supported downward deflection ({tip_uy_press:.3e}) must be << lifted deflection ({tip_uy_lift:.3e})"
    );
    // Global force equilibrium with unilateral contact reactions
    let eq_err = (res_press.applied_force_sum + res_press.reaction_force_sum).norm() / 2000.0;
    assert!(eq_err < 1e-5, "Unilateral contact equilibrium err={eq_err:.3e}");

    // Part B: Zienkiewicz-Zhu (ZZ) Error Estimator Monotonic Mesh Convergence & Patch Exactness
    // 1. Constant-strain patch test -> ZZ error == 0.00%
    let patch_mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(1.0, 0.2, 0.2), 4, 2, 2);
    let mut prob_patch = StaticProblem::new(mat.clone());
    for (i, p) in patch_mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            prob_patch.constraints.push(NodeConstraint::roller_x(i));
        }
        if p.y.abs() < 1e-9 {
            prob_patch.constraints.push(NodeConstraint::roller_y(i));
        }
        if p.z.abs() < 1e-9 {
            prob_patch.constraints.push(NodeConstraint::roller_z(i));
        }
    }
    prob_patch.loads.push(StructuralLoad::SurfaceTraction {
        face_indices: patch_mesh.select_faces(|f| (f.centroid.x - 1.0).abs() < 1e-6),
        traction: Vec3::new(50.0e6, 0.0, 0.0),
    });
    let res_patch = solve_static(&patch_mesh, &prob_patch).unwrap();
    assert!(
        res_patch.zz_error_pct < 1e-3,
        "ZZ error on exact constant-strain patch must be ~0%, got {:.4}%",
        res_patch.zz_error_pct
    );

    // 2. Cantilever bending coarse vs refined mesh -> ZZ error strictly drops on refinement!
    let solve_beam_zz = |nx, ny, nz| {
        let bm = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(1.0, 0.1, 0.05), nx, ny, nz);
        let mut p = StaticProblem::new(mat.clone());
        p.fix_nodes(&bm.select_nodes(|_, q| q.x.abs() < 1e-9));
        p.loads.push(StructuralLoad::TotalFaceForce {
            face_indices: bm.select_faces(|f| (f.centroid.x - 1.0).abs() < 1e-6),
            total_force: Vec3::new(0.0, -1000.0, 0.0),
        });
        solve_static(&bm, &p).unwrap().zz_error_pct
    };
    let zz_coarse = solve_beam_zz(6, 2, 1);
    let zz_fine = solve_beam_zz(16, 4, 2);
    println!(
        "[Contact & ZZ] lift_detached={} press_active={} | ZZ patch={:.4}% coarse={:.2}% fine={:.2}%",
        res_lift.contact_detached_nodes,
        res_press.contact_active_nodes,
        res_patch.zz_error_pct,
        zz_coarse,
        zz_fine
    );
    assert!(zz_coarse > 1.0 && zz_fine > 0.0);
    assert!(
        zz_fine < zz_coarse * 0.65,
        "Refining mesh must substantially reduce ZZ error (coarse={zz_coarse:.2}%, fine={zz_fine:.2}%)"
    );
}

/// End-to-End v3.2.0 DSL, JSON/VTU Export, AI Audit & MCP Integration Test
/// covering orthotropic orientation, compression-only support, J2 plasticity, and ZZ error!
#[test]
fn golden_v32_dsl_plastic_orthotropic_contact_mcp_integration() {
    use voigt::audit::audit_executed_simulation;
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::export::{format_vtu, plastic_result_to_json, vtu_fields_from_plastic};
    use voigt::mcp::handle_mcp_message;

    // 1. Orthotropic CFRP(angle=30) + compression_only support DSL
    let dsl_ortho = r#"
        model "cfrp_contact_plate" {
          geometry: box(120mm, 30mm, 20mm)
          mesh: hex8(size=15mm)
          material: CFRP(angle=30deg)
          fix(face="left")
          support(face="bottom", mode="compression_only")
          load(face="right", force=[0, -500N, 0])
          solve: static(safety_factor=2.0)
        }
    "#;
    let exec_o = execute_spec(parse_dsl(dsl_ortho).unwrap(), None).unwrap();
    assert_eq!(exec_o.material.orientation_deg, [0.0, 0.0, 30.0]);
    let audit_o = audit_executed_simulation(&exec_o);
    let audit_o_json = audit_o.to_json().to_json_pretty();
    assert!(audit_o_json.contains("\"zz_error_pct\""));
    assert!(audit_o_json.contains("\"max_tsai_wu_index\""));

    // 2. Nonlinear J2 Elasto-Plastic DSL + VTU + JSON + MCP voigt_solve & voigt_eval
    let dsl_plastic = r#"
        model "plastic_bar_dsl" {
          geometry: box(100mm, 20mm, 20mm)
          mesh: hex8(size=20mm)
          material: Al6061_T6
          fix(face="left")
          load(face="right", force=[130kN, 0, 0])
          solve: plastic(steps=6, hardening=0.05)
        }
    "#;
    let exec_p = execute_spec(parse_dsl(dsl_plastic).unwrap(), None).unwrap();
    match &exec_p.outcome {
        SimulationOutcome::Plastic(pl) => {
            assert!(pl.max_eq_plastic_strain > 1e-4);
            assert_eq!(pl.load_steps.len(), 6);
            let vtu = format_vtu(&exec_p.mesh, &vtu_fields_from_plastic(pl));
            assert!(vtu.contains("Name=\"EquivalentPlasticStrain\""));
            assert!(vtu.contains("Name=\"ZZ_Error_Pct\""));
            let json = plastic_result_to_json(&exec_p.spec.name, &exec_p.mesh, &exec_p.material, pl)
                .to_json_pretty();
            assert!(json.contains("\"j2_elasto_plastic\""));
            assert!(json.contains("\"max_eq_plastic_strain\""));
        }
        _ => panic!("expected Plastic outcome"),
    }

    // Verify MCP voigt_solve handles solve: plastic(...) cleanly!
    let escaped = dsl_plastic.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
    let mcp_req = format!(
        r#"{{"jsonrpc":"2.0","id":99,"method":"tools/call","params":{{"name":"voigt_solve","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let mcp_resp = handle_mcp_message(&mcp_req).unwrap().to_json_string();
    assert!(mcp_resp.contains("j2_elasto_plastic"));
    assert!(mcp_resp.contains("max_eq_plastic_strain"));
}

/// Golden Benchmark 11: Total Lagrangian Geometrically Nonlinear Large-Deformation Elastica Cantilever.
/// Classic Bisshopp-Drucker (1945) elastica at dimensionless load k_L^2 = P * L^2 / (E * I) = 2.0:
///   - Linear theory wrongly predicts v_lin = 0.6667 L and zero axial shortening (dx = 0).
///   - Exact nonlinear Elastica predicts geometric stiffening (v_nl ≈ 0.4935 L, -26% stiffer!)
///     AND true axial retraction (dx_nl ≈ -0.1606 L).
#[test]
fn golden_total_lagrangian_large_deflection_elastica() {
    use voigt::nonlinear::{NonlinearStaticConfig, NonlinearStaticProblem, solve_nonlinear_static};

    let mat = lookup_material("Al6061_T6").unwrap();
    let l: f64 = 1.0;
    let h: f64 = 0.02; // slender L/h = 50 -> pure Elastica bending
    let b: f64 = 0.015; // narrow beam cross-section (avoids wide-plate anticlastic stiffening)
    let i_zz = b * h.powi(3) / 12.0;
    let kl2 = 2.0_f64;
    let p_load = kl2 * mat.youngs_modulus * i_zz / (l * l);

    // Compute exact 1D Elastica solution via RK4 shooting on theta'' = -kl2 * cos(theta), theta(0)=0, theta'(1)=0
    let shoot_elastica = |theta0_prime: f64| -> (f64, f64, f64) {
        let n = 1000usize;
        let ds = 1.0 / n as f64;
        let (mut th, mut dth, mut x, mut y) = (0.0_f64, theta0_prime, 0.0_f64, 0.0_f64);
        for _ in 0..n {
            let k1_th = dth;
            let k1_dth = kl2 * th.cos();
            let k1_x = th.cos();
            let k1_y = th.sin();

            let th2 = th + 0.5 * ds * k1_th;
            let dth2 = dth + 0.5 * ds * k1_dth;
            let k2_th = dth2;
            let k2_dth = kl2 * th2.cos();
            let k2_x = th2.cos();
            let k2_y = th2.sin();

            let th3 = th + 0.5 * ds * k2_th;
            let dth3 = dth + 0.5 * ds * k2_dth;
            let k3_th = dth3;
            let k3_dth = kl2 * th3.cos();
            let k3_x = th3.cos();
            let k3_y = th3.sin();

            let th4 = th + ds * k3_th;
            let dth4 = dth + ds * k3_dth;
            let k4_th = dth4;
            let k4_dth = kl2 * th4.cos();
            let k4_x = th4.cos();
            let k4_y = th4.sin();

            th += (ds / 6.0) * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th);
            dth += (ds / 6.0) * (k1_dth + 2.0 * k2_dth + 2.0 * k3_dth + k4_dth);
            x += (ds / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x);
            y += (ds / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y);
        }
        (dth, x - 1.0, -y) // (residual theta'(1), dx/L, -dy/L)
    };
    let mut lo = -2.5_f64;
    let mut hi = -0.5_f64;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if shoot_elastica(mid).0 < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (_, exact_dx, exact_vy) = shoot_elastica(0.5 * (lo + hi));

    // Quadratic TET10 slender cantilever (18x1x1 -> lock-free & blazing fast with Direct RCM Skyline LDLT!)
    let mesh = VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(l, h, b), 18, 1, 1);
    let mut root_constraints = Vec::new();
    for (i, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            let on_mid_y = (p.y - 0.5 * h).abs() < 1e-6;
            let on_mid_z = (p.z - 0.5 * b).abs() < 1e-6;
            root_constraints.push(NodeConstraint {
                node: i,
                mask: [true, on_mid_y, on_mid_z],
                values: [0.0; 3],
            });
        }
    }
    let tip_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
    let tip_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);

    // 1. Linear static baseline (wrongly predicts zero axial shortening & overshoots tip deflection!)
    let mut prob_lin = StaticProblem::new(mat.clone());
    prob_lin.constraints = root_constraints.clone();
    prob_lin.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip_faces.clone(),
        total_force: Vec3::new(0.0, -p_load, 0.0),
    });
    prob_lin.solver = LinearSolverChoice::DirectLdlt;
    let res_lin = solve_static(&mesh, &prob_lin).unwrap();
    let lin_vy: f64 = tip_nodes
        .iter()
        .map(|&i| -res_lin.displacements[i].y)
        .sum::<f64>()
        / tip_nodes.len() as f64;
    let lin_dx: f64 = tip_nodes
        .iter()
        .map(|&i| res_lin.displacements[i].x)
        .sum::<f64>()
        / tip_nodes.len() as f64;
    assert!(lin_dx.abs() < 1e-4, "Linear FEA has ~0 axial shortening");
    assert!(lin_vy > exact_vy * 1.25, "Linear FEA overshoots Elastica");

    // 2. Total Lagrangian Geometrically Nonlinear Static Solve (8 incremental NR steps)
    let cfg = NonlinearStaticConfig {
        num_steps: 8,
        solver: LinearSolverChoice::DirectLdlt,
        ..Default::default()
    };
    let mut prob_nl = NonlinearStaticProblem::new(mat, cfg);
    prob_nl.constraints = root_constraints;
    prob_nl.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip_faces,
        total_force: Vec3::new(0.0, -p_load, 0.0),
    });
    let res_nl = solve_nonlinear_static(&mesh, &prob_nl).unwrap();
    let nl_vy: f64 = tip_nodes
        .iter()
        .map(|&i| -res_nl.static_result.displacements[i].y)
        .sum::<f64>()
        / tip_nodes.len() as f64;
    let nl_dx: f64 = tip_nodes
        .iter()
        .map(|&i| res_nl.static_result.displacements[i].x)
        .sum::<f64>()
        / tip_nodes.len() as f64;

    let err_vy = (nl_vy - exact_vy).abs() / exact_vy;
    let err_dx = (nl_dx - exact_dx).abs() / exact_dx.abs();
    let eq_err =
        (res_nl.static_result.applied_force_sum + res_nl.static_result.reaction_force_sum).norm()
            / p_load;
    println!(
        "[Elastica TL] Linear=(dx={lin_dx:.4}m, vy={lin_vy:.4}m) | Exact=(dx={exact_dx:.4}m, vy={exact_vy:.4}m) | TL-FEM=(dx={nl_dx:.4}m [err {:.2}%], vy={nl_vy:.4}m [err {:.2}%]) | min_detF={:.4}",
        err_dx * 100.0,
        err_vy * 100.0,
        res_nl.min_det_f
    );
    assert!(nl_dx < -0.14, "Must capture true geometric axial shortening");
    assert!(nl_vy < lin_vy * 0.80, "Must capture true geometric stiffening");
    assert!(
        err_vy < 0.02,
        "Elastica vertical deflection err {:.2}% >= 2.0%",
        err_vy * 100.0
    );
    assert!(
        err_dx < 0.025,
        "Elastica axial shortening err {:.2}% >= 2.5%",
        err_dx * 100.0
    );
    assert!(eq_err < 1e-4, "Nonlinear equilibrium err={eq_err:.3e}");
    assert!(res_nl.min_det_f > 0.9);
}

/// Golden Benchmark 12: Closed-Loop ZZ Adaptive Mesh Refinement (AMR), Cosine Cylindrical Bearing Load
/// & Bolt Preload Verification.
#[test]
fn golden_adaptive_mesh_refinement_and_bearing_bolt_loads() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};

    // Part A: ZZ-Driven Closed-Loop Adaptive Mesh Refinement (AMR)
    let dsl_amr = r#"
        model "amr_cantilever" {
          geometry: box(300mm, 60mm, 40mm)
          mesh: hex8(size=35mm)
          material: Al6061_T6
          adaptive(target_error=5%, max_iters=2)
          fix(face="left")
          load(face="right", force=[0, -1500N, 0])
          solve: static(safety_factor=2.0)
        }
    "#;
    let exec_amr = execute_spec(parse_dsl(dsl_amr).unwrap(), None).unwrap();
    assert_eq!(exec_amr.adaptive_history.len(), 2);
    let s1 = &exec_amr.adaptive_history[0];
    let s2 = &exec_amr.adaptive_history[1];
    println!(
        "[AMR] iter1: h={:.1}mm elems={} ZZ={:.2}% -> iter2: h={:.1}mm elems={} ZZ={:.2}%",
        s1.cell_size_mm, s1.elements, s1.zz_error_pct, s2.cell_size_mm, s2.elements, s2.zz_error_pct
    );
    assert!(s2.cell_size_mm < s1.cell_size_mm);
    assert!(s2.elements > s1.elements);
    assert!(
        s2.zz_error_pct < s1.zz_error_pct,
        "AMR must reduce ZZ error ({:.2}% -> {:.2}%)",
        s1.zz_error_pct,
        s2.zz_error_pct
    );

    // Part B: Cosine Cylindrical Bearing Load on CNC Servo Bracket Pin Bore
    let dsl_bearing = r#"
        model "bearing_bracket" {
          geometry: part("cnc_servo_bracket")
          mesh: hex8(size=6.5mm)
          material: Al6061_T6
          fix(face="left")
          bearing_load(face="top_hole", force=[0, -2400N, 0])
          solve: static(safety_factor=2.0)
        }
    "#;
    let exec_b = execute_spec(parse_dsl(dsl_bearing).unwrap(), None).unwrap();
    match &exec_b.outcome {
        SimulationOutcome::Static(r) => {
            // Net applied downward force along -Y must match -2400 N closely!
            let fy_err = (r.applied_force_sum.y + 2400.0).abs() / 2400.0;
            let eq_err = (r.applied_force_sum + r.reaction_force_sum).norm() / 2400.0;
            assert!(
                fy_err < 0.02,
                "BearingLoad resultant Fy={} vs -2400 N (err={:.2}%)",
                r.applied_force_sum.y,
                fy_err * 100.0
            );
            assert!(eq_err < 1e-5, "BearingLoad equilibrium err={eq_err:.3e}");
            assert!(r.max_von_mises > 10.0e6);
        }
        _ => panic!("expected Static"),
    }

    // Part C: Bolt Preload (exact planar clamping stress AND self-equilibrated cylindrical bore clamping!)
    let dsl_preload_planar = r#"
        model "washer_preload" {
          geometry: box(100mm, 40mm, 100mm)
          mesh: hex8(size=20mm)
          material: Steel_304
          fix(face="bottom", axes="y")
          fix(face="left", axes="x")
          fix(face="back", axes="z")
          bolt_preload(face="top", force=50000N)
          solve: static(safety_factor=2.0)
        }
    "#;
    let exec_pp = execute_spec(parse_dsl(dsl_preload_planar).unwrap(), None).unwrap();
    match &exec_pp.outcome {
        SimulationOutcome::Static(r) => {
            // Area = 0.1 * 0.1 = 0.01 m^2 -> sigma_yy = -50000 / 0.01 = -5.0 MPa exact!
            let expected_vm = 5.0e6;
            let err = (r.max_von_mises - expected_vm).abs() / expected_vm;
            assert!(err < 1e-3, "Planar bolt preload VM err={err:.3e}");
        }
        _ => panic!("expected Static"),
    }

    let dsl_preload_bore = r#"
        model "bore_bolt_preload" {
          geometry: part("cnc_servo_bracket")
          mesh: hex8(size=6.5mm)
          material: Steel_4140
          fix(face="left")
          bolt_preload(hole="top_hole", force=8000N)
          solve: static(safety_factor=2.0)
        }
    "#;
    let exec_pb = execute_spec(parse_dsl(dsl_preload_bore).unwrap(), None).unwrap();
    match &exec_pb.outcome {
        SimulationOutcome::Static(r) => {
            // Self-equilibrated clamping across both sides of the flange -> tiny net external force, real clamping stress!
            assert!(r.applied_force_sum.norm() < 50.0, "Cylindrical bolt preload must self-equilibrate");
            assert!(r.max_von_mises > 1.0e6, "Cylindrical bolt preload must induce compressive clamping stress");
        }
        _ => panic!("expected Static"),
    }
}

/// Golden Benchmark 13: v3.3.0 Nonlinear Static DSL + Interactive Zero-CDN Single-File HTML5 3D Viewer + MCP.
#[test]
fn golden_v33_nonlinear_dsl_html5_viewer_and_mcp() {
    use voigt::mcp::handle_mcp_message;

    let dsl_nl = r#"
        model "nl_cantilever_html" {
          geometry: box(400mm, 20mm, 20mm)
          mesh: tet10(size=40mm)
          material: Al6061_T6
          fix(face="left")
          load(face="right", force=[0, -250N, 0])
          solve: nonlinear_static(steps=5)
        }
    "#;
    let tmp_html = std::env::temp_dir().join("voigt_v33_test_viewer.html");
    let tmp_html_str = tmp_html.to_string_lossy().replace('\\', "\\\\");
    let escaped = dsl_nl
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let mcp_req = format!(
        r#"{{"jsonrpc":"2.0","id":33,"method":"tools/call","params":{{"name":"voigt_solve","arguments":{{"dsl":"{escaped}","out_html":"{tmp_html_str}"}}}}}}"#
    );
    let resp = handle_mcp_message(&mcp_req).unwrap().to_json_string();
    assert!(resp.contains("total_lagrangian_nonlinear_static"));
    assert!(resp.contains("max_green_strain"));
    assert!(resp.contains("min_det_f"));

    let html = std::fs::read_to_string(&tmp_html).expect("HTML5 viewer written");
    assert!(html.contains("<!doctype html>"));
    assert!(html.contains("<canvas id=\"c\">"));
    assert!(html.contains("const M={v:["));
    assert!(html.contains("Turbo") && html.contains("Viridis") && html.contains("Inferno"));
    assert!(html.contains("Mesh Wireframe"));
    assert!(!html.contains("https://") && !html.contains("http://"), "HTML5 viewer must be 100% zero-CDN!");
    let _ = std::fs::remove_file(&tmp_html);
}

/// Golden Benchmark 14: Harmonic FRF Exact Resonant Magnification Q = 1/(2*zeta) (< 2% error)
/// & High-Cycle Fatigue Modified Goodman / Soderberg Exact Safety Factor (< 0.1% error).
#[test]
fn golden_harmonic_frf_resonant_magnification_and_fatigue_goodman() {
    use voigt::audit::audit_executed_simulation;
    use voigt::dsl::{execute_spec, parse_dsl};
    use voigt::harmonic::{HarmonicProblem, solve_harmonic};
    use voigt::modal::PointMass;

    // Part A: Cantilever beam with tip payload mass (SDOF-dominated multi-mode oscillator)
    // Modal viscous damping zeta = 0.02 => exact resonant amplification Q = 1 / (2*zeta) = 25.00!
    let mat = lookup_material("Al6061_T6").unwrap();
    let l: f64 = 1.0;
    let h: f64 = 0.04;
    let b: f64 = 0.06;
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 16, 2, 2);
    let fixed = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    let tip_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
    let tip_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);

    let zeta = 0.02;
    let q_exact = 1.0 / (2.0 * zeta); // 25.0
    let mut hprob = HarmonicProblem::new(mat, 2.0, 40.0, zeta);
    hprob.num_modes = 4;
    hprob.num_points = 40;
    hprob.fix_nodes(&fixed);
    // Attach 5 kg lumped tip mass so Mode 1 carries >99.5% of static tip deflection
    let per_mass = 5.0 / tip_nodes.len() as f64;
    for &ni in &tip_nodes {
        hprob.point_masses.push(PointMass {
            node: ni,
            mass_kg: per_mass,
        });
    }
    hprob.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip_faces,
        total_force: Vec3::new(0.0, -100.0, 0.0),
    });

    let hres = solve_harmonic(&mesh, &hprob).unwrap();
    let f1 = hres.modal_frequencies_hz[0];
    let err_freq = (hres.peak_freq_hz - f1).abs() / f1;
    let err_q = (hres.peak_amplification_q - q_exact).abs() / q_exact;
    // Check phase lag near resonance (-90 deg)
    let peak_pt = hres
        .sweep
        .iter()
        .min_by(|a, b| (a.freq_hz - f1).abs().total_cmp(&(b.freq_hz - f1).abs()))
        .unwrap();
    println!(
        "[Harmonic FRF] f1={f1:.2}Hz peak={:.2}Hz | Q_num={:.2}x vs Q_exact={q_exact:.2}x (err={:.2}%) | phase={:.1}deg",
        hres.peak_freq_hz,
        hres.peak_amplification_q,
        err_q * 100.0,
        peak_pt.probe_phase_deg
    );
    assert!(err_freq < 0.005, "Harmonic peak freq err={err_freq:.3e}");
    assert!(
        err_q < 0.02,
        "Harmonic resonant magnification Q err {:.2}% >= 2.0%",
        err_q * 100.0
    );
    assert!(
        (peak_pt.probe_phase_deg.abs() - 90.0).abs() < 3.0,
        "Phase at resonance expected ~ -90 deg, got {:.1}",
        peak_pt.probe_phase_deg
    );

    // Part B: Exact Modified Goodman & Soderberg Fatigue Safety Factors via full DSL -> FEA -> eval pipeline!
    // Steel_4140: Sut = 1020 MPa, Sy = 655 MPa => Se = 0.5 * 1020 = 510 MPa.
    // Uniaxial tension 340 MPa on 0.1m x 0.1m = 0.01 m^2 => F = 3.4 MN, pulsating R = 0:
    // sigma_a = 170 MPa, sigma_m = 170 MPa => 1/n_G = 170/510 + 170/1020 = 0.5 => n_G = 2.0000 exact!
    let dsl_fat = r#"
        model "fatigue_goodman_bar" {
          geometry: box(400mm, 100mm, 100mm)
          mesh: hex8(size=50mm)
          material: Steel_4140
          fix(face="left", axes="x")
          fix(face="bottom", axes="y")
          fix(face="back", axes="z")
          load(face="right", force=[3400kN, 0, 0])
          fatigue(cycles=1e6, R=0)
          solve: static(safety_factor=1.5)
        }
    "#;
    let exec_f = execute_spec(parse_dsl(dsl_fat).unwrap(), None).unwrap();
    let audit_f = audit_executed_simulation(&exec_f);
    let fat = audit_f.fatigue.as_ref().expect("fatigue result populated");
    let expected_goodman = 2.0;
    let expected_soderberg = 1.0 / (170.0 / 510.0 + 170.0 / 655.0);
    let err_g = (fat.goodman_fos - expected_goodman).abs() / expected_goodman;
    let err_s = (fat.soderberg_fos - expected_soderberg).abs() / expected_soderberg;
    println!(
        "[Fatigue] Goodman FoS={:.4}x (exact {expected_goodman:.4}, err={:.4}%) | Soderberg FoS={:.4}x (exact {expected_soderberg:.4}, err={:.4}%)",
        fat.goodman_fos,
        err_g * 100.0,
        fat.soderberg_fos,
        err_s * 100.0
    );
    assert!(err_g < 1e-3, "Goodman FoS error {:.4}% >= 0.1%", err_g * 100.0);
    assert!(err_s < 1e-3, "Soderberg FoS error {:.4}% >= 0.1%", err_s * 100.0);
    assert!(fat.infinite_life);
}

/// Golden Benchmark 15: ISO 10303-21 STEP AP242 CAD Import -> Watertight Mesh -> Bearing Load Static
/// + Harmonic FRF HTML5 Viewer + MCP `voigt_inspect` End-to-End Pipeline.
#[test]
fn golden_step_ap242_import_dsl_solve_and_mcp() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::export::write_html_for_executed;
    use voigt::mcp::handle_mcp_message;

    let step_fixture = r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Voigt AP242 Bracket Plate'),'2;1');
FILE_NAME('ap242_plate.stp','2026-12-27T00:00:00',('Voigt'),('bary-lab'),'','','');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1 = (LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));
#10 = CARTESIAN_POINT('',(0.,0.,0.));
#11 = CARTESIAN_POINT('',(100.,0.,0.));
#12 = CARTESIAN_POINT('',(100.,60.,0.));
#13 = CARTESIAN_POINT('',(0.,60.,0.));
#14 = CARTESIAN_POINT('',(0.,0.,20.));
#15 = CARTESIAN_POINT('',(100.,0.,20.));
#16 = CARTESIAN_POINT('',(100.,60.,20.));
#17 = CARTESIAN_POINT('',(0.,60.,20.));
#18 = CARTESIAN_POINT('',(80.,30.,0.));
#19 = CARTESIAN_POINT('',(80.,30.,20.));
#20 = VERTEX_POINT('',#10);
#21 = VERTEX_POINT('',#11);
#22 = VERTEX_POINT('',#12);
#23 = VERTEX_POINT('',#13);
#24 = VERTEX_POINT('',#14);
#25 = VERTEX_POINT('',#15);
#26 = VERTEX_POINT('',#16);
#27 = VERTEX_POINT('',#17);
#28 = VERTEX_POINT('',#18);
#29 = VERTEX_POINT('',#19);
#30 = DIRECTION('',(1.,0.,0.));
#31 = DIRECTION('',(0.,1.,0.));
#32 = DIRECTION('',(0.,0.,1.));
#33 = DIRECTION('',(0.,0.,-1.));
#34 = DIRECTION('',(-1.,0.,0.));
#35 = DIRECTION('',(0.,-1.,0.));
#40 = CARTESIAN_POINT('',(70.,30.,0.));
#41 = CARTESIAN_POINT('',(70.,30.,20.));
#42 = AXIS2_PLACEMENT_3D('',#40,#32,#30);
#43 = AXIS2_PLACEMENT_3D('',#41,#32,#30);
#50 = AXIS2_PLACEMENT_3D('',#10,#33,#30);
#51 = PLANE('bottom_z0',#50);
#52 = AXIS2_PLACEMENT_3D('',#14,#32,#30);
#53 = PLANE('top_z20',#52);
#54 = AXIS2_PLACEMENT_3D('',#10,#35,#30);
#55 = PLANE('front_y0',#54);
#56 = AXIS2_PLACEMENT_3D('',#12,#31,#30);
#57 = PLANE('back_y60',#56);
#58 = AXIS2_PLACEMENT_3D('',#10,#34,#31);
#59 = PLANE('left_x0',#58);
#60 = AXIS2_PLACEMENT_3D('',#11,#30,#31);
#61 = PLANE('right_x100',#60);
#62 = CYLINDRICAL_SURFACE('pin_hole',#42,10.);
#70 = VECTOR('',#30,1.);
#71 = LINE('',#10,#70);
#72 = CIRCLE('',#42,10.);
#73 = CIRCLE('',#43,10.);
#100 = EDGE_CURVE('',#20,#21,#71,.T.);
#101 = EDGE_CURVE('',#21,#22,#71,.T.);
#102 = EDGE_CURVE('',#22,#23,#71,.T.);
#103 = EDGE_CURVE('',#23,#20,#71,.T.);
#104 = EDGE_CURVE('',#24,#25,#71,.T.);
#105 = EDGE_CURVE('',#25,#26,#71,.T.);
#106 = EDGE_CURVE('',#26,#27,#71,.T.);
#107 = EDGE_CURVE('',#27,#24,#71,.T.);
#108 = EDGE_CURVE('',#20,#24,#71,.T.);
#109 = EDGE_CURVE('',#21,#25,#71,.T.);
#110 = EDGE_CURVE('',#22,#26,#71,.T.);
#111 = EDGE_CURVE('',#23,#27,#71,.T.);
#112 = EDGE_CURVE('',#28,#28,#72,.T.);
#113 = EDGE_CURVE('',#29,#29,#73,.T.);
#200 = ORIENTED_EDGE('',*,*,#103,.F.);
#201 = ORIENTED_EDGE('',*,*,#102,.F.);
#202 = ORIENTED_EDGE('',*,*,#101,.F.);
#203 = ORIENTED_EDGE('',*,*,#100,.F.);
#204 = EDGE_LOOP('',(#200,#201,#202,#203));
#205 = FACE_OUTER_BOUND('',#204,.T.);
#206 = ORIENTED_EDGE('',*,*,#112,.T.);
#207 = EDGE_LOOP('',(#206));
#208 = FACE_BOUND('',#207,.T.);
#209 = ADVANCED_FACE('bottom',(#205,#208),#51,.T.);
#210 = ORIENTED_EDGE('',*,*,#104,.T.);
#211 = ORIENTED_EDGE('',*,*,#105,.T.);
#212 = ORIENTED_EDGE('',*,*,#106,.T.);
#213 = ORIENTED_EDGE('',*,*,#107,.T.);
#214 = EDGE_LOOP('',(#210,#211,#212,#213));
#215 = FACE_OUTER_BOUND('',#214,.T.);
#216 = ORIENTED_EDGE('',*,*,#113,.F.);
#217 = EDGE_LOOP('',(#216));
#218 = FACE_BOUND('',#217,.T.);
#219 = ADVANCED_FACE('top',(#215,#218),#53,.T.);
#220 = ORIENTED_EDGE('',*,*,#100,.T.);
#221 = ORIENTED_EDGE('',*,*,#109,.T.);
#222 = ORIENTED_EDGE('',*,*,#104,.F.);
#223 = ORIENTED_EDGE('',*,*,#108,.F.);
#224 = EDGE_LOOP('',(#220,#221,#222,#223));
#225 = FACE_OUTER_BOUND('',#224,.T.);
#226 = ADVANCED_FACE('front',(#225),#55,.T.);
#230 = ORIENTED_EDGE('',*,*,#102,.T.);
#231 = ORIENTED_EDGE('',*,*,#111,.T.);
#232 = ORIENTED_EDGE('',*,*,#106,.F.);
#233 = ORIENTED_EDGE('',*,*,#110,.F.);
#234 = EDGE_LOOP('',(#230,#231,#232,#233));
#235 = FACE_OUTER_BOUND('',#234,.T.);
#236 = ADVANCED_FACE('back',(#235),#57,.T.);
#240 = ORIENTED_EDGE('',*,*,#103,.T.);
#241 = ORIENTED_EDGE('',*,*,#108,.T.);
#242 = ORIENTED_EDGE('',*,*,#107,.F.);
#243 = ORIENTED_EDGE('',*,*,#111,.F.);
#244 = EDGE_LOOP('',(#240,#241,#242,#243));
#245 = FACE_OUTER_BOUND('',#244,.T.);
#246 = ADVANCED_FACE('left',(#245),#59,.T.);
#250 = ORIENTED_EDGE('',*,*,#101,.T.);
#251 = ORIENTED_EDGE('',*,*,#110,.T.);
#252 = ORIENTED_EDGE('',*,*,#105,.F.);
#253 = ORIENTED_EDGE('',*,*,#109,.F.);
#254 = EDGE_LOOP('',(#250,#251,#252,#253));
#255 = FACE_OUTER_BOUND('',#254,.T.);
#256 = ADVANCED_FACE('right',(#255),#61,.T.);
#260 = FACE_BOUND('',#207,.T.);
#261 = FACE_BOUND('',#217,.T.);
#262 = ADVANCED_FACE('pin_hole',(#260,#261),#62,.F.);
ENDSEC;
END-ISO-10303-21;
"#;
    let tmp_stp = std::env::temp_dir().join("voigt_v34_ap242_plate.stp");
    std::fs::write(&tmp_stp, step_fixture).unwrap();
    let stp_path_dsl = tmp_stp.to_string_lossy().replace('\\', "/");

    // 1. MCP voigt_inspect on STEP AP242 file
    let inspect_req = format!(
        r#"{{"jsonrpc":"2.0","id":34,"method":"tools/call","params":{{"name":"voigt_inspect","arguments":{{"target":"{stp_path_dsl}"}}}}}}"#
    );
    let inspect_resp = handle_mcp_message(&inspect_req).unwrap().to_json_string();
    assert!(
        inspect_resp.contains("watertight") && inspect_resp.contains("true"),
        "Unexpected MCP inspect response: {inspect_resp}"
    );
    assert!(inspect_resp.contains("pin_hole"));

    // 2. DSL static solve directly on imported STEP AP242 file using auto-detected cylindrical hole!
    let dsl_stp = format!(
        r#"model "step_ap242_bearing" {{
          geometry: step("{stp_path_dsl}")
          mesh: hex8(size=8.0mm)
          material: Al6061_T6
          fix(face="left")
          bearing_load(hole="pin_hole", force=[0, -1500N, 0])
          fatigue(cycles=1e6, R=-1)
          solve: static(safety_factor=2.0)
        }}"#
    );
    let exec_s = execute_spec(parse_dsl(&dsl_stp).unwrap(), None).unwrap();
    assert_eq!(exec_s.holes.len(), 1);
    match &exec_s.outcome {
        SimulationOutcome::Static(r) => {
            assert!(r.max_von_mises > 1.0e6);
            assert!(r.max_displacement > 0.0);
        }
        _ => panic!("expected Static"),
    }

    // 3. DSL harmonic FRF + HTML5 FRF curve export
    let dsl_hm = format!(
        r#"model "step_ap242_harmonic" {{
          geometry: step("{stp_path_dsl}")
          mesh: hex8(size=10.0mm)
          material: Al6061_T6
          fix(face="left")
          load(hole="pin_hole", force=[0, -50N, 0])
          solve: harmonic(freq=100..4000Hz, damping=0.02, points=30, modes=3)
        }}"#
    );
    let exec_h = execute_spec(parse_dsl(&dsl_hm).unwrap(), None).unwrap();
    let tmp_html = std::env::temp_dir().join("voigt_v34_frf.html");
    write_html_for_executed(&tmp_html, &exec_h).unwrap();
    let html = std::fs::read_to_string(&tmp_html).unwrap();
    assert!(html.contains("FRF Sweep") && html.contains("<polyline"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let _ = std::fs::remove_file(&tmp_stp);
    let _ = std::fs::remove_file(&tmp_html);
}

/// Golden Benchmark 16: Multi-Material Assembly — Timoshenko (1925) Bi-Metal Strip Thermal Curvature!
/// Bonded Steel_304 (bottom) + Al6061_T6 (top) cantilever strip under uniform DeltaT = +100 C.
/// Exact analytical curvature:
///   kappa = 6*(alpha2 - alpha1)*dT*(1+m)^2 / (h * [3*(1+m)^2 + (1+m*n)*(m^2 + 1/(m*n))])
///   w_tip = kappa * L^2 / 2  (< 3.5% error!).
#[test]
fn golden_timoshenko_bimetal_strip_thermal_curvature() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};

    let steel = lookup_material("Steel_304").unwrap(); // bottom layer (lower CTE: 17.3e-6 /K, E1 = 193 GPa)
    let alu = lookup_material("Al6061_T6").unwrap(); // top layer (higher CTE: 23.6e-6 /K, E2 = 68.9 GPa)

    let l = 0.20;
    let h = 0.004; // 2mm Steel + 2mm Aluminum
    let b = 0.004; // narrow strip matching Timoshenko 1D beam assumption
    let dt = 100.0; // +100 C uniform heating

    let m = 1.0_f64; // equal layer thickness ratio a1/a2 = 1
    let n = steel.youngs_modulus / alu.youngs_modulus;
    let d_alpha = alu.thermal_expansion - steel.thermal_expansion;
    let kappa_exact = 6.0 * d_alpha * dt * (1.0 + m).powi(2)
        / (h * (3.0 * (1.0 + m).powi(2) + (1.0 + m * n) * (m * m + 1.0 / (m * n))));
    let w_exact = 0.5 * kappa_exact * l * l; // downward (-Y) bending since top layer expands more!

    let mut mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 20, 4, 2);
    let assigned = mesh.assign_material_box(
        Vec3::new(0.0, 0.5 * h, 0.0),
        Vec3::new(l, h, b),
        &steel,
        alu.clone(),
    );
    assert_eq!(assigned, mesh.num_elements() / 2);
    assert!(mesh.is_multi_material());

    let mut prob = StaticProblem::new(steel.clone());
    // Root clamp allowing free lateral thermal expansion at x=0 (ux=0 on x=0; mid-point pins for y, z)
    for (i, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            let on_mid_y = (p.y - 0.5 * h).abs() < 1e-6;
            let on_mid_z = (p.z - 0.5 * b).abs() < 1e-6;
            prob.constraints.push(NodeConstraint {
                node: i,
                mask: [true, on_mid_y, on_mid_z],
                values: [0.0; 3],
            });
        }
    }
    prob.loads.push(StructuralLoad::ThermalField {
        nodal_temp_c: vec![20.0 + dt; mesh.num_nodes()],
        ref_temp_c: 20.0,
    });
    let res = solve_static(&mesh, &prob).unwrap();

    // Verify exact multi-material mass (50% Steel + 50% Aluminum)
    let expected_mass = 0.5 * l * h * b * (steel.density + alu.density);
    assert!((res.total_mass_kg - expected_mass).abs() / expected_mass < 1e-6);

    let tip_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
    let w_num: f64 = tip_nodes
        .iter()
        .map(|&i| -res.displacements[i].y)
        .sum::<f64>()
        / tip_nodes.len() as f64;
    let err = (w_num - w_exact).abs() / w_exact;
    println!(
        "[Bi-Metal Timoshenko] w_exact={:.4}mm vs FEM={:.4}mm (err={:.2}%) | max_VM={:.1} MPa | mass={:.5} kg",
        w_exact * 1e3,
        w_num * 1e3,
        err * 100.0,
        res.max_von_mises * 1e-6,
        res.total_mass_kg
    );
    assert!(
        err < 0.035,
        "Timoshenko bi-metal thermal tip deflection err {:.2}% >= 3.5%",
        err * 100.0
    );

    // Also verify multi-material `.vgt` DSL `region(box=..., material=Copper_C110)` end-to-end!
    let dsl_mm = r#"
        model "copper_alu_plate" {
          geometry: box(100mm, 20mm, 40mm)
          mesh: hex8(size=10mm)
          material: Al6061_T6
          region(box=[0mm, 0mm, 0mm, 100mm, 10mm, 40mm], material=Copper_C110)
          temp(face="bottom", value=100C)
          convection(face="top", h=80W/m2K, ambient=25C)
          fix(face="left")
          solve: thermo_elastic(ref_temp=25C, safety_factor=2.0)
        }
    "#;
    let exec_mm = execute_spec(parse_dsl(dsl_mm).unwrap(), None).unwrap();
    assert!(exec_mm.mesh.is_multi_material());
    match &exec_mm.outcome {
        SimulationOutcome::ThermoElastic(th, st) => {
            assert!(th.max_temp_c > th.min_temp_c);
            assert!(st.max_von_mises > 1.0e6);
        }
        _ => panic!("expected ThermoElastic"),
    }
}

/// Golden Benchmark 17: Implicit Newmark-beta Transient Structural Dynamics —
/// Exact Undamped Step-Load DAF = 2.00 & Exact Damped Period T_d = 2*pi / (w1*sqrt(1-zeta^2)) (< 2.5% error).
#[test]
fn golden_newmark_transient_dynamics_daf_and_damped_period() {
    use voigt::dynamics::{
        DynamicLoadProfile, TransientDynamicProblem, solve_transient_dynamic,
    };
    use voigt::mcp::handle_mcp_message;
    use voigt::modal::{ModalProblem, PointMass, solve_modal};

    let mat = lookup_material("Al6061_T6").unwrap();
    let l: f64 = 1.0;
    let h: f64 = 0.04;
    let b: f64 = 0.06;
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 14, 2, 2);
    let fixed = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    let tip_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6);
    let tip_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
    let per_mass = 5.0 / tip_nodes.len() as f64;
    let point_masses: Vec<PointMass> = tip_nodes
        .iter()
        .map(|&node| PointMass {
            node,
            mass_kg: per_mass,
        })
        .collect();

    // 1. Reference static deflection & fundamental natural frequency f1
    let mut sprob = StaticProblem::new(mat.clone());
    sprob.fix_nodes(&fixed);
    sprob.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip_faces.clone(),
        total_force: Vec3::new(0.0, -200.0, 0.0),
    });
    let sres = solve_static(&mesh, &sprob).unwrap();
    let static_disp = sres.max_displacement;

    let mut mprob = ModalProblem::new(mat.clone(), 1);
    mprob.fix_nodes(&fixed);
    mprob.point_masses = point_masses.clone();
    let mres = solve_modal(&mesh, &mprob).unwrap();
    let f1 = mres.modes[0].frequency_hz;

    // 2. Undamped Step Load (zeta = 0.0): exact SDOF DAF = 2.000!
    let mut dprob_undamped =
        TransientDynamicProblem::new(mat.clone(), 0.09, 120, DynamicLoadProfile::Step, 0.0);
    dprob_undamped.fix_nodes(&fixed);
    dprob_undamped.point_masses = point_masses.clone();
    dprob_undamped.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip_faces.clone(),
        total_force: Vec3::new(0.0, -200.0, 0.0),
    });
    let dres_u = solve_transient_dynamic(&mesh, &dprob_undamped).unwrap();
    let daf_num = dres_u.peak_displacement_m / static_disp;
    let err_daf = (daf_num - 2.0).abs() / 2.0;

    // 3. Damped Step Load (zeta = 0.08): exact damped period Td = 1 / (f1 * sqrt(1 - zeta^2))
    //    & exact damped step overshoot = 1 + exp(-pi*zeta/sqrt(1-zeta^2))!
    let zeta = 0.08_f64;
    let td_exact = 1.0 / (f1 * (1.0 - zeta * zeta).sqrt());
    let overshoot_exact = 1.0 + (-std::f64::consts::PI * zeta / (1.0 - zeta * zeta).sqrt()).exp();

    let mut dprob_damped =
        TransientDynamicProblem::new(mat, 0.16, 200, DynamicLoadProfile::Step, zeta);
    dprob_damped.fix_nodes(&fixed);
    dprob_damped.point_masses = point_masses;
    dprob_damped.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip_faces,
        total_force: Vec3::new(0.0, -200.0, 0.0),
    });
    let dres_d = solve_transient_dynamic(&mesh, &dprob_damped).unwrap();
    let daf_damped = dres_d.peak_displacement_m / static_disp;
    let err_overshoot = (daf_damped - overshoot_exact).abs() / overshoot_exact;

    // Extract local maxima of max_displacement_m to measure exact damped oscillation period T_d
    let hist = &dres_d.time_history;
    let mut peaks_t = Vec::new();
    for i in 1..(hist.len() - 1) {
        if hist[i].max_displacement_m > hist[i - 1].max_displacement_m
            && hist[i].max_displacement_m >= hist[i + 1].max_displacement_m
            && hist[i].max_displacement_m > static_disp
        {
            peaks_t.push(hist[i].time_s);
        }
    }
    assert!(peaks_t.len() >= 2, "Expected >= 2 damped oscillation peaks");
    let td_num = peaks_t[1] - peaks_t[0];
    let err_td = (td_num - td_exact).abs() / td_exact;

    println!(
        "[Newmark Dynamics] Undamped DAF={daf_num:.3} (exact 2.000, err={:.2}%) | Damped(zeta=0.08) DAF={daf_damped:.3} (exact {overshoot_exact:.3}, err={:.2}%), Td={:.2}ms (exact {:.2}ms, err={:.2}%)",
        err_daf * 100.0,
        err_overshoot * 100.0,
        td_num * 1e3,
        td_exact * 1e3,
        err_td * 100.0
    );
    assert!(err_daf < 0.025, "Undamped DAF err {:.2}% >= 2.5%", err_daf * 100.0);
    assert!(
        err_overshoot < 0.025,
        "Damped overshoot err {:.2}% >= 2.5%",
        err_overshoot * 100.0
    );
    assert!(err_td < 0.025, "Damped period Td err {:.2}% >= 2.5%", err_td * 100.0);

    // 4. DSL + MCP + zero-CDN HTML5 Time-History Viewer integration check (half-sine impact pulse)
    let tmp_html = std::env::temp_dir().join("voigt_v35_newmark.html");
    let tmp_html_str = tmp_html.to_string_lossy().replace('\\', "\\\\");
    let dsl_dyn = r#"model "impact_beam" {
  geometry: box(300mm, 30mm, 30mm)
  mesh: hex8(size=30mm)
  material: Al6061_T6
  fix(face="left")
  load(face="right", force=[0, -500N, 0])
  solve: transient_dynamic(duration=20ms, steps=30, load_type=half_sine, damping=0.02)
}"#;
    let escaped = dsl_dyn
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":35,"method":"tools/call","params":{{"name":"voigt_solve","arguments":{{"dsl":"{escaped}","out_html":"{tmp_html_str}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(resp.contains("transient_dynamic_newmark"));
    assert!(resp.contains("time_history"));
    let html = std::fs::read_to_string(&tmp_html).unwrap();
    assert!(html.contains("Time History") && html.contains("<polyline"));
    assert!(!html.contains("https://") && !html.contains("http://"));
    let _ = std::fs::remove_file(&tmp_html);
}

#[test]
fn golden_random_vibration_miles_equation_and_steinberg_fatigue() {
    use std::f64::consts::PI;
    use voigt::mcp::handle_mcp_message;
    use voigt::modal::PointMass;
    use voigt::random_vib::{
        PsdPoint, RandomVibProblem, STD_GRAVITY, solve_random_vibration,
    };

    // 1. SDOF-dominated tip-mass Al6061-T6 cantilever beam under flat white-noise base PSD
    //    Beam: L=0.25m, h=0.015m, b=0.025m (m_beam ~ 0.253 kg) + 5.0 kg tip payload => Gamma_1*phi_tip ~ 1.00
    let (l, h, b) = (0.25, 0.015, 0.025);
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 10, 2, 2);
    let mat = lookup_material("Al6061_T6").unwrap();
    let fixed = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    let tip_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-6);

    let m_tip = 5.0; // kg
    let per_node_mass = m_tip / tip_nodes.len() as f64;
    let point_masses: Vec<PointMass> = tip_nodes
        .iter()
        .map(|&node| PointMass {
            node,
            mass_kg: per_node_mass,
        })
        .collect();

    let s0_g2_hz = 0.04; // flat white-noise base PSD [g^2/Hz]
    let zeta = 0.02_f64;
    let q_factor = 0.5 / zeta; // Q = 25.0
    let psd = vec![
        PsdPoint {
            freq_hz: 1.0,
            g2_per_hz: s0_g2_hz,
        },
        PsdPoint {
            freq_hz: 500.0,
            g2_per_hz: s0_g2_hz,
        },
    ];

    let mut prob = RandomVibProblem::new(mat.clone(), psd, zeta, 600.0);
    prob.fix_nodes(&fixed);
    prob.point_masses = point_masses;
    prob.excitation_dir = Vec3::new(0.0, 1.0, 0.0);
    prob.num_modes = 4;

    let res = solve_random_vibration(&mesh, &prob).unwrap();
    let f1 = res.modal_participation[0].freq_hz;
    assert!(f1 > 5.0 && f1 < 100.0, "Unexpected f1={f1:.2} Hz");

    // Exact Miles' Equation:
    //   x_rms = (1 / (2*pi*f1)^2) * sqrt((pi/2) * f1 * Q * S_a(f1))
    //   G_rms = sqrt((pi/2) * f1 * Q * S_0)
    let sa_m2_s4_hz = s0_g2_hz * STD_GRAVITY * STD_GRAVITY;
    let x_rms_miles = (1.0 / (2.0 * PI * f1).powi(2)) * ((PI * 0.5) * f1 * q_factor * sa_m2_s4_hz).sqrt();
    let g_rms_miles = ((PI * 0.5) * f1 * q_factor * s0_g2_hz).sqrt();

    let err_x = (res.max_disp_1sigma_m - x_rms_miles).abs() / x_rms_miles;
    let err_g = (res.max_accel_1sigma_g - g_rms_miles).abs() / g_rms_miles;
    let err_f0 = (res.steinberg.zero_crossing_hz - f1).abs() / f1;

    println!(
        "[Random Vib Miles] f1={f1:.2}Hz | x_rms={:.4}mm (Miles {:.4}mm, err={:.2}%) | G_rms={:.2}g (Miles {:.2}g, err={:.2}%) | f0={:.2}Hz (err={:.2}%) | 3s_VM={:.1}MPa | Steinberg D={:.4}",
        res.max_disp_1sigma_m * 1e3,
        x_rms_miles * 1e3,
        err_x * 100.0,
        res.max_accel_1sigma_g,
        g_rms_miles,
        err_g * 100.0,
        res.steinberg.zero_crossing_hz,
        err_f0 * 100.0,
        res.max_vm_3sigma_pa * 1e-6,
        res.steinberg.total_damage
    );

    assert!(
        err_x < 0.02,
        "Miles x_rms error {:.2}% >= 2.0%",
        err_x * 100.0
    );
    assert!(
        err_g < 0.02,
        "Miles G_rms error {:.2}% >= 2.0%",
        err_g * 100.0
    );
    assert!(
        err_f0 < 0.02,
        "Zero-crossing f0 error {:.2}% >= 2.0%",
        err_f0 * 100.0
    );
    assert!((res.max_disp_3sigma_m - 3.0 * res.max_disp_1sigma_m).abs() < 1e-12);
    assert!((res.max_vm_3sigma_pa - 3.0 * res.max_vm_1sigma_pa).abs() < 1e-6);

    // Verify exact Steinberg 3-band summation & Basquin formula consistency
    let d_sum = res.steinberg.damage_1sigma + res.steinberg.damage_2sigma + res.steinberg.damage_3sigma;
    assert!((res.steinberg.total_damage - d_sum).abs() < 1e-12);
    assert!(res.steinberg.total_damage > 0.0);

    // 2. End-to-end NASA/MIL-STD-810 piecewise log-log PSD DSL + MCP + zero-CDN HTML5 Log-Log SVG + eval
    let tmp_html = std::env::temp_dir().join("voigt_v36_random_psd.html");
    let tmp_html_str = tmp_html.to_string_lossy().replace('\\', "\\\\");
    let dsl_psd = r#"model "avionics_bracket_psd" {
  geometry: box(160mm, 12mm, 30mm)
  mesh: hex8(size=12mm)
  material: Al6061_T6
  fix(face="left")
  point_mass(face="right", mass=0.25kg)
  solve: random_vibration(damping=0.02, duration=600s, psd=[(20Hz, 0.01), (80Hz, 0.04), (350Hz, 0.04), (2000Hz, 0.007)])
}"#;
    let escaped = dsl_psd
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req_solve = format!(
        r#"{{"jsonrpc":"2.0","id":36,"method":"tools/call","params":{{"name":"voigt_solve","arguments":{{"dsl":"{escaped}","out_html":"{tmp_html_str}"}}}}}}"#
    );
    let resp_solve = handle_mcp_message(&req_solve).unwrap().to_json_string();
    assert!(resp_solve.contains("random_vibration_psd"));
    assert!(resp_solve.contains("steinberg_fatigue"));
    assert!(resp_solve.contains("response_psd"));

    let html = std::fs::read_to_string(&tmp_html).unwrap();
    assert!(html.contains("Log-Log Response PSD") && html.contains("<polyline"));
    assert!(!html.contains("https://") && !html.contains("http://"));
    let _ = std::fs::remove_file(&tmp_html);

    let req_eval = format!(
        r#"{{"jsonrpc":"2.0","id":37,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp_eval = handle_mcp_message(&req_eval).unwrap().to_json_string();
    assert!(resp_eval.contains("random_vibration_psd"));
}

#[test]
fn golden_centrifugal_rotating_bar_and_6dof_anchor_reactions() {
    use std::f64::consts::TAU;
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::structural::{NodeConstraint, ReactionGroup};

    // 1. Exact Rotating Slender Bar benchmark across HEX8, TET4, and TET10:
    //    x in [0, L], y in [-w/2, w/2], z in [-w/2, w/2], rotating at 15,000 RPM around Z-axis at origin.
    //    Exact axial stress: sigma_x(x) = 0.5 * rho * omega^2 * (L^2 - x^2)
    //    Exact tip elongation: u_x(L) = rho * omega^2 * L^3 / (3 * E)
    //    Exact total centrifugal force: F_c = 0.5 * rho * A * omega^2 * L^2
    let l = 0.50_f64;
    let w = 0.01_f64;
    let rpm = 15_000.0;
    let omega = rpm * TAU / 60.0;
    let mat = lookup_material("Al6061_T6").unwrap();

    let u_tip_exact = mat.density * omega * omega * l.powi(3) / (3.0 * mat.youngs_modulus);
    let sigma_root_exact = 0.5 * mat.density * omega * omega * l * l;
    let fc_exact = 0.5 * mat.density * (w * w) * omega * omega * l * l;

    let min_pt = Vec3::new(0.0, -0.5 * w, -0.5 * w);
    let box_size = Vec3::new(l, w, w);
    let hex_mesh = VolumeMesh::structured_hex8_box(min_pt, box_size, 20, 1, 1);
    let tet4_mesh = VolumeMesh::structured_tet4_box(min_pt, box_size, 20, 1, 1);
    let tet10_mesh = VolumeMesh::structured_tet10_box(min_pt, box_size, 12, 1, 1);

    for (label, mesh) in [
        ("HEX8", &hex_mesh),
        ("TET4", &tet4_mesh),
        ("TET10", &tet10_mesh),
    ] {
        let mut prob = StaticProblem::new(mat.clone());
        let root_nodes = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
        for &ni in &root_nodes {
            prob.constraints.push(NodeConstraint::roller_x(ni));
        }
        // Minimal Y/Z rigid-body restraint on x=0 plane without restricting Poisson contraction
        let n_pin = root_nodes
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let pa = mesh.nodes[a];
                let pb = mesh.nodes[b];
                (pa.y * pa.y + pa.z * pa.z).total_cmp(&(pb.y * pb.y + pb.z * pb.z))
            })
            .unwrap();
        prob.constraints.push(NodeConstraint::roller_y(n_pin));
        prob.constraints.push(NodeConstraint::roller_z(n_pin));
        // Prevent rigid roll about X-axis using a root node displaced in +Y
        let n_roll = root_nodes
            .iter()
            .copied()
            .max_by(|&a, &b| mesh.nodes[a].y.total_cmp(&mesh.nodes[b].y))
            .unwrap();
        prob.constraints.push(NodeConstraint::roller_z(n_roll));
        prob.reaction_groups.push(ReactionGroup {
            name: "hub_root".into(),
            nodes: root_nodes.clone(),
        });

        prob.loads.push(StructuralLoad::Centrifugal {
            omega_rad_s: omega,
            axis: Vec3::new(0.0, 0.0, 1.0),
            origin: Vec3::ZERO,
        });

        let res = solve_static(mesh, &prob).unwrap();

        let tip_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-6);
        let u_tip_avg = tip_nodes
            .iter()
            .map(|&ni| res.displacements[ni].x)
            .sum::<f64>()
            / tip_nodes.len() as f64;
        let err_u = (u_tip_avg - u_tip_exact).abs() / u_tip_exact;

        let s_root_avg = root_nodes
            .iter()
            .map(|&ni| res.nodal_stresses[ni].voigt[0])
            .sum::<f64>()
            / root_nodes.len() as f64;
        let err_s = (s_root_avg - sigma_root_exact).abs() / sigma_root_exact;

        let err_fc = (res.applied_force_sum.x - fc_exact).abs() / fc_exact;
        let eq_f_err = (res.applied_force_sum + res.reaction_force_sum).norm() / fc_exact;

        println!(
            "[Centrifugal {label}] u_tip={:.5}mm (exact {:.5}mm, err={:.3}%) | sig_root={:.2}MPa (exact {:.2}MPa, err={:.2}%) | Fc={:.2}N (err={:.4}%, eq={:.2e})",
            u_tip_avg * 1e3,
            u_tip_exact * 1e3,
            err_u * 100.0,
            s_root_avg * 1e-6,
            sigma_root_exact * 1e-6,
            err_s * 100.0,
            res.applied_force_sum.x,
            err_fc * 100.0,
            eq_f_err
        );

        assert!(err_u < 0.01, "{label} tip elongation error {:.3}% >= 1%", err_u * 100.0);
        if label != "TET4" {
            assert!(
                err_s < 0.01,
                "{label} root axial stress error {:.2}% >= 1%",
                err_s * 100.0
            );
        }
        assert!(err_fc < 1e-4, "{label} centrifugal force error {:.4}%", err_fc * 100.0);
        assert!(eq_f_err < 1e-5, "{label} static force equilibrium error {eq_f_err:.2e}");
        assert_eq!(res.anchor_reactions.len(), 1);
        assert_eq!(res.anchor_reactions[0].anchor, "hub_root");
        assert!(
            (res.anchor_reactions[0].force_n.x + fc_exact).abs() / fc_exact < 1e-4,
            "{label} hub_root Fx reaction mismatch"
        );
    }

    // 2. Per-Boundary-Face 6-DOF Reaction Force & Moment Audit on Cantilever Beam (DSL + JSON + MCP eval):
    //    Beam [0, 0.4] x [0, 0.04] x [0, 0.04], fixed at "left" (x=0), Fy = -1000 N at "right" (x=0.4m)
    //    Exact 6-DOF reaction at "left": Fy = +1000 N, Mz = +400.0 N*m (about origin [0,0,0])!
    let dsl_cant = r#"model "cantilever_6dof_rx" {
  geometry: box(400mm, 40mm, 40mm)
  mesh: hex8(size=20mm)
  material: Al6061_T6
  fix(face="left")
  load(face="right", force=[0, -1000N, 0])
  solve: static(safety_factor=2.0)
}"#;
    let exec_cant = execute_spec(parse_dsl(dsl_cant).unwrap(), None).unwrap();
    let st = match &exec_cant.outcome {
        SimulationOutcome::Static(r) => r,
        _ => panic!("Expected Static outcome"),
    };
    assert_eq!(st.anchor_reactions.len(), 1);
    let rx = &st.anchor_reactions[0];
    assert_eq!(rx.anchor, "left");
    let w6 = rx.wrench_6dof();
    let err_fy = (w6[1] - 1000.0).abs();
    let err_mz = (w6[5] - 400.0).abs();
    let eq_f = (st.applied_force_sum + st.reaction_force_sum).norm();
    let eq_m = (st.applied_moment_sum + st.reaction_moment_sum).norm();
    println!(
        "[6-DOF Reactions] anchor='{}' wrench=[Fx={:.2}N, Fy={:.2}N, Fz={:.2}N, Mx={:.2}Nm, My={:.2}Nm, Mz={:.2}Nm] | eq_F={:.2e}N eq_M={:.2e}Nm",
        rx.anchor, w6[0], w6[1], w6[2], w6[3], w6[4], w6[5], eq_f, eq_m
    );
    assert!(err_fy < 1e-2, "Expected Fy=+1000N, got {:.4}N", w6[1]);
    assert!(err_mz < 1e-2, "Expected Mz=+400Nm, got {:.4}Nm", w6[5]);
    assert!(eq_f < 1e-3, "Global force residual {eq_f:.3e} N");
    assert!(eq_m < 1e-3, "Global moment residual {eq_m:.3e} Nm");

    // 3. Multi-anchor + spin() DSL -> MCP voigt_solve & voigt_eval JSON check
    let dsl_spin = r#"model "spinning_rotor_bar" {
  geometry: box(200mm, 20mm, 20mm)
  mesh: hex8(size=20mm)
  material: Ti_6Al_4V
  fix(face="left")
  fix(face="right")
  spin(rpm=15000, axis=[0, 0, 1], origin=[0, 0, 0])
  solve: static(safety_factor=2.0)
}"#;
    let escaped = dsl_spin
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req_solve = format!(
        r#"{{"jsonrpc":"2.0","id":38,"method":"tools/call","params":{{"name":"voigt_solve","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp_solve = handle_mcp_message(&req_solve).unwrap().to_json_string();
    assert!(!resp_solve.contains("\"isError\":true"), "MCP solve error: {resp_solve}");
    assert!(resp_solve.contains("reactions"));
    assert!(resp_solve.contains("wrench_6dof"));
    assert!(resp_solve.contains("equilibrium"));
    assert!(resp_solve.contains("left") && resp_solve.contains("right"));

    let req_eval = format!(
        r#"{{"jsonrpc":"2.0","id":39,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp_eval = handle_mcp_message(&req_eval).unwrap().to_json_string();
    assert!(!resp_eval.contains("\"isError\":true"), "MCP eval error: {resp_eval}");
    assert!(resp_eval.contains("reactions"));
    assert!(resp_eval.contains("equilibrium_force_residual_n"));
    assert!(resp_eval.contains("equilibrium_moment_residual_nm"));
}

#[test]
fn golden_hydrostatic_pressure_and_multi_loadcase_envelope() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::structural::{LoadcaseSpec, solve_static_loadcases};

    // 1. Exact Hydrostatic Linearly-Varying Fluid Pressure Benchmark across HEX8, TET4 & TET10:
    //    Vertical wall: x in [0, 0.05], y in [0, H=0.60], z in [0, W=0.20], fixed at bottom (y=0).
    //    Water (rho=1000, g=9.81, surface y=H=0.60) acts on wetted face x=0 (normal -X -> load +X).
    //    Exact resultant force: F_x = 0.5 * rho * g * H^2 * W = 353.16 N
    //    Exact center of pressure: y_cp = H / 3 = 0.2000 m
    //    Exact base reaction wrench: Rx = -353.16 N, Mz = +y_cp * F_x = +70.632 N*m!
    let (t, h, w) = (0.05_f64, 0.60_f64, 0.20_f64);
    let rho = 1000.0_f64;
    let g = 9.81_f64;
    let fx_exact = 0.5 * rho * g * h * h * w;
    let ycp_exact = h / 3.0;
    let mz_exact = ycp_exact * fx_exact;
    let mat = lookup_material("Steel_304").unwrap();

    let sz = Vec3::new(t, h, w);
    let hex_mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, sz, 1, 6, 2);
    let tet4_mesh = VolumeMesh::structured_tet4_box(Vec3::ZERO, sz, 1, 6, 2);
    let tet10_mesh = VolumeMesh::structured_tet10_box(Vec3::ZERO, sz, 1, 4, 2);

    for (label, mesh) in [
        ("HEX8", &hex_mesh),
        ("TET4", &tet4_mesh),
        ("TET10", &tet10_mesh),
    ] {
        let mut prob = StaticProblem::new(mat.clone());
        let bot_nodes = mesh.select_nodes(|_, p| p.y.abs() < 1e-9);
        prob.fix_named_nodes("bottom", &bot_nodes);
        let left_faces = mesh.select_faces(|f| f.centroid.x.abs() < 1e-6 && f.normal.x < -0.5);
        prob.loads.push(StructuralLoad::Hydrostatic {
            face_indices: left_faces,
            fluid_density: rho,
            gravity: g,
            surface_level: h,
            up_axis: Vec3::new(0.0, 1.0, 0.0),
        });
        let res = solve_static(mesh, &prob).unwrap();

        let rx = &res.anchor_reactions[0];
        let fx_num = -rx.force_n.x;
        let mz_num = rx.moment_nm.z;
        let ycp_num = mz_num / fx_num;
        let err_fx = (fx_num - fx_exact).abs() / fx_exact;
        let err_ycp = (ycp_num - ycp_exact).abs() / ycp_exact;
        let err_mz = (mz_num - mz_exact).abs() / mz_exact;
        println!(
            "[Hydrostatic {label}] Fx={fx_num:.3}N (exact {fx_exact:.3}N, err={:.4}%) | y_cp={ycp_num:.5}m (exact {ycp_exact:.5}m, err={:.4}%) | Mz={mz_num:.3}Nm (err={:.4}%)",
            err_fx * 100.0,
            err_ycp * 100.0,
            err_mz * 100.0
        );
        assert!(err_fx < 0.005, "{label} hydrostatic Fx err {:.4}% >= 0.5%", err_fx * 100.0);
        assert!(err_ycp < 0.005, "{label} hydrostatic y_cp err {:.4}% >= 0.5%", err_ycp * 100.0);
        assert!(err_mz < 0.005, "{label} hydrostatic Mz err {:.4}% >= 0.5%", err_mz * 100.0);
    }

    // 2. Multi-Loadcase Envelope with Shared Stiffness/Preconditioner vs Independent Single-Case Solves:
    let beam = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.30, 0.04, 0.04), 8, 2, 2);
    let al = lookup_material("Al6061_T6").unwrap();
    let left_nodes = beam.select_nodes(|_, p| p.x.abs() < 1e-9);
    let right_faces = beam.select_faces(|f| (f.centroid.x - 0.30).abs() < 1e-6 && f.normal.x > 0.5);

    let mut base = StaticProblem::new(al.clone());
    base.fix_named_nodes("left", &left_nodes);

    let lc_defs = vec![
        LoadcaseSpec {
            name: "cruise".into(),
            loads: vec![StructuralLoad::TotalFaceForce {
                face_indices: right_faces.clone(),
                total_force: Vec3::new(0.0, -400.0, 0.0),
            }],
            prescribed_displacements: Vec::new(),
        },
        LoadcaseSpec {
            name: "gust".into(),
            loads: vec![StructuralLoad::TotalFaceForce {
                face_indices: right_faces.clone(),
                total_force: Vec3::new(0.0, -1500.0, 0.0),
            }],
            prescribed_displacements: Vec::new(),
        },
        LoadcaseSpec {
            name: "landing".into(),
            loads: vec![StructuralLoad::TotalFaceForce {
                face_indices: right_faces.clone(),
                total_force: Vec3::new(0.0, -800.0, 350.0),
            }],
            prescribed_displacements: Vec::new(),
        },
    ];

    let env = solve_static_loadcases(&beam, &base, &lc_defs).unwrap();
    assert_eq!(env.cases.len(), 3);
    assert_eq!(env.governing_loadcase, "gust");
    assert_eq!(env.governing_loadcase_idx, 1);

    // Confirm bit-for-bit (< 1e-9) agreement with independent single-case solve_static calls!
    let mut max_rel_diff = 0.0_f64;
    for (ci, lc) in lc_defs.iter().enumerate() {
        let mut single_prob = base.clone();
        single_prob.loads = lc.loads.clone();
        let ref_res = solve_static(&beam, &single_prob).unwrap();
        let env_res = &env.cases[ci].result;

        let diff_d = (env_res.max_displacement - ref_res.max_displacement).abs()
            / ref_res.max_displacement.max(1e-12);
        let diff_vm =
            (env_res.max_von_mises - ref_res.max_von_mises).abs() / ref_res.max_von_mises.max(1e-6);
        max_rel_diff = max_rel_diff.max(diff_d).max(diff_vm);
    }
    println!(
        "[Loadcase Envelope] 3 cases | gov='{}' | env_VM={:.2}MPa | min_FoS={:.2}x | max_rel_diff_vs_single={:.2e} | shared_K={:.2}ms total={:.2}ms",
        env.governing_loadcase,
        env.envelope_max_von_mises * 1e-6,
        env.envelope_min_safety_factor,
        max_rel_diff,
        env.shared_setup_time_ms,
        env.total_time_ms
    );
    assert!(
        max_rel_diff < 1e-9,
        "Envelope vs single-case discrepancy {max_rel_diff:.3e} >= 1e-9"
    );

    // Verify per-node envelope max matches exact max across all 3 cases
    for ni in 0..beam.num_nodes() {
        let manual_max = env
            .cases
            .iter()
            .map(|c| c.result.nodal_von_mises[ni])
            .fold(0.0_f64, f64::max);
        assert!((env.envelope_nodal_von_mises[ni] - manual_max).abs() < 1e-6);
    }

    // 3. End-to-end DSL (loadcase blocks + hydrostatic) + MCP voigt_solve + HTML5 + voigt_eval
    let tmp_html = std::env::temp_dir().join("voigt_v362_envelope.html");
    let tmp_html_str = tmp_html.to_string_lossy().replace('\\', "\\\\");
    let dsl_env = r#"model "marine_tank_envelope" {
  geometry: box(50mm, 600mm, 200mm)
  mesh: hex8(size=50mm)
  material: Al6061_T6
  fix(face="bottom")
  loadcase "normal_fill" {
    hydrostatic(face="left", density=1000, surface=0.4m)
  }
  loadcase "full_surge" {
    hydrostatic(face="left", density=1025, surface=0.6m)
    gravity: [0, -9.81, 0]
  }
  loadcase "spin_slosh" {
    hydrostatic(face="left", density=1000, surface=0.5m)
    load(face="top", force=[120N, 0, 0])
  }
  solve: static(safety_factor=2.0)
}"#;
    let exec_dsl = execute_spec(parse_dsl(dsl_env).unwrap(), None).unwrap();
    match &exec_dsl.outcome {
        SimulationOutcome::LoadcaseEnvelope(e) => {
            assert_eq!(e.cases.len(), 3);
            assert_eq!(e.governing_loadcase, "spin_slosh");
        }
        _ => panic!("Expected LoadcaseEnvelope outcome"),
    }

    let escaped = dsl_env
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req_solve = format!(
        r#"{{"jsonrpc":"2.0","id":40,"method":"tools/call","params":{{"name":"voigt_solve","arguments":{{"dsl":"{escaped}","out_html":"{tmp_html_str}"}}}}}}"#
    );
    let resp_solve = handle_mcp_message(&req_solve).unwrap().to_json_string();
    assert!(!resp_solve.contains("\"isError\":true"), "MCP solve error: {resp_solve}");
    assert!(resp_solve.contains("static_loadcase_envelope"));
    assert!(resp_solve.contains("governing_loadcase"));
    assert!(resp_solve.contains("normal_fill") && resp_solve.contains("full_surge") && resp_solve.contains("spin_slosh"));

    let html = std::fs::read_to_string(&tmp_html).unwrap();
    assert!(html.contains("Loadcase Envelope") && html.contains("<rect"));
    assert!(!html.contains("https://") && !html.contains("http://"));
    let _ = std::fs::remove_file(&tmp_html);

    let req_eval = format!(
        r#"{{"jsonrpc":"2.0","id":41,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp_eval = handle_mcp_message(&req_eval).unwrap().to_json_string();
    assert!(!resp_eval.contains("\"isError\":true"), "MCP eval error: {resp_eval}");
    assert!(resp_eval.contains("static_loadcase_envelope"));
    assert!(resp_eval.contains("governing_loadcase"));
}

#[test]
fn golden_prestressed_modal_and_asme_stress_linearization() {
    use std::f64::consts::PI;
    use voigt::mcp::handle_mcp_message;
    use voigt::modal::{ModalProblem, PrestressedModalProblem, solve_prestressed_modal};
    use voigt::structural::{NodeConstraint, SclSpec, linearize_stress_line};

    // 1. Pre-Stressed / Stress-Stiffened Modal Analysis on a Slender Beam (Simply-Supported):
    //    Beam: L=0.80m, h=0.012m, b=0.025m (Al6061-T6), pinned at x=0, roller Y/Z at x=L.
    //    Exact Euler buckling load P_cr = pi^2 * E * I / L^2.
    //    Exact frequency ratio under axial load T: f_1(T) / f_1(0) = sqrt(1 + T / P_cr)!
    //    - Tension T = +1.0 * P_cr => ratio = sqrt(2) = 1.41421 (+41.42%)
    //    - Compression T = -0.5 * P_cr => ratio = sqrt(0.5) = 0.70711 (-29.29%)
    let (l, h, b) = (0.80_f64, 0.012_f64, 0.025_f64);
    let mat = lookup_material("Al6061_T6").unwrap();
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 20, 2, 2);

    let iz = b * h.powi(3) / 12.0;
    let p_cr = PI * PI * mat.youngs_modulus * iz / (l * l);

    // Simply-supported constraints: x=0 centerline pinned (u_x=u_y=u_z=0 on x=0 mid-height y=h/2),
    // x=L mid-height roller (u_y=u_z=0, free u_x so axial load T transmits uniformly!)
    let mut constraints = Vec::new();
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 && (p.y - 0.5 * h).abs() < 1e-6 {
            constraints.push(NodeConstraint::fixed_all(ni));
        } else if (p.x - l).abs() < 1e-6 && (p.y - 0.5 * h).abs() < 1e-6 {
            constraints.push(NodeConstraint {
                node: ni,
                mask: [false, true, true],
                values: [0.0; 3],
            });
        }
    }
    let right_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6 && f.normal.x > 0.5);

    // Case 1a: Axial Tension T = +1.0 * P_cr
    let mut modal_t = ModalProblem::new(mat.clone(), 4);
    modal_t.constraints = constraints.clone();
    let pm_tens = solve_prestressed_modal(
        &mesh,
        &PrestressedModalProblem {
            modal: modal_t,
            preload_loads: vec![StructuralLoad::TotalFaceForce {
                face_indices: right_faces.clone(),
                total_force: Vec3::new(p_cr, 0.0, 0.0),
            }],
            compression_supports: Vec::new(),
        },
    )
    .unwrap();
    let ratio_tens = pm_tens.prestressed_frequencies_hz[0] / pm_tens.base_frequencies_hz[0];
    let exact_tens = 2.0_f64.sqrt();
    let err_tens = (ratio_tens - exact_tens).abs() / exact_tens;

    // Case 1b: Axial Compression T = -0.5 * P_cr
    let mut modal_c = ModalProblem::new(mat.clone(), 4);
    modal_c.constraints = constraints;
    let pm_comp = solve_prestressed_modal(
        &mesh,
        &PrestressedModalProblem {
            modal: modal_c,
            preload_loads: vec![StructuralLoad::TotalFaceForce {
                face_indices: right_faces,
                total_force: Vec3::new(-0.5 * p_cr, 0.0, 0.0),
            }],
            compression_supports: Vec::new(),
        },
    )
    .unwrap();
    let ratio_comp = pm_comp.prestressed_frequencies_hz[0] / pm_comp.base_frequencies_hz[0];
    let exact_comp = 0.5_f64.sqrt();
    let err_comp = (ratio_comp - exact_comp).abs() / exact_comp;

    println!(
        "[Pre-Stressed Modal] f1_base={:.2}Hz | Tension(+Pcr): f1={:.2}Hz ratio={ratio_tens:.4} (exact {exact_tens:.4}, err={:.2}%) | Comp(-0.5Pcr): f1={:.2}Hz ratio={ratio_comp:.4} (exact {exact_comp:.4}, err={:.2}%)",
        pm_tens.base_frequencies_hz[0],
        pm_tens.prestressed_frequencies_hz[0],
        err_tens * 100.0,
        pm_comp.prestressed_frequencies_hz[0],
        err_comp * 100.0
    );
    assert!(
        err_tens < 0.02,
        "Tension frequency ratio error {:.2}% >= 2.0%",
        err_tens * 100.0
    );
    assert!(
        err_comp < 0.02,
        "Compression frequency ratio error {:.2}% >= 2.0%",
        err_comp * 100.0
    );

    // 2. ASME Section VIII Div 2 3D Stress Linearization (Pure Tension & Pure Bending):
    //    2a) Pure Tension bar: sigma_0 = 100 MPa => P_m = 100 MPa, P_b ~ 0 MPa, F ~ 0 MPa
    let bar = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.20, 0.04, 0.04), 4, 4, 2);
    let mut prob_t = StaticProblem::new(mat.clone());
    for (ni, p) in bar.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            prob_t.constraints.push(NodeConstraint::roller_x(ni));
        }
        if p.y.abs() < 1e-9 {
            prob_t.constraints.push(NodeConstraint::roller_y(ni));
        }
        if p.z.abs() < 1e-9 {
            prob_t.constraints.push(NodeConstraint::roller_z(ni));
        }
    }
    let bar_right = bar.select_faces(|f| (f.centroid.x - 0.20).abs() < 1e-6 && f.normal.x > 0.5);
    prob_t.loads.push(StructuralLoad::SurfaceTraction {
        face_indices: bar_right,
        traction: Vec3::new(100.0e6, 0.0, 0.0),
    });
    let res_t = solve_static(&bar, &prob_t).unwrap();
    let scl_t = linearize_stress_line(
        &bar,
        &mat,
        &res_t.nodal_stresses,
        &SclSpec {
            name: "pure_tension_wall".into(),
            p0: Vec3::new(0.10, 0.0, 0.02),
            p1: Vec3::new(0.10, 0.04, 0.02),
            num_samples: 21,
        },
    )
    .unwrap();
    println!(
        "[ASME SCL Tension] Pm={:.3}MPa (exact 100.0) | Pb={:.4}MPa | Pm+Pb={:.3}MPa | Peak F={:.4}MPa",
        scl_t.membrane_vm_mpa,
        scl_t.bending_vm_mpa,
        scl_t.membrane_plus_bending_max_mpa,
        scl_t.peak_vm_mpa
    );
    assert!((scl_t.membrane_vm_mpa - 100.0).abs() < 0.05);
    assert!(scl_t.bending_vm_mpa < 0.05);
    assert!(scl_t.peak_vm_mpa < 0.05);

    //    2b) Pure Bending beam (end moment couple M = F_c * h, zero transverse shear V = 0):
    //        sigma_xx(y) = sigma_max * (2*y/h - 1), sigma_max = 6*M / (b*h^2) => P_m ~ 0 MPa, P_b = sigma_max!
    let (bl, bh, bb) = (0.40_f64, 0.04_f64, 0.02_f64);
    let bmesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(bl, bh, bb), 16, 4, 2);
    let mut prob_b = StaticProblem::new(mat.clone());
    let bfixed = bmesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    prob_b.fix_named_nodes("left", &bfixed);
    let top_tip_nodes =
        bmesh.select_nodes(|_, p| (p.x - bl).abs() < 1e-6 && (p.y - bh).abs() < 1e-6);
    let bot_tip_nodes = bmesh.select_nodes(|_, p| (p.x - bl).abs() < 1e-6 && p.y.abs() < 1e-6);
    let f_couple = 5000.0_f64; // N -> M = 5000 * 0.04 = 200 N*m -> sigma_max = 6*200/(0.02*0.04^2) = 37.5 MPa
    // Distribute force across width z using Simpson weights (1/4, 1/2, 1/4 for 3 nodes across z)
    for (sign, edge_nodes) in [(1.0_f64, &top_tip_nodes), (-1.0_f64, &bot_tip_nodes)] {
        for &ni in edge_nodes {
            let z = bmesh.nodes[ni].z;
            let wt = if z.abs() < 1e-6 || (z - bb).abs() < 1e-6 {
                0.25
            } else {
                0.5
            };
            prob_b.loads.push(StructuralLoad::PointForce {
                node: ni,
                force: Vec3::new(sign * f_couple * wt, 0.0, 0.0),
            });
        }
    }
    let res_b = solve_static(&bmesh, &prob_b).unwrap();
    let x_sec = 0.5 * bl;
    let m_sec = f_couple * bh;
    let sig_bend_exact_mpa = (6.0 * m_sec / (bb * bh * bh)) * 1e-6;
    let scl_b = linearize_stress_line(
        &bmesh,
        &mat,
        &res_b.nodal_stresses,
        &SclSpec {
            name: "midspan_pure_bending".into(),
            p0: Vec3::new(x_sec, 0.0, 0.5 * bb),
            p1: Vec3::new(x_sec, bh, 0.5 * bb),
            num_samples: 21,
        },
    )
    .unwrap();
    let err_pb = (scl_b.bending_vm_mpa - sig_bend_exact_mpa).abs() / sig_bend_exact_mpa;
    println!(
        "[ASME SCL Pure Bending] Pm={:.4}MPa (~0) | Pb={:.3}MPa (exact {sig_bend_exact_mpa:.3}MPa, err={:.2}%) | Pm+Pb={:.3}MPa | Peak F={:.4}MPa",
        scl_b.membrane_vm_mpa,
        scl_b.bending_vm_mpa,
        err_pb * 100.0,
        scl_b.membrane_plus_bending_max_mpa,
        scl_b.peak_vm_mpa
    );
    assert!(
        scl_b.membrane_vm_mpa < 0.01 * sig_bend_exact_mpa,
        "Pure bending Pm={:.4} MPa should be ~0",
        scl_b.membrane_vm_mpa
    );
    assert!(
        err_pb < 0.02,
        "Pure bending Pb err {:.2}% >= 2.0%",
        err_pb * 100.0
    );

    // 3. End-to-end DSL + MCP: Spinning Turbine Blade Pre-Stressed Modal + ASME SCL + HTML5
    let tmp_html = std::env::temp_dir().join("voigt_v363_prestressed.html");
    let tmp_html_str = tmp_html.to_string_lossy().replace('\\', "\\\\");
    let dsl_pm = r#"model "spinning_blade_prestressed" {
  geometry: box(300mm, 12mm, 30mm)
  mesh: hex8(size=15mm)
  material: Ti_6Al_4V
  fix(face="left")
  spin(rpm=12000, axis=[0, 0, 1], origin=[0, 0, 0])
  scl(name="root_wall", p0=[30mm, 0mm, 15mm], p1=[30mm, 12mm, 15mm])
  solve: prestressed_modal(modes=4)
}"#;
    let escaped = dsl_pm
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req_solve = format!(
        r#"{{"jsonrpc":"2.0","id":42,"method":"tools/call","params":{{"name":"voigt_solve","arguments":{{"dsl":"{escaped}","out_html":"{tmp_html_str}"}}}}}}"#
    );
    let resp_solve = handle_mcp_message(&req_solve).unwrap().to_json_string();
    assert!(!resp_solve.contains("\"isError\":true"), "MCP solve error: {resp_solve}");
    assert!(resp_solve.contains("prestressed_modal"));
    assert!(resp_solve.contains("base_frequencies_hz"));
    assert!(resp_solve.contains("prestressed_frequencies_hz"));
    assert!(resp_solve.contains("frequency_shift_pct"));
    assert!(resp_solve.contains("stress_linearization"));
    assert!(resp_solve.contains("root_wall"));

    let html = std::fs::read_to_string(&tmp_html).unwrap();
    assert!(html.contains("Pre-Stressed Modal") && html.contains("Mode 1 Shift"));
    assert!(!html.contains("https://") && !html.contains("http://"));
    let _ = std::fs::remove_file(&tmp_html);

    let req_eval = format!(
        r#"{{"jsonrpc":"2.0","id":43,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp_eval = handle_mcp_message(&req_eval).unwrap().to_json_string();
    assert!(!resp_eval.contains("\"isError\":true"), "MCP eval error: {resp_eval}");
    assert!(resp_eval.contains("prestressed_modal"));
    assert!(resp_eval.contains("stress_linearization"));
}

#[test]
fn golden_winkler_foundation_and_design_diff() {
    use std::f64::consts::PI;
    use voigt::audit::{DiffStatus, diff_simulations};
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::modal::{ModalProblem, solve_modal};
    use voigt::structural::ElasticFoundation;

    // 1. Uniformly loaded rigid-like steel block on a soft rubber Winkler elastic foundation
    //    (ZERO hard Dirichlet constraints — stabilized purely by foundation k_n and k_t!):
    //    Block: 0.20 x 0.10 x 0.20 m (A = 0.04 m^2, V = 0.004 m^3, Steel_304 E=193 GPa, rho=8000 kg/m^3 -> m = 32 kg)
    //    Foundation: k_n = 1.0e7 N/m^3 (k_n*A = 4.0e5 N/m << E*A/h = 7.72e10 N/m -> pure rigid settlement & bounce!)
    //                k_t = 2.0e6 N/m^3 (lateral isolator shear stiffness)
    //    Exact settlement under F = -4000 N: u_y = -F / (k_n * A) = -0.010000 m (-10.000 mm)!
    //    Exact bounce natural frequency: f_bounce = (1 / 2pi) * sqrt(k_n * A / m) = 17.7941 Hz!
    let (lx, ly, lz) = (0.20_f64, 0.10_f64, 0.20_f64);
    let area = lx * lz;
    let mat = lookup_material("Steel_304").unwrap();
    let kn = 1.0e7_f64;
    let kt = 2.0e6_f64;
    let f_down = -4000.0_f64;
    let u_exact = f_down / (kn * area); // -0.010 m
    let mass_exact = lx * ly * lz * mat.density; // 32.0 kg
    let f_bounce_exact = (kn * area / mass_exact).sqrt() / (2.0 * PI);

    let hex_mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(lx, ly, lz), 2, 2, 2);
    let tet4_mesh = VolumeMesh::structured_tet4_box(Vec3::ZERO, Vec3::new(lx, ly, lz), 2, 2, 2);
    let tet10_mesh = VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(lx, ly, lz), 2, 1, 2);

    for (label, mesh) in [
        ("HEX8", &hex_mesh),
        ("TET4", &tet4_mesh),
        ("TET10", &tet10_mesh),
    ] {
        let bot_faces = mesh.select_faces(|f| f.centroid.y.abs() < 1e-6 && f.normal.y < -0.5);
        let top_faces =
            mesh.select_faces(|f| (f.centroid.y - ly).abs() < 1e-6 && f.normal.y > 0.5);

        // 1a) Static settlement with ZERO Dirichlet constraints!
        let mut prob = StaticProblem::new(mat.clone());
        prob.foundations
            .push(ElasticFoundation::new(bot_faces.clone(), kn, kt));
        prob.loads.push(StructuralLoad::TotalFaceForce {
            face_indices: top_faces,
            total_force: Vec3::new(0.0, f_down, 0.0),
        });
        let st = solve_static(mesh, &prob).unwrap();

        let bot_nodes = mesh.select_nodes(|_, p| p.y.abs() < 1e-9);
        let u_bot_avg = bot_nodes
            .iter()
            .map(|&ni| st.displacements[ni].y)
            .sum::<f64>()
            / bot_nodes.len() as f64;
        let err_u = (u_bot_avg - u_exact).abs() / u_exact.abs();
        let eq_err = (st.applied_force_sum + st.reaction_force_sum).norm() / f_down.abs();

        // 1b) Modal bounce frequency on Winkler foundation (ZERO Dirichlet constraints!)
        let mut mprob = ModalProblem::new(mat.clone(), 6);
        mprob.foundations.push(ElasticFoundation::new(bot_faces, kn, kt));
        let mres = solve_modal(mesh, &mprob).unwrap();
        // Identify the pure vertical Y bounce mode (dominant Y participation)
        let bounce_mode = mres
            .modes
            .iter()
            .max_by(|a, b| a.participation_ratios[1].total_cmp(&b.participation_ratios[1]))
            .unwrap();
        let err_f = (bounce_mode.frequency_hz - f_bounce_exact).abs() / f_bounce_exact;

        println!(
            "[Winkler {label}] u_bot={:.6}mm (exact {:.6}mm, err={:.4}%, eq={:.2e}) | f_bounce={:.4}Hz (exact {:.4}Hz, err={:.3}%)",
            u_bot_avg * 1e3,
            u_exact * 1e3,
            err_u * 100.0,
            eq_err,
            bounce_mode.frequency_hz,
            f_bounce_exact,
            err_f * 100.0
        );
        assert!(
            err_u < 0.0005,
            "{label} Winkler settlement error {:.4}% >= 0.05%",
            err_u * 100.0
        );
        assert!(eq_err < 1e-6, "{label} Winkler force equilibrium error {eq_err:.2e}");
        assert!(
            err_f < 0.005,
            "{label} Winkler bounce frequency error {:.3}% >= 0.5%",
            err_f * 100.0
        );
    }

    // 2. DSL foundation() + Semantic FEA Design Revision Diff (`diff_simulations`):
    //    Rev A (PLA bracket -> low FoS) vs Rev B (Al6061_T6 -> IMPROVED),
    //    Rev B vs Rev B (UNCHANGED), Rev B vs Rev A (REGRESSED).
    let dsl_old = r#"model "mount_rev_a" {
  geometry: box(160mm, 20mm, 40mm)
  mesh: hex8(size=20mm)
  material: PLA
  foundation(face="bottom", k=1e8, kt=2e7)
  load(face="top", force=[0, -2000N, 0])
  solve: static(safety_factor=2.0)
}"#;
    let dsl_new = r#"model "mount_rev_b" {
  geometry: box(160mm, 20mm, 40mm)
  mesh: hex8(size=20mm)
  material: Al6061_T6
  foundation(face="bottom", k=1e8, kt=2e7)
  load(face="top", force=[0, -2000N, 0])
  solve: static(safety_factor=2.0)
}"#;
    let exec_old = execute_spec(parse_dsl(dsl_old).unwrap(), None).unwrap();
    let exec_new = execute_spec(parse_dsl(dsl_new).unwrap(), None).unwrap();
    assert!(matches!(exec_old.outcome, SimulationOutcome::Static(_)));
    assert!(matches!(exec_new.outcome, SimulationOutcome::Static(_)));

    let diff_imp = diff_simulations(&exec_old, &exec_new);
    assert_eq!(diff_imp.status, DiffStatus::Improved);
    assert!(diff_imp.material_changed);
    assert!(diff_imp.min_fos_delta.unwrap() > 1.0);
    let diff_json = diff_imp.to_json().to_json_pretty();
    assert!(diff_json.contains("voigt.diff.v1"));
    assert!(diff_json.contains("\"IMPROVED\""));

    let diff_same = diff_simulations(&exec_new, &exec_new);
    assert_eq!(diff_same.status, DiffStatus::Unchanged);

    let diff_reg = diff_simulations(&exec_new, &exec_old);
    assert_eq!(diff_reg.status, DiffStatus::Regressed);

    // 3. Verify `voigt diff` CLI binary invocation check via temp .vgt files (library + CLI parity)
    let tmp_a = std::env::temp_dir().join("voigt_v364_diff_a.vgt");
    let tmp_b = std::env::temp_dir().join("voigt_v364_diff_b.vgt");
    std::fs::write(&tmp_a, dsl_old).unwrap();
    std::fs::write(&tmp_b, dsl_new).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_voigt"))
        .args(["diff", &tmp_a.to_string_lossy(), &tmp_b.to_string_lossy(), "--json"])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&tmp_a);
    let _ = std::fs::remove_file(&tmp_b);
    assert!(
        out.status.success(),
        "voigt diff CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"voigt.diff.v1\""));
    assert!(stdout.contains("\"IMPROVED\""));
    assert!(stdout.contains("\"mass_delta_kg\""));
}

#[test]
fn golden_stefan_boltzmann_radiation_and_wasm_api() {
    use voigt::thermal::{
        KELVIN_OFFSET, STEFAN_BOLTZMANN, ThermalBC, ThermalProblem, solve_thermal_steady,
    };
    use voigt::wasm_api::{
        diff_dsl_json, eval_dsl_json, export_html_viewer, list_materials_json, solve_dsl_json,
    };

    // 1. Exact Nonlinear Stefan-Boltzmann Radiative Equilibrium in Vacuum (ZERO FixedTemp, ZERO Convection!):
    //    High-conductivity copper plate (k = 398 W/mK, thin 0.004 m thickness, 0.10 x 0.10 m face A = 0.01 m^2):
    //    Bottom receives q_in = 5000 W/m^2 (50 W total); top radiates with eps = 0.85 to t_amb = 25 C (298.15 K).
    //    At radiative equilibrium: q_in = eps * sigma * (T_top_K^4 - T_amb_K^4)
    //    => T_top_K = (T_amb_K^4 + q_in / (eps * sigma))^(1/4) = 576.968 K = 303.818 C!
    //    And conduction across thin plate gives T_bot = T_top + q_in * thk / k = 303.818 + 0.050 = 303.868 C!
    let (lx, thk, lz) = (0.10_f64, 0.004_f64, 0.10_f64);
    let q_in = 5000.0_f64;
    let eps = 0.85_f64;
    let t_amb_c = 25.0_f64;
    let t_amb_k = t_amb_c + KELVIN_OFFSET;
    let t_top_exact_k = (t_amb_k.powi(4) + q_in / (eps * STEFAN_BOLTZMANN)).powf(0.25);
    let t_top_exact_c = t_top_exact_k - KELVIN_OFFSET;
    let copper = lookup_material("Copper_C110").unwrap();
    let t_bot_exact_c = t_top_exact_c + q_in * thk / copper.thermal_conductivity;
    let q_total_exact = q_in * lx * lz;

    let hex_mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(lx, thk, lz), 2, 2, 2);
    let tet4_mesh = VolumeMesh::structured_tet4_box(Vec3::ZERO, Vec3::new(lx, thk, lz), 2, 2, 2);

    for (label, mesh) in [("HEX8", &hex_mesh), ("TET4", &tet4_mesh)] {
        let bot_faces = mesh.select_faces(|f| f.centroid.y.abs() < 1e-6 && f.normal.y < -0.5);
        let top_faces =
            mesh.select_faces(|f| (f.centroid.y - thk).abs() < 1e-6 && f.normal.y > 0.5);

        let mut prob = ThermalProblem::new(copper.clone());
        prob.bcs.push(ThermalBC::HeatFlux {
            face_indices: bot_faces,
            flux_w_m2: q_in,
        });
        prob.bcs.push(ThermalBC::Radiation {
            face_indices: top_faces,
            emissivity: eps,
            ambient_c: t_amb_c,
        });

        let res = solve_thermal_steady(mesh, &prob).unwrap();
        let err_top_k = (res.min_temp_c - t_top_exact_c).abs() / t_top_exact_k;
        let err_bot_k = (res.max_temp_c - t_bot_exact_c).abs() / (t_bot_exact_c + KELVIN_OFFSET);
        let err_q = (res.total_heat_radiated_w - q_total_exact).abs() / q_total_exact;

        println!(
            "[Stefan-Boltzmann {label}] T_top={:.3}C (exact {:.3}C, err={:.4}%) | T_bot={:.3}C (exact {:.3}C, err={:.4}%) | Q_rad={:.4}W (exact {:.4}W, err={:.4}%)",
            res.min_temp_c,
            t_top_exact_c,
            err_top_k * 100.0,
            res.max_temp_c,
            t_bot_exact_c,
            err_bot_k * 100.0,
            res.total_heat_radiated_w,
            q_total_exact,
            err_q * 100.0
        );
        assert!(
            err_top_k < 0.0005,
            "{label} radiative T_top err {:.4}% >= 0.05%",
            err_top_k * 100.0
        );
        assert!(
            err_bot_k < 0.0005,
            "{label} radiative T_bot err {:.4}% >= 0.05%",
            err_bot_k * 100.0
        );
        assert!(
            err_q < 0.0005,
            "{label} radiative energy balance err {:.4}% >= 0.05%",
            err_q * 100.0
        );
    }

    // 2. End-to-end Browser WASM In-Memory API with Nonlinear Radiation + Thermo-Elastic + Diff + Zero-CDN HTML5:
    let dsl_rad_a = r#"model "spacecraft_radiator_a" {
  geometry: box(100mm, 10mm, 100mm)
  mesh: hex8(size=25mm)
  material: Al6061_T6
  fix(face="left")
  heat_power(face="bottom", power=40W)
  radiation(face="top", emissivity=0.50, t_amb=25C)
  solve: thermo_elastic(ref_temp=25C, safety_factor=2.0)
}"#;
    let dsl_rad_b = r#"model "spacecraft_radiator_b" {
  geometry: box(100mm, 10mm, 100mm)
  mesh: hex8(size=25mm)
  material: Al6061_T6
  fix(face="left")
  heat_power(face="bottom", power=40W)
  radiation(face="top", emissivity=0.90, t_amb=25C)
  solve: thermo_elastic(ref_temp=25C, safety_factor=2.0)
}"#;
    let solved_b = solve_dsl_json(dsl_rad_b);
    assert!(solved_b.contains("\"ok\":true"));
    assert!(solved_b.contains("\"heat_radiated_w\""));
    assert!(solved_b.contains("\"thermo_elastic\""));

    let audited_b = eval_dsl_json(dsl_rad_b);
    assert!(audited_b.contains("\"ok\":true"));
    assert!(audited_b.contains("voigt.audit.v1"));

    // Raising surface emissivity from 0.50 -> 0.90 cools the radiator & improves FoS => IMPROVED!
    let diff_rad = diff_dsl_json(dsl_rad_a, dsl_rad_b);
    assert!(diff_rad.contains("\"ok\":true"));
    assert!(diff_rad.contains("\"IMPROVED\""));

    let html = export_html_viewer(dsl_rad_b).unwrap();
    assert!(html.contains("Thermo-Elastic Coupled"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let mats = list_materials_json();
    assert!(mats.contains("\"ok\":true") && mats.contains("Ti_6Al_4V"));
}

#[test]
fn golden_prescribed_displacement_and_vgt_inspect() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::nonlinear::{
        NonlinearStaticConfig, NonlinearStaticProblem, solve_nonlinear_static,
    };
    use voigt::plastic::{PlasticConfig, PlasticProblem, solve_plastic};
    use voigt::structural::{NodeConstraint, ReactionGroup};
    use voigt::wasm_api::inspect_dsl_json;

    // 1. Prescribed axial end-displacement u_bar = 1.0 mm on uniaxial bar (L = 0.50 m, A = 0.04 x 0.04 m^2)
    //    Poisson-free roller constraints on x=0, y=0, z=0 symmetry planes so stress is EXACTLY uniaxial!
    //    Exact: sigma_xx = E * u_bar / L, R_left = -E*A*u_bar/L, R_right = +E*A*u_bar/L!
    let (l, w, h) = (0.50_f64, 0.04_f64, 0.04_f64);
    let area = w * h;
    let al = lookup_material("Al6061_T6").unwrap();
    let u_bar = 1.0e-3_f64; // 1.0 mm
    let sigma_exact = al.youngs_modulus * u_bar / l; // 137.80 MPa
    let rx_exact = sigma_exact * area; // 220,480 N

    let hex_bar = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, w), 5, 2, 2);
    let tet10_bar = VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(l, h, w), 3, 1, 1);

    for (label, mesh) in [("HEX8", &hex_bar), ("TET10", &tet10_bar)] {
        let left = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
        let right = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
        let bottom = mesh.select_nodes(|_, p| p.y.abs() < 1e-9);
        let back = mesh.select_nodes(|_, p| p.z.abs() < 1e-9);

        let mut prob = StaticProblem::new(al.clone());
        for &n in &left {
            prob.constraints.push(NodeConstraint::roller_x(n));
        }
        for &n in &bottom {
            prob.constraints.push(NodeConstraint::roller_y(n));
        }
        for &n in &back {
            prob.constraints.push(NodeConstraint::roller_z(n));
        }
        for &n in &right {
            prob.constraints.push(NodeConstraint::prescribed(
                n,
                [true, false, false],
                [u_bar, 0.0, 0.0],
            ));
        }
        prob.reaction_groups.push(ReactionGroup {
            name: "left".into(),
            nodes: left.clone(),
        });
        prob.reaction_groups.push(ReactionGroup {
            name: "right".into(),
            nodes: right.clone(),
        });

        let res = solve_static(mesh, &prob).unwrap();
        let avg_sxx: f64 = res
            .element_stresses
            .iter()
            .map(|s| s.voigt[0])
            .sum::<f64>()
            / res.element_stresses.len() as f64;
        let err_s = (avg_sxx - sigma_exact).abs() / sigma_exact;

        let r_left = res
            .anchor_reactions
            .iter()
            .find(|a| a.anchor == "left")
            .unwrap()
            .force_n
            .x;
        let r_right = res
            .anchor_reactions
            .iter()
            .find(|a| a.anchor == "right")
            .unwrap()
            .force_n
            .x;
        let err_rl = (r_left - (-rx_exact)).abs() / rx_exact;
        let err_rr = (r_right - rx_exact).abs() / rx_exact;
        let eq_err = (r_left + r_right).abs() / rx_exact;

        println!(
            "[Prescribed Disp Linear {label}] sxx={:.4} MPa (exact {:.4}, err={:.5}%) | R_left={:.2} N R_right={:.2} N (exact +-{:.2} N, err={:.5}%, eq={:.2e})",
            avg_sxx * 1e-6,
            sigma_exact * 1e-6,
            err_s * 100.0,
            r_left,
            r_right,
            rx_exact,
            err_rl.max(err_rr) * 100.0,
            eq_err
        );
        assert!(err_s < 1e-4, "{label} stress err {:.5}% >= 0.01%", err_s * 100.0);
        assert!(err_rl < 1e-4, "{label} R_left err {:.5}% >= 0.01%", err_rl * 100.0);
        assert!(err_rr < 1e-4, "{label} R_right err {:.5}% >= 0.01%", err_rr * 100.0);
        assert!(eq_err < 1e-8, "{label} equilibrium err {eq_err:.2e}");
    }

    // 2. Displacement-Controlled J2 Elasto-Plastic Bar BEYOND Yield (pure displacement control, F_ext = 0!)
    //    u_bar_pl = 5.0 mm -> eps_x = 0.010 >> eps_y = 276 / 68900 = 0.00400581!
    //    Exact bilinear isotropic hardening (Et/E = 0.05):
    //      sigma_exact = sigma_y0 + Et * (eps_x - eps_y)
    //      eps_p_exact = eps_x - sigma_exact / E
    let u_bar_pl = 5.0e-3_f64;
    let eps_tot = u_bar_pl / l;
    let et_ratio = 0.05_f64;
    let et = al.youngs_modulus * et_ratio;
    let eps_y = al.yield_strength / al.youngs_modulus;
    let sigma_pl_exact = al.yield_strength + et * (eps_tot - eps_y);
    let ep_exact = eps_tot - sigma_pl_exact / al.youngs_modulus;
    let rx_pl_exact = sigma_pl_exact * area;

    let left = hex_bar.select_nodes(|_, p| p.x.abs() < 1e-9);
    let right = hex_bar.select_nodes(|_, p| (p.x - l).abs() < 1e-9);
    let bottom = hex_bar.select_nodes(|_, p| p.y.abs() < 1e-9);
    let back = hex_bar.select_nodes(|_, p| p.z.abs() < 1e-9);

    let mut pl_prob = PlasticProblem::new(
        al.clone(),
        PlasticConfig::from_tangent_ratio(al.youngs_modulus, et_ratio, 10),
    );
    for &n in &left {
        pl_prob.constraints.push(NodeConstraint::roller_x(n));
    }
    for &n in &bottom {
        pl_prob.constraints.push(NodeConstraint::roller_y(n));
    }
    for &n in &back {
        pl_prob.constraints.push(NodeConstraint::roller_z(n));
    }
    for &n in &right {
        pl_prob.constraints.push(NodeConstraint::prescribed(
            n,
            [true, false, false],
            [u_bar_pl, 0.0, 0.0],
        ));
    }
    pl_prob.reaction_groups.push(ReactionGroup {
        name: "left".into(),
        nodes: left.clone(),
    });
    pl_prob.reaction_groups.push(ReactionGroup {
        name: "right".into(),
        nodes: right.clone(),
    });

    let pl_res = solve_plastic(&hex_bar, &pl_prob).unwrap();
    let pl_sxx = pl_res.static_result.element_stresses[0].voigt[0];
    let pl_ep = pl_res.max_eq_plastic_strain;
    let pl_r_right = pl_res
        .static_result
        .anchor_reactions
        .iter()
        .find(|a| a.anchor == "right")
        .unwrap()
        .force_n
        .x;
    let pl_r_left = pl_res
        .static_result
        .anchor_reactions
        .iter()
        .find(|a| a.anchor == "left")
        .unwrap()
        .force_n
        .x;
    let err_pl_s = (pl_sxx - sigma_pl_exact).abs() / sigma_pl_exact;
    let err_pl_ep = (pl_ep - ep_exact).abs() / ep_exact;
    let err_pl_r = (pl_r_right - rx_pl_exact).abs() / rx_pl_exact;
    println!(
        "[Prescribed Disp J2 Plastic] sxx={:.3} MPa (exact {:.3}, err={:.4}%) | ep={:.6} (exact {:.6}, err={:.4}%) | R_left={:.1} N R_right={:.1} N (exact +-{:.1} N, err={:.4}%)",
        pl_sxx * 1e-6,
        sigma_pl_exact * 1e-6,
        err_pl_s * 100.0,
        pl_ep,
        ep_exact,
        err_pl_ep * 100.0,
        pl_r_left,
        pl_r_right,
        rx_pl_exact,
        err_pl_r * 100.0
    );
    assert!(err_pl_s < 5e-4, "Plastic disp-control stress err {:.4}% >= 0.05%", err_pl_s * 100.0);
    assert!(err_pl_ep < 5e-4, "Plastic disp-control ep err {:.4}% >= 0.05%", err_pl_ep * 100.0);
    assert!(err_pl_r < 5e-4, "Plastic disp-control reaction err {:.4}% >= 0.05%", err_pl_r * 100.0);
    assert!(
        (pl_r_left + pl_r_right).abs() / rx_pl_exact < 1e-6,
        "Plastic disp-control equilibrium broken"
    );

    // 3. Displacement-Controlled Total Lagrangian Large Compression (-10% finite strain!)
    let mut nl_prob = NonlinearStaticProblem::new(
        al.clone(),
        NonlinearStaticConfig {
            num_steps: 5,
            ..Default::default()
        },
    );
    for &n in &left {
        nl_prob.constraints.push(NodeConstraint::roller_x(n));
    }
    for &n in &bottom {
        nl_prob.constraints.push(NodeConstraint::roller_y(n));
    }
    for &n in &back {
        nl_prob.constraints.push(NodeConstraint::roller_z(n));
    }
    for &n in &right {
        nl_prob.constraints.push(NodeConstraint::prescribed(
            n,
            [true, false, false],
            [-0.05, 0.0, 0.0], // -10% compression on 0.5m bar!
        ));
    }
    let nl_res = solve_nonlinear_static(&hex_bar, &nl_prob).unwrap();
    assert!(nl_res.min_det_f > 0.8 && nl_res.min_det_f < 1.0);
    assert!(nl_res.static_result.element_stresses[0].voigt[0] < -5.0e9);

    // 4. DSL disp() + Multi-Loadcase Shared-K Prescribed Displacement + `voigt inspect <file.vgt> --json`
    let dsl_lc_disp = r#"model "actuator_stroke_envelope" {
  geometry: box(500mm, 40mm, 40mm)
  mesh: hex8(size=20mm)
  material: Al6061_T6
  fix(face="left", axes="x")
  fix(face="bottom", axes="y")
  fix(face="back", axes="z")
  disp(face="right", value=[1.0mm, free, free])
  loadcase "stroke_1mm" { disp(face="right", value=[1.0mm, free, free]) }
  loadcase "stroke_2mm" { disp(face="right", value=[2.0mm, free, free]) }
  scl(name="mid_section", p0=[250mm, 0mm, 20mm], p1=[250mm, 40mm, 20mm])
  fatigue(cycles=1e6, R=-1)
  solve: static(safety_factor=1.5)
}"#;
    let exec_env = execute_spec(parse_dsl(dsl_lc_disp).unwrap(), None).unwrap();
    match &exec_env.outcome {
        SimulationOutcome::LoadcaseEnvelope(env) => {
            assert_eq!(env.cases.len(), 2);
            assert_eq!(env.governing_loadcase, "stroke_2mm");
            let vm1 = env.cases[0].result.max_von_mises;
            let vm2 = env.cases[1].result.max_von_mises;
            let err1 = (vm1 - sigma_exact).abs() / sigma_exact;
            let err2 = (vm2 - 2.0 * sigma_exact).abs() / (2.0 * sigma_exact);
            assert!(err1 < 1e-4, "Loadcase disp 1mm VM err {:.5}%", err1 * 100.0);
            assert!(err2 < 1e-4, "Loadcase disp 2mm VM err {:.5}%", err2 * 100.0);
        }
        _ => panic!("Expected LoadcaseEnvelope outcome"),
    }

    // Verify in-memory WASM inspect API & CLI `voigt inspect <file.vgt> --json` subprocess!
    let wasm_insp = inspect_dsl_json(dsl_lc_disp);
    assert!(wasm_insp.contains("\"ok\":true"));
    assert!(wasm_insp.contains("\"voigt.inspect.v1\""));
    assert!(wasm_insp.contains("\"actuator_stroke_envelope\""));
    assert!(wasm_insp.contains("disp(right:x)"));
    assert!(wasm_insp.contains("\"estimated_dofs\""));

    let tmp_vgt = std::env::temp_dir().join("voigt_v366_inspect_test.vgt");
    std::fs::write(&tmp_vgt, dsl_lc_disp).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_voigt"))
        .args(["inspect", tmp_vgt.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&tmp_vgt);
    assert!(
        out.status.success(),
        "voigt inspect .vgt failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"schema\": \"voigt.inspect.v1\""));
    assert!(stdout.contains("\"name\": \"actuator_stroke_envelope\""));
    assert!(stdout.contains("\"solver\": \"static_loadcase_envelope\""));
    assert!(stdout.contains("\"scl_count\": 1"));
    assert!(stdout.contains("\"fatigue\": true"));
    assert!(stdout.contains("\"tokens\""));
}

#[test]
fn golden_submodeling_and_bolt_joint_audit() {
    use voigt::audit::{audit_bolt_joints, audit_executed_simulation};
    use voigt::dsl::{DslStatement, SimulationOutcome, execute_spec, parse_dsl};
    use voigt::geometry::NamedHole;
    use voigt::structural::{
        NodeConstraint, detect_submodel_cut_faces, sample_displacement_at_point, solve_submodel,
    };
    use voigt::wasm_api::{eval_dsl_json, solve_dsl_json};

    // 1. Submodeling Patch-Test Exactness (HEX8 & TET10):
    //    Global uniaxial tension bar [0, 0.50] x [0, 0.04] x [0, 0.04] under sigma_0 = 100 MPa.
    //    Cut interior submodel [0.10, 0.30] x [0, 0.04] x [0, 0.04] with 2x finer mesh!
    let (l, h, w) = (0.50_f64, 0.04_f64, 0.04_f64);
    let sigma_0 = 100.0e6_f64;
    let al = lookup_material("Al6061_T6").unwrap();

    let g_hex = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, w), 5, 2, 2);
    let s_hex = VolumeMesh::structured_hex8_box(
        Vec3::new(0.10, 0.0, 0.0),
        Vec3::new(0.30, h, w),
        4,
        4,
        4,
    );
    let g_tet10 = VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(l, h, w), 3, 1, 1);
    let s_tet10 = VolumeMesh::structured_tet10_box(
        Vec3::new(0.10, 0.0, 0.0),
        Vec3::new(0.30, h, w),
        2,
        2,
        2,
    );

    for (label, g_mesh, s_mesh) in [
        ("HEX8", &g_hex, s_hex),
        ("TET10", &g_tet10, s_tet10),
    ] {
        let left = g_mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
        let bottom = g_mesh.select_nodes(|_, p| p.y.abs() < 1e-9);
        let back = g_mesh.select_nodes(|_, p| p.z.abs() < 1e-9);
        let right_faces = g_mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6 && f.normal.x > 0.5);

        let mut g_prob = StaticProblem::new(al.clone());
        for &n in &left {
            g_prob.constraints.push(NodeConstraint::roller_x(n));
        }
        for &n in &bottom {
            g_prob.constraints.push(NodeConstraint::roller_y(n));
        }
        for &n in &back {
            g_prob.constraints.push(NodeConstraint::roller_z(n));
        }
        g_prob.loads.push(StructuralLoad::SurfaceTraction {
            face_indices: right_faces,
            traction: Vec3::new(sigma_0, 0.0, 0.0),
        });
        let g_res = solve_static(g_mesh, &g_prob).unwrap();

        let cut_faces = detect_submodel_cut_faces(
            g_mesh,
            &s_mesh,
            Vec3::new(0.10, 0.0, 0.0),
            Vec3::new(0.30, h, w),
        );
        assert!(!cut_faces.is_empty(), "{label} cut_faces must not be empty");

        let sub = solve_submodel(
            g_mesh,
            &g_res,
            s_mesh,
            al.clone(),
            &cut_faces,
            Vec::new(),
            Vec::new(),
        )
        .unwrap();

        // Check displacement reproduction at every single interior & boundary node of submodel!
        let mut max_u_err = 0.0_f64;
        let max_u_ref = g_res.max_displacement.max(1e-12);
        for (ni, &pt) in sub.sub_mesh.nodes.iter().enumerate() {
            let u_ref = sample_displacement_at_point(g_mesh, &g_res.raw_u, pt);
            let err = (sub.static_result.displacements[ni] - u_ref).norm() / max_u_ref;
            max_u_err = max_u_err.max(err);
        }
        let avg_sxx: f64 = sub
            .static_result
            .element_stresses
            .iter()
            .map(|s| s.voigt[0])
            .sum::<f64>()
            / sub.static_result.element_stresses.len() as f64;
        let err_s = (avg_sxx - sigma_0).abs() / sigma_0;
        println!(
            "[Submodel Patch {label}] cut_nodes={} | u_err={:.5}% | sxx={:.4} MPa (exact 100.0000, err={:.5}%) | cut_mismatch={:.2e} m",
            sub.cut_boundary_nodes,
            max_u_err * 100.0,
            avg_sxx * 1e-6,
            err_s * 100.0,
            sub.max_cut_disp_mismatch_m
        );
        assert!(max_u_err < 1e-4, "{label} submodel u err {:.5}% >= 0.01%", max_u_err * 100.0);
        assert!(err_s < 1e-4, "{label} submodel stress err {:.5}% >= 0.01%", err_s * 100.0);
        assert!(sub.max_cut_disp_mismatch_m < 1e-12);
    }

    // 2. Local Refinement Accuracy via `.vgt` DSL `submodel(box=[...], size=...)`:
    //    Coarse cantilever beam root submodeled at 2x finer mesh -> ZZ error drops cleanly!
    let dsl_sub = r#"model "cantilever_root_submodel" {
  geometry: box(300mm, 40mm, 40mm)
  mesh: hex8(size=20mm)
  material: Al6061_T6
  fix(face="left")
  load(face="right", force=[0, -2500N, 0])
  submodel(box=[0mm, 0mm, 0mm, 120mm, 40mm, 40mm], size=10mm)
  solve: static(safety_factor=2.0)
}"#;
    let exec_sub = execute_spec(parse_dsl(dsl_sub).unwrap(), None).unwrap();
    let global_zz = match &exec_sub.outcome {
        SimulationOutcome::Static(r) => r.zz_error_pct,
        _ => panic!("expected static outcome"),
    };
    let sm = exec_sub.submodel_result.as_ref().expect("submodel result present");
    let local_zz = sm.static_result.zz_error_pct;
    println!(
        "[Submodel Refinement] global_elems={} global_ZZ={:.2}% -> sub_elems={} local_ZZ={:.2}% | cut_nodes={} mismatch={:.2e} m",
        exec_sub.mesh.num_elements(),
        global_zz,
        sm.sub_mesh.num_elements(),
        local_zz,
        sm.cut_boundary_nodes,
        sm.max_cut_disp_mismatch_m
    );
    assert!(sm.sub_mesh.num_elements() > exec_sub.mesh.num_elements());
    assert!(
        local_zz < global_zz,
        "Expected local submodel ZZ error ({local_zz:.2}%) < global ZZ ({global_zz:.2}%)"
    );
    assert!(sm.max_cut_disp_mismatch_m < 1e-12);

    let sub_json = solve_dsl_json(dsl_sub);
    assert!(sub_json.contains("\"ok\":true"));
    assert!(sub_json.contains("\"submodel\""));
    assert!(sub_json.contains("\"submodel_zz_error_pct\""));

    // 3. Bolt Joint Bearing & Double-Plane Shear Tear-Out Margin Audit (exact analytical + servo bracket DSL):
    //    Lug plate [0, 0.10] x [0, 0.06] x [0, 0.01], hole D=12mm (R=6mm), t=10mm, center=(0.082, 0.030, 0.005)
    //    Edge distance along +X load direction: e = 0.100 - 0.082 = 18.0 mm (e/D = 1.50 exact!)
    //    Radial load F_x = 12,000 N ->
    //      Bearing stress:  sigma_b = 12000 / (0.012 * 0.010) = 100.000 MPa (FoS = 276 / 100 = 2.7600)
    //      Shear tear-out:  tau_so  = 12000 / (2 * (0.018 - 0.006) * 0.010) = 50.000 MPa
    //                       tau_y   = 276 / sqrt(3) = 159.3487 MPa -> FoS = 3.1870
    let lug_mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.10, 0.06, 0.01), 2, 2, 1);
    let lug_hole = NamedHole {
        name: "pin_hole".into(),
        center: Vec3::new(0.082, 0.030, 0.005),
        axis: 'z',
        radius: 0.006,
        length: 0.010,
    };
    let stmts = vec![DslStatement::BearingLoad {
        anchor: "pin_hole".into(),
        force: Vec3::new(12_000.0, 0.0, 0.0),
    }];
    let bj_list = audit_bolt_joints(&lug_mesh, &al, &[lug_hole], &stmts, &[], 2.0);
    assert_eq!(bj_list.len(), 1);
    let bj = &bj_list[0];
    let sb_exact = 100.0_f64;
    let tso_exact = 50.0_f64;
    let fos_b_exact = 276.0 / sb_exact;
    let fos_so_exact = (276.0 / 3.0_f64.sqrt()) / tso_exact;
    assert!((bj.bearing_stress_mpa - sb_exact).abs() / sb_exact < 1e-4);
    assert!((bj.bearing_fos - fos_b_exact).abs() / fos_b_exact < 1e-4);
    assert!((bj.tearout_shear_stress_mpa - tso_exact).abs() / tso_exact < 1e-4);
    assert!((bj.tearout_fos - fos_so_exact).abs() / fos_so_exact < 1e-4);
    assert!((bj.edge_ratio_e_over_d - 1.5).abs() < 1e-6);
    assert!(bj.passes);

    // End-to-end eval JSON on cnc_servo_bracket with named bolt holes (top_hole has axis='y',
    // so force=[2400N, 0, 0] applies a pure 2400 N radial bearing/tear-out load toward the nose edge)!
    let dsl_bracket = r#"model "servo_bolt_audit" {
  geometry: part("cnc_servo_bracket")
  mesh: hex8(size=8.0mm)
  material: Al6061_T6
  fix(face="left")
  bearing_load(face="top_hole", force=[2400N, 0, 0])
  solve: static(safety_factor=2.0)
}"#;
    let exec_br = execute_spec(parse_dsl(dsl_bracket).unwrap(), None).unwrap();
    let audit_br = audit_executed_simulation(&exec_br);
    assert!(
        !audit_br.bolt_joints.is_empty(),
        "Expected named holes on cnc_servo_bracket to populate bolt_joints"
    );
    let top_bj = audit_br
        .bolt_joints
        .iter()
        .find(|b| b.hole_name == "top_hole")
        .expect("top_hole audited");
    assert!((top_bj.radial_load_n - 2400.0).abs() < 1e-3);
    assert!(top_bj.bearing_stress_mpa > 1.0);
    assert!(top_bj.tearout_shear_stress_mpa > 1.0);

    let eval_json = eval_dsl_json(dsl_bracket);
    assert!(eval_json.contains("\"ok\":true"));
    assert!(eval_json.contains("\"bolt_joints\""));
    assert!(eval_json.contains("\"bearing_fos\""));
    assert!(eval_json.contains("\"tearout_fos\""));
    println!(
        "[Bolt Audit] lug bearing={:.2} MPa (FoS {:.2}x) tearout={:.2} MPa (FoS {:.2}x) e/D={:.2} | bracket top_hole bearing={:.2} MPa FoS={:.2}x tearout={:.2} MPa FoS={:.2}x",
        bj.bearing_stress_mpa,
        bj.bearing_fos,
        bj.tearout_shear_stress_mpa,
        bj.tearout_fos,
        bj.edge_ratio_e_over_d,
        top_bj.bearing_stress_mpa,
        top_bj.bearing_fos,
        top_bj.tearout_shear_stress_mpa,
        top_bj.tearout_fos
    );
}

#[test]
fn golden_clt_laminate_homogenization_and_fpf_audit() {
    use voigt::audit::audit_executed_simulation;
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::material::{LaminateSpec, homogenize_laminate, lamina_q_matrix};
    use voigt::mcp::handle_mcp_message;
    use voigt::wasm_api::{eval_dsl_json, solve_dsl_json};

    // Base lamina CFRP_T300 (E1=135 GPa, E2=10 GPa, nu12=0.28, G12=5 GPa, Xt=1500, Xc=1200, Yt=50, Yc=200, S12=70 MPa)
    let cfrp = lookup_material("CFRP_T300").unwrap();
    let ortho = cfrp.orthotropic.unwrap();
    let str_o = cfrp.ortho_strength.unwrap();
    let q = lamina_q_matrix(&ortho);
    let (q11, q22, q12) = (q[0][0], q[1][1], q[0][1]);

    // 1. [0/90]s Symmetric Cross-Ply Exact Closed-Form CLT Verification
    let cp_spec = LaminateSpec {
        base_material_id: "CFRP_T300".into(),
        angles_deg: vec![0.0, 90.0],
        symmetric: true,
        ply_thickness_m: 0.125e-3,
    };
    let cp = homogenize_laminate(&cp_spec).unwrap();
    assert!(cp.is_symmetric && cp.is_balanced);
    assert!(cp.b_coupling_norm < 1e-12);
    assert_eq!(cp.full_angles_deg, vec![0.0, 90.0, 90.0, 0.0]);

    let ex_cp_exact = ((q11 + q22).powi(2) - 4.0 * q12 * q12) / (2.0 * (q11 + q22));
    let nu_cp_exact = 2.0 * q12 / (q11 + q22);
    let err_cp_ex = (cp.ex_eff - ex_cp_exact).abs() / ex_cp_exact;
    let err_cp_ey = (cp.ey_eff - ex_cp_exact).abs() / ex_cp_exact;
    let err_cp_nu = (cp.nu_xy_eff - nu_cp_exact).abs() / nu_cp_exact;
    println!(
        "[CLT [0/90]s] Ex={:.4} GPa Ey={:.4} GPa (exact {:.4} GPa, err={:.5}%) | nu_xy={:.6} (exact {:.6}, err={:.5}%) | ||B||={:.2e}",
        cp.ex_eff * 1e-9,
        cp.ey_eff * 1e-9,
        ex_cp_exact * 1e-9,
        err_cp_ex.max(err_cp_ey) * 100.0,
        cp.nu_xy_eff,
        nu_cp_exact,
        err_cp_nu * 100.0,
        cp.b_coupling_norm
    );
    assert!(err_cp_ex < 1e-4, "[0/90]s Ex err {:.5}% >= 0.01%", err_cp_ex * 100.0);
    assert!(err_cp_ey < 1e-4, "[0/90]s Ey err {:.5}% >= 0.01%", err_cp_ey * 100.0);
    assert!(err_cp_nu < 1e-4, "[0/90]s nu err {:.5}% >= 0.01%", err_cp_nu * 100.0);

    // 2. [0/45/-45/90]s Quasi-Isotropic 8-Ply Exact Invariant Verification
    let qi_spec = LaminateSpec {
        base_material_id: "CFRP_T300".into(),
        angles_deg: vec![0.0, 45.0, -45.0, 90.0],
        symmetric: true,
        ply_thickness_m: 0.125e-3,
    };
    let qi = homogenize_laminate(&qi_spec).unwrap();
    assert!(qi.is_symmetric && qi.is_balanced);
    assert!(qi.b_coupling_norm < 1e-12);
    assert_eq!(qi.full_angles_deg.len(), 8);

    let g_iso_rel = qi.ex_eff / (2.0 * (1.0 + qi.nu_xy_eff));
    let err_qi_xy = (qi.ex_eff - qi.ey_eff).abs() / qi.ex_eff;
    let err_qi_g = (qi.gxy_eff - g_iso_rel).abs() / g_iso_rel;
    println!(
        "[CLT [0/45/-45/90]s] Ex={:.4} GPa Ey={:.4} GPa (diff={:.5}%) | Gxy={:.4} GPa vs Ex/(2(1+nu))={:.4} GPa (err={:.5}%) | nu_xy={:.5}",
        qi.ex_eff * 1e-9,
        qi.ey_eff * 1e-9,
        err_qi_xy * 100.0,
        qi.gxy_eff * 1e-9,
        g_iso_rel * 1e-9,
        err_qi_g * 100.0,
        qi.nu_xy_eff
    );
    assert!(err_qi_xy < 1e-4, "Quasi-isotropic Ex vs Ey diff {:.5}% >= 0.01%", err_qi_xy * 100.0);
    assert!(err_qi_g < 1e-3, "Quasi-isotropic Gxy relation err {:.5}% >= 0.1%", err_qi_g * 100.0);

    // Verify unsymmetric [0/90] is flagged with non-zero B coupling matrix
    let unsym = homogenize_laminate(&LaminateSpec {
        base_material_id: "CFRP_T300".into(),
        angles_deg: vec![0.0, 90.0],
        symmetric: false,
        ply_thickness_m: 0.125e-3,
    })
    .unwrap();
    assert!(!unsym.is_symmetric);
    assert!(unsym.b_coupling_norm > 0.05);

    // 3. End-to-End 3D Solid FEA + `.vgt` DSL Uniaxial Tension [0/90]s First-Ply Failure (FPF) Audit!
    //    Bar: 200mm x 20mm x 10mm (A = 200 mm^2), uniaxial force Fx = 80,000 N -> sigma_x = 400 MPa!
    let sigma_x = 400.0e6_f64;
    let dsl_lam = r#"model "cfrp_crossply_fpf" {
  geometry: box(200mm, 20mm, 10mm)
  mesh: hex8(size=10mm)
  laminate(base=CFRP_T300, angles=[0, 90], symmetric=true, ply_thickness=0.125)
  fix(face="left", axes="x")
  fix(face="bottom", axes="y")
  fix(face="back", axes="z")
  load(face="right", force=[80000N, 0, 0])
  solve: static(safety_factor=1.5)
}"#;
    let exec = execute_spec(parse_dsl(dsl_lam).unwrap(), None).unwrap();
    let st_res = match &exec.outcome {
        SimulationOutcome::Static(r) => r,
        _ => panic!("expected static outcome"),
    };

    // Check 3D FEA axial displacement matches exact CLT homogenized stiffness Ex_eff!
    let u_exact = sigma_x * 0.200 / ex_cp_exact;
    let right_nodes = exec.mesh.select_nodes(|_, p| (p.x - 0.200).abs() < 1e-6);
    let avg_ux: f64 = right_nodes
        .iter()
        .map(|&n| st_res.displacements[n].x)
        .sum::<f64>()
        / right_nodes.len() as f64;
    let err_u = (avg_ux - u_exact).abs() / u_exact;
    assert!(err_u < 1e-4, "3D CLT axial elongation err {:.5}% >= 0.01%", err_u * 100.0);

    // Exact analytical CLT 90-deg ply stress & Tsai-Wu / Max-Stress FPF Reserve Factor under sigma_x = 400 MPa:
    let eps_x_exact = sigma_x / ex_cp_exact;
    let eps_y_exact = -nu_cp_exact * eps_x_exact;
    // In 90-deg ply: eps_1 = eps_y, eps_2 = eps_x
    let s1_90 = q11 * eps_y_exact + q12 * eps_x_exact;
    let s2_90 = q12 * eps_y_exact + q22 * eps_x_exact;
    let (_, tw_rf_exact) =
        str_o.tsai_wu_local(&voigt::math::StressTensor::from_voigt([s1_90, s2_90, 0.0, 0.0, 0.0, 0.0]));
    let ms_rf_exact = str_o.yt / s2_90;

    let la = exec.laminate_audit.as_ref().expect("laminate_audit present");
    assert_eq!(la.num_plies, 4);
    assert!((la.fpf_angle_deg - 90.0).abs() < 1e-6, "FPF must occur in 90-deg ply");
    assert_eq!(la.fpf_mode, "matrix_tension");
    let err_tw_rf = (la.fpf_reserve_factor - tw_rf_exact).abs() / tw_rf_exact;
    let err_ms_rf = (la.fpf_max_stress_rf - ms_rf_exact).abs() / ms_rf_exact;
    println!(
        "[CLT 3D FPF [0/90]s] u_err={:.5}% | FPF ply #{} ({:.0}deg, mode={}) | TW_RF={:.5} (exact {:.5}, err={:.5}%) | MS_RF={:.5} (exact {:.5}, err={:.5}%)",
        err_u * 100.0,
        la.fpf_ply_index,
        la.fpf_angle_deg,
        la.fpf_mode,
        la.fpf_reserve_factor,
        tw_rf_exact,
        err_tw_rf * 100.0,
        la.fpf_max_stress_rf,
        ms_rf_exact,
        err_ms_rf * 100.0
    );
    assert!(err_tw_rf < 1e-4, "FPF Tsai-Wu RF err {:.5}% >= 0.01%", err_tw_rf * 100.0);
    assert!(err_ms_rf < 1e-4, "FPF Max-Stress RF err {:.5}% >= 0.01%", err_ms_rf * 100.0);

    // Audit flags FPF failure (since RF < 1.0 at 400 MPa on [0/90]s!) and emits LAMINATE_FPF recommendation
    let audit = audit_executed_simulation(&exec);
    assert_eq!(audit.verdict, voigt::audit::AuditVerdict::Fail);
    assert!(audit.recommendations.iter().any(|r| r.category == "LAMINATE_FPF"));

    // Verify WASM API & MCP JSON wiring
    let solve_json = solve_dsl_json(dsl_lam);
    assert!(solve_json.contains("\"ok\":true") && solve_json.contains("\"laminate_audit\""));
    let eval_json = eval_dsl_json(dsl_lam);
    assert!(eval_json.contains("\"ok\":true") && eval_json.contains("\"matrix_tension\""));
    assert!(eval_json.contains("\"abd_summary\"") && eval_json.contains("\"first_ply_failure\""));

    let escaped = dsl_lam
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":88,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("laminate_audit") && resp.contains("matrix_tension"));
}

#[test]
fn golden_response_spectrum_srss_cqc_and_modal_mass() {
    use voigt::audit::audit_executed_simulation;
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::modal::{ModalProblem, solve_modal};
    use voigt::random_vib::{
        ResponseSpectrumProblem, STD_GRAVITY, SpectrumCombination, SpectrumPoint, cqc_correlation,
        solve_response_spectrum,
    };
    use voigt::structural::ElasticFoundation;
    use voigt::wasm_api::{eval_dsl_json, solve_dsl_json};

    // 1. 3-Axis Effective Modal Mass Conservation (Winkler-mounted steel block, 0 hard clamps => 100% free mass!)
    let steel = lookup_material("Steel_304").unwrap();
    let block = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.20, 0.10, 0.20), 2, 2, 2);
    let bot_faces = block.select_faces(|f| f.centroid.y.abs() < 1e-6 && f.normal.y < -0.5);
    let mut mp_block = ModalProblem::new(steel.clone(), 6);
    mp_block
        .foundations
        .push(ElasticFoundation::new(bot_faces, 1.0e7, 2.0e6));
    let mres_block = solve_modal(&block, &mp_block).unwrap();
    for axis in 0..3 {
        assert!(
            mres_block.cumulative_mass_ratios[axis] > 0.99,
            "Axis {axis} effective modal mass {:.4} should conserve > 99% of free block mass",
            mres_block.cumulative_mass_ratios[axis]
        );
        assert!(mres_block.modal_mass_90pct_pass[axis]);
    }
    println!(
        "[Modal Mass Conservation] 6 modes Winkler block cum_ratios=[{:.4}, {:.4}, {:.4}] (90%_pass={:?})",
        mres_block.cumulative_mass_ratios[0],
        mres_block.cumulative_mass_ratios[1],
        mres_block.cumulative_mass_ratios[2],
        mres_block.modal_mass_90pct_pass
    );

    // 2. Flat Acceleration Spectrum (Sa = 10.0 g) Single-Mode Closed-Form Displacement & Base Shear
    let al = lookup_material("Al6061_T6").unwrap();
    let beam = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.40, 0.03, 0.05), 10, 2, 2);
    let left_nodes = beam.select_nodes(|_, p| p.x.abs() < 1e-9);
    let flat_10g = vec![
        SpectrumPoint {
            freq_hz: 1.0,
            accel_g: 10.0,
        },
        SpectrumPoint {
            freq_hz: 5000.0,
            accel_g: 10.0,
        },
    ];
    let mut rs_1m = ResponseSpectrumProblem::new(
        al.clone(),
        flat_10g.clone(),
        Vec3::new(0.0, 1.0, 0.0),
        0.05,
        SpectrumCombination::Cqc,
    );
    rs_1m.fix_nodes(&left_nodes);
    rs_1m.num_modes = 1;
    let res_1m = solve_response_spectrum(&beam, &rs_1m).unwrap();
    let m1 = &res_1m.modal_result.modes[0];
    let g1 = m1.participation_factors[1];
    let sa_ms2 = 10.0 * STD_GRAVITY;
    let u1_exact = (g1 * sa_ms2 / m1.omega_rad_s.powi(2) * m1.m_norm_scale).abs();
    let vb1_exact = (g1 * g1) * sa_ms2;
    let err_u1 = (res_1m.max_disp_m - u1_exact).abs() / u1_exact;
    let err_vb1 = (res_1m.base_shear_n - vb1_exact).abs() / vb1_exact;
    println!(
        "[Spectrum 1-Mode Flat 10g] f1={:.2} Hz | max_u={:.5} mm (exact {:.5}, err={:.5}%) | Vb={:.4} N (exact {:.4}, err={:.5}%)",
        m1.frequency_hz,
        res_1m.max_disp_m * 1e3,
        u1_exact * 1e3,
        err_u1 * 100.0,
        res_1m.base_shear_n,
        vb1_exact,
        err_vb1 * 100.0
    );
    assert!(err_u1 < 1e-3, "1-mode spectral disp err {:.5}% >= 0.1%", err_u1 * 100.0);
    assert!(err_vb1 < 1e-3, "1-mode base shear err {:.5}% >= 0.1%", err_vb1 * 100.0);

    // 3. Closely-Spaced Symmetric Square-Section Cantilever (45-deg Diagonal Excitation):
    //    (a) Exact degenerate square 0.04 x 0.04 m -> omega_1 == omega_2 -> rho_12 = 1.00000 EXACT!
    //        Verify CQC base shear is 100% rotationally invariant (equals Y-axis single-mode base shear)!
    let sq = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.40, 0.04, 0.04), 8, 2, 2);
    let sq_left = sq.select_nodes(|_, p| p.x.abs() < 1e-9);
    let flat_5g = vec![
        SpectrumPoint {
            freq_hz: 1.0,
            accel_g: 5.0,
        },
        SpectrumPoint {
            freq_hz: 5000.0,
            accel_g: 5.0,
        },
    ];
    let mut sq_y = ResponseSpectrumProblem::new(
        al.clone(),
        flat_5g.clone(),
        Vec3::new(0.0, 1.0, 0.0),
        0.05,
        SpectrumCombination::Cqc,
    );
    sq_y.fix_nodes(&sq_left);
    sq_y.num_modes = 2;
    let res_sq_y = solve_response_spectrum(&sq, &sq_y).unwrap();

    let mut sq_diag = sq_y.clone();
    sq_diag.excitation_dir = Vec3::new(0.0, 1.0, 1.0); // 45-deg diagonal
    let res_sq_cqc = solve_response_spectrum(&sq, &sq_diag).unwrap();
    let rho_12 = res_sq_cqc.correlation_matrix[0][1];
    assert!(
        (rho_12 - 1.0).abs() < 1e-5,
        "Degenerate symmetric square modes must have CQC rho_12 == 1.00000, got {rho_12:.6}"
    );
    assert!((cqc_correlation(100.0, 100.0, 0.05) - 1.0).abs() < 1e-12);
    let inv_err = (res_sq_cqc.base_shear_n - res_sq_y.base_shear_n).abs() / res_sq_y.base_shear_n;
    assert!(
        inv_err < 1e-4,
        "CQC base shear must be rotationally invariant on degenerate square section (err={:.5}%)",
        inv_err * 100.0
    );

    //    (b) Near-symmetric square 0.04000 x 0.04002 m (0.05% split locks pure Y & Z modes cleanly!)
    //        Under 45-deg diagonal excitation, SRSS under-predicts base shear & corner stress by 1/sqrt(2),
    //        whereas CQC recovers the exact sqrt(2) = 1.41421 amplification!
    let near_sq =
        VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.40, 0.04000, 0.04002), 8, 2, 2);
    let ns_left = near_sq.select_nodes(|_, p| p.x.abs() < 1e-9);
    let mut ns_cqc_p = ResponseSpectrumProblem::new(
        al.clone(),
        flat_5g.clone(),
        Vec3::new(0.0, 1.0, 1.0),
        0.05,
        SpectrumCombination::Cqc,
    );
    ns_cqc_p.fix_nodes(&ns_left);
    ns_cqc_p.num_modes = 2;
    let ns_cqc = solve_response_spectrum(&near_sq, &ns_cqc_p).unwrap();

    let mut ns_srss_p = ns_cqc_p.clone();
    ns_srss_p.method = SpectrumCombination::Srss;
    let ns_srss = solve_response_spectrum(&near_sq, &ns_srss_p).unwrap();

    let ratio_vb = ns_cqc.base_shear_n / ns_srss.base_shear_n;
    let ratio_vm = ns_cqc.max_von_mises_pa / ns_srss.max_von_mises_pa;
    let sqrt2 = std::f64::consts::SQRT_2;
    let err_ratio_vb = (ratio_vb - sqrt2).abs() / sqrt2;
    let err_ratio_vm = (ratio_vm - sqrt2).abs() / sqrt2;
    println!(
        "[Spectrum CQC vs SRSS 45-deg] rho_12={:.6} | Vb_CQC/Vb_SRSS={:.5} (exact sqrt(2)={:.5}, err={:.4}%) | VM_CQC/VM_SRSS={:.5} (err={:.4}%)",
        ns_cqc.correlation_matrix[0][1],
        ratio_vb,
        sqrt2,
        err_ratio_vb * 100.0,
        ratio_vm,
        err_ratio_vm * 100.0
    );
    assert!(err_ratio_vb < 2e-3, "CQC/SRSS base shear ratio err {:.4}%", err_ratio_vb * 100.0);
    assert!(err_ratio_vm < 5e-3, "CQC/SRSS corner stress ratio err {:.4}%", err_ratio_vm * 100.0);

    // 4. End-to-End `.vgt` DSL `spectrum(...)` + JSON + WASM API + MCP + 90% modal mass audit!
    let dsl_spec = r#"model "seismic_cantilever_cqc" {
  geometry: box(400mm, 30mm, 40mm)
  mesh: hex8(size=20mm)
  material: Al6061_T6
  fix(face="left")
  spectrum(dir=[0, 0, 1], damping=0.05, method=cqc, modes=4, points=[[10, 2.0], [100, 10.0], [1000, 10.0]])
}"#;
    let exec = execute_spec(parse_dsl(dsl_spec).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::ResponseSpectrum(rs) => {
            assert_eq!(rs.method, SpectrumCombination::Cqc);
            assert!(rs.base_shear_n > 0.0 && rs.max_von_mises_pa > 0.0);
            assert!(rs.cumulative_dir_mass_ratio > 0.60);
        }
        _ => panic!("Expected ResponseSpectrum outcome"),
    }
    let audit = audit_executed_simulation(&exec);
    // 4 modes on a cantilever captures ~80% < 90% => MODAL_MASS_INSUFFICIENT should trigger!
    assert!(
        audit
            .recommendations
            .iter()
            .any(|r| r.category == "MODAL_MASS_INSUFFICIENT")
    );

    let s_json = solve_dsl_json(dsl_spec);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"response_spectrum\""));
    assert!(s_json.contains("\"base_shear_n\"") && s_json.contains("\"CQC\""));
    let e_json = eval_dsl_json(dsl_spec);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"MODAL_MASS_INSUFFICIENT\""));

    let escaped = dsl_spec
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":99,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("response_spectrum") && resp.contains("base_shear_n"));
}

#[test]
fn golden_lefm_fracture_and_paris_crack_growth() {
    use std::f64::consts::PI;
    use voigt::dsl::{execute_spec, parse_dsl};
    use voigt::harmonic::{
        CrackType, FractureSpec, evaluate_fracture, lefm_geometry_factor, material_fracture_props,
    };
    use voigt::mcp::handle_mcp_message;
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let al = lookup_material("Al6061_T6").unwrap();
    let props = material_fracture_props(&al); // K_Ic=29.0, dK_th=3.0, C=2e-11, m=3.2

    // 1. Infinite Plate Center Through-Crack (Y = 1.0, m = 3.2 != 2):
    //    sigma_max = 150 MPa, R = 0.1 => delta_sigma = 135 MPa, a0 = 0.5 mm
    let sigma_mpa = 150.0_f64;
    let r_ratio = 0.1_f64;
    let dsigma_mpa = (1.0 - r_ratio) * sigma_mpa;
    let a0 = 0.5e-3_f64;
    let spec_inf = FractureSpec {
        crack_type: CrackType::Through,
        initial_crack_m: a0,
        width_m: 0.0, // infinite plate => Y = 1.0 exact
        aspect_ratio_a_over_c: 0.5,
        stress_ratio_r: r_ratio,
        nominal_stress_pa: None,
        k_ic_override: None,
        dk_th_override: None,
        paris_c_override: None,
        paris_m_override: None,
    };
    let fr = evaluate_fracture(&al, sigma_mpa * 1e6, &spec_inf);
    let ac_exact = (props.k_ic_mpa_sqrt_m / sigma_mpa).powi(2) / PI;
    let exp_p = 1.0 - 0.5 * props.paris_m;
    let n_exact = (ac_exact.powf(exp_p) - a0.powf(exp_p))
        / (props.paris_c * (dsigma_mpa * PI.sqrt()).powf(props.paris_m) * exp_p);

    let err_ac = (fr.critical_crack_mm - ac_exact * 1e3).abs() / (ac_exact * 1e3);
    let err_n = (fr.propagation_cycles - n_exact).abs() / n_exact;
    let err_insp = (fr.inspection_interval_cycles - 0.5 * n_exact).abs() / (0.5 * n_exact);
    println!(
        "[LEFM Infinite Through-Crack] Y={:.5} | a_c={:.4} mm (exact {:.4}, err={:.5}%) | N_prop={:.2} (exact {:.2}, err={:.6}%) | N_insp={:.2}",
        fr.geometry_factor_y0,
        fr.critical_crack_mm,
        ac_exact * 1e3,
        err_ac * 100.0,
        fr.propagation_cycles,
        n_exact,
        err_n * 100.0,
        fr.inspection_interval_cycles
    );
    assert!((fr.geometry_factor_y0 - 1.0).abs() < 1e-12);
    assert!(err_ac < 1e-6, "Critical crack a_c err {:.6}%", err_ac * 100.0);
    assert!(err_n < 1e-4, "Paris RK4 N_prop err {:.6}% >= 0.01%", err_n * 100.0);
    assert!(err_insp < 1e-4);
    assert!(!fr.arrested && !fr.unstable_now);
    assert!(fr.growth_curve.len() >= 10);

    // 2. Single-Edge Crack Limit Y(a/W -> 0) = 1.1215 + Newman-Raju Surface Crack + Threshold Arrest
    let (y_edge_lim, _, _) = lefm_geometry_factor(CrackType::Edge, 1e-7, 1.0, 0.5);
    let err_y_edge = (y_edge_lim - 1.1215).abs() / 1.1215;
    println!("[LEFM Edge Small-Crack Limit] Y(a/W->0)={:.6} (exact 1.1215, err={:.5}%)", y_edge_lim, err_y_edge * 100.0);
    assert!(err_y_edge < 1e-3, "Edge small-crack limit err {:.5}% >= 0.1%", err_y_edge * 100.0);

    let fr_surf = evaluate_fracture(
        &al,
        150.0e6,
        &FractureSpec {
            crack_type: CrackType::Surface,
            initial_crack_m: 1.0e-3,
            width_m: 10.0e-3,
            aspect_ratio_a_over_c: 0.5,
            stress_ratio_r: 0.1,
            ..Default::default()
        },
    );
    assert!(fr_surf.y_deep_point.is_some() && fr_surf.y_surface_point.is_some());
    assert!(fr_surf.critical_crack_mm > fr_surf.initial_crack_mm);

    // Low stress => Delta K < Delta K_th (3.0 MPa*sqrt(m)) => arrested = true!
    let fr_arr = evaluate_fracture(&al, 40.0e6, &spec_inf);
    assert!(
        fr_arr.delta_k_0_mpa_sqrt_m < props.dk_th_mpa_sqrt_m && fr_arr.arrested,
        "Expected crack arrest when dK0={:.2} < dK_th={:.2}",
        fr_arr.delta_k_0_mpa_sqrt_m,
        props.dk_th_mpa_sqrt_m
    );

    // 3. End-to-End 3D Solid FEA `.vgt` Tension Bar -> FEA 1st Principal Stress -> `fracture(...)` -> JSON / HTML5 / WASM / MCP!
    //    200mm x 20mm x 20mm bar (A = 400 mm^2), Fx = 60,000 N => exact sigma_1 = 150.000 MPa!
    let dsl_frac = r#"model "damage_tolerant_lug_bar" {
  geometry: box(200mm, 20mm, 20mm)
  mesh: hex8(size=10mm)
  material: Al6061_T6
  fix(face="left", axes="x")
  fix(face="bottom", axes="y")
  fix(face="back", axes="z")
  load(face="right", force=[60000N, 0, 0])
  fracture(type=through, a0=0.5, width=0, r_ratio=0.1)
  solve: static(safety_factor=1.5)
}"#;
    let exec = execute_spec(parse_dsl(dsl_frac).unwrap(), None).unwrap();
    let f_aud = exec.fracture_audit.as_ref().expect("fracture_audit present");
    let err_s1 = (f_aud.sigma_max_mpa - sigma_mpa).abs() / sigma_mpa;
    let err_n_3d = (f_aud.propagation_cycles - n_exact).abs() / n_exact;
    assert!(err_s1 < 1e-4, "3D FEA sigma_1 err {:.5}%", err_s1 * 100.0);
    assert!(err_n_3d < 2e-4, "3D FEA Paris N_prop err {:.5}%", err_n_3d * 100.0);

    let s_json = solve_dsl_json(dsl_frac);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"fracture_audit\""));
    assert!(s_json.contains("\"propagation_cycles\"") && s_json.contains("\"inspection_interval_cycles\""));

    let e_json = eval_dsl_json(dsl_frac);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"fracture_audit\""));

    let html = export_html_viewer(dsl_frac).unwrap();
    assert!(html.contains("LEFM K_I / SF_K"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_frac
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("fracture_audit") && resp.contains("critical_crack_mm"));
}

#[test]
fn golden_transient_structural_newmark_daf_and_energy() {
    use std::f64::consts::PI;
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::dynamics::{
        DynamicLoadProfile, TransientDynamicProblem, solve_transient_dynamic,
    };
    use voigt::mcp::handle_mcp_message;
    use voigt::modal::{ModalProblem, PointMass, solve_modal};
    use voigt::structural::ElasticFoundation;
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    // Single-DOF-like rigid steel block on soft rubber Winkler foundation (0 hard clamps, pure vertical bounce!):
    // Block: 0.20 x 0.10 x 0.20 m (m = 32 kg), k_n = 1e7 N/m^3 -> K_eff = 4e5 N/m, f_1 = 17.794 Hz, T_1 = 56.198 ms!
    let steel = lookup_material("Steel_304").unwrap();
    let block = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.20, 0.10, 0.20), 2, 2, 2);
    let bot_faces = block.select_faces(|f| f.centroid.y.abs() < 1e-6 && f.normal.y < -0.5);
    let top_faces = block.select_faces(|f| (f.centroid.y - 0.10).abs() < 1e-6 && f.normal.y > 0.5);

    // 1. Undamped Step Load -> Exact DAF = 2.000!
    let mut p_undamped = TransientDynamicProblem::new(
        steel.clone(),
        0.070,
        280, // dt = 0.25 ms (~225 steps/period!)
        DynamicLoadProfile::Step,
        0.0,
    );
    p_undamped
        .foundations
        .push(ElasticFoundation::new(bot_faces.clone(), 1.0e7, 2.0e6));
    p_undamped.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: top_faces.clone(),
        total_force: Vec3::new(0.0, -4000.0, 0.0),
    });
    let r_undamped = solve_transient_dynamic(&block, &p_undamped).unwrap();
    let err_daf0 = (r_undamped.daf - 2.0).abs() / 2.0;
    println!(
        "[Newmark Undamped Step] u_stat={:.4} mm | u_dyn_max={:.4} mm | DAF={:.5} (exact 2.00000, err={:.4}%)",
        r_undamped.static_displacement_m * 1e3,
        r_undamped.peak_displacement_m * 1e3,
        r_undamped.daf,
        err_daf0 * 100.0
    );
    assert!(
        err_daf0 < 0.01,
        "Undamped step DAF err {:.4}% >= 1.0%",
        err_daf0 * 100.0
    );

    // 2. Damped Step Load (zeta = 0.10) -> Exact analytical overshoot DAF = 1 + exp(-pi * zeta / sqrt(1 - zeta^2)) = 1.72924!
    let zeta = 0.10_f64;
    let daf_exact_z = 1.0 + (-PI * zeta / (1.0 - zeta * zeta).sqrt()).exp();
    let mut p_damped = p_undamped.clone();
    p_damped.damping_ratio = zeta;
    let r_damped = solve_transient_dynamic(&block, &p_damped).unwrap();
    let err_daf_z = (r_damped.daf - daf_exact_z).abs() / daf_exact_z;
    println!(
        "[Newmark Damped Step zeta=0.10] DAF={:.5} (exact {:.5}, err={:.4}%)",
        r_damped.daf,
        daf_exact_z,
        err_daf_z * 100.0
    );
    assert!(
        err_daf_z < 0.01,
        "Damped step (zeta=0.10) DAF err {:.4}% >= 1.0%",
        err_daf_z * 100.0
    );

    // 3. Undamped Multi-Cycle Free Vibration Mechanical Energy Conservation:
    //    E(t) = 0.5 v^T M v + 0.5 u^T K u must remain constant to < 0.05% across 4 full periods!
    let n_nodes = block.num_nodes();
    let mut u0 = vec![0.0; 3 * n_nodes];
    for i in 0..n_nodes {
        u0[3 * i + 1] = -0.010; // initial uniform -10 mm vertical compression
    }
    let mut p_free = TransientDynamicProblem::new(
        steel.clone(),
        0.225, // ~4 full bounce periods
        450,
        DynamicLoadProfile::Step,
        0.0,
    );
    p_free
        .foundations
        .push(ElasticFoundation::new(bot_faces.clone(), 1.0e7, 2.0e6));
    p_free.initial_displacement = Some(u0);
    let r_free = solve_transient_dynamic(&block, &p_free).unwrap();
    let e0 = r_free.time_history[0].total_energy_j;
    assert!(e0 > 1.0, "Initial strain energy should be ~20 J, got {e0}");
    let mut max_e_drift = 0.0_f64;
    let mut max_ke = 0.0_f64;
    for rec in &r_free.time_history {
        let drift = (rec.total_energy_j - e0).abs() / e0;
        max_e_drift = max_e_drift.max(drift);
        max_ke = max_ke.max(rec.kinetic_energy_j);
    }
    println!(
        "[Newmark Free-Vib Energy Conservation] E0={:.6} J | peak_KE={:.6} J | max_drift over 4 cycles={:.6}%",
        e0,
        max_ke,
        max_e_drift * 100.0
    );
    assert!(max_ke > 0.9 * e0, "Energy must exchange cleanly between strain and kinetic energy");
    assert!(
        max_e_drift < 5e-4,
        "Newmark average-acceleration mechanical energy drift {:.6}% >= 0.05%",
        max_e_drift * 100.0
    );

    // 4. Ramp-to-Hold & Half-Sine Shock Pulse + `.vgt` DSL `transient_structural(...)` + WASM API + MCP!
    //    Check smooth ramp with rise_time = 2 * T_1 significantly attenuates DAF vs instantaneous step!
    let mut p_ramp = p_undamped.clone();
    p_ramp.duration_s = 0.160;
    p_ramp.num_steps = 320;
    p_ramp.load_profile = DynamicLoadProfile::Ramp { rise_time_s: 0.112 };
    let r_ramp = solve_transient_dynamic(&block, &p_ramp).unwrap();
    assert!(
        r_ramp.daf < 1.30 && r_ramp.daf > 0.95,
        "Slow ramp should attenuate overshoot well below 2.0, got DAF={:.3}",
        r_ramp.daf
    );

    // Also test a lumped-mass axial rod with tip point mass to confirm classic cantilever/rod support
    let al = lookup_material("Al6061_T6").unwrap();
    let rod = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.40, 0.03, 0.03), 6, 1, 1);
    let left_n = rod.select_nodes(|_, p| p.x.abs() < 1e-9);
    let right_n = rod.select_nodes(|_, p| (p.x - 0.40).abs() < 1e-9);
    let mut mp_rod = ModalProblem::new(al.clone(), 1);
    mp_rod.fix_nodes(&left_n);
    for &n in &right_n {
        mp_rod.point_masses.push(PointMass { node: n, mass_kg: 0.5 });
    }
    let m_rod = solve_modal(&rod, &mp_rod).unwrap();
    assert!(m_rod.modes[0].frequency_hz > 10.0);

    let dsl_ts = r#"model "shock_pulse_bracket" {
  geometry: box(240mm, 24mm, 24mm)
  mesh: hex8(size=12mm)
  material: Al6061_T6
  fix(face="left")
  load(face="right", force=[0, -600N, 0])
  transient_structural(duration=30ms, dt=0.5ms, waveform=half_sine, pulse=8ms, damping=0.05)
}"#;
    let exec = execute_spec(parse_dsl(dsl_ts).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::TransientDynamic(td) => {
            assert_eq!(td.load_profile_name, "half_sine");
            assert_eq!(td.time_history.len(), 61);
            assert!(td.daf > 0.5 && td.peak_von_mises_pa > 1.0e6);
        }
        _ => panic!("Expected TransientDynamic outcome"),
    }

    let s_json = solve_dsl_json(dsl_ts);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"transient_structural\""));
    assert!(s_json.contains("\"daf\"") && s_json.contains("\"total_energy_j\""));

    let e_json = eval_dsl_json(dsl_ts);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"daf\""));

    let html = export_html_viewer(dsl_ts).unwrap();
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_ts
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":111,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("daf") && resp.contains("transient_dynamic_newmark"));
}

/// Golden Benchmark 32 (v3.6.12): 3D High-Temperature Arrhenius-Norton Power-Law Creep,
/// Constant-Displacement Stress Relaxation & Larson-Miller Creep Rupture Audit.
///
/// Exact analytical benchmarks:
/// 1. Constant-load uniaxial bar (sigma = 200 MPa, T = 650 C, Norton law):
///    eps_c(t) = A * sigma^n * exp(-Q / (R * T_K)) * t
///    Total axial elongation u_x(L, t) = L * (sigma / E + eps_c(t))
///    Verified to < 0.01% error on 3D HEX8 solid!
/// 2. Constant-displacement uniaxial stress relaxation (prescribed disp u_x(L) = u_0):
///    d(sigma)/dt = -E * A_eff * sigma^n  =>
///    sigma(t) = [ sigma_0^(1-n) + (n - 1) * E * A_eff * t ]^(1 / (1 - n))
///    Verified at t = 25%, 50%, 75%, 100% of duration to < 0.5% error!
/// 3. End-to-end `.vgt` DSL `creep(...)` + `wasm_api` + zero-CDN HTML5 + MCP `voigt_eval`
///    + Larson-Miller rupture life & `CREEP_STRAIN_EXCEEDED` / `CREEP_RUPTURE_RISK` triggers!
#[test]
fn golden_norton_creep_and_stress_relaxation() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::plastic::{CreepConfig, CreepProblem, GAS_CONSTANT_R, solve_creep};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let mat = lookup_material("Inconel_718").unwrap();
    let e_mod = mat.youngs_modulus;
    let l = 0.20_f64;
    let w = 0.04_f64;
    let h = 0.04_f64;
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, w, h), 4, 2, 2);

    // Explicit Arrhenius-Norton parameters chosen so creep strain & relaxation are large and crisp:
    // n = 4.0, Q = 250 kJ/mol, T = 650 C (923.15 K), duration = 1000 h (3.6e6 s)
    let temp_c = 650.0_f64;
    let t_k = temp_c + 273.15;
    let n_exp = 4.0_f64;
    let q_j_mol = 250_000.0_f64;
    let arrh = (-q_j_mol / (GAS_CONSTANT_R * t_k)).exp();
    // Choose A such that at sigma0 = 200 MPa, eps_dot = 1e-9 / s => eps_c(1000h) = 0.36%
    let sigma0 = 200.0e6_f64;
    let target_eps_dot = 1.0e-9_f64;
    let a_const = target_eps_dot / (sigma0.powf(n_exp) * arrh);
    let a_eff = a_const * arrh;
    let dur_h = 1000.0_f64;
    let dur_s = dur_h * 3600.0;

    // 1. Constant-Load Uniaxial 3D HEX8 Norton Creep
    let mut prob_load = CreepProblem::new(
        mat.clone(),
        CreepConfig {
            duration_hours: dur_h,
            temp_c,
            num_steps: 20,
            max_strain_pct: 1.0,
            a_override: Some(a_const),
            n_override: Some(n_exp),
            q_j_mol_override: Some(q_j_mol),
            ..CreepConfig::default()
        },
    );
    // Roller symmetry constraints so lateral Poisson & creep contraction (-0.5*eps_c) are free!
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            prob_load.constraints.push(NodeConstraint::roller_x(ni));
        }
        if p.y.abs() < 1e-9 {
            prob_load.constraints.push(NodeConstraint::roller_y(ni));
        }
        if p.z.abs() < 1e-9 {
            prob_load.constraints.push(NodeConstraint::roller_z(ni));
        }
    }
    let right_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6 && f.normal.x > 0.5);
    prob_load.loads.push(StructuralLoad::SurfaceTraction {
        face_indices: right_faces,
        traction: Vec3::new(sigma0, 0.0, 0.0),
    });

    let res_load = solve_creep(&mesh, &prob_load).unwrap();
    let exact_eps_c = a_eff * sigma0.powf(n_exp) * dur_s;
    let err_eps_c = (res_load.max_eq_creep_strain - exact_eps_c).abs() / exact_eps_c;
    let exact_ux_tip = l * (sigma0 / e_mod + exact_eps_c);
    let max_ux = res_load
        .static_result
        .displacements
        .iter()
        .map(|d| d.x)
        .fold(0.0_f64, f64::max);
    let err_ux = (max_ux - exact_ux_tip).abs() / exact_ux_tip;
    println!(
        "[Norton Constant-Load Creep] eps_c={:.6}% (exact {:.6}%, err={:.5}%) | u_x={:.6}mm (exact {:.6}mm, err={:.5}%)",
        res_load.max_eq_creep_strain * 100.0,
        exact_eps_c * 100.0,
        err_eps_c * 100.0,
        max_ux * 1e3,
        exact_ux_tip * 1e3,
        err_ux * 100.0
    );
    assert!(
        err_eps_c < 1e-4,
        "Constant-load Norton creep strain error {:.5}% >= 0.01%",
        err_eps_c * 100.0
    );
    assert!(
        err_ux < 1e-4,
        "Constant-load total axial elongation error {:.5}% >= 0.01%",
        err_ux * 100.0
    );

    // 2. Constant-Displacement Uniaxial 3D HEX8 Stress Relaxation (using non-zero disp()!)
    //    Choose higher initial stress sigma_0 = 500 MPa so relaxation drops significantly (~68% drop!)
    let sigma0_rel = 500.0e6_f64;
    let u_bar = (sigma0_rel / e_mod) * l;
    let mut prob_rel = CreepProblem::new(
        mat.clone(),
        CreepConfig {
            duration_hours: dur_h,
            temp_c,
            num_steps: 20,
            max_strain_pct: 1.0,
            a_override: Some(a_const),
            n_override: Some(n_exp),
            q_j_mol_override: Some(q_j_mol),
            ..CreepConfig::default()
        },
    );
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            prob_rel.constraints.push(NodeConstraint::roller_x(ni));
        }
        if (p.x - l).abs() < 1e-9 {
            prob_rel.constraints.push(NodeConstraint::prescribed(
                ni,
                [true, false, false],
                [u_bar, 0.0, 0.0],
            ));
        }
        if p.y.abs() < 1e-9 {
            prob_rel.constraints.push(NodeConstraint::roller_y(ni));
        }
        if p.z.abs() < 1e-9 {
            prob_rel.constraints.push(NodeConstraint::roller_z(ni));
        }
    }

    let res_rel = solve_creep(&mesh, &prob_rel).unwrap();
    let exact_sigma_rel = |t_h: f64| -> f64 {
        let t_s = t_h * 3600.0;
        let term = sigma0_rel.powf(1.0 - n_exp) + (n_exp - 1.0) * e_mod * a_eff * t_s;
        term.powf(1.0 / (1.0 - n_exp))
    };

    let mut max_rel_err = 0.0_f64;
    for &idx in &[5usize, 10, 15, 20] {
        let rec = &res_rel.time_history[idx];
        let s_exact = exact_sigma_rel(rec.time_hours);
        let rel_err = (rec.max_von_mises_pa - s_exact).abs() / s_exact;
        max_rel_err = max_rel_err.max(rel_err);
        println!(
            "[Norton Stress Relaxation t={:.0}h] VM={:.3} MPa (exact {:.3} MPa, err={:.4}%)",
            rec.time_hours,
            rec.max_von_mises_pa * 1e-6,
            s_exact * 1e-6,
            rel_err * 100.0
        );
    }
    assert!(
        res_rel.stress_relaxation_pct > 50.0,
        "Expected substantial stress relaxation (>50%), got {:.2}%",
        res_rel.stress_relaxation_pct
    );
    assert!(
        max_rel_err < 0.005,
        "Constant-displacement stress relaxation max error {:.4}% >= 0.5%",
        max_rel_err * 100.0
    );

    // 3. End-to-End `.vgt` DSL `creep(...)` + `wasm_api` + Zero-CDN HTML5 + MCP `voigt_eval`
    //    High-stress & high-temp case triggers both `CREEP_STRAIN_EXCEEDED` and `CREEP_RUPTURE_RISK`!
    let dsl_creep = r#"model "turbine_bolt_creep" {
  geometry: box(160mm, 30mm, 30mm)
  mesh: hex8(size=15mm)
  material: Inconel_718
  fix(face="left")
  load(face="right", force=[180000N, 0, 0])
  creep(duration_h=5000, temp=760, steps=16, max_strain_pct=0.5)
}"#;
    let exec = execute_spec(parse_dsl(dsl_creep).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::Creep(cr) => {
            assert!((cr.duration_hours - 5000.0).abs() < 1e-6);
            assert!((cr.service_temp_c - 760.0).abs() < 1e-6);
            assert_eq!(cr.time_history.len(), 17);
            assert!(cr.larson_miller_param > 15_000.0);
            assert!(cr.rupture_time_hours > 0.0);
        }
        _ => panic!("Expected SimulationOutcome::Creep"),
    }

    let s_json = solve_dsl_json(dsl_creep);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"norton_creep\""));
    assert!(s_json.contains("\"creep_audit\"") && s_json.contains("\"rupture_time_hours\""));

    let e_json = eval_dsl_json(dsl_creep);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"creep_audit\""));
    assert!(
        e_json.contains("CREEP_STRAIN_EXCEEDED") || e_json.contains("CREEP_RUPTURE_RISK"),
        "Expected creep warning/critical audit recommendation in severe 760C case: {e_json}"
    );

    let html = export_html_viewer(dsl_creep).unwrap();
    assert!(html.contains("Norton Creep") && html.contains("Stress Relaxation"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_creep
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":120,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("creep_audit") && resp.contains("larson_miller_param"));
}

/// Golden Benchmark 33 (v3.6.13): Three-Field Coupled 3D Electro-Thermal-Mechanical
/// Joule Heating (Busbar Resistance/Current/Power + Kohlrausch Peak Temperature + Clamped Thermal Stress).
///
/// Exact analytical references:
/// 1. 3D Copper C110 busbar (L=200mm, W=20mm, H=10mm, sigma_e=5.8e7 S/m, k=388 W/(m*K), dV=0.05 V):
///    - R_exact = L / (sigma_e * A), I_exact = dV / R_exact, P_exact = dV^2 / R_exact, J_exact = I / A.
///    - Verified to < 0.001% (exact 0.00000%)!
/// 2. Kohlrausch Theorem (ends fixed at T_0 = 25 C, adiabatic lateral walls):
///    - dT_max = sigma_e * dV^2 / (8 * k) (independent of cross-section geometry!), verified to < 0.05%!
/// 3. Three-Field Electro-Thermal-Mechanical Coupling (axially clamped ends u_x(0)=u_x(L)=0, free laterally):
///    - Parabolic mean temperature rise avg(dT) = (2/3) * dT_max -> sigma_xx = -E * alpha * (2/3) * dT_max.
///    - Verified to < 0.5% AND end-to-end `.vgt` DSL (`voltage()`, `current()`, `solve: joule_heating`)
///      + `wasm_api` + zero-CDN HTML5 + MCP `voigt_eval` + `JOULE_OVERHEAT` audit!
#[test]
fn golden_electro_thermal_joule_heating() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::thermal::{
        ElectricalBC, ElectroThermalProblem, ThermalBC, solve_electro_thermal,
    };
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let cu = lookup_material("Copper_C110").unwrap();
    let sigma_e = cu.electrical_conductivity;
    let k_th = cu.thermal_conductivity;
    let (l, w, h) = (0.20_f64, 0.02_f64, 0.01_f64);
    let area = w * h;
    let dv = 0.05_f64; // 50 mV across copper busbar
    let t0 = 25.0_f64;

    // Even nx=16 puts a mesh node exactly at mid-span x = L/2 for exact Kohlrausch peak readout!
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, w, h), 16, 2, 2);
    let left_nodes = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    let right_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);

    let mut st_prob = StaticProblem::new(cu.clone());
    // Clamp axial x at both ends (left & right), roller y=0 and z=0 so lateral Poisson/thermal expansion is free!
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 || (p.x - l).abs() < 1e-9 {
            st_prob.constraints.push(NodeConstraint::roller_x(ni));
        }
        if p.y.abs() < 1e-9 {
            st_prob.constraints.push(NodeConstraint::roller_y(ni));
        }
        if p.z.abs() < 1e-9 {
            st_prob.constraints.push(NodeConstraint::roller_z(ni));
        }
    }

    let mut prob = ElectroThermalProblem::new(cu.clone());
    prob.electrical_bcs.push(ElectricalBC::FixedVoltage {
        nodes: left_nodes.clone(),
        volts: 0.0,
    });
    prob.electrical_bcs.push(ElectricalBC::FixedVoltage {
        nodes: right_nodes.clone(),
        volts: dv,
    });
    prob.thermal_bcs.push(ThermalBC::FixedTemp {
        nodes: left_nodes.clone(),
        temp_c: t0,
    });
    prob.thermal_bcs.push(ThermalBC::FixedTemp {
        nodes: right_nodes.clone(),
        temp_c: t0,
    });
    prob.structural_problem = Some(st_prob);
    prob.ref_temp_c = t0;

    let res = solve_electro_thermal(&mesh, &prob).unwrap();

    // 1. Electrical Conduction Exact Checks
    let r_exact = l / (sigma_e * area);
    let i_exact = dv / r_exact;
    let p_exact = dv * dv / r_exact;
    let j_exact_a_mm2 = (i_exact / area) * 1e-6;

    let err_r = (res.resistance_ohm - r_exact).abs() / r_exact;
    let err_i = (res.total_current_a - i_exact).abs() / i_exact;
    let err_p = (res.joule_power_w - p_exact).abs() / p_exact;
    let err_j = (res.max_current_density_a_mm2 - j_exact_a_mm2).abs() / j_exact_a_mm2;

    // 2. Kohlrausch Peak Temperature Rise Exact Check
    let dt_kohlrausch = sigma_e * dv * dv / (8.0 * k_th);
    let dt_fem = res.thermal_result.max_temp_c - t0;
    let err_dt = (dt_fem - dt_kohlrausch).abs() / dt_kohlrausch;

    // 3. Three-Field Axially Clamped Parabolic Thermal Stress Check:
    //    sigma_xx = -E * alpha * (2/3) * dT_max (uniform compressive stress -> VM = |sigma_xx|)
    let st = res.static_result.as_ref().unwrap();
    let avg_sig_xx: f64 = st
        .element_stresses
        .iter()
        .map(|s| s.voigt[0])
        .sum::<f64>()
        / st.element_stresses.len() as f64;
    let sig_xx_exact = -cu.youngs_modulus * cu.thermal_expansion * (2.0 / 3.0) * dt_kohlrausch;
    let err_sig = (avg_sig_xx - sig_xx_exact).abs() / sig_xx_exact.abs();

    println!(
        "[Joule Busbar Elec] R={:.6e} Ohm (exact {:.6e}, err={:.5}%) | I={:.2} A (err={:.5}%) | P={:.3} W (err={:.5}%) | J={:.3} A/mm2 (err={:.5}%)",
        res.resistance_ohm,
        r_exact,
        err_r * 100.0,
        res.total_current_a,
        err_i * 100.0,
        res.joule_power_w,
        err_p * 100.0,
        res.max_current_density_a_mm2,
        err_j * 100.0
    );
    println!(
        "[Kohlrausch Thermal] dT_max={:.6} C (exact {:.6} C, err={:.5}%) | T_max={:.4} C",
        dt_fem,
        dt_kohlrausch,
        err_dt * 100.0,
        res.thermal_result.max_temp_c
    );
    println!(
        "[3-Field Thermal Stress] sigma_xx={:.3} MPa (exact {:.3} MPa, err={:.4}%)",
        avg_sig_xx * 1e-6,
        sig_xx_exact * 1e-6,
        err_sig * 100.0
    );

    assert!(err_r < 1e-5, "Resistance error {:.6}% >= 0.001%", err_r * 100.0);
    assert!(err_i < 1e-5, "Current error {:.6}% >= 0.001%", err_i * 100.0);
    assert!(err_p < 1e-5, "Joule power error {:.6}% >= 0.001%", err_p * 100.0);
    assert!(err_j < 1e-5, "Current density error {:.6}% >= 0.001%", err_j * 100.0);
    assert!(
        err_dt < 5e-4,
        "Kohlrausch peak temperature rise error {:.5}% >= 0.05%",
        err_dt * 100.0
    );
    assert!(
        err_sig < 5e-3,
        "3-field clamped thermal stress error {:.4}% >= 0.5%",
        err_sig * 100.0
    );

    // 4. Current-Injection (`current()`) Neumann BC check: inject I_exact at right, ground left!
    let mut prob_curr = ElectroThermalProblem::new(cu.clone());
    let right_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6 && f.normal.x > 0.5);
    prob_curr.electrical_bcs.push(ElectricalBC::FixedVoltage {
        nodes: left_nodes.clone(),
        volts: 0.0,
    });
    prob_curr.electrical_bcs.push(ElectricalBC::CurrentIn {
        face_indices: right_faces,
        amps: i_exact,
    });
    prob_curr.thermal_bcs.push(ThermalBC::FixedTemp {
        nodes: left_nodes,
        temp_c: t0,
    });
    prob_curr.thermal_bcs.push(ThermalBC::FixedTemp {
        nodes: right_nodes,
        temp_c: t0,
    });
    let res_curr = solve_electro_thermal(&mesh, &prob_curr).unwrap();
    let err_dv_curr = (res_curr.voltage_drop_v - dv).abs() / dv;
    assert!(
        err_dv_curr < 1e-5,
        "Current-injected voltage drop error {:.6}% >= 0.001%",
        err_dv_curr * 100.0
    );

    // 5. End-to-End `.vgt` DSL (high-current busbar triggering `JOULE_OVERHEAT`) + WASM API + HTML5 + MCP
    let dsl_et = r#"model "ev_copper_busbar_joule" {
  geometry: box(200mm, 20mm, 10mm)
  mesh: hex8(size=10mm)
  material: Copper_C110
  voltage(face="left", volts=0V)
  voltage(face="right", volts=110mV)
  temp(face="left", value=25C)
  temp(face="right", value=25C)
  fix(face="left")
  fix(face="right")
  solve: joule_heating(ref_temp=25C)
}"#;
    let exec = execute_spec(parse_dsl(dsl_et).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::ElectroThermal(et) => {
            assert!(et.thermal_result.max_temp_c > 200.0);
            assert!(et.static_result.is_some());
        }
        _ => panic!("Expected SimulationOutcome::ElectroThermal"),
    }

    let s_json = solve_dsl_json(dsl_et);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"electro_thermal_mechanical\""));
    assert!(s_json.contains("\"resistance_ohm\"") && s_json.contains("\"joule_power_w\""));

    let e_json = eval_dsl_json(dsl_et);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"electro_thermal\""));
    assert!(e_json.contains("JOULE_OVERHEAT"));

    let html = export_html_viewer(dsl_et).unwrap();
    assert!(html.contains("Electro-Thermal-Mechanical Joule"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_et
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":130,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("electro_thermal") && resp.contains("JOULE_OVERHEAT"));
}

/// Golden Benchmark 34 (v3.6.14): 3D Large-Strain Compressible Neo-Hookean Hyperelasticity
/// (50% Uniaxial Stretch + 30% Uniaxial Compression + Quadratic NR Convergence + DSL/WASM/MCP).
///
/// Strain energy density: W(F) = (mu/2)*(I1 - 3 - 2*ln J) + (lambda/2)*(ln J)^2.
/// Under uniaxial stretch lambda_1 with traction-free lateral faces (sigma_22 = sigma_33 = 0):
/// - Lateral stretch lambda_2 solves exact nonlinear equation:
///   mu * (lambda_2^2 - 1) + lambda * ln(lambda_1 * lambda_2^2) = 0
/// - Volume ratio J = lambda_1 * lambda_2^2
/// - Exact Cauchy axial stress: sigma_11 = (1/J) * (mu * (lambda_1^2 - 1) + lambda * ln(J))
/// - Exact 1st Piola-Kirchhoff (nominal) stress: P_11 = sigma_11 * lambda_2^2
///
/// Verified to < 0.01% error on 3D HEX8 elastomer block for both 50% tension and 30% compression!
#[test]
fn golden_neo_hookean_large_strain_stretch() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::nonlinear::{
        ConstitutiveModel, NonlinearStaticConfig, NonlinearStaticProblem, solve_nonlinear_static,
    };
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let sil = lookup_material("Silicone_60A").unwrap();
    assert!(sil.is_hyperelastic_elastomer());
    let (lam, mu) = sil.lame_constants();
    let (l, w, h) = (0.10_f64, 0.04_f64, 0.04_f64);
    let area0 = w * h;
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, w, h), 3, 2, 2);

    // Exact Newton solver for traction-free lateral stretch lambda_2(lambda_1)
    let solve_exact_uniaxial = |lam1: f64| -> (f64, f64, f64, f64) {
        let mut x = lam1.powf(-0.45); // x = lam2^2 initial guess
        for _ in 0..40 {
            let j = lam1 * x;
            let f = mu * (x - 1.0) + lam * j.ln();
            let df = mu + lam / x;
            x -= f / df;
        }
        let lam2 = x.sqrt();
        let j = lam1 * x;
        let sigma11 = (mu * (lam1 * lam1 - 1.0) + lam * j.ln()) / j;
        let p11 = sigma11 * x;
        (lam2, j, sigma11, p11)
    };

    // 1. 50% Large-Strain Uniaxial Stretch (lambda_1 = 1.50) in a SINGLE load step to verify quadratic NR!
    let lam1_tens = 1.50_f64;
    let u_tens = (lam1_tens - 1.0) * l;
    let mut prob_t = NonlinearStaticProblem::new(
        sil.clone(),
        NonlinearStaticConfig {
            num_steps: 1,
            nr_tol: 1e-9,
            constitutive: ConstitutiveModel::NeoHookean {
                mu_override: None,
                lambda_override: None,
            },
            ..NonlinearStaticConfig::default()
        },
    );
    let mut right_nodes = Vec::new();
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            prob_t.constraints.push(NodeConstraint::roller_x(ni));
        }
        if (p.x - l).abs() < 1e-9 {
            prob_t.constraints.push(NodeConstraint::prescribed(
                ni,
                [true, false, false],
                [u_tens, 0.0, 0.0],
            ));
            right_nodes.push(ni);
        }
        if p.y.abs() < 1e-9 {
            prob_t.constraints.push(NodeConstraint::roller_y(ni));
        }
        if p.z.abs() < 1e-9 {
            prob_t.constraints.push(NodeConstraint::roller_z(ni));
        }
    }
    prob_t.reaction_groups.push(voigt::structural::ReactionGroup {
        name: "right".into(),
        nodes: right_nodes,
    });

    let res_t = solve_nonlinear_static(&mesh, &prob_t).unwrap();
    assert!(res_t.is_hyperelastic);
    let (lam2_ex, j_ex, sig11_ex, p11_ex) = solve_exact_uniaxial(lam1_tens);

    // Measure FEA lateral stretch from y = W face nodes
    let mut uy_top_sum = 0.0;
    let mut uy_cnt = 0usize;
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if (p.y - w).abs() < 1e-9 {
            uy_top_sum += res_t.static_result.displacements[ni].y;
            uy_cnt += 1;
        }
    }
    let lam2_fem = 1.0 + (uy_top_sum / uy_cnt as f64) / w;
    let sig11_fem = res_t
        .static_result
        .element_stresses
        .iter()
        .map(|s| s.voigt[0])
        .sum::<f64>()
        / res_t.static_result.element_stresses.len() as f64;
    let rx_right = res_t.static_result.anchor_reactions[0].force_n.x;
    let p11_fem = rx_right / area0;

    let err_lam2 = (lam2_fem - lam2_ex).abs() / lam2_ex;
    let err_j = (res_t.min_det_f - j_ex).abs() / j_ex;
    let err_sig = (sig11_fem - sig11_ex).abs() / sig11_ex;
    let err_p11 = (p11_fem - p11_ex).abs() / p11_ex;

    println!(
        "[Neo-Hookean +50% Stretch] lam2={lam2_fem:.6} (ex {lam2_ex:.6}, err={:.5}%) | J={:.6} (ex {j_ex:.6}, err={:.5}%) | sig11={:.4} MPa (ex {:.4}, err={:.5}%) | P11={:.4} MPa (ex {:.4}, err={:.5}%) | NR iters={}",
        err_lam2 * 100.0,
        res_t.min_det_f,
        err_j * 100.0,
        sig11_fem * 1e-6,
        sig11_ex * 1e-6,
        err_sig * 100.0,
        p11_fem * 1e-6,
        p11_ex * 1e-6,
        err_p11 * 100.0,
        res_t.total_nr_iterations
    );

    assert!(err_lam2 < 1e-4, "Lateral stretch error {:.5}% >= 0.01%", err_lam2 * 100.0);
    assert!(err_j < 1e-4, "Jacobian J error {:.5}% >= 0.01%", err_j * 100.0);
    assert!(err_sig < 1e-4, "Cauchy sigma_11 error {:.5}% >= 0.01%", err_sig * 100.0);
    assert!(err_p11 < 1e-4, "1st PK P_11 error {:.5}% >= 0.01%", err_p11 * 100.0);
    assert!(
        (res_t.max_principal_stretch - lam1_tens).abs() < 1e-5,
        "max_principal_stretch mismatch: {}",
        res_t.max_principal_stretch
    );
    assert!(
        res_t.total_nr_iterations <= 8,
        "Expected rapid quadratic NR convergence (<= 8 iters), got {}",
        res_t.total_nr_iterations
    );

    // 2. 30% Large-Strain Compression (lambda_1 = 0.70) — verify positive J & exact compressive Cauchy stress!
    let lam1_comp = 0.70_f64;
    let u_comp = (lam1_comp - 1.0) * l;
    let mut prob_c = NonlinearStaticProblem::new(
        sil.clone(),
        NonlinearStaticConfig {
            num_steps: 4,
            nr_tol: 1e-8,
            constitutive: ConstitutiveModel::NeoHookean {
                mu_override: None,
                lambda_override: None,
            },
            ..NonlinearStaticConfig::default()
        },
    );
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p.x.abs() < 1e-9 {
            prob_c.constraints.push(NodeConstraint::roller_x(ni));
        }
        if (p.x - l).abs() < 1e-9 {
            prob_c.constraints.push(NodeConstraint::prescribed(
                ni,
                [true, false, false],
                [u_comp, 0.0, 0.0],
            ));
        }
        if p.y.abs() < 1e-9 {
            prob_c.constraints.push(NodeConstraint::roller_y(ni));
        }
        if p.z.abs() < 1e-9 {
            prob_c.constraints.push(NodeConstraint::roller_z(ni));
        }
    }
    let res_c = solve_nonlinear_static(&mesh, &prob_c).unwrap();
    let (_, j_ex_c, sig11_ex_c, _) = solve_exact_uniaxial(lam1_comp);
    let sig11_fem_c = res_c
        .static_result
        .element_stresses
        .iter()
        .map(|s| s.voigt[0])
        .sum::<f64>()
        / res_c.static_result.element_stresses.len() as f64;
    let err_sig_c = (sig11_fem_c - sig11_ex_c).abs() / sig11_ex_c.abs();
    let err_j_c = (res_c.min_det_f - j_ex_c).abs() / j_ex_c;
    println!(
        "[Neo-Hookean -30% Comp] J={:.6} (ex {j_ex_c:.6}, err={:.5}%) | sig11={:.4} MPa (ex {:.4}, err={:.5}%)",
        res_c.min_det_f,
        err_j_c * 100.0,
        sig11_fem_c * 1e-6,
        sig11_ex_c * 1e-6,
        err_sig_c * 100.0
    );
    assert!(res_c.min_det_f > 0.5 && err_j_c < 1e-4);
    assert!(err_sig_c < 1e-4);

    // 3. End-to-End `.vgt` DSL (`Silicone_60A` + `solve: hyperelastic`) + WASM API + HTML5 + MCP!
    let dsl_hy = r#"model "silicone_isolator_stretch" {
  geometry: box(100mm, 40mm, 40mm)
  mesh: hex8(size=20mm)
  material: Silicone_60A
  fix(face="left")
  disp(face="right", value=[40mm, free, free])
  solve: hyperelastic(steps=5)
}"#;
    let exec = execute_spec(parse_dsl(dsl_hy).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::NonlinearStatic(nl) => {
            assert!(nl.is_hyperelastic);
            assert!(nl.max_principal_stretch > 1.35);
            assert!(nl.min_det_f > 0.8);
        }
        _ => panic!("Expected SimulationOutcome::NonlinearStatic (hyperelastic)"),
    }

    let s_json = solve_dsl_json(dsl_hy);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"neo_hookean_hyperelastic\""));
    assert!(s_json.contains("\"hyperelastic\"") && s_json.contains("\"max_stretch\""));
    assert!(s_json.contains("\"min_jacobian\"") && s_json.contains("\"max_cauchy_vm_mpa\""));

    let e_json = eval_dsl_json(dsl_hy);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"hyperelastic\""));

    let html = export_html_viewer(dsl_hy).unwrap();
    assert!(html.contains("Neo-Hookean Hyperelastic") && html.contains("Stretch / J_min"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_hy
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":140,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("neo_hookean_hyperelastic") && resp.contains("max_stretch"));
}

/// Golden Benchmark 35 (v3.6.15): 3D Acoustic Helmholtz Cavity Eigenmodes
/// (Closed Rigid-Wall Rectangular Cavity + Open-End Quarter-Wave Acoustic Duct + DSL/WASM/MCP).
///
/// Exact analytical Helmholtz resonance frequencies:
/// 1. Closed rigid-wall 3D rectangular cavity (Lx=1.0m, Ly=0.7m, Lz=0.5m, air c=343.0 m/s):
///    f_{l,m,n} = (c / 2) * sqrt((l/Lx)^2 + (m/Ly)^2 + (n/Lz)^2)
///    - (1,0,0) = 171.500 Hz
///    - (0,1,0) = 245.000 Hz
///    - (1,1,0) = 299.061 Hz
///    - (0,0,1) = 343.000 Hz
///    - (2,0,0) = 343.000 Hz (degenerate with (0,0,1)!)
///      Verified to < 0.5% error while shift-invert skips the f_0 = 0 Hz constant-pressure mode!
/// 2. Quarter-wave acoustic duct (closed rigid at x=0, pressure_release p=0 at x=L=1.0m, air c=343 m/s):
///    - f_1 = c / (4*L) = 85.750 Hz, f_2 = 3*c / (4*L) = 257.250 Hz, verified to < 0.5% error!
/// 3. End-to-end `.vgt` DSL (`pressure_release()`, `solve: acoustic(...)`) + `wasm_api` + zero-CDN HTML5 + MCP!
#[test]
fn golden_3d_acoustic_helmholtz_cavity_modes() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::modal::{AcousticProblem, solve_acoustic_modes};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let c_air = 343.0_f64;

    // 1. Closed rigid-wall 3D rectangular cavity (1.0 x 0.7 x 0.5 m) on structured HEX8 (14 x 12 x 10)
    let (lx, ly, lz) = (1.0_f64, 0.7_f64, 0.5_f64);
    let cavity = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(lx, ly, lz), 14, 12, 10);
    let prob_closed = AcousticProblem::new(5, c_air);
    let res_closed = solve_acoustic_modes(&cavity, &prob_closed).unwrap();
    assert!(res_closed.is_closed_cavity);
    assert_eq!(res_closed.modes.len(), 5);

    let f_exact = |l: usize, m: usize, n: usize| -> f64 {
        0.5 * c_air
            * (((l as f64 / lx).powi(2)) + ((m as f64 / ly).powi(2)) + ((n as f64 / lz).powi(2)))
                .sqrt()
    };
    let expected_closed = [
        ("(1,0,0)", f_exact(1, 0, 0)),
        ("(0,1,0)", f_exact(0, 1, 0)),
        ("(1,1,0)", f_exact(1, 1, 0)),
        ("(0,0,1)", f_exact(0, 0, 1)),
    ];
    for (i, &(label, f_ex)) in expected_closed.iter().enumerate() {
        let f_fem = res_closed.modes[i].frequency_hz;
        let err = (f_fem - f_ex).abs() / f_ex;
        println!(
            "[Acoustic Closed Cavity {label}] f_fem={f_fem:.3} Hz (exact {f_ex:.3} Hz, err={:.3}%) | axis={}",
            err * 100.0,
            res_closed.modes[i].dominant_axis
        );
        assert!(
            err < 0.005,
            "Closed cavity mode {label} error {:.3}% >= 0.5%",
            err * 100.0
        );
    }

    // 2. Open-End Quarter-Wave Duct (L=1.0m, rigid at x=0, pressure_release p=0 at x=L)
    let duct_l = 1.0_f64;
    let duct = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(duct_l, 0.08, 0.08), 24, 2, 2);
    let open_nodes = duct.select_nodes(|_, p| (p.x - duct_l).abs() < 1e-9);
    let mut prob_duct = AcousticProblem::new(3, c_air);
    prob_duct.pressure_release_nodes = open_nodes;
    let res_duct = solve_acoustic_modes(&duct, &prob_duct).unwrap();
    assert!(!res_duct.is_closed_cavity);

    let f1_ex = c_air / (4.0 * duct_l);
    let f2_ex = 3.0 * c_air / (4.0 * duct_l);
    let err_f1 = (res_duct.modes[0].frequency_hz - f1_ex).abs() / f1_ex;
    let err_f2 = (res_duct.modes[1].frequency_hz - f2_ex).abs() / f2_ex;
    println!(
        "[Acoustic Quarter-Wave Duct] f1={:.3} Hz (ex {f1_ex:.3}, err={:.3}%) | f2={:.3} Hz (ex {f2_ex:.3}, err={:.3}%)",
        res_duct.modes[0].frequency_hz,
        err_f1 * 100.0,
        res_duct.modes[1].frequency_hz,
        err_f2 * 100.0
    );
    assert!(err_f1 < 0.005, "Quarter-wave f1 error {:.3}% >= 0.5%", err_f1 * 100.0);
    assert!(err_f2 < 0.005, "Quarter-wave f2 error {:.3}% >= 0.5%", err_f2 * 100.0);

    // 3. End-to-End `.vgt` DSL (`pressure_release` + `solve: acoustic(...)`) + WASM API + HTML5 + MCP!
    let dsl_ac = r#"model "exhaust_resonator_cavity" {
  geometry: box(1000mm, 120mm, 120mm)
  mesh: hex8(size=60mm)
  pressure_release(face="right")
  solve: acoustic(modes=4, medium=air)
}"#;
    let exec = execute_spec(parse_dsl(dsl_ac).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::Acoustic(ac) => {
            assert_eq!(ac.modes.len(), 4);
            assert!(!ac.is_closed_cavity);
            assert!((ac.modes[0].frequency_hz - f1_ex).abs() / f1_ex < 0.01);
        }
        _ => panic!("Expected SimulationOutcome::Acoustic"),
    }

    let s_json = solve_dsl_json(dsl_ac);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"acoustic_helmholtz\""));
    assert!(s_json.contains("\"freq_hz\"") && s_json.contains("\"wavelength_m\""));

    let e_json = eval_dsl_json(dsl_ac);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"acoustic\""));

    let html = export_html_viewer(dsl_ac).unwrap();
    assert!(html.contains("Acoustic Helmholtz Mode 1"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_ac
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":150,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("acoustic_helmholtz") && resp.contains("wavelength_m"));
}

/// Golden Benchmark 36 (v3.6.16): 6-DOF Superelement Port Compliance & Stiffness Matrix
/// (`C_6x6`, `K_6x6 = C^-1`, Maxwell-Betti Reciprocity, Timoshenko Cantilever + DSL/WASM/MCP).
///
/// Exact Timoshenko cantilever analytical port compliances (L=0.40m, W=0.04m, H=0.03m, Al6061_T6):
/// - Axial stiffness: K_xx = E * A / L (< 0.5% error)
/// - Transverse bending compliance: C_zz = L^3 / (3 * E * I_y) + L / (kappa * G * A) (< 1.5% error)
/// - Tip moment rotation compliance: C_{ry, My} = L / (E * I_y) (< 1.5% error)
/// - Bending-shear coupling: |C_{z, My}| = |C_{ry, Fz}| = L^2 / (2 * E * I_y) (< 1.5% error)
/// - Maxwell-Betti symmetry ||C - C^T||_F / ||C||_F < 1e-8 and ||K * C - I_6||_F < 1e-10!
#[test]
fn golden_6dof_superelement_compliance_matrix() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::structural::{PortStiffnessProblem, solve_port_stiffness};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let mat = lookup_material("Al6061_T6").unwrap();
    let e = mat.youngs_modulus;
    let nu = mat.poissons_ratio;
    let g = e / (2.0 * (1.0 + nu));
    let (l, w, h) = (0.72_f64, 0.03_f64, 0.03_f64);
    let area = w * h;
    let iy = w * h.powi(3) / 12.0; // bending in X-Z plane (about Y axis)
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu); // Cowper shear correction factor (~0.850)

    let k_xx_ex = e * area / l;
    let c_zz_ex = l.powi(3) / (3.0 * e * iy) + l / (kappa * g * area);
    let c_ry_ex = l / (e * iy);
    let c_z_my_ex = l * l / (2.0 * e * iy);

    for (label, mesh) in [
        (
            "HEX8",
            VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, w, h), 24, 2, 2),
        ),
        (
            "TET10",
            VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(l, w, h), 18, 2, 2),
        ),
    ] {
        let fixed = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
        let right_faces = mesh.select_faces(|f| (f.centroid.x - l).abs() < 1e-6 && f.normal.x > 0.5);
        let mut prob = PortStiffnessProblem::new(mat.clone(), "right", right_faces);
        prob.fix_nodes(&fixed);
        let res = solve_port_stiffness(&mesh, &prob).unwrap();

        let c = &res.compliance_6x6;
        let k_xx_fem = 1.0 / c[0][0];
        let c_zz_fem = c[2][2];
        let c_ry_fem = c[4][4];
        let c_z_my_fem = c[2][4].abs();
        let c_ry_fz_fem = c[4][2].abs();

        let err_kxx = (k_xx_fem - k_xx_ex).abs() / k_xx_ex;
        let err_czz = (c_zz_fem - c_zz_ex).abs() / c_zz_ex;
        let err_cry = (c_ry_fem - c_ry_ex).abs() / c_ry_ex;
        let err_coup = (c_z_my_fem - c_z_my_ex).abs() / c_z_my_ex;

        println!(
            "[6-DOF Port {label}] K_xx={:.3e} N/m (ex {:.3e}, err={:.3}%) | C_zz={:.4e} (ex {:.4e}, err={:.3}%) | C_ry={:.4e} (ex {:.4e}, err={:.3}%) | |C_zMy|={:.4e} (ex {:.4e}, err={:.3}%) | recip={:.2e} | inv={:.2e}",
            k_xx_fem,
            k_xx_ex,
            err_kxx * 100.0,
            c_zz_fem,
            c_zz_ex,
            err_czz * 100.0,
            c_ry_fem,
            c_ry_ex,
            err_cry * 100.0,
            c_z_my_fem,
            c_z_my_ex,
            err_coup * 100.0,
            res.reciprocity_rel_err,
            res.inversion_residual
        );

        assert!(err_kxx < 0.005, "{label} K_xx err {:.3}% >= 0.5%", err_kxx * 100.0);
        assert!(err_czz < 0.015, "{label} C_zz err {:.3}% >= 1.5%", err_czz * 100.0);
        assert!(err_cry < 0.015, "{label} C_ry err {:.3}% >= 1.5%", err_cry * 100.0);
        assert!(err_coup < 0.015, "{label} C_zMy err {:.3}% >= 1.5%", err_coup * 100.0);
        assert!((c_z_my_fem - c_ry_fz_fem).abs() / c_z_my_ex < 1e-12);
        assert!(
            res.reciprocity_rel_err < 1e-8,
            "{label} Maxwell-Betti reciprocity {:.2e} >= 1e-8",
            res.reciprocity_rel_err
        );
        assert!(
            res.inversion_residual < 1e-10,
            "{label} K*C - I residual {:.2e} >= 1e-10",
            res.inversion_residual
        );
    }

    // End-to-End `.vgt` DSL (`solve: stiffness(face="right")`) + WASM API + Zero-CDN HTML5 + MCP!
    let dsl_ps = r#"model "robot_wrist_superelement" {
  geometry: box(400mm, 40mm, 30mm)
  mesh: hex8(size=20mm)
  material: Al6061_T6
  fix(face="left")
  solve: stiffness(face="right")
}"#;
    let exec = execute_spec(parse_dsl(dsl_ps).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::PortStiffness(ps) => {
            assert_eq!(ps.port_name, "right");
            assert!(ps.reciprocity_rel_err < 1e-8);
            assert!(ps.direct_stiffness_n_per_mm[0] > ps.direct_stiffness_n_per_mm[2]);
        }
        _ => panic!("Expected SimulationOutcome::PortStiffness"),
    }

    let s_json = solve_dsl_json(dsl_ps);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"port_stiffness_6dof\""));
    assert!(s_json.contains("\"compliance_6x6\"") && s_json.contains("\"stiffness_6x6\""));
    assert!(s_json.contains("\"direct_stiffness_n_per_mm\"") && s_json.contains("\"reciprocity_error\""));

    let e_json = eval_dsl_json(dsl_ps);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"port_stiffness\""));

    let html = export_html_viewer(dsl_ps).unwrap();
    assert!(html.contains("6-DOF Superelement Port") && html.contains("K_direct"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_ps
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":160,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("port_stiffness") && resp.contains("rotational_stiffness_nm_per_deg"));
}

/// Golden Benchmark 37 (v3.6.17): 3D Darcy Porous Media Seepage, Heterogeneous Layered
/// Permeability (Harmonic Mean), Neumann Flow-Rate BC & Terzaghi Piping Safety Audit.
///
/// Exact analytical benchmarks:
/// 1. Uniform 3D porous core (L=0.50m, W=0.10m, H=0.10m, kappa=1e-11 m^2, mu=1e-3 Pa*s, dP=50 kPa):
///    - Q_exact = kappa * A * dP / (mu * L)
///    - v_exact = kappa * dP / (mu * L)
///    - k_eff   = kappa (verified to 0.00000% error!)
/// 2. Two-layer series heterogeneous filter (left half kappa_1 = 1e-11, right half kappa_2 = 4*kappa_1):
///    - k_eff_exact = 2 * kappa_1 * kappa_2 / (kappa_1 + kappa_2) = 1.6 * kappa_1 (harmonic mean!)
///    - Interface pressure at x = L/2: p_mid = (kappa_1 * p_1 + kappa_2 * p_2) / (kappa_1 + kappa_2) (0.00000% error!)
/// 3. Flow-rate Neumann BC (`flow_rate()`) + Terzaghi `PIPING_RISK` trigger + `.vgt` DSL / WASM / HTML5 / MCP!
#[test]
fn golden_3d_darcy_seepage_and_heterogeneous_layers() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::thermal::{DarcyBC, DarcyProblem, solve_darcy_seepage};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let (l, w, h) = (0.50_f64, 0.10_f64, 0.10_f64);
    let area = w * h;
    let k1 = 1.0e-11_f64;
    let mu = 1.0e-3_f64;
    let p_in = 50.0e3_f64; // 50 kPa
    let p_out = 0.0_f64;
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, w, h), 10, 2, 2);
    let left_nodes = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    let right_nodes = mesh.select_nodes(|_, p| (p.x - l).abs() < 1e-9);

    // 1. Uniform 3D Porous Core Darcy Law Exactness
    let mut prob_u = DarcyProblem::new(k1, mu);
    prob_u.bcs.push(DarcyBC::FixedPressure {
        nodes: left_nodes.clone(),
        pressure_pa: p_in,
    });
    prob_u.bcs.push(DarcyBC::FixedPressure {
        nodes: right_nodes.clone(),
        pressure_pa: p_out,
    });
    let res_u = solve_darcy_seepage(&mesh, &prob_u).unwrap();
    let q_exact = k1 * area * (p_in - p_out) / (mu * l);
    let v_exact = k1 * (p_in - p_out) / (mu * l);
    let err_q = (res_u.total_flow_m3_s - q_exact).abs() / q_exact;
    let err_v = (res_u.max_darcy_velocity_m_s - v_exact).abs() / v_exact;
    let err_k = (res_u.effective_permeability_m2 - k1).abs() / k1;
    println!(
        "[Darcy Uniform Core] Q={:.6e} m3/s (ex {:.6e}, err={:.5}%) | v={:.6e} m/s (err={:.5}%) | k_eff={:.6e} (err={:.5}%)",
        res_u.total_flow_m3_s,
        q_exact,
        err_q * 100.0,
        res_u.max_darcy_velocity_m_s,
        err_v * 100.0,
        res_u.effective_permeability_m2,
        err_k * 100.0
    );
    assert!(err_q < 1e-6, "Darcy Q error {:.6}%", err_q * 100.0);
    assert!(err_v < 1e-6, "Darcy v error {:.6}%", err_v * 100.0);
    assert!(err_k < 1e-6, "Darcy k_eff error {:.6}%", err_k * 100.0);

    // 2. Two-Layer Series Heterogeneous Filter (left half k1, right half k2 = 4*k1)
    let k2 = 4.0 * k1;
    let mut elem_k = vec![k1; mesh.num_elements()];
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let cx: f64 = elem.nodes().iter().map(|&ni| mesh.nodes[ni].x).sum::<f64>()
            / elem.nodes().len() as f64;
        if cx > 0.5 * l {
            elem_k[ei] = k2;
        }
    }
    let mut prob_het = prob_u.clone();
    prob_het.element_permeability_m2 = Some(elem_k);
    let res_het = solve_darcy_seepage(&mesh, &prob_het).unwrap();

    let k_harm = 2.0 * k1 * k2 / (k1 + k2);
    let p_mid_exact = (k1 * p_in + k2 * p_out) / (k1 + k2);
    let mid_nodes = mesh.select_nodes(|_, p| (p.x - 0.5 * l).abs() < 1e-9);
    let p_mid_fem = mid_nodes
        .iter()
        .map(|&ni| res_het.pressures_pa[ni])
        .sum::<f64>()
        / mid_nodes.len() as f64;
    let err_kh = (res_het.effective_permeability_m2 - k_harm).abs() / k_harm;
    let err_pm = (p_mid_fem - p_mid_exact).abs() / p_mid_exact;
    println!(
        "[Darcy 2-Layer Series] k_eff={:.6e} (harmonic {:.6e}, err={:.5}%) | p_mid={:.3} Pa (ex {:.3} Pa, err={:.5}%)",
        res_het.effective_permeability_m2,
        k_harm,
        err_kh * 100.0,
        p_mid_fem,
        p_mid_exact,
        err_pm * 100.0
    );
    assert!(err_kh < 1e-6, "Harmonic k_eff error {:.6}%", err_kh * 100.0);
    assert!(err_pm < 1e-6, "Interface pressure error {:.6}%", err_pm * 100.0);

    // 3. Flow-Rate Neumann BC (`FlowRateIn`): inject q_exact at x=0, fix p=0 at x=L -> recovers exact dP = p_in!
    let left_faces = mesh.select_faces(|f| f.centroid.x.abs() < 1e-6 && f.normal.x < -0.5);
    let mut prob_q = DarcyProblem::new(k1, mu);
    prob_q.bcs.push(DarcyBC::FlowRateIn {
        face_indices: left_faces,
        flow_m3_s: q_exact,
    });
    prob_q.bcs.push(DarcyBC::FixedPressure {
        nodes: right_nodes,
        pressure_pa: 0.0,
    });
    let res_q = solve_darcy_seepage(&mesh, &prob_q).unwrap();
    let err_dp_q = (res_q.pressure_drop_pa - p_in).abs() / p_in;
    assert!(err_dp_q < 1e-6, "FlowRateIn dP error {:.6}%", err_dp_q * 100.0);

    // 4. End-to-End `.vgt` DSL (`fluid_pressure`, `permeability_region`, `solve: darcy`) + Terzaghi `PIPING_RISK` + WASM + HTML5 + MCP
    //    High head 1 bar (100 kPa) across 0.5m dam core -> i_max > 20 >> i_c=1.0 -> triggers PIPING_RISK!
    let dsl_darcy = r#"model "earth_dam_seepage" {
  geometry: box(500mm, 100mm, 100mm)
  mesh: hex8(size=50mm)
  fluid_pressure(face="left", pa=1bar)
  fluid_pressure(face="right", pa=0Pa)
  permeability_region(box=[250mm, 0mm, 0mm, 500mm, 100mm, 100mm], permeability=4e-11)
  solve: darcy(permeability=1e-11, viscosity=1mPa*s)
}"#;
    let exec = execute_spec(parse_dsl(dsl_darcy).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::Darcy(dr) => {
            assert!((dr.effective_permeability_m2 - k_harm).abs() / k_harm < 1e-5);
            assert!(!dr.piping_passes && dr.piping_safety_factor < 1.0);
        }
        _ => panic!("Expected SimulationOutcome::Darcy"),
    }

    let s_json = solve_dsl_json(dsl_darcy);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"darcy_seepage\""));
    assert!(s_json.contains("\"effective_permeability_m2\"") && s_json.contains("\"piping_safety_factor\""));

    let e_json = eval_dsl_json(dsl_darcy);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("PIPING_RISK"));

    let html = export_html_viewer(dsl_darcy).unwrap();
    assert!(html.contains("3D Darcy Seepage") && html.contains("Piping SF"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_darcy
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":170,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("darcy_seepage") && resp.contains("PIPING_RISK"));
}

/// Golden Benchmark #38 (v3.6.18): Classical Hertzian Elastic Contact Mechanics
/// (Sphere-on-Flat Point Contact, Parallel Cylinder Line Contact, Conforming Pin-in-Hole
/// Negative-Curvature Contact, Exact Subsurface Maximum Principal Shear Stress & Depth,
/// and 3D FEA Support-Reaction-Coupled Spalling/Yield Audit).
#[test]
fn golden_hertzian_contact_sphere_and_cylinder() {
    use voigt::dsl::{execute_spec, parse_dsl};
    use voigt::harmonic::{HertzContactType, HertzSpec, evaluate_hertz};
    use voigt::mcp::handle_mcp_message;
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let pi = std::f64::consts::PI;

    // 1. Sphere-on-Flat Point Contact (nu = 0.30 Steel ball R1 = 10 mm on flat, F = 1000 N)
    //    Exact Johnson (1985) Contact Mechanics Ch. 3:
    //      E* = E / (2*(1-nu^2)), a = (3 F R / (4 E*))^(1/3), p0 = 3 F / (2 pi a^2), delta = a^2 / R
    //      At nu = 0.30: z_tau/a = 0.48090389, tau_max/p0 = 0.31002975
    let mut steel30 = lookup_material("Steel_4140").unwrap();
    steel30.youngs_modulus = 210.0e9;
    steel30.poissons_ratio = 0.30;
    let r1_s = 0.010_f64;
    let f_s = 1000.0_f64;
    let spec_s = HertzSpec {
        contact_type: HertzContactType::Sphere,
        r1_m: r1_s,
        r2_m: None,
        length_m: None,
        force_n: Some(f_s),
        anchor: None,
        mat2_id: None,
    };
    let res_s = evaluate_hertz(&steel30, &steel30, &spec_s, None, "explicit").unwrap();

    let e_star_s = steel30.youngs_modulus / (2.0 * (1.0 - 0.30_f64.powi(2)));
    let a_exact = (0.75 * f_s * r1_s / e_star_s).cbrt();
    let p0_exact = 1.5 * f_s / (pi * a_exact * a_exact);
    let delta_exact = a_exact * a_exact / r1_s;
    // Exact analytical stationary point d(tau)/d(zeta) = 0 for Johnson Eq. (3.45) at nu = 0.30:
    //   -3*zeta/(1+zeta^2)^2 + (1+nu)*(atan(1/zeta) - zeta/(1+zeta^2)) = 0
    let mut lo = 0.2_f64;
    let mut hi = 0.8_f64;
    for _ in 0..80 {
        let z = 0.5 * (lo + hi);
        let d_tau = -3.0 * z / (1.0 + z * z).powi(2)
            + (1.0 + 0.30) * ((1.0 / z).atan() - z / (1.0 + z * z));
        if d_tau > 0.0 {
            lo = z;
        } else {
            hi = z;
        }
    }
    let z_ratio_ref = 0.5 * (lo + hi);
    let tau_ratio_ref = 0.5
        * (1.5 / (1.0 + z_ratio_ref * z_ratio_ref)
            - 1.30 * (1.0 - z_ratio_ref * (1.0 / z_ratio_ref).atan()));
    assert!((z_ratio_ref - 0.481).abs() < 5e-4);
    assert!((tau_ratio_ref - 0.310).abs() < 5e-4);
    let tau_exact = tau_ratio_ref * p0_exact;
    let z_tau_exact = z_ratio_ref * a_exact;

    let err_a = (res_s.contact_half_width_mm * 1e-3 - a_exact).abs() / a_exact;
    let err_p0 = (res_s.max_pressure_mpa * 1e6 - p0_exact).abs() / p0_exact;
    let err_d = (res_s.approach_mm * 1e-3 - delta_exact).abs() / delta_exact;
    let err_tau = (res_s.max_subsurface_shear_mpa * 1e6 - tau_exact).abs() / tau_exact;
    let err_zt = (res_s.max_shear_depth_mm * 1e-3 - z_tau_exact).abs() / z_tau_exact;
    println!(
        "[Hertz Sphere-on-Flat] a={:.5}mm (err={:.5}%) | p0={:.2}MPa (err={:.5}%) | delta={:.5}mm (err={:.5}%) | tau_max={:.2}MPa (err={:.5}%) @ z/a={:.6} (err={:.5}%)",
        res_s.contact_half_width_mm,
        err_a * 100.0,
        res_s.max_pressure_mpa,
        err_p0 * 100.0,
        res_s.approach_mm,
        err_d * 100.0,
        res_s.max_subsurface_shear_mpa,
        err_tau * 100.0,
        res_s.max_shear_depth_ratio,
        err_zt * 100.0
    );
    assert!(err_a < 1e-10, "Sphere a err {:.6}%", err_a * 100.0);
    assert!(err_p0 < 1e-10, "Sphere p0 err {:.6}%", err_p0 * 100.0);
    assert!(err_d < 1e-10, "Sphere delta err {:.6}%", err_d * 100.0);
    assert!(err_tau < 1e-10, "Sphere tau_max err {:.6}%", err_tau * 100.0);
    assert!(err_zt < 1e-6, "Sphere z_tau err {:.6}%", err_zt * 100.0);

    // 2. Parallel Steel Cylinders / Gear Mesh Line Contact (R1=20mm, R2=30mm, L=15mm, F=5000N)
    //    Exact closed-form golden-ratio subsurface peak (Johnson Eq. 4.48):
    //      z_tau/b = sqrt((sqrt(5)-1)/2) = 0.7861513778, tau_max/p0 = phi^(-5/2) = 0.3002831060
    let r1_c = 0.020_f64;
    let r2_c = 0.030_f64;
    let len_c = 0.015_f64;
    let f_c = 5000.0_f64;
    let spec_c = HertzSpec {
        contact_type: HertzContactType::Cylinder,
        r1_m: r1_c,
        r2_m: Some(r2_c),
        length_m: Some(len_c),
        force_n: Some(f_c),
        anchor: None,
        mat2_id: None,
    };
    let res_c = evaluate_hertz(&steel30, &steel30, &spec_c, None, "explicit").unwrap();
    let r_star_c = (r1_c * r2_c) / (r1_c + r2_c);
    let b_exact = (4.0 * f_c * r_star_c / (pi * len_c * e_star_s)).sqrt();
    let p0_c_exact = 2.0 * f_c / (pi * b_exact * len_c);
    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    let z_line_exact = (1.0 / phi).sqrt(); // 0.7861513777574233
    let tau_line_exact = phi.powf(-2.5) * p0_c_exact; // 0.3002831060007776 * p0

    let err_b = (res_c.contact_half_width_mm * 1e-3 - b_exact).abs() / b_exact;
    let err_p0c = (res_c.max_pressure_mpa * 1e6 - p0_c_exact).abs() / p0_c_exact;
    let err_tauc = (res_c.max_subsurface_shear_mpa * 1e6 - tau_line_exact).abs() / tau_line_exact;
    let err_ztc = (res_c.max_shear_depth_ratio - z_line_exact).abs() / z_line_exact;
    println!(
        "[Hertz Parallel Cylinders] b={:.5}mm (err={:.5}%) | p0={:.2}MPa (err={:.5}%) | tau_max={:.2}MPa (err={:.5}%) @ z/b={:.6} (err={:.5}%)",
        res_c.contact_half_width_mm,
        err_b * 100.0,
        res_c.max_pressure_mpa,
        err_p0c * 100.0,
        res_c.max_subsurface_shear_mpa,
        err_tauc * 100.0,
        res_c.max_shear_depth_ratio,
        err_ztc * 100.0
    );
    assert!(err_b < 1e-10, "Cylinder b err {:.6}%", err_b * 100.0);
    assert!(err_p0c < 1e-10, "Cylinder p0 err {:.6}%", err_p0c * 100.0);
    assert!(err_tauc < 1e-10, "Cylinder tau_max err {:.6}%", err_tauc * 100.0);
    assert!(err_ztc < 1e-6, "Cylinder z_tau err {:.6}%", err_ztc * 100.0);

    // 3. Conforming Internal Pin-in-Hole Negative-Curvature Contact (Steel pin R1=10.0mm in Al6061 bore R2=10.1mm)
    let al = lookup_material("Al6061_T6").unwrap();
    let r_pin = 0.0100_f64;
    let r_hole = 0.0101_f64;
    let len_p = 0.020_f64;
    let f_p = 8000.0_f64;
    let spec_p = HertzSpec {
        contact_type: HertzContactType::PinInHole,
        r1_m: r_pin,
        r2_m: Some(r_hole),
        length_m: Some(len_p),
        force_n: Some(f_p),
        anchor: None,
        mat2_id: Some("Al6061_T6".into()),
    };
    let res_p = evaluate_hertz(&steel30, &al, &spec_p, None, "explicit").unwrap();
    let e_star_p = 1.0
        / ((1.0 - steel30.poissons_ratio.powi(2)) / steel30.youngs_modulus
            + (1.0 - al.poissons_ratio.powi(2)) / al.youngs_modulus);
    let r_star_p = (r_pin * r_hole) / (r_hole - r_pin);
    let b_p_exact = (4.0 * f_p * r_star_p / (pi * len_p * e_star_p)).sqrt();
    let p0_p_exact = 2.0 * f_p / (pi * b_p_exact * len_p);
    let err_rp = (res_p.effective_radius_mm * 1e-3 - r_star_p).abs() / r_star_p;
    let err_bp = (res_p.contact_half_width_mm * 1e-3 - b_p_exact).abs() / b_p_exact;
    let err_p0p = (res_p.max_pressure_mpa * 1e6 - p0_p_exact).abs() / p0_p_exact;
    println!(
        "[Hertz Pin-in-Hole] R*={:.2}mm (err={:.5}%) | b={:.4}mm (err={:.5}%) | p0={:.2}MPa (err={:.5}%) | SF_y={:.2}x",
        res_p.effective_radius_mm,
        err_rp * 100.0,
        res_p.contact_half_width_mm,
        err_bp * 100.0,
        res_p.max_pressure_mpa,
        err_p0p * 100.0,
        res_p.shear_yield_fos
    );
    assert!(err_rp < 1e-10, "Pin-in-hole R* err");
    assert!(err_bp < 1e-10, "Pin-in-hole b err");
    assert!(err_p0p < 1e-10, "Pin-in-hole p0 err");
    assert!((res_p.max_shear_depth_ratio - z_line_exact).abs() < 1e-6);

    // 4. End-to-End 3D FEA Support-Reaction-Coupled `.vgt` DSL (`hertz(...)` with NO explicit force)
    //    6000 N shear load on fixed lug -> anchor reaction at `left` = 6000.0 N automatically drives
    //    Steel_4140 ball (r1=5mm) against Al6061_T6 flat -> triggers HERTZ_YIELD_RISK!
    let dsl_hertz = r#"model "bearing_seat_hertz" {
  geometry: box(100mm, 40mm, 40mm)
  mesh: hex8(size=20mm)
  material: Steel_4140
  fix(face="left")
  load(face="right", force=[0, -6000N, 0])
  hertz(type=sphere, r1=5mm, mat2=Al6061_T6, anchor="left")
  solve: static(target_fos=2.0)
}"#;
    let exec = execute_spec(parse_dsl(dsl_hertz).unwrap(), None).unwrap();
    let hz = exec
        .hertz_contact
        .as_ref()
        .expect("Expected Hertz contact result");
    assert!(
        (hz.force_n - 6000.0).abs() / 6000.0 < 1e-6,
        "Reaction-coupled force {:.3} N != 6000 N",
        hz.force_n
    );
    assert_eq!(hz.force_source, "reaction:left");
    assert!(hz.shear_yield_fos < 1.0 && !hz.passes);

    let s_json = solve_dsl_json(dsl_hertz);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"hertz_contact\""));
    assert!(s_json.contains("\"max_subsurface_shear_mpa\"") && s_json.contains("\"shear_yield_fos\""));

    let e_json = eval_dsl_json(dsl_hertz);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("HERTZ_YIELD_RISK"));

    let html = export_html_viewer(dsl_hertz).unwrap();
    assert!(html.contains("Hertz p0 / SF"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_hertz
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":180,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("hertz_contact") && resp.contains("HERTZ_YIELD_RISK"));
}

/// Golden Benchmark #39 (v3.6.19): 3D FEA CNC Parametric Size Optimization
/// (Feasibility-First Deb Criterion: 1D Cantilever Minimum-Mass Bending Strength Exact Optimum
/// `h* = sqrt(6 F L * SF / (b Sy))`, 2D Dual-Variable Strength + Stiffness Joint Constraint,
/// and Full `.vgt` DSL / WASM / HTML5 / MCP Roundtrip).
#[test]
fn golden_parametric_size_optimization_beam_height() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    // 1. 1D Cantilever Minimum-Mass Bending Strength Constraint:
    //    Al6061_T6 (Sy = 276 MPa), L = 200 mm, b = 20 mm, tip load F = 800 N, SF >= 2.0
    //    Euler-Bernoulli exact optimal height:
    //      sigma_max = 6 F L / (b h^2) = Sy / 2.0  =>  h* = sqrt(12 F L / (b Sy)) = 18.6501 mm
    let al = lookup_material("Al6061_T6").unwrap();
    let l = 0.200_f64;
    let b = 0.020_f64;
    let f = 800.0_f64;
    let target_fos = 2.0_f64;
    let h_star_mm = ((6.0 * f * l * target_fos) / (b * al.yield_strength)).sqrt() * 1e3;

    let dsl_1d = r#"model "cnc_cantilever_height_opt" {
  param h = 35mm
  geometry: box(200mm, h, 20mm)
  mesh: hex8(size=6mm)
  material: Al6061_T6
  fix(face="left")
  load(face="right", force=[0, -800N, 0])
  solve: optimize(vars=[h: 8..40], objective=min_mass, min_fos=2.0, max_evals=18)
}"#;
    let exec_1d = execute_spec(parse_dsl(dsl_1d).unwrap(), None).unwrap();
    let po_1d = match &exec_1d.outcome {
        SimulationOutcome::ParamOptimize(po) => po,
        _ => panic!("Expected SimulationOutcome::ParamOptimize"),
    };
    let h_opt_mm = po_1d
        .best_params
        .iter()
        .find(|(n, _, _)| n == "h")
        .map(|(_, v, _)| *v)
        .unwrap();
    let err_h = (h_opt_mm - h_star_mm).abs() / h_star_mm;
    println!(
        "[ParamOpt 1D Cantilever] h_init=35.00mm -> h_opt={:.3}mm (h*={:.3}mm, err={:.2}%) | mass {:.4}->{:.4}kg (-{:.1}%) | FoS={:.3}x | evals={}",
        h_opt_mm,
        h_star_mm,
        err_h * 100.0,
        po_1d.initial_mass_kg,
        po_1d.optimized_mass_kg,
        po_1d.mass_reduction_pct,
        po_1d.optimized_fos,
        po_1d.total_evals
    );
    assert!(po_1d.feasible, "1D optimized beam must be strictly feasible");
    assert!(
        po_1d.optimized_fos >= 2.0,
        "1D optimized FoS {:.3} < 2.0",
        po_1d.optimized_fos
    );
    assert!(
        po_1d.mass_reduction_pct > 35.0,
        "Expected > 35% mass reduction, got {:.1}%",
        po_1d.mass_reduction_pct
    );
    assert!(
        err_h < 0.02,
        "1D optimal height error {:.2}% >= 2.0% (h_opt={:.3}mm vs h*={:.3}mm)",
        err_h * 100.0,
        h_opt_mm,
        h_star_mm
    );

    // 2. 2D Dual-Variable (h & b) Strength + Stiffness Joint Constraints (min_fos=2.0, max_disp=0.5mm)
    let dsl_2d = r#"model "cnc_beam_2d_opt" {
  param h = 36mm
  param b = 26mm
  geometry: box(200mm, h, b)
  mesh: hex8(size=8mm)
  material: Al6061_T6
  fix(face="left")
  load(face="right", force=[0, -600N, 0])
  solve: optimize(vars=[h: 12..40, b: 8..30], objective=min_mass, min_fos=2.0, max_disp=0.5mm, max_evals=28)
}"#;
    let exec_2d = execute_spec(parse_dsl(dsl_2d).unwrap(), None).unwrap();
    let po_2d = match &exec_2d.outcome {
        SimulationOutcome::ParamOptimize(po) => po,
        _ => panic!("Expected SimulationOutcome::ParamOptimize"),
    };
    println!(
        "[ParamOpt 2D Strength+Disp] mass {:.4}->{:.4}kg (-{:.1}%) | FoS={:.2}x (>=2.0) | disp={:.3}mm (<=0.50) | best={:?} | evals={}",
        po_2d.initial_mass_kg,
        po_2d.optimized_mass_kg,
        po_2d.mass_reduction_pct,
        po_2d.optimized_fos,
        po_2d.optimized_max_disp_mm,
        po_2d.best_params,
        po_2d.total_evals
    );
    assert!(po_2d.feasible, "2D optimized design must be strictly feasible");
    assert!(po_2d.optimized_fos >= 2.0, "2D FoS {:.3} < 2.0", po_2d.optimized_fos);
    assert!(
        po_2d.optimized_max_disp_mm <= 0.50,
        "2D disp {:.4} mm > 0.50 mm",
        po_2d.optimized_max_disp_mm
    );
    assert!(
        po_2d.mass_reduction_pct > 30.0,
        "Expected > 30% mass reduction on 2D problem, got {:.1}%",
        po_2d.mass_reduction_pct
    );

    // 3. Full-stack WASM API + Zero-CDN HTML5 + MCP `voigt_eval` roundtrip
    let s_json = solve_dsl_json(dsl_1d);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"param_optimize\""));
    assert!(s_json.contains("\"mass_reduction_pct\"") && s_json.contains("\"best_params\""));

    let e_json = eval_dsl_json(dsl_1d);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"param_optimize\""));
    assert!(e_json.contains("\"verdict\":\"PASS\""));

    let html = export_html_viewer(dsl_1d).unwrap();
    assert!(html.contains("Parametric Size Optimized") && html.contains("Parametric Optimization"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_1d
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":190,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("param_optimize") && resp.contains("best_params"));
}

/// Golden Benchmark #40 (v3.6.20 Milestone): Aerospace / MIL-STD-810H Frequency-Domain
/// Random Vibration Spectral Fatigue (Steinberg 3-Band, Narrow-Band Rayleigh Gamma Formula,
/// and Dirlik 1985 Wideband Rainflow PDF — Narrowband Limit, Bimodal Wideband Less-Conservative
/// Verification, and End-to-End 3D `.vgt` `psd(..., duration_h=3.0)` Full Stack).
#[test]
fn golden_spectral_random_vibration_fatigue_steinberg_dirlik() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::random_vib::{evaluate_spectral_fatigue_from_moments, gamma_fn};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    // 0. Exact Gamma function verification: Gamma(4) = 6, Gamma(3.5) = (15/8)*sqrt(pi)
    assert!((gamma_fn(4.0) - 6.0).abs() < 1e-13);
    let g35_exact = 1.875 * std::f64::consts::PI.sqrt();
    assert!((gamma_fn(3.5) - g35_exact).abs() / g35_exact < 1e-13);

    // 1. Exact Narrow-Band Monochromatic Spectrum (f0 = 100 Hz, sigma_rms = 60 MPa, b = 6.0, T = 3h)
    let f0 = 100.0_f64;
    let sig_rms = 60.0e6_f64; // Pa
    let m0 = sig_rms * sig_rms;
    let m1 = f0 * m0;
    let m2 = f0 * f0 * m0;
    let m4 = f0.powi(4) * m0;
    let b = 6.0_f64;
    let c_sn = 1.0e6 * (150.0e6_f64).powf(b); // N(150 MPa) = 10^6 cycles
    let dur_h = 3.0_f64;
    let dur_s = dur_h * 3600.0;

    let res_nb = evaluate_spectral_fatigue_from_moments(m0, m1, m2, m4, c_sn, b, dur_s);

    // Exact Steinberg 3-band formula (MIL-STD-810H: 68.31%, 27.1%, 4.33%)
    let d_sb_exact =
        (f0 * dur_s / c_sn) * sig_rms.powf(b) * (0.6831 + 0.271 * 2.0_f64.powf(b) + 0.0433 * 3.0_f64.powf(b));
    let life_sb_exact = dur_h / d_sb_exact;
    let err_sb = (res_nb.steinberg_damage - d_sb_exact).abs() / d_sb_exact;
    let err_sb_l = (res_nb.steinberg_life_h - life_sb_exact).abs() / life_sb_exact;

    // Exact Rayleigh formula: (f0*T/C) * (sqrt(2)*sigma)^6 * Gamma(4) = (f0*T/C) * 8 * sigma^6 * 6
    let d_ray_exact = (f0 * dur_s / c_sn) * (2.0_f64.sqrt() * sig_rms).powf(b) * 6.0;
    let err_ray = (res_nb.rayleigh_damage - d_ray_exact).abs() / d_ray_exact;

    // Numerical Simpson verification of Rayleigh integral int_0^{12*sig} S^b * (S/m0)*exp(-S^2/(2*m0)) dS
    let n_sim = 2000usize;
    let s_max = 12.0 * sig_rms;
    let ds = s_max / n_sim as f64;
    let mut int_ray = 0.0;
    for i in 0..=n_sim {
        let s = i as f64 * ds;
        let w = if i == 0 || i == n_sim {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let pdf = (s / m0) * (-s * s / (2.0 * m0)).exp();
        int_ray += w * s.powf(b) * pdf;
    }
    int_ray *= ds / 3.0;
    let d_ray_num = (f0 * dur_s / c_sn) * int_ray;
    let err_ray_num = (res_nb.rayleigh_damage - d_ray_num).abs() / d_ray_num;

    // Exact Dirlik narrowband limit (gamma = 1.0 => matches Rayleigh exactly!)
    let err_dir_nb_exact = (res_nb.dirlik_damage - d_ray_exact).abs() / d_ray_exact;
    println!(
        "[Spectral Fatigue Narrowband] Steinberg err={:.5}% (life={:.2}h) | Rayleigh err={:.5}% (vs Simpson {:.5}%) | Dirlik(gamma=1) err={:.5}%",
        err_sb * 100.0,
        res_nb.steinberg_life_h,
        err_ray * 100.0,
        err_ray_num * 100.0,
        err_dir_nb_exact * 100.0
    );
    assert!(err_sb < 1e-12 && err_sb_l < 1e-12);
    assert!(err_ray < 1e-12 && err_ray_num < 1e-4);
    assert!(err_dir_nb_exact < 1e-12);

    // Near-narrowband limit (gamma = 0.996): Dirlik matches Rayleigh within < 2%
    let f_a = 95.0_f64;
    let f_b = 105.0_f64;
    let m1_nn = 0.5 * m0 * (f_a + f_b);
    let m2_nn = 0.5 * m0 * (f_a * f_a + f_b * f_b);
    let m4_nn = 0.5 * m0 * (f_a.powi(4) + f_b.powi(4));
    let res_nn = evaluate_spectral_fatigue_from_moments(m0, m1_nn, m2_nn, m4_nn, c_sn, b, dur_s);
    let err_dir_nn = (res_nn.dirlik_life_h - res_nn.rayleigh_life_h).abs() / res_nn.rayleigh_life_h;
    println!(
        "[Dirlik Near-Narrowband] gamma={:.4} | Dirlik={:.2}h vs Rayleigh={:.2}h (diff={:.3}%)",
        res_nn.irregularity_gamma,
        res_nn.dirlik_life_h,
        res_nn.rayleigh_life_h,
        err_dir_nn * 100.0
    );
    assert!(res_nn.irregularity_gamma > 0.99 && err_dir_nn < 0.02);

    // 2. Wideband Bimodal Spectrum (65% variance @ 30 Hz + 35% variance @ 260 Hz => gamma = 0.614 < 0.70)
    //    Verify Dirlik strictly less conservative than narrow-band Rayleigh AND matches direct PDF Simpson integration!
    let w1 = 0.65_f64;
    let w2 = 0.35_f64;
    let f1 = 30.0_f64;
    let f2 = 260.0_f64;
    let m1_wb = m0 * (w1 * f1 + w2 * f2);
    let m2_wb = m0 * (w1 * f1 * f1 + w2 * f2 * f2);
    let m4_wb = m0 * (w1 * f1.powi(4) + w2 * f2.powi(4));
    let res_wb = evaluate_spectral_fatigue_from_moments(m0, m1_wb, m2_wb, m4_wb, c_sn, b, dur_s);

    // Direct Simpson integration of Dirlik p_D(Z) over Z in [0, 14]
    let z_max = 14.0_f64;
    let dz = z_max / n_sim as f64;
    let mut int_dir = 0.0;
    for i in 0..=n_sim {
        let z = i as f64 * dz;
        let w = if i == 0 || i == n_sim {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let pd = (res_wb.dirlik_d1 / res_wb.dirlik_q) * (-z / res_wb.dirlik_q).exp()
            + (res_wb.dirlik_d2 * z / (res_wb.dirlik_r * res_wb.dirlik_r))
                * (-z * z / (2.0 * res_wb.dirlik_r * res_wb.dirlik_r)).exp()
            + res_wb.dirlik_d3 * z * (-0.5 * z * z).exp();
        int_dir += w * z.powf(b) * pd;
    }
    int_dir *= dz / 3.0;
    let d_dir_num = (res_wb.peak_freq_hz * dur_s / c_sn) * sig_rms.powf(b) * int_dir;
    let err_dir_num = (res_wb.dirlik_damage - d_dir_num).abs() / d_dir_num;

    println!(
        "[Dirlik Wideband Bimodal] gamma={:.4} (<0.70) | D_Dirlik={:.4} < D_Rayleigh={:.4} | Life Dirlik={:.2}h > Rayleigh={:.2}h | vs Simpson err={:.5}%",
        res_wb.irregularity_gamma,
        res_wb.dirlik_damage,
        res_wb.rayleigh_damage,
        res_wb.dirlik_life_h,
        res_wb.rayleigh_life_h,
        err_dir_num * 100.0
    );
    assert!(res_wb.irregularity_gamma < 0.70);
    assert!(
        res_wb.dirlik_damage < res_wb.rayleigh_damage,
        "Dirlik wideband damage must be less conservative than Rayleigh"
    );
    assert!(res_wb.dirlik_life_h > res_wb.rayleigh_life_h);
    assert!(err_dir_num < 1e-4, "Dirlik Simpson check err {:.5}%", err_dir_num * 100.0);

    // 3. End-to-End 3D Solid `.vgt` DSL `psd(..., duration_h=3.0)` + `PSD_FATIGUE_RISK` + WASM + HTML5 + MCP
    let dsl_psd = r#"model "avionics_bracket_mil810h" {
  geometry: box(220mm, 8mm, 20mm)
  mesh: hex8(size=10mm)
  material: Al6061_T6
  fix(face="left")
  point_mass(face="right", mass=0.25kg)
  psd(damping=0.02, duration_h=3.0, modes=6, dir=[0, 1, 0], psd=[(20Hz, 0.4), (2000Hz, 0.4)])
}"#;
    let exec = execute_spec(parse_dsl(dsl_psd).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::RandomVibration(rv) => {
            let pf = &rv.psd_fatigue;
            assert!((pf.duration_h - 3.0).abs() < 1e-6);
            assert!(pf.m0_mpa2 > 0.0 && pf.m2_mpa2_hz2 > 0.0 && pf.m4_mpa2_hz4 > 0.0);
            assert!(pf.irregularity_gamma > 0.0 && pf.irregularity_gamma <= 1.0);
            assert!(pf.dirlik_damage >= 1.0 || pf.steinberg_damage >= 1.0);
        }
        _ => panic!("Expected SimulationOutcome::RandomVibration"),
    }

    let s_json = solve_dsl_json(dsl_psd);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"psd_fatigue\""));
    assert!(
        s_json.contains("\"dirlik_life_h\"")
            && s_json.contains("\"rayleigh_life_h\"")
            && s_json.contains("\"steinberg_life_h\"")
            && s_json.contains("\"irregularity_gamma\"")
    );

    let e_json = eval_dsl_json(dsl_psd);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"psd_fatigue\""));
    assert!(e_json.contains("PSD_FATIGUE_RISK"));

    let html = export_html_viewer(dsl_psd).unwrap();
    assert!(html.contains("Dirlik / Steinberg Life") && html.contains("Log-Log Response PSD"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_psd
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":200,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("psd_fatigue") && resp.contains("PSD_FATIGUE_RISK"));
}

/// Golden Benchmark 41 (v3.6.21): 3D Compressible 2-Parameter Mooney-Rivlin Hyperelasticity
/// (Uniaxial +50% Large Stretch, Equibiaxial +40% Inflation, Exact Neo-Hookean Limit, & DSL/WASM/MCP).
///
/// Strain energy density:
///   W(F) = C10*(I1 - 3 - 2*ln J) + C01*(I2 - 3 - 4*ln J) + (lambda_eff/2)*(ln J)^2
///   mu_0 = 2*(C10 + C01)
///
/// Analytical verification:
/// 1. Uniaxial +50% stretch (lambda_1 = 1.50, single load step):
///    - Exact lateral contraction lambda_2, Jacobian J, Cauchy sigma_11, and 1st PK P_11 (< 0.001% error!)
///    - Quadratic Newton-Raphson convergence in <= 7 iterations in a single load step!
/// 2. Equibiaxial +40% stretch (lambda_1 = lambda_2 = 1.40, free thickness lambda_3, single load step):
///    - Exact thickness thinning lambda_3, Jacobian J, and equal biaxial Cauchy sigma_11 = sigma_22 (< 0.001% error!)
///    - Quantitatively proves Mooney-Rivlin (C01 > 0) produces higher equibiaxial stiffness than Neo-Hookean (C01 = 0)
///      at identical initial shear modulus mu_0 = 2*(C10 + C01)!
/// 3. Exact degeneration check: C01 = 0 reproduces ConstitutiveModel::NeoHookean to < 1e-11!
/// 4. End-to-end `.vgt` DSL `solve: hyperelastic(model=mooney_rivlin, c10=..., c01=..., lambda=...)`
///    + JSON (`hyperelastic.model`, `c10_mpa`, `c01_mpa`) + HTML5 + `wasm_api` + MCP `voigt_eval`!
#[test]
fn golden_mooney_rivlin_uniaxial_and_equibiaxial() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::nonlinear::{
        ConstitutiveModel, NonlinearStaticConfig, NonlinearStaticProblem, solve_nonlinear_static,
    };
    use voigt::structural::{NodeConstraint, ReactionGroup};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let mat = lookup_material("Silicone_60A").unwrap();
    let c10 = 0.35e6_f64; // 0.35 MPa
    let c01 = 0.15e6_f64; // 0.15 MPa -> mu_0 = 2*(c10 + c01) = 1.00 MPa
    let lam_eff = 10.0e6_f64; // 10.0 MPa
    let (lx, ly, lz) = (0.04_f64, 0.04_f64, 0.04_f64);
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(lx, ly, lz), 2, 2, 2);

    // Helper: solve exact uniaxial lateral stretch lambda_2 from sigma_2 = 0
    let solve_uniaxial_exact = |lam1: f64, c10_v: f64, c01_v: f64, lam_v: f64| -> (f64, f64, f64, f64) {
        let mut l2 = lam1.powf(-0.45);
        for _ in 0..80 {
            let f = 2.0 * c10_v * (l2 * l2 - 1.0)
                + 2.0 * c01_v * (l2 * l2 * (lam1 * lam1 + l2 * l2) - 2.0)
                + lam_v * (lam1 * l2 * l2).ln();
            let df = 4.0 * c10_v * l2
                + 2.0 * c01_v * (2.0 * l2 * lam1 * lam1 + 4.0 * l2.powi(3))
                + 2.0 * lam_v / l2;
            l2 -= f / df;
        }
        let j = lam1 * l2 * l2;
        let sig11 = (2.0 * c10_v * (lam1 * lam1 - 1.0)
            + 2.0 * c01_v * (2.0 * lam1 * lam1 * l2 * l2 - 2.0)
            + lam_v * j.ln())
            / j;
        let p11 = (j / lam1) * sig11;
        (l2, j, sig11, p11)
    };

    // Helper: solve exact equibiaxial thickness thinning lambda_3 from sigma_3 = 0
    let solve_equibiaxial_exact = |lam_b: f64, c10_v: f64, c01_v: f64, lam_v: f64| -> (f64, f64, f64) {
        let mut l3 = lam_b.powf(-1.8);
        for _ in 0..80 {
            let f = 2.0 * c10_v * (l3 * l3 - 1.0)
                + 2.0 * c01_v * (2.0 * lam_b * lam_b * l3 * l3 - 2.0)
                + lam_v * (lam_b * lam_b * l3).ln();
            let df = 4.0 * c10_v * l3
                + 8.0 * c01_v * lam_b * lam_b * l3
                + lam_v / l3;
            l3 -= f / df;
        }
        let j = lam_b * lam_b * l3;
        let sig_b = (2.0 * c10_v * (lam_b * lam_b - 1.0)
            + 2.0 * c01_v * (lam_b * lam_b * (lam_b * lam_b + l3 * l3) - 2.0)
            + lam_v * j.ln())
            / j;
        (l3, j, sig_b)
    };

    // -------------------------------------------------------------------------
    // Part 1: Uniaxial +50% Stretch (lambda_1 = 1.50, single load step)
    // -------------------------------------------------------------------------
    let lam1 = 1.50_f64;
    let ux_bar = (lam1 - 1.0) * lx;
    let (l2_ex, j_ex, sig11_ex, p11_ex) = solve_uniaxial_exact(lam1, c10, c01, lam_eff);

    let cfg_mr = NonlinearStaticConfig {
        num_steps: 1,
        max_nr_iters: 20,
        nr_tol: 1e-10,
        constitutive: ConstitutiveModel::MooneyRivlin {
            c10_override: Some(c10),
            c01_override: Some(c01),
            lambda_override: Some(lam_eff),
        },
        ..Default::default()
    };
    let mut prob_uni = NonlinearStaticProblem::new(mat.clone(), cfg_mr.clone());
    for n in mesh.select_nodes(|_, p| p.x.abs() < 1e-9) {
        prob_uni.constraints.push(NodeConstraint::roller_x(n));
    }
    for n in mesh.select_nodes(|_, p| p.y.abs() < 1e-9) {
        prob_uni.constraints.push(NodeConstraint::roller_y(n));
    }
    for n in mesh.select_nodes(|_, p| p.z.abs() < 1e-9) {
        prob_uni.constraints.push(NodeConstraint::roller_z(n));
    }
    let right_nodes = mesh.select_nodes(|_, p| (p.x - lx).abs() < 1e-9);
    for &n in &right_nodes {
        prob_uni.constraints.push(NodeConstraint {
            node: n,
            mask: [true, false, false],
            values: [ux_bar, 0.0, 0.0],
        });
    }
    prob_uni.reaction_groups.push(ReactionGroup {
        name: "right".into(),
        nodes: right_nodes.clone(),
    });
    let res_uni = solve_nonlinear_static(&mesh, &prob_uni).unwrap();
    assert!(res_uni.is_hyperelastic && res_uni.hyperelastic_model == "mooney_rivlin");
    assert!(
        res_uni.total_nr_iterations <= 7,
        "Mooney-Rivlin uniaxial +50% should converge quadratically in <= 7 NR iters, took {}",
        res_uni.total_nr_iterations
    );

    let top_nodes = mesh.select_nodes(|_, p| (p.y - ly).abs() < 1e-9);
    let uy_avg = top_nodes
        .iter()
        .map(|&n| res_uni.static_result.displacements[n].y)
        .sum::<f64>()
        / top_nodes.len() as f64;
    let l2_fem = 1.0 + uy_avg / ly;
    let j_fem = res_uni.min_det_f;
    let sig11_fem = res_uni.static_result.nodal_stresses[0].voigt[0];
    let rx_pull = res_uni.static_result.anchor_reactions[0].force_n.x;
    let p11_fem = rx_pull / (ly * lz);

    let err_l2 = (l2_fem - l2_ex).abs() / l2_ex;
    let err_j = (j_fem - j_ex).abs() / j_ex;
    let err_s11 = (sig11_fem - sig11_ex).abs() / sig11_ex;
    let err_p11 = (p11_fem - p11_ex).abs() / p11_ex;
    println!(
        "[Mooney-Rivlin Uniaxial +50%] nr={} | lam2={l2_fem:.6} (ex {l2_ex:.6}, err={:.5}%) | J={j_fem:.6} (ex {j_ex:.6}, err={:.5}%) | sigma11={:.4} MPa (ex {:.4}, err={:.5}%) | P11={:.4} MPa (ex {:.4}, err={:.5}%)",
        res_uni.total_nr_iterations,
        err_l2 * 100.0,
        err_j * 100.0,
        sig11_fem * 1e-6,
        sig11_ex * 1e-6,
        err_s11 * 100.0,
        p11_fem * 1e-6,
        p11_ex * 1e-6,
        err_p11 * 100.0
    );
    assert!(err_l2 < 1e-5, "Uniaxial lam2 err {:.5}% >= 0.001%", err_l2 * 100.0);
    assert!(err_j < 1e-5, "Uniaxial J err {:.5}% >= 0.001%", err_j * 100.0);
    assert!(err_s11 < 1e-5, "Uniaxial sigma11 err {:.5}% >= 0.001%", err_s11 * 100.0);
    assert!(err_p11 < 1e-5, "Uniaxial P11 err {:.5}% >= 0.001%", err_p11 * 100.0);

    // -------------------------------------------------------------------------
    // Part 2: Equibiaxial +40% Inflation/Stretch (lambda_1 = lambda_2 = 1.40, lambda_3 free)
    // -------------------------------------------------------------------------
    let lam_b = 1.40_f64;
    let (l3_ex, j_b_ex, sig_b_ex) = solve_equibiaxial_exact(lam_b, c10, c01, lam_eff);
    let build_equibiaxial_prob = |constit: ConstitutiveModel| -> NonlinearStaticProblem {
        let cfg = NonlinearStaticConfig {
            num_steps: 1,
            max_nr_iters: 20,
            nr_tol: 1e-10,
            constitutive: constit,
            ..Default::default()
        };
        let mut prob = NonlinearStaticProblem::new(mat.clone(), cfg);
        for n in mesh.select_nodes(|_, p| p.x.abs() < 1e-9) {
            prob.constraints.push(NodeConstraint::roller_x(n));
        }
        for n in mesh.select_nodes(|_, p| p.y.abs() < 1e-9) {
            prob.constraints.push(NodeConstraint::roller_y(n));
        }
        for n in mesh.select_nodes(|_, p| p.z.abs() < 1e-9) {
            prob.constraints.push(NodeConstraint::roller_z(n));
        }
        for n in mesh.select_nodes(|_, p| (p.x - lx).abs() < 1e-9) {
            prob.constraints.push(NodeConstraint {
                node: n,
                mask: [true, false, false],
                values: [(lam_b - 1.0) * lx, 0.0, 0.0],
            });
        }
        for n in mesh.select_nodes(|_, p| (p.y - ly).abs() < 1e-9) {
            prob.constraints.push(NodeConstraint {
                node: n,
                mask: [false, true, false],
                values: [0.0, (lam_b - 1.0) * ly, 0.0],
            });
        }
        prob
    };

    let prob_eb_mr = build_equibiaxial_prob(ConstitutiveModel::MooneyRivlin {
        c10_override: Some(c10),
        c01_override: Some(c01),
        lambda_override: Some(lam_eff),
    });
    let res_eb_mr = solve_nonlinear_static(&mesh, &prob_eb_mr).unwrap();
    assert!(
        res_eb_mr.total_nr_iterations <= 8,
        "Mooney-Rivlin equibiaxial +40% should converge quadratically in <= 8 NR iters, took {}",
        res_eb_mr.total_nr_iterations
    );

    let front_nodes = mesh.select_nodes(|_, p| (p.z - lz).abs() < 1e-9);
    let uz_avg = front_nodes
        .iter()
        .map(|&n| res_eb_mr.static_result.displacements[n].z)
        .sum::<f64>()
        / front_nodes.len() as f64;
    let l3_fem = 1.0 + uz_avg / lz;
    let sig_xx_eb = res_eb_mr.static_result.nodal_stresses[0].voigt[0];
    let sig_yy_eb = res_eb_mr.static_result.nodal_stresses[0].voigt[1];
    let sig_zz_eb = res_eb_mr.static_result.nodal_stresses[0].voigt[2];

    let err_l3 = (l3_fem - l3_ex).abs() / l3_ex;
    let err_jb = (res_eb_mr.min_det_f - j_b_ex).abs() / j_b_ex;
    let err_sxx_eb = (sig_xx_eb - sig_b_ex).abs() / sig_b_ex;
    let err_syy_eb = (sig_yy_eb - sig_b_ex).abs() / sig_b_ex;

    // Compare against Neo-Hookean with IDENTICAL initial shear modulus mu_0 = 2*(c10 + c01) = 1.00 MPa
    // and identical small-strain Lamé lambda_0 = lam_eff + 4*c01
    let mu0 = 2.0 * (c10 + c01);
    let prob_eb_nh = build_equibiaxial_prob(ConstitutiveModel::NeoHookean {
        mu_override: Some(mu0),
        lambda_override: Some(lam_eff + 4.0 * c01),
    });
    let res_eb_nh = solve_nonlinear_static(&mesh, &prob_eb_nh).unwrap();
    let sig_eb_nh = res_eb_nh.static_result.nodal_stresses[0].voigt[0];
    let stiff_ratio = sig_xx_eb / sig_eb_nh;

    println!(
        "[Mooney-Rivlin Equibiaxial +40%] nr={} | lam3={l3_fem:.6} (ex {l3_ex:.6}, err={:.5}%) | J={:.6} (ex {j_b_ex:.6}, err={:.5}%) | sigma_xx={:.4} MPa sigma_yy={:.4} MPa (ex {:.4}, err={:.5}%) | MR/NH stiff ratio={stiff_ratio:.4}x",
        res_eb_mr.total_nr_iterations,
        err_l3 * 100.0,
        res_eb_mr.min_det_f,
        err_jb * 100.0,
        sig_xx_eb * 1e-6,
        sig_yy_eb * 1e-6,
        sig_b_ex * 1e-6,
        err_sxx_eb * 100.0
    );
    assert!(err_l3 < 1e-5, "Equibiaxial lam3 err {:.5}% >= 0.001%", err_l3 * 100.0);
    assert!(err_jb < 1e-5, "Equibiaxial J err {:.5}% >= 0.001%", err_jb * 100.0);
    assert!(err_sxx_eb < 1e-5, "Equibiaxial sigma_xx err {:.5}% >= 0.001%", err_sxx_eb * 100.0);
    assert!(err_syy_eb < 1e-5, "Equibiaxial sigma_yy err {:.5}% >= 0.001%", err_syy_eb * 100.0);
    assert!(sig_zz_eb.abs() < 1e-4, "Equibiaxial sigma_zz should vanish, got {sig_zz_eb}");
    assert!(
        stiff_ratio > 1.25,
        "Mooney-Rivlin (C01>0) must exhibit significantly stiffer equibiaxial response than Neo-Hookean at same mu_0, ratio={stiff_ratio:.4}"
    );

    // -------------------------------------------------------------------------
    // Part 3: Exact Degeneration Identity (C01 = 0 === Neo-Hookean to < 1e-11)
    // -------------------------------------------------------------------------
    let prob_mr_zero = build_equibiaxial_prob(ConstitutiveModel::MooneyRivlin {
        c10_override: Some(0.5 * mu0),
        c01_override: Some(0.0),
        lambda_override: Some(lam_eff + 4.0 * c01),
    });
    let res_mr_zero = solve_nonlinear_static(&mesh, &prob_mr_zero).unwrap();
    let max_u_diff = res_mr_zero
        .static_result
        .displacements
        .iter()
        .zip(res_eb_nh.static_result.displacements.iter())
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0_f64, f64::max);
    let sig_diff = (res_mr_zero.static_result.max_von_mises - res_eb_nh.static_result.max_von_mises)
        .abs()
        / res_eb_nh.static_result.max_von_mises;
    println!(
        "[Mooney-Rivlin C01=0 Degeneration] max_u_diff={max_u_diff:.3e} m | rel_sig_diff={sig_diff:.3e}"
    );
    assert!(max_u_diff < 1e-11, "C01=0 disp diff {max_u_diff:.3e} >= 1e-11");
    assert!(sig_diff < 1e-11, "C01=0 stress diff {sig_diff:.3e} >= 1e-11");

    // -------------------------------------------------------------------------
    // Part 4: End-to-End `.vgt` DSL + WASM API + Zero-CDN HTML5 + MCP `voigt_eval`
    // -------------------------------------------------------------------------
    let dsl_mr = r#"model "tire_seal_mooney_rivlin" {
  geometry: box(40mm, 40mm, 40mm)
  mesh: hex8(size=20mm)
  material: Silicone_60A
  fix(face="left", axes="x")
  fix(face="bottom", axes="y")
  fix(face="back", axes="z")
  disp(face="right", dx=20mm)
  solve: hyperelastic(model=mooney_rivlin, c10=0.35MPa, c01=0.15MPa, lambda=10MPa, steps=4)
}"#;
    let exec = execute_spec(parse_dsl(dsl_mr).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::NonlinearStatic(nl) => {
            assert!(nl.is_hyperelastic && nl.hyperelastic_model == "mooney_rivlin");
            assert!((nl.max_principal_stretch - 1.50).abs() < 1e-5);
            assert!((nl.static_result.max_von_mises - sig11_ex).abs() / sig11_ex < 1e-4);
        }
        _ => panic!("Expected SimulationOutcome::NonlinearStatic (Mooney-Rivlin)"),
    }

    let s_json = solve_dsl_json(dsl_mr);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"mooney_rivlin_hyperelastic\""));
    assert!(
        s_json.contains("\"model\":\"mooney_rivlin\"")
            && s_json.contains("\"c10_mpa\":0.35")
            && s_json.contains("\"c01_mpa\":0.15")
            && s_json.contains("\"max_stretch\":1.5")
    );

    let e_json = eval_dsl_json(dsl_mr);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"mooney_rivlin_hyperelastic\""));
    assert!(e_json.contains("\"c10_mpa\":0.35") && e_json.contains("\"c01_mpa\":0.15"));

    let html = export_html_viewer(dsl_mr).unwrap();
    assert!(html.contains("Mooney-Rivlin Hyperelastic") && html.contains("Stretch / J_min"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_mr
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":210,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("mooney_rivlin_hyperelastic") && resp.contains("c01_mpa"));
}

/// Golden Benchmark 42 (v3.6.22): 3D Orthotropic Thermal Conduction (`kx, ky, kz`) +
/// 3D Transient Thermal Shock Thermo-Elastic Stress (`solve_thermal_shock` / `solve: thermal_shock(...)`).
///
/// Analytical verification:
/// 1. 3D Orthotropic thermal conduction (kx = 10, ky = 2, kz = 2 W/(m*K), same dT = 100 C):
///    - Exact steady conducted heat flow ratio Qx / Qy = kx / ky = 5.00000 (0.00000% error on HEX8 & TET4)!
/// 2. 3D Transient quench thermal shock (Steel_304 slab L = 20 mm, T0 = 220 C -> surface quench 20 C):
///    - Mid-plane temperature T(L/2, t) matches exact 1D Fourier series to < 1.0% error!
///    - Biaxially constrained slab surface tensile thermal shock stress matches classical analytical
///      limit sigma_surf = E * alpha * |dT| / (1 - nu) to < 2.0% error!
///    - Free-expanding unconstrained block (auto 3-2-1 isostatic pinning): transient self-restraint
///      shock stress peaks >> final steady-state stress (which decays toward 0 under uniform cooling)!
/// 3. End-to-end `.vgt` DSL (`solve: thermal_shock(...)`, `kx`/`ky`/`kz`) + `THERMAL_SHOCK_RISK`
///    + JSON + Zero-CDN HTML5 + `wasm_api` + MCP `voigt_eval`!
#[test]
fn golden_transient_thermal_shock_and_orthotropic_conduction() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::structural::NodeConstraint;
    use voigt::thermal::{
        ThermalBC, ThermalProblem, ThermalShockProblem, solve_thermal_shock, solve_thermal_steady,
        solve_thermal_transient,
    };
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    // -------------------------------------------------------------------------
    // Part 1: 3D Orthotropic Conduction Exact Ratio Qx / Qy = kx / ky = 5.00000
    // -------------------------------------------------------------------------
    let base_cfrp = lookup_material("CFRP")
        .unwrap()
        .with_thermal_conductivity_xyz([10.0, 2.0, 2.0]);
    let side = 0.10_f64;
    let dt_c = 100.0_f64;
    let qx_ex = 10.0 * (side * side) * dt_c / side; // 100.0 W
    let qy_ex = 2.0 * (side * side) * dt_c / side; // 20.0 W

    for (label, cube) in [
        (
            "HEX8",
            VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(side, side, side), 4, 4, 4),
        ),
        (
            "TET4",
            VolumeMesh::structured_tet4_box(Vec3::ZERO, Vec3::new(side, side, side), 3, 3, 3),
        ),
    ] {
        let mut px = ThermalProblem::new(base_cfrp.clone());
        px.bcs.push(ThermalBC::FixedTemp {
            nodes: cube.select_nodes(|_, p| p.x.abs() < 1e-9),
            temp_c: 120.0,
        });
        px.bcs.push(ThermalBC::FixedTemp {
            nodes: cube.select_nodes(|_, p| (p.x - side).abs() < 1e-9),
            temp_c: 20.0,
        });
        let rx = solve_thermal_steady(&cube, &px).unwrap();

        let mut py = ThermalProblem::new(base_cfrp.clone());
        py.bcs.push(ThermalBC::FixedTemp {
            nodes: cube.select_nodes(|_, p| p.y.abs() < 1e-9),
            temp_c: 120.0,
        });
        py.bcs.push(ThermalBC::FixedTemp {
            nodes: cube.select_nodes(|_, p| (p.y - side).abs() < 1e-9),
            temp_c: 20.0,
        });
        let ry = solve_thermal_steady(&cube, &py).unwrap();

        let ratio = rx.total_heat_conducted_w / ry.total_heat_conducted_w;
        let err_qx = (rx.total_heat_conducted_w - qx_ex).abs() / qx_ex;
        let err_qy = (ry.total_heat_conducted_w - qy_ex).abs() / qy_ex;
        let err_ratio = (ratio - 5.0).abs() / 5.0;
        println!(
            "[Orthotropic Conduction {label}] Qx={:.4} W (ex {qx_ex:.1}, err={:.5}%) | Qy={:.4} W (ex {qy_ex:.1}, err={:.5}%) | Qx/Qy={ratio:.6} (err={:.5}%)",
            rx.total_heat_conducted_w,
            err_qx * 100.0,
            ry.total_heat_conducted_w,
            err_qy * 100.0,
            err_ratio * 100.0
        );
        assert!(err_qx < 1e-5, "{label} Qx err {:.5}% >= 0.001%", err_qx * 100.0);
        assert!(err_qy < 1e-5, "{label} Qy err {:.5}% >= 0.001%", err_qy * 100.0);
        assert!(err_ratio < 1e-5, "{label} Qx/Qy err {:.5}% >= 0.001%", err_ratio * 100.0);
    }

    // -------------------------------------------------------------------------
    // Part 2a: 1D Transient Quench Fourier Series + Biaxial Surface Shock Limit
    // -------------------------------------------------------------------------
    let steel = lookup_material("Steel_304").unwrap();
    let l_slab = 0.020_f64; // 20 mm thick slab along X
    let w_slab = 0.020_f64;
    let t0_c = 220.0_f64;
    let ts_c = 20.0_f64;
    let alpha_th = steel.thermal_conductivity / (steel.density * steel.specific_heat);

    let slab = VolumeMesh::structured_hex8_box(
        Vec3::ZERO,
        Vec3::new(l_slab, w_slab, w_slab),
        32,
        2,
        2,
    );
    let x_faces_nodes = slab.select_nodes(|_, p| p.x.abs() < 1e-9 || (p.x - l_slab).abs() < 1e-9);

    // Verify transient temperature field against exact 1D Fourier series at t = 5.0 s
    let t_eval = 5.0_f64;
    let mut th_prob = ThermalProblem::new(steel.clone());
    th_prob.bcs.push(ThermalBC::FixedTemp {
        nodes: x_faces_nodes.clone(),
        temp_c: ts_c,
    });
    let tr_res = solve_thermal_transient(&slab, &th_prob, t0_c, 0.1, 50, 0.5).unwrap();
    let mid_nodes = slab.select_nodes(|_, p| (p.x - 0.5 * l_slab).abs() < 1e-6);
    let t_mid_fem: f64 = mid_nodes
        .iter()
        .map(|&n| tr_res.final_result.temperatures_c[n])
        .sum::<f64>()
        / mid_nodes.len() as f64;
    let mut fourier_sum = 0.0_f64;
    for n in 0..80 {
        let m = (2 * n + 1) as f64;
        let k_n = m * std::f64::consts::PI / l_slab;
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        fourier_sum += (sign / m) * (-alpha_th * k_n * k_n * t_eval).exp();
    }
    let t_mid_exact = ts_c + (4.0 * (t0_c - ts_c) / std::f64::consts::PI) * fourier_sum;
    let err_temp = (t_mid_fem - t_mid_exact).abs() / (t0_c - ts_c);
    println!(
        "[Transient Quench 1D Fourier] T_mid(5s)={t_mid_fem:.3} C (exact {t_mid_exact:.3} C, err={:.3}%)",
        err_temp * 100.0
    );
    assert!(
        err_temp < 0.01,
        "Transient quench Fourier error {:.3}% >= 1.0%",
        err_temp * 100.0
    );

    // Biaxial constrained slab thermal shock: u_y = 0 on y=0,W and u_z = 0 on z=0,W; free along X (pinned at x=L/2)
    let mut prob_biax = ThermalShockProblem::new(steel.clone(), t0_c, t0_c, 20.0, 20);
    prob_biax.thermal.bcs.push(ThermalBC::FixedTemp {
        nodes: x_faces_nodes.clone(),
        temp_c: ts_c,
    });
    for n in slab.select_nodes(|_, p| p.y.abs() < 1e-9 || (p.y - w_slab).abs() < 1e-9) {
        prob_biax.structural.constraints.push(NodeConstraint::roller_y(n));
    }
    for n in slab.select_nodes(|_, p| p.z.abs() < 1e-9 || (p.z - w_slab).abs() < 1e-9) {
        prob_biax.structural.constraints.push(NodeConstraint::roller_z(n));
    }
    for n in mid_nodes {
        prob_biax.structural.constraints.push(NodeConstraint::roller_x(n));
    }
    let res_biax = solve_thermal_shock(&slab, &prob_biax).unwrap();
    let sigma_shock_exact = steel.youngs_modulus * steel.thermal_expansion * (t0_c - ts_c)
        / (1.0 - steel.poissons_ratio);
    let err_shock = (res_biax.peak_von_mises_pa - sigma_shock_exact).abs() / sigma_shock_exact;
    println!(
        "[Biaxial Quench Shock Limit] peak_VM={:.2} MPa (exact E*a*dT/(1-nu) = {:.2} MPa, err={:.3}%) @ t={:.2}s | grad={:.2} C/mm",
        res_biax.peak_von_mises_pa * 1e-6,
        sigma_shock_exact * 1e-6,
        err_shock * 100.0,
        res_biax.critical_time_s,
        res_biax.max_temp_gradient_c_per_mm
    );
    assert!(
        err_shock < 0.02,
        "Biaxial thermal shock surface limit error {:.3}% >= 2.0%",
        err_shock * 100.0
    );

    // -------------------------------------------------------------------------
    // Part 2b: Free-Expanding Unconstrained Block — Self-Restraint Shock Amplification
    // -------------------------------------------------------------------------
    // Completely unconstrained block (auto 3-2-1 isostatic pins):
    // Early transient quench gradient generates huge self-equilibrated shock stress,
    // whereas late-time uniform cooling decays toward ZERO steady-state stress!
    let block = VolumeMesh::structured_hex8_box(
        Vec3::ZERO,
        Vec3::new(0.024, 0.024, 0.024),
        8,
        4,
        4,
    );
    let quench_nodes = block.select_nodes(|_, p| p.x.abs() < 1e-9 || (p.x - 0.024).abs() < 1e-9);
    let mut prob_free = ThermalShockProblem::new(steel.clone(), t0_c, t0_c, 60.0, 20);
    prob_free.thermal.bcs.push(ThermalBC::FixedTemp {
        nodes: quench_nodes,
        temp_c: ts_c,
    });
    let res_free = solve_thermal_shock(&block, &prob_free).unwrap();
    println!(
        "[Free-Expanding Thermal Shock] peak_VM={:.2} MPa @ t={:.2}s | final_VM={:.2} MPa @ t=60s | amp={:.2}x | grad={:.2} C/mm",
        res_free.peak_von_mises_pa * 1e-6,
        res_free.critical_time_s,
        res_free.final_von_mises_pa * 1e-6,
        res_free.shock_amplification,
        res_free.max_temp_gradient_c_per_mm
    );
    assert!(
        res_free.peak_von_mises_pa > 80.0e6,
        "Free-expanding transient quench must develop > 80 MPa self-restraint shock stress, got {:.2} MPa",
        res_free.peak_von_mises_pa * 1e-6
    );
    assert!(
        res_free.peak_von_mises_pa > 5.0 * res_free.final_von_mises_pa,
        "Transient thermal shock peak ({:.2} MPa) must strictly exceed final relaxed stress ({:.2} MPa)",
        res_free.peak_von_mises_pa * 1e-6,
        res_free.final_von_mises_pa * 1e-6
    );
    assert!(res_free.critical_time_s < res_free.duration_s);
    assert!(res_free.shock_amplification > 5.0);

    // -------------------------------------------------------------------------
    // Part 3: End-to-End `.vgt` DSL (`solve: thermal_shock(...)`, `kx`/`ky`/`kz`) + WASM + HTML5 + MCP
    // -------------------------------------------------------------------------
    let dsl_ts = r#"model "igbt_ceramic_thermal_shock" {
  geometry: box(24mm, 24mm, 24mm)
  mesh: hex8(size=4mm)
  material: Steel_304
  convection(face="left", h=8000, ambient=20C)
  convection(face="right", h=8000, ambient=20C)
  solve: thermal_shock(duration=40s, steps=16, initial_temp=240C, ref_temp=240C, kx=16.2, ky=12.0, kz=12.0)
}"#;
    let exec = execute_spec(parse_dsl(dsl_ts).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::ThermalShock(ts) => {
            assert_eq!(ts.time_history.len(), 16);
            assert!(ts.biot_number > 1.0 && ts.biot_number < 100.0);
            assert!(ts.peak_von_mises_pa > ts.final_von_mises_pa);
            assert!(ts.max_temp_gradient_c_per_mm > 1.0);
        }
        _ => panic!("Expected SimulationOutcome::ThermalShock"),
    }

    let s_json = solve_dsl_json(dsl_ts);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"transient_thermal_shock\""));
    assert!(
        s_json.contains("\"thermal_shock\"")
            && s_json.contains("\"shock_amplification\"")
            && s_json.contains("\"biot_number\"")
            && s_json.contains("\"max_temp_gradient_c_per_mm\"")
    );

    let e_json = eval_dsl_json(dsl_ts);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"thermal_shock\""));
    assert!(e_json.contains("THERMAL_SHOCK_RISK"));

    let html = export_html_viewer(dsl_ts).unwrap();
    assert!(html.contains("Transient Thermal Shock") && html.contains("Thermal Shock Stress History"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_ts
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":220,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("thermal_shock") && resp.contains("THERMAL_SHOCK_RISK"));
}

#[test]
fn golden_3d_piezoelectric_actuator_and_sensor() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::material::VACUUM_PERMITTIVITY;
    use voigt::mcp::handle_mcp_message;
    use voigt::piezo::{PiezoElectricalBC, PiezoProblem, PolingAxis, solve_piezoelectric};
    use voigt::structural::{NodeConstraint, ReactionGroup};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let pzt = lookup_material("PZT_5H").unwrap();
    let pz = pzt.piezo.expect("PZT_5H piezo props");
    let ortho = pzt.orthotropic.expect("PZT_5H orthotropic props");

    // 3D HEX8 PZT-5H stack block: Lx = 20 mm, Ly = 20 mm, thickness t = 10 mm (poled along +Z)
    let lx = 0.020_f64;
    let ly = 0.020_f64;
    let t = 0.010_f64;
    let area = lx * ly;
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(lx, ly, t), 4, 4, 2);
    let bot_nodes = mesh.select_nodes(|_, p| p.z.abs() < 1e-9);
    let top_nodes = mesh.select_nodes(|_, p| (p.z - t).abs() < 1e-9);
    let left_nodes = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    let y0_nodes = mesh.select_nodes(|_, p| p.y.abs() < 1e-9);
    let top_faces = mesh.select_faces(|f| (f.centroid.z - t).abs() < 1e-6 && f.normal.z > 0.5);

    // -------------------------------------------------------------------------
    // Part 1: Inverse Piezoelectric Free Actuator (Delta V = 100 V, E_z = +V/t)
    //   Exact analytical:
    //     Delta z = d33 * V = 59.3 nm
    //     Delta x = d31 * (V / t) * Lx = -54.8 nm
    //     Free capacitance C^T = eps_33^T * A / t
    // -------------------------------------------------------------------------
    let dv = 100.0_f64;
    let mut prob_free = PiezoProblem::new(pzt.clone(), PolingAxis::Z);
    // Roller constraints on x=0, y=0, z=0 -> completely stress-free uniform thermal/piezo expansion!
    for &n in &left_nodes {
        prob_free.constraints.push(NodeConstraint::roller_x(n));
    }
    for &n in &y0_nodes {
        prob_free.constraints.push(NodeConstraint::roller_y(n));
    }
    for &n in &bot_nodes {
        prob_free.constraints.push(NodeConstraint::roller_z(n));
    }
    // V(z=0) = +100 V, V(z=t) = 0 V => E_z = -dV/dz = +V/t along +Z poling!
    prob_free.electrical_bcs.push(PiezoElectricalBC::FixedVoltage {
        name: "back".into(),
        nodes: bot_nodes.clone(),
        volts: dv,
    });
    prob_free.electrical_bcs.push(PiezoElectricalBC::FixedVoltage {
        name: "front".into(),
        nodes: top_nodes.clone(),
        volts: 0.0,
    });
    let res_free = solve_piezoelectric(&mesh, &prob_free).unwrap();

    let dz_exact = pz.d33 * dv;
    let dx_exact = pz.d31 * (dv / t) * lx;
    let cap_exact_nf = (pz.eps_r_33_t * VACUUM_PERMITTIVITY * area / t) * 1e9;

    let dz_fea = top_nodes
        .iter()
        .map(|&n| res_free.static_result.displacements[n].z)
        .sum::<f64>()
        / top_nodes.len() as f64;
    let right_nodes = mesh.select_nodes(|_, p| (p.x - lx).abs() < 1e-9);
    let dx_fea = right_nodes
        .iter()
        .map(|&n| res_free.static_result.displacements[n].x)
        .sum::<f64>()
        / right_nodes.len() as f64;

    let err_dz = (dz_fea - dz_exact).abs() / dz_exact.abs();
    let err_dx = (dx_fea - dx_exact).abs() / dx_exact.abs();
    let err_cap = (res_free.capacitance_nf - cap_exact_nf).abs() / cap_exact_nf;
    println!(
        "[Piezo Free Actuator PZT-5H] dz={:.4} nm (exact {:.4} nm, err={:.5}%) | dx={:.4} nm (exact {:.4} nm, err={:.5}%) | C={:.4} nF (exact {:.4} nF, err={:.5}%) | VM={:.2e} Pa",
        dz_fea * 1e9,
        dz_exact * 1e9,
        err_dz * 100.0,
        dx_fea * 1e9,
        dx_exact * 1e9,
        err_dx * 100.0,
        res_free.capacitance_nf,
        cap_exact_nf,
        err_cap * 100.0,
        res_free.static_result.max_von_mises
    );
    assert!(err_dz < 1e-6, "Free actuator dz error {:.6}%", err_dz * 100.0);
    assert!(err_dx < 1e-6, "Free actuator dx error {:.6}%", err_dx * 100.0);
    assert!(err_cap < 1e-5, "Free capacitance error {:.6}%", err_cap * 100.0);
    assert!(
        res_free.static_result.max_von_mises < 1.0,
        "Free piezo actuator should be stress-free, got {:.3} Pa",
        res_free.static_result.max_von_mises
    );

    // -------------------------------------------------------------------------
    // Part 2: Inverse Piezoelectric Blocked Force Actuator (Delta V = 100 V)
    //   Both z=0 and z=t fixed along Z, laterally free (sigma_xx = sigma_yy = 0, eps_zz = 0):
    //   Exact blocked axial stress: |sigma_zz| = d33 * E3 * (V / t)
    //   Exact blocked force: F_blocked = d33 * E3 * (V / t) * A
    // -------------------------------------------------------------------------
    let mut prob_blk = prob_free.clone();
    for &n in &top_nodes {
        prob_blk.constraints.push(NodeConstraint::roller_z(n));
    }
    prob_blk.reaction_groups.push(ReactionGroup {
        name: "front".into(),
        nodes: top_nodes.clone(),
    });
    let res_blk = solve_piezoelectric(&mesh, &prob_blk).unwrap();
    let f_blk_exact = pz.d33 * ortho.e3 * (dv / t) * area;
    let f_blk_fea = res_blk
        .static_result
        .anchor_reactions
        .iter()
        .find(|r| r.anchor == "front")
        .map(|r| r.force_n.z.abs())
        .unwrap_or(0.0);
    let err_fblk = (f_blk_fea - f_blk_exact).abs() / f_blk_exact;
    println!(
        "[Piezo Blocked Force PZT-5H] F_blocked={:.4} N (exact d33*E3*(V/t)*A = {:.4} N, err={:.5}%)",
        f_blk_fea,
        f_blk_exact,
        err_fblk * 100.0
    );
    assert!(
        err_fblk < 1e-4,
        "Blocked force error {:.5}% >= 0.01%",
        err_fblk * 100.0
    );
    assert!((res_blk.blocked_force_n - f_blk_fea).abs() / f_blk_exact < 1e-4);

    // -------------------------------------------------------------------------
    // Part 3: Direct Piezoelectric Open-Circuit Sensor / Energy Harvester
    //   z=0 grounded (0 V), z=t floating equipotential electrode, uniform compressive pressure p = 10 MPa:
    //   D_z = d33 * (-p) + eps_33^T * E_z = 0 => E_z = (d33 / eps_33^T) * p
    //   Exact open-circuit voltage: |V_oc| = (d33 / eps_33^T) * p * t = g33 * p * t
    // -------------------------------------------------------------------------
    let p_compress = 10.0e6_f64;
    let v_oc_exact = (pz.d33 / (pz.eps_r_33_t * VACUUM_PERMITTIVITY)) * p_compress * t;
    let mut prob_sens = PiezoProblem::new(pzt.clone(), PolingAxis::Z);
    for &n in &left_nodes {
        prob_sens.constraints.push(NodeConstraint::roller_x(n));
    }
    for &n in &y0_nodes {
        prob_sens.constraints.push(NodeConstraint::roller_y(n));
    }
    for &n in &bot_nodes {
        prob_sens.constraints.push(NodeConstraint::roller_z(n));
    }
    prob_sens.loads.push(StructuralLoad::SurfacePressure {
        face_indices: top_faces,
        pressure: p_compress,
    });
    prob_sens.electrical_bcs.push(PiezoElectricalBC::FixedVoltage {
        name: "back".into(),
        nodes: bot_nodes.clone(),
        volts: 0.0,
    });
    prob_sens
        .electrical_bcs
        .push(PiezoElectricalBC::FloatingElectrode {
            name: "front".into(),
            nodes: top_nodes.clone(),
        });
    let res_sens = solve_piezoelectric(&mesh, &prob_sens).unwrap();
    let err_voc = (res_sens.open_circuit_voltage_v - v_oc_exact).abs() / v_oc_exact;
    println!(
        "[Piezo Open-Circuit Sensor PZT-5H] V_oc={:.4} V (exact g33*p*t = {:.4} V, err={:.5}%) | k_eff={:.4} | schur_iters={}",
        res_sens.open_circuit_voltage_v,
        v_oc_exact,
        err_voc * 100.0,
        res_sens.coupling_k_eff,
        res_sens.schur_iterations
    );
    assert!(
        err_voc < 1e-5,
        "Direct piezo open-circuit V_oc error {:.6}% >= 0.001%",
        err_voc * 100.0
    );
    assert!(
        res_sens.coupling_k_eff > 0.5 && res_sens.coupling_k_eff < 0.9,
        "Expected PZT-5H electromechanical coupling k_eff in (0.5, 0.9), got {:.4}",
        res_sens.coupling_k_eff
    );

    // Cross-element TET4 verification on open-circuit sensor
    let mesh_tet = VolumeMesh::structured_tet4_box(Vec3::ZERO, Vec3::new(lx, ly, t), 2, 2, 2);
    let mut prob_tet = PiezoProblem::new(pzt.clone(), PolingAxis::Z);
    for n in mesh_tet.select_nodes(|_, p| p.x.abs() < 1e-9) {
        prob_tet.constraints.push(NodeConstraint::roller_x(n));
    }
    for n in mesh_tet.select_nodes(|_, p| p.y.abs() < 1e-9) {
        prob_tet.constraints.push(NodeConstraint::roller_y(n));
    }
    let bot_tet = mesh_tet.select_nodes(|_, p| p.z.abs() < 1e-9);
    let top_tet = mesh_tet.select_nodes(|_, p| (p.z - t).abs() < 1e-9);
    for &n in &bot_tet {
        prob_tet.constraints.push(NodeConstraint::roller_z(n));
    }
    prob_tet.loads.push(StructuralLoad::SurfacePressure {
        face_indices: mesh_tet.select_faces(|f| (f.centroid.z - t).abs() < 1e-6 && f.normal.z > 0.5),
        pressure: p_compress,
    });
    prob_tet.electrical_bcs.push(PiezoElectricalBC::FixedVoltage {
        name: "back".into(),
        nodes: bot_tet,
        volts: 0.0,
    });
    prob_tet
        .electrical_bcs
        .push(PiezoElectricalBC::FloatingElectrode {
            name: "front".into(),
            nodes: top_tet,
        });
    let res_tet = solve_piezoelectric(&mesh_tet, &prob_tet).unwrap();
    let err_voc_tet = (res_tet.open_circuit_voltage_v - v_oc_exact).abs() / v_oc_exact;
    println!(
        "[Piezo Sensor TET4] V_oc={:.4} V (exact {:.4} V, err={:.5}%)",
        res_tet.open_circuit_voltage_v,
        v_oc_exact,
        err_voc_tet * 100.0
    );
    assert!(err_voc_tet < 1e-5, "TET4 sensor V_oc error {:.6}%", err_voc_tet * 100.0);

    // -------------------------------------------------------------------------
    // Part 4: End-to-End `.vgt` DSL (`solve: piezo(poling=z)` + `electrode(...)` + depoling alert)
    //         + `wasm_api` + Zero-CDN HTML5 + MCP `voigt_eval`
    // -------------------------------------------------------------------------
    let dsl_sensor = r#"model "pzt_energy_harvester" {
  geometry: box(20mm, 20mm, 10mm)
  mesh: hex8(size=5mm)
  material: PZT_5H
  fix(face="left", axes="x")
  fix(face="bottom", axes="y")
  fix(face="back", axes="z")
  pressure(face="front", value=10MPa)
  voltage(face="back", volts=0V)
  electrode(face="front")
  solve: piezo(poling=z)
}"#;
    let exec = execute_spec(parse_dsl(dsl_sensor).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::Piezo(res) => {
            let err_dsl = (res.open_circuit_voltage_v - v_oc_exact).abs() / v_oc_exact;
            assert!(err_dsl < 1e-5, "DSL sensor V_oc error {:.6}%", err_dsl * 100.0);
        }
        _ => panic!("Expected SimulationOutcome::Piezo"),
    }

    let s_json = solve_dsl_json(dsl_sensor);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"piezoelectric\""));
    assert!(
        s_json.contains("\"open_circuit_voltage_v\"")
            && s_json.contains("\"capacitance_nf\"")
            && s_json.contains("\"coupling_k_eff\"")
    );

    let html = export_html_viewer(dsl_sensor).unwrap();
    assert!(html.contains("3D Piezoelectric") && html.contains("Electric Potential"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    // High-voltage thin actuator exceeding 0.8 kV/mm depoling field -> must emit PIEZO_DEPOLING_RISK!
    let dsl_depol = r#"model "overdriven_pzt_stack" {
  geometry: box(10mm, 10mm, 1mm)
  mesh: hex8(size=1mm)
  material: PZT_5H
  fix(face="back", axes="z")
  fix(face="left", axes="x")
  fix(face="bottom", axes="y")
  voltage(face="back", volts=900V)
  voltage(face="front", volts=0V)
  solve: piezo(poling=z)
}"#;
    let e_json = eval_dsl_json(dsl_depol);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"piezoelectric\""));
    assert!(e_json.contains("PIEZO_DEPOLING_RISK"));

    let escaped = dsl_depol
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":230,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("piezoelectric") && resp.contains("PIEZO_DEPOLING_RISK"));
}

#[test]
fn golden_multimaterial_timoshenko_bimetal_and_series_bar() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::export::{format_vtu, vtu_fields_from_static};
    use voigt::mcp::handle_mcp_message;
    use voigt::structural::{NodeConstraint, StaticProblem, StructuralLoad, solve_static};
    use voigt::thermal::{ThermalBC, ThermalProblem, solve_thermal_steady, solve_thermo_elastic};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    // -------------------------------------------------------------------------
    // Part 1: Timoshenko (1925) Classical Bi-Metal Thermal Bending Strip
    //         Steel_304 (bottom half y in [0, h/2]) + Copper_C110 (top half y in [h/2, h])
    //         Uniform heating Delta T = +100 degC on narrow cantilever strip (HEX8 & TET10)
    // -------------------------------------------------------------------------
    let steel = lookup_material("Steel_304").unwrap();
    let copper = lookup_material("Copper_C110").unwrap();
    let l = 0.120_f64;
    let h = 0.004_f64;
    let b = 0.004_f64;
    let dt = 100.0_f64;

    // Timoshenko (1925) exact curvature formula:
    //   m = h1 / h2 = 1.0, n = E1 / E2
    //   1/rho = 6*(alpha1 - alpha2)*dT*(1+m)^2 / (h * [3*(1+m)^2 + (1+m*n)*(m^2 + 1/(m*n))])
    //   delta_tip = L^2 / (2 * rho)
    let m = 1.0_f64;
    let n = steel.youngs_modulus / copper.youngs_modulus;
    let kappa_exact = 6.0 * (steel.thermal_expansion - copper.thermal_expansion) * dt * (1.0 + m).powi(2)
        / (h * (3.0 * (1.0 + m).powi(2) + (1.0 + m * n) * (m * m + 1.0 / (m * n))));
    let w_tip_exact = (0.5 * kappa_exact * l * l).abs();

    // 1a. HEX8 C3D8I Timoshenko Steel_304 + Copper_C110 bi-metal strip
    let mut mesh_hex = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, b), 24, 4, 1);
    mesh_hex.assign_material_box(
        Vec3::new(-1e-6, h * 0.5, -1e-6),
        Vec3::new(l + 1e-6, h + 1e-6, b + 1e-6),
        &steel,
        copper.clone(),
    );
    let mut th_hex = ThermalProblem::new(steel.clone());
    th_hex.bcs.push(ThermalBC::FixedTemp {
        nodes: (0..mesh_hex.num_nodes()).collect(),
        temp_c: 25.0 + dt,
    });
    // Stress-free cantilever root (x=0 plane roller_x + interface Y/Z pins -> exact 1D beam clamp
    // without artificial 3D lateral Poisson thermal-expansion restraint at x=0!)
    let mut st_hex = StaticProblem::new(steel.clone());
    for ni in mesh_hex.select_nodes(|_, p| p.x.abs() < 1e-9) {
        st_hex.constraints.push(NodeConstraint::roller_x(ni));
    }
    for ni in mesh_hex.select_nodes(|_, p| p.x.abs() < 1e-9 && (p.y - h * 0.5).abs() < 1e-9) {
        st_hex.constraints.push(NodeConstraint::roller_y(ni));
    }
    for ni in mesh_hex.select_nodes(|_, p| p.x.abs() < 1e-9 && (p.y - h * 0.5).abs() < 1e-9 && p.z.abs() < 1e-9) {
        st_hex.constraints.push(NodeConstraint::roller_z(ni));
    }
    let (_, res_hex) = solve_thermo_elastic(&mesh_hex, &th_hex, st_hex, 25.0).unwrap();
    let tip_nodes_hex = mesh_hex.select_nodes(|_, p| (p.x - l).abs() < 1e-9 && (p.y - h * 0.5).abs() < 1e-9);
    let w_hex = (tip_nodes_hex
        .iter()
        .map(|&ni| res_hex.displacements[ni].y)
        .sum::<f64>()
        / tip_nodes_hex.len() as f64)
        .abs();
    let err_hex = (w_hex - w_tip_exact).abs() / w_tip_exact;
    println!(
        "[Timoshenko Bi-Metal Steel304+Copper110 HEX8] w_tip={:.5} mm (exact {:.5} mm, err={:.3}%)",
        w_hex * 1e3,
        w_tip_exact * 1e3,
        err_hex * 100.0
    );
    assert!(
        err_hex < 0.015,
        "HEX8 Timoshenko bi-metal error {:.3}% >= 1.5%",
        err_hex * 100.0
    );

    // 1b. TET10 Timoshenko Steel_304 + Copper_C110 bi-metal strip
    let mut mesh_tet10 = VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(l, h, b), 12, 2, 1);
    mesh_tet10.assign_material_box(
        Vec3::new(-1e-6, h * 0.5, -1e-6),
        Vec3::new(l + 1e-6, h + 1e-6, b + 1e-6),
        &steel,
        copper.clone(),
    );
    let mut th_tet = ThermalProblem::new(steel.clone());
    th_tet.bcs.push(ThermalBC::FixedTemp {
        nodes: (0..mesh_tet10.num_nodes()).collect(),
        temp_c: 25.0 + dt,
    });
    let mut st_tet = StaticProblem::new(steel.clone());
    for ni in mesh_tet10.select_nodes(|_, p| p.x.abs() < 1e-9) {
        st_tet.constraints.push(NodeConstraint::roller_x(ni));
    }
    for ni in mesh_tet10.select_nodes(|_, p| p.x.abs() < 1e-9 && (p.y - h * 0.5).abs() < 1e-9) {
        st_tet.constraints.push(NodeConstraint::roller_y(ni));
    }
    for ni in mesh_tet10.select_nodes(|_, p| p.x.abs() < 1e-9 && (p.y - h * 0.5).abs() < 1e-9 && p.z.abs() < 1e-9) {
        st_tet.constraints.push(NodeConstraint::roller_z(ni));
    }
    let (_, res_tet) = solve_thermo_elastic(&mesh_tet10, &th_tet, st_tet, 25.0).unwrap();
    let tip_nodes_tet = mesh_tet10.select_nodes(|_, p| (p.x - l).abs() < 1e-9 && (p.y - h * 0.5).abs() < 1e-9);
    let w_tet = (tip_nodes_tet
        .iter()
        .map(|&ni| res_tet.displacements[ni].y)
        .sum::<f64>()
        / tip_nodes_tet.len() as f64)
        .abs();
    let err_tet = (w_tet - w_tip_exact).abs() / w_tip_exact;
    println!(
        "[Timoshenko Bi-Metal Steel304+Copper110 TET10] w_tip={:.5} mm (exact {:.5} mm, err={:.3}%)",
        w_tet * 1e3,
        w_tip_exact * 1e3,
        err_tet * 100.0
    );
    assert!(
        err_tet < 0.015,
        "TET10 Timoshenko bi-metal error {:.3}% >= 1.5%",
        err_tet * 100.0
    );

    // -------------------------------------------------------------------------
    // Part 2: Series Bi-Material Tension Bar & Thermal Conduction + True Per-Material FoS
    //   Left half [0, 100mm]: Al6061_T6 (E1=68.9 GPa, Sy=276 MPa, k1=167 W/mK)
    //   Right half [100, 200mm]: Steel_4140 (E2=205 GPa, Sy=655 MPa, k2=42.6 W/mK)
    //   Cross-section A = 20x20 mm = 4e-4 m^2, F = 40 kN => uniform sigma_xx = 100.000 MPa
    // -------------------------------------------------------------------------
    let al = lookup_material("Al6061_T6").unwrap();
    let st4140 = lookup_material("Steel_4140").unwrap();
    let l1 = 0.100_f64;
    let l2 = 0.100_f64;
    let w_bar = 0.020_f64;
    let area = w_bar * w_bar;
    let force_n = 40_000.0_f64;

    let mut bar = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l1 + l2, w_bar, w_bar), 8, 2, 2);
    bar.assign_material_box(
        Vec3::new(l1, -1e-6, -1e-6),
        Vec3::new(l1 + l2 + 1e-6, w_bar + 1e-6, w_bar + 1e-6),
        &al,
        st4140.clone(),
    );

    // 2a. Exact 1D uniaxial series axial elongation + independent per-region yield FoS
    //     (nu=0 eliminates 3D lateral Poisson-contraction mismatch across the 3x E1/E2 bonded interface)
    let mut al_1d = al.clone();
    al_1d.poissons_ratio = 0.0;
    let mut st_1d = st4140.clone();
    st_1d.poissons_ratio = 0.0;
    let mut bar_exact =
        VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l1 + l2, w_bar, w_bar), 8, 2, 2);
    bar_exact.assign_material_box(
        Vec3::new(l1, -1e-6, -1e-6),
        Vec3::new(l1 + l2 + 1e-6, w_bar + 1e-6, w_bar + 1e-6),
        &al_1d,
        st_1d.clone(),
    );
    let mut prob_bar = StaticProblem::new(al_1d.clone());
    for ni in bar_exact.select_nodes(|_, p| p.x.abs() < 1e-9) {
        prob_bar.constraints.push(NodeConstraint::roller_x(ni));
    }
    for ni in bar_exact.select_nodes(|_, p| p.y.abs() < 1e-9) {
        prob_bar.constraints.push(NodeConstraint::roller_y(ni));
    }
    for ni in bar_exact.select_nodes(|_, p| p.z.abs() < 1e-9) {
        prob_bar.constraints.push(NodeConstraint::roller_z(ni));
    }
    let right_faces = bar_exact.select_faces(|f| (f.centroid.x - (l1 + l2)).abs() < 1e-6 && f.normal.x > 0.5);
    prob_bar.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: right_faces,
        total_force: Vec3::new(force_n, 0.0, 0.0),
    });
    let res_bar = solve_static(&bar_exact, &prob_bar).unwrap();
    let right_nodes = bar_exact.select_nodes(|_, p| (p.x - (l1 + l2)).abs() < 1e-9);
    let u_fea = right_nodes
        .iter()
        .map(|&ni| res_bar.displacements[ni].x)
        .sum::<f64>()
        / right_nodes.len() as f64;
    let u_exact = force_n * (l1 / (al_1d.youngs_modulus * area) + l2 / (st_1d.youngs_modulus * area));
    let err_u = (u_fea - u_exact).abs() / u_exact;
    assert_eq!(res_bar.material_regions.len(), 2);
    let reg_al = &res_bar.material_regions[0];
    let reg_st = &res_bar.material_regions[1];
    let fos_al_exact = al_1d.yield_strength / (force_n / area); // 2.76
    let fos_st_exact = st_1d.yield_strength / (force_n / area); // 6.55
    let err_fos_al = (reg_al.min_safety_factor - fos_al_exact).abs() / fos_al_exact;
    let err_fos_st = (reg_st.min_safety_factor - fos_st_exact).abs() / fos_st_exact;
    println!(
        "[Series Bi-Material Bar] u={:.6} mm (exact {:.6} mm, err={:.5}%) | Al FoS={:.4}x (exact {:.4}x) | Steel FoS={:.4}x (exact {:.4}x)",
        u_fea * 1e3,
        u_exact * 1e3,
        err_u * 100.0,
        reg_al.min_safety_factor,
        fos_al_exact,
        reg_st.min_safety_factor,
        fos_st_exact
    );
    assert!(err_u < 1e-6, "Series bar elongation error {:.6}%", err_u * 100.0);
    assert!(err_fos_al < 1e-5, "Al region FoS error {:.6}%", err_fos_al * 100.0);
    assert!(err_fos_st < 1e-5, "Steel region FoS error {:.6}%", err_fos_st * 100.0);
    assert!((res_bar.min_safety_factor - fos_al_exact).abs() / fos_al_exact < 1e-5);

    // 2b. Verify strong steel region under high stress (e.g. bending cantilever with Steel root + Al tip)
    //     is audited against Steel's own yield strength (655 MPa), NEVER base Al's 276 MPa!
    let mut cant = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.20, 0.02, 0.02), 10, 2, 2);
    cant.assign_material_box(
        Vec3::new(-1e-6, -1e-6, -1e-6),
        Vec3::new(0.10, 0.021, 0.021),
        &al,
        st4140.clone(),
    );
    let mut prob_cant = StaticProblem::new(al.clone());
    for ni in cant.select_nodes(|_, p| p.x.abs() < 1e-9) {
        prob_cant.constraints.push(NodeConstraint::fixed_all(ni));
    }
    prob_cant.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: cant.select_faces(|f| (f.centroid.x - 0.20).abs() < 1e-6 && f.normal.x > 0.5),
        total_force: Vec3::new(0.0, -2500.0, 0.0),
    });
    let res_cant = solve_static(&cant, &prob_cant).unwrap();
    // Root bending stress ~ 375 MPa (in Steel_4140, Sy=655 MPa -> FoS ~ 1.75 > 1.0!)
    // Mid-span Al stress ~ 187 MPa (in Al6061_T6, Sy=276 MPa -> FoS ~ 1.47 > 1.0!)
    // Wrong single-material formula would compute 276 / 375 = 0.74 < 1.0!
    assert!(
        res_cant.max_von_mises > al.yield_strength,
        "Expected peak root stress ({:.1} MPa) > Al yield ({:.1} MPa)",
        res_cant.max_von_mises * 1e-6,
        al.yield_strength * 1e-6
    );
    assert!(
        res_cant.min_safety_factor > 1.15,
        "Per-material FoS must evaluate Steel root against 655 MPa and Al tip against 276 MPa, got {:.3}x",
        res_cant.min_safety_factor
    );

    // 2c. Series Bi-Material Thermal Conduction (T_left=100C, T_right=0C):
    //     Exact Q = dT / (L1/(k1*A) + L2/(k2*A)), T_mid = 100 * R2 / (R1 + R2)
    let mut th_bar = ThermalProblem::new(al.clone());
    th_bar.bcs.push(ThermalBC::FixedTemp {
        nodes: bar.select_nodes(|_, p| p.x.abs() < 1e-9),
        temp_c: 100.0,
    });
    th_bar.bcs.push(ThermalBC::FixedTemp {
        nodes: bar.select_nodes(|_, p| (p.x - (l1 + l2)).abs() < 1e-9),
        temp_c: 0.0,
    });
    let res_th = solve_thermal_steady(&bar, &th_bar).unwrap();
    let r1 = l1 / (al.thermal_conductivity * area);
    let r2 = l2 / (st4140.thermal_conductivity * area);
    let q_exact = 100.0 / (r1 + r2);
    let t_mid_exact = 100.0 * r2 / (r1 + r2);
    let mid_nodes = bar.select_nodes(|_, p| (p.x - l1).abs() < 1e-9);
    let t_mid_fea = mid_nodes
        .iter()
        .map(|&ni| res_th.temperatures_c[ni])
        .sum::<f64>()
        / mid_nodes.len() as f64;
    let err_q = (res_th.total_heat_conducted_w - q_exact).abs() / q_exact;
    let err_tmid = (t_mid_fea - t_mid_exact).abs() / t_mid_exact;
    println!(
        "[Series Bi-Material Thermal] Q={:.4} W (exact {:.4} W, err={:.5}%) | T_mid={:.4} C (exact {:.4} C, err={:.5}%)",
        res_th.total_heat_conducted_w,
        q_exact,
        err_q * 100.0,
        t_mid_fea,
        t_mid_exact,
        err_tmid * 100.0
    );
    assert!(err_q < 1e-5, "Series thermal heat flow error {:.6}%", err_q * 100.0);
    assert!(err_tmid < 1e-5, "Series thermal T_mid error {:.6}%", err_tmid * 100.0);

    // -------------------------------------------------------------------------
    // Part 3: End-to-End `.vgt` DSL (`material_region(box=[...], material=Copper_C110)`)
    //         + VTU `MaterialId` + JSON `material_regions` + `wasm_api` + HTML5 + MCP
    // -------------------------------------------------------------------------
    let dsl_mm = r#"model "bimetal_copper_steel_strip" {
  geometry: box(120mm, 4mm, 4mm)
  mesh: hex8(size=2mm)
  material: Steel_304
  material_region(box=[0mm, 2mm, 0mm, 120mm, 4mm, 4mm], material=Copper_C110)
  fix(face="left")
  temp(face="all", value=125C)
  solve: thermo_elastic(ref_temp=25C, safety_factor=2.0)
}"#;
    let exec = execute_spec(parse_dsl(dsl_mm).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::ThermoElastic(_, st) => {
            assert_eq!(st.material_regions.len(), 2);
            let mut vtu_f = vtu_fields_from_static(st);
            vtu_f.cell_scalars.push((
                "MaterialId".into(),
                (0..exec.mesh.num_elements())
                    .map(|ei| exec.mesh.material_index_for_element(ei) as f64)
                    .collect(),
            ));
            let vtu_xml = format_vtu(&exec.mesh, &vtu_f);
            assert!(vtu_xml.contains("Name=\"MaterialId\""));
        }
        _ => panic!("Expected SimulationOutcome::ThermoElastic"),
    }

    let s_json = solve_dsl_json(dsl_mm);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"material_regions\""));
    assert!(s_json.contains("Steel_304") && s_json.contains("Copper_C110"));

    let e_json = eval_dsl_json(dsl_mm);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"material_regions\""));

    let html = export_html_viewer(dsl_mm).unwrap();
    assert!(html.contains("Thermo-Elastic Coupled"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_mm
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":240,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("material_regions") && resp.contains("Copper_C110"));
}

#[test]
fn golden_3d_biot_poroelastic_and_terzaghi_consolidation() {
    use std::f64::consts::PI;
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::structural::NodeConstraint;
    use voigt::thermal::{DarcyBC, PoroelasticProblem, solve_poroelastic};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    // Elastic porous skeleton (sandstone-like: E = 10 GPa, nu = 0.25, Biot alpha_B = 0.8)
    let mut rock = lookup_material("Al6061_T6").unwrap();
    rock.id = "Berea_Sandstone".into();
    rock.youngs_modulus = 10.0e9;
    rock.poissons_ratio = 0.25;
    rock.yield_strength = 40.0e6;
    let alpha_b = 0.8_f64;
    let p0 = 2.0e6_f64; // 2 MPa pore pressure
    let kappa = 1.0e-12_f64;
    let mu_f = 1.0e-3_f64;

    // -------------------------------------------------------------------------
    // Part 1: Steady-State Biot Poroelasticity — 3 Exact Analytical Benchmarks (HEX8 & TET10)
    // -------------------------------------------------------------------------
    let cube_hex = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.10, 0.10, 0.10), 2, 2, 2);
    let cube_tet10 =
        VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(0.10, 0.10, 0.10), 2, 2, 2);
    let eps_v_exact = alpha_b * p0 / rock.bulk_modulus();
    let sigma_tot_clamped_exact = -alpha_b * p0;

    for (label, mesh) in [("HEX8", &cube_hex), ("TET10", &cube_tet10)] {
        let all_nodes: Vec<usize> = (0..mesh.num_nodes()).collect();
        // 1a. Free-expanding pore-pressure cube -> exact volumetric strain eps_v = alpha_B * p0 / K (0.00000%)
        let mut p_free = PoroelasticProblem::new(rock.clone(), kappa, mu_f, alpha_b);
        p_free.darcy.bcs.push(DarcyBC::FixedPressure {
            nodes: all_nodes.clone(),
            pressure_pa: p0,
        });
        let r_free = solve_poroelastic(mesh, &p_free).unwrap();
        let err_ev = (r_free.volumetric_strain_avg - eps_v_exact).abs() / eps_v_exact;
        println!(
            "[Biot Free Cube {label}] eps_v={:.6e} (exact {:.6e}, err={:.5}%) | max_total_VM={:.2e} Pa",
            r_free.volumetric_strain_avg,
            eps_v_exact,
            err_ev * 100.0,
            r_free.max_total_vm_pa
        );
        assert!(err_ev < 1e-6, "{label} free volumetric strain err {:.6}%", err_ev * 100.0);
        assert!(
            r_free.max_total_vm_pa < 1.0,
            "{label} free cube total stress must vanish, got {:.3} Pa",
            r_free.max_total_vm_pa
        );

        // 1b. Fully clamped zero-displacement cube -> exact total compressive stress sigma_total = -alpha_B * p0 (0.00000%)
        let mut p_clamp = PoroelasticProblem::new(rock.clone(), kappa, mu_f, alpha_b);
        p_clamp.darcy.bcs.push(DarcyBC::FixedPressure {
            nodes: all_nodes.clone(),
            pressure_pa: p0,
        });
        p_clamp.structural.fix_nodes(&all_nodes);
        let r_clamp = solve_poroelastic(mesh, &p_clamp).unwrap();
        let err_st =
            (r_clamp.min_total_principal_pa - sigma_tot_clamped_exact).abs() / sigma_tot_clamped_exact.abs();
        println!(
            "[Biot Clamped Cube {label}] sigma_total={:.4} MPa (exact {:.4} MPa, err={:.5}%) | eff_VM={:.2e} Pa",
            r_clamp.min_total_principal_pa * 1e-6,
            sigma_tot_clamped_exact * 1e-6,
            err_st * 100.0,
            r_clamp.static_result.max_von_mises
        );
        assert!(err_st < 1e-6, "{label} clamped total stress err {:.6}%", err_st * 100.0);
        assert!(r_clamp.static_result.max_von_mises < 1e-3);
    }

    // 1c. 1D Laterally Confined Seepage Column with Linear Pressure Gradient p(x) = p0*(1 - x/L):
    //     Exact axial expansion: Delta L = alpha_B * p0 * L / (2 * (lambda + 2*mu))
    let l_col = 0.20_f64;
    let w_col = 0.04_f64;
    let col_hex = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l_col, w_col, w_col), 8, 2, 2);
    let mut p_grad = PoroelasticProblem::new(rock.clone(), kappa, mu_f, alpha_b);
    p_grad.darcy.bcs.push(DarcyBC::FixedPressure {
        nodes: col_hex.select_nodes(|_, p| p.x.abs() < 1e-9),
        pressure_pa: p0,
    });
    p_grad.darcy.bcs.push(DarcyBC::FixedPressure {
        nodes: col_hex.select_nodes(|_, p| (p.x - l_col).abs() < 1e-9),
        pressure_pa: 0.0,
    });
    for ni in col_hex.select_nodes(|_, p| p.x.abs() < 1e-9) {
        p_grad.structural.constraints.push(NodeConstraint::roller_x(ni));
    }
    for ni in col_hex.select_nodes(|_, p| p.y.abs() < 1e-9 || (p.y - w_col).abs() < 1e-9) {
        p_grad.structural.constraints.push(NodeConstraint::roller_y(ni));
    }
    for ni in col_hex.select_nodes(|_, p| p.z.abs() < 1e-9 || (p.z - w_col).abs() < 1e-9) {
        p_grad.structural.constraints.push(NodeConstraint::roller_z(ni));
    }
    let r_grad = solve_poroelastic(&col_hex, &p_grad).unwrap();
    let tip_nodes = col_hex.select_nodes(|_, p| (p.x - l_col).abs() < 1e-9);
    let dl_fea = tip_nodes
        .iter()
        .map(|&ni| r_grad.static_result.displacements[ni].x)
        .sum::<f64>()
        / tip_nodes.len() as f64;
    let m_mod = rock.lame_lambda() + 2.0 * rock.shear_modulus();
    let dl_exact = alpha_b * p0 * l_col / (2.0 * m_mod);
    let err_dl = (dl_fea - dl_exact).abs() / dl_exact;
    println!(
        "[Biot Linear Seepage Column] dL={:.6} mm (exact {:.6} mm, err={:.5}%)",
        dl_fea * 1e3,
        dl_exact * 1e3,
        err_dl * 100.0
    );
    assert!(err_dl < 1e-6, "Linear seepage column dL err {:.6}%", err_dl * 100.0);

    // -------------------------------------------------------------------------
    // Part 2: Terzaghi (1925) 1D Transient Consolidation Curve U(Tv) at Tv = 0.2, 0.5, 1.0
    //   Exact Fourier series: U(Tv) = 1 - (8/pi^2) * sum_{n=0..inf} exp(-((2n+1)*pi/2)^2 * Tv) / (2n+1)^2
    // -------------------------------------------------------------------------
    let terzaghi_u_exact = |tv: f64| -> f64 {
        let mut s = 0.0;
        for n in 0..80 {
            let k = (2 * n + 1) as f64;
            s += (-0.25 * k * k * PI * PI * tv).exp() / (k * k);
        }
        1.0 - (8.0 / (PI * PI)) * s
    };

    let h_soil = 1.0_f64;
    let soil_mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.2, h_soil, 0.2), 1, 20, 1);
    // Choose kappa/mu = 1e-5, S_s = 1e-4 => c_v = 0.1 m^2/s, H_d = 1.0 m => t = 10.0 s corresponds to Tv = 1.0 exact!
    let mut p_cons = PoroelasticProblem::new(rock.clone(), 1.0e-8, 1.0e-3, 1.0);
    p_cons.storage_1_pa = Some(1.0e-4);
    p_cons.duration_s = Some(10.0);
    p_cons.num_steps = 50; // dt = 0.2 s => exact steps at Tv = 0.2 (step 10), 0.5 (step 25), 1.0 (step 50)!
    p_cons.initial_pressure_pa = Some(100_000.0);
    p_cons.drainage_length_m = Some(h_soil);
    // Top face y = H_soil drained (p = 0), bottom y = 0 impermeable (natural Neumann)
    p_cons.darcy.bcs.push(DarcyBC::FixedPressure {
        nodes: soil_mesh.select_nodes(|_, p| (p.y - h_soil).abs() < 1e-9),
        pressure_pa: 0.0,
    });
    for ni in soil_mesh.select_nodes(|_, p| p.y.abs() < 1e-9) {
        p_cons.structural.constraints.push(NodeConstraint::roller_y(ni));
    }
    for ni in soil_mesh.select_nodes(|_, p| p.x.abs() < 1e-9 || (p.x - 0.2).abs() < 1e-9) {
        p_cons.structural.constraints.push(NodeConstraint::roller_x(ni));
    }
    for ni in soil_mesh.select_nodes(|_, p| p.z.abs() < 1e-9 || (p.z - 0.2).abs() < 1e-9) {
        p_cons.structural.constraints.push(NodeConstraint::roller_z(ni));
    }
    let r_cons = solve_poroelastic(&soil_mesh, &p_cons).unwrap();
    for &(step_idx, tv_target) in &[(9usize, 0.2_f64), (24usize, 0.5_f64), (49usize, 1.0_f64)] {
        let rec = &r_cons.consolidation_history[step_idx];
        let u_ex = terzaghi_u_exact(tv_target);
        let err = (rec.consolidation_degree - u_ex).abs() / u_ex;
        println!(
            "[Terzaghi Consolidation Tv={:.1}] U_fea={:.5} (exact {:.5}, err={:.3}%)",
            rec.time_factor_tv,
            rec.consolidation_degree,
            u_ex,
            err * 100.0
        );
        assert!(
            (rec.time_factor_tv - tv_target).abs() < 1e-9,
            "Tv mismatch {} vs {}",
            rec.time_factor_tv,
            tv_target
        );
        assert!(
            err < 0.005,
            "Terzaghi U(Tv={tv_target}) error {:.3}% >= 0.5%",
            err * 100.0
        );
    }

    // -------------------------------------------------------------------------
    // Part 3: End-to-End `.vgt` DSL (`solve: poroelastic(...)`) + WASM + HTML5 + MCP
    // -------------------------------------------------------------------------
    let dsl_poro = r#"model "terzaghi_clay_consolidation" {
  geometry: box(200mm, 1000mm, 200mm)
  mesh: hex8(size=100mm)
  material: Al6061_T6
  fix(face="bottom", axes="y")
  fix(face="left", axes="x")
  fix(face="right", axes="x")
  fix(face="back", axes="z")
  fix(face="front", axes="z")
  fluid_pressure(face="top", pa=0Pa)
  solve: poroelastic(biot_alpha=0.85, permeability=1e-8, viscosity=1e-3, storage=1e-4, duration=10s, steps=20, initial_pressure=100kPa)
}"#;
    let exec = execute_spec(parse_dsl(dsl_poro).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::Poroelastic(pe) => {
            assert!(pe.is_transient);
            assert_eq!(pe.consolidation_history.len(), 20);
            assert!(pe.final_consolidation_degree > 0.90);
        }
        _ => panic!("Expected SimulationOutcome::Poroelastic"),
    }

    let s_json = solve_dsl_json(dsl_poro);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"poroelastic\""));
    assert!(
        s_json.contains("\"final_consolidation_degree\"")
            && s_json.contains("\"consolidation_history\"")
            && s_json.contains("\"biot_alpha\"")
    );

    let e_json = eval_dsl_json(dsl_poro);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"poroelastic\""));

    let html = export_html_viewer(dsl_poro).unwrap();
    assert!(html.contains("3D Terzaghi Consolidation") && html.contains("Pore Pressure"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_poro
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":250,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("poroelastic") && resp.contains("final_consolidation_degree"));
}

#[test]
fn golden_rotordynamics_campbell_critical_speed() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::modal::{CampbellProblem, solve_campbell};
    use voigt::structural::{ElasticFoundation, NodeConstraint};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    // -------------------------------------------------------------------------
    // Part 1: Exact Spin-Softening Benchmark — omega_eff(Omega) = sqrt(omega_0^2 - Omega^2)
    //   Rigid steel block on soft Winkler shear springs in XY (fixed Z), spinning about Z:
    //   f_0 ~ 40 Hz; at Omega = 0.5*omega_0 -> f_eff = f_0 * sqrt(0.75) exact!
    //   Exact 1X critical speed: sqrt(f_0^2 - (RPM/60)^2) = RPM/60 => RPM_c = 60*f_0 / sqrt(2)!
    // -------------------------------------------------------------------------
    let steel = lookup_material("Steel_304").unwrap();
    let block = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.10, 0.10, 0.05), 2, 2, 1);
    let bot_faces = block.select_faces(|f| f.centroid.z.abs() < 1e-6 && f.normal.z < -0.5);
    let mut prob_ss = CampbellProblem::new(steel.clone(), 2, Vec3::new(0.0, 0.0, 1.0), 3000.0);
    prob_ss.origin = Vec3::new(0.05, 0.05, 0.025);
    prob_ss.steps = 6; // 0, 500, 1000, 1500, 2000, 2500, 3000 RPM
    prob_ss.include_stress_stiffening = false;
    prob_ss.include_spin_softening = true;
    // Soft tangential Winkler stiffness kt = 2.5e7 N/m^3 -> f_0 ~ 40 Hz (2400 RPM)
    prob_ss
        .modal
        .foundations
        .push(ElasticFoundation::new(bot_faces, 5.0e9, 2.5e7));
    for ni in 0..block.num_nodes() {
        prob_ss.modal.constraints.push(NodeConstraint::roller_z(ni));
    }
    let res_ss = solve_campbell(&block, &prob_ss).unwrap();
    let f0 = res_ss.speed_points[0].frequencies_hz[0];
    // Verify spin-softening at 1500 RPM (25 Hz < f0)
    let sp_mid = &res_ss.speed_points[3]; // 1500 RPM
    let f_spin_hz = sp_mid.rpm / 60.0;
    let f_eff_exact = (f0 * f0 - f_spin_hz * f_spin_hz).sqrt();
    let f_eff_fea = sp_mid.frequencies_hz[0];
    let err_ss = (f_eff_fea - f_eff_exact).abs() / f_eff_exact;

    let crit_1x = res_ss
        .critical_speeds
        .iter()
        .find(|c| c.mode_index == 1 && c.engine_order == 1)
        .expect("1X critical speed must be detected");
    let rpm_c_exact = 60.0 * f0 / 2.0_f64.sqrt();
    let err_rpm_c = (crit_1x.critical_rpm - rpm_c_exact).abs() / rpm_c_exact;
    println!(
        "[Campbell Spin-Softening] f0={:.3} Hz | @1500 RPM: f_eff={:.4} Hz (exact {:.4} Hz, err={:.4}%) | 1X RPM_c={:.2} (exact {:.2}, err={:.4}%)",
        f0,
        f_eff_fea,
        f_eff_exact,
        err_ss * 100.0,
        crit_1x.critical_rpm,
        rpm_c_exact,
        err_rpm_c * 100.0
    );
    assert!(err_ss < 0.001, "Spin-softening frequency error {:.4}% >= 0.1%", err_ss * 100.0);
    assert!(err_rpm_c < 0.001, "Spin-softening 1X critical RPM error {:.4}% >= 0.1%", err_rpm_c * 100.0);

    // -------------------------------------------------------------------------
    // Part 2: Southwell Rotating Cantilever Blade Centrifugal Stiffening (Al6061_T6)
    //   Blade: L = 200 mm (along +X), width = 12 mm (Y), thickness = 4 mm (Z), spinning about Z
    //   Flapwise mode (Z-bending): f1^2(Omega) = f1^2(0) + alpha_S * (Omega/2pi)^2, alpha_S ~ 1.19!
    // -------------------------------------------------------------------------
    let al = lookup_material("Al6061_T6").unwrap();
    let blade = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.20, 0.012, 0.004), 16, 2, 1);
    let mut prob_blade = CampbellProblem::new(al.clone(), 2, Vec3::new(0.0, 0.0, 1.0), 12_000.0);
    prob_blade.steps = 6; // 0, 2000, 4000, 6000, 8000, 10000, 12000 RPM
    for ni in blade.select_nodes(|_, p| p.x.abs() < 1e-9) {
        prob_blade.modal.constraints.push(NodeConstraint::fixed_all(ni));
    }
    let res_blade = solve_campbell(&blade, &prob_blade).unwrap();
    let f1_0 = res_blade.speed_points[0].frequencies_hz[0];
    let f1_max = res_blade.speed_points.last().unwrap().frequencies_hz[0];
    let omega_max_hz = 12_000.0 / 60.0;
    let alpha_southwell = (f1_max * f1_max - f1_0 * f1_0) / (omega_max_hz * omega_max_hz);
    println!(
        "[Campbell Southwell Blade] f1(0)={:.2} Hz -> f1(12k RPM)={:.2} Hz | Southwell alpha_S={:.4} (classic uniform blade ~1.19)",
        f1_0, f1_max, alpha_southwell
    );
    // Strict monotonic centrifugal stiffening across all speeds
    for w in res_blade.speed_points.windows(2) {
        assert!(
            w[1].frequencies_hz[0] > w[0].frequencies_hz[0],
            "Flapwise blade frequency must monotonically stiffen with RPM: {} -> {}",
            w[0].frequencies_hz[0],
            w[1].frequencies_hz[0]
        );
    }
    assert!(
        alpha_southwell > 1.0 && alpha_southwell < 1.35,
        "Expected Southwell coefficient alpha_S in (1.0, 1.35), got {:.4}",
        alpha_southwell
    );

    // Note: Because alpha_S = 1.1415 > 1.0, flapwise bending outruns 1X and crosses 2X!
    // Verify 2X flapwise critical speed crossing directly against FEA at RPM_c!
    let blade_crit_2x = res_blade
        .critical_speeds
        .iter()
        .find(|c| c.mode_index == 1 && c.engine_order == 2)
        .expect("Blade 2X critical speed expected within 0..12000 RPM");
    let mut prob_chk2 = CampbellProblem::new(al.clone(), 1, Vec3::new(0.0, 0.0, 1.0), blade_crit_2x.critical_rpm);
    prob_chk2.rpm_min = blade_crit_2x.critical_rpm * 0.9999;
    prob_chk2.steps = 2;
    prob_chk2.modal.constraints = prob_blade.modal.constraints.clone();
    let chk2 = solve_campbell(&blade, &prob_chk2).unwrap();
    let f1_at_2x = chk2.speed_points.last().unwrap().frequencies_hz[0];
    let err_2x = (f1_at_2x - 2.0 * blade_crit_2x.critical_rpm / 60.0).abs() / f1_at_2x;
    println!(
        "[Campbell Blade 2X Crossing] RPM_c={:.2} (2X={:.3} Hz) vs direct FEA f1(RPM_c)={:.3} Hz (err={:.4}%)",
        blade_crit_2x.critical_rpm,
        2.0 * blade_crit_2x.critical_rpm / 60.0,
        f1_at_2x,
        err_2x * 100.0
    );
    assert!(
        err_2x < 0.002,
        "2X critical speed verification error {:.4}% >= 0.2%",
        err_2x * 100.0
    );

    // -------------------------------------------------------------------------
    // Part 3: Spinning Cantilever Rotor Shaft (1X Critical Speed + API 617 Margin Alert)
    //   Shaft along +X spinning about its own X axis (axis=[1,0,0]) -> pure 1X crossing!
    //   End-to-End `.vgt` DSL (`solve: campbell(...)`) + WASM + Zero-CDN HTML5 SVG + MCP
    // -------------------------------------------------------------------------
    let shaft = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.25, 0.012, 0.012), 16, 2, 2);
    let mut prob_shaft = CampbellProblem::new(al.clone(), 2, Vec3::new(1.0, 0.0, 0.0), 15_000.0);
    prob_shaft.origin = Vec3::new(0.0, 0.006, 0.006);
    prob_shaft.steps = 6;
    for ni in shaft.select_nodes(|_, p| p.x.abs() < 1e-9) {
        prob_shaft.modal.constraints.push(NodeConstraint::fixed_all(ni));
    }
    let res_shaft = solve_campbell(&shaft, &prob_shaft).unwrap();
    let shaft_crit_1x = res_shaft
        .critical_speeds
        .iter()
        .find(|c| c.mode_index == 1 && c.engine_order == 1)
        .expect("Spinning rotor shaft 1X critical speed expected within 0..15000 RPM");
    let mut prob_s1 = CampbellProblem::new(al.clone(), 1, Vec3::new(1.0, 0.0, 0.0), shaft_crit_1x.critical_rpm);
    prob_s1.origin = prob_shaft.origin;
    prob_s1.rpm_min = shaft_crit_1x.critical_rpm * 0.9999;
    prob_s1.steps = 2;
    prob_s1.modal.constraints = prob_shaft.modal.constraints.clone();
    let chk1 = solve_campbell(&shaft, &prob_s1).unwrap();
    let f1_at_1x = chk1.speed_points.last().unwrap().frequencies_hz[0];
    let err_1x = (f1_at_1x - shaft_crit_1x.critical_rpm / 60.0).abs() / f1_at_1x;
    println!(
        "[Campbell Shaft 1X Crossing] RPM_c={:.2} (1X={:.3} Hz) vs direct FEA f1(RPM_c)={:.3} Hz (err={:.4}%)",
        shaft_crit_1x.critical_rpm,
        shaft_crit_1x.critical_rpm / 60.0,
        f1_at_1x,
        err_1x * 100.0
    );
    assert!(
        err_1x < 0.002,
        "1X critical speed verification error {:.4}% >= 0.2%",
        err_1x * 100.0
    );

    let near_rpm = (shaft_crit_1x.critical_rpm * 1.03).round();
    let safe_rpm = 1200.0;
    let dsl_near = format!(
        r#"model "highspeed_spindle_campbell" {{
  geometry: box(250mm, 12mm, 12mm)
  mesh: hex8(size=12mm)
  material: Al6061_T6
  fix(face="left")
  solve: campbell(axis=[1,0,0], origin=[0mm, 6mm, 6mm], rpm_max=15000, steps=6, modes=2, operating_rpm={near_rpm})
}}"#
    );
    let exec = execute_spec(parse_dsl(&dsl_near).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::Campbell(cb) => {
            assert!(cb.critical_speed_risk, "Expected CRITICAL_SPEED_PROXIMITY within +-15%");
            assert!(cb.min_separation_margin_pct.unwrap_or(100.0) < 15.0);
        }
        _ => panic!("Expected SimulationOutcome::Campbell"),
    }

    let s_json = solve_dsl_json(&dsl_near);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"campbell\""));
    assert!(s_json.contains("\"critical_rpms\"") && s_json.contains("\"speed_points\""));

    let e_near = eval_dsl_json(&dsl_near);
    assert!(e_near.contains("\"ok\":true") && e_near.contains("CRITICAL_SPEED_PROXIMITY"));

    let dsl_safe = dsl_near.replace(&format!("operating_rpm={near_rpm}"), &format!("operating_rpm={safe_rpm}"));
    let e_safe = eval_dsl_json(&dsl_safe);
    assert!(e_safe.contains("\"ok\":true") && !e_safe.contains("CRITICAL_SPEED_PROXIMITY"));

    let html = export_html_viewer(&dsl_near).unwrap();
    assert!(html.contains("Campbell Diagram") && html.contains("1X/2X"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl_near
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":260,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("campbell") && resp.contains("CRITICAL_SPEED_PROXIMITY"));
}

#[test]
fn golden_3d_fickian_diffusion_and_intercalation_stress() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::mcp::handle_mcp_message;
    use voigt::structural::NodeConstraint;
    use voigt::thermal::{DiffusionBC, DiffusionStressProblem, solve_diffusion_stress};
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let al = lookup_material("Al6061_T6").unwrap();
    let e_mod = al.youngs_modulus;
    let nu = al.poissons_ratio;

    // -------------------------------------------------------------------------
    // Part 1: Steady-State Fick's First Law (HEX8 & TET10)
    //   Q_c = D * A * (c_left - c_right) / L
    // -------------------------------------------------------------------------
    let (lx, ly, lz) = (0.10, 0.04, 0.04);
    let d_steady = 2.5e-9;
    let (c_left, c_right) = (1.0, 0.2);
    let q_exact = d_steady * (ly * lz) * (c_left - c_right) / lx;
    let grad_exact = (c_left - c_right) / lx;

    for (label, mesh) in [
        ("HEX8", VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(lx, ly, lz), 5, 2, 2)),
        ("TET10", VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(lx, ly, lz), 4, 2, 2)),
    ] {
        let mut prob = DiffusionStressProblem::new(al.clone(), d_steady, 1.0e-3);
        prob.bcs.push(DiffusionBC::FixedConcentration {
            nodes: mesh.select_nodes(|_, p| p.x < 1e-6),
            value: c_left,
        });
        prob.bcs.push(DiffusionBC::FixedConcentration {
            nodes: mesh.select_nodes(|_, p| (p.x - lx).abs() < 1e-6),
            value: c_right,
        });
        let res = solve_diffusion_stress(&mesh, &prob).unwrap();
        let flux_err = (res.total_flux - q_exact).abs() / q_exact;
        let avg_err = (res.avg_conc - 0.5 * (c_left + c_right)).abs() / (0.5 * (c_left + c_right));
        let grad_err = (res.max_grad - grad_exact).abs() / grad_exact;
        println!(
            "[Fick Steady {label}] Q_c={:.6e} (exact {:.6e}, err={:.5}%) | c_avg={:.6} (err={:.5}%) | grad={:.4} (err={:.5}%)",
            res.total_flux,
            q_exact,
            flux_err * 100.0,
            res.avg_conc,
            avg_err * 100.0,
            res.max_grad,
            grad_err * 100.0
        );
        assert!(flux_err < 1e-4, "Steady Fick flux err {:.5}%", flux_err * 100.0);
        assert!(avg_err < 1e-4, "Steady Fick avg_conc err {:.5}%", avg_err * 100.0);
        assert!(grad_err < 1e-4, "Steady Fick grad err {:.5}%", grad_err * 100.0);
    }

    // -------------------------------------------------------------------------
    // Part 2A: Galvanostatic Constant-Flux Charging — Mass Conservation + Clamped Biaxial DIS
    //   Exact average concentration: c_bar(t) = c_0 + J * t / L
    //   Exact laterally-clamped biaxial stress: sigma_yy = sigma_zz = -E * beta_c * (c - c_ref) / (1 - nu)
    // -------------------------------------------------------------------------
    let l_plate = 0.020; // 20 mm thick slab along x
    let w_plate = 0.010;
    let slab: VolumeMesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l_plate, w_plate, w_plate), 20, 2, 2);
    let d_coeff = 1.0e-6; // D [m^2/s]
    let beta_c = 2.0e-3; // chemical swelling coefficient
    let j_flux = 1.0e-4; // constant inward flux on right face x = L
    let duration = 100.0; // s
    let n_steps = 40usize;

    let mut prob_clamped = DiffusionStressProblem::new(al.clone(), d_coeff, beta_c);
    prob_clamped.duration_s = Some(duration);
    prob_clamped.num_steps = n_steps;
    prob_clamped.bcs.push(DiffusionBC::SpeciesFlux {
        face_indices: slab.select_faces(|f| (f.centroid.x - l_plate).abs() < 1e-6 && f.normal.x > 0.5),
        flux: j_flux,
    });
    // Laterally constrained current collector: u_x=0 at x=0, u_y=0 at y=0,W, u_z=0 at z=0,W
    for n in slab.select_nodes(|_, p| p.x < 1e-6) {
        prob_clamped.structural.constraints.push(NodeConstraint::roller_x(n));
    }
    for n in slab.select_nodes(|_, p| p.y < 1e-6 || (p.y - w_plate).abs() < 1e-6) {
        prob_clamped.structural.constraints.push(NodeConstraint::roller_y(n));
    }
    for n in slab.select_nodes(|_, p| p.z < 1e-6 || (p.z - w_plate).abs() < 1e-6) {
        prob_clamped.structural.constraints.push(NodeConstraint::roller_z(n));
    }

    let res_clamped = solve_diffusion_stress(&slab, &prob_clamped).unwrap();
    // Verify exact mass conservation c_bar(t) = c_0 + J*t/L across 4 checkpoints!
    for &step_idx in &[9usize, 19, 29, 39] {
        let rec = &res_clamped.time_history[step_idx];
        let c_bar_exact = j_flux * rec.time_s / l_plate;
        let mass_err = (rec.avg_conc - c_bar_exact).abs() / c_bar_exact;
        assert!(
            mass_err < 1e-5,
            "Step {} mass conservation err {:.6}%",
            rec.step,
            mass_err * 100.0
        );
    }
    println!(
        "[Fick Galvanostatic Mass Conservation] t={:.0}s: c_bar={:.6} (exact {:.6}, err={:.5}%)",
        duration,
        res_clamped.avg_conc,
        j_flux * duration / l_plate,
        (res_clamped.avg_conc - j_flux * duration / l_plate).abs() / (j_flux * duration / l_plate) * 100.0
    );

    // Exact Fourier series analytical concentration c(x, t) for 1D insulated at x=0, flux J at x=L:
    //   c(x,t) = (J*L/D) * [ D*t/L^2 + (3*(x/L)^2 - 1)/6 - (2/pi^2) sum_{n=1..} ((-1)^n / n^2) exp(-n^2 pi^2 D t / L^2) cos(n pi x / L) ]
    let exact_c_1d = |x: f64, t: f64| -> f64 {
        let tau = d_coeff * t / (l_plate * l_plate);
        let xi = x / l_plate;
        let mut s = 0.0;
        for n in 1..=60 {
            let nf = n as f64;
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            s += (sign / (nf * nf))
                * (-nf * nf * std::f64::consts::PI * std::f64::consts::PI * tau).exp()
                * (nf * std::f64::consts::PI * xi).cos();
        }
        (j_flux * l_plate / d_coeff) * (tau + (3.0 * xi * xi - 1.0) / 6.0 - 2.0 * s / (std::f64::consts::PI * std::f64::consts::PI))
    };
    let c_surf_exact = exact_c_1d(l_plate, duration);
    let right_nodes = slab.select_nodes(|_, p| (p.x - l_plate).abs() < 1e-6);
    let c_surf_fea: f64 =
        right_nodes.iter().map(|&n| res_clamped.concentrations[n]).sum::<f64>() / right_nodes.len() as f64;
    let err_c_surf = (c_surf_fea - c_surf_exact).abs() / c_surf_exact;

    // Evaluate superconvergent centroid stress in the surface element layer (x_c = L - dx/2):
    // In HEX8 linear displacement elements, strain and thermal/chemical strain are identically matched at the element centroid!
    let dx = l_plate / 20.0;
    let x_c = l_plate - 0.5 * dx;
    let c_ec_exact = exact_c_1d(x_c, duration);
    let sig_ec_exact = -e_mod * beta_c * c_ec_exact / (1.0 - nu);
    let mut sig_ec_sum = 0.0;
    let mut ec_cnt = 0usize;
    for (ei, elem) in slab.elements.iter().enumerate() {
        let en = elem.nodes();
        let cx: f64 = en.iter().map(|&n| slab.nodes[n].x).sum::<f64>() / en.len() as f64;
        if (cx - x_c).abs() < 1e-6 {
            sig_ec_sum += res_clamped.final_static.element_stresses[ei].voigt[1];
            ec_cnt += 1;
        }
    }
    let sig_yy_fea = sig_ec_sum / ec_cnt as f64;
    let err_sig_surf = (sig_yy_fea - sig_ec_exact).abs() / sig_ec_exact.abs();
    println!(
        "[Fick Clamped Electrode DIS] c(L,100s)={:.6} (Fourier {:.6}, err={:.4}%) | sigma_yy(x_c)={:.3} MPa (exact {:.3} MPa, err={:.4}%)",
        c_surf_fea,
        c_surf_exact,
        err_c_surf * 100.0,
        sig_yy_fea * 1e-6,
        sig_ec_exact * 1e-6,
        err_sig_surf * 100.0
    );
    assert!(err_c_surf < 0.002, "Surface concentration Fourier err {:.4}%", err_c_surf * 100.0);
    assert!(err_sig_surf < 0.002, "Clamped DIS stress err {:.4}%", err_sig_surf * 100.0);

    // -------------------------------------------------------------------------
    // Part 2B: Symmetric Free-Plate Lithiation Stress (Prussin 1961 / Battery Electrode Plate)
    //   Exact infinite-plate periodic RVE (1:1 aspect-ratio HEX8, symmetric flux J on x=0 & x=L):
    //   Free uniform in-plane expansion eps_yy = eps_zz = beta_c * c_bar(t) with zero net in-plane
    //   force (verified via reaction R_y ~ 0!).
    //   Exact Prussin in-plane stress:
    //     sigma_yy(x,t) = sigma_zz(x,t) = E*beta_c/(1-nu) * (c_bar(t) - c(x,t))
    //   -> Surface in compression (sigma < 0), core in tension (sigma > 0)!
    // -------------------------------------------------------------------------
    let l_thin = 0.012;
    let w_rve = 0.006;
    let t_free = 25.0;
    let c_bar_free = 2.0 * j_flux * t_free / l_thin;
    let u_free_expand = beta_c * c_bar_free * w_rve;
    let free_plate = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l_thin, w_rve, w_rve), 12, 2, 2);
    let mut prob_free = DiffusionStressProblem::new(al.clone(), d_coeff, beta_c);
    prob_free.duration_s = Some(t_free);
    prob_free.num_steps = 16;
    let both_faces = free_plate.select_faces(|f| {
        (f.centroid.x < 1e-6 && f.normal.x < -0.5)
            || ((f.centroid.x - l_thin).abs() < 1e-6 && f.normal.x > 0.5)
    });
    prob_free.bcs.push(DiffusionBC::SpeciesFlux {
        face_indices: both_faces,
        flux: j_flux,
    });
    // Infinite-plate symmetry & free uniform expansion at t_free:
    for n in free_plate.select_nodes(|_, p| (p.x - 0.5 * l_thin).abs() < 1e-6) {
        prob_free.structural.constraints.push(NodeConstraint::roller_x(n));
    }
    for n in free_plate.select_nodes(|_, p| p.y < 1e-6) {
        prob_free.structural.constraints.push(NodeConstraint::roller_y(n));
    }
    for n in free_plate.select_nodes(|_, p| (p.y - w_rve).abs() < 1e-6) {
        prob_free.structural.constraints.push(NodeConstraint::prescribed(
            n,
            [false, true, false],
            [0.0, u_free_expand, 0.0],
        ));
    }
    for n in free_plate.select_nodes(|_, p| p.z < 1e-6) {
        prob_free.structural.constraints.push(NodeConstraint::roller_z(n));
    }
    for n in free_plate.select_nodes(|_, p| (p.z - w_rve).abs() < 1e-6) {
        prob_free.structural.constraints.push(NodeConstraint::prescribed(
            n,
            [false, false, true],
            [0.0, 0.0, u_free_expand],
        ));
    }
    prob_free.structural.reaction_groups.push(voigt::structural::ReactionGroup {
        name: "y_top".into(),
        nodes: free_plate.select_nodes(|_, p| (p.y - w_rve).abs() < 1e-6),
    });
    let res_free = solve_diffusion_stress(&free_plate, &prob_free).unwrap();
    // Verify net in-plane reaction force is zero (true traction-free plate expansion!)
    let ry_net = res_free.final_static.anchor_reactions[0].wrench_6dof()[1].abs();
    assert!(ry_net < 1e-3, "Expected zero net in-plane force on free plate, got R_y={ry_net:.4e} N");

    // Inspect superconvergent element centroids for core (x ~ L/2) & surface (x ~ L - dx/2)
    let dx_f = l_thin / 12.0;
    let mut best_core = (f64::INFINITY, 0usize);
    let mut best_surf = (f64::INFINITY, 0usize);
    let target_core = Vec3::new(0.5 * l_thin - 0.5 * dx_f, 0.5 * w_rve, 0.5 * w_rve);
    let target_surf = Vec3::new(l_thin - 0.5 * dx_f, 0.5 * w_rve, 0.5 * w_rve);
    for (ei, elem) in free_plate.elements.iter().enumerate() {
        let en = elem.nodes();
        let mut c_pos = Vec3::ZERO;
        for &n in en {
            c_pos += free_plate.nodes[n];
        }
        c_pos = c_pos * (1.0 / en.len() as f64);
        let dc = (c_pos - target_core).norm();
        if dc < best_core.0 {
            best_core = (dc, ei);
        }
        let ds = (c_pos - target_surf).norm();
        if ds < best_surf.0 {
            best_surf = (ds, ei);
        }
    }
    let elem_c_avg = |ei: usize| -> f64 {
        let en = free_plate.elements[ei].nodes();
        en.iter().map(|&n| res_free.concentrations[n]).sum::<f64>() / en.len() as f64
    };
    let sig_core_exact = e_mod * beta_c / (1.0 - nu) * (res_free.avg_conc - elem_c_avg(best_core.1));
    let sig_surf_free_exact =
        e_mod * beta_c / (1.0 - nu) * (res_free.avg_conc - elem_c_avg(best_surf.1));
    let sig_core_fea = res_free.final_static.element_stresses[best_core.1].voigt[1];
    let sig_surf_free_fea = res_free.final_static.element_stresses[best_surf.1].voigt[1];
    let err_core = (sig_core_fea - sig_core_exact).abs() / sig_core_exact.abs();
    let err_surf_free = (sig_surf_free_fea - sig_surf_free_exact).abs() / sig_surf_free_exact.abs();
    println!(
        "[Fick Free Plate Prussin DIS] R_y={:.2e} N | Core tension={:.3} MPa (exact {:.3} MPa, err={:.4}%) | Surf comp={:.3} MPa (exact {:.3} MPa, err={:.4}%)",
        ry_net,
        sig_core_fea * 1e-6,
        sig_core_exact * 1e-6,
        err_core * 100.0,
        sig_surf_free_fea * 1e-6,
        sig_surf_free_exact * 1e-6,
        err_surf_free * 100.0
    );
    assert!(sig_core_fea > 0.0 && sig_surf_free_fea < 0.0);
    assert!(err_core < 0.001, "Free plate core tensile DIS err {:.4}%", err_core * 100.0);
    assert!(
        err_surf_free < 0.001,
        "Free plate surface compressive DIS err {:.4}%",
        err_surf_free * 100.0
    );

    // -------------------------------------------------------------------------
    // Part 3: Full-Stack .vgt DSL + DIFFUSION_STRESS_RISK + WASM API + HTML5 + MCP
    // -------------------------------------------------------------------------
    let dsl = r#"model "li_ion_electrode_dis" {
  geometry: box(20mm, 10mm, 10mm)
  mesh: hex8(size=5mm)
  material: Al6061_T6
  fix(face="left", axes="x")
  fix(face="bottom", axes="y")
  fix(face="top", axes="y")
  fix(face="back", axes="z")
  fix(face="front", axes="z")
  species_flux(face="right", flux=2.0e-4)
  solve: diffusion(diffusivity=1.0e-6, swelling=4.0e-3, duration=100s, steps=16, initial=0, ref=0)
}"#;
    let exec = execute_spec(parse_dsl(dsl).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::DiffusionStress(ds) => {
            assert!(ds.is_transient);
            assert!((ds.avg_conc - 1.0).abs() < 1e-4, "Expected avg_conc=1.0, got {}", ds.avg_conc);
            assert!(ds.peak_von_mises_pa > 300e6);
        }
        _ => panic!("Expected SimulationOutcome::DiffusionStress"),
    }

    let s_json = solve_dsl_json(dsl);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"diffusion_stress\""));
    assert!(s_json.contains("\"peak_von_mises_mpa\"") && s_json.contains("\"time_history\""));

    let e_json = eval_dsl_json(dsl);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("DIFFUSION_STRESS_RISK"));

    let html = export_html_viewer(dsl).unwrap();
    assert!(html.contains("Fickian Diffusion"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":270,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("diffusion_stress") && resp.contains("DIFFUSION_STRESS_RISK"));
}

/// Golden Benchmark 48 (v3.6.28): 3D Frictionless Unilateral Augmented Lagrangian Contact
/// (`solve_contact`, Signorini-Kuhn-Tucker complementarity: `g >= 0`, `lambda <= 0`, `lambda * g = 0`).
///
/// Four independent analytical & mechanical verifications:
/// 1. Uniaxial bar with initial gap `g_0` hitting a rigid wall (no-contact vs active-contact two-regime):
///    - Low load (`F < (EA/L) g_0`): `active == 0`, `F_wall == 0`, displacement error `0.00000%`.
///    - High load (`F > (EA/L) g_0`): residual penetration `< 1e-10 m`, exact wall reaction
///      `F_wall = F - (EA/L) g_0` (`< 0.01%`), uniform contact pressure `p = F_wall / A`, and
///      3D global equilibrium residual `< 1e-8`.
/// 2. Cantilever beam hitting a rigid bottom stop (`HEX8` + `TET10` dual-element verification):
///    - Demonstrates bilinear stiffening kink (no contact at low load, active contact at full load),
///      `< 1e-10 m` penetration, and exact match (`< 0.01%`) against direct linear FEA with the
///      active stop nodes constrained to `u_y = -g_0`.
/// 3. Eccentric bending moment on a frictionless rigid plane (`Partial Active Set` & automatic lift-off):
///    - Zero vertical Dirichlet clamps; compressed side enters active set (`p > 0`, `|g| < 1e-10 m`),
///      tension side lifts off (`g > 0`, `lambda == 0`, strictly zero adhesive tension), exact 3D
///      force & moment equilibrium `< 1e-8`.
/// 4. Full-stack `.vgt` DSL (`contact_plane(...)` + `solve: contact(...)`) + `wasm_api` + VTU + HTML5 + MCP.
#[test]
fn golden_3d_unilateral_contact_signorini_al() {
    use voigt::dsl::{SimulationOutcome, execute_spec, parse_dsl};
    use voigt::export::vtu_fields_from_contact;
    use voigt::math::Vec3;
    use voigt::mcp::handle_mcp_message;
    use voigt::mesh::VolumeMesh;
    use voigt::structural::{
        ContactPlane, ContactProblem, NodeConstraint, StaticProblem, StructuralLoad, solve_contact,
        solve_static,
    };
    use voigt::wasm_api::{eval_dsl_json, export_html_viewer, solve_dsl_json};

    let mat = lookup_material("Al6061_T6").unwrap();

    // =========================================================================
    // 1. Uniaxial Bar with Initial Gap g_0 Hitting Rigid Wall (Two Regimes)
    // =========================================================================
    let l = 0.20_f64;
    let w = 0.02_f64;
    let h = 0.02_f64;
    let area = w * h;
    let k_bar = mat.youngs_modulus * area / l;
    let g0 = 2.0e-4_f64; // 0.20 mm initial gap
    let f_crit = k_bar * g0; // 27,560 N

    let bar = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(l, h, w), 8, 2, 2);
    let left_nodes = bar.select_nodes(|_, p| p.x < 1e-9);
    let right_faces = bar.select_faces(|f| f.normal.x > 0.9);
    let right_nodes = bar.select_nodes(|_, p| (p.x - l).abs() < 1e-9);

    // Exact statically-determinate uniaxial roller constraints (free Poisson contraction!)
    let mut bar_constraints = Vec::new();
    for &n in &left_nodes {
        let p = bar.nodes[n];
        let fix_y = p.y.abs() < 1e-9;
        let fix_z = p.z.abs() < 1e-9;
        bar_constraints.push(NodeConstraint::prescribed(
            n,
            [true, fix_y, fix_z],
            [0.0, 0.0, 0.0],
        ));
    }

    // Rigid wall at x = L + g0 with feasible normal (-1, 0, 0) pointing back into the bar
    let wall = ContactPlane::new(Vec3::new(l + g0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0))
        .with_name("rigid_wall");

    // Regime 1A: Low load (free elongation < g0 -> NO CONTACT!)
    let f_low = 10_000.0_f64;
    assert!(f_low < f_crit);
    let mut prob_low = ContactProblem::new(mat.clone());
    prob_low.structural.constraints = bar_constraints.clone();
    prob_low.structural.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: right_faces.clone(),
        total_force: Vec3::new(f_low, 0.0, 0.0),
    });
    prob_low.planes.push(wall.clone());

    let res_low = solve_contact(&bar, &prob_low).unwrap();
    let u_free_exact = f_low / k_bar;
    let u_tip_low = right_nodes
        .iter()
        .map(|&n| res_low.static_result.displacements[n].x)
        .sum::<f64>()
        / right_nodes.len() as f64;
    let err_low = (u_tip_low - u_free_exact).abs() / u_free_exact;
    let gap_low_exact = g0 - u_free_exact;
    let err_gap_low = (res_low.min_gap_m - gap_low_exact).abs() / gap_low_exact;
    println!(
        "[Contact Bar Low Load] active={} | F_wall={:.6} N | u_tip={:.6} mm (exact {:.6} mm, err={:.5}%) | min_gap={:.6} mm (err={:.5}%)",
        res_low.active_contact_nodes,
        res_low.total_contact_force_n,
        u_tip_low * 1e3,
        u_free_exact * 1e3,
        err_low * 100.0,
        res_low.min_gap_m * 1e3,
        err_gap_low * 100.0
    );
    assert!(res_low.converged);
    assert_eq!(res_low.active_contact_nodes, 0);
    assert_eq!(res_low.total_contact_force_n, 0.0);
    assert_eq!(res_low.max_penetration_m, 0.0);
    assert!(err_low < 1e-6, "Low-load free bar error {:.6}% >= 1e-4%", err_low * 100.0);
    assert!(err_gap_low < 1e-6);

    // Regime 1B: High load (free elongation > g0 -> ACTIVE CONTACT!)
    let f_high = 50_000.0_f64;
    assert!(f_high > f_crit);
    let f_wall_exact = f_high - f_crit; // 22,440 N
    let p_wall_exact = f_wall_exact / area; // 56.10 MPa

    let mut prob_high = ContactProblem::new(mat.clone());
    prob_high.structural.constraints = bar_constraints;
    prob_high.structural.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: right_faces,
        total_force: Vec3::new(f_high, 0.0, 0.0),
    });
    prob_high.planes.push(wall);

    let res_high = solve_contact(&bar, &prob_high).unwrap();
    let u_tip_high = right_nodes
        .iter()
        .map(|&n| res_high.static_result.displacements[n].x)
        .sum::<f64>()
        / right_nodes.len() as f64;
    let err_u_high = (u_tip_high - g0).abs() / g0;
    let err_f_wall = (res_high.total_contact_force_n - f_wall_exact).abs() / f_wall_exact;
    let err_p_wall = (res_high.max_contact_pressure_pa - p_wall_exact).abs() / p_wall_exact;
    let eq_err_bar = (res_high.static_result.applied_force_sum
        + res_high.static_result.reaction_force_sum)
        .norm()
        / f_high;
    println!(
        "[Contact Bar High Load] active={}/{} | F_wall={:.4} N (exact {:.4} N, err={:.5}%) | p_max={:.4} MPa (exact {:.4} MPa, err={:.5}%) | pen={:.2e} m | eq={:.2e} | iters={}",
        res_high.active_contact_nodes,
        right_nodes.len(),
        res_high.total_contact_force_n,
        f_wall_exact,
        err_f_wall * 100.0,
        res_high.max_contact_pressure_pa * 1e-6,
        p_wall_exact * 1e-6,
        err_p_wall * 100.0,
        res_high.max_penetration_m,
        eq_err_bar,
        res_high.outer_iterations
    );
    assert!(res_high.converged);
    assert_eq!(res_high.active_contact_nodes, right_nodes.len());
    assert!(res_high.max_penetration_m < 1e-10, "Penetration {:.2e} m >= 1e-10 m", res_high.max_penetration_m);
    assert!(res_high.max_complementarity_err < 1e-8);
    assert!(err_u_high < 1e-6, "Contact bar tip u error {:.6}%", err_u_high * 100.0);
    assert!(err_f_wall < 1e-4, "Wall contact force error {:.5}% >= 0.01%", err_f_wall * 100.0);
    assert!(err_p_wall < 1e-4, "Wall contact pressure error {:.5}% >= 0.01%", err_p_wall * 100.0);
    assert!(eq_err_bar < 1e-8, "Bar static equilibrium error {:.2e} >= 1e-8", eq_err_bar);

    // =========================================================================
    // 2. Cantilever Beam Hitting Rigid Stop (HEX8 + TET10 Dual-Element)
    // =========================================================================
    let bl = 0.16_f64;
    let bw = 0.02_f64;
    let bh = 0.02_f64;
    let f_tip = -2_000.0_f64;
    let hex_beam = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(bl, bh, bw), 8, 2, 2);
    let tet10_beam =
        VolumeMesh::structured_tet10_box(Vec3::ZERO, Vec3::new(bl, bh, bw), 6, 1, 1);

    for (label, bmesh) in [("HEX8", &hex_beam), ("TET10", &tet10_beam)] {
        let root_nodes = bmesh.select_nodes(|_, p| p.x < 1e-9);
        let tip_faces = bmesh.select_faces(|f| f.normal.x > 0.9);
        let root_c: Vec<NodeConstraint> = root_nodes
            .iter()
            .map(|&n| NodeConstraint::fixed_all(n))
            .collect();

        // Free cantilever reference
        let mut free_prob = StaticProblem::new(mat.clone());
        free_prob.constraints = root_c.clone();
        free_prob.loads.push(StructuralLoad::TotalFaceForce {
            face_indices: tip_faces.clone(),
            total_force: Vec3::new(0.0, f_tip, 0.0),
        });
        let free_res = solve_static(bmesh, &free_prob).unwrap();
        let max_down_free = free_res
            .displacements
            .iter()
            .map(|d| -d.y)
            .fold(0.0_f64, f64::max);
        let stop_gap = 0.50 * max_down_free;

        let stop_plane = ContactPlane::new(Vec3::new(0.0, -stop_gap, 0.0), Vec3::new(0.0, 1.0, 0.0))
            .with_name("rigid_stop");

        // Pre-contact low load (0.4 * F_tip -> stays above stop!)
        let mut c_pre = ContactProblem::new(mat.clone());
        c_pre.structural.constraints = root_c.clone();
        c_pre.structural.loads.push(StructuralLoad::TotalFaceForce {
            face_indices: tip_faces.clone(),
            total_force: Vec3::new(0.0, 0.40 * f_tip, 0.0),
        });
        c_pre.planes.push(stop_plane.clone());
        let res_pre = solve_contact(bmesh, &c_pre).unwrap();
        assert!(res_pre.converged);
        assert_eq!(res_pre.active_contact_nodes, 0, "{label} should not touch stop at 0.4*F");
        assert_eq!(res_pre.total_contact_force_n, 0.0);

        // Full load -> hits stop with bilinear stiffening kink!
        let mut c_full = ContactProblem::new(mat.clone());
        c_full.structural.constraints = root_c.clone();
        c_full.structural.loads.push(StructuralLoad::TotalFaceForce {
            face_indices: tip_faces.clone(),
            total_force: Vec3::new(0.0, f_tip, 0.0),
        });
        c_full.planes.push(stop_plane);
        let res_full = solve_contact(bmesh, &c_full).unwrap();
        assert!(res_full.converged, "{label} cantilever contact did not converge");
        assert!(res_full.active_contact_nodes > 0, "{label} cantilever must hit stop");
        assert!(
            res_full.max_penetration_m < 1e-10,
            "{label} penetration {:.2e} m >= 1e-10 m",
            res_full.max_penetration_m
        );
        assert!(res_full.total_contact_force_n > 100.0);

        // Exact statically-indeterminate linear FEA reference: prescribe u_y = -stop_gap on the
        // exact active contact nodes (which lie on y = 0) and verify tip displacement & stop force!
        let mut ref_prob = StaticProblem::new(mat.clone());
        ref_prob.constraints = root_c;
        let mut active_stop_nodes = Vec::new();
        for (ni, &fn_mag) in res_full.nodal_contact_force_n.iter().enumerate() {
            if fn_mag > 0.0 {
                let g0_n = bmesh.nodes[ni].y + stop_gap;
                ref_prob.constraints.push(NodeConstraint::prescribed(
                    ni,
                    [false, true, false],
                    [0.0, -g0_n, 0.0],
                ));
                active_stop_nodes.push(ni);
            }
        }
        ref_prob.loads.push(StructuralLoad::TotalFaceForce {
            face_indices: tip_faces,
            total_force: Vec3::new(0.0, f_tip, 0.0),
        });
        let ref_res = solve_static(bmesh, &ref_prob).unwrap();

        // Compare max displacement & stop vertical reaction (total reaction_y minus root reaction_y)
        let err_disp = (res_full.static_result.max_displacement - ref_res.max_displacement).abs()
            / ref_res.max_displacement;
        let stop_rx_ref = ref_res.reaction_force_sum.y
            - ref_res
                .anchor_reactions
                .iter()
                .map(|a| a.force_n.y)
                .sum::<f64>();
        // Compute exact stop reaction from K*u - f on active_stop_nodes via global balance:
        // In ref_res, reaction_force_sum.y = R_root_y + R_stop_y = -F_tip.
        // Instead compare displacement L2 norm across ALL nodes!
        let mut diff_sq = 0.0;
        let mut ref_sq = 0.0;
        for (dc, dr) in res_full
            .static_result
            .displacements
            .iter()
            .zip(ref_res.displacements.iter())
        {
            diff_sq += (*dc - *dr).norm_sq();
            ref_sq += dr.norm_sq();
        }
        let u_l2_err = (diff_sq / ref_sq.max(1e-30)).sqrt();
        let eq_err_beam = (res_full.static_result.applied_force_sum
            + res_full.static_result.reaction_force_sum)
            .norm()
            / f_tip.abs();
        let _ = stop_rx_ref;
        println!(
            "[Contact Cantilever Stop {label}] free_tip={:.4} mm | stop_gap={:.4} mm | active={} | R_stop={:.2} N | pen={:.2e} m | u_L2_err={:.5}% | max_disp_err={:.5}% | eq={:.2e}",
            max_down_free * 1e3,
            stop_gap * 1e3,
            res_full.active_contact_nodes,
            res_full.total_contact_force_n,
            res_full.max_penetration_m,
            u_l2_err * 100.0,
            err_disp * 100.0,
            eq_err_beam
        );
        assert!(
            u_l2_err < 1e-4,
            "{label} contact vs exact linear FEA L2 error {:.5}% >= 0.01%",
            u_l2_err * 100.0
        );
        assert!(
            err_disp < 1e-4,
            "{label} max displacement error {:.5}% >= 0.01%",
            err_disp * 100.0
        );
        assert!(eq_err_beam < 1e-8);
    }

    // =========================================================================
    // 3. Eccentric Bending Partial Contact & Automatic Lift-Off (Zero Adhesion)
    // =========================================================================
    // Block 0.10 x 0.04 x 0.04 m resting on frictionless rigid plane y = 0 (NO vertical Dirichlet clamps!).
    // Loaded downward at x >= 0.07 m (eccentricity well outside middle-third kern -> left side lifts off!).
    let bx = 0.10_f64;
    let by = 0.04_f64;
    let bz = 0.04_f64;
    let block = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(bx, by, bz), 10, 4, 2);
    let bot_faces = block.select_faces(|f| f.normal.y < -0.9);
    let bot_nodes = block.select_nodes(|_, p| p.y < 1e-9);
    let right_top_faces =
        block.select_faces(|f| f.normal.y > 0.9 && f.centroid.x > 0.059);

    // Only horizontal (x, z) rigid-body stabilization on two bottom right nodes; y is 100% FREE everywhere!
    let mut blk_constraints = Vec::new();
    let pin1 = block.select_nodes(|_, p| (p.x - bx).abs() < 1e-9 && p.y < 1e-9 && p.z < 1e-9);
    let pin2 =
        block.select_nodes(|_, p| (p.x - bx).abs() < 1e-9 && p.y < 1e-9 && (p.z - bz).abs() < 1e-9);
    for &n in &pin1 {
        blk_constraints.push(NodeConstraint::prescribed(
            n,
            [true, false, true],
            [0.0, 0.0, 0.0],
        ));
    }
    for &n in &pin2 {
        blk_constraints.push(NodeConstraint::prescribed(
            n,
            [true, false, false],
            [0.0, 0.0, 0.0],
        ));
    }

    // Apply eccentric downward load (F_down = -4000 N on x in [0.06, 0.10], centroid x = 0.08 m)
    // plus mild peel force (F_up = +300 N on x in [0.00, 0.02], centroid x = 0.01 m):
    // Net downward force = 3700 N with resultant line of action x_res = 0.0857 m in (2*bx/3, bx)
    // (outside middle-third kern -> left side lifts off, inside base -> statically stable!).
    let left_top_faces =
        block.select_faces(|f| f.normal.y > 0.9 && f.centroid.x < 0.021);
    let f_down = -4_000.0_f64;
    let f_up = 300.0_f64;
    let f_net_down = (f_down + f_up).abs(); // 3,700 N

    let mut blk_prob = ContactProblem::new(mat.clone());
    blk_prob.structural.constraints = blk_constraints;
    blk_prob.structural.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: right_top_faces,
        total_force: Vec3::new(0.0, f_down, 0.0),
    });
    blk_prob.structural.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: left_top_faces,
        total_force: Vec3::new(0.0, f_up, 0.0),
    });
    blk_prob.planes.push(
        ContactPlane::new(Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0))
            .with_faces(bot_faces)
            .with_name("rigid_floor"),
    );

    let blk_res = solve_contact(&block, &blk_prob).unwrap();
    let detached_count = blk_res.total_candidate_nodes - blk_res.active_contact_nodes;
    let mut max_lift_m = 0.0_f64;
    let mut min_active_x = f64::INFINITY;
    let mut max_detached_x = f64::NEG_INFINITY;
    for &n in &bot_nodes {
        let lam = blk_res.nodal_lambda_n[n];
        let gap = blk_res.nodal_gap_m[n];
        assert!(lam <= 0.0, "Adhesive tension detected! lambda={lam}");
        if lam < 0.0 {
            assert!(gap.abs() < 1e-10, "Active node gap {:.2e} m not zero", gap);
            min_active_x = min_active_x.min(block.nodes[n].x);
        } else {
            assert!(gap >= -1e-10, "Detached node penetrated! gap={gap}");
            max_lift_m = max_lift_m.max(gap);
            max_detached_x = max_detached_x.max(block.nodes[n].x);
        }
    }
    let err_net_fy = (blk_res.total_contact_force_n - f_net_down).abs() / f_net_down;
    let eq_f_blk = (blk_res.static_result.applied_force_sum
        + blk_res.static_result.reaction_force_sum)
        .norm()
        / f_net_down;
    let m_ext_norm = blk_res.static_result.applied_moment_sum.norm().max(1.0);
    let eq_m_blk = (blk_res.static_result.applied_moment_sum
        + blk_res.static_result.reaction_moment_sum)
        .norm()
        / m_ext_norm;
    println!(
        "[Contact Partial Lift-Off] active={}/{} | detached={} | max_lift={:.5} mm | F_contact={:.4} N (exact {:.4} N, err={:.5}%) | pen={:.2e} m | eq_F={:.2e} | eq_M={:.2e}",
        blk_res.active_contact_nodes,
        blk_res.total_candidate_nodes,
        detached_count,
        max_lift_m * 1e3,
        blk_res.total_contact_force_n,
        f_net_down,
        err_net_fy * 100.0,
        blk_res.max_penetration_m,
        eq_f_blk,
        eq_m_blk
    );
    assert!(blk_res.converged);
    assert!(
        blk_res.active_contact_nodes > 0 && detached_count > 0,
        "Expected partial active set (active={}, detached={})",
        blk_res.active_contact_nodes,
        detached_count
    );
    assert!(max_lift_m > 1e-6, "Expected clear lift-off gap > 1 um, got {max_lift_m:.2e} m");
    assert!(
        min_active_x > max_detached_x - 1e-9,
        "Compressed right side should be active while tension left side detaches"
    );
    assert!(blk_res.max_penetration_m < 1e-10);
    assert!(err_net_fy < 1e-4, "Net vertical contact force error {:.5}%", err_net_fy * 100.0);
    assert!(eq_f_blk < 1e-8, "Block 3D force equilibrium error {:.2e}", eq_f_blk);
    assert!(eq_m_blk < 1e-8, "Block 3D moment equilibrium error {:.2e}", eq_m_blk);

    // =========================================================================
    // 4. Full-Stack `.vgt` DSL + VTU + WASM API + Zero-CDN HTML5 + MCP
    // =========================================================================
    let dsl = r#"model "gap_bumper_contact" {
  geometry: box(200mm, 20mm, 20mm)
  mesh: hex8(size=20mm)
  material: Al6061_T6
  fix(face="left")
  load(face="right", force=[160000N, 0, 0])
  contact_plane(face="right", gap=0.2mm)
  solve: contact(penalty=1000, max_iters=40, tol=1e-11)
}"#;
    let exec = execute_spec(parse_dsl(dsl).unwrap(), None).unwrap();
    match &exec.outcome {
        SimulationOutcome::Contact(ct) => {
            assert!(ct.converged);
            assert!(ct.active_contact_nodes > 0);
            assert!(ct.max_penetration_m < 1e-10);
            assert!(ct.total_contact_force_n > 100_000.0);
            let vtu = vtu_fields_from_contact(ct);
            assert!(vtu.point_scalars.iter().any(|(k, _)| k == "ContactPressure_MPa"));
            assert!(vtu.point_scalars.iter().any(|(k, _)| k == "VonMises_MPa"));
            assert!(vtu.point_vectors.iter().any(|(k, _)| k == "Displacement_m"));
        }
        _ => panic!("Expected SimulationOutcome::Contact"),
    }

    let s_json = solve_dsl_json(dsl);
    assert!(s_json.contains("\"ok\":true") && s_json.contains("\"contact_analysis\""));
    assert!(s_json.contains("\"active_contact_nodes\"") && s_json.contains("\"total_contact_force_n\""));
    assert!(s_json.contains("\"max_contact_pressure_mpa\"") && s_json.contains("\"min_gap_m\""));

    let e_json = eval_dsl_json(dsl);
    assert!(e_json.contains("\"ok\":true") && e_json.contains("\"contact_analysis\""));
    assert!(e_json.contains("CONTACT_STRESS_RISK"));

    let html = export_html_viewer(dsl).unwrap();
    assert!(html.contains("Augmented Lagrangian Contact") && html.contains("Contact Pressure"));
    assert!(!html.contains("https://") && !html.contains("http://"));

    let escaped = dsl
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":280,"method":"tools/call","params":{{"name":"voigt_eval","arguments":{{"dsl":"{escaped}"}}}}}}"#
    );
    let resp = handle_mcp_message(&req).unwrap().to_json_string();
    assert!(!resp.contains("\"isError\":true"));
    assert!(resp.contains("contact_analysis") && resp.contains("CONTACT_STRESS_RISK"));
}
