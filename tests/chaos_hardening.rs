use voigt::dsl::{execute_spec, parse_dsl};
use voigt::element::audit_mesh_quality;
use voigt::error::VoigtError;
use voigt::geometry::TriMesh;
use voigt::json::parse_json;
use voigt::material::lookup_material;
use voigt::math::Vec3;
use voigt::mcp::handle_mcp_message;
use voigt::mesh::{Element, VolumeMesh};
use voigt::modal::{ModalProblem, solve_modal};
use voigt::structural::{NodeConstraint, StaticProblem, StructuralLoad, solve_static};
use voigt::thermal::{ThermalBC, ThermalProblem, solve_thermal_steady};

#[test]
fn chaos_malformed_stl_obj_and_json_zero_panic() {
    // Empty STL
    assert!(matches!(
        TriMesh::from_stl_bytes(&[]),
        Err(VoigtError::Geometry(_))
    ));
    // Binary STL claiming u32::MAX triangles (integer overflow guard)
    let mut overflow_stl = vec![0u8; 84];
    overflow_stl[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        TriMesh::from_stl_bytes(&overflow_stl),
        Err(VoigtError::Geometry(_))
    ));
    // Binary STL with NaN vertex
    let mut nan_stl = vec![0u8; 84 + 50];
    nan_stl[80..84].copy_from_slice(&1u32.to_le_bytes());
    nan_stl[96..100].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(
        TriMesh::from_stl_bytes(&nan_stl),
        Err(VoigtError::Geometry(_))
    ));

    // Malformed OBJ (out-of-range and 0 index)
    assert!(TriMesh::from_obj_str("v 0 0 0\nf 1 2 3\n").is_err());
    assert!(TriMesh::from_obj_str("v 0 0 0\nf 0 1 2\n").is_err());
    assert!(TriMesh::from_obj_str("v 0 0 0\nf -99 -1 -1\n").is_err());

    // Deeply nested JSON (> 128 depth) must return Parse error, never stack overflow
    let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
    assert!(matches!(parse_json(&deep), Err(VoigtError::Parse(_))));
}

#[test]
fn chaos_degenerate_and_inverted_elements_blocked() {
    let mat = lookup_material("Al6061_T6").unwrap();

    // 1. Coplanar zero-volume TET4
    let flat_nodes = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.5, 0.5, 0.0), // z = 0 -> zero volume!
    ];
    let flat_mesh = VolumeMesh::new(flat_nodes, vec![Element::Tet4([0, 1, 2, 3])]);
    assert_eq!(audit_mesh_quality(&flat_mesh).degenerate_elements, 1);
    let mut prob = StaticProblem::new(mat.clone());
    prob.fix_nodes(&[0, 1, 2]);
    assert!(matches!(
        solve_static(&flat_mesh, &prob),
        Err(VoigtError::Mesh(_))
    ));

    // 2. Inverted negative-Jacobian TET4
    let inv_nodes = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0), // swapped 1 and 2 -> negative det(J)
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let inv_mesh = VolumeMesh::new(inv_nodes, vec![Element::Tet4([0, 1, 2, 3])]);
    assert_eq!(audit_mesh_quality(&inv_mesh).degenerate_elements, 1);
    assert!(matches!(
        solve_static(&inv_mesh, &prob),
        Err(VoigtError::Mesh(_))
    ));

    // 3. Collapsed zero-thickness HEX8
    let mut collapsed = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0), 1, 1, 1);
    for p in &mut collapsed.nodes {
        p.z = 0.0;
    }
    assert_eq!(audit_mesh_quality(&collapsed).degenerate_elements, 1);
    let mut prob_h = StaticProblem::new(mat);
    prob_h.fix_nodes(&[0, 1, 2, 3]);
    assert!(matches!(
        solve_static(&collapsed, &prob_h),
        Err(VoigtError::Mesh(_))
    ));
}

#[test]
fn chaos_disconnected_body_and_axis_mechanism_singularity() {
    let mat = lookup_material("Steel_304").unwrap();
    // Build two completely disconnected cubes
    let c1 = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.1, 0.1, 0.1), 1, 1, 1);
    let c2 = VolumeMesh::structured_hex8_box(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.1, 0.1, 0.1), 1, 1, 1);
    let offset = c1.nodes.len();
    let mut nodes = c1.nodes;
    nodes.extend(c2.nodes);
    let mut elems = c1.elements;
    for e in c2.elements {
        if let Element::Hex8(n) = e {
            elems.push(Element::Hex8(n.map(|i| i + offset)));
        }
    }
    let two_bodies = VolumeMesh::new(nodes, elems);

    // Fix ONLY cube #1 -> cube #2 is a floating rigid body!
    let mut prob = StaticProblem::new(mat.clone());
    prob.fix_nodes(&[0, 1, 2, 3]);
    prob.loads.push(StructuralLoad::PointForce {
        node: offset,
        force: Vec3::new(100.0, 0.0, 0.0),
    });
    assert!(matches!(
        solve_static(&two_bodies, &prob),
        Err(VoigtError::SingularMatrix(_))
    ));

    // Single cube with ONLY X and Y constrained (Z completely free to drift!)
    let cube = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.1, 0.1, 0.1), 2, 2, 2);
    let mut prob_zfree = StaticProblem::new(mat);
    for i in cube.select_nodes(|_, p| p.x.abs() < 1e-9) {
        prob_zfree.constraints.push(NodeConstraint {
            node: i,
            mask: [true, true, false],
            values: [0.0, 0.0, 0.0],
        });
    }
    assert!(matches!(
        solve_static(&cube, &prob_zfree),
        Err(VoigtError::SingularMatrix(_))
    ));
}

#[test]
fn chaos_extreme_teranewton_load_and_zero_load() {
    let mat = lookup_material("Ti_6Al_4V").unwrap();
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.5, 0.1, 0.1), 5, 2, 2);
    let fixed = mesh.select_nodes(|_, p| p.x.abs() < 1e-9);
    let tip = mesh.select_faces(|f| (f.centroid.x - 0.5).abs() < 1e-6);

    // 1. Extreme 1e12 N (1 Teranewton) load -> must remain finite & obey equilibrium!
    let mut prob_mega = StaticProblem::new(mat.clone());
    prob_mega.fix_nodes(&fixed);
    prob_mega.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: tip.clone(),
        total_force: Vec3::new(0.0, -1.0e12, 0.0),
    });
    let res_mega = solve_static(&mesh, &prob_mega).unwrap();
    assert!(res_mega.max_von_mises.is_finite() && res_mega.max_von_mises > 1e12);
    assert!(res_mega.min_safety_factor < 1e-3);
    let eq_rel = (res_mega.applied_force_sum + res_mega.reaction_force_sum).norm() / 1.0e12;
    assert!(eq_rel < 1e-8, "Teranewton equilibrium err={eq_rel:.3e}");

    // 2. Zero load -> clean zero displacement, zero stress, finite FoS
    let mut prob_zero = StaticProblem::new(mat);
    prob_zero.fix_nodes(&fixed);
    let res_zero = solve_static(&mesh, &prob_zero).unwrap();
    assert_eq!(res_zero.max_displacement, 0.0);
    assert_eq!(res_zero.max_von_mises, 0.0);
    assert!(res_zero.min_safety_factor >= 900.0);
}

#[test]
fn chaos_material_bounds_and_near_incompressible() {
    let mut bad_mat = lookup_material("PLA").unwrap();
    bad_mat.poissons_ratio = 0.50; // singular bulk modulus
    assert!(bad_mat.validate().is_err());

    bad_mat.poissons_ratio = 0.35;
    bad_mat.youngs_modulus = -10.0;
    assert!(bad_mat.validate().is_err());

    // Near-incompressible elastomer-like nu = 0.495 should still solve cleanly
    let mut rubber = lookup_material("Nylon_PA12").unwrap();
    rubber.poissons_ratio = 0.495;
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.2, 0.1, 0.1), 4, 2, 2);
    let mut prob = StaticProblem::new(rubber);
    prob.fix_nodes(&mesh.select_nodes(|_, p| p.x.abs() < 1e-9));
    prob.loads.push(StructuralLoad::TotalFaceForce {
        face_indices: mesh.select_faces(|f| (f.centroid.x - 0.2).abs() < 1e-6),
        total_force: Vec3::new(100.0, 0.0, 0.0),
    });
    let res = solve_static(&mesh, &prob).unwrap();
    assert!(res.max_von_mises.is_finite() && res.max_displacement > 0.0);
}

#[test]
fn chaos_thermal_modal_dsl_and_mcp_guards() {
    let mat = lookup_material("Copper_C110").unwrap();
    let mesh = VolumeMesh::structured_hex8_box(Vec3::ZERO, Vec3::new(0.1, 0.1, 0.1), 2, 2, 2);

    // Unconstrained thermal (heat flux only, no FixedTemp and no Convection -> singular!)
    let mut th_sing = ThermalProblem::new(mat.clone());
    th_sing.bcs.push(ThermalBC::HeatFlux {
        face_indices: vec![0],
        flux_w_m2: 1000.0,
    });
    assert!(matches!(
        solve_thermal_steady(&mesh, &th_sing),
        Err(VoigtError::SingularMatrix(_))
    ));

    // Negative convection coefficient
    let mut th_neg = ThermalProblem::new(mat.clone());
    th_neg.bcs.push(ThermalBC::Convection {
        face_indices: vec![0],
        h_w_m2k: -25.0,
        ambient_c: 25.0,
    });
    assert!(matches!(
        solve_thermal_steady(&mesh, &th_neg),
        Err(VoigtError::InvalidInput(_))
    ));

    // Modal with all nodes fixed -> 0 free DOFs error
    let mut mod_all = ModalProblem::new(mat, 2);
    let all_nodes: Vec<usize> = (0..mesh.num_nodes()).collect();
    mod_all.fix_nodes(&all_nodes);
    assert!(matches!(
        solve_modal(&mesh, &mod_all),
        Err(VoigtError::InvalidInput(_))
    ));

    // DSL invalid unit & unknown anchor
    assert!(parse_dsl("model \"x\" {\n geometry: box(10lightyears, 1m, 1m)\n}").is_err());
    let bad_anchor = parse_dsl(
        "model \"x\" {\n geometry: box(50mm, 50mm, 50mm)\n mesh: hex8(size=25mm)\n fix(face=\"mars\")\n}",
    )
    .unwrap();
    assert!(execute_spec(bad_anchor, None).is_err());

    // Adversarial MCP inputs
    let parse_err = handle_mcp_message("{broken json").unwrap();
    assert!(parse_err.to_json_string().contains("-32700"));
    let unknown_method =
        handle_mcp_message(r#"{"jsonrpc":"2.0","id":7,"method":"nope/method"}"#).unwrap();
    assert!(unknown_method.to_json_string().contains("-32601"));
    // Notification (no id) returns None
    assert!(
        handle_mcp_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none()
    );
}
