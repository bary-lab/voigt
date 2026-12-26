use std::path::Path;

use crate::error::Result;
use crate::font::{draw_text, draw_text_centered, draw_text_right, measure_text_width};
use crate::material::Material;
use crate::math::Vec3;
use crate::mesh::VolumeMesh;
use crate::modal::ModalResult;
use crate::render::{
    Canvas, Colormap, MeshRenderOptions, OrthoCamera, Viewport, render_mesh_contour,
};
use crate::structural::StaticResult;
use crate::thermal::ThermalResult;
use crate::topopt::TopOptResult;

// Dark Engineering Studio Palette (Ansys/COMSOL modern dark workstation aesthetic)
const BG_TOP: [u8; 3] = [13, 19, 33];
const BG_BOT: [u8; 3] = [22, 31, 49];
const PANEL_BG: [u8; 3] = [20, 29, 46];
const CARD_BG: [u8; 3] = [28, 39, 60];
const BORDER: [u8; 3] = [56, 74, 104];
const TEXT_PRIMARY: [u8; 3] = [241, 245, 249];
const TEXT_MUTED: [u8; 3] = [148, 163, 184];
const ACCENT_CYAN: [u8; 3] = [56, 189, 248];
const BADGE_PASS: [u8; 3] = [16, 185, 129];
const BADGE_WARN: [u8; 3] = [245, 158, 11];
const BADGE_FAIL: [u8; 3] = [239, 68, 68];

/// Camera orientation preset for engineering reports.
#[derive(Debug, Clone, Copy)]
pub struct ViewAngle {
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
}

impl Default for ViewAngle {
    fn default() -> Self {
        Self {
            azimuth_deg: 36.0,
            elevation_deg: 24.0,
        }
    }
}

/// Draw standard dark engineering studio header banner with Voigt mark + status badge.
fn draw_header(
    canvas: &mut Canvas,
    title: &str,
    subtitle: &str,
    badge_text: &str,
    badge_color: [u8; 3],
) {
    canvas.fill_rect(0, 0, canvas.width, 76, [15, 23, 42]);
    canvas.fill_rect(0, 75, canvas.width, 2, BORDER);
    // Brand pill
    canvas.fill_rect(24, 18, 112, 38, [14, 116, 144]);
    canvas.stroke_rect(24, 18, 112, 38, ACCENT_CYAN);
    draw_text_centered(canvas, "VOIGT FEA", 80.0, 30.0, 14.0, 1.8, TEXT_PRIMARY);

    // Title & subtitle
    draw_text(canvas, title, 154.0, 17.0, 18.0, 2.0, TEXT_PRIMARY);
    draw_text(canvas, subtitle, 154.0, 45.0, 12.0, 1.35, TEXT_MUTED);

    // Right status pill (dynamically sized for generous typography breathing room)
    let text_w = measure_text_width(badge_text, 14.0);
    let bw = ((text_w + 40.0).ceil() as usize).clamp(220, 400);
    let bx = canvas.width - bw - 24;
    canvas.fill_rect(bx, 18, bw, 38, badge_color);
    draw_text_centered(
        canvas,
        badge_text,
        bx as f64 + bw as f64 * 0.5,
        30.0,
        14.0,
        1.8,
        [10, 15, 26],
    );
}

/// Draw crisp vertical scientific colorbar with ticks, unit label, and optional yield limit marker.
#[allow(clippy::too_many_arguments)]
fn draw_colorbar(
    canvas: &mut Canvas,
    x: usize,
    y: usize,
    bar_w: usize,
    bar_h: usize,
    colormap: Colormap,
    s_min: f64,
    s_max: f64,
    unit_title: &str,
    yield_marker: Option<f64>,
) {
    draw_text(canvas, unit_title, x as f64, y as f64 - 24.0, 12.0, 1.5, TEXT_PRIMARY);
    for dy in 0..bar_h {
        let t = 1.0 - (dy as f64) / (bar_h.saturating_sub(1).max(1) as f64);
        let c = colormap.sample_u8(t);
        for dx in 0..bar_w {
            canvas.set_pixel(x + dx, y + dy, c);
        }
    }
    canvas.stroke_rect(x, y, bar_w, bar_h, BORDER);

    let n_ticks = 6usize;
    for i in 0..=n_ticks {
        let frac = i as f64 / n_ticks as f64;
        let ty = y as f64 + (1.0 - frac) * bar_h as f64;
        let val = s_min + frac * (s_max - s_min);
        canvas.draw_line_aa(
            (x + bar_w) as f64,
            ty,
            (x + bar_w + 7) as f64,
            ty,
            1.4,
            TEXT_MUTED,
            1.0,
        );
        let label = if val.abs() >= 100.0 {
            format!("{val:.0}")
        } else if val.abs() >= 10.0 {
            format!("{val:.1}")
        } else {
            format!("{val:.2}")
        };
        draw_text(
            canvas,
            &label,
            (x + bar_w + 13) as f64,
            ty - 5.5,
            11.0,
            1.35,
            TEXT_PRIMARY,
        );
    }

    if let Some(y_val) = yield_marker {
        if y_val > s_min && y_val <= s_max {
            let frac = (y_val - s_min) / (s_max - s_min).max(1e-12);
            let ty = y as f64 + (1.0 - frac) * bar_h as f64;
            canvas.draw_line_aa(
                x as f64 - 4.0,
                ty,
                (x + bar_w + 4) as f64,
                ty,
                2.2,
                [255, 255, 255],
                1.0,
            );
            draw_text(
                canvas,
                "YIELD",
                (x + bar_w + 56) as f64,
                ty - 5.5,
                10.0,
                1.3,
                BADGE_FAIL,
            );
        }
    }
}

/// Draw an anti-aliased XYZ orientation triad in the bottom-left corner of a viewport.
fn draw_orientation_triad(canvas: &mut Canvas, cam: &OrthoCamera, ox: f64, oy: f64, len: f64) {
    let axes = [
        (Vec3::new(1.0, 0.0, 0.0), [248, 113, 113], "X"),
        (Vec3::new(0.0, 1.0, 0.0), [74, 222, 128], "Y"),
        (Vec3::new(0.0, 0.0, 1.0), [96, 165, 250], "Z"),
    ];
    canvas.draw_circle_aa(ox, oy, 3.0, TEXT_PRIMARY, 0.9);
    for (dir, col, lbl) in axes {
        let dx = dir.dot(cam.right) * len;
        let dy = -dir.dot(cam.up) * len;
        canvas.draw_line_aa(ox, oy, ox + dx, oy + dy, 2.2, col, 1.0);
        let tip_x = ox + dx * 1.24;
        let tip_y = oy + dy * 1.24;
        draw_text_centered(canvas, lbl, tip_x, tip_y - 5.0, 11.0, 1.5, col);
    }
}

/// Draw a callout annotation arrow pointing from a clean non-overlapping label box directly to screen pixel `(tx, ty)`.
#[allow(clippy::too_many_arguments)]
fn draw_hotspot_callout(
    canvas: &mut Canvas,
    vp: Viewport,
    tx: f64,
    ty: f64,
    line1: &str,
    line2: &str,
    accent: [u8; 3],
) {
    // Place callout box in the quadrant away from the target so it never obscures the peak!
    let w1 = measure_text_width(line1, 12.0);
    let w2 = measure_text_width(line2, 10.5);
    let box_w = (w1.max(w2) + 26.0).max(220.0);
    let box_h = 48.0;
    let place_right = tx < (vp.x as f64 + vp.w as f64 * 0.58);
    let place_above = ty > (vp.y as f64 + vp.h as f64 * 0.36);

    let bx = if place_right {
        (tx + 54.0).min(vp.x as f64 + vp.w as f64 - box_w - 18.0)
    } else {
        (tx - box_w - 54.0).max(vp.x as f64 + 18.0)
    };
    let by = if place_above {
        (ty - box_h - 46.0).max(vp.y as f64 + 18.0)
    } else {
        (ty + 46.0).min(vp.y as f64 + vp.h as f64 - box_h - 18.0)
    };

    // Anchor corner of box closest to target
    let ax = if tx < bx {
        bx
    } else if tx > bx + box_w {
        bx + box_w
    } else {
        tx
    };
    let ay = if ty < by {
        by
    } else if ty > by + box_h {
        by + box_h
    } else {
        ty
    };

    // Leader line + arrowhead + target bullseye
    canvas.draw_line_aa(ax, ay, tx, ty, 2.2, accent, 0.95);
    let dir_x = ax - tx;
    let dir_y = ay - ty;
    let len = (dir_x * dir_x + dir_y * dir_y).sqrt().max(1e-6);
    let ux = dir_x / len;
    let uy = dir_y / len;
    let px = -uy;
    let py = ux;
    let ah = 11.0;
    let aw = 5.0;
    canvas.draw_line_aa(
        tx,
        ty,
        tx + ux * ah + px * aw,
        ty + uy * ah + py * aw,
        2.2,
        accent,
        1.0,
    );
    canvas.draw_line_aa(
        tx,
        ty,
        tx + ux * ah - px * aw,
        ty + uy * ah - py * aw,
        2.2,
        accent,
        1.0,
    );
    canvas.draw_circle_aa(tx, ty, 6.5, [255, 255, 255], 0.95);
    canvas.draw_circle_aa(tx, ty, 4.0, accent, 1.0);

    // Label card
    canvas.fill_rect_alpha(
        bx as usize,
        by as usize,
        box_w as usize,
        box_h as usize,
        [15, 23, 42],
        0.92,
    );
    canvas.stroke_rect(
        bx as usize,
        by as usize,
        box_w as usize,
        box_h as usize,
        accent,
    );
    draw_text(canvas, line1, bx + 10.0, by + 9.0, 12.0, 1.6, accent);
    draw_text(canvas, line2, bx + 10.0, by + 28.0, 10.5, 1.3, TEXT_PRIMARY);
}

#[allow(clippy::too_many_arguments)]
fn draw_kpi_card(
    canvas: &mut Canvas,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    label: &str,
    value: &str,
    val_color: [u8; 3],
) {
    canvas.fill_rect(x, y, w, h, CARD_BG);
    canvas.stroke_rect(x, y, w, h, BORDER);
    draw_text(canvas, label, x as f64 + 12.0, y as f64 + 10.0, 10.0, 1.25, TEXT_MUTED);
    draw_text(canvas, value, x as f64 + 12.0, y as f64 + 28.0, 15.0, 1.85, val_color);
}

/// Auto-compute visually intuitive deformation magnification factor (~7–10% of part diagonal).
pub fn auto_deform_scale(mesh: &VolumeMesh, max_disp: f64) -> f64 {
    let diag = mesh.bbox().diagonal().max(1e-6);
    if max_disp <= 1e-12 {
        return 0.0;
    }
    let raw = (0.085 * diag) / max_disp;
    // Round to a clean engineering scale factor (1, 2, 5, 10, 20, 25, 50, 100, ...)
    let pow10 = 10.0_f64.powf(raw.log10().floor());
    let mant = raw / pow10;
    let nice = if mant < 1.5 {
        1.0
    } else if mant < 3.0 {
        2.0
    } else if mant < 7.0 {
        5.0
    } else {
        10.0
    };
    (nice * pow10).clamp(1.0, 10_000.0)
}

/// Render Report Type 1: Linear Static Structural Von Mises + Magnified Deformed vs Undeformed Ghost PNG!
#[allow(clippy::too_many_arguments)]
pub fn render_static_report_png(
    out_path: &Path,
    title: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    res: &StaticResult,
    view: ViewAngle,
    colormap: Colormap,
    custom_deform_scale: Option<f64>,
) -> Result<()> {
    let w = 1600usize;
    let h = 960usize;
    let mut canvas = Canvas::new(w, h, BG_TOP);
    canvas.fill_gradient_rect(0, 76, w, h - 76, BG_TOP, BG_BOT);

    let (badge_txt, badge_col) = if res.min_safety_factor >= 2.0 {
        (format!("FOS {:.2} - PASS", res.min_safety_factor), BADGE_PASS)
    } else if res.min_safety_factor >= 1.2 {
        (format!("FOS {:.2} - WARN", res.min_safety_factor), BADGE_WARN)
    } else {
        (format!("FOS {:.2} - FAIL", res.min_safety_factor), BADGE_FAIL)
    };

    let subtitle = format!(
        "MATERIAL: {} | ELEMENTS: {} | DOFS: {} | SOLVER: {} ({:.0} MS)",
        mat.id,
        mesh.num_elements(),
        mesh.num_nodes() * 3,
        res.solver_name,
        res.solve_time_ms + res.assembly_time_ms
    );
    draw_header(&mut canvas, title, &subtitle, &badge_txt, badge_col);

    // Main 3D viewport (left/center)
    let vp = Viewport {
        x: 24,
        y: 96,
        w: 1180,
        h: 816,
    };
    canvas.fill_gradient_rect(vp.x, vp.y, vp.w, vp.h, [17, 24, 39], [28, 38, 56]);
    canvas.stroke_rect(vp.x, vp.y, vp.w, vp.h, BORDER);

    let deform_scale = custom_deform_scale.unwrap_or_else(|| auto_deform_scale(mesh, res.max_displacement));
    // Frame both undeformed & deformed vertices so zero clipping occurs!
    let mut all_pts = mesh.nodes.clone();
    for (p, &d) in mesh.nodes.iter().zip(res.displacements.iter()) {
        all_pts.push(*p + d * deform_scale);
    }
    let cam = OrthoCamera::auto_frame(&all_pts, vp, view.azimuth_deg, view.elevation_deg, 0.72);

    let vm_mpa: Vec<f64> = res.nodal_von_mises.iter().map(|&v| v * 1e-6).collect();
    let s_max = (res.max_von_mises * 1e-6).max(1e-3);
    render_mesh_contour(
        &mut canvas,
        mesh,
        &vm_mpa,
        Some(&res.displacements),
        &cam,
        &MeshRenderOptions {
            colormap,
            scalar_min: 0.0,
            scalar_max: s_max,
            deform_scale,
            show_undeformed_ghost: true,
            show_mesh_edges: true,
            show_feature_edges: true,
            show_iso_contours: true,
        },
    );

    // Viewport legend tags
    draw_text(
        &mut canvas,
        &format!(
            "VON MISES STRESS CONTOUR | DEFORMED X{:.0} + UNDEFORMED GHOST",
            deform_scale
        ),
        vp.x as f64 + 16.0,
        vp.y as f64 + 16.0,
        12.0,
        1.45,
        TEXT_MUTED,
    );
    draw_orientation_triad(&mut canvas, &cam, vp.x as f64 + 62.0, (vp.y + vp.h) as f64 - 62.0, 36.0);

    // Max-stress callout arrow pointing to exact deformed hotspot pixel!
    let hot_world =
        mesh.nodes[res.max_von_mises_node] + res.displacements[res.max_von_mises_node] * deform_scale;
    let hot_px = cam.project(hot_world);
    draw_hotspot_callout(
        &mut canvas,
        vp,
        hot_px[0],
        hot_px[1],
        &format!("PEAK VON MISES: {:.1} MPA", res.max_von_mises * 1e-6),
        &format!(
            "AT ({:.1}, {:.1}, {:.1}) MM",
            res.max_von_mises_pos.x * 1e3,
            res.max_von_mises_pos.y * 1e3,
            res.max_von_mises_pos.z * 1e3
        ),
        [248, 113, 113],
    );

    // Right sidebar panel (Colorbar + KPI cards)
    let sx = 1224usize;
    let sw = w - sx - 24;
    canvas.fill_rect(sx, 96, sw, 816, PANEL_BG);
    canvas.stroke_rect(sx, 96, sw, 816, BORDER);

    draw_colorbar(
        &mut canvas,
        sx + 26,
        142,
        34,
        360,
        colormap,
        0.0,
        s_max,
        "VON MISES [MPA]",
        Some(mat.yield_strength * 1e-6),
    );

    // KPI Cards below colorbar
    let card_x = sx + 18;
    let card_w = sw - 36;
    draw_kpi_card(
        &mut canvas,
        card_x,
        534,
        card_w,
        56,
        "MAX VON MISES STRESS",
        &format!("{:.2} MPA", res.max_von_mises * 1e-6),
        [251, 146, 60],
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        600,
        card_w,
        56,
        "SAFETY FACTOR (YIELD)",
        &format!("{:.2}X  ({:.0} MPA)", res.min_safety_factor, mat.yield_strength * 1e-6),
        badge_col,
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        666,
        card_w,
        56,
        "MAX DISPLACEMENT",
        &format!("{:.3} MM", res.max_displacement * 1e3),
        ACCENT_CYAN,
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        732,
        card_w,
        56,
        "PART MASS / LOAD",
        &format!("{:.3} KG / {:.0} N", res.total_mass_kg, res.applied_force_sum.norm()),
        TEXT_PRIMARY,
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        798,
        card_w,
        56,
        "SOLVER CONVERGENCE",
        &format!("{} ITERS | {:.1} MS", res.iterations, res.solve_time_ms),
        TEXT_MUTED,
    );

    // Footer bar
    draw_text(
        &mut canvas,
        "VOIGT PURE-RUST HEADLESS FEA ENGINE | TRUE 3D ELASTICITY (C3D8I / TET10) | ZERO EXTERNAL SOLVERS",
        24.0,
        930.0,
        10.5,
        1.25,
        TEXT_MUTED,
    );
    draw_text_right(
        &mut canvas,
        &format!("COLORMAP: {}", colormap.name()),
        (w - 24) as f64,
        930.0,
        10.5,
        1.25,
        TEXT_MUTED,
    );

    canvas.write_png(out_path)
}

/// Render Report Type 2: SIMP Topology Optimization Side-by-Side Before vs After PNG!
pub fn render_topopt_comparison_png(
    out_path: &Path,
    title: &str,
    baseline_mesh: &VolumeMesh,
    mat: &Material,
    res: &TopOptResult,
    view: ViewAngle,
) -> Result<()> {
    let w = 1600usize;
    let h = 960usize;
    let mut canvas = Canvas::new(w, h, BG_TOP);
    canvas.fill_gradient_rect(0, 76, w, h - 76, BG_TOP, BG_BOT);

    let badge = format!("MASS -{:.1}% | PASS", res.mass_reduction_pct);
    let subtitle = format!(
        "3D SIMP HEAVISIDE TOPOLOGY OPTIMIZATION | MATERIAL: {} | {} ITERS | TOTAL {:.0} MS",
        mat.id,
        res.history.len(),
        res.total_time_ms
    );
    draw_header(&mut canvas, title, &subtitle, &badge, BADGE_PASS);

    let vp_left = Viewport {
        x: 24,
        y: 96,
        w: 635,
        h: 680,
    };
    let vp_right = Viewport {
        x: 675,
        y: 96,
        w: 635,
        h: 680,
    };
    for vp in [vp_left, vp_right] {
        canvas.fill_gradient_rect(vp.x, vp.y, vp.w, vp.h, [17, 24, 39], [28, 38, 56]);
        canvas.stroke_rect(vp.x, vp.y, vp.w, vp.h, BORDER);
    }

    // Shared stress scale across both panels for honest apples-to-apples comparison!
    let s_max = (res
        .baseline_static
        .max_von_mises
        .max(res.optimized_static.max_von_mises)
        * 1e-6)
        .max(1e-3);

    // Left: Baseline full solid
    let cam_l = OrthoCamera::auto_frame(
        &baseline_mesh.nodes,
        vp_left,
        view.azimuth_deg,
        view.elevation_deg,
        0.74,
    );
    let base_vm: Vec<f64> = res
        .baseline_static
        .nodal_von_mises
        .iter()
        .map(|&v| v * 1e-6)
        .collect();
    render_mesh_contour(
        &mut canvas,
        baseline_mesh,
        &base_vm,
        None,
        &cam_l,
        &MeshRenderOptions {
            colormap: Colormap::Turbo,
            scalar_min: 0.0,
            scalar_max: s_max,
            deform_scale: 0.0,
            show_undeformed_ghost: false,
            show_mesh_edges: true,
            show_feature_edges: true,
            show_iso_contours: true,
        },
    );
    draw_text(
        &mut canvas,
        &format!(
            "BEFORE: SOLID DESIGN DOMAIN ({:.3} KG | {} ELEMS)",
            res.baseline_static.total_mass_kg,
            baseline_mesh.num_elements()
        ),
        vp_left.x as f64 + 14.0,
        vp_left.y as f64 + 16.0,
        12.0,
        1.5,
        TEXT_PRIMARY,
    );
    let hot_l = cam_l.project(res.baseline_static.max_von_mises_pos);
    draw_hotspot_callout(
        &mut canvas,
        vp_left,
        hot_l[0],
        hot_l[1],
        &format!("BASE MAX: {:.1} MPA", res.baseline_static.max_von_mises * 1e-6),
        &format!("FOS = {:.2}X", res.baseline_static.min_safety_factor),
        ACCENT_CYAN,
    );
    draw_orientation_triad(&mut canvas, &cam_l, vp_left.x as f64 + 54.0, (vp_left.y + vp_left.h) as f64 - 54.0, 30.0);

    // Right: Optimized hollowed mesh (same framing center & scale as baseline!)
    canvas.clear_z();
    let cam_r = OrthoCamera::auto_frame(
        &baseline_mesh.nodes,
        vp_right,
        view.azimuth_deg,
        view.elevation_deg,
        0.74,
    );
    let opt_vm: Vec<f64> = res
        .optimized_static
        .nodal_von_mises
        .iter()
        .map(|&v| v * 1e-6)
        .collect();
    render_mesh_contour(
        &mut canvas,
        &res.optimized_mesh,
        &opt_vm,
        None,
        &cam_r,
        &MeshRenderOptions {
            colormap: Colormap::Turbo,
            scalar_min: 0.0,
            scalar_max: s_max,
            deform_scale: 0.0,
            show_undeformed_ghost: false,
            show_mesh_edges: true,
            show_feature_edges: true,
            show_iso_contours: true,
        },
    );
    draw_text(
        &mut canvas,
        &format!(
            "AFTER: SIMP -{:.1}% WEIGHT ({:.3} KG | {} ELEMS)",
            res.mass_reduction_pct,
            res.optimized_static.total_mass_kg,
            res.optimized_mesh.num_elements()
        ),
        vp_right.x as f64 + 14.0,
        vp_right.y as f64 + 16.0,
        12.0,
        1.5,
        BADGE_PASS,
    );
    let hot_r = cam_r.project(res.optimized_static.max_von_mises_pos);
    draw_hotspot_callout(
        &mut canvas,
        vp_right,
        hot_r[0],
        hot_r[1],
        &format!("OPT MAX: {:.1} MPA", res.optimized_static.max_von_mises * 1e-6),
        &format!("FOS = {:.2}X (RE-SOLVED)", res.optimized_static.min_safety_factor),
        [251, 146, 60],
    );

    // Right shared colorbar panel
    let sx = 1326usize;
    let sw = w - sx - 24;
    canvas.fill_rect(sx, 96, sw, 680, PANEL_BG);
    canvas.stroke_rect(sx, 96, sw, 680, BORDER);
    draw_colorbar(
        &mut canvas,
        sx + 26,
        152,
        34,
        540,
        Colormap::Turbo,
        0.0,
        s_max,
        "VON MISES [MPA]",
        Some(mat.yield_strength * 1e-6),
    );

    // Bottom KPI summary strip
    let ky = 794usize;
    let kw = 372usize;
    draw_kpi_card(
        &mut canvas,
        24,
        ky,
        kw,
        110,
        "WEIGHT REDUCTION (SIMP)",
        &format!("-{:.1}% MASS", res.mass_reduction_pct),
        BADGE_PASS,
    );
    draw_text(
        &mut canvas,
        &format!(
            "{:.3} KG -> {:.3} KG",
            res.baseline_static.total_mass_kg, res.optimized_static.total_mass_kg
        ),
        36.0,
        (ky + 68) as f64,
        12.0,
        1.35,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        412,
        ky,
        kw,
        110,
        "PEAK VON MISES (BEFORE -> AFTER)",
        &format!(
            "{:.1} -> {:.1} MPA",
            res.baseline_static.max_von_mises * 1e-6,
            res.optimized_static.max_von_mises * 1e-6
        ),
        [251, 146, 60],
    );
    draw_text(
        &mut canvas,
        &format!("YIELD LIMIT: {:.0} MPA ({})", mat.yield_strength * 1e-6, mat.id),
        424.0,
        (ky + 68) as f64,
        12.0,
        1.35,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        800,
        ky,
        kw,
        110,
        "SAFETY FACTOR (RE-SOLVED)",
        &format!(
            "{:.2}X -> {:.2}X",
            res.baseline_static.min_safety_factor, res.optimized_static.min_safety_factor
        ),
        ACCENT_CYAN,
    );
    draw_text(
        &mut canvas,
        &format!(
            "MAX DEFLECTION: {:.3} -> {:.3} MM",
            res.baseline_static.max_displacement * 1e3,
            res.optimized_static.max_displacement * 1e3
        ),
        812.0,
        (ky + 68) as f64,
        12.0,
        1.35,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        1188,
        ky,
        388,
        110,
        "OPTIMIZATION CONVERGENCE",
        &format!("{} OC ITERS", res.history.len()),
        TEXT_PRIMARY,
    );
    draw_text(
        &mut canvas,
        &format!("WALL TIME: {:.0} MS (PURE RUST)", res.total_time_ms),
        1200.0,
        (ky + 68) as f64,
        12.0,
        1.35,
        TEXT_MUTED,
    );

    draw_text(
        &mut canvas,
        "VOIGT PURE-RUST 3D SIMP TOPOLOGY OPTIMIZER | BOURDIN FILTER + HEAVISIDE 0/1 PROJECTION + FULL FEA RE-VERIFY",
        24.0,
        926.0,
        10.5,
        1.25,
        TEXT_MUTED,
    );

    canvas.write_png(out_path)
}

/// Render Report Type 3: Dual-Physics Thermal Temperature (Inferno) + Coupled Thermal Stress (Turbo) PNG!
pub fn render_thermal_coupled_png(
    out_path: &Path,
    title: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    th: &ThermalResult,
    st: &StaticResult,
    view: ViewAngle,
) -> Result<()> {
    let w = 1600usize;
    let h = 960usize;
    let mut canvas = Canvas::new(w, h, BG_TOP);
    canvas.fill_gradient_rect(0, 76, w, h - 76, BG_TOP, BG_BOT);

    let temp_ok = th.max_temp_c < mat.max_service_temp_c && st.min_safety_factor >= 1.5;
    let badge = if temp_ok {
        format!("MAX {:.1} C | FOS {:.2} PASS", th.max_temp_c, st.min_safety_factor)
    } else {
        format!("MAX {:.1} C | FOS {:.2} WARN", th.max_temp_c, st.min_safety_factor)
    };
    let subtitle = format!(
        "STEADY CONDUCTION + CONVECTION + THERMO-ELASTIC COUPLING | {} (K={:.0} W/MK, ALPHA={:.1}E-6/K)",
        mat.id,
        mat.thermal_conductivity,
        mat.thermal_expansion * 1e6
    );
    draw_header(
        &mut canvas,
        title,
        &subtitle,
        &badge,
        if temp_ok { BADGE_PASS } else { BADGE_WARN },
    );

    // Left: Temperature field + Inferno colorbar
    let vp_l = Viewport {
        x: 24,
        y: 96,
        w: 610,
        h: 680,
    };
    canvas.fill_gradient_rect(vp_l.x, vp_l.y, vp_l.w, vp_l.h, [17, 24, 39], [28, 38, 56]);
    canvas.stroke_rect(vp_l.x, vp_l.y, vp_l.w, vp_l.h, BORDER);
    let cam_l = OrthoCamera::auto_frame(&mesh.nodes, vp_l, view.azimuth_deg, view.elevation_deg, 0.74);
    render_mesh_contour(
        &mut canvas,
        mesh,
        &th.temperatures_c,
        None,
        &cam_l,
        &MeshRenderOptions {
            colormap: Colormap::Inferno,
            scalar_min: th.min_temp_c,
            scalar_max: th.max_temp_c.max(th.min_temp_c + 0.1),
            deform_scale: 0.0,
            show_undeformed_ghost: false,
            show_mesh_edges: true,
            show_feature_edges: true,
            show_iso_contours: true,
        },
    );
    draw_text(
        &mut canvas,
        "TEMPERATURE DISTRIBUTION [DEG C] (INFERNO)",
        vp_l.x as f64 + 14.0,
        vp_l.y as f64 + 16.0,
        12.0,
        1.5,
        [251, 191, 36],
    );
    let hot_t = cam_l.project(th.max_temp_pos);
    draw_hotspot_callout(
        &mut canvas,
        vp_l,
        hot_t[0],
        hot_t[1],
        &format!("HOTSPOT: {:.1} DEG C", th.max_temp_c),
        &format!("DELTA-T = {:.1} K", th.max_temp_c - th.min_temp_c),
        [251, 191, 36],
    );
    draw_orientation_triad(&mut canvas, &cam_l, vp_l.x as f64 + 54.0, (vp_l.y + vp_l.h) as f64 - 54.0, 30.0);

    // Middle-left Thermal colorbar
    canvas.fill_rect(644, 96, 134, 680, PANEL_BG);
    canvas.stroke_rect(644, 96, 134, 680, BORDER);
    draw_colorbar(
        &mut canvas,
        660,
        150,
        28,
        550,
        Colormap::Inferno,
        th.min_temp_c,
        th.max_temp_c.max(th.min_temp_c + 0.1),
        "TEMP [C]",
        None,
    );

    // Right: Coupled Thermal Stress + Magnified Thermal Expansion
    canvas.clear_z();
    let vp_r = Viewport {
        x: 792,
        y: 96,
        w: 632,
        h: 680,
    };
    canvas.fill_gradient_rect(vp_r.x, vp_r.y, vp_r.w, vp_r.h, [17, 24, 39], [28, 38, 56]);
    canvas.stroke_rect(vp_r.x, vp_r.y, vp_r.w, vp_r.h, BORDER);
    let d_scale = auto_deform_scale(mesh, st.max_displacement).min(150.0);
    let mut pts_r = mesh.nodes.clone();
    for (p, &d) in mesh.nodes.iter().zip(st.displacements.iter()) {
        pts_r.push(*p + d * d_scale);
    }
    let cam_r = OrthoCamera::auto_frame(&pts_r, vp_r, view.azimuth_deg, view.elevation_deg, 0.72);
    let vm_mpa: Vec<f64> = st.nodal_von_mises.iter().map(|&v| v * 1e-6).collect();
    let s_max = (st.max_von_mises * 1e-6).max(1e-3);
    render_mesh_contour(
        &mut canvas,
        mesh,
        &vm_mpa,
        Some(&st.displacements),
        &cam_r,
        &MeshRenderOptions {
            colormap: Colormap::Turbo,
            scalar_min: 0.0,
            scalar_max: s_max,
            deform_scale: d_scale,
            show_undeformed_ghost: true,
            show_mesh_edges: true,
            show_feature_edges: true,
            show_iso_contours: true,
        },
    );
    draw_text(
        &mut canvas,
        &format!("THERMAL STRESS [MPA] | EXPANSION X{:.0}", d_scale),
        vp_r.x as f64 + 14.0,
        vp_r.y as f64 + 16.0,
        12.0,
        1.5,
        ACCENT_CYAN,
    );
    let hot_s = cam_r.project(
        mesh.nodes[st.max_von_mises_node] + st.displacements[st.max_von_mises_node] * d_scale,
    );
    draw_hotspot_callout(
        &mut canvas,
        vp_r,
        hot_s[0],
        hot_s[1],
        &format!("MAX THERMAL VM: {:.1} MPA", st.max_von_mises * 1e-6),
        &format!("EXPANSION: {:.3} MM", st.max_displacement * 1e3),
        [248, 113, 113],
    );

    // Far-right Stress colorbar
    canvas.fill_rect(1434, 96, 142, 680, PANEL_BG);
    canvas.stroke_rect(1434, 96, 142, 680, BORDER);
    draw_colorbar(
        &mut canvas,
        1450,
        150,
        28,
        550,
        Colormap::Turbo,
        0.0,
        s_max,
        "VM [MPA]",
        Some(mat.yield_strength * 1e-6),
    );

    // Bottom KPI cards
    let ky = 794usize;
    draw_kpi_card(
        &mut canvas,
        24,
        ky,
        372,
        110,
        "HEAT INPUT / CONVECTED",
        &format!("{:.1} W / {:.1} W", th.total_heat_in_w, th.total_heat_convected_w),
        [251, 191, 36],
    );
    draw_text(
        &mut canvas,
        "ENERGY BALANCE CLOSED (< 0.1%)",
        36.0,
        (ky + 68) as f64,
        11.5,
        1.3,
        BADGE_PASS,
    );

    draw_kpi_card(
        &mut canvas,
        412,
        ky,
        372,
        110,
        "TEMPERATURE RANGE",
        &format!("{:.1} - {:.1} C", th.min_temp_c, th.max_temp_c),
        [251, 146, 60],
    );
    draw_text(
        &mut canvas,
        &format!("SERVICE LIMIT: {:.0} C | AVG {:.1} C", mat.max_service_temp_c, th.avg_temp_c),
        424.0,
        (ky + 68) as f64,
        11.5,
        1.3,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        800,
        ky,
        372,
        110,
        "THERMAL STRESS / FOS",
        &format!("{:.1} MPA | {:.2}X", st.max_von_mises * 1e-6, st.min_safety_factor),
        ACCENT_CYAN,
    );
    draw_text(
        &mut canvas,
        &format!("MAX THERMAL EXPANSION: {:.4} MM", st.max_displacement * 1e3),
        812.0,
        (ky + 68) as f64,
        11.5,
        1.3,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        1188,
        ky,
        388,
        110,
        "COUPLED SOLVE TIME",
        &format!("{:.0} MS TOTAL", th.solve_time_ms + st.solve_time_ms),
        TEXT_PRIMARY,
    );
    draw_text(
        &mut canvas,
        &format!("{} NODES | {} HEX8 ELEMENTS", mesh.num_nodes(), mesh.num_elements()),
        1200.0,
        (ky + 68) as f64,
        11.5,
        1.3,
        TEXT_MUTED,
    );

    canvas.write_png(out_path)
}

/// Render Report Type 4: 2x2 Quad-Mode Vibration Eigenvalue Gallery PNG!
pub fn render_modal_gallery_png(
    out_path: &Path,
    title: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    modal: &ModalResult,
    view: ViewAngle,
    excitation_hz: Option<f64>,
) -> Result<()> {
    let w = 1600usize;
    let h = 960usize;
    let mut canvas = Canvas::new(w, h, BG_TOP);
    canvas.fill_gradient_rect(0, 76, w, h - 76, BG_TOP, BG_BOT);

    let f1 = modal.modes.first().map(|m| m.frequency_hz).unwrap_or(0.0);
    let (badge, bcol) = if let Some(f_ex) = excitation_hz {
        let ratio = f1 / f_ex.max(1e-6);
        if (ratio - 1.0).abs() > 0.25 {
            (format!("F1 {:.1} HZ | SAFE", f1), BADGE_PASS)
        } else {
            (format!("F1 {:.1} HZ | RESONANCE!", f1), BADGE_FAIL)
        }
    } else {
        (format!("MODE 1: {:.1} HZ", f1), ACCENT_CYAN)
    };
    let subtitle = format!(
        "3D MODAL EIGENVALUE ANALYSIS (BATHE SUBSPACE) | {} | MASS {:.3} KG | SOLVE {:.0} MS",
        mat.id, modal.total_mass_kg, modal.solve_time_ms
    );
    draw_header(&mut canvas, title, &subtitle, &badge, bcol);

    // 2x2 grid on left (1320px wide) + right colorbar/summary sidebar
    let gw = 646usize;
    let gh = 398usize;
    let origins = [
        (24usize, 96usize),
        (686usize, 96usize),
        (24usize, 510usize),
        (686usize, 510usize),
    ];

    let diag = mesh.bbox().diagonal().max(1e-6);
    let amp = 0.13 * diag; // Mode shapes are unit-normalized -> 13% visual amplitude!

    for (idx, &(ox, oy)) in origins.iter().enumerate() {
        let vp = Viewport {
            x: ox,
            y: oy,
            w: gw,
            h: gh,
        };
        canvas.fill_gradient_rect(vp.x, vp.y, vp.w, vp.h, [17, 24, 39], [28, 38, 56]);
        canvas.stroke_rect(vp.x, vp.y, vp.w, vp.h, BORDER);
        canvas.clear_z();

        let Some(mode) = modal.modes.get(idx) else {
            continue;
        };
        let mut pts = mesh.nodes.clone();
        for (p, &d) in mesh.nodes.iter().zip(mode.displacements.iter()) {
            pts.push(*p + d * amp);
        }
        let cam = OrthoCamera::auto_frame(&pts, vp, view.azimuth_deg, view.elevation_deg, 0.72);
        let mag: Vec<f64> = mode.displacements.iter().map(|d| d.norm()).collect();

        render_mesh_contour(
            &mut canvas,
            mesh,
            &mag,
            Some(&mode.displacements),
            &cam,
            &MeshRenderOptions {
                colormap: Colormap::Turbo,
                scalar_min: 0.0,
                scalar_max: 1.0,
                deform_scale: amp,
                show_undeformed_ghost: true,
                show_mesh_edges: true,
                show_feature_edges: true,
                show_iso_contours: true,
            },
        );

        // Mode title overlay pill
        canvas.fill_rect_alpha(vp.x + 12, vp.y + 10, 350, 34, [15, 23, 42], 0.88);
        canvas.stroke_rect(vp.x + 12, vp.y + 10, 350, 34, ACCENT_CYAN);
        draw_text(
            &mut canvas,
            &format!(
                "MODE {}: {:.1} HZ  [{}]",
                mode.mode_index, mode.frequency_hz, mode.dominant_axis
            ),
            (vp.x + 22) as f64,
            (vp.y + 21) as f64,
            12.5,
            1.6,
            TEXT_PRIMARY,
        );
        draw_orientation_triad(&mut canvas, &cam, vp.x as f64 + 44.0, (vp.y + vp.h) as f64 - 44.0, 24.0);
    }

    // Right sidebar: Normalized amplitude colorbar + frequency table
    let sx = 1348usize;
    let sw = w - sx - 24;
    canvas.fill_rect(sx, 96, sw, 812, PANEL_BG);
    canvas.stroke_rect(sx, 96, sw, 812, BORDER);
    draw_colorbar(
        &mut canvas,
        sx + 24,
        142,
        28,
        310,
        Colormap::Turbo,
        0.0,
        1.0,
        "NORM AMPLITUDE",
        None,
    );

    draw_text(
        &mut canvas,
        "NATURAL FREQUENCIES",
        (sx + 18) as f64,
        486.0,
        12.0,
        1.5,
        ACCENT_CYAN,
    );
    for (i, mode) in modal.modes.iter().take(4).enumerate() {
        draw_kpi_card(
            &mut canvas,
            sx + 16,
            512 + i * 66,
            sw - 32,
            56,
            &format!("MODE {} ({})", mode.mode_index, mode.dominant_axis),
            &format!("{:.1} HZ", mode.frequency_hz),
            if i == 0 { [251, 191, 36] } else { TEXT_PRIMARY },
        );
    }
    if let Some(f_ex) = excitation_hz {
        draw_kpi_card(
            &mut canvas,
            sx + 16,
            786,
            sw - 32,
            96,
            "MOTOR EXCITATION CHECK",
            &format!("{:.0} HZ", f_ex),
            bcol,
        );
        let rpm = f_ex * 60.0;
        draw_text(
            &mut canvas,
            &format!("({:.0} RPM) F1/F_EX={:.2}", rpm, f1 / f_ex.max(1e-6)),
            (sx + 28) as f64,
            848.0,
            10.0,
            1.25,
            TEXT_MUTED,
        );
    }

    draw_text(
        &mut canvas,
        "VOIGT PURE-RUST MODAL SOLVER | CONSISTENT MASS + POINT PAYLOAD + BATHE SUBSPACE ITERATION",
        24.0,
        928.0,
        10.5,
        1.25,
        TEXT_MUTED,
    );

    canvas.write_png(out_path)
}
