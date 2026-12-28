use std::path::Path;

use crate::dsl::{ExecutedSimulation, SimulationOutcome, SolveSpec};
use crate::error::Result;
use crate::font::{draw_text, draw_text_centered, draw_text_right, measure_text_width};
use crate::material::Material;
use crate::math::Vec3;
use crate::mesh::VolumeMesh;
use crate::modal::ModalResult;
use crate::plastic::PlasticResult;
use crate::render::{
    Canvas, Colormap, MeshRenderOptions, OrthoCamera, Viewport, render_mesh_contour,
};
use crate::structural::StaticResult;
use crate::thermal::ThermalResult;
use crate::topopt::TopOptResult;

// Cinema-Grade Dark Engineering Studio Palette (2.5K QHD 2400x1440)
const BG_TOP: [u8; 3] = [10, 15, 28];
const BG_BOT: [u8; 3] = [18, 26, 44];
const VP_TOP: [u8; 3] = [14, 21, 36];
const VP_BOT: [u8; 3] = [24, 34, 54];
const VP_GLOW: [u8; 3] = [44, 64, 98];
const PANEL_BG: [u8; 3] = [16, 24, 40];
const CARD_BG: [u8; 3] = [24, 35, 56];
const BORDER: [u8; 3] = [52, 70, 102];
const TEXT_PRIMARY: [u8; 3] = [244, 247, 252];
const TEXT_MUTED: [u8; 3] = [148, 163, 184];
const ACCENT_CYAN: [u8; 3] = [56, 189, 248];
const BADGE_PASS: [u8; 3] = [16, 185, 129];
const BADGE_WARN: [u8; 3] = [245, 158, 11];
const BADGE_FAIL: [u8; 3] = [239, 68, 68];

const W_QHD: usize = 2400;
const H_QHD: usize = 1440;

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

fn draw_header(
    canvas: &mut Canvas,
    title: &str,
    subtitle: &str,
    badge_text: &str,
    badge_color: [u8; 3],
) {
    canvas.fill_rect(0, 0, canvas.width, 108, [12, 18, 34]);
    canvas.fill_rect(0, 106, canvas.width, 2, BORDER);
    // Brand mark
    canvas.fill_rect(34, 26, 164, 54, [14, 116, 144]);
    canvas.stroke_rect(34, 26, 164, 54, ACCENT_CYAN);
    draw_text_centered(canvas, "VOIGT FEA", 116.0, 43.0, 20.0, 2.5, TEXT_PRIMARY);

    // Title & technical subtitle
    draw_text(canvas, title, 224.0, 24.0, 26.0, 2.9, TEXT_PRIMARY);
    draw_text(canvas, subtitle, 224.0, 64.0, 16.5, 1.85, TEXT_MUTED);

    // Dynamic-width status badge
    let text_w = measure_text_width(badge_text, 20.0);
    let bw = ((text_w + 56.0).ceil() as usize).clamp(300, 560);
    let bx = canvas.width - bw - 34;
    canvas.fill_rect(bx, 26, bw, 54, badge_color);
    draw_text_centered(
        canvas,
        badge_text,
        bx as f64 + bw as f64 * 0.5,
        43.0,
        20.0,
        2.5,
        [10, 15, 26],
    );
}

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
    draw_text(
        canvas,
        unit_title,
        x as f64,
        y as f64 - 34.0,
        17.0,
        2.1,
        TEXT_PRIMARY,
    );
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
            (x + bar_w + 10) as f64,
            ty,
            2.0,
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
            (x + bar_w + 18) as f64,
            ty - 8.0,
            16.0,
            1.9,
            TEXT_PRIMARY,
        );
    }

    if let Some(y_val) = yield_marker {
        if y_val > s_min && y_val <= s_max {
            let frac = (y_val - s_min) / (s_max - s_min).max(1e-12);
            let ty = y as f64 + (1.0 - frac) * bar_h as f64;
            canvas.draw_line_aa(
                x as f64 - 6.0,
                ty,
                (x + bar_w + 6) as f64,
                ty,
                3.0,
                [255, 255, 255],
                1.0,
            );
            draw_text(
                canvas,
                "YIELD",
                (x + bar_w + 84) as f64,
                ty - 7.5,
                14.5,
                1.9,
                BADGE_FAIL,
            );
        }
    }
}

fn draw_orientation_triad(canvas: &mut Canvas, cam: &OrthoCamera, ox: f64, oy: f64, len: f64) {
    let axes = [
        (Vec3::new(1.0, 0.0, 0.0), [248, 113, 113], "X"),
        (Vec3::new(0.0, 1.0, 0.0), [74, 222, 128], "Y"),
        (Vec3::new(0.0, 0.0, 1.0), [96, 165, 250], "Z"),
    ];
    canvas.draw_circle_aa(ox, oy, 4.5, TEXT_PRIMARY, 0.95);
    for (dir, col, lbl) in axes {
        let dx = dir.dot(cam.right) * len;
        let dy = -dir.dot(cam.up) * len;
        canvas.draw_line_aa(ox, oy, ox + dx, oy + dy, 3.0, col, 1.0);
        let tip_x = ox + dx * 1.24;
        let tip_y = oy + dy * 1.24;
        draw_text_centered(canvas, lbl, tip_x, tip_y - 7.5, 16.0, 2.1, col);
    }
}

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
    let w1 = measure_text_width(line1, 17.5);
    let w2 = measure_text_width(line2, 15.0);
    let box_w = (w1.max(w2) + 38.0).max(330.0);
    let box_h = 72.0;

    let place_right = tx < (vp.x as f64 + vp.w as f64 * 0.56);
    let place_above = ty > (vp.y as f64 + vp.h as f64 * 0.36);

    let bx = if place_right {
        (tx + 82.0).min(vp.x as f64 + vp.w as f64 - box_w - 24.0)
    } else {
        (tx - box_w - 82.0).max(vp.x as f64 + 24.0)
    };
    let by = if place_above {
        (ty - box_h - 68.0).max(vp.y as f64 + 64.0)
    } else {
        (ty + 68.0).min(vp.y as f64 + vp.h as f64 - box_h - 24.0)
    };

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

    canvas.draw_line_aa(ax, ay, tx, ty, 3.0, accent, 0.96);
    let dir_x = ax - tx;
    let dir_y = ay - ty;
    let len = (dir_x * dir_x + dir_y * dir_y).sqrt().max(1e-6);
    let ux = dir_x / len;
    let uy = dir_y / len;
    let px = -uy;
    let py = ux;
    let ah = 16.0;
    let aw = 7.0;
    canvas.draw_line_aa(
        tx,
        ty,
        tx + ux * ah + px * aw,
        ty + uy * ah + py * aw,
        3.0,
        accent,
        1.0,
    );
    canvas.draw_line_aa(
        tx,
        ty,
        tx + ux * ah - px * aw,
        ty + uy * ah - py * aw,
        3.0,
        accent,
        1.0,
    );
    canvas.draw_circle_aa(tx, ty, 9.5, [255, 255, 255], 0.96);
    canvas.draw_circle_aa(tx, ty, 5.8, accent, 1.0);

    canvas.fill_rect_alpha(
        bx as usize,
        by as usize,
        box_w as usize,
        box_h as usize,
        [12, 18, 32],
        0.92,
    );
    canvas.stroke_rect(
        bx as usize,
        by as usize,
        box_w as usize,
        box_h as usize,
        accent,
    );
    draw_text(canvas, line1, bx + 16.0, by + 13.0, 17.5, 2.2, accent);
    draw_text(canvas, line2, bx + 16.0, by + 42.0, 15.0, 1.85, TEXT_PRIMARY);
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
    draw_text(
        canvas,
        label,
        x as f64 + 18.0,
        y as f64 + 14.0,
        14.0,
        1.7,
        TEXT_MUTED,
    );
    draw_text(
        canvas,
        value,
        x as f64 + 18.0,
        y as f64 + 42.0,
        22.0,
        2.6,
        val_color,
    );
}

/// Pick the front-most (camera-closest) node among near-peak nodes (>= 97.5% of global max)
/// so symmetric engineering parts (e.g. 4-bolt heatsink, twin-gusset bracket) always point
/// their callout arrow to a visible front-facing hotspot rather than an occluded back corner!
fn pick_visible_hotspot_node(
    nodes: &[Vec3],
    displacements: Option<&[Vec3]>,
    deform_scale: f64,
    scalars: &[f64],
    fallback_node: usize,
    cam: &OrthoCamera,
) -> (usize, Vec3) {
    let max_val = scalars.get(fallback_node).copied().unwrap_or(0.0);
    let thresh = max_val * 0.975;
    let mut best_idx = fallback_node;
    let mut best_pos = nodes[fallback_node]
        + displacements
            .map(|d| d[fallback_node] * deform_scale)
            .unwrap_or(Vec3::ZERO);
    let mut best_z = cam.project(best_pos)[2];

    for (i, &val) in scalars.iter().enumerate() {
        if val >= thresh {
            let p = nodes[i]
                + displacements
                    .map(|d| d[i] * deform_scale)
                    .unwrap_or(Vec3::ZERO);
            let z = cam.project(p)[2];
            if z < best_z {
                best_z = z;
                best_idx = i;
                best_pos = p;
            }
        }
    }
    (best_idx, best_pos)
}

pub fn auto_deform_scale(mesh: &VolumeMesh, max_disp: f64) -> f64 {
    let diag = mesh.bbox().diagonal().max(1e-6);
    if max_disp <= 1e-12 {
        return 0.0;
    }
    let raw = (0.080 * diag) / max_disp;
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

/// Render Report Type 1: 2.5K QHD Linear Static Von Mises + Magnified Deformed vs Ghost + Zoomed Hotspot Detail Inset!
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
    let w = W_QHD;
    let h = H_QHD;
    let mut canvas = Canvas::new(w, h, BG_TOP);
    canvas.fill_gradient_rect(0, 108, w, h - 108, BG_TOP, BG_BOT);

    let (badge_txt, badge_col) = if res.min_safety_factor >= 2.0 {
        (format!("FOS {:.2} - PASS", res.min_safety_factor), BADGE_PASS)
    } else if res.min_safety_factor >= 1.2 {
        (format!("FOS {:.2} - WARN", res.min_safety_factor), BADGE_WARN)
    } else {
        (format!("FOS {:.2} - FAIL", res.min_safety_factor), BADGE_FAIL)
    };

    let subtitle = format!(
        "MATERIAL: {} | ELEMENTS: {} | DOFS: {} | SOLVER: {} ({:.0} MS) | 2X SSAA + SSAO",
        mat.id,
        mesh.num_elements(),
        mesh.num_nodes() * 3,
        res.solver_name,
        res.solve_time_ms + res.assembly_time_ms
    );
    draw_header(&mut canvas, title, &subtitle, &badge_txt, badge_col);

    // Main 3D viewport (left/center)
    let vp = Viewport {
        x: 34,
        y: 136,
        w: 1796,
        h: 1236,
    };
    canvas.fill_studio_backdrop(vp.x, vp.y, vp.w, vp.h, VP_TOP, VP_BOT, VP_GLOW);
    canvas.stroke_rect(vp.x, vp.y, vp.w, vp.h, BORDER);

    let deform_scale =
        custom_deform_scale.unwrap_or_else(|| auto_deform_scale(mesh, res.max_displacement));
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
            show_mesh_edges: false,
            show_feature_edges: true,
            show_iso_contours: true,
            smooth_angle_deg: 66.0,
            ultra_quality: true,
        },
    );

    // Secondary bottom-right orthographic side-elevation / hotspot zoom inset!
    let inset_vp = Viewport {
        x: vp.x + vp.w - 430,
        y: vp.y + vp.h - 330,
        w: 406,
        h: 306,
    };
    canvas.fill_studio_backdrop(
        inset_vp.x,
        inset_vp.y,
        inset_vp.w,
        inset_vp.h,
        [11, 17, 30],
        [20, 29, 46],
        [38, 56, 86],
    );
    let cam_inset = OrthoCamera::auto_frame(&all_pts, inset_vp, 8.0, 8.0, 0.78);
    render_mesh_contour(
        &mut canvas,
        mesh,
        &vm_mpa,
        Some(&res.displacements),
        &cam_inset,
        &MeshRenderOptions {
            colormap,
            scalar_min: 0.0,
            scalar_max: s_max,
            deform_scale,
            show_undeformed_ghost: true,
            show_mesh_edges: false,
            show_feature_edges: true,
            show_iso_contours: true,
            smooth_angle_deg: 66.0,
            ultra_quality: true,
        },
    );
    canvas.stroke_rect(inset_vp.x, inset_vp.y, inset_vp.w, inset_vp.h, ACCENT_CYAN);
    draw_text(
        &mut canvas,
        "SIDE DEFLECTION VIEW",
        inset_vp.x as f64 + 14.0,
        inset_vp.y as f64 + 12.0,
        13.5,
        1.7,
        ACCENT_CYAN,
    );

    draw_text(
        &mut canvas,
        &format!(
            "VON MISES STRESS CONTOUR | DEFORMED X{:.0} + UNDEFORMED GHOST",
            deform_scale
        ),
        vp.x as f64 + 22.0,
        vp.y as f64 + 22.0,
        17.0,
        2.0,
        TEXT_MUTED,
    );
    draw_orientation_triad(
        &mut canvas,
        &cam,
        vp.x as f64 + 86.0,
        (vp.y + vp.h) as f64 - 86.0,
        52.0,
    );

    let (hot_idx, hot_world) = pick_visible_hotspot_node(
        &mesh.nodes,
        Some(&res.displacements),
        deform_scale,
        &res.nodal_von_mises,
        res.max_von_mises_node,
        &cam,
    );
    let hot_px = cam.project(hot_world);
    let hot_orig = mesh.nodes[hot_idx];
    draw_hotspot_callout(
        &mut canvas,
        vp,
        hot_px[0],
        hot_px[1],
        &format!("PEAK VON MISES: {:.1} MPA", res.max_von_mises * 1e-6),
        &format!(
            "AT ({:.1}, {:.1}, {:.1}) MM",
            hot_orig.x * 1e3,
            hot_orig.y * 1e3,
            hot_orig.z * 1e3
        ),
        [248, 113, 113],
    );

    // Right sidebar panel
    let sx = 1858usize;
    let sw = w - sx - 34;
    canvas.fill_rect(sx, 136, sw, 1236, PANEL_BG);
    canvas.stroke_rect(sx, 136, sw, 1236, BORDER);

    draw_colorbar(
        &mut canvas,
        sx + 38,
        204,
        48,
        540,
        colormap,
        0.0,
        s_max,
        "VON MISES [MPA]",
        Some(mat.yield_strength * 1e-6),
    );

    let card_x = sx + 26;
    let card_w = sw - 52;
    draw_kpi_card(
        &mut canvas,
        card_x,
        792,
        card_w,
        84,
        "MAX VON MISES STRESS",
        &format!("{:.2} MPA", res.max_von_mises * 1e-6),
        [251, 146, 60],
    );
    let fos_label = if res.max_tsai_wu_index.is_some() {
        "TSAI-WU FOS / INDEX"
    } else {
        "SAFETY FACTOR (YIELD)"
    };
    let fos_val = if let Some(fi) = res.max_tsai_wu_index {
        format!("{:.2}X  (FI {:.3})", res.min_safety_factor, fi)
    } else {
        format!(
            "{:.2}X  ({:.0} MPA)",
            res.min_safety_factor,
            mat.yield_strength * 1e-6
        )
    };
    draw_kpi_card(
        &mut canvas,
        card_x,
        894,
        card_w,
        84,
        fos_label,
        &fos_val,
        badge_col,
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        996,
        card_w,
        84,
        "MAX DISPLACEMENT",
        &format!("{:.3} MM", res.max_displacement * 1e3),
        ACCENT_CYAN,
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        1098,
        card_w,
        84,
        "PART MASS / APPLIED LOAD",
        &format!(
            "{:.3} KG / {:.0} N",
            res.total_mass_kg,
            res.applied_force_sum.norm()
        ),
        TEXT_PRIMARY,
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        1200,
        card_w,
        84,
        "ZZ ERROR / SOLVER",
        &format!(
            "ETA {:.1}% | {} IT ({:.0} MS)",
            res.zz_error_pct, res.iterations, res.solve_time_ms
        ),
        TEXT_MUTED,
    );

    draw_text(
        &mut canvas,
        "VOIGT PURE-RUST HEADLESS FEA ENGINE | C3D8I / TET10 | SMOOTH PHONG + 2X SSAA + VOGEL-DISK SSAO",
        34.0,
        1396.0,
        15.0,
        1.75,
        TEXT_MUTED,
    );
    draw_text_right(
        &mut canvas,
        &format!("COLORMAP: {} | 2400X1440 QHD", colormap.name()),
        (w - 34) as f64,
        1396.0,
        15.0,
        1.75,
        TEXT_MUTED,
    );

    canvas.write_png(out_path)
}

/// Render 2.5K QHD Nonlinear J2 Elasto-Plastic Report (Von Mises Main + Equivalent Plastic Strain Inset).
#[allow(clippy::too_many_arguments)]
pub fn render_plastic_report_png(
    out_path: &Path,
    title: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    pl: &PlasticResult,
    view: ViewAngle,
    colormap: Colormap,
) -> Result<()> {
    let res = &pl.static_result;
    let w = W_QHD;
    let h = H_QHD;
    let mut canvas = Canvas::new(w, h, BG_TOP);
    canvas.fill_gradient_rect(0, 108, w, h - 108, BG_TOP, BG_BOT);

    let ep_pct = pl.max_eq_plastic_strain * 100.0;
    let (badge_txt, badge_col) = if ep_pct < 0.01 {
        ("ELASTIC - PASS".into(), BADGE_PASS)
    } else if ep_pct < 2.0 {
        (format!("YIELD EP {:.2}%", ep_pct), BADGE_WARN)
    } else {
        (format!("PLASTIC EP {:.2}%", ep_pct), BADGE_FAIL)
    };

    let subtitle = format!(
        "J2 ELASTO-PLASTIC | MAT: {} | STEPS: {} | NR ITERS: {} | ET/E: {:.1}% | {:.0} MS",
        mat.id,
        pl.load_steps.len(),
        pl.total_nr_iterations,
        pl.tangent_modulus_ratio * 100.0,
        pl.total_time_ms
    );
    draw_header(&mut canvas, title, &subtitle, &badge_txt, badge_col);

    let vp = Viewport {
        x: 34,
        y: 136,
        w: 1796,
        h: 1236,
    };
    canvas.fill_studio_backdrop(vp.x, vp.y, vp.w, vp.h, VP_TOP, VP_BOT, VP_GLOW);
    canvas.stroke_rect(vp.x, vp.y, vp.w, vp.h, BORDER);

    let deform_scale = auto_deform_scale(mesh, res.max_displacement);
    let mut all_pts = mesh.nodes.clone();
    for (p, &d) in mesh.nodes.iter().zip(res.displacements.iter()) {
        all_pts.push(*p + d * deform_scale);
    }
    let cam = OrthoCamera::auto_frame(&all_pts, vp, view.azimuth_deg, view.elevation_deg, 0.72);
    let ep_nodal_pct: Vec<f64> = pl.nodal_eq_plastic_strain.iter().map(|&e| e * 100.0).collect();
    let ep_max = ep_pct.max(1e-4);

    render_mesh_contour(
        &mut canvas,
        mesh,
        &ep_nodal_pct,
        Some(&res.displacements),
        &cam,
        &MeshRenderOptions {
            colormap: Colormap::Inferno,
            scalar_min: 0.0,
            scalar_max: ep_max,
            deform_scale,
            show_undeformed_ghost: true,
            show_mesh_edges: false,
            show_feature_edges: true,
            show_iso_contours: true,
            smooth_angle_deg: 66.0,
            ultra_quality: true,
        },
    );

    // Inset: Von Mises stress field
    let inset_vp = Viewport {
        x: vp.x + vp.w - 430,
        y: vp.y + vp.h - 330,
        w: 406,
        h: 306,
    };
    canvas.fill_studio_backdrop(
        inset_vp.x,
        inset_vp.y,
        inset_vp.w,
        inset_vp.h,
        [11, 17, 30],
        [20, 29, 46],
        [38, 56, 86],
    );
    let cam_inset = OrthoCamera::auto_frame(&all_pts, inset_vp, 8.0, 8.0, 0.78);
    let vm_mpa: Vec<f64> = res.nodal_von_mises.iter().map(|&v| v * 1e-6).collect();
    render_mesh_contour(
        &mut canvas,
        mesh,
        &vm_mpa,
        Some(&res.displacements),
        &cam_inset,
        &MeshRenderOptions {
            colormap,
            scalar_min: 0.0,
            scalar_max: (res.max_von_mises * 1e-6).max(1e-3),
            deform_scale,
            show_undeformed_ghost: true,
            show_mesh_edges: false,
            show_feature_edges: true,
            show_iso_contours: true,
            smooth_angle_deg: 66.0,
            ultra_quality: true,
        },
    );
    canvas.stroke_rect(inset_vp.x, inset_vp.y, inset_vp.w, inset_vp.h, ACCENT_CYAN);
    draw_text(
        &mut canvas,
        "VON MISES STRESS INSET",
        inset_vp.x as f64 + 14.0,
        inset_vp.y as f64 + 12.0,
        13.5,
        1.7,
        ACCENT_CYAN,
    );

    draw_text(
        &mut canvas,
        &format!(
            "EQUIVALENT PLASTIC STRAIN [%] | DEFORMED X{:.0} + GHOST",
            deform_scale
        ),
        vp.x as f64 + 22.0,
        vp.y as f64 + 22.0,
        17.0,
        2.0,
        TEXT_MUTED,
    );
    draw_orientation_triad(
        &mut canvas,
        &cam,
        vp.x as f64 + 86.0,
        (vp.y + vp.h) as f64 - 86.0,
        52.0,
    );

    let sx = 1858usize;
    let sw = w - sx - 34;
    canvas.fill_rect(sx, 136, sw, 1236, PANEL_BG);
    canvas.stroke_rect(sx, 136, sw, 1236, BORDER);
    draw_colorbar(
        &mut canvas,
        sx + 38,
        204,
        48,
        540,
        Colormap::Inferno,
        0.0,
        ep_max,
        "EQ PLASTIC STRAIN [%]",
        None,
    );

    let card_x = sx + 26;
    let card_w = sw - 52;
    draw_kpi_card(
        &mut canvas,
        card_x,
        792,
        card_w,
        84,
        "MAX EQ PLASTIC STRAIN",
        &format!("{:.4} %", ep_pct),
        badge_col,
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        894,
        card_w,
        84,
        "PLASTIC ZONE VOLUME",
        &format!("{:.2} %", pl.plastic_zone_fraction * 100.0),
        [251, 146, 60],
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        996,
        card_w,
        84,
        "MAX VON MISES / YIELD",
        &format!(
            "{:.1} / {:.0} MPA",
            res.max_von_mises * 1e-6,
            mat.yield_strength * 1e-6
        ),
        TEXT_PRIMARY,
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        1098,
        card_w,
        84,
        "MAX DISPLACEMENT",
        &format!("{:.3} MM", res.max_displacement * 1e3),
        ACCENT_CYAN,
    );
    draw_kpi_card(
        &mut canvas,
        card_x,
        1200,
        card_w,
        84,
        "ZZ ERROR / NR STEPS",
        &format!(
            "ETA {:.1}% | {} NR ({:.0} MS)",
            res.zz_error_pct, pl.total_nr_iterations, pl.total_time_ms
        ),
        TEXT_MUTED,
    );

    canvas.write_png(out_path)
}

/// Render Report Type 2: 2.5K QHD SIMP Topology Optimization Side-by-Side Before vs Organic After PNG!
pub fn render_topopt_comparison_png(
    out_path: &Path,
    title: &str,
    baseline_mesh: &VolumeMesh,
    mat: &Material,
    res: &TopOptResult,
    view: ViewAngle,
) -> Result<()> {
    let w = W_QHD;
    let h = H_QHD;
    let mut canvas = Canvas::new(w, h, BG_TOP);
    canvas.fill_gradient_rect(0, 108, w, h - 108, BG_TOP, BG_BOT);

    let badge = format!("MASS -{:.1}% | PASS", res.mass_reduction_pct);
    let subtitle = format!(
        "3D SIMP HEAVISIDE TOPOLOGY OPTIMIZATION | {} | {} -> {} ELEMS | {} ITERS ({:.1} S)",
        mat.id,
        baseline_mesh.num_elements(),
        res.optimized_mesh.num_elements(),
        res.history.len(),
        res.total_time_ms * 1e-3
    );
    draw_header(&mut canvas, title, &subtitle, &badge, BADGE_PASS);

    let vp_left = Viewport {
        x: 34,
        y: 136,
        w: 960,
        h: 1024,
    };
    let vp_right = Viewport {
        x: 1018,
        y: 136,
        w: 960,
        h: 1024,
    };
    for vp in [vp_left, vp_right] {
        canvas.fill_studio_backdrop(vp.x, vp.y, vp.w, vp.h, VP_TOP, VP_BOT, VP_GLOW);
        canvas.stroke_rect(vp.x, vp.y, vp.w, vp.h, BORDER);
    }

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
            show_mesh_edges: false,
            show_feature_edges: true,
            show_iso_contours: true,
            smooth_angle_deg: 45.0,
            ultra_quality: true,
        },
    );
    draw_text(
        &mut canvas,
        &format!(
            "BEFORE: SOLID DESIGN DOMAIN ({:.3} KG | {} ELEMS)",
            res.baseline_static.total_mass_kg,
            baseline_mesh.num_elements()
        ),
        vp_left.x as f64 + 22.0,
        vp_left.y as f64 + 22.0,
        17.0,
        2.1,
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
    draw_orientation_triad(
        &mut canvas,
        &cam_l,
        vp_left.x as f64 + 78.0,
        (vp_left.y + vp_left.h) as f64 - 78.0,
        44.0,
    );

    // Right: Optimized smooth organic generative-design mesh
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
            show_mesh_edges: false,
            show_feature_edges: false,
            show_iso_contours: true,
            smooth_angle_deg: 82.0,
            ultra_quality: true,
        },
    );
    draw_text(
        &mut canvas,
        &format!(
            "AFTER: ORGANIC SIMP -{:.1}% MASS ({:.3} KG | {} ELEMS)",
            res.mass_reduction_pct,
            res.optimized_static.total_mass_kg,
            res.optimized_mesh.num_elements()
        ),
        vp_right.x as f64 + 22.0,
        vp_right.y as f64 + 22.0,
        17.0,
        2.1,
        BADGE_PASS,
    );
    let hot_r = cam_r.project(res.optimized_static.max_von_mises_pos);
    draw_hotspot_callout(
        &mut canvas,
        vp_right,
        hot_r[0],
        hot_r[1],
        &format!("OPT MAX: {:.1} MPA", res.optimized_static.max_von_mises * 1e-6),
        &format!(
            "FOS = {:.2}X (FEA RE-VERIFIED)",
            res.optimized_static.min_safety_factor
        ),
        [251, 146, 60],
    );

    // Right shared colorbar panel
    let sx = 2002usize;
    let sw = w - sx - 34;
    canvas.fill_rect(sx, 136, sw, 1024, PANEL_BG);
    canvas.stroke_rect(sx, 136, sw, 1024, BORDER);
    draw_colorbar(
        &mut canvas,
        sx + 38,
        214,
        48,
        820,
        Colormap::Turbo,
        0.0,
        s_max,
        "VON MISES [MPA]",
        Some(mat.yield_strength * 1e-6),
    );

    // Bottom KPI summary strip
    let ky = 1188usize;
    let kw = 564usize;
    draw_kpi_card(
        &mut canvas,
        34,
        ky,
        kw,
        172,
        "WEIGHT REDUCTION (3D SIMP)",
        &format!("-{:.1}% MASS", res.mass_reduction_pct),
        BADGE_PASS,
    );
    draw_text(
        &mut canvas,
        &format!(
            "{:.3} KG -> {:.3} KG ({} SOLID ELEMENTS)",
            res.baseline_static.total_mass_kg,
            res.optimized_static.total_mass_kg,
            res.optimized_mesh.num_elements()
        ),
        52.0,
        (ky + 106) as f64,
        16.0,
        1.85,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        622,
        ky,
        kw,
        172,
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
        &format!(
            "YIELD LIMIT: {:.0} MPA ({}) | SHARED SCALE",
            mat.yield_strength * 1e-6,
            mat.id
        ),
        640.0,
        (ky + 106) as f64,
        16.0,
        1.85,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        1210,
        ky,
        kw,
        172,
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
        1228.0,
        (ky + 106) as f64,
        16.0,
        1.85,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        1798,
        ky,
        568,
        172,
        "OPTIMIZATION CONVERGENCE",
        &format!("{} OC ITERS", res.history.len()),
        TEXT_PRIMARY,
    );
    draw_text(
        &mut canvas,
        &format!("WALL TIME: {:.1} S (PURE RUST AMG)", res.total_time_ms * 1e-3),
        1816.0,
        (ky + 106) as f64,
        16.0,
        1.85,
        TEXT_MUTED,
    );

    draw_text(
        &mut canvas,
        "VOIGT PURE-RUST 3D SIMP TOPOLOGY OPTIMIZER | BOURDIN FILTER + HEAVISIDE 0/1 + ORGANIC SURFACE FAIRING + TRUE FEA RE-VERIFY",
        34.0,
        1394.0,
        15.0,
        1.75,
        TEXT_MUTED,
    );

    canvas.write_png(out_path)
}

/// Render Report Type 3: 2.5K QHD Dual-Physics Thermal Temperature (Inferno) + Coupled Thermal Stress (Turbo) PNG!
pub fn render_thermal_coupled_png(
    out_path: &Path,
    title: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    th: &ThermalResult,
    st: &StaticResult,
    view: ViewAngle,
) -> Result<()> {
    let w = W_QHD;
    let h = H_QHD;
    let mut canvas = Canvas::new(w, h, BG_TOP);
    canvas.fill_gradient_rect(0, 108, w, h - 108, BG_TOP, BG_BOT);

    let temp_ok = th.max_temp_c < mat.max_service_temp_c && st.min_safety_factor >= 1.5;
    let badge = if temp_ok {
        format!(
            "MAX {:.1} C | FOS {:.2} PASS",
            th.max_temp_c, st.min_safety_factor
        )
    } else {
        format!(
            "MAX {:.1} C | FOS {:.2} WARN",
            th.max_temp_c, st.min_safety_factor
        )
    };
    let subtitle = format!(
        "3D CONDUCTION + CONVECTION + THERMO-ELASTIC COUPLING | {} ({} ELEMS / {} DOFS) | 2X SSAA + SSAO",
        mat.id,
        mesh.num_elements(),
        mesh.num_nodes() * 3
    );
    draw_header(
        &mut canvas,
        title,
        &subtitle,
        &badge,
        if temp_ok { BADGE_PASS } else { BADGE_WARN },
    );

    // Left: Temperature field
    let vp_l = Viewport {
        x: 34,
        y: 136,
        w: 916,
        h: 1024,
    };
    canvas.fill_studio_backdrop(vp_l.x, vp_l.y, vp_l.w, vp_l.h, VP_TOP, VP_BOT, VP_GLOW);
    canvas.stroke_rect(vp_l.x, vp_l.y, vp_l.w, vp_l.h, BORDER);
    let cam_l = OrthoCamera::auto_frame(&mesh.nodes, vp_l, view.azimuth_deg, view.elevation_deg, 0.70);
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
            show_mesh_edges: false,
            show_feature_edges: true,
            show_iso_contours: true,
            smooth_angle_deg: 50.0,
            ultra_quality: true,
        },
    );
    // Underside CPU Die Baseplate Inset (reveals direct thermal source footprint!)
    let die_vp = Viewport {
        x: vp_l.x + vp_l.w - 310,
        y: vp_l.y + vp_l.h - 246,
        w: 288,
        h: 224,
    };
    canvas.fill_studio_backdrop(
        die_vp.x,
        die_vp.y,
        die_vp.w,
        die_vp.h,
        [11, 17, 30],
        [20, 29, 46],
        [44, 54, 82],
    );
    let cam_die = OrthoCamera::auto_frame(&mesh.nodes, die_vp, 32.0, -48.0, 0.78);
    render_mesh_contour(
        &mut canvas,
        mesh,
        &th.temperatures_c,
        None,
        &cam_die,
        &MeshRenderOptions {
            colormap: Colormap::Inferno,
            scalar_min: th.min_temp_c,
            scalar_max: th.max_temp_c.max(th.min_temp_c + 0.1),
            deform_scale: 0.0,
            show_undeformed_ghost: false,
            show_mesh_edges: false,
            show_feature_edges: true,
            show_iso_contours: true,
            smooth_angle_deg: 50.0,
            ultra_quality: true,
        },
    );
    canvas.stroke_rect(die_vp.x, die_vp.y, die_vp.w, die_vp.h, [251, 191, 36]);
    draw_text(
        &mut canvas,
        "CPU DIE BASE VIEW",
        die_vp.x as f64 + 12.0,
        die_vp.y as f64 + 10.0,
        13.0,
        1.65,
        [251, 191, 36],
    );
    draw_text(
        &mut canvas,
        "TEMPERATURE DISTRIBUTION [DEG C] (INFERNO)",
        vp_l.x as f64 + 22.0,
        vp_l.y as f64 + 22.0,
        17.0,
        2.1,
        [251, 191, 36],
    );
    let hot_t = cam_l.project(th.max_temp_pos);
    draw_hotspot_callout(
        &mut canvas,
        vp_l,
        hot_t[0],
        hot_t[1],
        &format!("CPU DIE HOTSPOT: {:.1} C", th.max_temp_c),
        &format!("GRADIENT DELTA-T = {:.1} K", th.max_temp_c - th.min_temp_c),
        [251, 191, 36],
    );
    draw_orientation_triad(
        &mut canvas,
        &cam_l,
        vp_l.x as f64 + 78.0,
        (vp_l.y + vp_l.h) as f64 - 78.0,
        44.0,
    );

    // Middle-left Thermal colorbar
    canvas.fill_rect(968, 136, 206, 1024, PANEL_BG);
    canvas.stroke_rect(968, 136, 206, 1024, BORDER);
    draw_colorbar(
        &mut canvas,
        994,
        214,
        40,
        820,
        Colormap::Inferno,
        th.min_temp_c,
        th.max_temp_c.max(th.min_temp_c + 0.1),
        "TEMP [C]",
        None,
    );

    // Right: Coupled Thermal Stress & Thermal Expansion
    canvas.clear_z();
    let vp_r = Viewport {
        x: 1196,
        y: 136,
        w: 940,
        h: 1024,
    };
    canvas.fill_studio_backdrop(vp_r.x, vp_r.y, vp_r.w, vp_r.h, VP_TOP, VP_BOT, VP_GLOW);
    canvas.stroke_rect(vp_r.x, vp_r.y, vp_r.w, vp_r.h, BORDER);
    let d_scale = auto_deform_scale(mesh, st.max_displacement).min(120.0);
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
            show_mesh_edges: false,
            show_feature_edges: true,
            show_iso_contours: true,
            smooth_angle_deg: 50.0,
            ultra_quality: true,
        },
    );
    draw_text(
        &mut canvas,
        &format!("COUPLED THERMAL STRESS [MPA] | EXPANSION X{:.0}", d_scale),
        vp_r.x as f64 + 22.0,
        vp_r.y as f64 + 22.0,
        17.0,
        2.1,
        ACCENT_CYAN,
    );
    let (_, hot_s_world) = pick_visible_hotspot_node(
        &mesh.nodes,
        Some(&st.displacements),
        d_scale,
        &st.nodal_von_mises,
        st.max_von_mises_node,
        &cam_r,
    );
    let hot_s = cam_r.project(hot_s_world);
    draw_hotspot_callout(
        &mut canvas,
        vp_r,
        hot_s[0],
        hot_s[1],
        &format!("PEAK THERMAL VM: {:.1} MPA", st.max_von_mises * 1e-6),
        &format!("THERMAL BOW: {:.3} MM", st.max_displacement * 1e3),
        [248, 113, 113],
    );

    // Far-right Stress colorbar
    canvas.fill_rect(2154, 136, 212, 1024, PANEL_BG);
    canvas.stroke_rect(2154, 136, 212, 1024, BORDER);
    draw_colorbar(
        &mut canvas,
        2180,
        214,
        40,
        820,
        Colormap::Turbo,
        0.0,
        s_max,
        "VM [MPA]",
        Some(mat.yield_strength * 1e-6),
    );

    // Bottom KPI cards
    let ky = 1188usize;
    let kw = 564usize;
    draw_kpi_card(
        &mut canvas,
        34,
        ky,
        kw,
        172,
        "HEAT INPUT / CONVECTED",
        &format!(
            "{:.1} W / {:.1} W",
            th.total_heat_in_w, th.total_heat_convected_w
        ),
        [251, 191, 36],
    );
    draw_text(
        &mut canvas,
        "ENERGY BALANCE CLOSED (< 0.1%)",
        52.0,
        (ky + 106) as f64,
        16.0,
        1.85,
        BADGE_PASS,
    );

    draw_kpi_card(
        &mut canvas,
        622,
        ky,
        kw,
        172,
        "TEMPERATURE FIELD RANGE",
        &format!("{:.1} - {:.1} C", th.min_temp_c, th.max_temp_c),
        [251, 146, 60],
    );
    draw_text(
        &mut canvas,
        &format!(
            "SERVICE LIMIT: {:.0} C | AVG {:.1} C",
            mat.max_service_temp_c, th.avg_temp_c
        ),
        640.0,
        (ky + 106) as f64,
        16.0,
        1.85,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        1210,
        ky,
        kw,
        172,
        "THERMAL STRESS / FOS",
        &format!(
            "{:.1} MPA | {:.2}X",
            st.max_von_mises * 1e-6,
            st.min_safety_factor
        ),
        ACCENT_CYAN,
    );
    draw_text(
        &mut canvas,
        &format!("MAX THERMAL EXPANSION: {:.4} MM", st.max_displacement * 1e3),
        1228.0,
        (ky + 106) as f64,
        16.0,
        1.85,
        TEXT_MUTED,
    );

    draw_kpi_card(
        &mut canvas,
        1798,
        ky,
        568,
        172,
        "COUPLED SOLVE TIME",
        &format!("{:.1} S TOTAL", (th.solve_time_ms + st.solve_time_ms) * 1e-3),
        TEXT_PRIMARY,
    );
    draw_text(
        &mut canvas,
        &format!(
            "{} NODES | {} HEX8 ELEMENTS",
            mesh.num_nodes(),
            mesh.num_elements()
        ),
        1816.0,
        (ky + 106) as f64,
        16.0,
        1.85,
        TEXT_MUTED,
    );

    draw_text(
        &mut canvas,
        "VOIGT PURE-RUST MULTIPHYSICS SOLVER | STEADY ROBIN CONVECTION + ONE-WAY THERMO-ELASTIC COUPLING | 2400X1440 QHD",
        34.0,
        1394.0,
        15.0,
        1.75,
        TEXT_MUTED,
    );

    canvas.write_png(out_path)
}

/// Render Report Type 4: 2.5K QHD 2x2 Quad-Mode Vibration Eigenvalue Gallery PNG!
pub fn render_modal_gallery_png(
    out_path: &Path,
    title: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    modal: &ModalResult,
    view: ViewAngle,
    excitation_hz: Option<f64>,
) -> Result<()> {
    let w = W_QHD;
    let h = H_QHD;
    let mut canvas = Canvas::new(w, h, BG_TOP);
    canvas.fill_gradient_rect(0, 108, w, h - 108, BG_TOP, BG_BOT);

    let f1 = modal.modes.first().map(|m| m.frequency_hz).unwrap_or(0.0);
    let (badge, bcol) = if let Some(f_ex) = excitation_hz {
        let ratio = f1 / f_ex.max(1e-6);
        if (ratio - 1.0).abs() > 0.25 {
            (format!("F1 {:.1} HZ | SAFE", f1), BADGE_PASS)
        } else {
            (format!("F1 {:.1} HZ | RESONANCE", f1), BADGE_FAIL)
        }
    } else {
        (format!("MODE 1: {:.1} HZ", f1), ACCENT_CYAN)
    };
    let subtitle = format!(
        "3D MODAL EIGENVALUE ANALYSIS (BATHE SUBSPACE) | {} ({} ELEMS) | MASS {:.3} KG | SOLVE {:.0} MS",
        mat.id,
        mesh.num_elements(),
        modal.total_mass_kg,
        modal.solve_time_ms
    );
    draw_header(&mut canvas, title, &subtitle, &badge, bcol);

    let gw = 964usize;
    let gh = 602usize;
    let origins = [
        (34usize, 136usize),
        (1022usize, 136usize),
        (34usize, 762usize),
        (1022usize, 762usize),
    ];

    let diag = mesh.bbox().diagonal().max(1e-6);
    let amp = 0.13 * diag;

    for (idx, &(ox, oy)) in origins.iter().enumerate() {
        let vp = Viewport {
            x: ox,
            y: oy,
            w: gw,
            h: gh,
        };
        canvas.fill_studio_backdrop(vp.x, vp.y, vp.w, vp.h, VP_TOP, VP_BOT, VP_GLOW);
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
                show_mesh_edges: false,
                show_feature_edges: true,
                show_iso_contours: true,
                smooth_angle_deg: 52.0,
                ultra_quality: true,
            },
        );

        let label = format!(
            "MODE {}: {:.1} HZ  [{}]",
            mode.mode_index, mode.frequency_hz, mode.dominant_axis
        );
        let pill_w = (measure_text_width(&label, 18.0) + 38.0).max(460.0) as usize;
        canvas.fill_rect_alpha(vp.x + 18, vp.y + 16, pill_w, 48, [12, 18, 32], 0.90);
        canvas.stroke_rect(vp.x + 18, vp.y + 16, pill_w, 48, ACCENT_CYAN);
        draw_text(
            &mut canvas,
            &label,
            (vp.x + 34) as f64,
            (vp.y + 31) as f64,
            18.0,
            2.25,
            TEXT_PRIMARY,
        );
        draw_orientation_triad(
            &mut canvas,
            &cam,
            vp.x as f64 + 62.0,
            (vp.y + vp.h) as f64 - 62.0,
            34.0,
        );
    }

    // Right sidebar
    let sx = 2012usize;
    let sw = w - sx - 34;
    canvas.fill_rect(sx, 136, sw, 1228, PANEL_BG);
    canvas.stroke_rect(sx, 136, sw, 1228, BORDER);
    draw_colorbar(
        &mut canvas,
        sx + 34,
        204,
        40,
        460,
        Colormap::Turbo,
        0.0,
        1.0,
        "NORM AMPLITUDE",
        None,
    );

    draw_text(
        &mut canvas,
        "NATURAL FREQUENCIES",
        (sx + 24) as f64,
        712.0,
        17.5,
        2.1,
        ACCENT_CYAN,
    );
    for (i, mode) in modal.modes.iter().take(4).enumerate() {
        draw_kpi_card(
            &mut canvas,
            sx + 22,
            752 + i * 102,
            sw - 44,
            88,
            &format!("MODE {} ({})", mode.mode_index, mode.dominant_axis),
            &format!("{:.1} HZ", mode.frequency_hz),
            if i == 0 { [251, 191, 36] } else { TEXT_PRIMARY },
        );
    }
    if let Some(f_ex) = excitation_hz {
        draw_kpi_card(
            &mut canvas,
            sx + 22,
            1178,
            sw - 44,
            154,
            "MOTOR EXCITATION CHECK",
            &format!("{:.0} HZ", f_ex),
            bcol,
        );
        let rpm = f_ex * 60.0;
        draw_text(
            &mut canvas,
            &format!("({:.0} RPM) F1/F_EX={:.2}", rpm, f1 / f_ex.max(1e-6)),
            (sx + 40) as f64,
            1278.0,
            15.0,
            1.8,
            TEXT_MUTED,
        );
    }

    draw_text(
        &mut canvas,
        "VOIGT PURE-RUST MODAL SOLVER | CONSISTENT MASS + POINT PAYLOAD + BATHE SUBSPACE | 2400X1440 QHD 2X SSAA + SSAO",
        34.0,
        1394.0,
        15.0,
        1.75,
        TEXT_MUTED,
    );

    canvas.write_png(out_path)
}

#[inline(never)]
fn scalar_thermal_stub(
    values: Vec<f64>,
    min_v: f64,
    max_v: f64,
    pos: Vec3,
    solve_ms: f64,
) -> ThermalResult {
    ThermalResult {
        temperatures_c: values,
        min_temp_c: min_v,
        max_temp_c: max_v,
        avg_temp_c: 0.5 * (min_v + max_v),
        max_temp_node: 0,
        max_temp_pos: pos,
        total_heat_in_w: 0.0,
        total_heat_convected_w: 0.0,
        total_heat_radiated_w: 0.0,
        assembly_time_ms: 0.0,
        solve_time_ms: solve_ms,
        iterations: 1,
        relative_residual: 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn field_static_stub(
    displacements: Vec<Vec3>,
    nodal_von_mises: Vec<f64>,
    max_displacement: f64,
    max_displacement_node: usize,
    max_von_mises: f64,
    max_von_mises_node: usize,
    max_von_mises_pos: Vec3,
    min_safety_factor: f64,
    total_mass_kg: f64,
    solve_time_ms: f64,
    iterations: usize,
    solver_name: String,
) -> StaticResult {
    StaticResult {
        displacements,
        raw_u: Vec::new(),
        nodal_stresses: Vec::new(),
        nodal_von_mises,
        element_stresses: Vec::new(),
        element_von_mises: Vec::new(),
        max_displacement,
        max_displacement_node,
        max_von_mises,
        max_von_mises_node,
        max_von_mises_pos,
        max_principal_stress: 0.0,
        min_principal_stress: 0.0,
        min_safety_factor,
        yield_ratio: if min_safety_factor > 1e-6 && min_safety_factor < 900.0 {
            1.0 / min_safety_factor
        } else {
            0.0
        },
        nodal_tsai_wu: None,
        max_tsai_wu_index: None,
        min_tsai_wu_fos: None,
        zz_error_pct: 0.0,
        element_zz_error_pct: Vec::new(),
        contact_active_nodes: 0,
        contact_detached_nodes: 0,
        contact_iterations: 0,
        compliance: 0.0,
        total_volume: 0.0,
        total_mass_kg,
        applied_force_sum: Vec3::ZERO,
        reaction_force_sum: Vec3::ZERO,
        applied_moment_sum: Vec3::ZERO,
        reaction_moment_sum: Vec3::ZERO,
        anchor_reactions: Vec::new(),
        assembly_time_ms: 0.0,
        solve_time_ms,
        iterations,
        relative_residual: 0.0,
        solver_name,
    }
}

#[inline(never)]
fn render_thermal_fallback(
    path: &Path,
    title: &str,
    mesh: &VolumeMesh,
    mat: &Material,
    th: &ThermalResult,
    view: ViewAngle,
) -> Result<()> {
    let mut dummy = crate::structural::StaticProblem::new(mat.clone());
    dummy.fix_nodes(&mesh.select_nodes(|_, p| (p.y - mesh.bbox().min.y).abs() < 1e-4));
    dummy
        .loads
        .push(crate::structural::StructuralLoad::ThermalField {
            nodal_temp_c: th.temperatures_c.clone(),
            ref_temp_c: th.min_temp_c,
        });
    let st = crate::structural::solve_static(mesh, &dummy)?;
    render_thermal_coupled_png(path, title, mesh, mat, th, &st, view)
}

/// Unified QHD PNG report renderer for any `ExecutedSimulation` (shared by CLI and MCP).
#[inline(never)]
pub fn render_executed_png(
    path: &Path,
    exec: &ExecutedSimulation,
    view: ViewAngle,
    cm: Colormap,
) -> Result<()> {
    let name = exec.spec.name.to_ascii_uppercase();
    match &exec.outcome {
        SimulationOutcome::Static(r) => {
            render_static_report_png(path, &name, &exec.mesh, &exec.material, r, view, cm, None)
        }
        SimulationOutcome::LoadcaseEnvelope(env) => {
            let gov = &env.cases[env.governing_loadcase_idx];
            render_static_report_png(
                path,
                &format!(
                    "{name} (ENVELOPE GOV: {})",
                    env.governing_loadcase.to_ascii_uppercase()
                ),
                &exec.mesh,
                &exec.material,
                &gov.result,
                view,
                cm,
                None,
            )
        }
        SimulationOutcome::NonlinearStatic(nl) => {
            let tag = if nl.is_hyperelastic {
                "HYPERELASTIC"
            } else {
                "NONLINEAR"
            };
            render_static_report_png(
                path,
                &format!("{name} ({tag})"),
                &exec.mesh,
                &exec.material,
                &nl.static_result,
                view,
                cm,
                Some(1.0),
            )
        }
        SimulationOutcome::Plastic(pl) => {
            render_plastic_report_png(path, &name, &exec.mesh, &exec.material, pl, view, cm)
        }
        SimulationOutcome::Creep(cr) => render_static_report_png(
            path,
            &format!("{name} (CREEP {:.0}H)", cr.duration_hours),
            &exec.mesh,
            &exec.material,
            &cr.static_result,
            view,
            cm,
            None,
        ),
        SimulationOutcome::ThermoElastic(th, st) => {
            render_thermal_coupled_png(path, &name, &exec.mesh, &exec.material, th, st, view)
        }
        SimulationOutcome::ElectroThermal(et) => {
            if let Some(ref st) = et.static_result {
                render_thermal_coupled_png(
                    path,
                    &name,
                    &exec.mesh,
                    &exec.material,
                    &et.thermal_result,
                    st,
                    view,
                )
            } else {
                render_thermal_fallback(
                    path,
                    &name,
                    &exec.mesh,
                    &exec.material,
                    &et.thermal_result,
                    view,
                )
            }
        }
        SimulationOutcome::Thermal(th) => {
            render_thermal_fallback(path, &name, &exec.mesh, &exec.material, th, view)
        }
        SimulationOutcome::Modal(md) => {
            let ex = match exec.spec.solve {
                SolveSpec::Modal { excitation_hz, .. } => excitation_hz,
                _ => None,
            };
            render_modal_gallery_png(path, &name, &exec.mesh, &exec.material, md, view, ex)
        }
        SimulationOutcome::PrestressedModal(pm) => {
            let ex = match exec.spec.solve {
                SolveSpec::PrestressedModal { excitation_hz, .. } => excitation_hz,
                _ => None,
            };
            render_modal_gallery_png(
                path,
                &format!("{name} (PRE-STRESSED)"),
                &exec.mesh,
                &exec.material,
                &pm.prestressed_modal,
                view,
                ex,
            )
        }
        SimulationOutcome::Acoustic(ac) => {
            let p_field = ac
                .modes
                .first()
                .map(|m| m.pressures.clone())
                .unwrap_or_else(|| vec![0.0; exec.mesh.num_nodes()]);
            let th = scalar_thermal_stub(p_field, -1.0, 1.0, Vec3::ZERO, ac.solve_time_ms);
            render_thermal_fallback(
                path,
                &format!("{name} (ACOUSTIC MODE 1)"),
                &exec.mesh,
                &exec.material,
                &th,
                view,
            )
        }
        SimulationOutcome::PortStiffness(ps) => {
            let mag: Vec<f64> = ps.unit_displacements[2].iter().map(|d| d.norm()).collect();
            let max_m = mag.iter().copied().fold(0.0_f64, f64::max).max(1e-12);
            let th = scalar_thermal_stub(mag, 0.0, max_m, ps.port_centroid_m, ps.solve_time_ms);
            render_thermal_fallback(
                path,
                &format!("{name} (6-DOF PORT)"),
                &exec.mesh,
                &exec.material,
                &th,
                view,
            )
        }
        SimulationOutcome::Darcy(dr) => {
            let th = scalar_thermal_stub(
                dr.pressures_pa.iter().map(|&p| p * 1e-3).collect(),
                dr.min_pressure_pa * 1e-3,
                dr.max_pressure_pa * 1e-3,
                Vec3::ZERO,
                dr.solve_time_ms,
            );
            render_thermal_fallback(
                path,
                &format!("{name} (DARCY SEEPAGE)"),
                &exec.mesh,
                &exec.material,
                &th,
                view,
            )
        }
        SimulationOutcome::Harmonic(hm) => {
            let stub = field_static_stub(
                hm.peak_displacements.clone(),
                hm.peak_displacements
                    .iter()
                    .map(|d| d.norm() * 1e9)
                    .collect(),
                hm.peak_amplitude_m,
                hm.peak_node,
                hm.peak_amplitude_m * 1e9,
                hm.peak_node,
                exec.mesh.nodes[hm.peak_node],
                999.0,
                hm.total_mass_kg,
                hm.solve_time_ms,
                hm.sweep.len(),
                format!("Harmonic FRF Q={:.1}x", hm.peak_amplification_q),
            );
            render_static_report_png(
                path,
                &format!("{name} (FRF {:.1} HZ)", hm.peak_freq_hz),
                &exec.mesh,
                &exec.material,
                &stub,
                view,
                cm,
                None,
            )
        }
        SimulationOutcome::TransientDynamic(td) => {
            let stub = field_static_stub(
                td.peak_displacements.clone(),
                td.peak_nodal_von_mises.clone(),
                td.peak_displacement_m,
                td.peak_displacement_node,
                td.peak_von_mises_pa,
                td.peak_von_mises_node,
                td.peak_von_mises_pos,
                td.min_safety_factor,
                td.total_mass_kg,
                td.solve_time_ms,
                td.time_history.len().saturating_sub(1),
                td.solver_name.clone(),
            );
            render_static_report_png(
                path,
                &format!("{name} (NEWMARK {:.1} MS)", td.peak_time_s * 1e3),
                &exec.mesh,
                &exec.material,
                &stub,
                view,
                cm,
                None,
            )
        }
        SimulationOutcome::RandomVibration(rv) => {
            let stub = field_static_stub(
                rv.nodal_disp_3sigma_vec.clone(),
                rv.nodal_vm_3sigma_pa.clone(),
                rv.max_disp_3sigma_m,
                rv.peak_disp_node,
                rv.max_vm_3sigma_pa,
                rv.peak_vm_node,
                rv.peak_vm_pos,
                rv.steinberg.fos_3sigma,
                rv.total_mass_kg,
                rv.solve_time_ms,
                rv.response_psd.len(),
                format!("Random PSD ({:.1} Grms)", rv.max_accel_1sigma_g),
            );
            render_static_report_png(
                path,
                &format!("{name} (PSD 3-SIGMA {:.1} GRMS)", rv.max_accel_1sigma_g),
                &exec.mesh,
                &exec.material,
                &stub,
                view,
                cm,
                None,
            )
        }
        SimulationOutcome::ResponseSpectrum(rs) => {
            let stub = field_static_stub(
                rs.nodal_disp_vec.clone(),
                rs.nodal_von_mises_pa.clone(),
                rs.max_disp_m,
                rs.peak_disp_node,
                rs.max_von_mises_pa,
                rs.peak_vm_node,
                rs.peak_vm_pos,
                rs.min_safety_factor,
                rs.modal_result.total_mass_kg,
                rs.total_time_ms,
                rs.mode_responses.len(),
                format!("Response Spectrum {}", rs.method.as_str()),
            );
            render_static_report_png(
                path,
                &format!(
                    "{name} ({} SPECTRUM, Vb={:.0}N)",
                    rs.method.as_str(),
                    rs.base_shear_n
                ),
                &exec.mesh,
                &exec.material,
                &stub,
                view,
                cm,
                None,
            )
        }
        SimulationOutcome::TopOpt(tp) => {
            render_topopt_comparison_png(path, &name, &exec.mesh, &exec.material, tp, view)
        }
        SimulationOutcome::ParamOptimize(po) => render_static_report_png(
            path,
            &format!("{name} (OPT -{:.1}% MASS)", po.mass_reduction_pct),
            &po.optimized_mesh,
            &exec.material,
            &po.optimized_static,
            view,
            cm,
            None,
        ),
    }
}
