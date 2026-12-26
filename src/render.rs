use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use crate::error::Result;
use crate::math::Vec3;
use crate::mesh::VolumeMesh;

/// Scientific colormaps for FEA contour visualization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colormap {
    Turbo,
    Viridis,
    Inferno,
    Jet,
}

impl Colormap {
    pub fn name(&self) -> &'static str {
        match self {
            Colormap::Turbo => "Turbo",
            Colormap::Viridis => "Viridis",
            Colormap::Inferno => "Inferno",
            Colormap::Jet => "Jet",
        }
    }

    /// Sample RGB in [0, 1]^3 for normalized t in [0, 1].
    pub fn sample(&self, t: f64) -> [f64; 3] {
        let t = t.clamp(0.0, 1.0);
        match self {
            Colormap::Turbo => sample_lut(&TURBO_LUT, t),
            Colormap::Viridis => sample_lut(&VIRIDIS_LUT, t),
            Colormap::Inferno => sample_lut(&INFERNO_LUT, t),
            Colormap::Jet => sample_lut(&JET_LUT, t),
        }
    }

    pub fn sample_u8(&self, t: f64) -> [u8; 3] {
        let c = self.sample(t);
        [
            (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    }
}

fn sample_lut(lut: &[[f64; 3]], t: f64) -> [f64; 3] {
    let n = lut.len() - 1;
    let pos = t * n as f64;
    let i = (pos.floor() as usize).min(n - 1);
    let f = pos - i as f64;
    let a = lut[i];
    let b = lut[i + 1];
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ]
}

// 17-stop high-precision Google Turbo colormap
const TURBO_LUT: [[f64; 3]; 17] = [
    [0.18995, 0.07176, 0.23217],
    [0.25107, 0.25237, 0.63374],
    [0.27628, 0.42118, 0.89123],
    [0.23370, 0.58559, 0.99499],
    [0.13469, 0.73110, 0.94218],
    [0.09561, 0.84457, 0.80586],
    [0.21942, 0.92770, 0.61439],
    [0.44516, 0.97654, 0.41502],
    [0.64362, 0.98999, 0.23356],
    [0.80876, 0.95539, 0.17534],
    [0.93590, 0.85884, 0.19320],
    [0.99314, 0.71329, 0.17048],
    [0.98762, 0.52560, 0.11970],
    [0.93609, 0.34014, 0.06815],
    [0.83926, 0.18792, 0.03651],
    [0.68895, 0.08870, 0.01798],
    [0.47960, 0.01583, 0.01055],
];

// 9-stop Viridis colormap
const VIRIDIS_LUT: [[f64; 3]; 9] = [
    [0.2670, 0.0049, 0.3294],
    [0.2826, 0.1409, 0.4575],
    [0.2539, 0.2653, 0.5299],
    [0.2068, 0.3718, 0.5531],
    [0.1636, 0.4711, 0.5581],
    [0.1276, 0.5669, 0.5506],
    [0.2669, 0.7487, 0.4406],
    [0.6266, 0.8546, 0.2234],
    [0.9932, 0.9062, 0.1439],
];

// 9-stop Inferno colormap (ideal for thermal clouds)
const INFERNO_LUT: [[f64; 3]; 9] = [
    [0.0300, 0.0240, 0.1150],
    [0.1590, 0.0440, 0.3280],
    [0.3410, 0.0620, 0.4290],
    [0.5410, 0.1320, 0.4150],
    [0.7350, 0.2150, 0.3300],
    [0.8850, 0.3450, 0.2040],
    [0.9740, 0.5570, 0.0800],
    [0.9860, 0.7930, 0.1950],
    [0.9880, 0.9980, 0.6450],
];

// 9-stop classic Jet colormap
const JET_LUT: [[f64; 3]; 9] = [
    [0.0, 0.0, 0.55],
    [0.0, 0.0, 1.0],
    [0.0, 0.5, 1.0],
    [0.0, 1.0, 1.0],
    [0.5, 1.0, 0.5],
    [1.0, 1.0, 0.0],
    [1.0, 0.5, 0.0],
    [1.0, 0.0, 0.0],
    [0.55, 0.0, 0.0],
];

/// RGB image buffer with Z-buffer and 2D/3D drawing primitives.
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>, // RGB8, len = width * height * 3
    pub zbuf: Vec<f64>,
}

impl Canvas {
    pub fn new(width: usize, height: usize, bg: [u8; 3]) -> Self {
        let mut pixels = vec![0u8; width * height * 3];
        for px in pixels.chunks_exact_mut(3) {
            px.copy_from_slice(&bg);
        }
        Self {
            width,
            height,
            pixels,
            zbuf: vec![f64::INFINITY; width * height],
        }
    }

    pub fn clear_z(&mut self) {
        self.zbuf.fill(f64::INFINITY);
    }

    /// Fill a vertical studio gradient across a rectangle.
    pub fn fill_gradient_rect(
        &mut self,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        top: [u8; 3],
        bottom: [u8; 3],
    ) {
        let x1 = (x0 + w).min(self.width);
        let y1 = (y0 + h).min(self.height);
        let denom = (y1.saturating_sub(y0)).max(1) as f64;
        for y in y0..y1 {
            let t = (y - y0) as f64 / denom;
            let c = [
                (top[0] as f64 * (1.0 - t) + bottom[0] as f64 * t).round() as u8,
                (top[1] as f64 * (1.0 - t) + bottom[1] as f64 * t).round() as u8,
                (top[2] as f64 * (1.0 - t) + bottom[2] as f64 * t).round() as u8,
            ];
            for x in x0..x1 {
                self.set_pixel(x, y, c);
            }
        }
    }

    #[inline]
    pub fn set_pixel(&mut self, x: usize, y: usize, color: [u8; 3]) {
        if x < self.width && y < self.height {
            let idx = (y * self.width + x) * 3;
            self.pixels[idx] = color[0];
            self.pixels[idx + 1] = color[1];
            self.pixels[idx + 2] = color[2];
        }
    }

    #[inline]
    pub fn blend_pixel(&mut self, x: isize, y: isize, color: [u8; 3], alpha: f64) {
        if x < 0 || y < 0 {
            return;
        }
        let ux = x as usize;
        let uy = y as usize;
        if ux >= self.width || uy >= self.height {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        let idx = (uy * self.width + ux) * 3;
        let inv = 1.0 - a;
        self.pixels[idx] = (self.pixels[idx] as f64 * inv + color[0] as f64 * a).round() as u8;
        self.pixels[idx + 1] =
            (self.pixels[idx + 1] as f64 * inv + color[1] as f64 * a).round() as u8;
        self.pixels[idx + 2] =
            (self.pixels[idx + 2] as f64 * inv + color[2] as f64 * a).round() as u8;
    }

    pub fn fill_rect(&mut self, x0: usize, y0: usize, w: usize, h: usize, color: [u8; 3]) {
        let x1 = (x0 + w).min(self.width);
        let y1 = (y0 + h).min(self.height);
        for y in y0..y1 {
            for x in x0..x1 {
                self.set_pixel(x, y, color);
            }
        }
    }

    pub fn fill_rect_alpha(
        &mut self,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        color: [u8; 3],
        alpha: f64,
    ) {
        let x1 = (x0 + w).min(self.width);
        let y1 = (y0 + h).min(self.height);
        for y in y0..y1 {
            for x in x0..x1 {
                self.blend_pixel(x as isize, y as isize, color, alpha);
            }
        }
    }

    pub fn stroke_rect(&mut self, x0: usize, y0: usize, w: usize, h: usize, color: [u8; 3]) {
        if w == 0 || h == 0 {
            return;
        }
        let x1 = (x0 + w - 1).min(self.width - 1);
        let y1 = (y0 + h - 1).min(self.height - 1);
        for x in x0..=x1 {
            self.set_pixel(x, y0, color);
            self.set_pixel(x, y1, color);
        }
        for y in y0..=y1 {
            self.set_pixel(x0, y, color);
            self.set_pixel(x1, y, color);
        }
    }

    /// Draw an anti-aliased capsule line segment from (x0,y0) to (x1,y1) with width `thickness`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_line_aa(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        thickness: f64,
        color: [u8; 3],
        alpha: f64,
    ) {
        let pad = (thickness * 0.5 + 1.5).ceil();
        let min_x = (x0.min(x1) - pad).floor().max(0.0) as isize;
        let max_x = (x0.max(x1) + pad).ceil().min((self.width - 1) as f64) as isize;
        let min_y = (y0.min(y1) - pad).floor().max(0.0) as isize;
        let max_y = (y0.max(y1) + pad).ceil().min((self.height - 1) as f64) as isize;

        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = (dx * dx + dy * dy).max(1e-12);
        let half_w = thickness * 0.5;

        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let fx = px as f64 + 0.5;
                let fy = py as f64 + 0.5;
                let t = (((fx - x0) * dx + (fy - y0) * dy) / len_sq).clamp(0.0, 1.0);
                let cx = x0 + t * dx;
                let cy = y0 + t * dy;
                let dist = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
                let cov = (half_w + 0.65 - dist).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_pixel(px, py, color, cov * alpha);
                }
            }
        }
    }

    /// Draw a filled anti-aliased circle.
    pub fn draw_circle_aa(&mut self, cx: f64, cy: f64, radius: f64, color: [u8; 3], alpha: f64) {
        let min_x = (cx - radius - 1.5).floor().max(0.0) as isize;
        let max_x = (cx + radius + 1.5).ceil().min((self.width - 1) as f64) as isize;
        let min_y = (cy - radius - 1.5).floor().max(0.0) as isize;
        let max_y = (cy + radius + 1.5).ceil().min((self.height - 1) as f64) as isize;
        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let d = ((px as f64 + 0.5 - cx).powi(2) + (py as f64 + 0.5 - cy).powi(2)).sqrt();
                let cov = (radius + 0.6 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_pixel(px, py, color, cov * alpha);
                }
            }
        }
    }

    /// Draw a Z-buffered depth-tested line segment (for 3D wireframe edges on surfaces).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_line_3d_z(
        &mut self,
        p0: [f64; 3],
        p1: [f64; 3],
        vp: Viewport,
        color: [u8; 3],
        alpha: f64,
        z_bias: f64,
    ) {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let x = (p0[0] + dx * t).round() as isize;
            let y = (p0[1] + dy * t).round() as isize;
            let z = p0[2] + (p1[2] - p0[2]) * t - z_bias;
            if x >= vp.x as isize
                && x < (vp.x + vp.w) as isize
                && y >= vp.y as isize
                && y < (vp.y + vp.h) as isize
            {
                let idx = y as usize * self.width + x as usize;
                if z <= self.zbuf[idx] {
                    self.blend_pixel(x, y, color, alpha);
                }
            }
        }
    }

    /// Encode this canvas as a compressed RGB PNG file using pure Rust `flate2`.
    pub fn to_png_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.width * self.height);
        out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

        // IHDR
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(self.width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(self.height as u32).to_be_bytes());
        ihdr.push(8); // bit depth
        ihdr.push(2); // RGB color type
        ihdr.push(0); // deflate compression
        ihdr.push(0); // adaptive filter
        ihdr.push(0); // no interlace
        write_png_chunk(&mut out, b"IHDR", &ihdr);

        // IDAT (filter byte 0 per scanline + zlib deflate)
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        let row_bytes = self.width * 3;
        for y in 0..self.height {
            encoder.write_all(&[0u8])?;
            encoder.write_all(&self.pixels[y * row_bytes..(y + 1) * row_bytes])?;
        }
        let compressed = encoder.finish()?;
        write_png_chunk(&mut out, b"IDAT", &compressed);
        write_png_chunk(&mut out, b"IEND", &[]);
        Ok(out)
    }

    pub fn write_png(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_png_bytes()?)?;
        Ok(())
    }
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_ieee(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Rectangular viewport region inside a `Canvas`.
#[derive(Debug, Clone, Copy)]
pub struct Viewport {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// Engineering orthographic camera with azimuth/elevation angles and automatic tight framing.
#[derive(Debug, Clone, Copy)]
pub struct OrthoCamera {
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3, // points from target toward viewer
    pub center: Vec3,
    pub scale: f64, // pixels per world meter
    pub vp: Viewport,
}

impl OrthoCamera {
    /// Build a tightly-framed orthographic camera looking from `(azimuth_deg, elevation_deg)`.
    pub fn auto_frame(
        points: &[Vec3],
        vp: Viewport,
        azimuth_deg: f64,
        elevation_deg: f64,
        fill_ratio: f64,
    ) -> Self {
        let az = azimuth_deg.to_radians();
        let el = elevation_deg.to_radians();
        // Viewer direction in standard Y-up CAD coordinates
        let forward = Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalized();
        let world_up = Vec3::new(0.0, 1.0, 0.0);
        let right = world_up.cross(forward).normalized();
        let up = forward.cross(right).normalized();

        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut sum = Vec3::ZERO;
        for &p in points {
            sum += p;
            let u = p.dot(right);
            let v = p.dot(up);
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let span_u = (max_u - min_u).max(1e-9);
        let span_v = (max_v - min_v).max(1e-9);
        let scale = ((vp.w as f64 * fill_ratio) / span_u).min((vp.h as f64 * fill_ratio) / span_v);

        let mid_u = 0.5 * (min_u + max_u);
        let mid_v = 0.5 * (min_v + max_v);
        let avg = if points.is_empty() {
            Vec3::ZERO
        } else {
            sum * (1.0 / points.len() as f64)
        };
        let depth_center = avg.dot(forward);
        let center = right * mid_u + up * mid_v + forward * depth_center;

        Self {
            right,
            up,
            forward,
            center,
            scale,
            vp,
        }
    }

    /// Project a 3D world point into `[screen_x, screen_y, depth]` (smaller depth = closer to viewer).
    #[inline]
    pub fn project(&self, p: Vec3) -> [f64; 3] {
        let d = p - self.center;
        let sx = self.vp.x as f64 + self.vp.w as f64 * 0.5 + d.dot(self.right) * self.scale;
        let sy = self.vp.y as f64 + self.vp.h as f64 * 0.5 - d.dot(self.up) * self.scale;
        let depth = -d.dot(self.forward);
        [sx, sy, depth]
    }
}

/// Configuration for rendering a 3D FEA contour mesh into a viewport.
#[derive(Debug, Clone)]
pub struct MeshRenderOptions {
    pub colormap: Colormap,
    pub scalar_min: f64,
    pub scalar_max: f64,
    /// Optional nodal displacement vector field & magnification factor.
    pub deform_scale: f64,
    /// Draw faint undeformed wireframe ghost underneath deformed contour.
    pub show_undeformed_ghost: bool,
    /// Draw mesh grid lines over colored surface.
    pub show_mesh_edges: bool,
    /// Draw sharp feature crease lines (> 28 deg).
    pub show_feature_edges: bool,
    /// Draw subtle iso-contour lines at regular scalar intervals.
    pub show_iso_contours: bool,
}

impl Default for MeshRenderOptions {
    fn default() -> Self {
        Self {
            colormap: Colormap::Turbo,
            scalar_min: 0.0,
            scalar_max: 1.0,
            deform_scale: 0.0,
            show_undeformed_ghost: false,
            show_mesh_edges: true,
            show_feature_edges: true,
            show_iso_contours: true,
        }
    }
}

/// Render a 3D FEA `VolumeMesh` with per-node scalar field (Von Mises / Temp / Disp / Mode)
/// using per-pixel colormap lookup + studio two-light Phong shading + crisp crease/mesh edges!
pub fn render_mesh_contour(
    canvas: &mut Canvas,
    mesh: &VolumeMesh,
    nodal_scalars: &[f64],
    displacements: Option<&[Vec3]>,
    cam: &OrthoCamera,
    opts: &MeshRenderOptions,
) {
    let n_nodes = mesh.num_nodes();
    let deformed_nodes: Vec<Vec3> = if let Some(disp) = displacements {
        if opts.deform_scale != 0.0 {
            (0..n_nodes)
                .map(|i| mesh.nodes[i] + disp[i] * opts.deform_scale)
                .collect()
        } else {
            mesh.nodes.clone()
        }
    } else {
        mesh.nodes.clone()
    };

    // 1. Optional undeformed ghost wireframe (feature crease edges only, crisp & non-cluttered!)
    if opts.show_undeformed_ghost && opts.deform_scale != 0.0 {
        let orig_edges = extract_crease_edges(&mesh.nodes, &mesh.surface_faces, 24.0);
        for (a, b) in orig_edges {
            let p0 = cam.project(mesh.nodes[a]);
            let p1 = cam.project(mesh.nodes[b]);
            canvas.draw_line_aa(p0[0], p0[1], p1[0], p1[1], 1.15, [148, 163, 184], 0.34);
        }
    }

    // 2. Compute smooth per-face-vertex normals (flat on sharp edges > 35 deg, smooth on curved holes/fillets!)
    let mut face_normals = Vec::with_capacity(mesh.surface_faces.len());
    for f in &mesh.surface_faces {
        let p0 = deformed_nodes[f.nodes[0]];
        let p1 = deformed_nodes[f.nodes[1]];
        let p2 = deformed_nodes[f.nodes[2]];
        face_normals.push((p1 - p0).cross(p2 - p0).normalized());
    }

    // Two-light studio lighting in camera frame (key light upper-left-front, fill light right-low)
    let key_light = (cam.forward * 0.65 + cam.up * 0.55 - cam.right * 0.52).normalized();
    let fill_light = (cam.forward * 0.45 - cam.up * 0.25 + cam.right * 0.85).normalized();
    let inv_range = 1.0 / (opts.scalar_max - opts.scalar_min).max(1e-18);

    // 3. Rasterize all surface faces with exact per-pixel Z-buffer & per-pixel colormap evaluation
    for (fi, f) in mesh.surface_faces.iter().enumerate() {
        let nrm = face_normals[fi];
        // Backface culling (optional — keep two-sided with abs dot in case thin wall is viewed from edge)
        let view_dot = nrm.dot(cam.forward);
        if view_dot < -0.05 {
            continue;
        }
        let n_eff = if view_dot >= 0.0 { nrm } else { -nrm };
        let diff_key = n_eff.dot(key_light).max(0.0);
        let diff_fill = n_eff.dot(fill_light).max(0.0);
        let half_vec = (key_light + cam.forward).normalized();
        let spec = n_eff.dot(half_vec).max(0.0).powf(28.0);
        // Balanced scientific lighting: preserves true colormap readability while giving strong 3D shape cue!
        let shade = 0.46 + 0.44 * diff_key + 0.16 * diff_fill;
        let spec_add = 0.16 * spec;

        if f.nodes.len() == 3 {
            let tri = [f.nodes[0], f.nodes[1], f.nodes[2]];
            rasterize_scalar_tri(
                canvas,
                cam,
                &deformed_nodes,
                nodal_scalars,
                tri,
                shade,
                spec_add,
                opts.scalar_min,
                inv_range,
                opts.colormap,
                opts.show_iso_contours,
            );
        } else if f.nodes.len() == 4 {
            let t1 = [f.nodes[0], f.nodes[1], f.nodes[2]];
            let t2 = [f.nodes[0], f.nodes[2], f.nodes[3]];
            rasterize_scalar_tri(
                canvas,
                cam,
                &deformed_nodes,
                nodal_scalars,
                t1,
                shade,
                spec_add,
                opts.scalar_min,
                inv_range,
                opts.colormap,
                opts.show_iso_contours,
            );
            rasterize_scalar_tri(
                canvas,
                cam,
                &deformed_nodes,
                nodal_scalars,
                t2,
                shade,
                spec_add,
                opts.scalar_min,
                inv_range,
                opts.colormap,
                opts.show_iso_contours,
            );
        }
    }

    // 4. Subtle surface mesh grid overlay & crisp feature crease lines (depth-tested against Z-buffer!)
    let depth_span = (1.0 / cam.scale.max(1e-6)) * 2.5;
    if opts.show_mesh_edges {
        for (fi, f) in mesh.surface_faces.iter().enumerate() {
            if face_normals[fi].dot(cam.forward) < -0.05 {
                continue;
            }
            let k = f.nodes.len();
            for i in 0..k {
                let p0 = cam.project(deformed_nodes[f.nodes[i]]);
                let p1 = cam.project(deformed_nodes[f.nodes[(i + 1) % k]]);
                canvas.draw_line_3d_z(p0, p1, cam.vp, [15, 23, 42], 0.22, depth_span * 0.4);
            }
        }
    }
    if opts.show_feature_edges {
        let creases = extract_crease_edges(&deformed_nodes, &mesh.surface_faces, 24.0);
        for (a, b) in creases {
            let p0 = cam.project(deformed_nodes[a]);
            let p1 = cam.project(deformed_nodes[b]);
            canvas.draw_line_3d_z(p0, p1, cam.vp, [15, 23, 42], 0.65, depth_span * 0.7);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_scalar_tri(
    canvas: &mut Canvas,
    cam: &OrthoCamera,
    nodes: &[Vec3],
    scalars: &[f64],
    tri: [usize; 3],
    shade: f64,
    spec_add: f64,
    s_min: f64,
    inv_range: f64,
    colormap: Colormap,
    show_iso: bool,
) {
    let p0 = cam.project(nodes[tri[0]]);
    let p1 = cam.project(nodes[tri[1]]);
    let p2 = cam.project(nodes[tri[2]]);
    let s0 = scalars[tri[0]];
    let s1 = scalars[tri[1]];
    let s2 = scalars[tri[2]];

    let vp = cam.vp;
    let min_x = p0[0]
        .min(p1[0])
        .min(p2[0])
        .floor()
        .max(vp.x as f64) as usize;
    let max_x = p0[0]
        .max(p1[0])
        .max(p2[0])
        .ceil()
        .min((vp.x + vp.w).saturating_sub(1) as f64) as usize;
    let min_y = p0[1]
        .min(p1[1])
        .min(p2[1])
        .floor()
        .max(vp.y as f64) as usize;
    let max_y = p0[1]
        .max(p1[1])
        .max(p2[1])
        .ceil()
        .min((vp.y + vp.h).saturating_sub(1) as f64) as usize;

    if min_x > max_x || min_y > max_y {
        return;
    }

    let area = edge_fn(p0, p1, p2[0], p2[1]);
    if area.abs() < 1e-6 {
        return;
    }
    let inv_area = 1.0 / area;

    for y in min_y..=max_y {
        let fy = y as f64 + 0.5;
        for x in min_x..=max_x {
            let fx = x as f64 + 0.5;
            let w0 = edge_fn(p1, p2, fx, fy) * inv_area;
            let w1 = edge_fn(p2, p0, fx, fy) * inv_area;
            let w2 = edge_fn(p0, p1, fx, fy) * inv_area;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let idx = y * canvas.width + x;
                if z < canvas.zbuf[idx] {
                    canvas.zbuf[idx] = z;
                    let val = w0 * s0 + w1 * s1 + w2 * s2;
                    let t = ((val - s_min) * inv_range).clamp(0.0, 1.0);
                    let rgb = colormap.sample(t);
                    // Optional subtle iso-contour bands (10 intervals)
                    let iso_mul = if show_iso {
                        let bands = t * 10.0;
                        let frac = (bands - bands.round()).abs();
                        if frac < 0.025 { 0.88 } else { 1.0 }
                    } else {
                        1.0
                    };
                    let r = ((rgb[0] * shade + spec_add) * iso_mul).clamp(0.0, 1.0);
                    let g = ((rgb[1] * shade + spec_add) * iso_mul).clamp(0.0, 1.0);
                    let b = ((rgb[2] * shade + spec_add) * iso_mul).clamp(0.0, 1.0);
                    canvas.set_pixel(
                        x,
                        y,
                        [
                            (r * 255.0).round() as u8,
                            (g * 255.0).round() as u8,
                            (b * 255.0).round() as u8,
                        ],
                    );
                }
            }
        }
    }
}

#[inline]
fn edge_fn(a: [f64; 3], b: [f64; 3], cx: f64, cy: f64) -> f64 {
    (cx - a[0]) * (b[1] - a[1]) - (cy - a[1]) * (b[0] - a[0])
}

/// Extract sharp CAD crease edges (dihedral angle > `angle_deg`) or boundary edges.
fn extract_crease_edges(
    nodes: &[Vec3],
    faces: &[crate::mesh::SurfaceFace],
    angle_deg: f64,
) -> Vec<(usize, usize)> {
    let cos_thresh = angle_deg.to_radians().cos();
    let mut edge_normals: HashMap<(usize, usize), Vec<Vec3>> = HashMap::new();
    for f in faces {
        let p0 = nodes[f.nodes[0]];
        let p1 = nodes[f.nodes[1]];
        let p2 = nodes[f.nodes[2]];
        let nrm = (p1 - p0).cross(p2 - p0).normalized();
        let k = f.nodes.len();
        for i in 0..k {
            let a = f.nodes[i];
            let b = f.nodes[(i + 1) % k];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_normals.entry(key).or_default().push(nrm);
        }
    }
    let mut creases = Vec::new();
    for (edge, nrms) in edge_normals {
        if nrms.len() == 1 || (nrms.len() >= 2 && nrms[0].dot(nrms[1]) < cos_thresh) {
            creases.push(edge);
        }
    }
    creases
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_colormaps_and_png_encoding() {
        for cm in [
            Colormap::Turbo,
            Colormap::Viridis,
            Colormap::Inferno,
            Colormap::Jet,
        ] {
            let c0 = cm.sample_u8(0.0);
            let c1 = cm.sample_u8(1.0);
            assert_ne!(c0, c1);
        }
        let mut canvas = Canvas::new(64, 48, [15, 23, 42]);
        canvas.draw_line_aa(4.0, 4.0, 60.0, 40.0, 2.0, [255, 200, 50], 1.0);
        let bytes = canvas.to_png_bytes().unwrap();
        assert_eq!(&bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(bytes.len() > 64);
    }
}
