use std::io::Write;
use std::path::Path;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use crate::error::Result;
use crate::math::Vec3;
use crate::mesh::VolumeMesh;
use crate::parallel::parallel_fill_mut;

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

// 9-stop bright-floor Inferno colormap (luminous indigo -> magenta -> fiery orange -> blazing gold-white;
// avoids near-black crush on cool fin tips while preserving full thermal dynamic range!)
const INFERNO_LUT: [[f64; 3]; 9] = [
    [0.1650, 0.0550, 0.3450],
    [0.2950, 0.0750, 0.4550],
    [0.4550, 0.1150, 0.4850],
    [0.6250, 0.1750, 0.4150],
    [0.7850, 0.2550, 0.3050],
    [0.9050, 0.3850, 0.1850],
    [0.9780, 0.5850, 0.0850],
    [0.9920, 0.8050, 0.2050],
    [0.9950, 0.9950, 0.7200],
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
    pub pixels: Vec<u8>,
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

    /// Fill a studio radial-vignette + vertical gradient backdrop inside a rectangle.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_studio_backdrop(
        &mut self,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        top: [u8; 3],
        bottom: [u8; 3],
        glow: [u8; 3],
    ) {
        let x1 = (x0 + w).min(self.width);
        let y1 = (y0 + h).min(self.height);
        let cx = x0 as f64 + w as f64 * 0.5;
        let cy = y0 as f64 + h as f64 * 0.48;
        let rx = (w as f64 * 0.55).max(1.0);
        let ry = (h as f64 * 0.55).max(1.0);
        let denom_y = (y1.saturating_sub(y0)).max(1) as f64;

        for y in y0..y1 {
            let ty = (y - y0) as f64 / denom_y;
            let dy = (y as f64 - cy) / ry;
            for x in x0..x1 {
                let dx = (x as f64 - cx) / rx;
                let r2 = dx * dx + dy * dy;
                let halo = (-r2 * 1.45).exp() * 0.24;
                let mut c = [0u8; 3];
                for ch in 0..3 {
                    let base = top[ch] as f64 * (1.0 - ty) + bottom[ch] as f64 * ty;
                    let v = base * (1.0 - halo) + glow[ch] as f64 * halo;
                    c[ch] = v.clamp(0.0, 255.0).round() as u8;
                }
                self.set_pixel(x, y, c);
            }
        }
    }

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
    pub fn get_pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let idx = (y * self.width + x) * 3;
        [self.pixels[idx], self.pixels[idx + 1], self.pixels[idx + 2]]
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

    /// Draw a Z-buffered depth-tested line segment with optional thickness.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_line_3d_z(
        &mut self,
        p0: [f64; 3],
        p1: [f64; 3],
        vp: Viewport,
        color: [u8; 3],
        alpha: f64,
        z_bias: f64,
        thick: bool,
    ) {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
        let offsets: &[(isize, isize, f64)] = if thick {
            &[(0, 0, 1.0), (1, 0, 0.55), (0, 1, 0.55)]
        } else {
            &[(0, 0, 1.0)]
        };
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let bx = (p0[0] + dx * t).round() as isize;
            let by = (p0[1] + dy * t).round() as isize;
            let z = p0[2] + (p1[2] - p0[2]) * t - z_bias;
            for &(ox, oy, w) in offsets {
                let x = bx + ox;
                let y = by + oy;
                if x >= vp.x as isize
                    && x < (vp.x + vp.w) as isize
                    && y >= vp.y as isize
                    && y < (vp.y + vp.h) as isize
                {
                    let idx = y as usize * self.width + x as usize;
                    if z <= self.zbuf[idx] {
                        self.blend_pixel(x, y, color, alpha * w);
                    }
                }
            }
        }
    }

    /// Encode this canvas as a compressed RGB PNG file using pure Rust `flate2`.
    pub fn to_png_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.width * self.height);
        out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(self.width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(self.height as u32).to_be_bytes());
        ihdr.push(8);
        ihdr.push(2);
        ihdr.push(0);
        ihdr.push(0);
        ihdr.push(0);
        write_png_chunk(&mut out, b"IHDR", &ihdr);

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
        crate::export::write_bytes_ensuring_dir(path, &self.to_png_bytes()?)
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
    pub forward: Vec3,
    pub center: Vec3,
    pub scale: f64,
    pub vp: Viewport,
}

impl OrthoCamera {
    pub fn auto_frame(
        points: &[Vec3],
        vp: Viewport,
        azimuth_deg: f64,
        elevation_deg: f64,
        fill_ratio: f64,
    ) -> Self {
        let az = azimuth_deg.to_radians();
        let el = elevation_deg.to_radians();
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

    #[inline]
    pub fn project(&self, p: Vec3) -> [f64; 3] {
        let d = p - self.center;
        let sx = self.vp.x as f64 + self.vp.w as f64 * 0.5 + d.dot(self.right) * self.scale;
        let sy = self.vp.y as f64 + self.vp.h as f64 * 0.5 - d.dot(self.up) * self.scale;
        let depth = -d.dot(self.forward);
        [sx, sy, depth]
    }

    /// Create a 2x-supersampled camera covering `[0..2*vp.w, 0..2*vp.h]`.
    fn supersampled_2x(&self) -> Self {
        Self {
            right: self.right,
            up: self.up,
            forward: self.forward,
            center: self.center,
            scale: self.scale * 2.0,
            vp: Viewport {
                x: 0,
                y: 0,
                w: self.vp.w * 2,
                h: self.vp.h * 2,
            },
        }
    }
}

/// Configuration for rendering a cinema-grade 3D FEA contour mesh into a viewport.
#[derive(Debug, Clone)]
pub struct MeshRenderOptions {
    pub colormap: Colormap,
    pub scalar_min: f64,
    pub scalar_max: f64,
    pub deform_scale: f64,
    pub show_undeformed_ghost: bool,
    pub show_mesh_edges: bool,
    pub show_feature_edges: bool,
    pub show_iso_contours: bool,
    /// Crease angle threshold (degrees) for smooth normal interpolation & feature edge extraction.
    pub smooth_angle_deg: f64,
    /// Enable 2x2 Supersampling Anti-Aliasing (SSAA) + Z-Buffer Vogel-Disk SSAO + Smooth Phong!
    pub ultra_quality: bool,
}

impl Default for MeshRenderOptions {
    fn default() -> Self {
        Self {
            colormap: Colormap::Turbo,
            scalar_min: 0.0,
            scalar_max: 1.0,
            deform_scale: 0.0,
            show_undeformed_ghost: false,
            show_mesh_edges: false,
            show_feature_edges: true,
            show_iso_contours: true,
            smooth_angle_deg: 50.0,
            ultra_quality: true,
        }
    }
}

/// Render a 3D FEA `VolumeMesh` with cinema-grade **2x2 SSAA**, **crease-aware per-pixel Phong shading**,
/// **Fresnel rim lighting**, **Z-buffer Vogel-disk SSAO**, and **per-pixel scientific colormap lookup**!
#[inline(never)]
pub fn render_mesh_contour(
    canvas: &mut Canvas,
    mesh: &VolumeMesh,
    nodal_scalars: &[f64],
    displacements: Option<&[Vec3]>,
    cam: &OrthoCamera,
    opts: &MeshRenderOptions,
) {
    let vp = cam.vp;
    if opts.ultra_quality {
        // Render into a 2x supersampled offscreen buffer seeded with the viewport's exact backdrop,
        // apply per-pixel Phong + SSAO at 2x resolution, then box-downsample cleanly into `canvas`!
        let sw = vp.w * 2;
        let sh = vp.h * 2;
        let mut hi = Canvas::new(sw, sh, [0, 0, 0]);
        // Copy 1x viewport backdrop to 2x canvas
        for y in 0..vp.h {
            for x in 0..vp.w {
                let bg = canvas.get_pixel(vp.x + x, vp.y + y);
                hi.set_pixel(2 * x, 2 * y, bg);
                hi.set_pixel(2 * x + 1, 2 * y, bg);
                hi.set_pixel(2 * x, 2 * y + 1, bg);
                hi.set_pixel(2 * x + 1, 2 * y + 1, bg);
            }
        }
        let cam2 = cam.supersampled_2x();
        render_mesh_direct(&mut hi, mesh, nodal_scalars, displacements, &cam2, opts, true);
        // Apply multi-threaded Z-buffer Vogel-disk Screen-Space Ambient Occlusion (SSAO) at 2x!
        apply_zbuffer_ssao(&mut hi, cam2.scale);

        // 2x2 SSAA downsample back into target viewport
        for y in 0..vp.h {
            for x in 0..vp.w {
                let p00 = hi.get_pixel(2 * x, 2 * y);
                let p10 = hi.get_pixel(2 * x + 1, 2 * y);
                let p01 = hi.get_pixel(2 * x, 2 * y + 1);
                let p11 = hi.get_pixel(2 * x + 1, 2 * y + 1);
                let avg = [
                    ((p00[0] as u16 + p10[0] as u16 + p01[0] as u16 + p11[0] as u16 + 2) >> 2)
                        as u8,
                    ((p00[1] as u16 + p10[1] as u16 + p01[1] as u16 + p11[1] as u16 + 2) >> 2)
                        as u8,
                    ((p00[2] as u16 + p10[2] as u16 + p01[2] as u16 + p11[2] as u16 + 2) >> 2)
                        as u8,
                ];
                canvas.set_pixel(vp.x + x, vp.y + y, avg);
                let z = hi.zbuf[2 * y * sw + 2 * x]
                    .min(hi.zbuf[2 * y * sw + 2 * x + 1])
                    .min(hi.zbuf[(2 * y + 1) * sw + 2 * x])
                    .min(hi.zbuf[(2 * y + 1) * sw + 2 * x + 1]);
                canvas.zbuf[(vp.y + y) * canvas.width + (vp.x + x)] = z;
            }
        }
    } else {
        render_mesh_direct(canvas, mesh, nodal_scalars, displacements, cam, opts, false);
    }
}

fn render_mesh_direct(
    canvas: &mut Canvas,
    mesh: &VolumeMesh,
    nodal_scalars: &[f64],
    displacements: Option<&[Vec3]>,
    cam: &OrthoCamera,
    opts: &MeshRenderOptions,
    is_2x: bool,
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

    // 1. Optional undeformed ghost wireframe (sharp CAD crease edges)
    if opts.show_undeformed_ghost && opts.deform_scale != 0.0 {
        let orig_edges = extract_crease_edges(&mesh.nodes, &mesh.surface_faces, 28.0);
        let lw = if is_2x { 2.0 } else { 1.2 };
        for (a, b) in orig_edges {
            let p0 = cam.project(mesh.nodes[a]);
            let p1 = cam.project(mesh.nodes[b]);
            canvas.draw_line_aa(p0[0], p0[1], p1[0], p1[1], lw, [176, 204, 232], 0.45);
        }
    }

    // 2. Compute face normals AND crease-aware smooth per-face-corner vertex normals!
    //    Faces meeting at angle < 42 deg share silky smooth interpolated normals (cylinders, fillets, organic SIMP);
    //    faces meeting at sharp CAD corners >= 42 deg preserve razor-crisp flat shading!
    let n_faces = mesh.surface_faces.len();
    let mut face_normals = Vec::with_capacity(n_faces);
    let mut node_faces: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for (fi, f) in mesh.surface_faces.iter().enumerate() {
        let p0 = deformed_nodes[f.nodes[0]];
        let p1 = deformed_nodes[f.nodes[1]];
        let p2 = deformed_nodes[f.nodes[2]];
        let nrm = (p1 - p0).cross(p2 - p0).normalized();
        face_normals.push(nrm);
        for &ni in &f.nodes {
            node_faces[ni].push(fi);
        }
    }
    let crease_cos = opts.smooth_angle_deg.to_radians().cos();

    // Three-point studio lighting (key + cool fill + warm rim)
    let key_light = (cam.forward * 0.62 + cam.up * 0.56 - cam.right * 0.54).normalized();
    let fill_light = (cam.forward * 0.42 - cam.up * 0.20 + cam.right * 0.88).normalized();
    let rim_light = (-cam.forward * 0.25 + cam.up * 0.72 + cam.right * 0.64).normalized();
    let inv_range = 1.0 / (opts.scalar_max - opts.scalar_min).max(1e-18);

    // 3. Per-pixel Phong-shaded scientific contour rasterization
    for (fi, f) in mesh.surface_faces.iter().enumerate() {
        let fnrm = face_normals[fi];
        let view_dot = fnrm.dot(cam.forward);
        if view_dot < -0.08 {
            continue;
        }
        let flip = if view_dot < 0.0 { -1.0 } else { 1.0 };

        // Compute crease-aware smooth normal at each corner of this face
        let mut corner_nrms = [Vec3::ZERO; 4];
        for (ci, &ni) in f.nodes.iter().enumerate() {
            let mut acc = fnrm;
            for &adj_fi in &node_faces[ni] {
                if adj_fi != fi {
                    let an = face_normals[adj_fi];
                    if an.dot(fnrm) >= crease_cos {
                        acc += an;
                    }
                }
            }
            let sn = acc.normalized();
            corner_nrms[ci] = if sn.norm_sq() > 0.5 { sn * flip } else { fnrm * flip };
        }

        if f.nodes.len() == 3 {
            rasterize_phong_tri(
                canvas,
                cam,
                &deformed_nodes,
                nodal_scalars,
                [f.nodes[0], f.nodes[1], f.nodes[2]],
                [corner_nrms[0], corner_nrms[1], corner_nrms[2]],
                key_light,
                fill_light,
                rim_light,
                opts.scalar_min,
                inv_range,
                opts.colormap,
                opts.show_iso_contours,
            );
        } else if f.nodes.len() == 4 {
            rasterize_phong_tri(
                canvas,
                cam,
                &deformed_nodes,
                nodal_scalars,
                [f.nodes[0], f.nodes[1], f.nodes[2]],
                [corner_nrms[0], corner_nrms[1], corner_nrms[2]],
                key_light,
                fill_light,
                rim_light,
                opts.scalar_min,
                inv_range,
                opts.colormap,
                opts.show_iso_contours,
            );
            rasterize_phong_tri(
                canvas,
                cam,
                &deformed_nodes,
                nodal_scalars,
                [f.nodes[0], f.nodes[2], f.nodes[3]],
                [corner_nrms[0], corner_nrms[2], corner_nrms[3]],
                key_light,
                fill_light,
                rim_light,
                opts.scalar_min,
                inv_range,
                opts.colormap,
                opts.show_iso_contours,
            );
        }
    }

    // 4. Ultra-subtle mesh edges (optional) + crisp CAD feature crease outlines
    let depth_span = (1.0 / cam.scale.max(1e-6)) * 2.5;
    if opts.show_mesh_edges {
        // Auto-fade mesh lines as mesh gets denser so high-res parts stay silky clean!
        let alpha = if n_faces > 15_000 {
            0.05
        } else if n_faces > 5_000 {
            0.09
        } else {
            0.14
        };
        for (fi, f) in mesh.surface_faces.iter().enumerate() {
            if face_normals[fi].dot(cam.forward) < -0.05 {
                continue;
            }
            let k = f.nodes.len();
            for i in 0..k {
                let p0 = cam.project(deformed_nodes[f.nodes[i]]);
                let p1 = cam.project(deformed_nodes[f.nodes[(i + 1) % k]]);
                canvas.draw_line_3d_z(p0, p1, cam.vp, [15, 23, 42], alpha, depth_span * 0.45, false);
            }
        }
    }
    if opts.show_feature_edges {
        let creases = extract_crease_edges(
            &deformed_nodes,
            &mesh.surface_faces,
            opts.smooth_angle_deg,
        );
        for (a, b) in creases {
            let p0 = cam.project(deformed_nodes[a]);
            let p1 = cam.project(deformed_nodes[b]);
            canvas.draw_line_3d_z(
                p0,
                p1,
                cam.vp,
                [12, 18, 30],
                0.44,
                depth_span * 0.85,
                is_2x,
            );
        }
    }
}

/// Multi-threaded Z-buffer Vogel-disk Screen-Space Ambient Occlusion (SSAO):
/// adds soft realistic ambient contact darkening inside bolt holes, fin gaps, fillets, and hollowed SIMP truss cavities!
fn apply_zbuffer_ssao(canvas: &mut Canvas, cam_scale_px_per_m: f64) {
    let w = canvas.width;
    let h = canvas.height;
    let zbuf = &canvas.zbuf;
    // Sample radius in 2x pixels (~14 px) and physical occlusion range in meters
    let radius_px = 14.0_f64;
    let world_radius = (radius_px / cam_scale_px_per_m.max(1.0)).max(1e-4);
    let bias = world_radius * 0.08;

    // 16-tap deterministic Vogel spiral kernel
    const N_TAPS: usize = 16;
    let mut taps = [(0isize, 0isize); N_TAPS];
    let golden = 2.399_963_229_728_653;
    for (k, slot) in taps.iter_mut().enumerate() {
        let r = ((k as f64 + 0.5) / N_TAPS as f64).sqrt() * radius_px;
        let theta = k as f64 * golden;
        *slot = ((r * theta.cos()).round() as isize, (r * theta.sin()).round() as isize);
    }

    let mut ao_buf = vec![1.0_f32; w * h];
    parallel_fill_mut(&mut ao_buf, 4096, |offset, slice| {
        for (i, slot) in slice.iter_mut().enumerate() {
            let idx = offset + i;
            let z0 = zbuf[idx];
            if !z0.is_finite() {
                continue;
            }
            let x = (idx % w) as isize;
            let y = (idx / w) as isize;
            let mut occ = 0.0_f64;
            for &(ox, oy) in &taps {
                let nx = x + ox;
                let ny = y + oy;
                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                    let zn = zbuf[ny as usize * w + nx as usize];
                    if zn.is_finite() {
                        let dz = z0 - zn; // positive means neighbor is closer to camera (occluding!)
                        if dz > bias && dz < world_radius * 2.4 {
                            let falloff = 1.0 - (dz / (world_radius * 2.4));
                            occ += falloff * falloff;
                        }
                    }
                }
            }
            let ao = (1.0 - (occ / N_TAPS as f64) * 0.85).clamp(0.56, 1.0);
            *slot = ao as f32;
        }
    });

    // Apply smooth AO darkening to rendered mesh pixels
    for (idx, &ao) in ao_buf.iter().enumerate() {
        if ao < 0.999 {
            let p = idx * 3;
            let f = ao as f64;
            canvas.pixels[p] = (canvas.pixels[p] as f64 * f).round() as u8;
            canvas.pixels[p + 1] = (canvas.pixels[p + 1] as f64 * f).round() as u8;
            canvas.pixels[p + 2] = (canvas.pixels[p + 2] as f64 * f).round() as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_phong_tri(
    canvas: &mut Canvas,
    cam: &OrthoCamera,
    nodes: &[Vec3],
    scalars: &[f64],
    tri: [usize; 3],
    nrms: [Vec3; 3],
    key_light: Vec3,
    fill_light: Vec3,
    rim_light: Vec3,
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
    let half_vec = (key_light + cam.forward).normalized();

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

                    // Interpolated smooth world normal (per-pixel Phong!)
                    let n = (nrms[0] * w0 + nrms[1] * w1 + nrms[2] * w2).normalized();
                    let diff_key = n.dot(key_light).max(0.0);
                    let diff_fill = n.dot(fill_light).max(0.0);
                    let diff_rim = n.dot(rim_light).max(0.0);
                    let ndv = n.dot(cam.forward).clamp(0.0, 1.0);
                    let fresnel = (1.0 - ndv).powi(3) * 0.22;
                    let ndh = n.dot(half_vec).max(0.0);
                    let spec = ndh.powf(48.0) * 0.24 + ndh.powf(12.0) * 0.07;
                    let shade = 0.46 + 0.46 * diff_key + 0.16 * diff_fill + 0.09 * diff_rim;

                    // Per-pixel colormap lookup from exact barycentric scalar field
                    let val = w0 * s0 + w1 * s1 + w2 * s2;
                    let t = ((val - s_min) * inv_range).clamp(0.0, 1.0);
                    let rgb = colormap.sample(t);

                    // Subtle crisp iso-contour bands (12 smooth intervals)
                    let iso_mul = if show_iso {
                        let bands = t * 12.0;
                        let frac = (bands - bands.round()).abs();
                        if frac < 0.018 { 0.90 } else { 1.0 }
                    } else {
                        1.0
                    };

                    let r = ((rgb[0] * shade + spec + fresnel * 0.65) * iso_mul).clamp(0.0, 1.0);
                    let g = ((rgb[1] * shade + spec + fresnel * 0.80) * iso_mul).clamp(0.0, 1.0);
                    let b = ((rgb[2] * shade + spec + fresnel * 1.00) * iso_mul).clamp(0.0, 1.0);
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
    let mut edge_normals: Vec<((usize, usize), Vec3)> = Vec::with_capacity(faces.len() * 4);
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
            edge_normals.push((key, nrm));
        }
    }
    crate::math::compact_sort_by(&mut edge_normals, |a, b| a.0.cmp(&b.0));
    let mut creases = Vec::new();
    let mut i = 0usize;
    while i < edge_normals.len() {
        let mut end = i + 1;
        while end < edge_normals.len() && edge_normals[end].0 == edge_normals[i].0 {
            end += 1;
        }
        let cnt = end - i;
        if cnt == 1 || (cnt >= 2 && edge_normals[i].1.dot(edge_normals[i + 1].1) < cos_thresh) {
            creases.push(edge_normals[i].0);
        }
        i = end;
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
