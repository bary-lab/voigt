use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

/// 3D vector in double precision.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn from_array(a: [f64; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }

    #[inline]
    pub const fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let n = self.norm();
        if n > 1e-15 {
            self * (1.0 / n)
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn min_comp(self, rhs: Self) -> Self {
        Self {
            x: self.x.min(rhs.x),
            y: self.y.min(rhs.y),
            z: self.z.min(rhs.z),
        }
    }

    #[inline]
    pub fn max_comp(self, rhs: Self) -> Self {
        Self {
            x: self.x.max(rhs.x),
            y: self.y.max(rhs.y),
            z: self.z.max(rhs.z),
        }
    }

    #[inline]
    pub fn lerp(self, rhs: Self, t: f64) -> Self {
        self * (1.0 - t) + rhs * t
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        Vec3::new(self * v.x, self * v.y, self * v.z)
    }
}

/// 3x3 matrix in row-major order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat3(pub [[f64; 3]; 3]);

impl Mat3 {
    #[inline]
    pub fn det(&self) -> f64 {
        let m = &self.0;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    #[inline]
    pub fn inverse(&self) -> Option<(Self, f64)> {
        let m = &self.0;
        let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
        let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
        let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
        let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
        if det.abs() < 1e-30 || !det.is_finite() {
            return None;
        }
        let inv_det = 1.0 / det;
        let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
        let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
        let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
        let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
        let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
        let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        Some((
            Self([
                [c00 * inv_det, c10 * inv_det, c20 * inv_det],
                [c01 * inv_det, c11 * inv_det, c21 * inv_det],
                [c02 * inv_det, c12 * inv_det, c22 * inv_det],
            ]),
            det,
        ))
    }

    #[inline]
    pub fn mul_vec(&self, v: [f64; 3]) -> [f64; 3] {
        let m = &self.0;
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }
}

/// Symmetric 3D Cauchy stress tensor in Voigt notation: [sxx, syy, szz, txy, tyz, tzx].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StressTensor {
    pub voigt: [f64; 6],
}

impl StressTensor {
    #[inline]
    pub const fn from_voigt(voigt: [f64; 6]) -> Self {
        Self { voigt }
    }

    /// Von Mises equivalent stress [Pa].
    #[inline]
    pub fn von_mises(&self) -> f64 {
        let [sxx, syy, szz, txy, tyz, tzx] = self.voigt;
        let d1 = sxx - syy;
        let d2 = syy - szz;
        let d3 = szz - sxx;
        let val = 0.5 * (d1 * d1 + d2 * d2 + d3 * d3 + 6.0 * (txy * txy + tyz * tyz + tzx * tzx));
        val.max(0.0).sqrt()
    }

    /// Hydrostatic (mean) stress [Pa].
    #[inline]
    pub fn mean_stress(&self) -> f64 {
        (self.voigt[0] + self.voigt[1] + self.voigt[2]) / 3.0
    }

    /// Principal stresses sorted descending: [sigma_1, sigma_2, sigma_3].
    pub fn principal_stresses(&self) -> [f64; 3] {
        let [sxx, syy, szz, txy, tyz, tzx] = self.voigt;
        let a = [[sxx, txy, tzx], [txy, syy, tyz], [tzx, tyz, szz]];
        let (mut evals, _) = symmetric_eigen_3x3(a);
        if evals[0] < evals[1] {
            evals.swap(0, 1);
        }
        if evals[1] < evals[2] {
            evals.swap(1, 2);
        }
        if evals[0] < evals[1] {
            evals.swap(0, 1);
        }
        evals
    }

    /// Maximum shear stress (Tresca / 2).
    pub fn max_shear(&self) -> f64 {
        let [s1, _, s3] = self.principal_stresses();
        0.5 * (s1 - s3)
    }
}

/// Unconditionally stable cyclic Jacobi eigensolver for a 3x3 real symmetric matrix.
/// Returns (eigenvalues, eigenvectors as columns in a 3x3 matrix).
pub fn symmetric_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let scale = a[0][0]
        .abs()
        .max(a[1][1].abs())
        .max(a[2][2].abs())
        .max(a[0][1].abs())
        .max(a[0][2].abs())
        .max(a[1][2].abs());
    if scale < 1e-30 {
        return ([0.0, 0.0, 0.0], v);
    }

    let pairs = [(0, 1), (0, 2), (1, 2)];
    for _ in 0..32 {
        let off = a[0][1].abs().max(a[0][2].abs()).max(a[1][2].abs());
        if off <= 1e-14 * scale {
            break;
        }
        for &(p, q) in &pairs {
            let apq = a[p][q];
            if apq.abs() <= 1e-15 * scale {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            let r = 3 - p - q;
            let apr = a[p][r];
            let aqr = a[q][r];
            a[p][r] = c * apr - s * aqr;
            a[r][p] = a[p][r];
            a[q][r] = s * apr + c * aqr;
            a[r][q] = a[q][r];

            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }

    ([a[0][0], a[1][1], a[2][2]], v)
}

/// 2-point Gauss-Legendre points on [-1, 1].
pub const GAUSS_2_PTS: [f64; 2] = [-0.577_350_269_189_625_7, 0.577_350_269_189_625_7];
pub const GAUSS_2_WTS: [f64; 2] = [1.0, 1.0];

/// 4-point symmetric Gauss quadrature on the reference tetrahedron (xi>=0, eta>=0, zeta>=0, sum<=1).
/// Exact for polynomials up to degree 2 (integrates TET10 B^T D B exactly).
/// Weights sum to 1/6 (the reference tetrahedron volume).
pub fn tet_gauss_4() -> [([f64; 3], f64); 4] {
    let a = 0.585_410_196_624_968_5; // (5 + 3*sqrt(5)) / 20
    let b = 0.138_196_601_125_010_5; // (5 - sqrt(5)) / 20
    let w = 1.0 / 24.0;
    [
        ([b, b, b], w),
        ([a, b, b], w),
        ([b, a, b], w),
        ([b, b, a], w),
    ]
}

/// 11-point degree-4 Gauss quadrature on the reference tetrahedron (exact for TET10 consistent mass M).
pub fn tet_gauss_11() -> [([f64; 3], f64); 11] {
    let v = 1.0 / 6.0;
    let w0 = -0.078_933_333_333_333_33 * v;
    let w1 = 0.045_733_333_333_333_33 * v;
    let w2 = 0.149_333_333_333_333_32 * v;
    let a1 = 0.785_714_285_714_285_7; // 11/14
    let b1 = 0.071_428_571_428_571_42; // 1/14
    let a2 = 0.399_403_576_166_799_2;
    let b2 = 0.100_596_423_833_200_78;
    [
        ([0.25, 0.25, 0.25], w0),
        ([a1, b1, b1], w1),
        ([b1, a1, b1], w1),
        ([b1, b1, a1], w1),
        ([b1, b1, b1], w1),
        ([a2, a2, b2], w2),
        ([a2, b2, a2], w2),
        ([b2, a2, a2], w2),
        ([a2, b2, b2], w2),
        ([b2, a2, b2], w2),
        ([b2, b2, a2], w2),
    ]
}

/// Dense symmetric matrix-vector dot product.
#[inline]
pub fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// L2 norm of a slice.
#[inline]
pub fn norm2(a: &[f64]) -> f64 {
    dot_slice(a, a).sqrt()
}

/// Small dense SPD Cholesky solver (A * x = b) for coarse grids and reduced eigenproblems.
pub fn dense_cholesky_solve(n: usize, a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-18 || !sum.is_finite() {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    Some(x)
}

/// Dense symmetric eigensolver (cyclic Jacobi) for general n x n symmetric matrices (e.g. subspace modal solve).
/// Returns eigenvalues sorted ascending and corresponding column eigenvectors.
pub fn dense_symmetric_eigen(n: usize, mut a: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        let evals = if n == 1 { vec![a[0]] } else { Vec::new() };
        return (evals, v);
    }

    let max_sweeps = 60;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let tau = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] -= t * apq;
                a[q * n + q] += t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let np = c * arp - s * arq;
                        let nq = s * arp + c * arq;
                        a[r * n + p] = np;
                        a[p * n + r] = np;
                        a[r * n + q] = nq;
                        a[q * n + r] = nq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut idx: Vec<usize> = (0..n).collect();
    compact_sort_by(&mut idx, |&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let evals: Vec<f64> = idx.iter().map(|&i| a[i * n + i]).collect();
    let mut evecs = vec![0.0; n * n];
    for (col_new, &col_old) in idx.iter().enumerate() {
        for row in 0..n {
            evecs[row * n + col_new] = v[row * n + col_old];
        }
    }
    (evals, evecs)
}

/// Trait adapter enabling single-instantiation O(N log N) in-place heapsort across all slice types
/// without pulling in Rust's multi-kilobyte `core::slice::sort` driftsort/ipnsort monomorphizations.
#[allow(clippy::len_without_is_empty)]
pub trait CompactSortable {
    fn len(&self) -> usize;
    fn is_less(&mut self, i: usize, j: usize) -> bool;
    fn swap(&mut self, i: usize, j: usize);
}

#[inline(never)]
pub fn compact_heapsort_dyn(s: &mut dyn CompactSortable) {
    let n = s.len();
    if n < 2 {
        return;
    }
    let sift = |s: &mut dyn CompactSortable, mut root: usize, end: usize| loop {
        let left = 2 * root + 1;
        if left >= end {
            break;
        }
        let mut max_c = left;
        let right = left + 1;
        if right < end && s.is_less(left, right) {
            max_c = right;
        }
        if s.is_less(root, max_c) {
            s.swap(root, max_c);
            root = max_c;
        } else {
            break;
        }
    };
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift(s, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        s.swap(0, end);
        sift(s, 0, end);
    }
}

/// Zero-allocation, O(N log N) worst-case, compact-code-size in-place sort by comparator.
pub fn compact_sort_by<T, F>(slice: &mut [T], cmp: F)
where
    F: FnMut(&T, &T) -> std::cmp::Ordering,
{
    struct Adapter<'a, T, F> {
        slice: &'a mut [T],
        cmp: F,
    }
    impl<T, F: FnMut(&T, &T) -> std::cmp::Ordering> CompactSortable for Adapter<'_, T, F> {
        fn len(&self) -> usize {
            self.slice.len()
        }
        fn is_less(&mut self, i: usize, j: usize) -> bool {
            (self.cmp)(&self.slice[i], &self.slice[j]) == std::cmp::Ordering::Less
        }
        fn swap(&mut self, i: usize, j: usize) {
            self.slice.swap(i, j);
        }
    }
    let mut a = Adapter { slice, cmp };
    compact_heapsort_dyn(&mut a);
}

/// Ascending sort for `usize` slices delegating to single-instantiation `compact_heapsort_dyn`.
#[inline(never)]
pub fn compact_sort_usize(slice: &mut [usize]) {
    compact_sort_by(slice, |a, b| a.cmp(b));
}

/// Ascending `total_cmp` sort for `f64` slices delegating to single-instantiation `compact_heapsort_dyn`.
#[inline(never)]
pub fn compact_sort_f64(slice: &mut [f64]) {
    compact_sort_by(slice, |a, b| a.total_cmp(b));
}

/// 3-element ascending sort network (avoids `slice::sort` monomorphization).
#[inline]
pub fn sort3_usize(a: &mut [usize; 3]) {
    if a[0] > a[1] {
        a.swap(0, 1);
    }
    if a[1] > a[2] {
        a.swap(1, 2);
    }
    if a[0] > a[1] {
        a.swap(0, 1);
    }
}

/// 4-element ascending sort network (5 comparisons).
#[inline]
pub fn sort4_usize(a: &mut [usize; 4]) {
    if a[0] > a[1] {
        a.swap(0, 1);
    }
    if a[2] > a[3] {
        a.swap(2, 3);
    }
    if a[0] > a[2] {
        a.swap(0, 2);
    }
    if a[1] > a[3] {
        a.swap(1, 3);
    }
    if a[1] > a[2] {
        a.swap(1, 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_principal_stresses_and_von_mises() {
        // Pure uniaxial tension 100 MPa -> principals [100, 0, 0], VM = 100
        let s = StressTensor::from_voigt([100e6, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((s.von_mises() - 100e6).abs() < 1e-6);
        let p = s.principal_stresses();
        assert!((p[0] - 100e6).abs() < 1e-5);
        assert!(p[1].abs() < 1e-5);
        assert!(p[2].abs() < 1e-5);

        // Pure shear tau_xy = 50 MPa -> principals [50, 0, -50], VM = sqrt(3)*50
        let sh = StressTensor::from_voigt([0.0, 0.0, 0.0, 50e6, 0.0, 0.0]);
        assert!((sh.von_mises() - 50e6 * 3.0_f64.sqrt()).abs() < 1e-4);
        let ps = sh.principal_stresses();
        assert!((ps[0] - 50e6).abs() < 1e-4);
        assert!(ps[1].abs() < 1e-4);
        assert!((ps[2] + 50e6).abs() < 1e-4);
    }

    #[test]
    fn test_tet_quadrature_exactness() {
        let q4 = tet_gauss_4();
        let sum_w: f64 = q4.iter().map(|(_, w)| *w).sum();
        assert!((sum_w - 1.0 / 6.0).abs() < 1e-14);
        // Integral of x^2 over unit tet is 2!/(2+3)! = 2/120 = 1/60
        let ix2: f64 = q4.iter().map(|(p, w)| p[0] * p[0] * w).sum();
        assert!((ix2 - 1.0 / 60.0).abs() < 1e-14);

        // 11-point rule exact up to degree 4: integral of x^4 over unit tet is 4!/7! = 1/210
        let q11 = tet_gauss_11();
        let ix4: f64 = q11.iter().map(|(p, w)| p[0].powi(4) * w).sum();
        assert!((ix4 - 1.0 / 210.0).abs() < 1e-12);
    }

    #[test]
    fn test_dense_eigen_and_cholesky() {
        let a = vec![4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
        let b = vec![5.0, 5.0, 3.0];
        let x = dense_cholesky_solve(3, &a, &b).unwrap();
        for xi in x {
            assert!((xi - 1.0).abs() < 1e-12);
        }
        let (evals, evecs) = dense_symmetric_eigen(3, a.clone());
        assert!(evals[0] < evals[1] && evals[1] < evals[2]);
        // Check A * v0 = lambda0 * v0
        for row in 0..3 {
            let mut av = 0.0;
            for col in 0..3 {
                av += a[row * 3 + col] * evecs[col * 3];
            }
            assert!((av - evals[0] * evecs[row * 3]).abs() < 1e-10);
        }
    }
}
