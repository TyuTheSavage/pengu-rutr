//! Response layout: per `n`-sample partition, `2n` floats = bins 0..n-1 of the 2n-point FFT of [s_(p-1), s_p], re/im interleaved.
//! No Nyquist bin: recovered from the window overlap. A last `2n`-float block starting `0xfffface1` ends the response.
//! Scale is the unnormalised FFT: inverse / 2n gives the band gains the title mix expects [inference from band gains].

use std::sync::{Arc, Mutex, OnceLock, Weak};

pub(super) const END: u32 = 0xffff_ace1;

struct StageTwiddles {
    stride: usize,
    w1_re: Vec<f32>,
    w1_im: Vec<f32>,
    w2_re: Vec<f32>,
    w2_im: Vec<f32>,
    w3_re: Vec<f32>,
    w3_im: Vec<f32>,
}

pub(super) struct Fft {
    n: usize,
    first_radix2: bool,
    perm: Vec<u32>,
    inv_perm: Vec<u32>,
    stages: Vec<StageTwiddles>,
}

impl Fft {
    pub(super) fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2);
        let log2 = n.trailing_zeros() as usize;
        let first_radix2 = (log2 & 1) == 1;
        let mut radices = Vec::new();
        if first_radix2 {
            radices.push(2usize);
        }
        radices.extend(std::iter::repeat_n(4usize, log2 / 2));

        let mut perm = vec![0u32; n];
        let mut inv_perm = vec![0u32; n];
        for (dst, entry) in perm.iter_mut().enumerate() {
            let mut idx = dst;
            let mut src = 0usize;
            for &r in &radices {
                src = src * r + (idx % r);
                idx /= r;
            }
            *entry = src as u32;
            inv_perm[src] = dst as u32;
        }

        let mut stages = Vec::new();
        let mut stride = if first_radix2 { 2 } else { 1 };
        while stride * 4 <= n {
            let m = stride * 4;
            let mut w1_re = Vec::with_capacity(stride);
            let mut w1_im = Vec::with_capacity(stride);
            let mut w2_re = Vec::with_capacity(stride);
            let mut w2_im = Vec::with_capacity(stride);
            let mut w3_re = Vec::with_capacity(stride);
            let mut w3_im = Vec::with_capacity(stride);
            for k in 0..stride {
                let a1 = -2.0 * std::f64::consts::PI * k as f64 / m as f64;
                let a2 = 2.0 * a1;
                let a3 = 3.0 * a1;
                w1_re.push(a1.cos() as f32);
                w1_im.push(a1.sin() as f32);
                w2_re.push(a2.cos() as f32);
                w2_im.push(a2.sin() as f32);
                w3_re.push(a3.cos() as f32);
                w3_im.push(a3.sin() as f32);
            }
            stages.push(StageTwiddles {
                stride,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
                w3_re,
                w3_im,
            });
            stride *= 4;
        }

        Self {
            n,
            first_radix2,
            perm,
            inv_perm,
            stages,
        }
    }

    /// In place; `inverse` turns the twiddles around and does not scale.
    #[cfg(test)]
    pub(super) fn run(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        debug_assert!(re.len() == n && im.len() == n);
        let mut tmp_re = vec![0f32; n];
        let mut tmp_im = vec![0f32; n];
        for (dst, &src) in self.perm.iter().enumerate() {
            let s = src as usize;
            tmp_re[dst] = re[s];
            tmp_im[dst] = im[s];
        }
        re.copy_from_slice(&tmp_re);
        im.copy_from_slice(&tmp_im);
        self.run_permuted(re, im, inverse);
    }

    /// Runs butterflies in place assuming `(re, im)` is already in `perm` order.
    #[inline]
    fn run_permuted(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        debug_assert!(re.len() == n && im.len() == n);

        if self.first_radix2 {
            let mut i = 0;
            while i < n {
                let (ar, ai) = (re[i], im[i]);
                let (br, bi) = (re[i + 1], im[i + 1]);
                re[i] = ar + br;
                im[i] = ai + bi;
                re[i + 1] = ar - br;
                im[i + 1] = ai - bi;
                i += 2;
            }
        }

        for stage in &self.stages {
            let stride = stage.stride;
            if stride == 1 {
                if inverse {
                    let mut i = 0;
                    while i < n {
                        let (r0, i0) = (re[i], im[i]);
                        let (r1, i1) = (re[i + 1], im[i + 1]);
                        let (r2, i2) = (re[i + 2], im[i + 2]);
                        let (r3, i3) = (re[i + 3], im[i + 3]);
                        let (u0r, u0i) = (r0 + r2, i0 + i2);
                        let (u1r, u1i) = (r0 - r2, i0 - i2);
                        let (u2r, u2i) = (r1 + r3, i1 + i3);
                        let (u3r, u3i) = (r1 - r3, i1 - i3);
                        re[i] = u0r + u2r;
                        im[i] = u0i + u2i;
                        re[i + 2] = u0r - u2r;
                        im[i + 2] = u0i - u2i;
                        re[i + 1] = u1r - u3i;
                        im[i + 1] = u1i + u3r;
                        re[i + 3] = u1r + u3i;
                        im[i + 3] = u1i - u3r;
                        i += 4;
                    }
                } else {
                    let mut i = 0;
                    while i < n {
                        let (r0, i0) = (re[i], im[i]);
                        let (r1, i1) = (re[i + 1], im[i + 1]);
                        let (r2, i2) = (re[i + 2], im[i + 2]);
                        let (r3, i3) = (re[i + 3], im[i + 3]);
                        let (u0r, u0i) = (r0 + r2, i0 + i2);
                        let (u1r, u1i) = (r0 - r2, i0 - i2);
                        let (u2r, u2i) = (r1 + r3, i1 + i3);
                        let (u3r, u3i) = (r1 - r3, i1 - i3);
                        re[i] = u0r + u2r;
                        im[i] = u0i + u2i;
                        re[i + 2] = u0r - u2r;
                        im[i + 2] = u0i - u2i;
                        re[i + 1] = u1r + u3i;
                        im[i + 1] = u1i - u3r;
                        re[i + 3] = u1r - u3i;
                        im[i + 3] = u1i + u3r;
                        i += 4;
                    }
                }
                continue;
            }

            #[cfg(target_arch = "x86_64")]
            if stride >= 8
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                // SAFETY: runtime-checked avx2+fma; stride is a power of 2 >= 8.
                unsafe {
                    radix4_stage_avx2(re, im, stage, inverse);
                }
                continue;
            }

            radix4_stage_scalar(re, im, stage, inverse);
        }
    }
}

#[inline]
fn radix4_stage_scalar(re: &mut [f32], im: &mut [f32], stage: &StageTwiddles, inverse: bool) {
    let n = re.len();
    let s = stage.stride;
    let m = 4 * s;
    let sign = if inverse { -1.0f32 } else { 1.0f32 };
    let mut start = 0;
    while start < n {
        for k in 0..s {
            let (i0, i1, i2, i3) = (
                start + k,
                start + k + s,
                start + k + 2 * s,
                start + k + 3 * s,
            );
            let (t0r, t0i) = (re[i0], im[i0]);

            let (w1r, w1i) = (stage.w1_re[k], sign * stage.w1_im[k]);
            let (a1r, a1i) = (re[i1], im[i1]);
            let t1r = a1r * w1r - a1i * w1i;
            let t1i = a1r * w1i + a1i * w1r;

            let (w2r, w2i) = (stage.w2_re[k], sign * stage.w2_im[k]);
            let (a2r, a2i) = (re[i2], im[i2]);
            let t2r = a2r * w2r - a2i * w2i;
            let t2i = a2r * w2i + a2i * w2r;

            let (w3r, w3i) = (stage.w3_re[k], sign * stage.w3_im[k]);
            let (a3r, a3i) = (re[i3], im[i3]);
            let t3r = a3r * w3r - a3i * w3i;
            let t3i = a3r * w3i + a3i * w3r;

            let (u0r, u0i) = (t0r + t2r, t0i + t2i);
            let (u1r, u1i) = (t0r - t2r, t0i - t2i);
            let (u2r, u2i) = (t1r + t3r, t1i + t3i);
            let (u3r, u3i) = (t1r - t3r, t1i - t3i);

            re[i0] = u0r + u2r;
            im[i0] = u0i + u2i;
            re[i2] = u0r - u2r;
            im[i2] = u0i - u2i;
            if inverse {
                re[i1] = u1r - u3i;
                im[i1] = u1i + u3r;
                re[i3] = u1r + u3i;
                im[i3] = u1i - u3r;
            } else {
                re[i1] = u1r + u3i;
                im[i1] = u1i - u3r;
                re[i3] = u1r - u3i;
                im[i3] = u1i + u3r;
            }
        }
        start += m;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn radix4_stage_avx2(re: &mut [f32], im: &mut [f32], stage: &StageTwiddles, inverse: bool) {
    use std::arch::x86_64::*;

    let n = re.len();
    let s = stage.stride;
    let m = 4 * s;
    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();
    let w1r_ptr = stage.w1_re.as_ptr();
    let w1i_ptr = stage.w1_im.as_ptr();
    let w2r_ptr = stage.w2_re.as_ptr();
    let w2i_ptr = stage.w2_im.as_ptr();
    let w3r_ptr = stage.w3_re.as_ptr();
    let w3i_ptr = stage.w3_im.as_ptr();

    let mut start = 0;
    if inverse {
        while start < n {
            let mut k = 0;
            while k < s {
                let p0 = start + k;
                let p1 = p0 + s;
                let p2 = p1 + s;
                let p3 = p2 + s;
                unsafe {
                    let t0r = _mm256_loadu_ps(re_ptr.add(p0));
                    let t0i = _mm256_loadu_ps(im_ptr.add(p0));

                    let a1r = _mm256_loadu_ps(re_ptr.add(p1));
                    let a1i = _mm256_loadu_ps(im_ptr.add(p1));
                    let w1r = _mm256_loadu_ps(w1r_ptr.add(k));
                    let w1i = _mm256_loadu_ps(w1i_ptr.add(k));
                    // conj twiddle: (a1r * w1r + a1i * w1i, a1i * w1r - a1r * w1i)
                    let t1r = _mm256_fmadd_ps(a1r, w1r, _mm256_mul_ps(a1i, w1i));
                    let t1i = _mm256_fmsub_ps(a1i, w1r, _mm256_mul_ps(a1r, w1i));

                    let a2r = _mm256_loadu_ps(re_ptr.add(p2));
                    let a2i = _mm256_loadu_ps(im_ptr.add(p2));
                    let w2r = _mm256_loadu_ps(w2r_ptr.add(k));
                    let w2i = _mm256_loadu_ps(w2i_ptr.add(k));
                    let t2r = _mm256_fmadd_ps(a2r, w2r, _mm256_mul_ps(a2i, w2i));
                    let t2i = _mm256_fmsub_ps(a2i, w2r, _mm256_mul_ps(a2r, w2i));

                    let a3r = _mm256_loadu_ps(re_ptr.add(p3));
                    let a3i = _mm256_loadu_ps(im_ptr.add(p3));
                    let w3r = _mm256_loadu_ps(w3r_ptr.add(k));
                    let w3i = _mm256_loadu_ps(w3i_ptr.add(k));
                    let t3r = _mm256_fmadd_ps(a3r, w3r, _mm256_mul_ps(a3i, w3i));
                    let t3i = _mm256_fmsub_ps(a3i, w3r, _mm256_mul_ps(a3r, w3i));

                    let u0r = _mm256_add_ps(t0r, t2r);
                    let u0i = _mm256_add_ps(t0i, t2i);
                    let u1r = _mm256_sub_ps(t0r, t2r);
                    let u1i = _mm256_sub_ps(t0i, t2i);
                    let u2r = _mm256_add_ps(t1r, t3r);
                    let u2i = _mm256_add_ps(t1i, t3i);
                    let u3r = _mm256_sub_ps(t1r, t3r);
                    let u3i = _mm256_sub_ps(t1i, t3i);

                    _mm256_storeu_ps(re_ptr.add(p0), _mm256_add_ps(u0r, u2r));
                    _mm256_storeu_ps(im_ptr.add(p0), _mm256_add_ps(u0i, u2i));
                    _mm256_storeu_ps(re_ptr.add(p2), _mm256_sub_ps(u0r, u2r));
                    _mm256_storeu_ps(im_ptr.add(p2), _mm256_sub_ps(u0i, u2i));
                    _mm256_storeu_ps(re_ptr.add(p1), _mm256_sub_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p1), _mm256_add_ps(u1i, u3r));
                    _mm256_storeu_ps(re_ptr.add(p3), _mm256_add_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p3), _mm256_sub_ps(u1i, u3r));
                }
                k += 8;
            }
            start += m;
        }
    } else {
        while start < n {
            let mut k = 0;
            while k < s {
                let p0 = start + k;
                let p1 = p0 + s;
                let p2 = p1 + s;
                let p3 = p2 + s;
                unsafe {
                    let t0r = _mm256_loadu_ps(re_ptr.add(p0));
                    let t0i = _mm256_loadu_ps(im_ptr.add(p0));

                    let a1r = _mm256_loadu_ps(re_ptr.add(p1));
                    let a1i = _mm256_loadu_ps(im_ptr.add(p1));
                    let w1r = _mm256_loadu_ps(w1r_ptr.add(k));
                    let w1i = _mm256_loadu_ps(w1i_ptr.add(k));
                    let t1r = _mm256_fmsub_ps(a1r, w1r, _mm256_mul_ps(a1i, w1i));
                    let t1i = _mm256_fmadd_ps(a1r, w1i, _mm256_mul_ps(a1i, w1r));

                    let a2r = _mm256_loadu_ps(re_ptr.add(p2));
                    let a2i = _mm256_loadu_ps(im_ptr.add(p2));
                    let w2r = _mm256_loadu_ps(w2r_ptr.add(k));
                    let w2i = _mm256_loadu_ps(w2i_ptr.add(k));
                    let t2r = _mm256_fmsub_ps(a2r, w2r, _mm256_mul_ps(a2i, w2i));
                    let t2i = _mm256_fmadd_ps(a2r, w2i, _mm256_mul_ps(a2i, w2r));

                    let a3r = _mm256_loadu_ps(re_ptr.add(p3));
                    let a3i = _mm256_loadu_ps(im_ptr.add(p3));
                    let w3r = _mm256_loadu_ps(w3r_ptr.add(k));
                    let w3i = _mm256_loadu_ps(w3i_ptr.add(k));
                    let t3r = _mm256_fmsub_ps(a3r, w3r, _mm256_mul_ps(a3i, w3i));
                    let t3i = _mm256_fmadd_ps(a3r, w3i, _mm256_mul_ps(a3i, w3r));

                    let u0r = _mm256_add_ps(t0r, t2r);
                    let u0i = _mm256_add_ps(t0i, t2i);
                    let u1r = _mm256_sub_ps(t0r, t2r);
                    let u1i = _mm256_sub_ps(t0i, t2i);
                    let u2r = _mm256_add_ps(t1r, t3r);
                    let u2i = _mm256_add_ps(t1i, t3i);
                    let u3r = _mm256_sub_ps(t1r, t3r);
                    let u3i = _mm256_sub_ps(t1i, t3i);

                    _mm256_storeu_ps(re_ptr.add(p0), _mm256_add_ps(u0r, u2r));
                    _mm256_storeu_ps(im_ptr.add(p0), _mm256_add_ps(u0i, u2i));
                    _mm256_storeu_ps(re_ptr.add(p2), _mm256_sub_ps(u0r, u2r));
                    _mm256_storeu_ps(im_ptr.add(p2), _mm256_sub_ps(u0i, u2i));
                    _mm256_storeu_ps(re_ptr.add(p1), _mm256_add_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p1), _mm256_sub_ps(u1i, u3r));
                    _mm256_storeu_ps(re_ptr.add(p3), _mm256_sub_ps(u1r, u3i));
                    _mm256_storeu_ps(im_ptr.add(p3), _mm256_add_ps(u1i, u3r));
                }
                k += 8;
            }
            start += m;
        }
    }
}

/// Packed spectra of length `block`: `re[0]` is DC, `im[0]` is Nyquist, `re[k], im[k]` is bin `k`.
struct Rfft {
    block: usize,
    cfft: Fft,
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl Rfft {
    fn new(block: usize) -> Self {
        assert!(block.is_power_of_two() && block >= 2);
        let half = block / 2;
        let mut tw_re = Vec::with_capacity(half + 1);
        let mut tw_im = Vec::with_capacity(half + 1);
        for k in 0..=half {
            let angle = -std::f64::consts::PI * k as f64 / block as f64;
            tw_re.push(angle.cos() as f32);
            tw_im.push(angle.sin() as f32);
        }
        Self {
            block,
            cfft: Fft::new(block),
            tw_re,
            tw_im,
        }
    }

    fn forward(&self, first: &[f32], second: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let m = self.block;
        let half = m / 2;
        debug_assert!(first.len() == m && second.len() == m);
        debug_assert!(out_re.len() == m && out_im.len() == m);

        for (dst, &src) in self.cfft.perm.iter().enumerate() {
            let t = src as usize;
            if t < half {
                let idx = 2 * t;
                out_re[dst] = first[idx];
                out_im[dst] = first[idx + 1];
            } else {
                let idx = 2 * (t - half);
                out_re[dst] = second[idx];
                out_im[dst] = second[idx + 1];
            }
        }

        self.cfft.run_permuted(out_re, out_im, false);

        let (z0r, z0i) = (out_re[0], out_im[0]);
        out_re[0] = z0r + z0i;
        out_im[0] = z0r - z0i;

        for k in 1..half {
            let j = m - k;
            let (ar, ai) = (out_re[k], out_im[k]);
            let (br, bi) = (out_re[j], out_im[j]);
            let er = 0.5 * (ar + br);
            let ei = 0.5 * (ai - bi);
            let or = 0.5 * (ai + bi);
            let oi = 0.5 * (br - ar);
            let (wr, wi) = (self.tw_re[k], self.tw_im[k]);
            let tr = or * wr - oi * wi;
            let ti = or * wi + oi * wr;
            out_re[k] = er + tr;
            out_im[k] = ei + ti;
            out_re[j] = er - tr;
            out_im[j] = ti - ei;
        }
        out_im[half] = -out_im[half];
    }

    /// Inverse real FFT of packed spectrum `(in_re, in_im)` using scratch `(work_re, work_im)`,
    /// writing the second half (samples `block..2*block`, scaled by `1 / (2 * block)`) into `output`.
    fn inverse_second_half(
        &self,
        in_re: &[f32],
        in_im: &[f32],
        work_re: &mut [f32],
        work_im: &mut [f32],
        output: &mut [f32],
    ) {
        let m = self.block;
        let half = m / 2;
        debug_assert!(in_re.len() == m && in_im.len() == m);
        debug_assert!(work_re.len() == m && work_im.len() == m && output.len() == m);

        let inv_perm = &self.cfft.inv_perm;
        let half_scale = 0.5 / m as f32;

        let p0 = inv_perm[0] as usize;
        let (dc, nyq) = (in_re[0], in_im[0]);
        work_re[p0] = (dc + nyq) * half_scale;
        work_im[p0] = (dc - nyq) * half_scale;

        for k in 1..half {
            let j = m - k;
            let (ar, ai) = (in_re[k], in_im[k]);
            let (br, bi) = (in_re[j], in_im[j]);
            let er = (ar + br) * half_scale;
            let ei = (ai - bi) * half_scale;
            let dr = (ar - br) * half_scale;
            let di = (ai + bi) * half_scale;
            let (wr, wi) = (self.tw_re[k], self.tw_im[k]);
            let or = dr * wr + di * wi;
            let oi = di * wr - dr * wi;
            let pk = inv_perm[k] as usize;
            let pj = inv_perm[j] as usize;
            work_re[pk] = er - oi;
            work_im[pk] = ei + or;
            work_re[pj] = er + oi;
            work_im[pj] = or - ei;
        }
        let ph = inv_perm[half] as usize;
        let scale = 1.0 / m as f32;
        work_re[ph] = in_re[half] * scale;
        work_im[ph] = -in_im[half] * scale;

        self.cfft.run_permuted(work_re, work_im, true);

        for (k, chunk) in output.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            chunk[0] = work_re[half + k];
            chunk[1] = work_im[half + k];
        }
    }
}

pub(super) fn response(ir: &[f32], block: usize, fft: &Fft) -> Option<Vec<f32>> {
    let stored = 2 * block;
    if fft.n != stored || ir.len() < stored || !ir.len().is_multiple_of(stored) {
        return None;
    }
    let end = ir.len() - stored;
    if ir[end].to_bits() != END || ir[..end].iter().any(|f| !f.is_finite()) {
        return None;
    }
    let (mut re, mut im) = (vec![0f32; stored], vec![0f32; stored]);
    let mut samples: Vec<f32> = Vec::with_capacity(end / 2);
    for (p, part) in ir[..end].chunks_exact(stored).enumerate() {
        for (dst, &src) in fft.perm.iter().enumerate() {
            let src = src as usize;
            let (r, i) = if src == block {
                (0.0, 0.0)
            } else if src < block {
                (part[2 * src], part[2 * src + 1])
            } else {
                let k = stored - src;
                (part[2 * k], -part[2 * k + 1])
            };
            re[dst] = r;
            im[dst] = i;
        }
        fft.run_permuted(&mut re, &mut im, true);
        let scale = 1.0 / stored as f32;
        // The left-out Nyquist bin adds `a * (-1)^t` to the window: the `a`
        // that best makes its first half the previous window's second half.
        let previous = (p > 0).then(|| &samples[samples.len() - block..]);
        let mut fit = 0f64;
        for (t, x) in re[..block].iter().enumerate() {
            let want = previous.map_or(0.0, |prev| prev[t]);
            let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
            fit += f64::from(x * scale - want) * sign;
        }
        let a = (-fit / block as f64) as f32;
        samples.extend(re[block..].iter().enumerate().map(|(t, s)| {
            let sign = if (block + t).is_multiple_of(2) { 1.0 } else { -1.0 };
            s * scale + a * sign
        }));
    }
    let last = samples.iter().rposition(|s| *s != 0.0).map_or(0, |i| i + 1);
    samples.truncate(last.div_ceil(block) * block);
    Some(samples)
}

#[inline]
fn sanitize_nonfinite(samples: &mut [f32]) {
    for sample in samples {
        if !sample.is_finite() {
            *sample = 0.0;
        }
    }
}

#[inline]
fn is_all_zero(samples: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if samples.len() >= 32 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime-checked avx2.
        return unsafe { is_all_zero_avx2(samples) };
    }
    samples.iter().all(|&s| s == 0.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_all_zero_avx2(samples: &[f32]) -> bool {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi32(0x7fff_ffff_u32 as i32);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let ptr = samples.as_ptr().cast::<__m256i>();
    let n = samples.len();
    let mut i = 0;
    while i + 16 <= n {
        unsafe {
            let v0 = _mm256_and_si256(_mm256_loadu_si256(ptr.add(i / 8)), mask);
            let v1 = _mm256_and_si256(_mm256_loadu_si256(ptr.add(i / 8 + 1)), mask);
            acc0 = _mm256_or_si256(acc0, v0);
            acc1 = _mm256_or_si256(acc1, v1);
        }
        i += 16;
    }
    let acc = _mm256_or_si256(acc0, acc1);
    if _mm256_testz_si256(acc, acc) == 0 {
        return false;
    }
    samples[i..].iter().all(|&s| s == 0.0)
}

/// Bins of one frequency tile.
const TILE_BINS: usize = 32;

/// 32 bins of one spectrum, real parts then imaginary: 256 B, four cache lines, 64 B aligned.
///
/// The partition spectra and the input delay line are kept as `[tiles][partitions]` of these
/// rather than one flat spectrum per partition. The MAC then walks, for each tile, two forward
/// runs of 256 B steps (the responses by lag, the delay line from the newest slot on) instead of
/// four streams a whole spectrum (4 KiB for a 1024-frame block) apart: on Zen 5 those alias to
/// the same L1d sets and evict one another, and every block walks the DTLB anew for each of
/// them. The accumulation order over lags is the flat layout's, so the sums are its sums.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct FreqTile {
    re: [f32; TILE_BINS],
    im: [f32; TILE_BINS],
}

impl FreqTile {
    const ZERO: Self = Self {
        re: [0.0; TILE_BINS],
        im: [0.0; TILE_BINS],
    };
}

const _: () = {
    assert!(std::mem::offset_of!(FreqTile, re) == 0);
    assert!(std::mem::offset_of!(FreqTile, im) == TILE_BINS * 4);
    assert!(std::mem::size_of::<FreqTile>() == 256);
    assert!(std::mem::align_of::<FreqTile>() == 64);
};

/// Writes the packed spectrum `(re, im)` (`block` bins) into slot `slot` of every tile of
/// `tiles`, laid out `[tiles][slots]`; bins past `block` stay zero.
fn scatter_tiles(tiles: &mut [FreqTile], slots: usize, slot: usize, re: &[f32], im: &[f32]) {
    for (t, (re, im)) in re.chunks(TILE_BINS).zip(im.chunks(TILE_BINS)).enumerate() {
        let tile = &mut tiles[t * slots + slot];
        tile.re[..re.len()].copy_from_slice(re);
        tile.im[..im.len()].copy_from_slice(im);
    }
}

/// The convolution's kernels, chosen once per process.
fn mac_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static SIMD: OnceLock<bool> = OnceLock::new();
        *SIMD.get_or_init(|| {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

struct Response {
    /// Partition spectra as `[tiles][part_count]` tiles (DC in `re[0]`, Nyquist in `im[0]` of
    /// tile 0).
    parts: Vec<FreqTile>,
    nonzero: Vec<bool>,
}

static RESPONSES: Mutex<Vec<(u128, Weak<Response>)>> = Mutex::new(Vec::new());

impl Response {
    fn shared(response: &[f32], block: usize, rfft: &Rfft) -> Arc<Self> {
        let key = response.iter().fold(block as u128 + 1, |h, s| {
            (h ^ u128::from(s.to_bits())).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b).rotate_left(41)
        });
        let mut kept = RESPONSES.lock().unwrap_or_else(|e| e.into_inner());
        kept.retain(|(_, held)| held.strong_count() != 0);
        if let Some(held) = kept.iter().find(|(of, _)| *of == key).and_then(|(_, held)| held.upgrade()) {
            return held;
        }
        let made = Arc::new(Self::new(response, block, rfft));
        kept.push((key, Arc::downgrade(&made)));
        made
    }

    fn new(response: &[f32], block: usize, rfft: &Rfft) -> Self {
        let part_count = response.len().div_ceil(block);
        let mut parts = vec![FreqTile::ZERO; block.div_ceil(TILE_BINS) * part_count];
        let mut nonzero = vec![false; part_count];
        let zeros = vec![0f32; block];
        let mut padded = vec![0f32; block];
        let (mut re, mut im) = (vec![0f32; block], vec![0f32; block]);
        for (p, samples) in response.chunks(block).enumerate() {
            if is_all_zero(samples) {
                continue;
            }
            nonzero[p] = true;
            let samples = if samples.len() == block {
                samples
            } else {
                padded.fill(0.0);
                padded[..samples.len()].copy_from_slice(samples);
                &padded
            };
            rfft.forward(samples, &zeros, &mut re, &mut im);
            scatter_tiles(&mut parts, part_count, p, &re, &im);
        }
        Self { parts, nonzero }
    }
}

pub(super) struct Convolver {
    block: usize,
    rfft: Rfft,
    part_count: usize,
    /// Tiles per spectrum: `block / 32`, at least one.
    tiles: usize,
    response: Arc<Response>,
    /// The input delay line as `[tiles][slots]` tiles, `slots = max(part_count, 1)`. The newest
    /// spectrum is at `newest`, and the one `k` blocks older at `(newest + k) % slots`.
    inputs: Vec<FreqTile>,
    inputs_nonzero: Vec<bool>,
    active_inputs: usize,
    newest: usize,
    previous: Vec<f32>,
    prev_is_zero: bool,
    input_scratch: Vec<f32>,
    spec_re: Vec<f32>,
    spec_im: Vec<f32>,
    work_re: Vec<f32>,
    work_im: Vec<f32>,
    /// The summed spectrum, `tiles * 32` bins, of which the first `block` are used.
    sum_re: Vec<f32>,
    sum_im: Vec<f32>,
    /// `(delay slot, partition)` of every lag where both are nonzero, by lag.
    active_pairs: Vec<(usize, usize)>,
    simd: bool,
}

impl Convolver {
    pub(super) fn new(response: &[f32], block: usize, _fft: Fft) -> Self {
        let rfft = Rfft::new(block);
        let part_count = response.len().div_ceil(block);
        let tiles = block.div_ceil(TILE_BINS);
        let response = Response::shared(response, block, &rfft);

        let slots = part_count.max(1);
        Self {
            block,
            rfft,
            part_count,
            tiles,
            response,
            inputs: vec![FreqTile::ZERO; tiles * slots],
            inputs_nonzero: vec![false; slots],
            active_inputs: 0,
            newest: 0,
            previous: vec![0f32; block],
            prev_is_zero: true,
            input_scratch: vec![0f32; block],
            spec_re: vec![0f32; block],
            spec_im: vec![0f32; block],
            work_re: vec![0f32; block],
            work_im: vec![0f32; block],
            sum_re: vec![0f32; tiles * TILE_BINS],
            sum_im: vec![0f32; tiles * TILE_BINS],
            active_pairs: Vec::with_capacity(part_count),
            simd: mac_avx2_fma(),
        }
    }

    pub(super) fn partitions(&self) -> usize {
        self.part_count
    }

    /// Copy of the input block, since the title may pass one buffer for input and output.
    pub(super) fn input_scratch_mut(&mut self) -> &mut [f32] {
        &mut self.input_scratch
    }

    /// Writes to `output` when present, scaled by a ramp from `gains[0]` at the first sample
    /// towards `gains[1]` (reached at the next block's first), else only updates the delay line
    /// so later blocks keep the tail.
    pub(super) fn process_scratch(&mut self, output: Option<&mut [f32]>, gains: [f32; 2]) {
        let block = self.block;
        sanitize_nonfinite(&mut self.input_scratch);
        let input = &self.input_scratch;
        debug_assert!(input.len() == block);
        if let Some(out) = output.as_ref() {
            debug_assert!(out.len() == block);
        }
        if self.part_count == 0 {
            if let Some(out) = output {
                out.fill(0.0);
            }
            return;
        }

        let input_is_zero = is_all_zero(input);
        let count = self.inputs_nonzero.len();
        // The delay line runs backwards, so that older blocks are at higher slots.
        self.newest = (self.newest + count - 1) % count;
        if self.inputs_nonzero[self.newest] {
            self.active_inputs -= 1;
        }

        if self.prev_is_zero && input_is_zero {
            self.inputs_nonzero[self.newest] = false;
        } else {
            self.rfft.forward(&self.previous, input, &mut self.spec_re, &mut self.spec_im);
            scatter_tiles(&mut self.inputs, count, self.newest, &self.spec_re, &self.spec_im);
            self.inputs_nonzero[self.newest] = true;
            self.active_inputs += 1;
            if input_is_zero {
                self.previous.fill(0.0);
                self.prev_is_zero = true;
            } else {
                std::mem::swap(&mut self.previous, &mut self.input_scratch);
                self.prev_is_zero = false;
            }
        }

        let Some(output) = output else {
            return;
        };

        if self.active_inputs == 0 {
            output.fill(0.0);
            return;
        }

        self.active_pairs.clear();
        let slots = (self.newest..count).chain(0..self.newest);
        for (late, slot) in slots.enumerate() {
            if self.response.nonzero[late] && self.inputs_nonzero[slot] {
                self.active_pairs.push((slot, late));
            }
        }

        if self.active_pairs.is_empty() {
            output.fill(0.0);
            return;
        }

        self.mac();

        self.rfft.inverse_second_half(
            &self.sum_re[..block],
            &self.sum_im[..block],
            &mut self.work_re,
            &mut self.work_im,
            output,
        );
        gain_ramp(output, gains, self.simd);
        sanitize_nonfinite(output);
    }

    /// Sums the products of the active pairs into `sum_re`/`sum_im`.
    fn mac(&mut self) {
        let (slots, parts) = (self.inputs_nonzero.len(), self.part_count);
        #[cfg(target_arch = "x86_64")]
        if self.simd {
            // SAFETY: `simd` is set only where AVX2 and FMA were detected; the tile slabs and
            // sums are as long as `mac_tiles_avx2` checks.
            unsafe {
                mac_tiles_avx2(
                    &self.inputs,
                    &self.response.parts,
                    slots,
                    parts,
                    self.tiles,
                    &self.active_pairs,
                    &mut self.sum_re,
                    &mut self.sum_im,
                );
            }
            return;
        }
        mac_tiles_scalar(
            &self.inputs,
            &self.response.parts,
            slots,
            parts,
            self.tiles,
            &self.active_pairs,
            &mut self.sum_re,
            &mut self.sum_im,
        );
    }
}

/// Multiplies `output` by `gains[0] + (gains[1] - gains[0]) * i / len` at sample `i`; unity
/// gains leave it as it is.
fn gain_ramp(output: &mut [f32], gains: [f32; 2], simd: bool) {
    let [start, end] = gains;
    if start == 1.0 && end == 1.0 {
        return;
    }
    let step = (end - start) / output.len() as f32;
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: `simd` is set only where AVX2 and FMA were detected.
        let done = unsafe { gain_ramp_avx2(output, start, step) };
        gain_ramp_scalar(output, start, step, done);
        return;
    }
    let _ = simd;
    gain_ramp_scalar(output, start, step, 0);
}

fn gain_ramp_scalar(output: &mut [f32], start: f32, step: f32, from: usize) {
    for (i, sample) in output.iter_mut().enumerate().skip(from) {
        *sample *= start + step * i as f32;
    }
}

/// [`gain_ramp_scalar`] eight samples at a time, the same bits; returns the samples done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gain_ramp_avx2(output: &mut [f32], start: f32, step: f32) -> usize {
    use std::arch::x86_64::*;
    let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let (start, step) = (_mm256_set1_ps(start), _mm256_set1_ps(step));
    let (chunks, _) = output.as_chunks_mut::<8>();
    for (i, chunk) in chunks.iter_mut().enumerate() {
        // Indices below 2^24 are exact in f32; mul then add, as the scalar ramp rounds.
        let index = _mm256_add_ps(lanes, _mm256_set1_ps((8 * i) as f32));
        let gain = _mm256_add_ps(start, _mm256_mul_ps(step, index));
        // SAFETY: eight floats in `chunk`; unaligned access.
        unsafe {
            let v = _mm256_loadu_ps(chunk.as_ptr());
            _mm256_storeu_ps(chunk.as_mut_ptr(), _mm256_mul_ps(v, gain));
        }
    }
    chunks.len() * 8
}

/// Checks the shapes [`mac_tiles_avx2`] and [`mac_tiles_scalar`] rely on.
#[allow(clippy::too_many_arguments)]
fn check_tiles(
    inputs: &[FreqTile],
    parts: &[FreqTile],
    slots: usize,
    part_count: usize,
    tiles: usize,
    pairs: &[(usize, usize)],
    sum_re: &[f32],
    sum_im: &[f32],
) {
    assert!(
        inputs.len() >= tiles * slots
            && parts.len() >= tiles * part_count
            && sum_re.len() >= tiles * TILE_BINS
            && sum_im.len() >= tiles * TILE_BINS
            && pairs.iter().all(|&(x, p)| x < slots && p < part_count),
        "convolution tiles out of shape"
    );
}

/// The products' bin 0: the DC (real) and Nyquist (imaginary) parts multiply on their own.
/// Tile 0's slots are the first of each slab, so `x` and `p` index them directly.
fn dc_and_nyquist(
    inputs: &[FreqTile],
    parts: &[FreqTile],
    pairs: &[(usize, usize)],
    fused: bool,
) -> (f32, f32) {
    let (mut dc, mut nyq) = (0.0f32, 0.0f32);
    for &(x, p) in pairs {
        let (x, h) = (&inputs[x], &parts[p]);
        if fused {
            dc = x.re[0].mul_add(h.re[0], dc);
            nyq = x.im[0].mul_add(h.im[0], nyq);
        } else {
            dc += x.re[0] * h.re[0];
            nyq += x.im[0] * h.im[0];
        }
    }
    (dc, nyq)
}

#[allow(clippy::too_many_arguments)]
fn mac_tiles_scalar(
    inputs: &[FreqTile],
    parts: &[FreqTile],
    slots: usize,
    part_count: usize,
    tiles: usize,
    pairs: &[(usize, usize)],
    sum_re: &mut [f32],
    sum_im: &mut [f32],
) {
    check_tiles(inputs, parts, slots, part_count, tiles, pairs, sum_re, sum_im);
    for t in 0..tiles {
        let xs = &inputs[t * slots..][..slots];
        let hs = &parts[t * part_count..][..part_count];
        let mut acc_re = [0f32; TILE_BINS];
        let mut acc_im = [0f32; TILE_BINS];
        for &(x, p) in pairs {
            let (x, h) = (&xs[x], &hs[p]);
            for i in 0..TILE_BINS {
                acc_re[i] += x.re[i] * h.re[i] - x.im[i] * h.im[i];
                acc_im[i] += x.re[i] * h.im[i] + x.im[i] * h.re[i];
            }
        }
        sum_re[t * TILE_BINS..][..TILE_BINS].copy_from_slice(&acc_re);
        sum_im[t * TILE_BINS..][..TILE_BINS].copy_from_slice(&acc_im);
    }
    (sum_re[0], sum_im[0]) = dc_and_nyquist(inputs, parts, pairs, false);
}

/// For each tile: eight YMM accumulators over the tile's 32 bins, two forward streams of tiles
/// (the delay line from the newest slot, the responses by lag), one store of the sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tiles_avx2(
    inputs: &[FreqTile],
    parts: &[FreqTile],
    slots: usize,
    part_count: usize,
    tiles: usize,
    pairs: &[(usize, usize)],
    sum_re: &mut [f32],
    sum_im: &mut [f32],
) {
    use std::arch::x86_64::*;
    check_tiles(inputs, parts, slots, part_count, tiles, pairs, sum_re, sum_im);
    for t in 0..tiles {
        // SAFETY: `check_tiles` bounds every slot and partition index within its tile's slab
        // and the sums to whole tiles; `FreqTile` is 64 B aligned, so every eight-float offset
        // into one is 32 B aligned for the aligned loads.
        unsafe {
            let xs = inputs.as_ptr().add(t * slots);
            let hs = parts.as_ptr().add(t * part_count);
            let mut ar0 = _mm256_setzero_ps();
            let mut ai0 = _mm256_setzero_ps();
            let mut ar1 = _mm256_setzero_ps();
            let mut ai1 = _mm256_setzero_ps();
            let mut ar2 = _mm256_setzero_ps();
            let mut ai2 = _mm256_setzero_ps();
            let mut ar3 = _mm256_setzero_ps();
            let mut ai3 = _mm256_setzero_ps();
            for &(x, p) in pairs {
                let xf = xs.add(x).cast::<f32>();
                let hf = hs.add(p).cast::<f32>();
                macro_rules! tile_cmac {
                    ($ar:ident, $ai:ident, $o:expr) => {{
                        let xr = _mm256_load_ps(xf.add($o));
                        let xi = _mm256_load_ps(xf.add(TILE_BINS + $o));
                        let hr = _mm256_load_ps(hf.add($o));
                        let hi = _mm256_load_ps(hf.add(TILE_BINS + $o));
                        $ar = _mm256_fmadd_ps(xr, hr, $ar);
                        $ar = _mm256_fnmadd_ps(xi, hi, $ar);
                        $ai = _mm256_fmadd_ps(xr, hi, $ai);
                        $ai = _mm256_fmadd_ps(xi, hr, $ai);
                    }};
                }
                tile_cmac!(ar0, ai0, 0);
                tile_cmac!(ar1, ai1, 8);
                tile_cmac!(ar2, ai2, 16);
                tile_cmac!(ar3, ai3, 24);
            }
            let r = sum_re.as_mut_ptr().add(t * TILE_BINS);
            let i = sum_im.as_mut_ptr().add(t * TILE_BINS);
            _mm256_storeu_ps(r, ar0);
            _mm256_storeu_ps(i, ai0);
            _mm256_storeu_ps(r.add(8), ar1);
            _mm256_storeu_ps(i.add(8), ai1);
            _mm256_storeu_ps(r.add(16), ar2);
            _mm256_storeu_ps(i.add(16), ai2);
            _mm256_storeu_ps(r.add(24), ar3);
            _mm256_storeu_ps(i.add(24), ai3);
        }
    }
    (sum_re[0], sum_im[0]) = dc_and_nyquist(inputs, parts, pairs, true);
}

#[cfg(test)]
pub(super) fn stored(h: &[f32], block: usize) -> Vec<f32> {
    let fft = Fft::new(2 * block);
    let parts = h.len().div_ceil(block);
    let mut padded = vec![0f32; (parts + 1) * block];
    padded[block..block + h.len()].copy_from_slice(h);
    let mut out = Vec::new();
    for p in 0..parts {
        let mut re = padded[p * block..(p + 2) * block].to_vec();
        let mut im = vec![0f32; 2 * block];
        fft.run(&mut re, &mut im, false);
        for k in 0..block {
            out.push(re[k]);
            out.push(if k == 0 { 0.0 } else { im[k] });
        }
    }
    let mut end = vec![0f32; 2 * block];
    end[0] = f32::from_bits(END);
    end[1] = f32::from_bits(((parts as u32) << 16) | 0x20);
    out.extend(end);
    out
}
