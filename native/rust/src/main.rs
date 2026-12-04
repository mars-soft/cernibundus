//! Zero-Dependency Pure Rust + AVX2/FMA O(1) Stream Sifting Engine (`CernibundusSSM`)
//!
//! From Latin "cernibundus" ("actively sifting and discerning") and "cerno" ("I discern").
//!
//! Implements:
//!   1. `CernibundusStreamParser` — Exact Python-parity stateful byte/ANSI/SGR/OSC/CRLF/dt parser
//!   2. `CernibundusModel` & `CernibundusState` — Exact O(1) inference engine (FP32 & W8A32 INT8)
//!      - Compact 38.27 KB O(1) state (packed 45-row circular ring buffer for d=1,2,4,8)
//!      - 8-wide AVX2 Cody-Waite polynomial exp256_ps / silu256_ps / sigmoid256_ps / tanh256_ps
//!      - L1-pinned 3-row x 4-token AVX2 chunk GEMM & 4-row unrolled INT8 AVX2 GEMV
//!      - Non-mutating O(1) `probe_token` for zero-copy silence probing
//!      - Shared Cernibundus Trunk + N Distinct Cerno Heads scaling evaluator (1 to 100+ cernos in L3)
//!   3. Direct CLI `--sift "<text>" [dt_ms] [is_stderr]` tool mode returning `cerno.state` JSON.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::time::Instant;

const CERNO_MAGIC: u32 = 0x4E524543; // "CERN" in little-endian
const VOCAB_SIZE: usize = 272;
const D_MODEL: usize = 192;
const D_FF: usize = 384;
const NUM_LAYERS: usize = 4;
const TOTAL_CONV_ROWS: usize = 45; // 3 * (1 + 2 + 4 + 8)
const NUM_CERNOS: usize = 8;
const CERNO_HIDDEN: usize = 48;
const MAX_CLASSES: usize = 8;
const TOTAL_LOGITS: usize = 22;
const MAX_CHUNK: usize = 64;
const MAX_PENDING: usize = 64;

const LAYER_CONV_OFFSET: [usize; NUM_LAYERS] = [0, 3, 9, 21];
const LAYER_CONV_LEN: [usize; NUM_LAYERS] = [3, 6, 12, 24];

const TOK_BOS: u16 = 257;
const TOK_STDOUT: u16 = 259;
const TOK_STDERR: u16 = 260;
const TOK_CR_OVERWRITE: u16 = 261;
const TOK_ANSI_RED: u16 = 262;
const TOK_ANSI_GREEN: u16 = 263;
const TOK_ANSI_YELLOW: u16 = 264;
const TOK_DT_100MS: u16 = 265;
const TOK_DT_2S: u16 = 266;
const TOK_DT_10S_IDLE: u16 = 267;
#[allow(dead_code)]
const TOK_EXIT_0: u16 = 268;
#[allow(dead_code)]
const TOK_EXIT_NZ: u16 = 269;
#[allow(dead_code)]
const TOK_EXIT_SIGKILL: u16 = 270;
const TOK_LINE_REPEAT: u16 = 271;

const FNV64_OFFSET: u64 = 0xCBF29CE484222325;
const FNV64_PRIME: u64 = 0x100000001B3;

enum LinearWeight {
    Fp32 {
        rows: usize,
        cols: usize,
        w: Vec<f32>,
    },
    Int8 {
        rows: usize,
        cols: usize,
        scales: Vec<f32>,
        w: Vec<i8>,
    },
}

struct LayerWeights {
    dilation: usize,
    norm1_w: [f32; D_MODEL],
    conv_w: [[f32; D_MODEL]; 4],
    conv_b: [f32; D_MODEL],
    rec_proj: LinearWeight, // [3 * D_MODEL, D_MODEL]
    forget_b: [f32; D_MODEL],
    o_proj: LinearWeight, // [D_MODEL, D_MODEL]
    norm2_w: [f32; D_MODEL],
    gate_up: LinearWeight, // [2 * D_FF, D_MODEL]
    down: LinearWeight,    // [D_MODEL, D_FF]
}

struct PoolerWeights {
    norm_in_w: [f32; D_MODEL],
    gv_proj: LinearWeight, // [2 * D_MODEL, D_MODEL]
    retain_b: [f32; D_MODEL],
    mix_norm_w: [f32; 2 * D_MODEL],
    mix_proj: LinearWeight, // [D_MODEL, 2 * D_MODEL]
}

#[derive(Clone)]
struct CernoWeights {
    num_classes: usize,
    fc1_w: Vec<f32>, // [CERNO_HIDDEN * D_MODEL] pre-folded with norm_w
    fc2_w: Vec<f32>, // [num_classes * CERNO_HIDDEN]
    fc2_b: Vec<f32>, // [num_classes]
}

struct CernibundusWorkspace {
    x: Vec<f32>,
    h_in: Vec<f32>,
    h_conv: Vec<f32>,
    rec_out: Vec<f32>,
    gated: Vec<f32>,
    o_buf: Vec<f32>,
    gu: Vec<f32>,
    ffn_mid: Vec<f32>,
}

impl CernibundusWorkspace {
    fn new() -> Self {
        Self {
            x: vec![0.0; MAX_CHUNK * D_MODEL],
            h_in: vec![0.0; MAX_CHUNK * D_MODEL],
            h_conv: vec![0.0; MAX_CHUNK * D_MODEL],
            rec_out: vec![0.0; MAX_CHUNK * 3 * D_MODEL],
            gated: vec![0.0; MAX_CHUNK * D_MODEL],
            o_buf: vec![0.0; MAX_CHUNK * D_MODEL],
            gu: vec![0.0; MAX_CHUNK * 2 * D_FF],
            ffn_mid: vec![0.0; MAX_CHUNK * D_FF],
        }
    }
}

struct CernibundusModel {
    version: u32,
    embed: Vec<[f32; D_MODEL]>,
    layers: Vec<LayerWeights>,
    pooler: PoolerWeights,
    cernos: Vec<CernoWeights>,
}

#[repr(C)]
#[derive(Clone)]
struct CernibundusState {
    conv_cache: [[f32; D_MODEL]; TOTAL_CONV_ROWS],
    ring_pos: [u32; NUM_LAYERS],
    rec_state: [[f32; D_MODEL]; NUM_LAYERS],
    pool_state: [f32; D_MODEL],
    last_x: [f32; D_MODEL],
    tokens_seen: u64,
}

impl CernibundusState {
    fn new() -> Self {
        Self {
            conv_cache: [[0.0; D_MODEL]; TOTAL_CONV_ROWS],
            ring_pos: [0; NUM_LAYERS],
            rec_state: [[0.0; D_MODEL]; NUM_LAYERS],
            pool_state: [0.0; D_MODEL],
            last_x: [0.0; D_MODEL],
            tokens_seen: 0,
        }
    }

    fn reset(&mut self) {
        self.conv_cache = [[0.0; D_MODEL]; TOTAL_CONV_ROWS];
        self.ring_pos = [0; NUM_LAYERS];
        self.rec_state = [[0.0; D_MODEL]; NUM_LAYERS];
        self.pool_state = [0.0; D_MODEL];
        self.last_x = [0.0; D_MODEL];
        self.tokens_seen = 0;
    }
}

#[derive(Clone, Copy)]
struct LineRepeatState {
    h0: u64,
    h1: u64,
    h2: u64,
    sig: u64,
    alpha_cnt: u32,
}

impl LineRepeatState {
    fn new() -> Self {
        Self {
            h0: 0,
            h1: 0,
            h2: 0,
            sig: FNV64_OFFSET,
            alpha_cnt: 0,
        }
    }

    fn inject(&mut self, tokens: &[u16], out: &mut Vec<u16>) {
        let mut sig = self.sig;
        let mut alpha_cnt = self.alpha_cnt;
        let (mut h0, mut h1, mut h2) = (self.h0, self.h1, self.h2);
        for &tok in tokens {
            out.push(tok);
            if tok == 10 {
                if alpha_cnt >= 6 {
                    let matches =
                        u32::from(sig == h0) + u32::from(sig == h1) + u32::from(sig == h2);
                    h0 = h1;
                    h1 = h2;
                    h2 = sig;
                    if matches >= 2 {
                        out.push(TOK_LINE_REPEAT);
                    }
                }
                sig = FNV64_OFFSET;
                alpha_cnt = 0;
            } else if tok == TOK_CR_OVERWRITE {
                sig = FNV64_OFFSET;
                alpha_cnt = 0;
            } else if tok < 128 {
                if (65..=90).contains(&tok) || (97..=122).contains(&tok) {
                    let c = (tok | 0x20) as u64;
                    sig = (sig ^ c).wrapping_mul(FNV64_PRIME);
                    alpha_cnt += 1;
                } else if matches!(tok, 58 | 47 | 45 | 95 | 46) {
                    sig = (sig ^ (tok as u64)).wrapping_mul(FNV64_PRIME);
                }
            }
        }
        self.sig = sig;
        self.alpha_cnt = alpha_cnt;
        self.h0 = h0;
        self.h1 = h1;
        self.h2 = h2;
    }
}

struct CernibundusStreamParser {
    has_started: bool,
    last_stream_is_stderr: i32,
    pending: [Vec<u8>; 2],
    line_rep: [LineRepeatState; 2],
}

impl CernibundusStreamParser {
    fn new() -> Self {
        Self {
            has_started: false,
            last_stream_is_stderr: -1,
            pending: [
                Vec::with_capacity(MAX_PENDING),
                Vec::with_capacity(MAX_PENDING),
            ],
            line_rep: [LineRepeatState::new(), LineRepeatState::new()],
        }
    }

    #[inline(always)]
    fn is_csi_param_byte(b: u8) -> bool {
        (0x30..=0x3f).contains(&b) || (0x20..=0x2f).contains(&b)
    }

    #[inline(always)]
    fn is_csi_final_byte(b: u8) -> bool {
        (0x40..=0x7e).contains(&b)
    }

    fn find_incomplete_tail_start(buf: &[u8]) -> usize {
        let buf_len = buf.len();
        if buf_len == 0 {
            return 0;
        }
        let min_start = buf_len.saturating_sub(MAX_PENDING);
        for s in min_start..buf_len {
            if buf[s] != 0x1b {
                continue;
            }
            let rem = buf_len - s;
            if rem == 1 {
                return s;
            }
            if buf[s + 1] == b'[' {
                if buf[s + 2..].iter().all(|&b| Self::is_csi_param_byte(b)) {
                    return s;
                }
            } else if buf[s + 1] == b']' {
                let mut ok = true;
                for (idx, &b) in buf[s + 2..].iter().enumerate() {
                    if b == 0x07 || (b == 0x1b && s + 2 + idx != buf_len - 1) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return s;
                }
            }
        }
        if buf[buf_len - 1] == b'\r' {
            return buf_len - 1;
        }
        buf_len
    }

    fn parse_sgr_tokens_exact(params: &[u8], out: &mut Vec<u16>) {
        if params.is_empty()
            || params.contains(&b'?')
            || params.contains(&b'=')
            || params.contains(&b'>')
            || params.contains(&b'<')
        {
            return;
        }
        let parts: Vec<&[u8]> = params.split(|&b| b == b';' || b == b':').collect();
        let mut idx = 0;
        while idx < parts.len() {
            let p = parts[idx];
            if (p == b"38" || p == b"48" || p == b"58") && idx + 1 < parts.len() {
                if parts[idx + 1] == b"5" {
                    idx += 3;
                    continue;
                }
                if parts[idx + 1] == b"2" {
                    idx += 5;
                    continue;
                }
            }
            if p == b"31" || p == b"91" {
                out.push(TOK_ANSI_RED);
            } else if p == b"32" || p == b"92" {
                out.push(TOK_ANSI_GREEN);
            } else if p == b"33" || p == b"93" {
                out.push(TOK_ANSI_YELLOW);
            }
            idx += 1;
        }
    }

    fn encode_bytes_with_ansi_exact(buf: &[u8], out: &mut Vec<u16>) {
        if buf.is_empty() {
            return;
        }
        let mut clean = Vec::with_capacity(buf.len());
        let mut i = 0;
        while i < buf.len() {
            if i + 1 < buf.len() && buf[i] == 0x1b && buf[i + 1] == b']' {
                let mut k = i + 2;
                while k < buf.len() && buf[k] != 0x07 && buf[k] != 0x1b {
                    k += 1;
                }
                if k < buf.len() && buf[k] == 0x07 {
                    i = k + 1;
                    continue;
                }
                if k + 1 < buf.len() && buf[k] == 0x1b && buf[k + 1] == b'\\' {
                    i = k + 2;
                    continue;
                }
            }
            clean.push(buf[i]);
            i += 1;
        }

        let mut pos = 0;
        while pos < clean.len() {
            let mut match_info: Option<(usize, usize, usize, u8, usize)> = None;
            let mut s = pos;
            while s + 2 < clean.len() {
                if clean[s] == 0x1b && clean[s + 1] == b'[' {
                    let mut k = s + 2;
                    while k < clean.len() && Self::is_csi_param_byte(clean[k]) {
                        k += 1;
                    }
                    if k < clean.len() && Self::is_csi_final_byte(clean[k]) {
                        match_info = Some((s, s + 2, k, clean[k], k + 1));
                        break;
                    }
                }
                s += 1;
            }

            let seg_end = match_info.map(|m| m.0).unwrap_or(clean.len());
            let mut j = pos;
            while j < seg_end {
                let b = clean[j];
                if b == b'\r' {
                    if j + 1 < seg_end && clean[j + 1] == b'\n' {
                        out.push(b'\n' as u16);
                        j += 2;
                        continue;
                    }
                    out.push(TOK_CR_OVERWRITE);
                } else {
                    out.push(b as u16);
                }
                j += 1;
            }

            let Some((_, param_start, param_end, final_byte, match_end)) = match_info else {
                break;
            };
            if final_byte == b'm' && param_end > param_start {
                Self::parse_sgr_tokens_exact(&clean[param_start..param_end], out);
            }
            pos = match_end;
        }
    }

    fn feed(&mut self, raw: &[u8], is_stderr: bool, dt_ms: f32, flush: bool, out: &mut Vec<u16>) {
        let ch = if is_stderr { 1 } else { 0 };
        let is_first = !self.has_started;
        self.has_started = true;

        let mut buf = std::mem::take(&mut self.pending[ch]);
        buf.extend_from_slice(raw);

        let ready_len = if !flush {
            let tail_start = Self::find_incomplete_tail_start(&buf);
            let tail_len = buf.len() - tail_start;
            if tail_len > 0 && tail_len <= MAX_PENDING {
                self.pending[ch].extend_from_slice(&buf[tail_start..]);
                tail_start
            } else {
                buf.len()
            }
        } else {
            buf.len()
        };

        let mut raw_body = Vec::with_capacity(ready_len);
        Self::encode_bytes_with_ansi_exact(&buf[..ready_len], &mut raw_body);
        let mut body = Vec::with_capacity(raw_body.len() + 8);
        self.line_rep[ch].inject(&raw_body, &mut body);

        if is_first {
            out.push(TOK_BOS);
        }
        if dt_ms >= 10000.0 {
            out.push(TOK_DT_10S_IDLE);
        } else if dt_ms >= 1000.0 {
            out.push(TOK_DT_2S);
        } else if dt_ms >= 100.0 {
            out.push(TOK_DT_100MS);
        }

        if !body.is_empty() && self.last_stream_is_stderr != (ch as i32) {
            out.push(if is_stderr { TOK_STDERR } else { TOK_STDOUT });
            self.last_stream_is_stderr = ch as i32;
        }
        out.extend_from_slice(&body);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp256_ps(mut x: __m256) -> __m256 {
    let max_x = _mm256_set1_ps(88.376_26);
    let min_x = _mm256_set1_ps(-87.336_55);
    x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let c1 = _mm256_set1_ps(0.693_145_75);
    let c2 = _mm256_set1_ps(1.428_606_8e-6);

    let z = _mm256_round_ps(
        _mm256_mul_ps(x, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(z, c2, _mm256_fnmadd_ps(z, c1, x));

    let p6 = _mm256_set1_ps(1.0 / 720.0);
    let p5 = _mm256_set1_ps(1.0 / 120.0);
    let p4 = _mm256_set1_ps(1.0 / 24.0);
    let p3 = _mm256_set1_ps(1.0 / 6.0);
    let p2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);

    let mut poly = _mm256_fmadd_ps(p6, r, p5);
    poly = _mm256_fmadd_ps(poly, r, p4);
    poly = _mm256_fmadd_ps(poly, r, p3);
    poly = _mm256_fmadd_ps(poly, r, p2);
    poly = _mm256_fmadd_ps(poly, r, one);
    poly = _mm256_fmadd_ps(poly, r, one);

    let zi = _mm256_cvtps_epi32(z);
    let pow2_bits = _mm256_slli_epi32(_mm256_add_epi32(zi, _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(poly, _mm256_castsi256_ps(pow2_bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sigmoid256_ps(x: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    _mm256_div_ps(one, _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(zero, x))))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn silu256_ps(x: __m256) -> __m256 {
    _mm256_mul_ps(x, sigmoid256_ps(x))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn tanh256_ps(x: __m256) -> __m256 {
    let two = _mm256_set1_ps(2.0);
    let one = _mm256_set1_ps(1.0);
    _mm256_fmsub_ps(two, sigmoid256_ps(_mm256_mul_ps(two, x)), one)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn rmsnorm_avx2(out: &mut [f32], x: &[f32], w: &[f32]) {
    debug_assert_eq!(out.len(), x.len());
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len() % 8, 0);
    let dim = x.len();
    let mut sum_v = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let op = out.as_mut_ptr();

    let mut i = 0;
    while i < dim {
        let xv = _mm256_loadu_ps(xp.add(i));
        sum_v = _mm256_fmadd_ps(xv, xv, sum_v);
        i += 8;
    }
    let mean_sq = hsum256_ps(sum_v) / (dim as f32);
    let inv_rms = 1.0f32 / (mean_sq + 1e-6f32).sqrt();
    let scale_v = _mm256_set1_ps(inv_rms);

    i = 0;
    while i < dim {
        let xv = _mm256_loadu_ps(xp.add(i));
        let wv = _mm256_loadu_ps(wp.add(i));
        _mm256_storeu_ps(op.add(i), _mm256_mul_ps(_mm256_mul_ps(xv, scale_v), wv));
        i += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn rmsnorm_unit_avx2(out: &mut [f32], x: &[f32]) {
    debug_assert_eq!(out.len(), x.len());
    debug_assert_eq!(x.len() % 8, 0);
    let dim = x.len();
    let mut sum_v = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();

    let mut i = 0;
    while i < dim {
        let xv = _mm256_loadu_ps(xp.add(i));
        sum_v = _mm256_fmadd_ps(xv, xv, sum_v);
        i += 8;
    }
    let mean_sq = hsum256_ps(sum_v) / (dim as f32);
    let inv_rms = 1.0f32 / (mean_sq + 1e-6f32).sqrt();
    let scale_v = _mm256_set1_ps(inv_rms);

    i = 0;
    while i < dim {
        _mm256_storeu_ps(
            op.add(i),
            _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), scale_v),
        );
        i += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_avx2(out: &mut [f32], lw: &LinearWeight, x: &[f32]) {
    let xp = x.as_ptr();
    match lw {
        LinearWeight::Fp32 { rows, cols, w } => {
            let wp = w.as_ptr();
            let cols = *cols;
            let rows = *rows;
            debug_assert!(out.len() >= rows && x.len() >= cols && cols % 8 == 0);
            let mut r = 0;
            while r + 3 < rows {
                let w0 = wp.add(r * cols);
                let w1 = wp.add((r + 1) * cols);
                let w2 = wp.add((r + 2) * cols);
                let w3 = wp.add((r + 3) * cols);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut c = 0;
                while c < cols {
                    let xv = _mm256_loadu_ps(xp.add(c));
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(c)), xv, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(c)), xv, acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(c)), xv, acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3.add(c)), xv, acc3);
                    c += 8;
                }
                *out.get_unchecked_mut(r) = hsum256_ps(acc0);
                *out.get_unchecked_mut(r + 1) = hsum256_ps(acc1);
                *out.get_unchecked_mut(r + 2) = hsum256_ps(acc2);
                *out.get_unchecked_mut(r + 3) = hsum256_ps(acc3);
                r += 4;
            }
            while r < rows {
                let wr = wp.add(r * cols);
                let mut acc = _mm256_setzero_ps();
                let mut c = 0;
                while c < cols {
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(wr.add(c)),
                        _mm256_loadu_ps(xp.add(c)),
                        acc,
                    );
                    c += 8;
                }
                *out.get_unchecked_mut(r) = hsum256_ps(acc);
                r += 1;
            }
        }
        LinearWeight::Int8 {
            rows,
            cols,
            scales,
            w,
        } => {
            let wp = w.as_ptr();
            let cols = *cols;
            let rows = *rows;
            debug_assert!(out.len() >= rows && x.len() >= cols && cols % 16 == 0);
            let mut r = 0;
            while r + 3 < rows {
                let w0 = wp.add(r * cols);
                let w1 = wp.add((r + 1) * cols);
                let w2 = wp.add((r + 2) * cols);
                let w3 = wp.add((r + 3) * cols);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut c = 0;
                while c < cols {
                    let xv = _mm256_loadu_ps(xp.add(c));
                    let wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        w0.add(c) as *const __m128i
                    )));
                    let wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        w1.add(c) as *const __m128i
                    )));
                    let wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        w2.add(c) as *const __m128i
                    )));
                    let wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        w3.add(c) as *const __m128i
                    )));
                    acc0 = _mm256_fmadd_ps(wf0, xv, acc0);
                    acc1 = _mm256_fmadd_ps(wf1, xv, acc1);
                    acc2 = _mm256_fmadd_ps(wf2, xv, acc2);
                    acc3 = _mm256_fmadd_ps(wf3, xv, acc3);
                    c += 8;
                }
                *out.get_unchecked_mut(r) = hsum256_ps(acc0) * (*scales.get_unchecked(r));
                *out.get_unchecked_mut(r + 1) = hsum256_ps(acc1) * (*scales.get_unchecked(r + 1));
                *out.get_unchecked_mut(r + 2) = hsum256_ps(acc2) * (*scales.get_unchecked(r + 2));
                *out.get_unchecked_mut(r + 3) = hsum256_ps(acc3) * (*scales.get_unchecked(r + 3));
                r += 4;
            }
            while r < rows {
                let wr = wp.add(r * cols);
                let mut acc = _mm256_setzero_ps();
                let mut c = 0;
                while c < cols {
                    let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        wr.add(c) as *const __m128i
                    )));
                    acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xp.add(c)), acc);
                    c += 8;
                }
                *out.get_unchecked_mut(r) = hsum256_ps(acc) * (*scales.get_unchecked(r));
                r += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matchunk_avx2(out: &mut [f32], lw: &LinearWeight, x: &[f32], seq_len: usize) {
    if seq_len == 1 {
        matvec_avx2(out, lw, x);
        return;
    }
    let xp = x.as_ptr();
    let mut w_buf = [[0.0f32; 2 * D_FF]; 3];

    let (rows, cols, is_int8) = match lw {
        LinearWeight::Fp32 { rows, cols, .. } => (*rows, *cols, false),
        LinearWeight::Int8 { rows, cols, .. } => (*rows, *cols, true),
    };
    debug_assert!(out.len() >= seq_len * rows && x.len() >= seq_len * cols);

    let mut r = 0;
    while r + 2 < rows {
        let (w0, w1, w2, s0, s1, s2): (*const f32, *const f32, *const f32, f32, f32, f32) = match lw
        {
            LinearWeight::Fp32 { w, .. } => {
                let wp = w.as_ptr();
                (
                    wp.add(r * cols),
                    wp.add((r + 1) * cols),
                    wp.add((r + 2) * cols),
                    1.0,
                    1.0,
                    1.0,
                )
            }
            LinearWeight::Int8 { scales, w, .. } => {
                let qp = w.as_ptr();
                let q0 = qp.add(r * cols);
                let q1 = qp.add((r + 1) * cols);
                let q2 = qp.add((r + 2) * cols);
                let wb0 = w_buf[0].as_mut_ptr();
                let wb1 = w_buf[1].as_mut_ptr();
                let wb2 = w_buf[2].as_mut_ptr();
                let mut c = 0;
                while c < cols {
                    let rq0 = _mm_loadu_si128(q0.add(c) as *const __m128i);
                    _mm256_storeu_ps(wb0.add(c), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(rq0)));
                    _mm256_storeu_ps(
                        wb0.add(c + 8),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(rq0, 8))),
                    );

                    let rq1 = _mm_loadu_si128(q1.add(c) as *const __m128i);
                    _mm256_storeu_ps(wb1.add(c), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(rq1)));
                    _mm256_storeu_ps(
                        wb1.add(c + 8),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(rq1, 8))),
                    );

                    let rq2 = _mm_loadu_si128(q2.add(c) as *const __m128i);
                    _mm256_storeu_ps(wb2.add(c), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(rq2)));
                    _mm256_storeu_ps(
                        wb2.add(c + 8),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(rq2, 8))),
                    );
                    c += 16;
                }
                (
                    w_buf[0].as_ptr(),
                    w_buf[1].as_ptr(),
                    w_buf[2].as_ptr(),
                    *scales.get_unchecked(r),
                    *scales.get_unchecked(r + 1),
                    *scales.get_unchecked(r + 2),
                )
            }
        };

        let mut t = 0;
        while t + 3 < seq_len {
            let x0 = xp.add(t * cols);
            let x1 = xp.add((t + 1) * cols);
            let x2 = xp.add((t + 2) * cols);
            let x3 = xp.add((t + 3) * cols);
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a02 = _mm256_setzero_ps();
            let mut a03 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a12 = _mm256_setzero_ps();
            let mut a13 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a22 = _mm256_setzero_ps();
            let mut a23 = _mm256_setzero_ps();
            let mut c = 0;
            while c < cols {
                let wv0 = _mm256_loadu_ps(w0.add(c));
                let wv1 = _mm256_loadu_ps(w1.add(c));
                let wv2 = _mm256_loadu_ps(w2.add(c));

                let xv0 = _mm256_loadu_ps(x0.add(c));
                a00 = _mm256_fmadd_ps(wv0, xv0, a00);
                a10 = _mm256_fmadd_ps(wv1, xv0, a10);
                a20 = _mm256_fmadd_ps(wv2, xv0, a20);

                let xv1 = _mm256_loadu_ps(x1.add(c));
                a01 = _mm256_fmadd_ps(wv0, xv1, a01);
                a11 = _mm256_fmadd_ps(wv1, xv1, a11);
                a21 = _mm256_fmadd_ps(wv2, xv1, a21);

                let xv2 = _mm256_loadu_ps(x2.add(c));
                a02 = _mm256_fmadd_ps(wv0, xv2, a02);
                a12 = _mm256_fmadd_ps(wv1, xv2, a12);
                a22 = _mm256_fmadd_ps(wv2, xv2, a22);

                let xv3 = _mm256_loadu_ps(x3.add(c));
                a03 = _mm256_fmadd_ps(wv0, xv3, a03);
                a13 = _mm256_fmadd_ps(wv1, xv3, a13);
                a23 = _mm256_fmadd_ps(wv2, xv3, a23);
                c += 8;
            }
            *out.get_unchecked_mut(t * rows + r) = hsum256_ps(a00) * s0;
            *out.get_unchecked_mut((t + 1) * rows + r) = hsum256_ps(a01) * s0;
            *out.get_unchecked_mut((t + 2) * rows + r) = hsum256_ps(a02) * s0;
            *out.get_unchecked_mut((t + 3) * rows + r) = hsum256_ps(a03) * s0;

            *out.get_unchecked_mut(t * rows + (r + 1)) = hsum256_ps(a10) * s1;
            *out.get_unchecked_mut((t + 1) * rows + (r + 1)) = hsum256_ps(a11) * s1;
            *out.get_unchecked_mut((t + 2) * rows + (r + 1)) = hsum256_ps(a12) * s1;
            *out.get_unchecked_mut((t + 3) * rows + (r + 1)) = hsum256_ps(a13) * s1;

            *out.get_unchecked_mut(t * rows + (r + 2)) = hsum256_ps(a20) * s2;
            *out.get_unchecked_mut((t + 1) * rows + (r + 2)) = hsum256_ps(a21) * s2;
            *out.get_unchecked_mut((t + 2) * rows + (r + 2)) = hsum256_ps(a22) * s2;
            *out.get_unchecked_mut((t + 3) * rows + (r + 2)) = hsum256_ps(a23) * s2;
            t += 4;
        }
        while t < seq_len {
            let xt = xp.add(t * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut c = 0;
            while c < cols {
                let xv = _mm256_loadu_ps(xt.add(c));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(c)), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(c)), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(c)), xv, a2);
                c += 8;
            }
            *out.get_unchecked_mut(t * rows + r) = hsum256_ps(a0) * s0;
            *out.get_unchecked_mut(t * rows + (r + 1)) = hsum256_ps(a1) * s1;
            *out.get_unchecked_mut(t * rows + (r + 2)) = hsum256_ps(a2) * s2;
            t += 1;
        }
        r += 3;
    }
    let _ = is_int8;
}

impl CernibundusModel {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn step_trunk_token_avx2(&self, st: &mut CernibundusState, token_id: u16) {
        let tid = token_id as usize;
        assert!(tid < VOCAB_SIZE, "Invalid token_id {}", tid);
        let mut x = self.embed[tid];
        let one_v = _mm256_set1_ps(1.0);

        for l in 0..NUM_LAYERS {
            let lyr = &self.layers[l];
            let d = lyr.dilation;
            let cache_base = LAYER_CONV_OFFSET[l];
            let cache_len = LAYER_CONV_LEN[l];
            let rpos = st.ring_pos[l] as usize;

            let mut h_in = [0.0f32; D_MODEL];
            rmsnorm_avx2(&mut h_in, &x, &lyr.norm1_w);

            let c0 = st.conv_cache[cache_base + rpos].as_ptr();
            let c1 = st.conv_cache[cache_base + ((rpos + d) % cache_len)].as_ptr();
            let c2 = st.conv_cache[cache_base + ((rpos + 2 * d) % cache_len)].as_ptr();

            let mut h_conv = [0.0f32; D_MODEL];
            let mut i = 0;
            while i < D_MODEL {
                let mut v = _mm256_loadu_ps(lyr.conv_b.as_ptr().add(i));
                v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(c0.add(i)),
                    _mm256_loadu_ps(lyr.conv_w[0].as_ptr().add(i)),
                    v,
                );
                v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(c1.add(i)),
                    _mm256_loadu_ps(lyr.conv_w[1].as_ptr().add(i)),
                    v,
                );
                v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(c2.add(i)),
                    _mm256_loadu_ps(lyr.conv_w[2].as_ptr().add(i)),
                    v,
                );
                v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(h_in.as_ptr().add(i)),
                    _mm256_loadu_ps(lyr.conv_w[3].as_ptr().add(i)),
                    v,
                );
                _mm256_storeu_ps(h_conv.as_mut_ptr().add(i), silu256_ps(v));
                i += 8;
            }

            st.conv_cache[cache_base + rpos] = h_in;
            st.ring_pos[l] = ((rpos + 1) % cache_len) as u32;

            let mut rec_out = [0.0f32; 3 * D_MODEL];
            matvec_avx2(&mut rec_out, &lyr.rec_proj, &h_conv);

            let mut gated = [0.0f32; D_MODEL];
            let rec_st = st.rec_state[l].as_mut_ptr();
            i = 0;
            while i < D_MODEL {
                let u = tanh256_ps(_mm256_loadu_ps(rec_out.as_ptr().add(i)));
                let a = sigmoid256_ps(_mm256_add_ps(
                    _mm256_loadu_ps(rec_out.as_ptr().add(D_MODEL + i)),
                    _mm256_loadu_ps(lyr.forget_b.as_ptr().add(i)),
                ));
                let h_prev = _mm256_loadu_ps(rec_st.add(i));
                let h_new = _mm256_fmadd_ps(a, h_prev, _mm256_mul_ps(_mm256_sub_ps(one_v, a), u));
                _mm256_storeu_ps(rec_st.add(i), h_new);
                let o_gate = silu256_ps(_mm256_loadu_ps(rec_out.as_ptr().add(2 * D_MODEL + i)));
                _mm256_storeu_ps(gated.as_mut_ptr().add(i), _mm256_mul_ps(h_new, o_gate));
                i += 8;
            }

            let mut o_buf = [0.0f32; D_MODEL];
            matvec_avx2(&mut o_buf, &lyr.o_proj, &gated);
            i = 0;
            while i < D_MODEL {
                _mm256_storeu_ps(
                    x.as_mut_ptr().add(i),
                    _mm256_add_ps(
                        _mm256_loadu_ps(x.as_ptr().add(i)),
                        _mm256_loadu_ps(o_buf.as_ptr().add(i)),
                    ),
                );
                i += 8;
            }

            let mut h_norm2 = [0.0f32; D_MODEL];
            rmsnorm_avx2(&mut h_norm2, &x, &lyr.norm2_w);

            let mut gu = [0.0f32; 2 * D_FF];
            matvec_avx2(&mut gu, &lyr.gate_up, &h_norm2);

            let mut ffn_mid = [0.0f32; D_FF];
            i = 0;
            while i < D_FF {
                let g = silu256_ps(_mm256_loadu_ps(gu.as_ptr().add(i)));
                _mm256_storeu_ps(
                    ffn_mid.as_mut_ptr().add(i),
                    _mm256_mul_ps(g, _mm256_loadu_ps(gu.as_ptr().add(D_FF + i))),
                );
                i += 8;
            }

            let mut ffn_out = [0.0f32; D_MODEL];
            matvec_avx2(&mut ffn_out, &lyr.down, &ffn_mid);
            i = 0;
            while i < D_MODEL {
                _mm256_storeu_ps(
                    x.as_mut_ptr().add(i),
                    _mm256_add_ps(
                        _mm256_loadu_ps(x.as_ptr().add(i)),
                        _mm256_loadu_ps(ffn_out.as_ptr().add(i)),
                    ),
                );
                i += 8;
            }
        }

        let pl = &self.pooler;
        let mut p_in = [0.0f32; D_MODEL];
        rmsnorm_avx2(&mut p_in, &x, &pl.norm_in_w);
        let mut gv = [0.0f32; 2 * D_MODEL];
        matvec_avx2(&mut gv, &pl.gv_proj, &p_in);
        let mut i = 0;
        while i < D_MODEL {
            let a = sigmoid256_ps(_mm256_add_ps(
                _mm256_loadu_ps(gv.as_ptr().add(i)),
                _mm256_loadu_ps(pl.retain_b.as_ptr().add(i)),
            ));
            let v = silu256_ps(_mm256_loadu_ps(gv.as_ptr().add(D_MODEL + i)));
            let ps = _mm256_loadu_ps(st.pool_state.as_ptr().add(i));
            _mm256_storeu_ps(
                st.pool_state.as_mut_ptr().add(i),
                _mm256_fmadd_ps(a, ps, _mm256_mul_ps(_mm256_sub_ps(one_v, a), v)),
            );
            _mm256_storeu_ps(
                st.last_x.as_mut_ptr().add(i),
                _mm256_loadu_ps(x.as_ptr().add(i)),
            );
            i += 8;
        }
        st.tokens_seen += 1;
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn step_trunk_chunk_avx2(
        &self,
        st: &mut CernibundusState,
        ws: &mut CernibundusWorkspace,
        tokens: &[u16],
    ) {
        if tokens.is_empty() {
            return;
        }
        if tokens.len() == 1 {
            self.step_trunk_token_avx2(st, tokens[0]);
            return;
        }

        let one_v = _mm256_set1_ps(1.0);
        let mut pos = 0;
        while pos < tokens.len() {
            let c_len = (tokens.len() - pos).min(MAX_CHUNK);
            for t in 0..c_len {
                let tid = tokens[pos + t] as usize;
                assert!(tid < VOCAB_SIZE, "Invalid token_id {}", tid);
                ws.x[t * D_MODEL..(t + 1) * D_MODEL].copy_from_slice(&self.embed[tid]);
            }

            for l in 0..NUM_LAYERS {
                let lyr = &self.layers[l];
                let d = lyr.dilation;
                let cache_base = LAYER_CONV_OFFSET[l];
                let cache_len = LAYER_CONV_LEN[l];
                let mut rpos = st.ring_pos[l] as usize;

                for t in 0..c_len {
                    rmsnorm_avx2(
                        &mut ws.h_in[t * D_MODEL..(t + 1) * D_MODEL],
                        &ws.x[t * D_MODEL..(t + 1) * D_MODEL],
                        &lyr.norm1_w,
                    );
                    let c0 = st.conv_cache[cache_base + rpos].as_ptr();
                    let c1 = st.conv_cache[cache_base + ((rpos + d) % cache_len)].as_ptr();
                    let c2 = st.conv_cache[cache_base + ((rpos + 2 * d) % cache_len)].as_ptr();
                    let ht = ws.h_in.as_ptr().add(t * D_MODEL);
                    let hct = ws.h_conv.as_mut_ptr().add(t * D_MODEL);
                    let mut i = 0;
                    while i < D_MODEL {
                        let mut v = _mm256_loadu_ps(lyr.conv_b.as_ptr().add(i));
                        v = _mm256_fmadd_ps(
                            _mm256_loadu_ps(c0.add(i)),
                            _mm256_loadu_ps(lyr.conv_w[0].as_ptr().add(i)),
                            v,
                        );
                        v = _mm256_fmadd_ps(
                            _mm256_loadu_ps(c1.add(i)),
                            _mm256_loadu_ps(lyr.conv_w[1].as_ptr().add(i)),
                            v,
                        );
                        v = _mm256_fmadd_ps(
                            _mm256_loadu_ps(c2.add(i)),
                            _mm256_loadu_ps(lyr.conv_w[2].as_ptr().add(i)),
                            v,
                        );
                        v = _mm256_fmadd_ps(
                            _mm256_loadu_ps(ht.add(i)),
                            _mm256_loadu_ps(lyr.conv_w[3].as_ptr().add(i)),
                            v,
                        );
                        _mm256_storeu_ps(hct.add(i), silu256_ps(v));
                        i += 8;
                    }
                    st.conv_cache[cache_base + rpos]
                        .copy_from_slice(&ws.h_in[t * D_MODEL..(t + 1) * D_MODEL]);
                    rpos = (rpos + 1) % cache_len;
                }
                st.ring_pos[l] = rpos as u32;

                matchunk_avx2(
                    &mut ws.rec_out[..c_len * 3 * D_MODEL],
                    &lyr.rec_proj,
                    &ws.h_conv[..c_len * D_MODEL],
                    c_len,
                );

                let rec_st = st.rec_state[l].as_mut_ptr();
                for t in 0..c_len {
                    let ro = ws.rec_out.as_ptr().add(t * 3 * D_MODEL);
                    let gt = ws.gated.as_mut_ptr().add(t * D_MODEL);
                    let mut i = 0;
                    while i < D_MODEL {
                        let u = tanh256_ps(_mm256_loadu_ps(ro.add(i)));
                        let a = sigmoid256_ps(_mm256_add_ps(
                            _mm256_loadu_ps(ro.add(D_MODEL + i)),
                            _mm256_loadu_ps(lyr.forget_b.as_ptr().add(i)),
                        ));
                        let h_prev = _mm256_loadu_ps(rec_st.add(i));
                        let h_new =
                            _mm256_fmadd_ps(a, h_prev, _mm256_mul_ps(_mm256_sub_ps(one_v, a), u));
                        _mm256_storeu_ps(rec_st.add(i), h_new);
                        let o_gate = silu256_ps(_mm256_loadu_ps(ro.add(2 * D_MODEL + i)));
                        _mm256_storeu_ps(gt.add(i), _mm256_mul_ps(h_new, o_gate));
                        i += 8;
                    }
                }

                matchunk_avx2(
                    &mut ws.o_buf[..c_len * D_MODEL],
                    &lyr.o_proj,
                    &ws.gated[..c_len * D_MODEL],
                    c_len,
                );
                let mut i = 0;
                while i < c_len * D_MODEL {
                    _mm256_storeu_ps(
                        ws.x.as_mut_ptr().add(i),
                        _mm256_add_ps(
                            _mm256_loadu_ps(ws.x.as_ptr().add(i)),
                            _mm256_loadu_ps(ws.o_buf.as_ptr().add(i)),
                        ),
                    );
                    i += 8;
                }

                for t in 0..c_len {
                    rmsnorm_avx2(
                        &mut ws.h_in[t * D_MODEL..(t + 1) * D_MODEL],
                        &ws.x[t * D_MODEL..(t + 1) * D_MODEL],
                        &lyr.norm2_w,
                    );
                }
                matchunk_avx2(
                    &mut ws.gu[..c_len * 2 * D_FF],
                    &lyr.gate_up,
                    &ws.h_in[..c_len * D_MODEL],
                    c_len,
                );
                for t in 0..c_len {
                    let gut = ws.gu.as_ptr().add(t * 2 * D_FF);
                    let fmt = ws.ffn_mid.as_mut_ptr().add(t * D_FF);
                    let mut i = 0;
                    while i < D_FF {
                        let g = silu256_ps(_mm256_loadu_ps(gut.add(i)));
                        _mm256_storeu_ps(
                            fmt.add(i),
                            _mm256_mul_ps(g, _mm256_loadu_ps(gut.add(D_FF + i))),
                        );
                        i += 8;
                    }
                }
                matchunk_avx2(
                    &mut ws.o_buf[..c_len * D_MODEL],
                    &lyr.down,
                    &ws.ffn_mid[..c_len * D_FF],
                    c_len,
                );
                i = 0;
                while i < c_len * D_MODEL {
                    _mm256_storeu_ps(
                        ws.x.as_mut_ptr().add(i),
                        _mm256_add_ps(
                            _mm256_loadu_ps(ws.x.as_ptr().add(i)),
                            _mm256_loadu_ps(ws.o_buf.as_ptr().add(i)),
                        ),
                    );
                    i += 8;
                }
            }

            let pl = &self.pooler;
            for t in 0..c_len {
                rmsnorm_avx2(
                    &mut ws.h_in[t * D_MODEL..(t + 1) * D_MODEL],
                    &ws.x[t * D_MODEL..(t + 1) * D_MODEL],
                    &pl.norm_in_w,
                );
            }
            matchunk_avx2(
                &mut ws.gu[..c_len * 2 * D_MODEL],
                &pl.gv_proj,
                &ws.h_in[..c_len * D_MODEL],
                c_len,
            );
            for t in 0..c_len {
                let gvt = ws.gu.as_ptr().add(t * 2 * D_MODEL);
                let mut i = 0;
                while i < D_MODEL {
                    let a = sigmoid256_ps(_mm256_add_ps(
                        _mm256_loadu_ps(gvt.add(i)),
                        _mm256_loadu_ps(pl.retain_b.as_ptr().add(i)),
                    ));
                    let v = silu256_ps(_mm256_loadu_ps(gvt.add(D_MODEL + i)));
                    let ps = _mm256_loadu_ps(st.pool_state.as_ptr().add(i));
                    _mm256_storeu_ps(
                        st.pool_state.as_mut_ptr().add(i),
                        _mm256_fmadd_ps(a, ps, _mm256_mul_ps(_mm256_sub_ps(one_v, a), v)),
                    );
                    i += 8;
                }
            }
            st.last_x
                .copy_from_slice(&ws.x[(c_len - 1) * D_MODEL..c_len * D_MODEL]);
            st.tokens_seen += c_len as u64;
            pos += c_len;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval_cerno_bank_avx2(
        &self,
        pool_state: &[f32; D_MODEL],
        last_x: &[f32; D_MODEL],
        cerno_bank: &[CernoWeights],
        out_logits: &mut [f32],
    ) {
        let pl = &self.pooler;
        let mut cat_px = [0.0f32; 2 * D_MODEL];
        cat_px[..D_MODEL].copy_from_slice(pool_state);
        cat_px[D_MODEL..].copy_from_slice(last_x);

        let mut norm_cat = [0.0f32; 2 * D_MODEL];
        let mut pooled = [0.0f32; D_MODEL];
        let mut pooled_unit = [0.0f32; D_MODEL];
        rmsnorm_avx2(&mut norm_cat, &cat_px, &pl.mix_norm_w);
        matvec_avx2(&mut pooled, &pl.mix_proj, &norm_cat);
        rmsnorm_unit_avx2(&mut pooled_unit, &pooled);

        let xp = pooled_unit.as_ptr();
        let mut offset = 0;
        for cw in cerno_bank {
            let mut mid = [0.0f32; CERNO_HIDDEN];
            let wp = cw.fc1_w.as_ptr();
            let mut r = 0;
            while r < CERNO_HIDDEN {
                let w0 = wp.add(r * D_MODEL);
                let w1 = wp.add((r + 1) * D_MODEL);
                let w2 = wp.add((r + 2) * D_MODEL);
                let w3 = wp.add((r + 3) * D_MODEL);
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut c = 0;
                while c < D_MODEL {
                    let xv = _mm256_loadu_ps(xp.add(c));
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(c)), xv, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(c)), xv, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(c)), xv, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3.add(c)), xv, a3);
                    c += 8;
                }
                mid[r] = hsum256_ps(a0);
                mid[r + 1] = hsum256_ps(a1);
                mid[r + 2] = hsum256_ps(a2);
                mid[r + 3] = hsum256_ps(a3);
                r += 4;
            }
            let mut r = 0;
            while r < CERNO_HIDDEN {
                let mv = _mm256_loadu_ps(mid.as_ptr().add(r));
                _mm256_storeu_ps(mid.as_mut_ptr().add(r), silu256_ps(mv));
                r += 8;
            }

            let mp = mid.as_ptr();
            for k in 0..cw.num_classes {
                let wk = cw.fc2_w.as_ptr().add(k * CERNO_HIDDEN);
                let mut acc = _mm256_setzero_ps();
                let mut c = 0;
                while c < CERNO_HIDDEN {
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(wk.add(c)),
                        _mm256_loadu_ps(mp.add(c)),
                        acc,
                    );
                    c += 8;
                }
                out_logits[offset + k] = hsum256_ps(acc) + cw.fc2_b[k];
            }
            offset += cw.num_classes;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn probe_token_avx2(
        &self,
        st: &CernibundusState,
        token_id: u16,
        out_logits: &mut [f32; TOTAL_LOGITS],
    ) {
        let tid = token_id as usize;
        assert!(tid < VOCAB_SIZE, "Invalid probe token_id {}", tid);
        let mut x = self.embed[tid];
        let one_v = _mm256_set1_ps(1.0);

        for l in 0..NUM_LAYERS {
            let lyr = &self.layers[l];
            let d = lyr.dilation;
            let cache_base = LAYER_CONV_OFFSET[l];
            let cache_len = LAYER_CONV_LEN[l];
            let rpos = st.ring_pos[l] as usize;

            let mut h_in = [0.0f32; D_MODEL];
            rmsnorm_avx2(&mut h_in, &x, &lyr.norm1_w);

            let c0 = st.conv_cache[cache_base + rpos].as_ptr();
            let c1 = st.conv_cache[cache_base + ((rpos + d) % cache_len)].as_ptr();
            let c2 = st.conv_cache[cache_base + ((rpos + 2 * d) % cache_len)].as_ptr();

            let mut h_conv = [0.0f32; D_MODEL];
            let mut i = 0;
            while i < D_MODEL {
                let mut v = _mm256_loadu_ps(lyr.conv_b.as_ptr().add(i));
                v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(c0.add(i)),
                    _mm256_loadu_ps(lyr.conv_w[0].as_ptr().add(i)),
                    v,
                );
                v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(c1.add(i)),
                    _mm256_loadu_ps(lyr.conv_w[1].as_ptr().add(i)),
                    v,
                );
                v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(c2.add(i)),
                    _mm256_loadu_ps(lyr.conv_w[2].as_ptr().add(i)),
                    v,
                );
                v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(h_in.as_ptr().add(i)),
                    _mm256_loadu_ps(lyr.conv_w[3].as_ptr().add(i)),
                    v,
                );
                _mm256_storeu_ps(h_conv.as_mut_ptr().add(i), silu256_ps(v));
                i += 8;
            }

            let mut rec_out = [0.0f32; 3 * D_MODEL];
            matvec_avx2(&mut rec_out, &lyr.rec_proj, &h_conv);

            let mut gated = [0.0f32; D_MODEL];
            let rec_st = st.rec_state[l].as_ptr();
            i = 0;
            while i < D_MODEL {
                let u = tanh256_ps(_mm256_loadu_ps(rec_out.as_ptr().add(i)));
                let a = sigmoid256_ps(_mm256_add_ps(
                    _mm256_loadu_ps(rec_out.as_ptr().add(D_MODEL + i)),
                    _mm256_loadu_ps(lyr.forget_b.as_ptr().add(i)),
                ));
                let h_prev = _mm256_loadu_ps(rec_st.add(i));
                let h_new = _mm256_fmadd_ps(a, h_prev, _mm256_mul_ps(_mm256_sub_ps(one_v, a), u));
                let o_gate = silu256_ps(_mm256_loadu_ps(rec_out.as_ptr().add(2 * D_MODEL + i)));
                _mm256_storeu_ps(gated.as_mut_ptr().add(i), _mm256_mul_ps(h_new, o_gate));
                i += 8;
            }

            let mut o_buf = [0.0f32; D_MODEL];
            matvec_avx2(&mut o_buf, &lyr.o_proj, &gated);
            i = 0;
            while i < D_MODEL {
                _mm256_storeu_ps(
                    x.as_mut_ptr().add(i),
                    _mm256_add_ps(
                        _mm256_loadu_ps(x.as_ptr().add(i)),
                        _mm256_loadu_ps(o_buf.as_ptr().add(i)),
                    ),
                );
                i += 8;
            }

            let mut h_norm2 = [0.0f32; D_MODEL];
            rmsnorm_avx2(&mut h_norm2, &x, &lyr.norm2_w);

            let mut gu = [0.0f32; 2 * D_FF];
            matvec_avx2(&mut gu, &lyr.gate_up, &h_norm2);

            let mut ffn_mid = [0.0f32; D_FF];
            i = 0;
            while i < D_FF {
                let g = silu256_ps(_mm256_loadu_ps(gu.as_ptr().add(i)));
                _mm256_storeu_ps(
                    ffn_mid.as_mut_ptr().add(i),
                    _mm256_mul_ps(g, _mm256_loadu_ps(gu.as_ptr().add(D_FF + i))),
                );
                i += 8;
            }

            let mut ffn_out = [0.0f32; D_MODEL];
            matvec_avx2(&mut ffn_out, &lyr.down, &ffn_mid);
            i = 0;
            while i < D_MODEL {
                _mm256_storeu_ps(
                    x.as_mut_ptr().add(i),
                    _mm256_add_ps(
                        _mm256_loadu_ps(x.as_ptr().add(i)),
                        _mm256_loadu_ps(ffn_out.as_ptr().add(i)),
                    ),
                );
                i += 8;
            }
        }

        let pl = &self.pooler;
        let mut p_in = [0.0f32; D_MODEL];
        rmsnorm_avx2(&mut p_in, &x, &pl.norm_in_w);
        let mut gv = [0.0f32; 2 * D_MODEL];
        matvec_avx2(&mut gv, &pl.gv_proj, &p_in);
        let mut pool_tmp = [0.0f32; D_MODEL];
        let mut i = 0;
        while i < D_MODEL {
            let a = sigmoid256_ps(_mm256_add_ps(
                _mm256_loadu_ps(gv.as_ptr().add(i)),
                _mm256_loadu_ps(pl.retain_b.as_ptr().add(i)),
            ));
            let v = silu256_ps(_mm256_loadu_ps(gv.as_ptr().add(D_MODEL + i)));
            let ps = _mm256_loadu_ps(st.pool_state.as_ptr().add(i));
            _mm256_storeu_ps(
                pool_tmp.as_mut_ptr().add(i),
                _mm256_fmadd_ps(a, ps, _mm256_mul_ps(_mm256_sub_ps(one_v, a), v)),
            );
            i += 8;
        }
        self.eval_cerno_bank_avx2(&pool_tmp, &x, &self.cernos, out_logits);
    }
}

fn read_u32(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}

fn read_f32(r: &mut impl Read) -> f32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    f32::from_le_bytes(b)
}

fn read_f32_slice(r: &mut impl Read, dst: &mut [f32]) {
    #[cfg(target_endian = "little")]
    {
        let byte_len = dst.len() * 4;
        let slice =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, byte_len) };
        r.read_exact(slice).unwrap();
    }
    #[cfg(not(target_endian = "little"))]
    {
        for v in dst.iter_mut() {
            *v = read_f32(r);
        }
    }
}

fn read_i8_slice(r: &mut impl Read, dst: &mut [i8]) {
    let slice = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len()) };
    r.read_exact(slice).unwrap();
}

fn load_linear(r: &mut impl Read, rows: usize, cols: usize, is_int8: bool) -> LinearWeight {
    if !is_int8 {
        let mut w = vec![0.0f32; rows * cols];
        read_f32_slice(r, &mut w);
        LinearWeight::Fp32 { rows, cols, w }
    } else {
        let mut scales = vec![0.0f32; rows];
        let mut w = vec![0i8; rows * cols];
        read_f32_slice(r, &mut scales);
        read_i8_slice(r, &mut w);
        LinearWeight::Int8 {
            rows,
            cols,
            scales,
            w,
        }
    }
}

fn load_model(path: &str) -> CernibundusModel {
    let mut r = BufReader::new(File::open(path).expect("open .cerno"));
    let magic = read_u32(&mut r);
    let version = read_u32(&mut r);
    let vocab_sz = read_u32(&mut r) as usize;
    let d_model = read_u32(&mut r) as usize;
    let d_ff = read_u32(&mut r) as usize;
    let num_layers = read_u32(&mut r) as usize;
    let num_cernos = read_u32(&mut r) as usize;
    let _reserved = read_u32(&mut r);

    assert_eq!(magic, CERNO_MAGIC, "Invalid .cerno magic");
    assert!(
        version == 1 || version == 2,
        "Unsupported .cerno version {}",
        version
    );
    assert_eq!(vocab_sz, VOCAB_SIZE, "Mismatched VOCAB_SIZE");
    assert_eq!(d_model, D_MODEL, "Mismatched D_MODEL");
    assert_eq!(d_ff, D_FF, "Mismatched D_FF");
    assert_eq!(num_layers, NUM_LAYERS, "Mismatched NUM_LAYERS");
    assert_eq!(num_cernos, NUM_CERNOS, "Mismatched NUM_CERNOS");
    let is_int8 = version == 2;

    let mut embed = vec![[0.0f32; D_MODEL]; VOCAB_SIZE];
    for e in embed.iter_mut() {
        read_f32_slice(&mut r, e);
    }

    let expected_dilations = [1usize, 2, 4, 8];
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for (l, &expected_d) in expected_dilations.iter().enumerate() {
        let dilation = read_u32(&mut r) as usize;
        assert_eq!(dilation, expected_d, "Unexpected dilation at layer {}", l);
        let mut norm1_w = [0.0f32; D_MODEL];
        read_f32_slice(&mut r, &mut norm1_w);
        let mut conv_w = [[0.0f32; D_MODEL]; 4];
        for tap in conv_w.iter_mut() {
            read_f32_slice(&mut r, tap);
        }
        let mut conv_b = [0.0f32; D_MODEL];
        read_f32_slice(&mut r, &mut conv_b);
        let rec_proj = load_linear(&mut r, 3 * D_MODEL, D_MODEL, is_int8);
        let mut forget_b = [0.0f32; D_MODEL];
        read_f32_slice(&mut r, &mut forget_b);
        let o_proj = load_linear(&mut r, D_MODEL, D_MODEL, is_int8);
        let mut norm2_w = [0.0f32; D_MODEL];
        read_f32_slice(&mut r, &mut norm2_w);
        let gate_up = load_linear(&mut r, 2 * D_FF, D_MODEL, is_int8);
        let down = load_linear(&mut r, D_MODEL, D_FF, is_int8);

        layers.push(LayerWeights {
            dilation,
            norm1_w,
            conv_w,
            conv_b,
            rec_proj,
            forget_b,
            o_proj,
            norm2_w,
            gate_up,
            down,
        });
    }

    let mut norm_in_w = [0.0f32; D_MODEL];
    read_f32_slice(&mut r, &mut norm_in_w);
    let gv_proj = load_linear(&mut r, 2 * D_MODEL, D_MODEL, is_int8);
    let mut retain_b = [0.0f32; D_MODEL];
    read_f32_slice(&mut r, &mut retain_b);
    let mut mix_norm_w = [0.0f32; 2 * D_MODEL];
    read_f32_slice(&mut r, &mut mix_norm_w);
    let mix_proj = load_linear(&mut r, D_MODEL, 2 * D_MODEL, is_int8);

    let pooler = PoolerWeights {
        norm_in_w,
        gv_proj,
        retain_b,
        mix_norm_w,
        mix_proj,
    };

    let mut total_cls = 0usize;
    let mut cernos = Vec::with_capacity(NUM_CERNOS);
    for _ in 0..NUM_CERNOS {
        let num_classes = read_u32(&mut r) as usize;
        assert!(
            num_classes > 0 && num_classes <= MAX_CLASSES,
            "Invalid num_classes {}",
            num_classes
        );
        total_cls += num_classes;
        let mut norm_w = [0.0f32; D_MODEL];
        read_f32_slice(&mut r, &mut norm_w);
        let mut fc1_w = vec![0.0f32; CERNO_HIDDEN * D_MODEL];
        read_f32_slice(&mut r, &mut fc1_w);
        for row in 0..CERNO_HIDDEN {
            for col in 0..D_MODEL {
                fc1_w[row * D_MODEL + col] *= norm_w[col];
            }
        }
        let mut fc2_w = vec![0.0f32; num_classes * CERNO_HIDDEN];
        read_f32_slice(&mut r, &mut fc2_w);
        let mut fc2_b = vec![0.0f32; num_classes];
        read_f32_slice(&mut r, &mut fc2_b);
        cernos.push(CernoWeights {
            num_classes,
            fc1_w,
            fc2_w,
            fc2_b,
        });
    }
    assert_eq!(total_cls, TOTAL_LOGITS, "Mismatched total logits");
    let mut extra = [0u8; 1];
    assert_eq!(
        r.read(&mut extra).unwrap(),
        0,
        "Unexpected trailing bytes in .cerno"
    );

    CernibundusModel {
        version,
        embed,
        layers,
        pooler,
        cernos,
    }
}

fn contains_ci(hay: &str, needle: &str) -> bool {
    hay.to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
}

#[allow(clippy::too_many_arguments)]
fn reconcile_domain_anchors(
    tail_str: &str,
    best_s: &mut usize,
    conf: &mut f32,
    margin: &mut f32,
    srv_ready: &mut bool,
    out_idx: &mut usize,
    prompt_b: &mut bool,
    hang_l: &mut bool,
    auth_req: &mut bool,
    auth_margin: f32,
    rk_idx: &mut usize,
    rk_margin: f32,
    gc_idx: &mut usize,
    gc_margin: f32,
) {
    let auth_anchor = [
        "permission denied (publickey",
        "gh auth login",
        "gcloud auth login",
        "http 401",
        "http error 401",
        "401 unauthorized",
        "401 client error",
        "status 401",
        "code e401",
        "http 403",
        "http error 403",
        "403 forbidden",
        "status 403",
        "unauthorized:",
        "authentication required",
        "expiredtoken",
        "invalid auth token",
        "token has expired",
        "bad credentials",
        "authentication failed for ",
        "password authentication failed",
        "could not read username for",
        "password for 'http",
        "[sudo] password for ",
        "username for ",
        "passphrase for ",
        "authentication token:",
        "enter passphrase for key",
        "please login",
        "not logged in",
        "missing api key",
    ]
    .iter()
    .any(|p| contains_ci(tail_str, p));

    let disk_anchor = [
        "no space left on device",
        "errno 28",
        "disk quota exceeded",
        "database or disk is full",
        "code enospc",
        "enospc:",
    ]
    .iter()
    .any(|p| contains_ci(tail_str, p));

    let oom_anchor = ["out of memory", "oom-kill", "cannot allocate memory"]
        .iter()
        .any(|p| contains_ci(tail_str, p));

    let merge_conflict_anchor = [
        "conflict (content):",
        "conflict (modify/delete):",
        "conflict (add/add):",
        "conflict (rename/",
        "conflict (submodule):",
        "automatic merge failed; fix conflicts",
        "resolve all conflicts manually",
        "you have unmerged paths",
        "because of an unresolved conflict",
        "unmerged files",
    ]
    .iter()
    .any(|p| contains_ci(tail_str, p));

    let rejected_or_lock_anchor = [
        "! [rejected]",
        "! [remote rejected]",
        "non-fast-forward",
        "another git process seems to be running",
    ]
    .iter()
    .any(|p| contains_ci(tail_str, p))
        || (contains_ci(tail_str, ".git/")
            && contains_ci(tail_str, ".lock")
            && contains_ci(tail_str, "file exists"));

    if auth_anchor {
        *auth_req = true;
    }
    if disk_anchor {
        *rk_idx = 2;
    } else if oom_anchor {
        *rk_idx = 1;
    }
    if merge_conflict_anchor {
        *gc_idx = 1;
    } else if rejected_or_lock_anchor {
        *gc_idx = 2;
    }

    let benign_local_error = [
        "no such file or directory",
        "directory not empty",
        "is a directory",
        "not a directory",
        "command not found",
        "you have unstaged changes",
        "please commit or stash them",
        "not something we can merge",
        "assertionerror",
    ]
    .iter()
    .any(|p| contains_ci(tail_str, p))
        || tail_str.contains("\nRan ")
        || tail_str.starts_with("Ran ");

    let local_fs_perm_denied = contains_ci(tail_str, "permission denied") && !auth_anchor;

    if !auth_anchor && (auth_margin < 4.5 || benign_local_error || local_fs_perm_denied) {
        *auth_req = false;
    }
    if !disk_anchor
        && !oom_anchor
        && (rk_margin < 4.5 || benign_local_error || local_fs_perm_denied)
    {
        *rk_idx = 0;
    }
    if !merge_conflict_anchor
        && !rejected_or_lock_anchor
        && (gc_margin < 4.5 || benign_local_error || local_fs_perm_denied)
    {
        *gc_idx = 0;
    }

    let has_sq = [
        "QUEUED job=",
        "WAITING_WATCHER",
        "STARTED job=",
        "[ship] ",
        "CI turn ",
        "REBASED ",
        "PUSH_EXIT=",
        "MERGE_EXIT=",
        "DONE job=",
        "FAILED reason=",
        "QUIET job=",
        "WATCHER_LOST ",
    ]
    .iter()
    .any(|p| tail_str.contains(p));

    if has_sq {
        let d_pos = tail_str.rfind("DONE job=");
        let f_pos = tail_str.rfind("FAILED reason=");
        let q_pos = tail_str
            .rfind("QUIET job=")
            .or_else(|| tail_str.rfind("WATCHER_LOST "));
        let mut win_type = 0usize;
        let mut best_pos = 0usize;
        if let Some(p) = d_pos {
            best_pos = p;
            win_type = 1;
        }
        if let Some(p) = f_pos {
            if win_type == 0 || p > best_pos {
                best_pos = p;
                win_type = 2;
            }
        }
        if let Some(p) = q_pos {
            if win_type == 0 || p > best_pos {
                win_type = 4;
            }
        }
        if win_type == 1 {
            *best_s = 1;
            *out_idx = 1;
            *prompt_b = false;
            *hang_l = false;
            *conf = (*conf).max(0.99);
            *margin = (*margin).max(8.0);
        } else if win_type == 2 {
            *best_s = 2;
            *out_idx = 2;
            *prompt_b = false;
            *hang_l = false;
            *conf = (*conf).max(0.99);
            *margin = (*margin).max(8.0);
        } else if win_type == 4 {
            *best_s = 4;
            *out_idx = 0;
            *hang_l = true;
            *conf = (*conf).max(0.99);
            *margin = (*margin).max(8.0);
        } else if !*prompt_b {
            *best_s = 0;
            *out_idx = 0;
            *srv_ready = false;
            *hang_l = false;
        }
    } else {
        let srv_banner = [
            "Uvicorn running on http",
            "VITE v",
            "Local:   http",
            "Listening on http",
            "Running on http://",
            "Server is ready to accept connections",
        ]
        .iter()
        .any(|p| tail_str.contains(p));
        if srv_banner && !*hang_l && !*prompt_b {
            *best_s = 1;
            *srv_ready = true;
            *out_idx = 1;
        }
    }
}

fn run_cli_sift(
    model: &CernibundusModel,
    ws: &mut CernibundusWorkspace,
    text: &str,
    dt_ms: f32,
    is_stderr: bool,
) {
    let t0 = Instant::now();
    let state_names = [
        "RUNNING",
        "SUCCEEDED",
        "FAILED",
        "NEEDS_INPUT",
        "STUCK_LOOP",
    ];
    let outcome_names = ["IN_PROGRESS", "PASS", "FAIL"];
    let rk_names = ["NORMAL", "OOM_KILLED", "DISK_FULL"];
    let gc_names = ["NORMAL", "MERGE_CONFLICT", "REJECTED_OR_LOCK"];

    if text.is_empty() {
        let ovh_us = t0.elapsed().as_nanos() as f64 / 1000.0;
        println!("{{");
        println!("  \"tool\": \"cerno.state\",");
        println!(
            "  \"engine\": \"cernibundus_rust_avx2_{}\",",
            if model.version == 2 { "int8" } else { "fp32" }
        );
        println!("  \"cerno_overhead_us\": {:.2},", ovh_us);
        println!("  \"cerno.state\": \"RUNNING\",");
        println!("  \"cerno_state\": \"RUNNING\",");
        println!("  \"confidence\": 1.0000,");
        println!("  \"logit_margin\": 10.0000,");
        println!("  \"should_interrupt\": false,");
        println!("  \"cerno.server_ready\": false,");
        println!("  \"cerno_server_ready\": false,");
        println!("  \"cerno.outcome\": \"IN_PROGRESS\",");
        println!("  \"cerno_outcome\": \"IN_PROGRESS\",");
        println!("  \"cerno.prompt\": false,");
        println!("  \"cerno_prompt\": false,");
        println!("  \"cerno.hang_loop\": false,");
        println!("  \"cerno_hang_loop\": false,");
        println!("  \"cerno.auth_required\": false,");
        println!("  \"cerno_auth_required\": false,");
        println!("  \"cerno.resource_kill\": \"NORMAL\",");
        println!("  \"cerno_resource_kill\": \"NORMAL\",");
        println!("  \"cerno.git_conflict\": \"NORMAL\",");
        println!("  \"cerno_git_conflict\": \"NORMAL\"");
        println!("}}");
        return;
    }

    let mut st = CernibundusState::new();
    let mut parser = CernibundusStreamParser::new();
    let mut toks = Vec::with_capacity(text.len() + 16);
    parser.feed(text.as_bytes(), is_stderr, 0.0, true, &mut toks);
    if dt_ms >= 10000.0 {
        toks.push(TOK_DT_10S_IDLE);
    } else if dt_ms >= 1000.0 {
        toks.push(TOK_DT_2S);
    } else if dt_ms >= 100.0 {
        toks.push(TOK_DT_100MS);
    }

    let mut logits = [0.0f32; TOTAL_LOGITS];
    unsafe {
        model.step_trunk_chunk_avx2(&mut st, ws, &toks);
        model.eval_cerno_bank_avx2(&st.pool_state, &st.last_x, &model.cernos, &mut logits);
    }

    let mut best_s = 0usize;
    let mut second_s = 1usize;
    if logits[1] > logits[0] {
        best_s = 1;
        second_s = 0;
    }
    for k in 2..5 {
        if logits[k] > logits[best_s] {
            second_s = best_s;
            best_s = k;
        } else if logits[k] > logits[second_s] {
            second_s = k;
        }
    }
    let max_l = logits[best_s];
    let sum_exp: f32 = (0..5).map(|k| (logits[k] - max_l).exp()).sum();
    let mut conf = 1.0f32 / sum_exp;
    let mut margin = logits[best_s] - logits[second_s];

    let mut srv_ready = logits[6] > logits[5];
    let mut out_idx = 0usize;
    if logits[8] > logits[7 + out_idx] {
        out_idx = 1;
    }
    if logits[9] > logits[7 + out_idx] {
        out_idx = 2;
    }
    let mut prompt_b = logits[11] > logits[10];
    let mut hang_l = logits[13] > logits[12];
    let mut auth_req = logits[15] > logits[14];
    let auth_margin = logits[15] - logits[14];
    let mut rk_idx = 0usize;
    if logits[17] > logits[16 + rk_idx] {
        rk_idx = 1;
    }
    if logits[18] > logits[16 + rk_idx] {
        rk_idx = 2;
    }
    let rk_margin = logits[16 + rk_idx] - logits[16];
    let mut gc_idx = 0usize;
    if logits[20] > logits[19 + gc_idx] {
        gc_idx = 1;
    }
    if logits[21] > logits[19 + gc_idx] {
        gc_idx = 2;
    }
    let gc_margin = logits[19 + gc_idx] - logits[19];

    reconcile_domain_anchors(
        text,
        &mut best_s,
        &mut conf,
        &mut margin,
        &mut srv_ready,
        &mut out_idx,
        &mut prompt_b,
        &mut hang_l,
        &mut auth_req,
        auth_margin,
        &mut rk_idx,
        rk_margin,
        &mut gc_idx,
        gc_margin,
    );

    let should_int = best_s != 0 && margin >= 1.0;
    let ovh_us = t0.elapsed().as_nanos() as f64 / 1000.0;

    println!("{{");
    println!("  \"tool\": \"cerno.state\",");
    println!(
        "  \"engine\": \"cernibundus_rust_avx2_{}\",",
        if model.version == 2 { "int8" } else { "fp32" }
    );
    println!("  \"cerno_overhead_us\": {:.2},", ovh_us);
    println!("  \"cerno.state\": \"{}\",", state_names[best_s]);
    println!("  \"cerno_state\": \"{}\",", state_names[best_s]);
    println!("  \"confidence\": {:.4},", conf);
    println!("  \"logit_margin\": {:.4},", margin);
    println!("  \"should_interrupt\": {},", should_int);
    println!("  \"cerno.server_ready\": {},", srv_ready);
    println!("  \"cerno_server_ready\": {},", srv_ready);
    println!("  \"cerno.outcome\": \"{}\",", outcome_names[out_idx]);
    println!("  \"cerno_outcome\": \"{}\",", outcome_names[out_idx]);
    println!("  \"cerno.prompt\": {},", prompt_b);
    println!("  \"cerno_prompt\": {},", prompt_b);
    println!("  \"cerno.hang_loop\": {},", hang_l);
    println!("  \"cerno_hang_loop\": {},", hang_l);
    println!("  \"cerno.auth_required\": {},", auth_req);
    println!("  \"cerno_auth_required\": {},", auth_req);
    println!("  \"cerno.resource_kill\": \"{}\",", rk_names[rk_idx]);
    println!("  \"cerno_resource_kill\": \"{}\",", rk_names[rk_idx]);
    println!("  \"cerno.git_conflict\": \"{}\",", gc_names[gc_idx]);
    println!("  \"cerno_git_conflict\": \"{}\"", gc_names[gc_idx]);
    println!("}}");
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    assert!(
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
        "AVX2 and FMA CPU support required"
    );

    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage:\n  {} <model.cerno> <parity_vectors.bin>\n  {} <model.cerno> --sift \"<stream_text>\" [dt_ms] [is_stderr]",
            args[0], args[0]
        );
        std::process::exit(1);
    }

    let model = load_model(&args[1]);
    let mut ws = CernibundusWorkspace::new();
    if args[2] == "--sift" {
        let text = args.get(3).map(|s| s.as_str()).unwrap_or("");
        let dt_ms: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let is_stderr: bool = args
            .get(5)
            .map(|s| s == "1" || s == "true")
            .unwrap_or(false);
        run_cli_sift(&model, &mut ws, text, dt_ms, is_stderr);
        return;
    }

    let mut vf = BufReader::new(File::open(&args[2]).expect("open parity_vectors.bin"));
    let num_vecs = read_u32(&mut vf);

    let mut st = CernibundusState::new();
    let mut st_single = CernibundusState::new();
    let mut max_abs_diff_vs_fp32 = 0.0f32;
    let mut max_abs_diff_vs_ref = 0.0f32;
    let mut max_chunk_vs_single_diff = 0.0f32;
    let mut max_probe_diff = 0.0f32;
    let mut top1_matches = 0u32;

    for _ in 0..num_vecs {
        let seq_len = read_u32(&mut vf) as usize;
        assert!(seq_len > 0, "Empty parity vector sequence");
        let _true_state = read_u32(&mut vf);
        let mut tok_bytes = vec![0u8; seq_len * 2];
        vf.read_exact(&mut tok_bytes).unwrap();
        let toks: Vec<u16> = tok_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let mut ref_fp32 = [0.0f32; TOTAL_LOGITS];
        let mut ref_int8 = [0.0f32; TOTAL_LOGITS];
        read_f32_slice(&mut vf, &mut ref_fp32);
        read_f32_slice(&mut vf, &mut ref_int8);

        st.reset();
        let mut out_logits = [0.0f32; TOTAL_LOGITS];
        unsafe {
            model.step_trunk_chunk_avx2(&mut st, &mut ws, &toks);
            model.eval_cerno_bank_avx2(&st.pool_state, &st.last_x, &model.cernos, &mut out_logits);
        }

        st_single.reset();
        let mut probe_logits = [0.0f32; TOTAL_LOGITS];
        let mut single_logits = [0.0f32; TOTAL_LOGITS];
        unsafe {
            for &tid in &toks[..seq_len - 1] {
                model.step_trunk_token_avx2(&mut st_single, tid);
            }
            model.probe_token_avx2(&st_single, toks[seq_len - 1], &mut probe_logits);
            model.step_trunk_token_avx2(&mut st_single, toks[seq_len - 1]);
            model.eval_cerno_bank_avx2(
                &st_single.pool_state,
                &st_single.last_x,
                &model.cernos,
                &mut single_logits,
            );
        }

        let target_ref = if model.version == 2 {
            &ref_int8
        } else {
            &ref_fp32
        };
        for i in 0..TOTAL_LOGITS {
            let df = (out_logits[i] - ref_fp32[i]).abs();
            if df > max_abs_diff_vs_fp32 {
                max_abs_diff_vs_fp32 = df;
            }
            let dr = (out_logits[i] - target_ref[i]).abs();
            if dr > max_abs_diff_vs_ref {
                max_abs_diff_vs_ref = dr;
            }
            let dc = (out_logits[i] - single_logits[i]).abs();
            if dc > max_chunk_vs_single_diff {
                max_chunk_vs_single_diff = dc;
            }
            let dp = (probe_logits[i] - single_logits[i]).abs();
            if dp > max_probe_diff {
                max_probe_diff = dp;
            }
        }

        let pred_cls = (0..5)
            .max_by(|&a, &b| out_logits[a].total_cmp(&out_logits[b]))
            .unwrap();
        let ref_cls = (0..5)
            .max_by(|&a, &b| ref_fp32[a].total_cmp(&ref_fp32[b]))
            .unwrap();
        if pred_cls == ref_cls {
            top1_matches += 1;
        }
    }

    // Verify all 15 adversarial differential parser cases against Python StatefulStreamParser
    let num_parser_cases = read_u32(&mut vf);
    let mut parser_matches = 0u32;
    for pc in 0..num_parser_cases {
        let num_chunks = read_u32(&mut vf);
        let mut parser = CernibundusStreamParser::new();
        let mut got_toks = Vec::new();
        for _ in 0..num_chunks {
            let raw_len = read_u32(&mut vf) as usize;
            let is_err = read_u32(&mut vf) != 0;
            let dt_ms = read_f32(&mut vf);
            let fl = read_u32(&mut vf) != 0;
            let mut raw = vec![0u8; raw_len];
            if raw_len > 0 {
                vf.read_exact(&mut raw).unwrap();
            }
            parser.feed(&raw, is_err, dt_ms, fl, &mut got_toks);
        }
        let exp_len = read_u32(&mut vf) as usize;
        let mut exp_bytes = vec![0u8; exp_len * 2];
        vf.read_exact(&mut exp_bytes).unwrap();
        let exp_toks: Vec<u16> = exp_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        if got_toks == exp_toks {
            parser_matches += 1;
        } else {
            eprintln!(
                "Parser mismatch on case {}: got={:?} exp={:?}",
                pc, got_toks, exp_toks
            );
        }
    }

    if parser_matches != num_parser_cases
        || top1_matches != num_vecs
        || max_abs_diff_vs_ref > 1e-4
        || max_chunk_vs_single_diff > 1e-4
        || max_probe_diff > 1e-5
    {
        eprintln!(
            "PARITY GATE FAILED: parser={}/{} top1={}/{} ref_diff={:.6} chunk_diff={:.6} probe_diff={:.6}",
            parser_matches,
            num_parser_cases,
            top1_matches,
            num_vecs,
            max_abs_diff_vs_ref,
            max_chunk_vs_single_diff,
            max_probe_diff
        );
        std::process::exit(1);
    }

    st.reset();
    let mut logits = [0.0f32; TOTAL_LOGITS];
    let mut logits_many = [0.0f32; TOTAL_LOGITS * 25];
    let dummy_seq: Vec<u16> = (0..256).map(|i| (32 + (i % 90)) as u16).collect();
    unsafe {
        model.step_trunk_chunk_avx2(&mut st, &mut ws, &dummy_seq);
    }

    let iters_1b = 10_000;
    let t0 = Instant::now();
    unsafe {
        for i in 0..iters_1b {
            model.step_trunk_token_avx2(&mut st, (48 + (i & 63)) as u16);
        }
    }
    let trunk_1b_us = t0.elapsed().as_nanos() as f64 / (iters_1b as f64) / 1000.0;

    let t0 = Instant::now();
    unsafe {
        for i in 0..iters_1b {
            model.step_trunk_token_avx2(&mut st, (48 + (i & 63)) as u16);
            model.eval_cerno_bank_avx2(&st.pool_state, &st.last_x, &model.cernos, &mut logits);
            std::hint::black_box(&logits);
        }
    }
    let full_1b_us = t0.elapsed().as_nanos() as f64 / (iters_1b as f64) / 1000.0;

    let t0 = Instant::now();
    unsafe {
        for _ in 0..iters_1b {
            model.probe_token_avx2(&st, TOK_DT_2S, &mut logits);
            std::hint::black_box(&logits);
        }
    }
    let probe_1b_us = t0.elapsed().as_nanos() as f64 / (iters_1b as f64) / 1000.0;

    let iters_32b = 4_000;
    let t0 = Instant::now();
    unsafe {
        for i in 0..iters_32b {
            let start = i & 31;
            model.step_trunk_chunk_avx2(&mut st, &mut ws, &dummy_seq[start..start + 32]);
            model.eval_cerno_bank_avx2(&st.pool_state, &st.last_x, &model.cernos, &mut logits);
            std::hint::black_box(&logits);
        }
    }
    let chunk_32b_us = t0.elapsed().as_nanos() as f64 / (iters_32b as f64) / 1000.0;

    let iters_256b = 1_000;
    let t0 = Instant::now();
    unsafe {
        for _ in 0..iters_256b {
            st.reset();
            model.step_trunk_chunk_avx2(&mut st, &mut ws, &dummy_seq);
            model.eval_cerno_bank_avx2(&st.pool_state, &st.last_x, &model.cernos, &mut logits);
            std::hint::black_box(&logits);
        }
    }
    let win_256b_us = t0.elapsed().as_nanos() as f64 / (iters_256b as f64) / 1000.0;

    let mut distinct_cernos: Vec<CernoWeights> = (0..100)
        .map(|h| {
            let mut cw = model.cernos[h % NUM_CERNOS].clone();
            cw.fc2_b[0] += (h as f32) * 1e-7;
            cw
        })
        .collect();
    std::hint::black_box(&mut distinct_cernos);

    let iters_cernos = 40_000;
    let cerno_counts = [1usize, 5, 10, 50, 100];
    let mut cerno_us = [0.0f64; 5];
    for (hc, &nh) in cerno_counts.iter().enumerate() {
        let it = if nh > 10 {
            iters_cernos / 5
        } else {
            iters_cernos
        };
        let t0 = Instant::now();
        unsafe {
            for _ in 0..it {
                model.eval_cerno_bank_avx2(
                    &st.pool_state,
                    &st.last_x,
                    &distinct_cernos[..nh],
                    &mut logits_many,
                );
                std::hint::black_box(&logits_many);
            }
        }
        cerno_us[hc] = t0.elapsed().as_nanos() as f64 / (it as f64) / 1000.0;
    }

    println!("{{");
    println!(
        "  \"engine\": \"cernibundus_rust_avx2_{}\",",
        if model.version == 2 { "int8" } else { "fp32" }
    );
    println!(
        "  \"parser_differential_cases\": \"{}/{}\",",
        parser_matches, num_parser_cases
    );
    println!(
        "  \"max_abs_logit_diff_vs_ref\": {:.6},",
        max_abs_diff_vs_ref
    );
    println!(
        "  \"max_abs_logit_diff_vs_pytorch_fp32\": {:.6},",
        max_abs_diff_vs_fp32
    );
    println!(
        "  \"max_chunk_vs_single_diff\": {:.6},",
        max_chunk_vs_single_diff
    );
    println!("  \"max_probe_vs_step_diff\": {:.6},", max_probe_diff);
    println!(
        "  \"top1_parity_matches\": \"{}/{}\",",
        top1_matches, num_vecs
    );
    println!(
        "  \"state_bytes\": {},",
        std::mem::size_of::<CernibundusState>()
    );
    println!("  \"trunk_1B_step_us\": {:.3},", trunk_1b_us);
    println!("  \"step_1B_with_5cernos_us\": {:.3},", full_1b_us);
    println!("  \"probe_silence_1B_nonmutating_us\": {:.3},", probe_1b_us);
    println!("  \"chunk_32B_with_5cernos_us\": {:.3},", chunk_32b_us);
    println!("  \"window_256B_with_5cernos_us\": {:.3},", win_256b_us);
    println!("  \"readout_1cerno_us\": {:.3},", cerno_us[0]);
    println!("  \"readout_5cernos_only_us\": {:.3},", cerno_us[1]);
    println!("  \"readout_10cernos_us\": {:.3},", cerno_us[2]);
    println!("  \"readout_50cernos_l3_us\": {:.3},", cerno_us[3]);
    println!("  \"readout_100cernos_l3_us\": {:.3},", cerno_us[4]);
    println!(
        "  \"single_cerno_marginal_l3_us\": {:.3}",
        (cerno_us[4] - cerno_us[0]) / 99.0
    );
    println!("}}");
}
