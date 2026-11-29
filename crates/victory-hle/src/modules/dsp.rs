//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Convolution streams run a uniformly partitioned FFT overlap-add engine
//! (block sizes `512 | 1024 | 2048`, FFT sizes `1024 | 2048 | 4096`, 1–2
//! channels) with precomputed twiddle tables and zero heap allocations on
//! `XDspSubmitCommand`.
//!
//! Format assumptions:
//! - `ir` supplies time-domain `f32` impulse response samples (`ir_floats`
//!   total floats), partitioned into `N = 2 * frames` FFT blocks on
//!   `XDspActivate`. Non-finite values in the IR, input, or gains are
//!   sanitized to `0.0` so NaN/Inf can never poison the delay line.
//! - Multi-channel (`channels == 2`) buffers and IRs use planar per-channel
//!   layout: channel 0 occupies `[0..frames]` (IR `[0..ir_floats/2]`) and
//!   channel 1 occupies `[frames..2*frames]` (IR `[ir_floats/2..ir_floats]`),
//!   scaled independently by `gains[0]` and `gains[1]`.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

/// Hard cap on IR length (128 s at 48 kHz stereo) to prevent OOM on bogus descriptors.
const MAX_IR_FLOATS: usize = 48_000 * 128 * 2;

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Precomputed iterative Cooley-Tukey radix-2 DIT forward FFT plan.
struct FftPlan {
    n: usize,
    bit_rev: Vec<usize>,
    /// Stage twiddles `exp(-i * 2pi * j / len)` for stages `half = 2, 4, ..., n/2`.
    /// Stage 0 (`half = 1`) has twiddle `(1, 0)` and is handled directly.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two() && n >= 4);
        let bits = n.trailing_zeros();
        let bit_rev = (0..n)
            .map(|i| i.reverse_bits() >> (usize::BITS - bits))
            .collect();

        let mut tw_re = Vec::with_capacity(n - 2);
        let mut tw_im = Vec::with_capacity(n - 2);
        let mut half = 2;
        while half < n {
            let len = (half * 2) as f64;
            let step = -std::f64::consts::TAU / len;
            for j in 0..half {
                let angle = step * j as f64;
                tw_re.push(angle.cos() as f32);
                tw_im.push(angle.sin() as f32);
            }
            half *= 2;
        }
        Self {
            n,
            bit_rev,
            tw_re,
            tw_im,
        }
    }

    /// In-place forward complex DFT (`re`, `im` each of length `self.n`).
    fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);

        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        // Stage 0 (half = 1, twiddle = 1 + 0i).
        let mut i = 0;
        while i < n {
            let r0 = re[i];
            let i0 = im[i];
            let r1 = re[i + 1];
            let i1 = im[i + 1];
            re[i] = r0 + r1;
            im[i] = i0 + i1;
            re[i + 1] = r0 - r1;
            im[i + 1] = i0 - i1;
            i += 2;
        }

        // Stages 1..log2(n).
        let mut half = 2;
        let mut tw_off = 0;
        while half < n {
            let step = half * 2;
            let tw_r = &self.tw_re[tw_off..tw_off + half];
            let tw_i = &self.tw_im[tw_off..tw_off + half];
            let mut base = 0;
            while base < n {
                for j in 0..half {
                    let a = base + j;
                    let b = a + half;
                    let wr = tw_r[j];
                    let wi = tw_i[j];
                    let br = re[b];
                    let bi = im[b];
                    let tr = wr * br - wi * bi;
                    let ti = wr * bi + wi * br;
                    let ar = re[a];
                    let ai = im[a];
                    re[a] = ar + tr;
                    im[a] = ai + ti;
                    re[b] = ar - tr;
                    im[b] = ai - ti;
                }
                base += step;
            }
            tw_off += half;
            half = step;
        }
    }
}

fn fft_plan(fft_size: usize) -> &'static FftPlan {
    static PLAN_1024: OnceLock<FftPlan> = OnceLock::new();
    static PLAN_2048: OnceLock<FftPlan> = OnceLock::new();
    static PLAN_4096: OnceLock<FftPlan> = OnceLock::new();
    match fft_size {
        0x400 => PLAN_1024.get_or_init(|| FftPlan::new(0x400)),
        0x800 => PLAN_2048.get_or_init(|| FftPlan::new(0x800)),
        0x1000 => PLAN_4096.get_or_init(|| FftPlan::new(0x1000)),
        _ => unreachable!("validated frames are 0x200 | 0x400 | 0x800"),
    }
}

/// Reusable per-stream FFT scratch buffers (zero heap allocations per block).
struct Scratch {
    fft_re: Vec<f32>,
    fft_im: Vec<f32>,
    acc_re: Vec<f32>,
    acc_im: Vec<f32>,
}

impl Scratch {
    fn new(frames: usize) -> Self {
        let fft_size = frames * 2;
        let bins = frames + 1;
        Self {
            fft_re: vec![0.0; fft_size],
            fft_im: vec![0.0; fft_size],
            acc_re: vec![0.0; bins],
            acc_im: vec![0.0; bins],
        }
    }
}

/// Per-channel uniformly partitioned overlap-add convolver.
///
/// Stores only conjugate-symmetric half-spectra (`bins = frames + 1`) in
/// split-complex layout for cache density and auto-vectorization, and skips
/// completely silent IR partitions.
struct ChannelConvolver {
    frames: usize,
    bins: usize,
    fdl_len: usize,
    fdl_head: usize,
    /// Delay (in blocks) for each stored non-zero IR partition.
    ir_delays: Vec<usize>,
    ir_re: Vec<f32>,
    ir_im: Vec<f32>,
    fdl_re: Vec<f32>,
    fdl_im: Vec<f32>,
    overlap: Vec<f32>,
}

impl ChannelConvolver {
    fn empty(frames: usize) -> Self {
        Self {
            frames,
            bins: frames + 1,
            fdl_len: 0,
            fdl_head: 0,
            ir_delays: Vec::new(),
            ir_re: Vec::new(),
            ir_im: Vec::new(),
            fdl_re: Vec::new(),
            fdl_im: Vec::new(),
            overlap: Vec::new(),
        }
    }

    fn from_ir(
        frames: usize,
        ir_ptr: *const f32,
        ir_offset: usize,
        ir_len: usize,
        plan: &FftPlan,
        scratch: &mut Scratch,
    ) -> Self {
        if ir_ptr.is_null() || ir_len == 0 {
            return Self::empty(frames);
        }
        let bins = frames + 1;
        let total_parts = ir_len.div_ceil(frames);
        let mut ir_delays = Vec::new();
        let mut ir_re = Vec::new();
        let mut ir_im = Vec::new();
        let mut max_nonzero_part = None;

        for p in 0..total_parts {
            let start = p * frames;
            let count = (ir_len - start).min(frames);
            scratch.fft_re.fill(0.0);
            scratch.fft_im.fill(0.0);
            let mut nonzero = false;
            for i in 0..count {
                // SAFETY: `ir_ptr` covers `ir_offset + ir_len` floats; `read_unaligned`
                // handles arbitrary guest alignment safely.
                let s = sanitize_f32(unsafe { ir_ptr.add(ir_offset + start + i).read_unaligned() });
                if s != 0.0 {
                    nonzero = true;
                }
                scratch.fft_re[i] = s;
            }
            if !nonzero {
                continue;
            }
            plan.forward(&mut scratch.fft_re, &mut scratch.fft_im);
            ir_delays.push(p);
            ir_re.extend_from_slice(&scratch.fft_re[..bins]);
            ir_im.extend_from_slice(&scratch.fft_im[..bins]);
            max_nonzero_part = Some(p);
        }

        let Some(last_part) = max_nonzero_part else {
            return Self::empty(frames);
        };
        let fdl_len = last_part + 1;
        Self {
            frames,
            bins,
            fdl_len,
            fdl_head: 0,
            ir_delays,
            ir_re,
            ir_im,
            fdl_re: vec![0.0; fdl_len * bins],
            fdl_im: vec![0.0; fdl_len * bins],
            overlap: vec![0.0; frames],
        }
    }

    fn process_block(
        &mut self,
        input: *const f32,
        output: *mut f32,
        ch_offset: usize,
        gain: f32,
        plan: &FftPlan,
        scratch: &mut Scratch,
    ) {
        let frames = self.frames;
        if self.fdl_len == 0 {
            if !output.is_null() {
                // SAFETY: caller's output buffer holds `frames` floats at `ch_offset`.
                unsafe { std::ptr::write_bytes(output.add(ch_offset), 0, frames) };
            }
            return;
        }

        let n = frames * 2;
        let bins = self.bins;
        let gain = sanitize_f32(gain);

        // 1. Copy sanitized time-domain input block into zero-padded FFT buffer.
        if !input.is_null() {
            for i in 0..frames {
                // SAFETY: caller's input buffer holds `frames` floats at `ch_offset`.
                scratch.fft_re[i] = sanitize_f32(unsafe { input.add(ch_offset + i).read_unaligned() });
            }
        } else {
            scratch.fft_re[..frames].fill(0.0);
        }
        scratch.fft_re[frames..n].fill(0.0);
        scratch.fft_im.fill(0.0);

        // 2. Forward FFT and insert half-spectrum into the FDL at `fdl_head`.
        plan.forward(&mut scratch.fft_re, &mut scratch.fft_im);
        let head = self.fdl_head;
        let head_off = head * bins;
        self.fdl_re[head_off..head_off + bins].copy_from_slice(&scratch.fft_re[..bins]);
        self.fdl_im[head_off..head_off + bins].copy_from_slice(&scratch.fft_im[..bins]);

        // 3. Frequency-domain multiply-accumulate over non-zero IR partitions.
        let acc_re = &mut scratch.acc_re[..bins];
        let acc_im = &mut scratch.acc_im[..bins];
        acc_re.fill(0.0);
        acc_im.fill(0.0);

        let fdl_len = self.fdl_len;
        for (idx, &delay) in self.ir_delays.iter().enumerate() {
            let slot = if head >= delay {
                head - delay
            } else {
                head + fdl_len - delay
            };
            let f_off = slot * bins;
            let h_off = idx * bins;
            let xr = &self.fdl_re[f_off..f_off + bins];
            let xi = &self.fdl_im[f_off..f_off + bins];
            let hr = &self.ir_re[h_off..h_off + bins];
            let hi = &self.ir_im[h_off..h_off + bins];
            for k in 0..bins {
                let xrk = xr[k];
                let xik = xi[k];
                let hrk = hr[k];
                let hik = hi[k];
                acc_re[k] += xrk * hrk - xik * hik;
                acc_im[k] += xrk * hik + xik * hrk;
            }
        }

        self.fdl_head = if head + 1 == fdl_len { 0 } else { head + 1 };

        // 4. Inverse FFT via IFFT(Z) = (1/N) * conj(FFT(conj(Z))).
        //    Load conj(Z) with Hermitian symmetry into (fft_re, fft_im).
        scratch.fft_re[0] = acc_re[0];
        scratch.fft_im[0] = 0.0;
        scratch.fft_re[frames] = acc_re[frames];
        scratch.fft_im[frames] = 0.0;
        for k in 1..frames {
            let r = acc_re[k];
            let im = acc_im[k];
            scratch.fft_re[k] = r;
            scratch.fft_im[k] = -im;
            scratch.fft_re[n - k] = r;
            scratch.fft_im[n - k] = im;
        }
        plan.forward(&mut scratch.fft_re, &mut scratch.fft_im);

        // 5. Overlap-add, apply gain, and save new overlap tail.
        let inv_n = 1.0 / (n as f32);
        for i in 0..frames {
            let y = sanitize_f32(scratch.fft_re[i] * inv_n + self.overlap[i]);
            self.overlap[i] = sanitize_f32(scratch.fft_re[frames + i] * inv_n);
            if !output.is_null() {
                // SAFETY: caller's output buffer holds `frames` floats at `ch_offset`;
                // input was already read into scratch, so in-place (`input == output`) is safe.
                unsafe { output.add(ch_offset + i).write_unaligned(y * gain) };
            }
        }
    }
}

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    kind: u32,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    plan: &'static FftPlan,
    convolvers: Vec<ChannelConvolver>,
    scratch: Scratch,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400 | 0x800)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels, ir_floats, ir) = (
        desc.kind,
        desc.options,
        desc.frames,
        desc.channels,
        desc.ir_floats,
        desc.ir,
    );
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        "audio DSP stream activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }

    let frames_usize = frames as usize;
    let channels_usize = channels as usize;
    let plan = fft_plan(frames_usize * 2);
    let mut scratch = Scratch::new(frames_usize);

    let convolvers = if kind == CONVOLUTION {
        let clamped_floats = (ir_floats as usize).min(MAX_IR_FLOATS);
        let per_channel = clamped_floats / channels_usize;
        (0..channels_usize)
            .map(|ch| {
                ChannelConvolver::from_ir(
                    frames_usize,
                    ir,
                    ch * per_channel,
                    per_channel,
                    plan,
                    &mut scratch,
                )
            })
            .collect()
    } else {
        Vec::new()
    };

    let new = Box::new(Stream {
        dsp,
        kind,
        frames,
        channels,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        plan,
        convolvers,
        scratch,
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Processes one block synchronously via partitioned FFT overlap-add convolution
/// (or zeroes output for unsupported non-convolution transform kinds).
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    let frames = stream.frames as usize;
    let channels = stream.channels as usize;

    if stream.kind == CONVOLUTION {
        for ch in 0..channels {
            stream.convolvers[ch].process_block(
                command.input,
                command.output,
                ch * frames,
                command.gains[ch],
                stream.plan,
                &mut stream.scratch,
            );
        }
    } else if !command.output.is_null() {
        // SAFETY: the title's output buffer holds one block of the stream.
        unsafe { std::ptr::write_bytes(command.output, 0, frames * channels) };
    }

    let status = &mut *stream.status;
    let next = status.submitted.wrapping_add(1);
    // SAFETY: the status block is read by title code on other threads.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, S_OK);
        std::ptr::write_volatile(&mut status.completed, next);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn connect_dsp(max_streams: u32, max_channels: u32) -> (Vec<u8>, *mut Dsp) {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                30,
                max_streams,
                max_channels,
                &mut dsp
            ),
            S_OK
        );
        (base, dsp)
    }

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let (_base, dsp) = connect_dsp(0x80, 1);
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe { ((*status).completed, (*status).result) };
        assert_eq!((completed, result), (ticket, S_OK));
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn unit_impulse_reproduces_input_across_all_block_sizes() {
        let (_base, dsp) = connect_dsp(0x80, 1);
        for frames in [0x200u32, 0x400, 0x800] {
            let b = frames as usize;
            let mut ir = vec![0.0f32; b];
            ir[0] = 1.0;
            let desc = StreamDesc {
                kind: CONVOLUTION,
                options: 0,
                frames,
                channels: 1,
                ir_floats: ir.len() as u32,
                ir: ir.as_ptr(),
            };
            let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);

            let mut output = vec![0.0f32; b];
            for block in 0..4usize {
                let input: Vec<f32> = (0..b)
                    .map(|i| {
                        let t = (block * b + i) as f32;
                        (t * 0.031).sin() * 0.6 + (t * 0.173).cos() * 0.35
                    })
                    .collect();
                let cmd = Command {
                    gains: [1.0, 0.0],
                    input: input.as_ptr(),
                    output: output.as_mut_ptr(),
                    reserved: 0,
                };
                let mut ticket = 0;
                assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
                assert_eq!(ticket, block as u32 + 1);
                let max_err = input
                    .iter()
                    .zip(&output)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "frames={frames} block={block} max_err={max_err}"
                );
            }
            assert_eq!(XDspDeactivate(stream), S_OK);
        }
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn delayed_impulse_spans_multiple_partitions_accurately() {
        let (_base, dsp) = connect_dsp(0x80, 1);
        let frames = 0x200usize;
        let delay = frames * 2 + 137; // spans 3 partitions across block boundaries
        let mut ir = vec![0.0f32; delay + 1];
        ir[delay] = 1.0;

        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: frames as u32,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);

        let total_blocks = 6;
        let full_in: Vec<f32> = (0..frames * total_blocks)
            .map(|i| {
                if i < frames * 2 {
                    (i as f32 * 0.07).sin() * 0.75 + (i as f32 * 0.019).cos() * 0.25
                } else {
                    0.0
                }
            })
            .collect();
        let mut full_out = Vec::with_capacity(full_in.len());
        let mut block_out = vec![0.0f32; frames];

        for blk in 0..total_blocks {
            let cmd = Command {
                gains: [1.0, 0.0],
                input: full_in[blk * frames..].as_ptr(),
                output: block_out.as_mut_ptr(),
                reserved: 0,
            };
            assert_eq!(XDspSubmitCommand(stream, &cmd, std::ptr::null_mut()), S_OK);
            full_out.extend_from_slice(&block_out);
        }

        let mut max_err = 0.0f32;
        for (i, &got) in full_out.iter().enumerate() {
            let expected = if i >= delay { full_in[i - delay] } else { 0.0 };
            max_err = max_err.max((got - expected).abs());
        }
        assert!(max_err < 1e-4, "delayed impulse max_err={max_err}");

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn gain_scaling_and_multi_partition_decay_match_direct_convolution() {
        let (_base, dsp) = connect_dsp(0x80, 1);
        let frames = 0x200usize;
        // 3.5-partition exponentially decaying reverb tail.
        let ir_len = frames * 3 + 256;
        let ir: Vec<f32> = (0..ir_len)
            .map(|i| (-3.5 * i as f32 / ir_len as f32).exp() * ((i as f32 * 0.23).cos()))
            .collect();

        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: frames as u32,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);

        // Energy conservation check: feed a single unit impulse at t=0 with gain 0.5.
        let gain = 0.5f32;
        let mut out_energy = 0.0f64;
        let mut block_in = vec![0.0f32; frames];
        let mut block_out = vec![0.0f32; frames];
        for blk in 0..5usize {
            block_in.fill(0.0);
            if blk == 0 {
                block_in[0] = 1.0;
            }
            let cmd = Command {
                gains: [gain, 0.0],
                input: block_in.as_ptr(),
                output: block_out.as_mut_ptr(),
                reserved: 0,
            };
            assert_eq!(XDspSubmitCommand(stream, &cmd, std::ptr::null_mut()), S_OK);
            for (i, &y) in block_out.iter().enumerate() {
                let global = blk * frames + i;
                let expected = ir.get(global).copied().unwrap_or(0.0) * gain;
                assert!(
                    (y - expected).abs() < 1e-4,
                    "sample {global}: got {y}, expected {expected}"
                );
                out_energy += f64::from(y) * f64::from(y);
            }
        }
        let expected_energy: f64 = ir
            .iter()
            .map(|&h| {
                let v = f64::from(h * gain);
                v * v
            })
            .sum();
        assert!(
            (out_energy - expected_energy).abs() < 1e-3,
            "energy mismatch: got {out_energy}, expected {expected_energy}"
        );

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn stereo_channels_are_independent() {
        let (_base, dsp) = connect_dsp(0x80, 2);
        let frames = 0x200usize;
        let per_ch = frames * 2;
        let mut ir = vec![0.0f32; per_ch * 2];
        // Left channel: delay 17 samples; Right channel: delay frames + 41 samples.
        ir[17] = 1.0;
        ir[per_ch + frames + 41] = 1.0;

        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: frames as u32,
            channels: 2,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);

        let mut in_l = Vec::new();
        let mut in_r = Vec::new();
        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        let mut buf_in = vec![0.0f32; frames * 2];
        let mut buf_out = vec![0.0f32; frames * 2];

        for blk in 0..4usize {
            for i in 0..frames {
                let t = (blk * frames + i) as f32;
                let l = (t * 0.05).sin() * 0.8;
                let r = (t * 0.19).cos() * 0.6;
                buf_in[i] = l;
                buf_in[frames + i] = r;
                in_l.push(l);
                in_r.push(r);
            }
            let cmd = Command {
                gains: [0.75, 0.25],
                input: buf_in.as_ptr(),
                output: buf_out.as_mut_ptr(),
                reserved: 0,
            };
            assert_eq!(XDspSubmitCommand(stream, &cmd, std::ptr::null_mut()), S_OK);
            out_l.extend_from_slice(&buf_out[..frames]);
            out_r.extend_from_slice(&buf_out[frames..]);
        }

        for i in 0..out_l.len() {
            let exp_l = if i >= 17 { in_l[i - 17] * 0.75 } else { 0.0 };
            let exp_r = if i >= frames + 41 {
                in_r[i - (frames + 41)] * 0.25
            } else {
                0.0
            };
            assert!((out_l[i] - exp_l).abs() < 1e-4, "L[{i}]: {} vs {exp_l}", out_l[i]);
            assert!((out_r[i] - exp_r).abs() < 1e-4, "R[{i}]: {} vs {exp_r}", out_r[i]);
        }

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn handles_null_zero_nan_inplace_and_128_concurrent_streams() {
        let (_base, dsp) = connect_dsp(128, 1);
        let frames = 0x200usize;

        // 1. Null IR and zero-length IR produce clean silence.
        let desc_null = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: frames as u32,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
        };
        let (mut status, mut s_null) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc_null, &mut status, &mut s_null), S_OK);
        let mut out = vec![42.0f32; frames];
        let cmd_null = Command {
            gains: [1.0, 1.0],
            input: std::ptr::null(),
            output: out.as_mut_ptr(),
            reserved: 0,
        };
        assert_eq!(XDspSubmitCommand(s_null, &cmd_null, std::ptr::null_mut()), S_OK);
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(XDspDeactivate(s_null), S_OK);

        // 2. NaN/Inf in IR, input, and gain are sanitized; in-place & null-input tail work.
        let mut dirty_ir = vec![0.0f32; frames * 2];
        dirty_ir[0] = 1.0;
        dirty_ir[5] = f32::NAN;
        dirty_ir[10] = f32::INFINITY;
        dirty_ir[frames + 3] = 0.5;
        let desc_dirty = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: frames as u32,
            channels: 1,
            ir_floats: dirty_ir.len() as u32,
            ir: dirty_ir.as_ptr(),
        };
        let mut s_dirty = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc_dirty, &mut status, &mut s_dirty), S_OK);

        let mut buf = vec![0.0f32; frames];
        buf[0] = 1.0;
        buf[1] = f32::NAN;
        buf[2] = f32::NEG_INFINITY;
        // In-place (input == output) with valid gain.
        let cmd_inplace = Command {
            gains: [1.0, 0.0],
            input: buf.as_ptr(),
            output: buf.as_mut_ptr(),
            reserved: 0,
        };
        assert_eq!(
            XDspSubmitCommand(s_dirty, &cmd_inplace, std::ptr::null_mut()),
            S_OK
        );
        assert!(buf.iter().all(|v| v.is_finite()));
        assert!((buf[0] - 1.0).abs() < 1e-4);

        // Next block with null input still emits the delayed tail at index 3.
        let cmd_tail = Command {
            gains: [1.0, 0.0],
            input: std::ptr::null(),
            output: buf.as_mut_ptr(),
            reserved: 0,
        };
        assert_eq!(
            XDspSubmitCommand(s_dirty, &cmd_tail, std::ptr::null_mut()),
            S_OK
        );
        assert!(buf.iter().all(|v| v.is_finite()));
        assert!((buf[3] - 0.5).abs() < 1e-4);

        // NaN gain produces finite zeros, and null output does not crash.
        let cmd_nan_gain = Command {
            gains: [f32::NAN, 0.0],
            input: buf.as_ptr(),
            output: buf.as_mut_ptr(),
            reserved: 0,
        };
        assert_eq!(
            XDspSubmitCommand(s_dirty, &cmd_nan_gain, std::ptr::null_mut()),
            S_OK
        );
        assert!(buf.iter().all(|&v| v == 0.0));
        let cmd_null_out = Command {
            gains: [1.0, 0.0],
            input: buf.as_ptr(),
            output: std::ptr::null_mut(),
            reserved: 0,
        };
        assert_eq!(
            XDspSubmitCommand(s_dirty, &cmd_null_out, std::ptr::null_mut()),
            S_OK
        );
        assert_eq!(XDspDeactivate(s_dirty), S_OK);

        // 3. Activate all 128 concurrent streams, enforce limit on 129th, process one block each.
        let mut ir = vec![0.0f32; frames];
        ir[0] = 1.0;
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: frames as u32,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let mut streams = Vec::with_capacity(128);
        for _ in 0..128 {
            let mut s = std::ptr::null_mut();
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut s), S_OK);
            streams.push(s);
        }
        let mut extra = std::ptr::null_mut();
        assert_eq!(
            XDspActivate(dsp, &desc, &mut status, &mut extra),
            E_OUTOFMEMORY
        );
        let input = vec![0.25f32; frames];
        for &s in &streams {
            let cmd = Command {
                gains: [1.0, 0.0],
                input: input.as_ptr(),
                output: out.as_mut_ptr(),
                reserved: 0,
            };
            assert_eq!(XDspSubmitCommand(s, &cmd, std::ptr::null_mut()), S_OK);
            assert!((out[0] - 0.25).abs() < 1e-4);
        }
        for s in streams {
            assert_eq!(XDspDeactivate(s), S_OK);
        }
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
