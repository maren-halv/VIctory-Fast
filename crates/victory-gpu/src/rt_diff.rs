//! In-frame per-shader SW-BVH vs. Native DXR dual-dispatch output diff
//! (`VICTORY_NATIVE_RT_DIFF`, compiled only with `--features diagnostics`).
//!
//! On sampled frames (with `VICTORY_BVH_BUILDER=1` + `SUPPRESS_BUILDER=0` so
//! both the console SW-BVH and host DXR AS are populated for the exact same
//! inputs/RNG seed), backs up every bound UAV, runs the paired SW-BVH PSO,
//! snapshots the UAVs to readback memory, restores the pre-dispatch UAVs, runs
//! the live Native DXR PSO, snapshots the UAVs again, and logs exact per-UAV
//! error metrics (`exact%`, `within_1e-2%`, `mae`, `max_abs`, `nan`, `zero%`,
//! `mean_sw`, `mean_dxr`) once the GPU submission completes.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

const MAX_UAVS_PER_DISPATCH: usize = 8;
const MAX_UAV_BYTES: u64 = 16 << 20;

#[derive(Clone, Copy)]
struct DiffConfig {
    enabled: bool,
    start_frame: u64,
    stride: u64,
    max_per_shader: u32,
}

fn config() -> DiffConfig {
    static CFG: OnceLock<DiffConfig> = OnceLock::new();
    *CFG.get_or_init(|| {
        let Ok(raw) = std::env::var("VICTORY_NATIVE_RT_DIFF") else {
            return DiffConfig {
                enabled: false,
                start_frame: 0,
                stride: 120,
                max_per_shader: 2,
            };
        };
        let s = raw.trim();
        if s.is_empty() || s == "0" {
            return DiffConfig {
                enabled: false,
                start_frame: 0,
                stride: 120,
                max_per_shader: 2,
            };
        }
        if s == "1" {
            return DiffConfig {
                enabled: true,
                start_frame: 6500,
                stride: 120,
                max_per_shader: 2,
            };
        }
        let mut parts = s.split(',').filter_map(|p| p.trim().parse::<u64>().ok());
        let start_frame = parts.next().unwrap_or(6500);
        let stride = parts.next().unwrap_or(120).max(1);
        let max_per_shader = parts.next().unwrap_or(2).clamp(1, 16) as u32;
        DiffConfig {
            enabled: true,
            start_frame,
            stride,
            max_per_shader,
        }
    })
}

pub(crate) fn on() -> bool {
    config().enabled
}

struct SampleState {
    /// `shader_hash -> (samples_taken, last_sampled_frame)`
    seen: HashMap<[u8; 32], (u32, u64)>,
    /// Last frame on which ANY shader was diffed (throttle to 1 shader / 4 frames to prevent TDR).
    last_global_frame: u64,
}

static SAMPLES: Mutex<Option<SampleState>> = Mutex::new(None);

/// Claims a capture slot for `(frame, shader_hash)` if due according to `VICTORY_NATIVE_RT_DIFF`.
pub(crate) fn try_claim(frame: u64, hash: [u8; 32]) -> bool {
    let cfg = config();
    if !cfg.enabled || frame < cfg.start_frame {
        return false;
    }
    let mut guard = SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
    let st = guard.get_or_insert_with(|| SampleState {
        seen: HashMap::new(),
        last_global_frame: 0,
    });
    if st.last_global_frame != 0 && frame < st.last_global_frame.saturating_add(4) {
        return false;
    }
    let entry = st.seen.entry(hash).or_insert((0, 0));
    if entry.0 >= cfg.max_per_shader {
        return false;
    }
    if entry.0 > 0 && frame.saturating_sub(entry.1) < cfg.stride {
        return false;
    }
    entry.0 += 1;
    entry.1 = frame;
    st.last_global_frame = frame;
    true
}

/// One bound UAV target (texture or buffer slice) to snapshot around dual-dispatch.
pub(crate) enum BoundUav {
    Texture {
        slot_label: String,
        res: ID3D12Resource,
        desc: D3D12_RESOURCE_DESC,
    },
    Buffer {
        slot_label: String,
        res: ID3D12Resource,
        offset: u64,
        bytes: u64,
    },
}

struct PreparedUav {
    slot_label: String,
    uav_res: ID3D12Resource,
    backup: ID3D12Resource,
    sw_rb: ID3D12Resource,
    dxr_rb: ID3D12Resource,
    kind: PreparedKind,
}

enum PreparedKind {
    Texture {
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        num_rows: u32,
        row_bytes: u64,
        total_bytes: u64,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    },
    Buffer {
        offset: u64,
        bytes: u64,
    },
}

struct PendingJob {
    ready_sub: u64,
    frame: u64,
    shader_hash: String,
    pipeline_name: String,
    dispatch_kind: &'static str,
    uavs: Vec<PreparedUav>,
}

// SAFETY: COM pointers inside `PendingJob` are thread-safe D3D12 resources only
// mapped after GPU fence completion (`submissions().1 >= ready_sub`).
unsafe impl Send for PendingJob {}

static PENDING: Mutex<VecDeque<PendingJob>> = Mutex::new(VecDeque::new());

fn make_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT(0),
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 buffer creation.
    unsafe {
        device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
            .ok()?;
    }
    res
}

fn make_tex_backup(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut d = *desc;
    d.Flags = D3D12_RESOURCE_FLAG_NONE;
    d.Alignment = 0;
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 default-heap texture copy target.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &d,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut res,
            )
            .ok()?;
    }
    res
}

fn trans_barrier(
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

fn copy_uav_to_rb(list: &ID3D12GraphicsCommandList, u: &PreparedUav, rb: &ID3D12Resource) {
    // SAFETY: valid resources in COPY_SOURCE / COPY_DEST states.
    unsafe {
        match &u.kind {
            PreparedKind::Texture { footprint, .. } => {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(rb),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&u.uav_res),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            PreparedKind::Buffer { offset, bytes } => {
                list.CopyBufferRegion(rb, 0, &u.uav_res, *offset, *bytes);
            }
        }
    }
}

/// Allocates backup/readback storage and runs the exact in-frame dual-dispatch
/// sequence: backup UAVs -> `run_sw` -> snapshot `sw_rb` -> restore UAVs ->
/// `run_dxr` -> snapshot `dxr_rb`. Returns `true` when dual-dispatch ran (so
/// the caller must NOT issue a duplicate DXR dispatch).
pub(crate) fn record_dual_dispatch(
    list: &ID3D12GraphicsCommandList,
    frame: u64,
    shader_hash: String,
    pipeline_name: String,
    dispatch_kind: &'static str,
    bound_uavs: Vec<BoundUav>,
    mut run_pass: impl FnMut(&ID3D12GraphicsCommandList, bool) -> bool,
) -> bool {
    let Some(host) = crate::host::host() else {
        return false;
    };
    let device = &host.device;
    let mut prepared = Vec::new();
    for u in bound_uavs.into_iter().take(MAX_UAVS_PER_DISPATCH) {
        match u {
            BoundUav::Texture { slot_label, res, desc } => {
                if desc.SampleDesc.Count > 1
                    || desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                    || desc.Width == 0
                    || desc.Height == 0
                {
                    continue;
                }
                let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let mut num_rows = 0u32;
                let mut row_bytes = 0u64;
                let mut total_bytes = 0u64;
                // SAFETY: valid texture desc on live device.
                unsafe {
                    device.GetCopyableFootprints(
                        &desc,
                        0,
                        1,
                        0,
                        Some(&mut fp),
                        Some(&mut num_rows),
                        Some(&mut row_bytes),
                        Some(&mut total_bytes),
                    );
                }
                if total_bytes == 0 || total_bytes > MAX_UAV_BYTES {
                    continue;
                }
                let Some(backup) = make_tex_backup(device, &desc) else { continue };
                let Some(sw_rb) = make_buffer(device, D3D12_HEAP_TYPE_READBACK, total_bytes, D3D12_RESOURCE_STATE_COPY_DEST) else { continue };
                let Some(dxr_rb) = make_buffer(device, D3D12_HEAP_TYPE_READBACK, total_bytes, D3D12_RESOURCE_STATE_COPY_DEST) else { continue };
                prepared.push(PreparedUav {
                    slot_label,
                    uav_res: res,
                    backup,
                    sw_rb,
                    dxr_rb,
                    kind: PreparedKind::Texture {
                        footprint: fp,
                        num_rows,
                        row_bytes,
                        total_bytes,
                        width: desc.Width as u32,
                        height: desc.Height,
                        format: desc.Format,
                    },
                });
            }
            BoundUav::Buffer { slot_label, res, offset, bytes } => {
                let bytes = bytes.min(MAX_UAV_BYTES);
                if bytes == 0 {
                    continue;
                }
                let Some(backup) = make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COPY_DEST) else { continue };
                let Some(sw_rb) = make_buffer(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST) else { continue };
                let Some(dxr_rb) = make_buffer(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST) else { continue };
                prepared.push(PreparedUav {
                    slot_label,
                    uav_res: res,
                    backup,
                    sw_rb,
                    dxr_rb,
                    kind: PreparedKind::Buffer { offset, bytes },
                });
            }
        }
    }
    if prepared.is_empty() {
        return false;
    }
    tracing::info!(
        "RT_DIFF_ARM frame={frame} shader={shader_hash} ({pipeline_name}) kind={dispatch_kind} uavs={}",
        prepared.len()
    );

    // Helper: emit unique texture transitions (buffers stay in COMMON + UAV barrier).
    let push_tex_trans = |b: &mut Vec<D3D12_RESOURCE_BARRIER>,
                          prepared: &[PreparedUav],
                          before: D3D12_RESOURCE_STATES,
                          after: D3D12_RESOURCE_STATES| {
        use windows::core::Interface;
        let mut seen: Vec<usize> = Vec::with_capacity(prepared.len());
        for u in prepared {
            if matches!(u.kind, PreparedKind::Texture { .. }) {
                let ptr = u.uav_res.as_raw() as usize;
                if !seen.contains(&ptr) {
                    seen.push(ptr);
                    b.push(trans_barrier(&u.uav_res, before, after));
                }
            }
        }
    };

    // 1. Barrier + snapshot pre-dispatch UAV contents -> backup
    // SAFETY: open command list; texture UAVs are UNORDERED_ACCESS, buffers use UAV barrier.
    unsafe {
        let mut b: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(prepared.len() + 1);
        b.push(uav_barrier());
        push_tex_trans(&mut b, &prepared, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list.ResourceBarrier(&b);
        for u in &prepared {
            match &u.kind {
                PreparedKind::Texture { .. } => list.CopyResource(&u.backup, &u.uav_res),
                PreparedKind::Buffer { offset, bytes } => list.CopyBufferRegion(&u.backup, 0, &u.uav_res, *offset, *bytes),
            }
        }
        b.clear();
        push_tex_trans(&mut b, &prepared, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for u in &prepared {
            b.push(trans_barrier(&u.backup, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE));
        }
        list.ResourceBarrier(&b);
    }

    // 2. Run SW-BVH PSO
    let sw_ran = run_pass(list, false);
    if !sw_ran {
        // Keep `prepared` alive until GPU finishes the backup copies already recorded above.
        let ready_sub = crate::host::submissions()
            .0
            .saturating_add(crate::queue::queued())
            .saturating_add(4);
        let mut q = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(PendingJob {
            ready_sub,
            frame,
            shader_hash,
            pipeline_name,
            dispatch_kind: "sw_bind_failed",
            uavs: prepared,
        });
        return false;
    }

    // 3. Snapshot SW-BVH output -> sw_rb, then restore backup -> UAV
    // SAFETY: open command list; matching state transitions.
    unsafe {
        let mut b: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(prepared.len() + 1);
        b.push(uav_barrier());
        push_tex_trans(&mut b, &prepared, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list.ResourceBarrier(&b);
        for u in &prepared {
            copy_uav_to_rb(list, u, &u.sw_rb);
        }
        b.clear();
        push_tex_trans(&mut b, &prepared, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        if !b.is_empty() {
            list.ResourceBarrier(&b);
        }
        for u in &prepared {
            match &u.kind {
                PreparedKind::Texture { .. } => list.CopyResource(&u.uav_res, &u.backup),
                PreparedKind::Buffer { offset, bytes } => list.CopyBufferRegion(&u.uav_res, *offset, &u.backup, 0, *bytes),
            }
        }
        b.clear();
        push_tex_trans(&mut b, &prepared, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        b.push(uav_barrier());
        list.ResourceBarrier(&b);
    }

    // 4. Run live Native DXR PSO
    let _ = run_pass(list, true);

    // 5. Snapshot Native DXR output -> dxr_rb, restore UNORDERED_ACCESS
    // SAFETY: open command list; matching state transitions.
    unsafe {
        let mut b: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(prepared.len() + 1);
        b.push(uav_barrier());
        push_tex_trans(&mut b, &prepared, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list.ResourceBarrier(&b);
        for u in &prepared {
            copy_uav_to_rb(list, u, &u.dxr_rb);
        }
        b.clear();
        push_tex_trans(&mut b, &prepared, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if !b.is_empty() {
            list.ResourceBarrier(&b);
        }
    }

    let ready_sub = crate::host::submissions()
        .0
        .saturating_add(crate::queue::queued())
        .saturating_add(4);
    let mut q = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    q.push_back(PendingJob {
        ready_sub,
        frame,
        shader_hash,
        pipeline_name,
        dispatch_kind,
        uavs: prepared,
    });
    true
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x3FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn r11g11b10_to_rgb(v: u32) -> [f32; 3] {
    let decode = |bits: u32, mbits: u32| -> f32 {
        let exp = (bits >> mbits) & 0x1F;
        let mant = bits & ((1 << mbits) - 1);
        if exp == 0 {
            if mant == 0 { 0.0 } else { (mant as f32) * 2f32.powi(-(14 + mbits as i32)) }
        } else if exp == 31 {
            if mant == 0 { f32::INFINITY } else { f32::NAN }
        } else {
            (1.0 + (mant as f32) / ((1 << mbits) as f32)) * 2f32.powi(exp as i32 - 15)
        }
    };
    [
        decode(v & 0x7FF, 6),
        decode((v >> 11) & 0x7FF, 6),
        decode((v >> 22) & 0x3FF, 5),
    ]
}

struct DiffStats {
    n: u64,
    exact: u64,
    within_eps: u64,
    sum_abs: f64,
    max_abs: f64,
    nan_sw: u64,
    nan_dxr: u64,
    zero_sw: u64,
    zero_dxr: u64,
    sum_sw: f64,
    sum_dxr: f64,
}

impl DiffStats {
    fn new() -> Self {
        Self {
            n: 0,
            exact: 0,
            within_eps: 0,
            sum_abs: 0.0,
            max_abs: 0.0,
            nan_sw: 0,
            nan_dxr: 0,
            zero_sw: 0,
            zero_dxr: 0,
            sum_sw: 0.0,
            sum_dxr: 0.0,
        }
    }

    #[inline]
    fn push_f32(&mut self, sw: f32, dxr: f32) {
        self.n += 1;
        let sw_bad = !sw.is_finite();
        let dx_bad = !dxr.is_finite();
        if sw_bad { self.nan_sw += 1; }
        if dx_bad { self.nan_dxr += 1; }
        if sw == 0.0 { self.zero_sw += 1; }
        if dxr == 0.0 { self.zero_dxr += 1; }
        if !sw_bad && !dx_bad {
            let sw64 = f64::from(sw);
            let dx64 = f64::from(dxr);
            self.sum_sw += sw64;
            self.sum_dxr += dx64;
            let d = (sw64 - dx64).abs();
            if d == 0.0 { self.exact += 1; }
            if d <= 1e-2 || d <= 0.02 * sw64.abs().max(dx64.abs()) {
                self.within_eps += 1;
            }
            self.sum_abs += d;
            if d > self.max_abs { self.max_abs = d; }
        }
    }

    #[inline]
    fn push_u32(&mut self, sw: u32, dxr: u32) {
        self.n += 1;
        if sw == 0 { self.zero_sw += 1; }
        if dxr == 0 { self.zero_dxr += 1; }
        if sw == dxr {
            self.exact += 1;
            self.within_eps += 1;
        }
        let d = (sw as f64 - dxr as f64).abs();
        self.sum_abs += d;
        if d > self.max_abs { self.max_abs = d; }
        self.sum_sw += sw as f64;
        self.sum_dxr += dxr as f64;
    }
}

fn compare_slices(sw: &[u8], dxr: &[u8], kind: &PreparedKind) -> DiffStats {
    let mut st = DiffStats::new();
    match kind {
        PreparedKind::Texture { footprint, num_rows, row_bytes, format, .. } => {
            let pitch = footprint.Footprint.RowPitch as usize;
            let rb = (*row_bytes as usize).min(pitch);
            let fmt = format.0;
            for row in 0..(*num_rows as usize) {
                let off = row * pitch;
                if off + rb > sw.len() || off + rb > dxr.len() {
                    break;
                }
                let srow = &sw[off..off + rb];
                let drow = &dxr[off..off + rb];
                match fmt {
                    // R16G16B16A16_FLOAT (10), R16G16_FLOAT (34), R16_FLOAT (54)
                    10 | 34 | 54 => {
                        for (a, b) in srow.chunks_exact(2).zip(drow.chunks_exact(2)) {
                            st.push_f32(
                                f16_to_f32(u16::from_le_bytes([a[0], a[1]])),
                                f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
                            );
                        }
                    }
                    // R11G11B10_FLOAT (26)
                    26 => {
                        for (a, b) in srow.chunks_exact(4).zip(drow.chunks_exact(4)) {
                            let sa = r11g11b10_to_rgb(u32::from_le_bytes(a.try_into().unwrap()));
                            let db = r11g11b10_to_rgb(u32::from_le_bytes(b.try_into().unwrap()));
                            for c in 0..3 {
                                st.push_f32(sa[c], db[c]);
                            }
                        }
                    }
                    // R32G32B32A32_FLOAT (2), R32G32_FLOAT (16), R32_FLOAT (41)
                    2 | 16 | 41 => {
                        for (a, b) in srow.chunks_exact(4).zip(drow.chunks_exact(4)) {
                            st.push_f32(
                                f32::from_le_bytes(a.try_into().unwrap()),
                                f32::from_le_bytes(b.try_into().unwrap()),
                            );
                        }
                    }
                    // R8G8B8A8_UNORM/TYPELESS (27, 28, 29), R8_UNORM (61)
                    27 | 28 | 29 | 61 => {
                        for (&a, &b) in srow.iter().zip(drow.iter()) {
                            st.push_f32(f32::from(a) / 255.0, f32::from(b) / 255.0);
                        }
                    }
                    // R16_UINT / R16_TYPELESS / R16_UNORM (53, 56, 57)
                    53 | 56 | 57 => {
                        for (a, b) in srow.chunks_exact(2).zip(drow.chunks_exact(2)) {
                            st.push_u32(
                                u32::from(u16::from_le_bytes([a[0], a[1]])),
                                u32::from(u16::from_le_bytes([b[0], b[1]])),
                            );
                        }
                    }
                    // R32_UINT / R32_TYPELESS / other 4B formats
                    _ => {
                        for (a, b) in srow.chunks_exact(4).zip(drow.chunks_exact(4)) {
                            st.push_u32(
                                u32::from_le_bytes(a.try_into().unwrap()),
                                u32::from_le_bytes(b.try_into().unwrap()),
                            );
                        }
                    }
                }
            }
        }
        PreparedKind::Buffer { bytes, .. } => {
            let n = (*bytes as usize).min(sw.len()).min(dxr.len());
            for (a, b) in sw[..n].chunks_exact(4).zip(dxr[..n].chunks_exact(4)) {
                st.push_u32(
                    u32::from_le_bytes(a.try_into().unwrap()),
                    u32::from_le_bytes(b.try_into().unwrap()),
                );
            }
        }
    }
    st
}

/// Drains completed GPU readbacks and logs per-shader / per-UAV SW-BVH vs. DXR diff stats.
pub(crate) fn drain_completed() {
    if !on() {
        return;
    }
    let finished = crate::host::submissions().1;
    let mut ready = Vec::new();
    {
        let mut q = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|j| j.ready_sub <= finished) {
            if let Some(j) = q.pop_front() {
                ready.push(j);
            }
        }
    }
    for job in ready {
        for u in &job.uavs {
            let total = match &u.kind {
                PreparedKind::Texture { total_bytes, .. } => *total_bytes as usize,
                PreparedKind::Buffer { bytes, .. } => *bytes as usize,
            };
            let range = D3D12_RANGE { Begin: 0, End: total };
            let empty = D3D12_RANGE { Begin: 0, End: 0 };
            let (mut sw_ptr, mut dx_ptr) = (std::ptr::null_mut(), std::ptr::null_mut());
            // SAFETY: GPU submission completed (`ready_sub <= finished`); readback heap buffers.
            let ok_sw = unsafe { u.sw_rb.Map(0, Some(&range), Some(&mut sw_ptr)) }.is_ok() && !sw_ptr.is_null();
            let ok_dx = unsafe { u.dxr_rb.Map(0, Some(&range), Some(&mut dx_ptr)) }.is_ok() && !dx_ptr.is_null();
            if ok_sw && ok_dx {
                // SAFETY: mapped ranges of `total` bytes.
                let sw_slice = unsafe { std::slice::from_raw_parts(sw_ptr.cast::<u8>(), total) };
                let dx_slice = unsafe { std::slice::from_raw_parts(dx_ptr.cast::<u8>(), total) };
                let st = compare_slices(sw_slice, dx_slice, &u.kind);
                let n = st.n.max(1) as f64;
                let desc_str = match &u.kind {
                    PreparedKind::Texture { width, height, format, .. } => {
                        format!("tex {width}x{height} fmt={}", format.0)
                    }
                    PreparedKind::Buffer { bytes, .. } => format!("buf {}B", bytes),
                };
                tracing::info!(
                    "RT_DIFF frame={} shader={} ({}) kind={} uav={} [{}]: exact={:.2}% within_eps={:.2}% mae={:.5} max_abs={:.4} mean_sw={:.4} mean_dxr={:.4} zero_sw={:.1}% zero_dxr={:.1}% nan_sw={} nan_dxr={} n={}",
                    job.frame,
                    job.shader_hash,
                    job.pipeline_name,
                    job.dispatch_kind,
                    u.slot_label,
                    desc_str,
                    (st.exact as f64 / n) * 100.0,
                    (st.within_eps as f64 / n) * 100.0,
                    st.sum_abs / n,
                    st.max_abs,
                    st.sum_sw / n,
                    st.sum_dxr / n,
                    (st.zero_sw as f64 / n) * 100.0,
                    (st.zero_dxr as f64 / n) * 100.0,
                    st.nan_sw,
                    st.nan_dxr,
                    st.n,
                );
                if let PreparedKind::Texture { width, height, format, footprint, row_bytes, .. } = &u.kind
                    && format.0 == 57
                    && st.exact < st.n
                    && let Ok(dir) = std::env::var("VICTORY_NATIVE_RT_DIFF_DUMP_DIR")
                    && !dir.is_empty()
                {
                    let (w, h) = (*width as usize, *height as usize);
                    let pitch = footprint.Footprint.RowPitch as usize;
                    let rb = (*row_bytes as usize).min(w * 2);
                    let mut rgb = Vec::with_capacity(w * h * 3);
                    let mut fp_cnt = 0u64;
                    let mut fn_cnt = 0u64;
                    for y in 0..h {
                        let off = y * pitch;
                        if off + rb > sw_slice.len() || off + rb > dx_slice.len() {
                            rgb.extend(std::iter::repeat_n(0u8, w * 3));
                            continue;
                        }
                        for x in 0..w {
                            let sv = u16::from_le_bytes([sw_slice[off + x * 2], sw_slice[off + x * 2 + 1]]);
                            let dv = u16::from_le_bytes([dx_slice[off + x * 2], dx_slice[off + x * 2 + 1]]);
                            let sl = (sv & 0xFF) as u8;
                            let dl = (dv & 0xFF) as u8;
                            if sv == dv {
                                rgb.extend_from_slice(&[sl / 2, sl / 2, sl / 2]);
                            } else if dl < sl {
                                fp_cnt += 1;
                                rgb.extend_from_slice(&[255, 32, 32]); // RED = DXR falsely shadowed!
                            } else {
                                fn_cnt += 1;
                                rgb.extend_from_slice(&[32, 96, 255]); // BLUE = DXR falsely lit!
                            }
                        }
                    }
                    let path = format!("{dir}\\rt_diff_{}_{}_f{}.ppm", job.shader_hash, u.slot_label, job.frame);
                    let hdr = format!("P6\n{w} {h}\n255\n");
                    let mut out = Vec::with_capacity(hdr.len() + rgb.len());
                    out.extend_from_slice(hdr.as_bytes());
                    out.extend_from_slice(&rgb);
                    let _ = std::fs::write(&path, out);
                    tracing::info!("RT_DIFF_DUMP path={path} false_shadow_px={fp_cnt} false_lit_px={fn_cnt}");
                }
            }
            if ok_sw {
                // SAFETY: matching Map.
                unsafe { u.sw_rb.Unmap(0, Some(&empty)) };
            }
            if ok_dx {
                // SAFETY: matching Map.
                unsafe { u.dxr_rb.Unmap(0, Some(&empty)) };
            }
        }
        crate::host::retire_com_async(job.uavs);
    }
}
