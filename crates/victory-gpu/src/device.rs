//! The device titles get from device creation, laid out as their inlined
//! code expects: the object header, then device fields. Its table starts
//! like the PC device interface (IUnknown, the object methods, then the
//! device methods in PC order); console additions follow. Methods we have
//! not written log their table offset and fail, so a run shows what to
//! write next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::object::{
    self, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, HRESULT, Iid, Object, S_FALSE, S_OK, Table, This,
    guid, guid_text,
};
use crate::{
    descriptor, dxgi, fence, frame, list, pipeline, query, queue, resource, root, signature,
};

/// What D3D returns when none of the requested feature levels is supported.
const UNSUPPORTED: HRESULT = 0x887A_0004_u32 as i32;

/// The device interface id (the same as on PC). Titles also import it as
/// data.
pub static IID: Iid = guid(
    0x189819f1,
    0x1db6,
    0x4b57,
    [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
);

/// The levels the device answers to, as on PC: `ID3D12Device1` to
/// `ID3D12Device8`, and `ID3D12Device11`, which the title creates
/// its device as; then `ID3D12Device9` and `ID3D12Device10`, last so that the
/// others keep their places. Each level's table is the one before plus its
/// methods.
const LEVEL_IIDS: [Iid; 11] = [
    guid(
        0x77acce80,
        0x638e,
        0x4e65,
        [0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e],
    ),
    guid(
        0x30baa41e,
        0xb15b,
        0x475c,
        [0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43, 0x28],
    ),
    guid(
        0x81dadc15,
        0x2bad,
        0x4392,
        [0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa, 0x98],
    ),
    guid(
        0xe865df17,
        0xa9ee,
        0x46f9,
        [0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2, 0xe5],
    ),
    guid(
        0x8b4f173b,
        0x2fea,
        0x4b80,
        [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d],
    ),
    guid(
        0xc70b221b,
        0x40e4,
        0x4a17,
        [0x89, 0xaf, 0x02, 0x5a, 0x07, 0x27, 0xa6, 0xdc],
    ),
    guid(
        0x5c014b53,
        0x68a1,
        0x4b9b,
        [0x8b, 0xd1, 0xdd, 0x60, 0x46, 0xb9, 0x35, 0x8b],
    ),
    guid(
        0x728f1fa2,
        0xea11,
        0x4a9f,
        [0x9b, 0x52, 0x9b, 0x42, 0xa4, 0x84, 0xd5, 0xc9],
    ),
    guid(
        0x5405c344,
        0xd457,
        0x444e,
        [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39],
    ),
    guid(
        0x4c80e962,
        0xf032,
        0x4f60,
        [0xbc, 0x9e, 0xeb, 0xc2, 0xcf, 0xa1, 0xd8, 0x3c],
    ),
    guid(
        0x517f8718,
        0xaa66,
        0x49f9,
        [0xb0, 0x2b, 0xa7, 0xab, 0x89, 0xc0, 0x60, 0x31],
    ),
];

/// Whether `iid` names the device: its first interface or a newer level.
pub(crate) fn is_device(iid: *const Iid) -> bool {
    object::is(iid, &[IID]) || object::is(iid, &LEVEL_IIDS)
}

/// The interface version these layouts were checked against (2.4). Both
/// Minecraft (March 2022) and the title (April 2026) pass it.
pub const CHECKED_VERSION: u32 = 0x0002_0004;

/// Feature level 12_2, what the console hardware supports.
const HIGHEST_FEATURE_LEVEL: u32 = 0xc200;

#[repr(C)]
pub struct Device {
    object: Object,
    /// GPU address of a null constant buffer; none yet.
    null_constant_buffer: u64,
    /// Byte 0 non-zero: calls the title would otherwise inline come to the
    /// table. The rest is reserved.
    out_of_line: [u32; 16],
}
const _: () = assert!(size_of::<Device>() == 0x58);

/// One device per process, as on the console.
pub(crate) static DEVICE: Device = Device {
    object: Object::new(&FUNCTIONS),
    null_constant_buffer: 0,
    out_of_line: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

pub(crate) fn device() -> This {
    (&raw const DEVICE).cast()
}

/// Device creation: `(adapter, parameters, iid, out)`. The parameters start
/// with the interface version; the rest (ring and scratch sizes, features
/// to leave out) does not matter to us yet.
pub extern "system" fn create(
    _adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if parameters.is_null() || iid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its parameters and an id.
    let (version, iid) = unsafe { (parameters.read(), &*iid) };
    tracing::info!(version = format_args!("{version:#x}"), "D3D12.X device");
    if version != CHECKED_VERSION {
        tracing::warn!(
            version = format_args!("{version:#x}"),
            "device layouts were checked against {CHECKED_VERSION:#x} only"
        );
    }
    if !is_device(iid) {
        tracing::warn!(iid = %guid_text(iid), "device created as an unknown interface");
        return E_NOINTERFACE;
    }
    if out.is_null() {
        return S_FALSE;
    }
    if *iid == LEVEL_IIDS[8] {
        NEWER.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    object::answer(object::DEVICE, iid, Some(device()), out)
}

/// Set when the title creates the device as `ID3D12Device11`. Its lists and
/// queues then have the newer layouts (two more methods each; see
/// `list` and `queue`), although the interface version stays 2.4.
/// shortcut: the creation interface is the only sign of the newer layouts
/// we have (the title, April 2026, versus Minecraft, March 2022);
/// look for a better one if a title breaks the rule.
static NEWER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn newer() -> bool {
    NEWER.load(std::sync::atomic::Ordering::Relaxed)
}

/// The device, or its DXGI side.
extern "system" fn query_interface(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = if is_device(iid) {
        Some(this)
    } else if object::is(iid, &dxgi::DEVICE_IIDS) {
        Some(dxgi::device())
    } else {
        None
    };
    object::answer(object::DEVICE, iid, found, out)
}

/// What `D3D12ConfigureVirtualMemoryX` takes and fills in.
#[repr(C)]
pub struct VirtualMemory {
    flags: u32,
    /// GPU page table size in 4 MiB pages.
    page_table_pages: u32,
    /// Memory kept across title processes for the frame buffer.
    preserved_bytes: u32,
    /// Out: the range graphics addresses fall in.
    lowest: u64,
    highest: u64,
}
const _: () = assert!(size_of::<VirtualMemory>() == 0x20);

/// `d3d12_xs!D3D12ConfigureVirtualMemoryX`, called before any graphics
/// allocation. The inputs size console structures we do not have; the
/// range out is all of user space, since GPU addresses are CPU addresses.
pub extern "system" fn configure_virtual_memory(config: *mut VirtualMemory) -> HRESULT {
    // SAFETY: the title passes its configuration (null is tolerated).
    let Some(config) = (unsafe { config.as_mut() }) else {
        return E_INVALIDARG;
    };
    tracing::info!(
        flags = config.flags,
        page_table_pages = config.page_table_pages,
        preserved_bytes = config.preserved_bytes,
        "graphics virtual memory"
    );
    (config.lowest, config.highest) = user_space();
    S_OK
}

fn user_space() -> (u64, u64) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
        // SAFETY: plain data, filled in by the call.
        let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer.
        unsafe { GetSystemInfo(&mut info) };
        (
            info.lpMinimumApplicationAddress as u64,
            info.lpMaximumApplicationAddress as u64,
        )
    }
    #[cfg(not(windows))]
    (0x1_0000, 0x7fff_fffe_ffff)
}

extern "system" fn node_count(_: This) -> u32 {
    1
}

/// Feature query 2: the highest of the requested feature levels we support.
#[repr(C)]
struct FeatureLevels {
    count: u32,
    requested: *const u32,
    highest: u32,
}

/// Feature query 0, what an RDNA 2 GPU reports. The console's layout has
/// one field more than PC's (index 11).
const OPTIONS: [u32; 16] = [
    1,  // double-precision shader operations
    1,  // output-merger logic operations
    2,  // minimum precision: 16-bit
    3,  // tiled resources tier
    3,  // resource binding tier
    1,  // stencil reference from pixel shaders
    1,  // typed UAV loads of more formats
    1,  // rasterizer-ordered views
    3,  // conservative rasterization tier
    40, // GPU address bits per resource
    0,  // 64 KiB standard swizzle
    0,  // console-only field
    0,  // cross-node sharing tier
    0,  // cross-adapter row-major textures
    1,  // viewport and render target index from any stage
    2,  // resource heap tier
];

/// Expected struct byte size for standard PC-layout `D3D12_FEATURE` queries
/// forwarded to the host device (`OPTIONS1..OPTIONS21`, `SHADER_MODEL`, etc.).
fn forwarded_feature_size(feature: u32) -> Option<usize> {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        return match feature {
            5 => Some(size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>()),
            6 => Some(size_of::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>()),
            7 => Some(size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>()),
            8 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>()),
            10 => Some(size_of::<D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT>()),
            12 => Some(size_of::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>()),
            18 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS2>()),
            19 => Some(size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>()),
            20 => Some(size_of::<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY>()),
            21 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>()),
            22 => Some(size_of::<D3D12_FEATURE_DATA_EXISTING_HEAPS>()),
            23 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS4>()),
            24 => Some(size_of::<D3D12_FEATURE_DATA_SERIALIZATION>()),
            25 => Some(size_of::<D3D12_FEATURE_DATA_CROSS_NODE>()),
            27 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>()),
            28 => Some(size_of::<D3D12_FEATURE_DATA_DISPLAYABLE>()),
            30 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS6>()),
            32 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>()),
            36 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS8>()),
            37 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS9>()),
            39 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS10>()),
            40 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS11>()),
            41 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>()),
            42 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS13>()),
            43 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS14>()),
            44 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS15>()),
            45 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>()),
            46 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS17>()),
            47 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS18>()),
            48 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS19>()),
            49 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS20>()),
            50 => Some(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS21>()),
            _ => None,
        };
    }
    #[cfg(not(windows))]
    match feature {
        5 => Some(8),
        6 => Some(12),
        7 => Some(4),
        8 => Some(24),
        10 => Some(12),
        12 => Some(4),
        18 => Some(8),
        19 => Some(4),
        20 => Some(16),
        21 => Some(20),
        22 => Some(4),
        23 => Some(16),
        24 => Some(8),
        25 => Some(8),
        27 => Some(12),
        28 => Some(8),
        30 => Some(20),
        32 => Some(8),
        36 => Some(4),
        37 => Some(24),
        39 => Some(8),
        40 => Some(4),
        41 => Some(12),
        42 => Some(20),
        43 => Some(8),
        44 => Some(8),
        45 => Some(8),
        46 => Some(8),
        47 => Some(4),
        48 => Some(44),
        49 => Some(4),
        50 => Some(20),
        _ => None,
    }
}

/// Applies Scarlett-compatible safety masking after forwarding a feature query
/// to the host device (or provides conservative defaults when headless).
fn headless_feature_fallback(feature: u32, data: *mut c_void, size: usize) -> HRESULT {
    // SAFETY: caller checked `data` is non-null and `size` equals `forwarded_feature_size`.
    unsafe {
        let req_u32 = if size >= 4 { data.cast::<u32>().read_unaligned() } else { 0 };
        std::ptr::write_bytes(data.cast::<u8>(), 0, size);
        match feature {
            // SHADER_MODEL: clamp requested model to SM 6.6 (0x66).
            7 => {
                data.cast::<u32>()
                    .write_unaligned(if req_u32 == 0 { 0x66 } else { req_u32.min(0x66) });
            }
            // ROOT_SIGNATURE: Version 1.1 (0x2).
            12 => {
                data.cast::<u32>()
                    .write_unaligned(if req_u32 == 0 { 2 } else { req_u32.min(2) });
            }
            // D3D12_OPTIONS1: WaveOps=1, WaveLaneCountMin=32, Max=64, Total=2560, ExpandedCompute=1, Int64=1.
            8 => {
                data.cast::<[u32; 6]>()
                    .write_unaligned([1, 32, 64, 2560, 1, 1]);
            }
            // D3D12_OPTIONS2: DepthBoundsTestSupported=1, ProgrammableSamplePositionsTier=0.
            18 => {
                data.cast::<[u32; 2]>().write_unaligned([1, 0]);
            }
            // D3D12_OPTIONS5: SRVOnlyTiledResourceTier3=1, RenderPassesTier=2, RaytracingTier=11 (1.1).
            27 => {
                data.cast::<[u32; 3]>().write_unaligned([1, 2, 11]);
            }
            // D3D12_OPTIONS7: MeshShaderTier=10 (Tier 1), SamplerFeedbackTier=0.
            32 => {
                data.cast::<[u32; 2]>().write_unaligned([10, 0]);
            }
            _ => {}
        }
    }
    S_OK
}

extern "system" fn check_feature_support(
    _: This,
    feature: u32,
    data: *mut c_void,
    size: u32,
) -> HRESULT {
    const OPTIONS_QUERY: u32 = 0;
    const ARCHITECTURE: u32 = 1;
    const FEATURE_LEVELS: u32 = 2;
    const FORMAT_SUPPORT: u32 = 3;
    const MULTISAMPLE: u32 = 4;
    const ARCHITECTURE1: u32 = 16;
    if data.is_null() {
        return E_INVALIDARG;
    }
    let expected = match feature {
        OPTIONS_QUERY => size_of_val(&OPTIONS),
        ARCHITECTURE => 16,
        FEATURE_LEVELS => size_of::<FeatureLevels>(),
        FORMAT_SUPPORT => 12,
        MULTISAMPLE => 16,
        ARCHITECTURE1 => 20,
        f => match forwarded_feature_size(f) {
            Some(sz) => sz,
            None => {
                tracing::warn!(feature, size, "device feature query not implemented");
                return E_NOTIMPL;
            }
        },
    };
    if size as usize != expected {
        return E_INVALIDARG;
    }
    match feature {
        OPTIONS_QUERY => {
            // SAFETY: checked size and non-null.
            unsafe { data.cast::<[u32; 16]>().write_unaligned(OPTIONS) };
            S_OK
        }
        ARCHITECTURE => {
            // SAFETY: checked size and non-null.
            let a = unsafe { &mut *data.cast::<[u32; 4]>() };
            if a[0] != 0 {
                return E_INVALIDARG; // one node only
            }
            // Not tile-based; unified, cache-coherent memory.
            a[1..].copy_from_slice(&[0, 1, 1]);
            S_OK
        }
        ARCHITECTURE1 => {
            // SAFETY: checked size and non-null.
            let a = unsafe { &mut *data.cast::<[u32; 5]>() };
            if a[0] != 0 {
                return E_INVALIDARG; // one node only
            }
            // Not tile-based; unified, cache-coherent memory; non-isolated MMU.
            a[1..].copy_from_slice(&[0, 1, 1, 0]);
            S_OK
        }
        FEATURE_LEVELS => feature_levels(data),
        FORMAT_SUPPORT => {
            // SAFETY: checked size and non-null.
            let q = unsafe { &mut *data.cast::<[u32; 3]>() };
            #[cfg(windows)]
            if let Some(host) = crate::host::host() {
                use windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_FORMAT_SUPPORT;
                let mut host_q = [crate::resource::pc_format(q[0]), 0, 0];
                // SAFETY: valid 12-byte D3D12_FEATURE_DATA_FORMAT_SUPPORT buffer.
                match unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        host_q.as_mut_ptr().cast(),
                        12,
                    )
                } {
                    Ok(()) => {
                        q[1] = host_q[1];
                        q[2] = host_q[2];
                        return S_OK;
                    }
                    Err(e) => {
                        // Console-specific format rejected by host: fall back cleanly.
                        tracing::debug!(
                            format = q[0],
                            pc_format = host_q[0],
                            error = %e,
                            "host CheckFeatureSupport(FORMAT_SUPPORT) rejected format; using fallback mask"
                        );
                    }
                }
            }
            q[1] = 0x7fff_ffff;
            q[2] = 0xffff;
            S_OK
        }
        MULTISAMPLE => {
            // SAFETY: checked size and non-null.
            let q = unsafe { &mut *data.cast::<[u32; 4]>() };
            #[cfg(windows)]
            if let Some(host) = crate::host::host() {
                use windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS;
                let mut host_q = [crate::resource::pc_format(q[0]), q[1], q[2], 0];
                // SAFETY: valid 16-byte D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS buffer.
                if unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                        host_q.as_mut_ptr().cast(),
                        16,
                    )
                }
                .is_ok()
                {
                    q[3] = host_q[3];
                    return S_OK;
                }
            }
            // Format, sample count, flags in; one quality level out for the
            // counts the hardware has.
            q[3] = u32::from(matches!(q[1], 1 | 2 | 4 | 8));
            S_OK
        }
        f => {
            #[cfg(windows)]
            if let Some(host) = crate::host::host() {
                use windows::Win32::Graphics::Direct3D12::D3D12_FEATURE;
                // SAFETY: `data` is non-null and `size` matches the exact D3D12 feature struct size.
                return match unsafe {
                    host.device
                        .CheckFeatureSupport(D3D12_FEATURE(f as i32), data, size)
                } {
                    Ok(()) => S_OK,
                    Err(e) => e.code().0,
                };
            }
            headless_feature_fallback(f, data, expected)
        }
    }
}

fn feature_levels(data: *mut c_void) -> HRESULT {
    // SAFETY: the caller checked size and non-null.
    let query = unsafe { &mut *data.cast::<FeatureLevels>() };
    if query.requested.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `count` levels.
    let requested = unsafe { std::slice::from_raw_parts(query.requested, query.count as usize) };
    match requested
        .iter()
        .copied()
        .filter(|&l| l <= HIGHEST_FEATURE_LEVEL)
        .max()
    {
        Some(level) => {
            query.highest = level;
            S_OK
        }
        None => UNSUPPORTED,
    }
}

/// Device methods 0x1c8 and 0x218 (`SLOT`): Xbox Scarlett precompiled binary
/// PSO cache hooks (`CreateGraphicsPipelineStateFromBinary` /
/// `CreateComputePipelineStateFromBinary`) taking `(this, description, iid, out)`.
/// Their blobs hold raw RDNA2 register images rather than portable D3D12 state
/// structs; returning `E_NOTIMPL` with `*out = null` cleanly directs the title
/// onto its standard `CreatePipelineState` (`create_stream`) fallback path
/// without spamming warnings or kernel memory probes during load bursts.
extern "system" fn unknown_pipeline<const SLOT: usize>(
    _: This,
    desc: *const u8,
    _iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    use std::sync::atomic::{AtomicU32, Ordering};
    static CALLS: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
    let calls = CALLS[usize::from(SLOT == 0x218)].fetch_add(1, Ordering::Relaxed) + 1;
    if !out.is_null() {
        // SAFETY: the title's out pointer (a local of its own).
        unsafe { *out = std::ptr::null() };
    }
    if desc.is_null() {
        return E_INVALIDARG;
    }
    if calls == 1 {
        tracing::debug!(
            slot = format_args!("{:#x}", SLOT),
            "console precompiled PSO cache hook unsupported; title will fall back to CreatePipelineState"
        );
    }
    E_NOTIMPL
}

/// The host device's state: the console's device is removed when the host's is
/// (VIctory 13185f5: the default answer, E_NOTIMPL, reads as a lost device).
extern "system" fn removed_reason(_: This) -> HRESULT {
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            return e.code().0;
        }
    }
    S_OK
}

/// Device method 0x288 (`GetFrameStatisticsX`): no statistics are kept, so
/// write `*count = 0` and return `S_FALSE` (the console's answer when none
/// exist for the token).
extern "system" fn frame_statistics(
    this: This,
    token: u64,
    kinds: u32,
    count: *mut u32,
    out: *mut u8,
) -> HRESULT {
    let _ = frame::statistics(this, token, kinds, count, out);
    S_FALSE
}

/// Wire layout matching `resource::AllocationInfo` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AllocInfo {
    size: u64,
    alignment: u64,
}
const _: () = assert!(size_of::<AllocInfo>() == size_of::<resource::AllocationInfo>());

/// Wire layout matching `resource::AllocationInfo1` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AllocInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}
const _: () = assert!(size_of::<AllocInfo1>() == size_of::<resource::AllocationInfo1>());

/// Console `D3D12_RESOURCE_DESC1`: 52 bytes of plain `ResourceDesc` fields
/// immediately followed by the 12-byte sampler-feedback mip region (64 bytes
/// total, not 72).
const RESOURCE_DESC_FIELDS: usize = 52;
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct ResourceDesc1Wire {
    fields: [u8; RESOURCE_DESC_FIELDS],
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1Wire>() == 64);
const _: () = assert!(size_of::<resource::ResourceDesc>() == 56);

fn query_single_resource(
    this: This,
    visible: u32,
    fields: &[u8; RESOURCE_DESC_FIELDS],
) -> Option<AllocInfo1> {
    // 72-byte, 8-byte-aligned staging slot so `resource::allocation_info2`
    // reads element 0 safely whether `resource::ResourceDesc1` is 64 or 72 bytes.
    let mut wire = [0u64; 9];
    // SAFETY: `wire` is 72 bytes >= `RESOURCE_DESC_FIELDS`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            fields.as_ptr(),
            wire.as_mut_ptr().cast::<u8>(),
            RESOURCE_DESC_FIELDS,
        );
    }
    let mut total = AllocInfo {
        size: 0,
        alignment: 0,
    };
    let mut each = AllocInfo1 {
        offset: 0,
        alignment: 0,
        size: 0,
    };
    resource::allocation_info2(
        (&raw mut total).cast(),
        this,
        visible,
        1,
        wire.as_ptr().cast(),
        (&raw mut each).cast(),
    );
    (total.size != u64::MAX && each.alignment != 0).then_some(each)
}

fn place_resource_descs(
    this: This,
    visible: u32,
    count: usize,
    mut fields_at: impl FnMut(usize) -> [u8; RESOURCE_DESC_FIELDS],
    each: *mut AllocInfo1,
) -> AllocInfo {
    const KIB_64: u64 = 64 << 10;
    let mut total = AllocInfo {
        size: 0,
        alignment: KIB_64,
    };
    for i in 0..count {
        let fields = fields_at(i);
        let Some(one) = query_single_resource(this, visible, &fields) else {
            if !each.is_null() {
                // SAFETY: caller provides room for `count` entries.
                unsafe {
                    each.add(i).write(AllocInfo1 {
                        offset: u64::MAX,
                        alignment: 0,
                        size: u64::MAX,
                    });
                }
            }
            return AllocInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        let offset = total.size.next_multiple_of(one.alignment);
        if !each.is_null() {
            // SAFETY: caller provides room for `count` entries.
            unsafe {
                each.add(i).write(AllocInfo1 {
                    offset,
                    alignment: one.alignment,
                    size: one.size,
                });
            }
        }
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Device method 0x2f8 (`ID3D12Device4::GetResourceAllocationInfo1`): computes
/// total and per-resource placement for 56-byte `ResourceDesc` arrays.
extern "system" fn allocation_info1(
    out: *mut AllocInfo,
    this: This,
    visible: u32,
    count: u32,
    descs: *const resource::ResourceDesc,
    each: *mut AllocInfo1,
) -> *mut AllocInfo {
    let n = if descs.is_null() { 0 } else { count as usize };
    let total = place_resource_descs(
        this,
        visible,
        n,
        |i| {
            let mut fields = [0u8; RESOURCE_DESC_FIELDS];
            // SAFETY: caller passes `count` 56-byte `ResourceDesc` structs.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    descs.add(i).cast::<u8>(),
                    fields.as_mut_ptr(),
                    RESOURCE_DESC_FIELDS,
                );
            }
            fields
        },
        each,
    );
    if !out.is_null() {
        // SAFETY: caller passes room for the 16-byte return value.
        unsafe { out.write(total) };
    }
    out
}

/// Device method 0x360 (`ID3D12Device8::GetResourceAllocationInfo2`): computes
/// total and per-resource placement for 64-byte `D3D12_RESOURCE_DESC1` arrays.
extern "system" fn allocation_info2(
    out: *mut AllocInfo,
    this: This,
    visible: u32,
    count: u32,
    descs: *const ResourceDesc1Wire,
    each: *mut AllocInfo1,
) -> *mut AllocInfo {
    let n = if descs.is_null() { 0 } else { count as usize };
    let total = place_resource_descs(
        this,
        visible,
        n,
        |i| {
            // SAFETY: caller passes `count` 64-byte `ResourceDesc1Wire` structs.
            unsafe { (*descs.add(i)).fields }
        },
        each,
    );
    if !out.is_null() {
        // SAFETY: caller passes room for the 16-byte return value.
        unsafe { out.write(total) };
    }
    out
}

/// IUnknown 3, object methods 4, device methods 76 (0x18-0x290), then the
/// methods `ID3D12Device1` to `ID3D12Device8` add, in order: 3, 1, 3, 6, 9,
/// 1, 2, 9 (0x298-0x3a0, the console's own among them), then those of
/// `ID3D12Device9` to `ID3D12Device11`, whose console layout is unknown.
/// Every slot exists so that a call to one we have not written logs it.
static FUNCTIONS: Table<160> = {
    let mut f = object::d3d12_object(object::missing_table::<{ object::DEVICE }, 160>());
    f[0] = query_interface as *const (); // 0x00
    f[7] = node_count as *const (); // 0x38
    f[8] = queue::create as *const (); // 0x40
    f[9] = list::create_allocator as *const (); // 0x48
    f[12] = list::create_list as *const (); // 0x60
    f[10] = pipeline::create_graphics as *const (); // 0x50
    f[11] = pipeline::create_compute as *const (); // 0x58
    f[13] = check_feature_support as *const (); // 0x68
    f[14] = descriptor::create_heap as *const (); // 0x70
    f[15] = descriptor::increment_size as *const (); // 0x78
    f[16] = root::create as *const (); // 0x80
    f[17] = descriptor::create_cbv as *const (); // 0x88
    f[18] = descriptor::create_srv as *const (); // 0x90
    f[19] = descriptor::create_uav as *const (); // 0x98
    f[20] = descriptor::create_rtv as *const (); // 0xa0
    f[21] = descriptor::create_dsv as *const (); // 0xa8
    f[22] = descriptor::create_sampler as *const (); // 0xb0
    f[23] = descriptor::copy as *const (); // 0xb8
    f[24] = descriptor::copy_simple as *const (); // 0xc0
    f[25] = resource::allocation_info as *const (); // 0xc8
    f[26] = resource::custom_heap_properties as *const (); // 0xd0
    f[27] = resource::create_committed as *const (); // 0xd8
    f[28] = resource::create_heap as *const (); // 0xe0
    f[29] = resource::create_placed as *const (); // 0xe8
    f[36] = fence::create as *const (); // 0x120
    f[37] = removed_reason as *const (); // 0x128
    f[38] = resource::copyable_footprints as *const (); // 0x130
    f[39] = query::create as *const (); // 0x138
    f[41] = signature::create as *const (); // 0x148
    f[48] = queue::create_x as *const (); // 0x180
    f[57] = unknown_pipeline::<0x1c8> as *const (); // 0x1c8
    f[61] = descriptor::create_sampler_x as *const (); // 0x1e8
    f[62] = pipeline::create_compute_x as *const (); // 0x1f0
    f[67] = unknown_pipeline::<0x218> as *const (); // 0x218
    f[69] = object::ignore as *const (); // 0x228 debug error filter
    f[70] = descriptor::create_placed_srv as *const (); // 0x230
    f[71] = descriptor::create_placed_uav as *const (); // 0x238
    f[73] = list::create_list_x as *const (); // 0x248
    f[74] = resource::register_page_pool as *const (); // 0x250
    f[75] = resource::unregister_page_pool as *const (); // 0x258
    // CreateCommittedResourceX: its description is PC's plus DCC options,
    // which we have no use for (the AMD upscaler's, on Series S).
    f[76] = resource::create_committed as *const (); // 0x260
    f[78] = frame::set_interval as *const (); // 0x270
    f[79] = frame::schedule as *const (); // 0x278
    f[80] = frame::wait as *const (); // 0x280
    f[81] = frame_statistics as *const (); // 0x288
    f[86] = pipeline::create_stream as *const (); // 0x2b0
    f[95] = allocation_info1 as *const (); // 0x2f8
    f[108] = allocation_info2 as *const (); // 0x360
    f[127] = resource::create_committed3 as *const (); // 0x3f8
    f[133] = resource::create_at_address as *const (); // 0x428
    // Unwritten methods that return a value, not an HRESULT: adapter id,
    // driver hint's old value, debug flags, fence location handle, driver id
    // check, view level index, "is debug server live".
    f[43] = object::missing_value::<{ object::DEVICE }, 43> as *const (); // 0x158
    f[49] = object::missing_value::<{ object::DEVICE }, 49> as *const (); // 0x188
    f[53] = object::missing_value::<{ object::DEVICE }, 53> as *const (); // 0x1a8
    f[64] = object::missing_value::<{ object::DEVICE }, 64> as *const (); // 0x200
    f[103] = object::missing_value::<{ object::DEVICE }, 103> as *const (); // 0x338
    f[117] = object::missing_value::<{ object::DEVICE }, 117> as *const (); // 0x3a8
    f[135] = object::missing_value::<{ object::DEVICE }, 135> as *const (); // 0x438
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    fn create_as(iid: &Iid) -> (HRESULT, This) {
        let version = CHECKED_VERSION;
        let mut device = std::ptr::null();
        let hr = create(std::ptr::null(), &version, iid, &mut device);
        (hr, device)
    }

    #[test]
    fn creation_hands_out_the_device() {
        let (hr, device) = create_as(&IID);
        assert_eq!(hr, S_OK);
        assert_eq!(device, super::device());
        // The title tests byte 0x18 before inlining a device call.
        // SAFETY: the device is 0x58 bytes.
        assert_ne!(unsafe { device.cast::<u8>().add(0x18).read() }, 0);
        assert_eq!(create_as(&[0; 16]).0, E_NOINTERFACE);
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(device, 0x38)(device),
            1
        );
        let missing = slot::<extern "system" fn() -> HRESULT>(device, 0xf0);
        assert_eq!(missing(), E_NOTIMPL);
    }

    #[test]
    fn newer_device_levels_are_the_same_device() {
        // ID3D12Device11, as the title asks for it.
        let (hr, device) = create_as(&LEVEL_IIDS[8]);
        assert_eq!((hr, device), (S_OK, super::device()));
        let mut same = std::ptr::null();
        assert_eq!(query_interface(device, &LEVEL_IIDS[4], &mut same), S_OK);
        assert_eq!(same, device);
        // A Device8 method we have not written fails without crashing.
        let missing = slot::<extern "system" fn() -> HRESULT>(device, 0x3a0);
        assert_eq!(missing(), E_NOTIMPL);
    }

    /// A device child, and the DXGI device, hand out the device as any
    /// interface the device itself answers to.
    #[test]
    fn the_device_is_found_at_every_level_through_others() {
        type Get = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let get_device = slot::<Get>(fence, 0x38);
        let dxgi = dxgi::device();
        let query = slot::<Get>(dxgi, 0);
        for iid in std::iter::once(&IID).chain(&LEVEL_IIDS) {
            let mut found = std::ptr::null();
            assert_eq!(get_device(fence, iid, &mut found), S_OK, "{iid:02x?}");
            assert_eq!(found, device());
            let mut found = std::ptr::null();
            assert_eq!(query(dxgi, iid, &mut found), S_OK, "{iid:02x?}");
            assert_eq!(found, device());
        }
        // What the device is not, it is not through them either.
        let mut found = device();
        assert_eq!(get_device(fence, fence_iid, &mut found), E_NOINTERFACE);
        assert!(found.is_null());
        slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence);
    }

    /// The host's: a fence's `GetDevice` for `ID3D12Device5`.
    #[cfg(windows)]
    #[test]
    fn the_hosts_children_hand_out_newer_device_levels() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FENCE_FLAG_NONE, ID3D12Device5, ID3D12Fence,
        };
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        // SAFETY: plain calls on the host device and its fence.
        unsafe {
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut device: Option<ID3D12Device5> = None;
            assert!(fence.GetDevice(&mut device).is_ok());
            assert!(device.is_some());
        }
    }

    #[test]
    fn virtual_memory_configuration_reports_user_space() {
        let mut config = VirtualMemory {
            flags: 0,
            page_table_pages: 7,
            preserved_bytes: 0,
            lowest: 0,
            highest: 0,
        };
        assert_eq!(configure_virtual_memory(&mut config), S_OK);
        assert!(0 < config.lowest && config.lowest < config.highest);
        let heap = Box::new(0u8);
        assert!((config.lowest..=config.highest).contains(&(&raw const *heap as u64)));
        assert_eq!(configure_virtual_memory(std::ptr::null_mut()), E_INVALIDARG);
    }

    #[test]
    fn feature_levels_pick_the_highest_supported() {
        type Check = extern "system" fn(This, u32, *mut c_void, u32) -> HRESULT;
        let device = device();
        let check = slot::<Check>(device, 0x68);
        let query = |levels: &[u32], size| {
            let mut query = FeatureLevels {
                count: levels.len() as u32,
                requested: levels.as_ptr(),
                highest: 0,
            };
            let hr = check(device, 2, (&raw mut query).cast(), size);
            (hr, query.highest)
        };
        let levels = [0xb000, 0xb100, 0xc000, 0xc100, 0xd000];
        assert_eq!(query(&levels, 0x18), (S_OK, 0xc100));
        assert_eq!(query(&levels, 0x10).0, E_INVALIDARG);
        assert_eq!(query(&levels[4..], 0x18).0, UNSUPPORTED);
    }

    #[test]
    fn check_feature_support_forwards_options_shader_model_and_pso_cache_hooks() {
        type Check = extern "system" fn(This, u32, *mut c_void, u32) -> HRESULT;
        let device = device();
        let check = slot::<Check>(device, 0x68);

        // Null data / wrong sizes rejected cleanly.
        assert_eq!(check(device, 7, std::ptr::null_mut(), 4), E_INVALIDARG);
        let mut sm: u32 = 0x66;
        assert_eq!(check(device, 7, (&raw mut sm).cast(), 8), E_INVALIDARG);
        assert_eq!(check(device, 7, (&raw mut sm).cast(), 4), S_OK);
        assert!(sm >= 0x51);

        // FORMAT_SUPPORT for R8G8B8A8_UNORM (28).
        let mut fmt_sup = [28u32, 0, 0];
        assert_eq!(check(device, 3, fmt_sup.as_mut_ptr().cast(), 12), S_OK);
        assert_ne!(fmt_sup[1], 0);

        // ARCHITECTURE1 (16): node 0 succeeds, node 1 fails.
        let mut arch1 = [0u32; 5];
        assert_eq!(check(device, 16, arch1.as_mut_ptr().cast(), 20), S_OK);
        assert_eq!(&arch1[1..], &[0, 1, 1, 0]);
        let mut bad_arch1 = [1u32, 0, 0, 0, 0];
        assert_eq!(check(device, 16, bad_arch1.as_mut_ptr().cast(), 20), E_INVALIDARG);

        // OPTIONS1 (8), OPTIONS5 (27), OPTIONS6 (30), OPTIONS7 (32), OPTIONS12 (41).
        let mut opt1 = [0u32; 6];
        assert_eq!(check(device, 8, opt1.as_mut_ptr().cast(), 24), S_OK);
        let mut opt5 = [0u32; 3];
        assert_eq!(check(device, 27, opt5.as_mut_ptr().cast(), 12), S_OK);
        let mut opt6 = [0u32; 5];
        assert_eq!(check(device, 30, opt6.as_mut_ptr().cast(), 20), S_OK);
        let mut opt7 = [0u32; 2];
        assert_eq!(check(device, 32, opt7.as_mut_ptr().cast(), 8), S_OK);
        let mut opt12 = [0u32; 3];
        assert_eq!(check(device, 41, opt12.as_mut_ptr().cast(), 12), S_OK);

        // Precompiled PSO cache hooks (slots 0x1c8 and 0x218): zero `*out` and return E_NOTIMPL.
        type PsoHook = extern "system" fn(This, *const u8, *const Iid, *mut This) -> HRESULT;
        let dummy = [0u8; 16];
        for offset in [0x1c8usize, 0x218usize] {
            let hook = slot::<PsoHook>(device, offset);
            let mut out: This = device;
            assert_eq!(hook(device, std::ptr::null(), std::ptr::null(), &mut out), E_INVALIDARG);
            assert!(out.is_null());
            out = device;
            assert_eq!(hook(device, dummy.as_ptr(), std::ptr::null(), &mut out), E_NOTIMPL);
            assert!(out.is_null());
        }
    }

    #[test]
    fn device_console_interface_parity_iids_allocation_info_and_missing_values() {
        let dev = device();
        // Device9 and Device10 IIDs are answered alongside Device11, plus IGraphicsUnknown.
        for iid in [&LEVEL_IIDS[9], &LEVEL_IIDS[10], &object::GRAPHICS_UNKNOWN] {
            let mut found = std::ptr::null();
            assert_eq!(query_interface(dev, iid, &mut found), S_OK);
            assert_eq!(found, dev);
        }
        // GetFrameStatisticsX (slot 81 = 0x288) zeroes count and returns S_FALSE.
        type Stats = extern "system" fn(This, u64, u32, *mut u32, *mut u8) -> HRESULT;
        let mut count = 99u32;
        assert_eq!(
            slot::<Stats>(dev, 81 * 8)(dev, 0, 0, &mut count, std::ptr::null_mut()),
            S_FALSE
        );
        assert_eq!(count, 0);
        // Unwritten value-returning device slots return 0 rather than E_NOTIMPL.
        for idx in [43usize, 49, 53, 64, 103, 117, 135] {
            assert_eq!(slot::<extern "system" fn() -> u64>(dev, idx * 8)(), 0);
        }
        // Device4::allocation_info1 (0x2f8) and Device8::allocation_info2 (0x360, 64-byte stride).
        let (_, plain_desc) = resource::readback_test_descriptions();
        let descs = [plain_desc, plain_desc];
        type Info1 = extern "system" fn(
            *mut AllocInfo,
            This,
            u32,
            u32,
            *const resource::ResourceDesc,
            *mut AllocInfo1,
        ) -> *mut AllocInfo;
        let mut total1 = AllocInfo { size: 0, alignment: 0 };
        let mut each1 = [AllocInfo1 { offset: 0, alignment: 0, size: 0 }; 2];
        let ret1 = slot::<Info1>(dev, 95 * 8)(&mut total1, dev, 0, 2, descs.as_ptr(), each1.as_mut_ptr());
        assert_eq!(ret1, &raw mut total1);
        assert!(total1.size > 0 && total1.size != u64::MAX);
        assert_eq!(each1[0].offset, 0);
        assert_eq!(each1[1].offset, each1[0].size.next_multiple_of(each1[1].alignment));
        assert_eq!(total1.size, each1[1].offset + each1[1].size);

        // Two 64-byte ResourceDesc1Wire entries in an array must place identically to Info1.
        let mut wire = [ResourceDesc1Wire { fields: [0; RESOURCE_DESC_FIELDS], mip_region: [0; 3] }; 2];
        for (dst, src) in wire.iter_mut().zip(&descs) {
            // SAFETY: `ResourceDesc` is 56 bytes >= 52 bytes of fields.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(src).cast::<u8>(),
                    dst.fields.as_mut_ptr(),
                    RESOURCE_DESC_FIELDS,
                );
            }
        }
        type Info2 = extern "system" fn(
            *mut AllocInfo,
            This,
            u32,
            u32,
            *const ResourceDesc1Wire,
            *mut AllocInfo1,
        ) -> *mut AllocInfo;
        let mut total2 = AllocInfo { size: 0, alignment: 0 };
        let mut each2 = [AllocInfo1 { offset: 0, alignment: 0, size: 0 }; 2];
        let ret2 = slot::<Info2>(dev, 108 * 8)(&mut total2, dev, 0, 2, wire.as_ptr(), each2.as_mut_ptr());
        assert_eq!(ret2, &raw mut total2);
        assert_eq!(total2, total1);
        assert_eq!(each2, each1);
    }
}
