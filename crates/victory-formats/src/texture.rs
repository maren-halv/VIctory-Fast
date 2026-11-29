//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). addrlib carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

use std::sync::OnceLock;

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }
}

/// GPU pipe/packer configuration for GFX10.3 RB+ XOR swizzle modes (`_X`, `_T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipeConfig {
    /// log2 of tile pipe count (`0..=6`, i.e. 1..=64 pipes).
    pub pipes_log2: u8,
    /// log2 of RB+ packer count (`0..=5`, i.e. 1..=32 PKRs).
    pub pkrs_log2: u8,
    /// Surface pipe-bank XOR seed applied to bits above the 256-byte pipe interleave.
    pub pipe_bank_xor: u32,
}

impl PipeConfig {
    /// Xbox Series X (Arden, RDNA2 RB+, 64 ROPs / 4 SAs: 16 pipes, 8 PKRs).
    pub const SERIES_X: PipeConfig = PipeConfig {
        pipes_log2: 4,
        pkrs_log2: 3,
        pipe_bank_xor: 0,
    };

    /// Xbox Series S (Lockhart, RDNA2 RB+, 32 ROPs / 2 SAs: 8 pipes, 4 PKRs).
    pub const SERIES_S: PipeConfig = PipeConfig {
        pipes_log2: 3,
        pkrs_log2: 2,
        pipe_bank_xor: 0,
    };

    /// Returns this pipe configuration with `pipe_bank_xor` applied.
    pub const fn with_xor(mut self, pipe_bank_xor: u32) -> Self {
        self.pipe_bank_xor = pipe_bank_xor;
        self
    }

    /// RB+ config index (`0..15`) matching addrlib's `m_colorBaseIndex / MaxNumOfBpp`.
    const fn config_index(self) -> Option<usize> {
        if self.pipes_log2 > 6
            || self.pkrs_log2 > 5
            || self.pkrs_log2 > self.pipes_log2
            || self.pipes_log2 - self.pkrs_log2 > 2
        {
            return None;
        }
        let mut idx = self.pipes_log2 as usize;
        if self.pkrs_log2 >= 2 {
            idx += 2 * (self.pkrs_log2 as usize) - 2;
        }
        Some(idx)
    }

    /// Masked pipe-bank XOR shifted into the block offset, matching addrlib's
    /// `ComputeSurfaceAddrFromCoordMacroTiled`.
    const fn pipe_bank_xor_bits(self, block_log2: u32) -> u32 {
        const PIPE_INTERLEAVE_LOG2: u32 = 8;
        const COLUMN_BITS: u32 = 2;
        const BANK_BITS: u32 = 4;
        if block_log2 <= PIPE_INTERLEAVE_LOG2 {
            return 0;
        }
        let pipes = self.pipes_log2 as u32;
        let bank_bits = if block_log2 > PIPE_INTERLEAVE_LOG2 + pipes + COLUMN_BITS {
            let avail = block_log2 - PIPE_INTERLEAVE_LOG2 - pipes - COLUMN_BITS;
            if avail < BANK_BITS { avail } else { BANK_BITS }
        } else {
            0
        };
        let pipe_mask = (1u32 << pipes) - 1;
        let bank_mask = ((1u32 << bank_bits) - 1) << (pipes + COLUMN_BITS);
        let blk_mask = (1u32 << block_log2) - 1;
        ((self.pipe_bank_xor & (pipe_mask | bank_mask)) << PIPE_INTERLEAVE_LOG2) & blk_mask
    }
}

impl Default for PipeConfig {
    fn default() -> Self {
        Self::SERIES_X
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slabs of `block[2]` slices (thick), or depth
    /// slices (thin and linear 3D).
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Byte offsets inside a block for each coordinate, per axis.
    /// Empty for linear, XOR, and MSAA modes.
    pattern: &'static SwizzlePattern,
    pipe_config: PipeConfig,
    /// Pre-masked pipe-bank XOR applied inside each macro-block for XOR modes.
    pipe_bank_xor_bits: u32,
    /// Precomputed GF(2) lookup tables for GFX10.3 RB+ XOR and MSAA modes.
    xor: Option<XorRef>,
}

type SwizzlePattern = [Vec<u32>; 3];
static EMPTY_PATTERN: SwizzlePattern = [const { Vec::new() }; 3];

/// Precomputed GF(2) linear lookup tables for a GFX10.3 RB+ XOR/MSAA pattern.
struct XorTables {
    x_lut: [u16; 2048],
    y_lut: [u16; 2048],
    z_lut: [u16; 512],
    s_lut: [u16; 8],
    /// Power-of-two number of consecutive X elements that are contiguous within a micro-tile.
    run_elems: u32,
}

#[derive(Clone, Copy)]
struct XorRef(&'static XorTables);

impl PartialEq for XorRef {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for XorRef {}

impl std::fmt::Debug for XorRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XorTables")
            .field("run_elems", &self.0.run_elems)
            .finish()
    }
}

/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

/// Tables depend only on the micro-tile kind, block size and element size.
/// Texture extents, mip placement and array slices only affect the base
/// address, so layouts with the same key can share these immutable tables.
fn shared_pattern(kind: usize, element_log2: u32, block_log2: u32) -> &'static SwizzlePattern {
    // Indexed by MICRO kind, block size (256 B, 4 KiB, 64 KiB), then element size.
    static PATTERNS: [[[OnceLock<SwizzlePattern>; 5]; 3]; 3] =
        [const { [const { [const { OnceLock::new() }; 5] }; 3] }; 3];
    let block_index = ((block_log2 - 8) / 4) as usize;
    PATTERNS[kind][block_index][element_log2 as usize]
        .get_or_init(|| pattern(kind, element_log2, block_log2).map(|bits| spread(&bits)))
}

/// Maps a GFX10.3 XOR or MSAA layout description to its `XOR_PATINFO` table index (`0..19`).
fn xor_table_index(d: &Desc, thick: bool) -> Option<usize> {
    let sample_log2 = d.samples.trailing_zeros() as usize;
    match d.swizzle {
        Swizzle::SW_4KB_S_X if d.samples == 1 => Some(if thick { 2 } else { 0 }),
        Swizzle::SW_4KB_D_X if d.samples == 1 && !thick => Some(1),
        Swizzle::SW_4KB_R_X if d.samples == 1 && !thick => Some(18),
        Swizzle::SW_64KB_S_X if d.samples == 1 => Some(if thick { 7 } else { 3 }),
        Swizzle::SW_64KB_D_X if d.samples == 1 => Some(if thick { 9 } else { 4 }),
        Swizzle::SW_64KB_S_T if d.samples == 1 => Some(if thick { 8 } else { 5 }),
        Swizzle::SW_64KB_D_T if d.samples == 1 && !thick => Some(6),
        Swizzle::SW_64KB_R_X if !thick => Some(10 + sample_log2),
        Swizzle::SW_64KB_Z_X if !thick => Some(14 + sample_log2),
        _ => None,
    }
}

fn build_xor_tables(
    table: usize,
    cfg: usize,
    element_log2: u32,
    block_log2: u32,
    block_w: u32,
) -> Box<XorTables> {
    let packed = XOR_PATINFO[table][cfg * 5 + element_log2 as usize];
    let n01 = (packed & 0x3f) as usize;
    let n2 = ((packed >> 6) & 0x1ff) as usize;
    let n3 = ((packed >> 15) & 0x1ff) as usize;
    let mut bits = [0u64; 16];
    bits[0..8].copy_from_slice(&XOR_NIBBLE01[n01]);
    bits[8..12].copy_from_slice(&XOR_NIBBLE2[n2]);
    if block_log2 == 16 {
        bits[12..16].copy_from_slice(&XOR_NIBBLE3[n3]);
    }
    let mut x_bit = [0u16; 11];
    let mut y_bit = [0u16; 11];
    let mut z_bit = [0u16; 9];
    let mut s_bit = [0u16; 3];
    for (addr_bit, &word) in bits.iter().enumerate().take(block_log2 as usize).skip(element_log2 as usize) {
        let out = 1u16 << addr_bit;
        let xm = (word & 0xffff) as u32;
        let ym = ((word >> 16) & 0xffff) as u32;
        let zm = ((word >> 32) & 0xffff) as u32;
        let sm = ((word >> 48) & 0xffff) as u32;
        for (k, slot) in x_bit.iter_mut().enumerate() {
            if (xm >> k) & 1 != 0 {
                *slot |= out;
            }
        }
        for (k, slot) in y_bit.iter_mut().enumerate() {
            if (ym >> k) & 1 != 0 {
                *slot |= out;
            }
        }
        for (k, slot) in z_bit.iter_mut().enumerate() {
            if (zm >> k) & 1 != 0 {
                *slot |= out;
            }
        }
        for (k, slot) in s_bit.iter_mut().enumerate() {
            if (sm >> k) & 1 != 0 {
                *slot |= out;
            }
        }
    }
    let mut x_lut = [0u16; 2048];
    for (bit, &mask) in x_bit.iter().enumerate() {
        let step = 1usize << bit;
        for i in 0..step {
            x_lut[step + i] = x_lut[i] ^ mask;
        }
    }
    let mut y_lut = [0u16; 2048];
    for (bit, &mask) in y_bit.iter().enumerate() {
        let step = 1usize << bit;
        for i in 0..step {
            y_lut[step + i] = y_lut[i] ^ mask;
        }
    }
    let mut z_lut = [0u16; 512];
    for (bit, &mask) in z_bit.iter().enumerate() {
        let step = 1usize << bit;
        for i in 0..step {
            z_lut[step + i] = z_lut[i] ^ mask;
        }
    }
    let mut s_lut = [0u16; 8];
    for (bit, &mask) in s_bit.iter().enumerate() {
        let step = 1usize << bit;
        for i in 0..step {
            s_lut[step + i] = s_lut[i] ^ mask;
        }
    }
    // Contiguous X run inside the 256B micro-tile (bits < 8, unaffected by pipe_bank_xor).
    let mut k = 0u32;
    let limit = 8u32.min(block_log2);
    while element_log2 + k < limit && (k as usize) < x_bit.len() {
        let addr_bit = (element_log2 + k) as usize;
        let target = 1u64 << k;
        if bits[addr_bit] == target && x_bit[k as usize] == (1u16 << addr_bit) {
            k += 1;
        } else {
            break;
        }
    }
    let run_elems = (1u32 << k).min(block_w);
    Box::new(XorTables {
        x_lut,
        y_lut,
        z_lut,
        s_lut,
        run_elems,
    })
}

fn shared_xor_tables(
    table: usize,
    cfg: usize,
    element_log2: u32,
    block_log2: u32,
    block_w: u32,
) -> &'static XorTables {
    static CACHE: [OnceLock<Box<XorTables>>; 19 * 15 * 5] =
        [const { OnceLock::new() }; 19 * 15 * 5];
    let slot = (table * 15 + cfg) * 5 + element_log2 as usize;
    CACHE[slot].get_or_init(|| build_xor_tables(table, cfg, element_log2, block_log2, block_w))
}

// Derived from AMD addrlib `gfx10SwizzlePattern.h` (GFX10.3 RB+ tables, MIT).
// Each u64 packs coordinate bitmasks: X in 0..16, Y in 16..32, Z in 32..48, S in 48..64.
#[rustfmt::skip]
const XOR_NIBBLE01: [[u64; 8]; 38] = [
    [0x1, 0x2, 0x4, 0x8, 0x10000, 0x20000, 0x40000, 0x80000],
    [0x0, 0x1, 0x2, 0x4, 0x10000, 0x20000, 0x40000, 0x8],
    [0x0, 0x0, 0x1, 0x2, 0x10000, 0x20000, 0x40000, 0x4],
    [0x0, 0x0, 0x0, 0x1, 0x10000, 0x20000, 0x2, 0x4],
    [0x0, 0x0, 0x0, 0x0, 0x10000, 0x20000, 0x1, 0x2],
    [0x1, 0x2, 0x4, 0x20000, 0x10000, 0x40000, 0x8, 0x80000],
    [0x0, 0x0, 0x1, 0x2, 0x10000, 0x20000, 0x4, 0x40000],
    [0x0, 0x0, 0x0, 0x1, 0x10000, 0x2, 0x4, 0x20000],
    [0x0, 0x0, 0x0, 0x0, 0x1, 0x10000, 0x2, 0x20000],
    [0x1, 0x2, 0x100000000, 0x10000, 0x200000000, 0x20000, 0x4, 0x400000000],
    [0x0, 0x1, 0x100000000, 0x10000, 0x200000000, 0x20000, 0x2, 0x400000000],
    [0x0, 0x0, 0x1, 0x10000, 0x100000000, 0x20000, 0x2, 0x200000000],
    [0x0, 0x0, 0x0, 0x1, 0x100000000, 0x10000, 0x2, 0x200000000],
    [0x0, 0x0, 0x0, 0x0, 0x100000000, 0x10000, 0x1, 0x200000000],
    [0x1, 0x2, 0x100000000, 0x10000, 0x20000, 0x200000000, 0x4, 0x400000000],
    [0x0, 0x1, 0x100000000, 0x10000, 0x2, 0x200000000, 0x20000, 0x400000000],
    [0x0, 0x0, 0x1, 0x10000, 0x2, 0x100000000, 0x20000, 0x200000000],
    [0x0, 0x0, 0x0, 0x1, 0x10000, 0x100000000, 0x2, 0x200000000],
    [0x0, 0x0, 0x0, 0x0, 0x1, 0x100000000, 0x10000, 0x200000000],
    [0x1, 0x10000, 0x2, 0x20000, 0x4, 0x40000, 0x8, 0x80000],
    [0x0, 0x1, 0x10000, 0x2, 0x20000, 0x4, 0x40000, 0x8],
    [0x0, 0x0, 0x1, 0x10000, 0x2, 0x20000, 0x4, 0x40000],
    [0x0, 0x0, 0x0, 0x1, 0x10000, 0x2, 0x20000, 0x4],
    [0x1000000000000, 0x1, 0x10000, 0x2, 0x20000, 0x4, 0x40000, 0x8],
    [0x0, 0x1000000000000, 0x1, 0x10000, 0x2, 0x20000, 0x4, 0x40000],
    [0x0, 0x0, 0x1000000000000, 0x1, 0x10000, 0x2, 0x20000, 0x4],
    [0x0, 0x0, 0x0, 0x1000000000000, 0x1, 0x10000, 0x2, 0x20000],
    [0x0, 0x0, 0x0, 0x0, 0x1000000000000, 0x1, 0x10000, 0x2],
    [0x1000000000000, 0x2000000000000, 0x1, 0x10000, 0x2, 0x20000, 0x4, 0x40000],
    [0x0, 0x1000000000000, 0x2000000000000, 0x1, 0x10000, 0x2, 0x20000, 0x4],
    [0x0, 0x0, 0x1000000000000, 0x2000000000000, 0x1, 0x10000, 0x2, 0x20000],
    [0x0, 0x0, 0x0, 0x1000000000000, 0x2000000000000, 0x1, 0x10000, 0x2],
    [0x0, 0x0, 0x0, 0x0, 0x1000000000000, 0x2000000000000, 0x1, 0x10000],
    [0x1000000000000, 0x2000000000000, 0x4000000000000, 0x1, 0x10000, 0x2, 0x20000, 0x4],
    [0x0, 0x1000000000000, 0x2000000000000, 0x4000000000000, 0x1, 0x10000, 0x2, 0x20000],
    [0x0, 0x0, 0x1000000000000, 0x2000000000000, 0x4000000000000, 0x1, 0x10000, 0x2],
    [0x0, 0x0, 0x0, 0x1000000000000, 0x2000000000000, 0x4000000000000, 0x1, 0x10000],
    [0x0, 0x0, 0x0, 0x0, 0x1000000000000, 0x2000000000000, 0x4000000000000, 0x1],
];
#[rustfmt::skip]
const XOR_NIBBLE2: [[u64; 4]; 363] = [
    [0x100000, 0x10, 0x200000, 0x20], [0x80000, 0x10, 0x100000, 0x20],
    [0x80000, 0x8, 0x100000, 0x10], [0x40000, 0x8, 0x80000, 0x10],
    [0x40000, 0x4, 0x80000, 0x8], [0x100100010, 0x10, 0x200000, 0x20],
    [0x100080010, 0x10, 0x100000, 0x20], [0x100080008, 0x8, 0x100000, 0x10],
    [0x100040008, 0x8, 0x80000, 0x10], [0x100040004, 0x4, 0x80000, 0x8],
    [0x100020, 0x100200010, 0x200000, 0x20], [0x80020, 0x100100010, 0x100000, 0x20],
    [0x80010, 0x100100008, 0x100000, 0x10], [0x40010, 0x100080008, 0x80000, 0x10],
    [0x40008, 0x100080004, 0x80000, 0x8], [0x100040, 0x400010, 0x100200020, 0x20],
    [0x80040, 0x200010, 0x100100020, 0x20], [0x80020, 0x200008, 0x100100010, 0x10],
    [0x40020, 0x100008, 0x100080010, 0x10], [0x40010, 0x100004, 0x100080008, 0x8],
    [0x200100020, 0x100200010, 0x200000, 0x20], [0x200080020, 0x100100010, 0x100000, 0x20],
    [0x200080010, 0x100100008, 0x100000, 0x10], [0x200040010, 0x100080008, 0x80000, 0x10],
    [0x200040008, 0x100080004, 0x80000, 0x8], [0x100040, 0x200400010, 0x100200020, 0x20],
    [0x80040, 0x200200010, 0x100100020, 0x20], [0x80020, 0x200200008, 0x100100010, 0x10],
    [0x40020, 0x200100008, 0x100080010, 0x10], [0x40010, 0x200100004, 0x100080008, 0x8],
    [0x100080, 0x800010, 0x200200040, 0x100400020], [0x80080, 0x400010, 0x200100040, 0x100200020],
    [0x80040, 0x400008, 0x200100020, 0x100200010], [0x40040, 0x200008, 0x200080020, 0x100100010],
    [0x40020, 0x200004, 0x200080010, 0x100100008], [0x400100040, 0x200400010, 0x100200020, 0x20],
    [0x400080040, 0x200200010, 0x100100020, 0x20], [0x400080020, 0x200200008, 0x100100010, 0x10],
    [0x400040020, 0x200100008, 0x100080010, 0x10], [0x400040010, 0x200100004, 0x100080008, 0x8],
    [0x100080, 0x400800010, 0x200200040, 0x100400020], [0x80080, 0x400400010, 0x200100040, 0x100200020],
    [0x80040, 0x400400008, 0x200100020, 0x100200010], [0x40040, 0x400200008, 0x200080020, 0x100100010],
    [0x40020, 0x400200004, 0x200080010, 0x100100008], [0x100080, 0x800010, 0x400200040, 0x200400020],
    [0x80080, 0x400010, 0x400100040, 0x200200020], [0x80040, 0x400008, 0x400100020, 0x200200010],
    [0x40040, 0x200008, 0x400080020, 0x200100010], [0x40020, 0x200004, 0x400080010, 0x200100008],
    [0x800100080, 0x400800010, 0x200200040, 0x100400020], [0x800080080, 0x400400010, 0x200100040, 0x100200020],
    [0x800080040, 0x400400008, 0x200100020, 0x100200010], [0x800040040, 0x400200008, 0x200080020, 0x100100010],
    [0x800040020, 0x400200004, 0x200080010, 0x100100008], [0x100080, 0x800800010, 0x400200040, 0x200400020],
    [0x80080, 0x800400010, 0x400100040, 0x200200020], [0x80040, 0x800400008, 0x400100020, 0x200200010],
    [0x40040, 0x800200008, 0x400080020, 0x200100010], [0x40020, 0x800200004, 0x400080010, 0x200100008],
    [0x100080, 0x800010, 0x800200040, 0x400400020], [0x80080, 0x400010, 0x800100040, 0x400200020],
    [0x80040, 0x400008, 0x800100020, 0x400200010], [0x40040, 0x200008, 0x800080020, 0x400100010],
    [0x40020, 0x200004, 0x800080010, 0x400100008], [0x40000, 0x8, 0x800000000, 0x80000],
    [0x40000, 0x4, 0x800000000, 0x80000], [0x40000, 0x4, 0x400000000, 0x80000],
    [0x20000, 0x4, 0x400000000, 0x40000], [0x20000, 0x2, 0x400000000, 0x40000],
    [0x800040008, 0x8, 0x800000000, 0x80000], [0x800040004, 0x4, 0x800000000, 0x80000],
    [0x400040004, 0x4, 0x400000000, 0x80000], [0x400020004, 0x4, 0x400000000, 0x40000],
    [0x400020002, 0x2, 0x400000000, 0x40000], [0x1000040010, 0x800080008, 0x800000000, 0x80000],
    [0x1000040008, 0x800080004, 0x800000000, 0x80000], [0x800040008, 0x400080004, 0x400000000, 0x80000],
    [0x800020008, 0x400040004, 0x400000000, 0x40000], [0x800020004, 0x400040002, 0x400000000, 0x40000],
    [0x2000040020, 0x1000100008, 0x800080010, 0x80000], [0x2000040010, 0x1000100004, 0x800080008, 0x80000],
    [0x1000040010, 0x800100004, 0x400080008, 0x80000], [0x1000020010, 0x800080004, 0x400040008, 0x40000],
    [0x1000020008, 0x800080002, 0x400040004, 0x40000], [0x4000040040, 0x2000200008, 0x800100020, 0x1000080010],
    [0x4000040020, 0x2000200004, 0x800100010, 0x1000080008], [0x2000040020, 0x1000200004, 0x400100010, 0x800080008],
    [0x2000020020, 0x1000100004, 0x400080010, 0x800040008], [0x2000020010, 0x1000100002, 0x400080008, 0x800040004],
    [0x100100, 0x1000010, 0x400200080, 0x200800020], [0x80100, 0x800010, 0x400100080, 0x200400020],
    [0x80080, 0x800008, 0x400100040, 0x200400010], [0x40080, 0x400008, 0x400080040, 0x200200010],
    [0x40040, 0x400004, 0x400080020, 0x200200008], [0x100100, 0x801000010, 0x400200080, 0x200800020],
    [0x80100, 0x800800010, 0x400100080, 0x200400020], [0x80080, 0x800800008, 0x400100040, 0x200400010],
    [0x40080, 0x800400008, 0x400080040, 0x200200010], [0x40040, 0x800400004, 0x400080020, 0x200200008],
    [0x100200, 0x2000010, 0x800200100, 0x401000020], [0x80200, 0x1000010, 0x800100100, 0x400800020],
    [0x80100, 0x1000008, 0x800100080, 0x400800010], [0x40100, 0x800008, 0x800080080, 0x400400010],
    [0x40080, 0x800004, 0x800080040, 0x400400008], [0x1000100100, 0x801000010, 0x400200080, 0x200800020],
    [0x1000080100, 0x800800010, 0x400100080, 0x200400020], [0x1000080080, 0x800800008, 0x400100040, 0x200400010],
    [0x1000040080, 0x800400008, 0x400080040, 0x200200010], [0x1000040040, 0x800400004, 0x400080020, 0x200200008],
    [0x100200, 0x1002000010, 0x800200100, 0x401000020], [0x80200, 0x1001000010, 0x800100100, 0x400800020],
    [0x80100, 0x1001000008, 0x800100080, 0x400800010], [0x40100, 0x1000800008, 0x800080080, 0x400400010],
    [0x40080, 0x1000800004, 0x800080040, 0x400400008], [0x100010, 0x10, 0x200000, 0x20],
    [0x80010, 0x10, 0x100000, 0x20], [0x80008, 0x8, 0x100000, 0x10],
    [0x40008, 0x8, 0x80000, 0x10], [0x40004, 0x4, 0x80000, 0x8],
    [0x100020, 0x200010, 0x200000, 0x20], [0x80020, 0x100010, 0x100000, 0x20],
    [0x80010, 0x100008, 0x100000, 0x10], [0x40010, 0x80008, 0x80000, 0x10],
    [0x40008, 0x80004, 0x80000, 0x8], [0x100040, 0x400010, 0x200020, 0x20],
    [0x80040, 0x200010, 0x100020, 0x20], [0x80020, 0x200008, 0x100010, 0x10],
    [0x40020, 0x100008, 0x80010, 0x10], [0x40010, 0x100004, 0x80008, 0x8],
    [0x100080, 0x800010, 0x200040, 0x400020], [0x80080, 0x400010, 0x100040, 0x200020],
    [0x80040, 0x400008, 0x100020, 0x200010], [0x40040, 0x200008, 0x80020, 0x100010],
    [0x40020, 0x200004, 0x80010, 0x100008], [0x100000, 0x10, 0x200080, 0x800020],
    [0x80000, 0x10, 0x100080, 0x400020], [0x80000, 0x8, 0x100040, 0x400010],
    [0x40000, 0x8, 0x80040, 0x200010], [0x40000, 0x4, 0x80020, 0x200008],
    [0x8000040080, 0x4000400008, 0x800200040, 0x2000080020], [0x8000040040, 0x4000400004, 0x800200020, 0x2000080010],
    [0x4000040040, 0x2000400004, 0x400200020, 0x1000080010], [0x4000020040, 0x2000200004, 0x400100020, 0x1000040010],
    [0x4000020020, 0x2000200002, 0x400100010, 0x1000040008], [0x10000040100, 0x8000800008, 0x800400080, 0x4000080040],
    [0x10000040080, 0x8000800004, 0x800400040, 0x4000080020], [0x8000040080, 0x4000800004, 0x400400040, 0x2000080020],
    [0x8000020080, 0x4000400004, 0x400200040, 0x2000040020], [0x8000020040, 0x4000400002, 0x400200020, 0x2000040010],
    [0x40020, 0x1000100008, 0x800080010, 0x80000], [0x40010, 0x1000100004, 0x800080008, 0x80000],
    [0x40010, 0x800100004, 0x400080008, 0x80000], [0x20010, 0x800080004, 0x400040008, 0x40000],
    [0x20008, 0x800080002, 0x400040004, 0x40000], [0x40000, 0x8, 0x800100020, 0x1000080010],
    [0x40000, 0x4, 0x800100010, 0x1000080008], [0x40000, 0x4, 0x400100010, 0x800080008],
    [0x20000, 0x4, 0x400080010, 0x800040008], [0x20000, 0x2, 0x400080008, 0x800040004],
    [0x40000, 0x8, 0x800000000, 0x80020], [0x40000, 0x4, 0x800000000, 0x80010],
    [0x40000, 0x4, 0x400000000, 0x80010], [0x20000, 0x4, 0x400000000, 0x40010],
    [0x20000, 0x2, 0x400000000, 0x40008], [0x100010, 0x40000, 0x800000000, 0x80000],
    [0x100010, 0x40000, 0x400000000, 0x80000], [0x100010, 0x20000, 0x400000000, 0x40000],
    [0x120010, 0x2, 0x400000000, 0x40000], [0x300020, 0x100010, 0x40000, 0x800000000],
    [0x300020, 0x100010, 0x40000, 0x400000000], [0x800300020, 0x100010, 0x20000, 0x400000000],
    [0x800300020, 0x120010, 0x2, 0x400000000], [0x300020, 0x100010, 0x800000020, 0x40000],
    [0x300020, 0x100010, 0x400000020, 0x40000], [0x800300020, 0x100010, 0x400000020, 0x20000],
    [0x800300020, 0x120010, 0x400000020, 0x2], [0x500040, 0x100010, 0x40000, 0x80000],
    [0x500040, 0x100010, 0x800000000, 0x80000], [0x500040, 0x100010, 0x400000000, 0x80000],
    [0x800500040, 0x100010, 0x400000000, 0x40000], [0x800500040, 0x120010, 0x400000000, 0x40000],
    [0x500040, 0x100010, 0x200020, 0x40000], [0x500040, 0x100010, 0x240020, 0x800000000],
    [0x500040, 0x100010, 0x240020, 0x400000000], [0x800500040, 0x100010, 0x220020, 0x400000000],
    [0x800500040, 0x120010, 0x200022, 0x400000000], [0x500040, 0x100010, 0x200020, 0x800000040],
    [0x500040, 0x100010, 0x240020, 0x800000040], [0x500040, 0x100010, 0x240020, 0x400000040],
    [0x800500040, 0x100010, 0x220020, 0x400000040], [0x800500040, 0x120010, 0x200022, 0x400000040],
    [0x900080, 0x100010, 0x240040, 0x80000], [0x800900080, 0x100010, 0x220040, 0x40000],
    [0x800900080, 0x120010, 0x200042, 0x40000], [0x900080, 0x100010, 0x240040, 0x400020],
    [0x900080, 0x100010, 0x240040, 0x800400020], [0x900080, 0x100010, 0x240040, 0x400400020],
    [0x800900080, 0x100010, 0x220040, 0x400400020], [0x800900080, 0x120010, 0x200042, 0x400400020],
    [0x900080, 0x100010, 0x240040, 0x480020], [0x800900080, 0x100010, 0x220040, 0x440020],
    [0x800900080, 0x120010, 0x200042, 0x440020], [0x1100100, 0x100010, 0x240080, 0x800020],
    [0x1100100, 0x100010, 0x240080, 0x800800020], [0x1100100, 0x100010, 0x240080, 0x400800020],
    [0x801100100, 0x100010, 0x220080, 0x400800020], [0x801100100, 0x120010, 0x200082, 0x400800020],
    [0x1100100, 0x100010, 0x240080, 0x880020], [0x801100100, 0x100010, 0x220080, 0x840020],
    [0x801100100, 0x120010, 0x200082, 0x840020], [0x2100200, 0x100010, 0x240100, 0x1000020],
    [0x2100200, 0x100010, 0x240100, 0x801000020], [0x2100200, 0x100010, 0x240100, 0x401000020],
    [0x802100200, 0x100010, 0x220100, 0x401000020], [0x802100200, 0x120010, 0x200102, 0x401000020],
    [0x10, 0x100000, 0x4000020, 0x200400], [0x80000, 0x10, 0x100400, 0x2000020],
    [0x8, 0x80000, 0x2000010, 0x100200], [0x40000, 0x8, 0x80200, 0x1000010],
    [0x4, 0x40000, 0x1000008, 0x80100], [0x100100010, 0x100000, 0x20, 0x200400],
    [0x100100010, 0x80000, 0x100000, 0x2000020], [0x100100010, 0x8, 0x80000, 0x100200],
    [0x100100010, 0x40000, 0x8, 0x80200], [0x100100010, 0x4, 0x40000, 0x80100],
    [0x300020, 0x100100010, 0x20, 0x200000], [0x300020, 0x100100010, 0x80000, 0x20],
    [0x300020, 0x100100010, 0x8, 0x80000], [0x300020, 0x100100010, 0x40000, 0x8],
    [0x300020, 0x100100010, 0x4, 0x40000], [0x300020, 0x100100010, 0x400060, 0x200000],
    [0x300020, 0x100100010, 0x400060, 0x80000], [0x300020, 0x100100010, 0x400060, 0x8],
    [0x300020, 0x100100010, 0x400060, 0x40000], [0x300020, 0x100100010, 0x400060, 0x4],
    [0x500040, 0x200100010, 0x20, 0x40], [0x500040, 0x200100010, 0x80000, 0x20],
    [0x500040, 0x200100010, 0x8, 0x80000], [0x500040, 0x200100010, 0x40000, 0x8],
    [0x500040, 0x200100010, 0x4, 0x40000], [0x500040, 0x200100010, 0x100200020, 0x20],
    [0x500040, 0x200100010, 0x100200020, 0x80000], [0x500040, 0x200100010, 0x100200020, 0x8],
    [0x500040, 0x200100010, 0x100200020, 0x40000], [0x500040, 0x200100010, 0x100200020, 0x4],
    [0x500040, 0x200100010, 0x100200020, 0x8000a0], [0x900080, 0x400100010, 0x200200040, 0x40],
    [0x900080, 0x400100010, 0x200200040, 0x80000], [0x900080, 0x400100010, 0x200200040, 0x8],
    [0x900080, 0x400100010, 0x200200040, 0x40000], [0x900080, 0x400100010, 0x200200040, 0x4],
    [0x900080, 0x400100010, 0x200200040, 0x100400020], [0x1100100, 0x800100010, 0x400200080, 0x200800020],
    [0x1100100, 0x400100010, 0x200200080, 0x100800020], [0x2100200, 0x1000100010, 0x800200100, 0x401000020],
    [0x2100200, 0x800100010, 0x400200100, 0x201000020], [0x2100200, 0x400100010, 0x200200100, 0x101000020],
    [0x10, 0x100000, 0x200400, 0x4000020], [0x8, 0x80000, 0x100200, 0x2000010],
    [0x4, 0x40000, 0x80100, 0x1000008], [0x300020, 0x100100010, 0x1000000400040, 0x4],
    [0x500040, 0x200100010, 0x100200020, 0x1000000800080], [0x900080, 0x200100010, 0x100200040, 0x4],
    [0x900080, 0x200100010, 0x100200040, 0x1000000400020], [0x1100100, 0x200100010, 0x100200080, 0x1000000800020],
    [0x2100200, 0x200100010, 0x100200100, 0x1000001000020], [0x300020, 0x100100010, 0x2000000400040, 0x4],
    [0x500040, 0x100100010, 0x4, 0x40000], [0x500040, 0x100100010, 0x2000000200020, 0x4],
    [0x500040, 0x200100010, 0x100200020, 0x2000000800080], [0x500040, 0x100100010, 0x2000000200020, 0x1000000800080],
    [0x900080, 0x200100010, 0x2000000200040, 0x40000], [0x900080, 0x100100010, 0x2000000200040, 0x4],
    [0x900080, 0x200100010, 0x2000000200040, 0x100400020], [0x900080, 0x100100010, 0x2000000200040, 0x1000000400020],
    [0x1100100, 0x200100010, 0x2000000200080, 0x100800020], [0x1100100, 0x100100010, 0x2000000200080, 0x1000000800020],
    [0x2100200, 0x200100010, 0x2000000200100, 0x101000020], [0x2100200, 0x100100010, 0x2000000200100, 0x1000001000020],
    [0x100100010, 0x4, 0x40000, 0x800008], [0x300020, 0x4000000100010, 0x4, 0x40000],
    [0x300020, 0x100100010, 0x4000000400040, 0x8], [0x300020, 0x100100010, 0x4000000400040, 0x40000],
    [0x300020, 0x4000000100010, 0x2000000400040, 0x4], [0x500040, 0x200100010, 0x20, 0x400000],
    [0x500040, 0x100100010, 0x40000, 0x8], [0x500040, 0x4000000100010, 0x4, 0x40000],
    [0x500040, 0x100100010, 0x4000000200020, 0x40000], [0x500040, 0x4000000100010, 0x2000000200020, 0x4],
    [0x500040, 0x200100010, 0x100200020, 0x4000000800080], [0x500040, 0x100100010, 0x4000000200020, 0x2000000800080],
    [0x500040, 0x4000000100010, 0x2000000200020, 0x1000000800080], [0x900080, 0x200100010, 0x100200040, 0x400000],
    [0x900080, 0x200100010, 0x100200040, 0x80000], [0x900080, 0x200100010, 0x100200040, 0x8],
    [0x900080, 0x100100010, 0x4000000200040, 0x40000], [0x900080, 0x4000000100010, 0x2000000200040, 0x4],
    [0x900080, 0x200100010, 0x100200040, 0x400400020], [0x900080, 0x200100010, 0x100200040, 0x4000000400020],
    [0x900080, 0x100100010, 0x4000000200040, 0x2000000400020], [0x900080, 0x4000000100010, 0x2000000200040, 0x1000000400020],
    [0x1100100, 0x200100010, 0x100200080, 0x800800020], [0x1100100, 0x200100010, 0x100200080, 0x400800020],
    [0x1100100, 0x200100010, 0x100200080, 0x4000000800020], [0x1100100, 0x100100010, 0x4000000200080, 0x2000000800020],
    [0x1100100, 0x4000000100010, 0x2000000200080, 0x1000000800020], [0x2100200, 0x200100010, 0x100200100, 0x801000020],
    [0x2100200, 0x200100010, 0x100200100, 0x401000020], [0x2100200, 0x200100010, 0x100200100, 0x4000001000020],
    [0x2100200, 0x100100010, 0x4000000200100, 0x2000001000020], [0x2100200, 0x4000000100010, 0x2000000200100, 0x1000001000020],
    [0x300020, 0x100100010, 0x200020, 0x200000], [0x300020, 0x100100010, 0x200020, 0x80000],
    [0x300020, 0x100100010, 0x200020, 0x8], [0x300020, 0x100100010, 0x200020, 0x40000],
    [0x300020, 0x100100010, 0x200020, 0x4], [0x500040, 0x200100010, 0x100200020, 0x400020],
    [0x900080, 0x200100010, 0x100200040, 0x40], [0x900080, 0x200100010, 0x100200040, 0x400020],
    [0x1100100, 0x200100010, 0x100200080, 0x800020], [0x2100200, 0x200100010, 0x100200100, 0x1000020],
    [0x80000, 0x10, 0x100400, 0x200200], [0x100100010, 0x80000, 0x100000, 0x200200],
    [0x100100010, 0x4, 0x8, 0x80200], [0x300020, 0x100100010, 0x4, 0x8],
    [0x500040, 0x200100010, 0x100200020, 0x400024], [0x500040, 0x200100010, 0x100200020, 0x420020],
    [0x900080, 0x200100010, 0x100200040, 0x420020], [0x1100100, 0x200100010, 0x100200080, 0x820020],
    [0x2100200, 0x200100010, 0x100200100, 0x1020020], [0x100100010, 0x8, 0x80000, 0x1000020],
    [0x300020, 0x100100010, 0x220020, 0x4], [0x500040, 0x200100010, 0x4, 0x8],
    [0x500040, 0x100100010, 0x4, 0x8], [0x500040, 0x100100010, 0x220020, 0x4],
    [0x500040, 0x100100010, 0x220020, 0x400022], [0x900080, 0x200100010, 0x220040, 0x8],
    [0x900080, 0x100100010, 0x220040, 0x8], [0x900080, 0x200100010, 0x220040, 0x100400020],
    [0x900080, 0x100100010, 0x220040, 0x400022], [0x1100100, 0x200100010, 0x220080, 0x100800020],
    [0x1100100, 0x100100010, 0x220080, 0x800022], [0x2100200, 0x200100010, 0x220100, 0x101000020],
    [0x2100200, 0x100100010, 0x220100, 0x1000022], [0x300020, 0x110010, 0x4, 0x8],
    [0x300020, 0x100100010, 0x240020, 0x4], [0x300020, 0x110010, 0x200022, 0x4],
    [0x500040, 0x100100010, 0x8, 0x80000], [0x500040, 0x110010, 0x8, 0x80000],
    [0x500040, 0x100100010, 0x220020, 0x8], [0x500040, 0x110010, 0x220020, 0x8],
    [0x500040, 0x200100010, 0x100200020, 0x440020], [0x500040, 0x100100010, 0x220020, 0x400024],
    [0x500040, 0x110010, 0x220020, 0x440020], [0x900080, 0x110010, 0x220040, 0x8],
    [0x900080, 0x200100010, 0x100200040, 0x440020], [0x900080, 0x110010, 0x220040, 0x400022],
    [0x1100100, 0x200100010, 0x100200080, 0x840020], [0x1100100, 0x110010, 0x220080, 0x800022],
    [0x1100100, 0x200100010, 0x100200080, 0x800024], [0x2100200, 0x200100010, 0x100200100, 0x1000024],
    [0x2100200, 0x110010, 0x220100, 0x1000022],
];
#[rustfmt::skip]
const XOR_NIBBLE3: [[u64; 4]; 426] = [
    [0x0, 0x0, 0x0, 0x0], [0x400000, 0x40, 0x800000, 0x80],
    [0x200000, 0x40, 0x400000, 0x80], [0x200000, 0x20, 0x400000, 0x40],
    [0x100000, 0x20, 0x200000, 0x40], [0x100000, 0x10, 0x200000, 0x20],
    [0x100400040, 0x40, 0x800000, 0x80], [0x100200040, 0x40, 0x400000, 0x80],
    [0x100200020, 0x20, 0x400000, 0x40], [0x100100020, 0x20, 0x200000, 0x40],
    [0x100100010, 0x10, 0x200000, 0x20], [0x200400080, 0x100800040, 0x800000, 0x80],
    [0x200200080, 0x100400040, 0x400000, 0x80], [0x200200040, 0x100400020, 0x400000, 0x40],
    [0x200100040, 0x100200020, 0x200000, 0x40], [0x200100020, 0x100200010, 0x200000, 0x20],
    [0x400040, 0x40, 0x800000, 0x80], [0x200040, 0x40, 0x400000, 0x80],
    [0x200020, 0x20, 0x400000, 0x40], [0x100020, 0x20, 0x200000, 0x40],
    [0x100010, 0x10, 0x200000, 0x20], [0x400080, 0x800040, 0x800000, 0x80],
    [0x200080, 0x400040, 0x400000, 0x80], [0x200040, 0x400020, 0x400000, 0x40],
    [0x100040, 0x200020, 0x200000, 0x40], [0x100020, 0x200010, 0x200000, 0x20],
    [0x10, 0x1000000000, 0x100000, 0x20], [0x8, 0x1000000000, 0x100000, 0x10],
    [0x8, 0x800000000, 0x100000, 0x10], [0x8, 0x800000000, 0x80000, 0x10],
    [0x4, 0x800000000, 0x80000, 0x8], [0x1000100010, 0x1000000000, 0x100000, 0x20],
    [0x1000100008, 0x1000000000, 0x100000, 0x10], [0x800100008, 0x800000000, 0x100000, 0x10],
    [0x800080008, 0x800000000, 0x80000, 0x10], [0x800080004, 0x800000000, 0x80000, 0x8],
    [0x2000200010, 0x1000100020, 0x100000, 0x20], [0x2000200008, 0x1000100010, 0x100000, 0x10],
    [0x1000200008, 0x800100010, 0x100000, 0x10], [0x1000100008, 0x800080010, 0x80000, 0x10],
    [0x1000100004, 0x800080008, 0x80000, 0x8], [0x10, 0x1000100020, 0x100000, 0x20],
    [0x8, 0x1000100010, 0x100000, 0x10], [0x8, 0x800100010, 0x100000, 0x10],
    [0x8, 0x800080010, 0x80000, 0x10], [0x4, 0x800080008, 0x80000, 0x8],
    [0x8, 0x1000000000, 0x100000, 0x20], [0x4, 0x1000000000, 0x100000, 0x8],
    [0x4, 0x800000000, 0x100000, 0x8], [0x80000, 0x8, 0x1000000000, 0x20],
    [0x80000, 0x4, 0x1000000000, 0x8], [0x80000, 0x4, 0x800000000, 0x8],
    [0x40000, 0x4, 0x80000, 0x8], [0x800000000, 0x8, 0x1000000000, 0x200020],
    [0x4, 0x1000000000, 0x8, 0x240020], [0x4, 0x800000000, 0x8, 0x240020],
    [0x4, 0x80000, 0x8, 0x220020], [0x4, 0x80000, 0x8, 0x200022],
    [0x80000, 0x800000000, 0x8, 0x1000000000], [0x40000, 0x80000, 0x8, 0x1000000000],
    [0x800000000, 0x8, 0x1000000000, 0x400020], [0x4, 0x1000000000, 0x8, 0x800400020],
    [0x4, 0x800000000, 0x8, 0x400400020], [0x4, 0x80000, 0x8, 0x400400020],
    [0x800000080, 0x80000, 0x8, 0x1000000000], [0x800000080, 0x4, 0x1000000000, 0x8],
    [0x400000080, 0x4, 0x800000000, 0x8], [0x400000080, 0x4, 0x80000, 0x8],
    [0x800000000, 0x8, 0x1000000000, 0x480040], [0x4, 0x1000000000, 0x8, 0x480040],
    [0x4, 0x800000000, 0x8, 0x480040], [0x4, 0x80000, 0x8, 0x440040],
    [0x480040, 0x800000000, 0x8, 0x1000000000], [0x480040, 0x4, 0x1000000000, 0x8],
    [0x480040, 0x4, 0x800000000, 0x8], [0x440040, 0x4, 0x80000, 0x8],
    [0x480040, 0x800000100, 0x8, 0x1000000000], [0x400044, 0x800000100, 0x1000000000, 0x8],
    [0x400044, 0x400000100, 0x800000000, 0x8], [0x400044, 0x400000100, 0x80000, 0x8],
    [0x480080, 0x8, 0x1000000000, 0x800800040], [0x480080, 0x1000000000, 0x8, 0x800044],
    [0x480080, 0x800000000, 0x8, 0x800044], [0x440080, 0x80000, 0x8, 0x800044],
    [0x480080, 0x800800040, 0x8, 0x1000000000], [0x480080, 0x800044, 0x1000000000, 0x8],
    [0x480080, 0x800044, 0x800000000, 0x8], [0x440080, 0x800044, 0x80000, 0x8],
    [0x2000040, 0x400200, 0x1000080, 0x800100], [0x200200, 0x1000040, 0x400100, 0x800080],
    [0x1000020, 0x200100, 0x800040, 0x400080], [0x100100, 0x800020, 0x200080, 0x400040],
    [0x800010, 0x100080, 0x400020, 0x200040], [0x1000040, 0x200200, 0x800080, 0x400100],
    [0x800020, 0x100100, 0x400040, 0x200080], [0x800008, 0x100080, 0x400020, 0x200040],
    [0x80100, 0x800020, 0x400040, 0x200080], [0x80080, 0x800008, 0x400020, 0x200040],
    [0x40, 0x400200, 0x1000080, 0x800100], [0x200000, 0x1000040, 0x800080, 0x400100],
    [0x80000, 0x200100, 0x800040, 0x400080], [0x8, 0x80100, 0x400040, 0x200080],
    [0x40000, 0x80080, 0x400008, 0x200040], [0x400200, 0x1000080, 0x800100, 0x100200020],
    [0x1000040, 0x400100, 0x800080, 0x100200020], [0x1000020, 0x800040, 0x400080, 0x100200020],
    [0x80080, 0x800020, 0x400040, 0x100200020], [0x800008, 0x80040, 0x400020, 0x100200020],
    [0x20, 0x1000040, 0x400100, 0x800080], [0x80000, 0x1000020, 0x800040, 0x400080],
    [0x8, 0x80080, 0x800020, 0x400040], [0x40000, 0x800008, 0x80040, 0x400020],
    [0x40, 0x400000, 0x1000080, 0x800100], [0x80000, 0x40, 0x400100, 0x800080],
    [0x8, 0x80000, 0x800040, 0x400080], [0x40000, 0x8, 0x80080, 0x400040],
    [0x4, 0x40000, 0x400008, 0x80040], [0x400000, 0x1000080, 0x800100, 0x100400020],
    [0x40, 0x800080, 0x400100, 0x100400020], [0x80000, 0x800040, 0x400080, 0x100400020],
    [0x8, 0x80080, 0x400040, 0x100400020], [0x40000, 0x80040, 0x400008, 0x100400020],
    [0x80000, 0x40, 0x800080, 0x400100], [0x4, 0x40000, 0x80040, 0x400008],
    [0x1000140, 0x400000, 0x80, 0x800100], [0x1000140, 0x80000, 0x400000, 0x800080],
    [0x1000140, 0x8, 0x80000, 0x400080], [0x1000140, 0x40000, 0x8, 0x80080],
    [0x1000108, 0x4, 0x40000, 0x80040], [0x40, 0x80, 0x800100, 0x100400040],
    [0x80000, 0x40, 0x800080, 0x100400040], [0x8, 0x80000, 0x800040, 0x100400040],
    [0x40000, 0x8, 0x80080, 0x100400040], [0x4, 0x8, 0x80040, 0x440040],
    [0x100400040, 0x40, 0x80, 0x800100], [0x100400040, 0x80000, 0x40, 0x800080],
    [0x100400040, 0x8, 0x80000, 0x800040], [0x100400040, 0x40000, 0x8, 0x80080],
    [0x440040, 0x4, 0x8, 0x80040], [0x100400040, 0x2000240, 0x80, 0x800000],
    [0x100400040, 0x2000240, 0x80000, 0x80], [0x100400040, 0x2000240, 0x8, 0x80000],
    [0x100400040, 0x2000208, 0x40000, 0x80000], [0x440040, 0x2000208, 0x4, 0x80000],
    [0x200400080, 0x80, 0x800000, 0x100800040], [0x200400080, 0x80000, 0x80, 0x100800040],
    [0x200400080, 0x8, 0x80000, 0x100800040], [0x440080, 0x8, 0x80000, 0x100800040],
    [0x440080, 0x8, 0x80000, 0x800044], [0x200400080, 0x100800040, 0x80, 0x800000],
    [0x200400080, 0x100800040, 0x80000, 0x80], [0x200400080, 0x100800040, 0x8, 0x80000],
    [0x440080, 0x100800040, 0x8, 0x80000], [0x440080, 0x800044, 0x8, 0x80000],
    [0x400200, 0x2000040, 0x800100, 0x1000001000080], [0x200200, 0x1000040, 0x400100, 0x1000000800080],
    [0x200100, 0x1000020, 0x400080, 0x1000000800040], [0x100100, 0x800020, 0x200080, 0x1000000400040],
    [0x100080, 0x800010, 0x200040, 0x1000000400020], [0x100080, 0x800008, 0x200040, 0x1000000400020],
    [0x80100, 0x800020, 0x200080, 0x1000000400040], [0x80080, 0x800008, 0x200040, 0x1000000400020],
    [0x40, 0x400200, 0x800100, 0x1000001000080], [0x200000, 0x1000040, 0x400100, 0x1000000800080],
    [0x80000, 0x200100, 0x400080, 0x1000000800040], [0x8, 0x80100, 0x200080, 0x1000000400040],
    [0x40000, 0x80040, 0x400008, 0x200020], [0x400200, 0x800100, 0x1000001000080, 0x100200020],
    [0x1000040, 0x400100, 0x1000000800080, 0x100200020], [0x1000020, 0x400080, 0x1000000800040, 0x100200020],
    [0x80080, 0x800020, 0x1000000400040, 0x100200020], [0x80040, 0x800008, 0x1000000400020, 0x100200020],
    [0x20, 0x1000040, 0x400100, 0x1000000800080], [0x80000, 0x1000020, 0x400080, 0x1000000800040],
    [0x8, 0x80080, 0x800020, 0x1000000400040], [0x40000, 0x80040, 0x800008, 0x1000000400020],
    [0x40, 0x400000, 0x800100, 0x1000001000080], [0x80000, 0x40, 0x400100, 0x1000000800080],
    [0x8, 0x80000, 0x400080, 0x1000000800040], [0x40000, 0x8, 0x80080, 0x1000000400040],
    [0x4, 0x40000, 0x80020, 0x400008], [0x400000, 0x800100, 0x1000001000080, 0x100400020],
    [0x40, 0x400100, 0x1000000800080, 0x100400020], [0x80000, 0x400080, 0x1000000800040, 0x100400020],
    [0x8, 0x80080, 0x1000000400040, 0x100400020], [0x40000, 0x80040, 0x400008, 0x1000000400020],
    [0x1000140, 0x400000, 0x800000, 0x1000001000080], [0x1000140, 0x80000, 0x400000, 0x1000000800080],
    [0x1000001000100, 0x8, 0x80000, 0x400040], [0x1000001000100, 0x40000, 0x8, 0x80040],
    [0x40, 0x800000, 0x1000001000080, 0x100400040], [0x80000, 0x40, 0x1000000800080, 0x100400040],
    [0x8, 0x80000, 0x1000000800040, 0x100400040], [0x40000, 0x8, 0x80040, 0x1000000400040],
    [0x100400040, 0x40, 0x800000, 0x1000001000080], [0x100400040, 0x80000, 0x40, 0x1000000800080],
    [0x100400040, 0x8, 0x80000, 0x1000000800040], [0x1000000400040, 0x40000, 0x8, 0x80040],
    [0x100400040, 0x2000240, 0x800000, 0x1000000000080], [0x100400040, 0x2000240, 0x80000, 0x1000000000080],
    [0x100400040, 0x1000002000200, 0x8, 0x80000], [0x1000000400040, 0x2000208, 0x40000, 0x80000],
    [0x100400080, 0x800000, 0x1000000000080, 0x1000800040], [0x100400080, 0x80000, 0x1000000000080, 0x1000800040],
    [0x100400080, 0x8, 0x80000, 0x1000000800040], [0x1000000400080, 0x8, 0x80000, 0x840040],
    [0x100400080, 0x1000800040, 0x800000, 0x1000000000080], [0x100400080, 0x1000800040, 0x80000, 0x1000000000080],
    [0x100400080, 0x1000000800040, 0x8, 0x80000], [0x1000000400080, 0x840040, 0x8, 0x80000],
    [0x2000040, 0x400200, 0x1000001000080, 0x2000000800100], [0x200200, 0x1000040, 0x1000000400100, 0x2000000800080],
    [0x1000020, 0x200100, 0x1000000800040, 0x2000000400080], [0x100100, 0x800020, 0x1000000200080, 0x2000000400040],
    [0x800010, 0x100080, 0x1000000400020, 0x2000000200040], [0x1000040, 0x200200, 0x1000000800080, 0x2000000400100],
    [0x800020, 0x100100, 0x1000000400040, 0x2000000200080], [0x800008, 0x100080, 0x1000000400020, 0x2000000200040],
    [0x80100, 0x800020, 0x1000000400040, 0x2000000200080], [0x80080, 0x800008, 0x1000000400020, 0x2000000200040],
    [0x40, 0x400200, 0x1000001000080, 0x2000000800100], [0x200000, 0x1000040, 0x1000000800080, 0x2000000400100],
    [0x80000, 0x200100, 0x1000000800040, 0x2000000400080], [0x8, 0x80100, 0x1000000400040, 0x2000000200080],
    [0x40000, 0x80040, 0x400008, 0x1000000200020], [0x400200, 0x1000001000080, 0x2000000800100, 0x100200020],
    [0x1000040, 0x1000000400100, 0x2000000800080, 0x100200020], [0x1000020, 0x1000000800040, 0x2000000400080, 0x100200020],
    [0x80100, 0x1000000400040, 0x2000000200080, 0x100200020], [0x80040, 0x800008, 0x1000000400020, 0x2000000200020],
    [0x20, 0x1000040, 0x1000000400100, 0x2000000800080], [0x80000, 0x1000020, 0x1000000800040, 0x2000000400080],
    [0x40, 0x400000, 0x1000001000080, 0x2000000800100], [0x80000, 0x40, 0x1000000400100, 0x2000000800080],
    [0x8, 0x80000, 0x1000000800040, 0x2000000400080], [0x40000, 0x8, 0x80080, 0x1000000200040],
    [0x400000, 0x1000001000080, 0x2000000800100, 0x100400020], [0x40, 0x1000000800080, 0x2000000400100, 0x100400020],
    [0x80000, 0x1000000800040, 0x2000000400080, 0x100400020], [0x80000, 0x40, 0x1000000800080, 0x2000000400100],
    [0x1000140, 0x400000, 0x1000000000080, 0x2000000800100], [0x1000140, 0x80000, 0x1000000000080, 0x2000000400100],
    [0x2000001000100, 0x8, 0x80000, 0x1000000400040], [0x40, 0x1000000000080, 0x2000000800100, 0x800400040],
    [0x80000, 0x1000000000080, 0x2000000400100, 0x800400040], [0x8, 0x80000, 0x1000000800040, 0x2000000400040],
    [0x800400040, 0x40, 0x1000000000080, 0x2000000800100], [0x800400040, 0x80000, 0x1000000000080, 0x2000000400100],
    [0x2000000400040, 0x8, 0x80000, 0x1000000800040], [0x800400040, 0x2000240, 0x1000000000080, 0x2000000800000],
    [0x800400040, 0x2000002000200, 0x80000, 0x1000000000080], [0x2000000400040, 0x1000002000200, 0x8, 0x80000],
    [0x1000400080, 0x1000000000080, 0x2000000800000, 0x800800040], [0x2000000400080, 0x80000, 0x1000000000080, 0x800800040],
    [0x2000000400080, 0x8, 0x80000, 0x1000000800040], [0x1000400080, 0x800800040, 0x1000000000080, 0x2000000800000],
    [0x2000000400080, 0x800800040, 0x80000, 0x1000000000080], [0x2000000400080, 0x1000000800040, 0x8, 0x80000],
    [0x400200, 0x1000002000040, 0x2000000800100, 0x4000001000080], [0x200200, 0x1000001000040, 0x2000000400100, 0x4000000800080],
    [0x200100, 0x1000001000020, 0x2000000400080, 0x4000000800040], [0x100100, 0x1000000800020, 0x2000000200080, 0x4000000400040],
    [0x100080, 0x1000000800010, 0x2000000200040, 0x4000000400020], [0x80080, 0x1000000400010, 0x2000000100040, 0x4000000200020],
    [0x80100, 0x1000000800020, 0x2000000200080, 0x4000000400040], [0x80040, 0x800008, 0x1000000400010, 0x2000000200020],
    [0x400000, 0x1000002000040, 0x2000000800100, 0x4000001000080], [0x200000, 0x1000001000040, 0x2000000400100, 0x4000000800080],
    [0x80000, 0x200080, 0x1000000800020, 0x2000000400040], [0x8, 0x80080, 0x1000000400020, 0x2000000200040],
    [0x40000, 0x80020, 0x400008, 0x1000000200010], [0x1000002000040, 0x2000000800100, 0x4000001000080, 0x100200020],
    [0x1000001000040, 0x2000000400100, 0x4000000800080, 0x100200020], [0x1000001000020, 0x2000000400080, 0x4000000800040, 0x100200020],
    [0x80080, 0x1000000800020, 0x2000000400040, 0x4000000200020], [0x20, 0x1000001000040, 0x2000000400100, 0x4000000800080],
    [0x80000, 0x1000001000020, 0x2000000400080, 0x4000000800040], [0x8, 0x80080, 0x1000000800020, 0x2000000400040],
    [0x400000, 0x1000000000040, 0x2000000800100, 0x4000001000080], [0x80000, 0x1000000000040, 0x2000000400100, 0x4000000800080],
    [0x8, 0x80000, 0x1000000800020, 0x2000000400040], [0x40000, 0x8, 0x80040, 0x1000000400020],
    [0x1000000000040, 0x2000000800100, 0x4000001000080, 0x400400020], [0x1000000000040, 0x2000000400100, 0x4000000800080, 0x400400020],
    [0x80000, 0x1000000800040, 0x2000000400080, 0x4000000400020], [0x8, 0x80080, 0x1000000400040, 0x2000000400020],
    [0x4000001000100, 0x400000, 0x1000000000040, 0x2000000800080], [0x4000001000100, 0x80000, 0x1000000000040, 0x2000000400080],
    [0x1000000000040, 0x2000000800000, 0x4000001000080, 0x400400040], [0x80000, 0x1000000000040, 0x2000000800080, 0x4000000400040],
    [0x400400040, 0x1000000000040, 0x2000000800000, 0x4000001000080], [0x4000000400040, 0x80000, 0x1000000000040, 0x2000000800080],
    [0x400400040, 0x4000002000200, 0x1000000000040, 0x2000000800000], [0x4000000400040, 0x2000002000200, 0x80000, 0x1000000000040],
    [0x400400080, 0x1000000000080, 0x2000000800000, 0x4000000800040], [0x4000000400080, 0x80000, 0x1000000000080, 0x2000000800040],
    [0x400400080, 0x4000000800040, 0x1000000000080, 0x2000000800000], [0x4000000400080, 0x2000000800040, 0x80000, 0x1000000000080],
    [0x400000, 0x1000080, 0x800100, 0x400020], [0x40, 0x800080, 0x400100, 0x400020],
    [0x80000, 0x800040, 0x400080, 0x400020], [0x400040, 0x400000, 0x80, 0x800100],
    [0x400040, 0x80000, 0x400000, 0x800080], [0x400040, 0x8, 0x80000, 0x400080],
    [0x400040, 0x40000, 0x8, 0x80080], [0x400008, 0x4, 0x40000, 0x80040],
    [0x40, 0x80, 0x800100, 0x400040], [0x80000, 0x40, 0x800080, 0x400040],
    [0x8, 0x80000, 0x800040, 0x400040], [0x400040, 0x40, 0x80, 0x800100],
    [0x400040, 0x80000, 0x40, 0x800080], [0x400040, 0x8, 0x80000, 0x800040],
    [0x400040, 0x1000040, 0x80, 0x800000], [0x400040, 0x1000040, 0x80000, 0x80],
    [0x400040, 0x1000040, 0x8, 0x80000], [0x100400040, 0x1000008, 0x40000, 0x80000],
    [0x440040, 0x1000008, 0x4, 0x80000], [0x400080, 0x80, 0x800000, 0x800040],
    [0x400080, 0x80000, 0x80, 0x800040], [0x400080, 0x8, 0x80000, 0x800040],
    [0x400080, 0x800040, 0x80, 0x800000], [0x400080, 0x800040, 0x80000, 0x80],
    [0x400080, 0x800040, 0x8, 0x80000], [0x2000020, 0x400100, 0x1000040, 0x800080],
    [0x200100, 0x1000020, 0x400080, 0x840040], [0x100100, 0x800020, 0x200080, 0x400044],
    [0x100080, 0x800010, 0x200040, 0x420020], [0x100100, 0x800020, 0x200080, 0x440040],
    [0x100080, 0x800008, 0x200040, 0x420020], [0x200200, 0x400100, 0x1000040, 0x800080],
    [0x80100, 0x800020, 0x200080, 0x440040], [0x80080, 0x800008, 0x200040, 0x420020],
    [0x20, 0x400100, 0x1000040, 0x800080], [0x80000, 0x1000020, 0x400080, 0x840040],
    [0x8, 0x80080, 0x800020, 0x440040], [0x40000, 0x80040, 0x800008, 0x420020],
    [0x400100, 0x1000040, 0x800080, 0x100200020], [0x1000020, 0x400080, 0x840040, 0x100200020],
    [0x80080, 0x800020, 0x400044, 0x100200020], [0x80040, 0x800008, 0x420020, 0x100200020],
    [0x8, 0x80080, 0x800020, 0x400044], [0x80000, 0x20, 0x1000040, 0x800080],
    [0x8, 0x80000, 0x1000020, 0x800040], [0x8, 0x80000, 0x1000020, 0x840040],
    [0x40000, 0x8, 0x80040, 0x400020], [0x40, 0x400100, 0x800080, 0x400020],
    [0x80000, 0x400080, 0x840040, 0x400020], [0x8, 0x80080, 0x440040, 0x100400020],
    [0x8, 0x80080, 0x440040, 0x420020], [0x8, 0x80000, 0x400080, 0x840040],
    [0x4, 0x8, 0x80080, 0x440040], [0x400040, 0x8, 0x80000, 0x840040],
    [0x8, 0x80000, 0x840040, 0x400040], [0x8, 0x80000, 0x800044, 0x440040],
    [0x440040, 0x8, 0x80000, 0x800044], [0x400040, 0x1000040, 0x80000, 0x800000],
    [0x400040, 0x1040040, 0x8, 0x80000], [0x440040, 0x1000044, 0x8, 0x80000],
    [0x400080, 0x80000, 0x800000, 0x800040], [0x400080, 0x8, 0x80000, 0x840040],
    [0x400080, 0x800040, 0x80000, 0x800000], [0x400080, 0x840040, 0x8, 0x80000],
    [0x1000020, 0x200100, 0x800040, 0x440080], [0x1000020, 0x200100, 0x800044, 0x440080],
    [0x100100, 0x800020, 0x400044, 0x220080], [0x800010, 0x100080, 0x400022, 0x220040],
    [0x100200, 0x800040, 0x200100, 0x440080], [0x1000020, 0x200100, 0x400084, 0x840040],
    [0x800020, 0x100100, 0x200084, 0x420040], [0x800008, 0x100080, 0x200042, 0x420020],
    [0x1000020, 0x800040, 0x200100, 0x440080], [0x80100, 0x800020, 0x200084, 0x420040],
    [0x80080, 0x800008, 0x200042, 0x420020], [0x80000, 0x800040, 0x200100, 0x440080],
    [0x80000, 0x200100, 0x400084, 0x840040], [0x8, 0x80100, 0x200084, 0x420040],
    [0x40000, 0x80040, 0x400008, 0x200022], [0x1000020, 0x800040, 0x440080, 0x100200020],
    [0x1000020, 0x800044, 0x440080, 0x100200020], [0x80100, 0x240080, 0x420040, 0x100200020],
    [0x80080, 0x440040, 0x800022, 0x220020], [0x80000, 0x1000020, 0x800040, 0x440080],
    [0x80000, 0x1000020, 0x800044, 0x440080], [0x8, 0x80100, 0x240080, 0x420040],
    [0x8, 0x80080, 0x440040, 0x800022], [0x8, 0x80000, 0x800040, 0x440080],
    [0x8, 0x80000, 0x800044, 0x440080], [0x4, 0x8, 0x80080, 0x240040],
    [0x4, 0x8, 0x80040, 0x440020], [0x80000, 0x800040, 0x440080, 0x400020],
    [0x80000, 0x400084, 0x840040, 0x400020], [0x80000, 0x400084, 0x840040, 0x100400020],
    [0x80000, 0x400084, 0x840040, 0x400022], [0x8, 0x80000, 0x400084, 0x840040],
    [0x400040, 0x8, 0x80000, 0x440080], [0x440040, 0x8, 0x80000, 0x400044],
    [0x8, 0x80000, 0x440080, 0x400040], [0x440080, 0x8, 0x80000, 0x800040],
    [0x440080, 0x800040, 0x8, 0x80000], [0x200100, 0x1020020, 0x800044, 0x440080],
    [0x100100, 0x800022, 0x220080, 0x400044], [0x100080, 0x810010, 0x400022, 0x220040],
    [0x100100, 0x820020, 0x200082, 0x440040], [0x80080, 0x410010, 0x100042, 0x220020],
    [0x80100, 0x820020, 0x200082, 0x440040], [0x80080, 0x820010, 0x440020, 0x200042],
    [0x80000, 0x1000020, 0x400084, 0x840040], [0x80000, 0x1020020, 0x800044, 0x440080],
    [0x8, 0x80080, 0x420020, 0x200042], [0x8, 0x80040, 0x420010, 0x240020],
    [0x1020020, 0x800044, 0x440080, 0x100200020], [0x1000022, 0x440080, 0x800044, 0x220020],
    [0x1000022, 0x800044, 0x440080, 0x220020], [0x80000, 0x1000022, 0x440080, 0x800044],
    [0x80000, 0x1000022, 0x800044, 0x440080], [0x8, 0x80000, 0x820020, 0x400044],
    [0x8, 0x80000, 0x800022, 0x440040], [0x8, 0x80000, 0x800022, 0x400044],
    [0x80000, 0x400084, 0x820040, 0x440020], [0x8, 0x80000, 0x400084, 0x820040],
    [0x400044, 0x8, 0x80000, 0x420040], [0x400044, 0x8, 0x80000, 0x440040],
    [0x8, 0x80000, 0x820040, 0x400044], [0x440040, 0x8, 0x80000, 0x820040],
    [0x440040, 0x1020040, 0x8, 0x80000], [0x440080, 0x8, 0x80000, 0x820040],
];
/// Packed `(n01: 6b) | (n2: 9b << 6) | (n3: 9b << 15)` for the 19 GFX10.3 RB+ XOR/MSAA tables.
#[rustfmt::skip]
const XOR_PATINFO: [[u32; 75]; 19] = [
    // 0: GFX10_SW_4K_S_X_RBPLUS_PATINFO
    [
        0x000000, 0x000041, 0x000082, 0x0000c3, 0x000104, 0x000140, 0x000181, 0x0001c2, 0x000203, 0x000244, 0x000280, 0x0002c1, 0x000302, 0x000343, 0x000384,
        0x0003c0, 0x000401, 0x000442, 0x000483, 0x0004c4, 0x000500, 0x000541, 0x000582, 0x0005c3, 0x000604, 0x000640, 0x000681, 0x0006c2, 0x000703, 0x000744,
        0x000780, 0x0007c1, 0x000802, 0x000843, 0x000884, 0x0008c0, 0x000901, 0x000942, 0x000983, 0x0009c4, 0x000a00, 0x000a41, 0x000a82, 0x000ac3, 0x000b04,
        0x000b40, 0x000b81, 0x000bc2, 0x000c03, 0x000c44, 0x000c80, 0x000cc1, 0x000d02, 0x000d43, 0x000d84, 0x000dc0, 0x000e01, 0x000e42, 0x000e83, 0x000ec4,
        0x000f00, 0x000f41, 0x000f82, 0x000fc3, 0x001004, 0x000c80, 0x000cc1, 0x000d02, 0x000d43, 0x000d84, 0x000dc0, 0x000e01, 0x000e42, 0x000e83, 0x000ec4,
    ],
    // 1: GFX10_SW_4K_D_X_RBPLUS_PATINFO
    [
        0x000005, 0x000041, 0x000086, 0x0000c7, 0x000108, 0x000145, 0x000181, 0x0001c6, 0x000207, 0x000248, 0x000285, 0x0002c1, 0x000306, 0x000347, 0x000388,
        0x0003c5, 0x000401, 0x000446, 0x000487, 0x0004c8, 0x000505, 0x000541, 0x000586, 0x0005c7, 0x000608, 0x000645, 0x000681, 0x0006c6, 0x000707, 0x000748,
        0x000785, 0x0007c1, 0x000806, 0x000847, 0x000888, 0x0008c5, 0x000901, 0x000946, 0x000987, 0x0009c8, 0x000a05, 0x000a41, 0x000a86, 0x000ac7, 0x000b08,
        0x000b45, 0x000b81, 0x000bc6, 0x000c07, 0x000c48, 0x000c85, 0x000cc1, 0x000d06, 0x000d47, 0x000d88, 0x000dc5, 0x000e01, 0x000e46, 0x000e87, 0x000ec8,
        0x000f05, 0x000f41, 0x000f86, 0x000fc7, 0x001008, 0x000c85, 0x000cc1, 0x000d06, 0x000d47, 0x000d88, 0x000dc5, 0x000e01, 0x000e46, 0x000e87, 0x000ec8,
    ],
    // 2: GFX10_SW_4K_S3_X_RBPLUS_PATINFO
    [
        0x001049, 0x00108a, 0x0010cb, 0x00110c, 0x00114d, 0x001189, 0x0011ca, 0x00120b, 0x00124c, 0x00128d, 0x0012c9, 0x00130a, 0x00134b, 0x00138c, 0x0013cd,
        0x001409, 0x00144a, 0x00148b, 0x0014cc, 0x00150d, 0x0012c9, 0x00130a, 0x00134b, 0x00138c, 0x0013cd, 0x001409, 0x00144a, 0x00148b, 0x0014cc, 0x00150d,
        0x001549, 0x00158a, 0x0015cb, 0x00160c, 0x00164d, 0x001409, 0x00144a, 0x00148b, 0x0014cc, 0x00150d, 0x001549, 0x00158a, 0x0015cb, 0x00160c, 0x00164d,
        0x001549, 0x00158a, 0x0015cb, 0x00160c, 0x00164d, 0x001549, 0x00158a, 0x0015cb, 0x00160c, 0x00164d, 0x001549, 0x00158a, 0x0015cb, 0x00160c, 0x00164d,
        0x001549, 0x00158a, 0x0015cb, 0x00160c, 0x00164d, 0x001549, 0x00158a, 0x0015cb, 0x00160c, 0x00164d, 0x001549, 0x00158a, 0x0015cb, 0x00160c, 0x00164d,
    ],
    // 3: GFX10_SW_64K_S_X_RBPLUS_PATINFO
    [
        0x008000, 0x010041, 0x018082, 0x0200c3, 0x028104, 0x008140, 0x010181, 0x0181c2, 0x020203, 0x028244, 0x008280, 0x0102c1, 0x018302, 0x020343, 0x028384,
        0x0083c0, 0x010401, 0x018442, 0x020483, 0x0284c4, 0x008500, 0x010541, 0x018582, 0x0205c3, 0x028604, 0x008640, 0x010681, 0x0186c2, 0x020703, 0x028744,
        0x008780, 0x0107c1, 0x018802, 0x020843, 0x028884, 0x0088c0, 0x010901, 0x018942, 0x020983, 0x0289c4, 0x008a00, 0x010a41, 0x018a82, 0x020ac3, 0x028b04,
        0x031680, 0x0396c1, 0x041702, 0x049743, 0x051784, 0x008c80, 0x010cc1, 0x018d02, 0x020d43, 0x028d84, 0x0317c0, 0x039801, 0x041842, 0x049883, 0x0518c4,
        0x059900, 0x061941, 0x069982, 0x0719c3, 0x079a04, 0x031a40, 0x039a81, 0x041ac2, 0x049b03, 0x051b44, 0x059b80, 0x061bc1, 0x069c02, 0x071c43, 0x079c84,
    ],
    // 4: GFX10_SW_64K_D_X_RBPLUS_PATINFO
    [
        0x008005, 0x010041, 0x018086, 0x0200c7, 0x028108, 0x008145, 0x010181, 0x0181c6, 0x020207, 0x028248, 0x008285, 0x0102c1, 0x018306, 0x020347, 0x028388,
        0x0083c5, 0x010401, 0x018446, 0x020487, 0x0284c8, 0x008505, 0x010541, 0x018586, 0x0205c7, 0x028608, 0x008645, 0x010681, 0x0186c6, 0x020707, 0x028748,
        0x008785, 0x0107c1, 0x018806, 0x020847, 0x028888, 0x0088c5, 0x010901, 0x018946, 0x020987, 0x0289c8, 0x008a05, 0x010a41, 0x018a86, 0x020ac7, 0x028b08,
        0x031685, 0x0396c1, 0x041706, 0x049747, 0x051788, 0x008c85, 0x010cc1, 0x018d06, 0x020d47, 0x028d88, 0x0317c5, 0x039801, 0x041846, 0x049887, 0x0518c8,
        0x059905, 0x061941, 0x069986, 0x0719c7, 0x079a08, 0x031a45, 0x039a81, 0x041ac6, 0x049b07, 0x051b48, 0x059b85, 0x061bc1, 0x069c06, 0x071c47, 0x079c88,
    ],
    // 5: GFX10_SW_64K_S_T_RBPLUS_PATINFO
    [
        0x008000, 0x010041, 0x018082, 0x0200c3, 0x028104, 0x009cc0, 0x011d01, 0x019d42, 0x021d83, 0x029dc4, 0x009e00, 0x011e41, 0x019e82, 0x021ec3, 0x029f04,
        0x009f40, 0x011f81, 0x019fc2, 0x022003, 0x02a044, 0x009e00, 0x011e41, 0x019e82, 0x021ec3, 0x029f04, 0x009f40, 0x011f81, 0x019fc2, 0x022003, 0x02a044,
        0x00a080, 0x0120c1, 0x01a102, 0x022143, 0x02a184, 0x009f40, 0x011f81, 0x019fc2, 0x022003, 0x02a044, 0x00a080, 0x0120c1, 0x01a102, 0x022143, 0x02a184,
        0x0821c0, 0x08a201, 0x092242, 0x09a283, 0x0a22c4, 0x00a080, 0x0120c1, 0x01a102, 0x022143, 0x02a184, 0x0821c0, 0x08a201, 0x092242, 0x09a283, 0x0a22c4,
        0x0a8000, 0x0b0041, 0x0b8082, 0x0c00c3, 0x0c8104, 0x0821c0, 0x08a201, 0x092242, 0x09a283, 0x0a22c4, 0x0a8000, 0x0b0041, 0x0b8082, 0x0c00c3, 0x0c8104,
    ],
    // 6: GFX10_SW_64K_D_T_RBPLUS_PATINFO
    [
        0x008005, 0x010041, 0x018086, 0x0200c7, 0x028108, 0x009cc5, 0x011d01, 0x019d46, 0x021d87, 0x029dc8, 0x009e05, 0x011e41, 0x019e86, 0x021ec7, 0x029f08,
        0x009f45, 0x011f81, 0x019fc6, 0x022007, 0x02a048, 0x009e05, 0x011e41, 0x019e86, 0x021ec7, 0x029f08, 0x009f45, 0x011f81, 0x019fc6, 0x022007, 0x02a048,
        0x00a085, 0x0120c1, 0x01a106, 0x022147, 0x02a188, 0x009f45, 0x011f81, 0x019fc6, 0x022007, 0x02a048, 0x00a085, 0x0120c1, 0x01a106, 0x022147, 0x02a188,
        0x0821c5, 0x08a201, 0x092246, 0x09a287, 0x0a22c8, 0x00a085, 0x0120c1, 0x01a106, 0x022147, 0x02a188, 0x0821c5, 0x08a201, 0x092246, 0x09a287, 0x0a22c8,
        0x0a8005, 0x0b0041, 0x0b8086, 0x0c00c7, 0x0c8108, 0x0821c5, 0x08a201, 0x092246, 0x09a287, 0x0a22c8, 0x0a8005, 0x0b0041, 0x0b8086, 0x0c00c7, 0x0c8108,
    ],
    // 7: GFX10_SW_64K_S3_X_RBPLUS_PATINFO
    [
        0x0d1049, 0x0d908a, 0x0e10cb, 0x0e910c, 0x0f114d, 0x0d1189, 0x0d91ca, 0x0e120b, 0x0e924c, 0x0f128d, 0x0d12c9, 0x0d930a, 0x0e134b, 0x0e938c, 0x0f13cd,
        0x0d1409, 0x0d944a, 0x0e148b, 0x0e94cc, 0x0f150d, 0x0d12c9, 0x0d930a, 0x0e134b, 0x0e938c, 0x0f13cd, 0x0d1409, 0x0d944a, 0x0e148b, 0x0e94cc, 0x0f150d,
        0x0d1549, 0x0d958a, 0x0e15cb, 0x0e960c, 0x0f164d, 0x0d1409, 0x0d944a, 0x0e148b, 0x0e94cc, 0x0f150d, 0x0d1549, 0x0d958a, 0x0e15cb, 0x0e960c, 0x0f164d,
        0x0fa309, 0x10234a, 0x10a38b, 0x1123cc, 0x11a40d, 0x0d1549, 0x0d958a, 0x0e15cb, 0x0e960c, 0x0f164d, 0x0fa309, 0x10234a, 0x10a38b, 0x1123cc, 0x11a40d,
        0x122449, 0x12a48a, 0x1324cb, 0x13a50c, 0x14254d, 0x0fa309, 0x10234a, 0x10a38b, 0x1123cc, 0x11a40d, 0x122449, 0x12a48a, 0x1324cb, 0x13a50c, 0x14254d,
    ],
    // 8: GFX10_SW_64K_S3_T_RBPLUS_PATINFO
    [
        0x0d1049, 0x0d908a, 0x0e10cb, 0x0e910c, 0x0f114d, 0x0d1189, 0x0d91ca, 0x0e120b, 0x0e924c, 0x0f128d, 0x0d12c9, 0x0d930a, 0x0e134b, 0x0e938c, 0x0f13cd,
        0x0d2589, 0x0da5ca, 0x0e260b, 0x0ea64c, 0x0f268d, 0x0d12c9, 0x0d930a, 0x0e134b, 0x0e938c, 0x0f13cd, 0x0d2589, 0x0da5ca, 0x0e260b, 0x0ea64c, 0x0f268d,
        0x0d26c9, 0x0da70a, 0x0e274b, 0x0ea78c, 0x0f27cd, 0x0d2589, 0x0da5ca, 0x0e260b, 0x0ea64c, 0x0f268d, 0x0d26c9, 0x0da70a, 0x0e274b, 0x0ea78c, 0x0f27cd,
        0x0fa809, 0x10284a, 0x10a88b, 0x1128cc, 0x11a90d, 0x0d26c9, 0x0da70a, 0x0e274b, 0x0ea78c, 0x0f27cd, 0x0fa809, 0x10284a, 0x10a88b, 0x1128cc, 0x11a90d,
        0x149049, 0x15108a, 0x1590cb, 0x16110c, 0x16914d, 0x0fa809, 0x10284a, 0x10a88b, 0x1128cc, 0x11a90d, 0x149049, 0x15108a, 0x1590cb, 0x16110c, 0x16914d,
    ],
    // 9: GFX10_SW_64K_D3_X_RBPLUS_PATINFO
    [
        0x0d104e, 0x0d908f, 0x0e10d0, 0x0e9111, 0x0f1152, 0x17294e, 0x17a94f, 0x182990, 0x0f29d1, 0x0f2a12, 0x18aa4e, 0x192a4f, 0x19aa90, 0x1a2ad1, 0x1a2b12,
        0x18ab4e, 0x192b4f, 0x19ab90, 0x1a2bd1, 0x1a2c12, 0x1aac4e, 0x1b2c8f, 0x1bacd0, 0x1c2d11, 0x1cad52, 0x1d2d8e, 0x192dcf, 0x19ae10, 0x1a2e51, 0x1a2e92,
        0x1daece, 0x192f0f, 0x19af50, 0x1a2f91, 0x1a2fd2, 0x1e300e, 0x1eb00f, 0x1f3010, 0x1fb051, 0x1fb092, 0x1d30ce, 0x19310f, 0x19b150, 0x1a3191, 0x1a31d2,
        0x2030ce, 0x20b20f, 0x213210, 0x21b251, 0x21b292, 0x2232ce, 0x22b30f, 0x233350, 0x23b391, 0x23b3d2, 0x2432ce, 0x24b30f, 0x253350, 0x25b391, 0x25b3d2,
        0x2632ce, 0x26b40f, 0x273410, 0x27b451, 0x27b492, 0x2834ce, 0x28b50f, 0x293550, 0x29b591, 0x29b5d2, 0x2a34ce, 0x2ab50f, 0x2b3550, 0x2bb591, 0x2bb5d2,
    ],
    // 10: GFX10_SW_64K_R_X_1xaa_RBPLUS_PATINFO
    [
        0x2c3600, 0x2cb641, 0x2d3686, 0x2db6c7, 0x2e3708, 0x2c3740, 0x2eb781, 0x2d37c6, 0x2f3807, 0x2fb848, 0x2c3880, 0x2eb8c1, 0x2d3906, 0x303947, 0x30b988,
        0x3139c0, 0x31ba01, 0x323a46, 0x32ba87, 0x333ac8, 0x33bb00, 0x343b41, 0x34bb86, 0x353bc7, 0x35bc08, 0x313c40, 0x363c81, 0x36bcc6, 0x373d07, 0x37bd48,
        0x383d80, 0x38bd81, 0x393d86, 0x39bd87, 0x3a3d88, 0x3abdc0, 0x3b3e01, 0x3bbe46, 0x3c3e87, 0x3cbec8, 0x383f00, 0x3d3f01, 0x393f06, 0x39bf07, 0x3dbf08,
        0x3e3f00, 0x3ebf01, 0x3f3f06, 0x3fbf07, 0x403f08, 0x40bf40, 0x413f41, 0x41bf46, 0x423f47, 0x42bf88, 0x433f40, 0x43bf41, 0x443f46, 0x44bf47, 0x453f88,
        0x45bf40, 0x463f41, 0x46bf46, 0x473f47, 0x47bf88, 0x483fc0, 0x48bfc1, 0x493fc6, 0x49c007, 0x4a4048, 0x4abfc0, 0x4b3fc1, 0x4bbfc6, 0x4c4007, 0x4cc048,
    ],
    // 11: GFX10_SW_64K_R_X_2xaa_RBPLUS_PATINFO
    [
        0x4d4080, 0x4db641, 0x4e40c6, 0x4eb6c7, 0x4f4108, 0x4d3740, 0x4db781, 0x4e37c6, 0x4eb807, 0x4fb848, 0x4d3880, 0x4db8c1, 0x4e3906, 0x503947, 0x50b988,
        0x5139c0, 0x51ba01, 0x523a46, 0x52ba87, 0x534148, 0x53bb00, 0x543b41, 0x54bb86, 0x553bc7, 0x55bc08, 0x513c40, 0x563c81, 0x56bcc6, 0x573d07, 0x57bd48,
        0x583d80, 0x58bd81, 0x593d86, 0x59bd87, 0x5a4188, 0x5abdc0, 0x5b3e01, 0x5bbe46, 0x5c3e87, 0x5cc1c8, 0x583f00, 0x58bf01, 0x593f06, 0x59bf07, 0x3dc208,
        0x5d3f00, 0x5dbf01, 0x5e3f06, 0x5ebf07, 0x404208, 0x5f3f40, 0x5fbf41, 0x603f46, 0x60bf87, 0x42c248, 0x613f40, 0x61bf41, 0x623f46, 0x62bf87, 0x454248,
        0x633f40, 0x63bf41, 0x643f46, 0x64bf87, 0x47c248, 0x654000, 0x65c001, 0x664006, 0x66c047, 0x4a4288, 0x674000, 0x67c001, 0x684006, 0x68c047, 0x4cc288,
    ],
    // 12: GFX10_SW_64K_R_X_4xaa_RBPLUS_PATINFO
    [
        0x693600, 0x69b641, 0x6a3686, 0x6ab6c7, 0x6b3708, 0x693740, 0x6bb781, 0x6a37c6, 0x6c3807, 0x6cb848, 0x693880, 0x6bb8c1, 0x6a3906, 0x6d3947, 0x6db988,
        0x6e39c0, 0x6eba01, 0x6f3a46, 0x6fba87, 0x7042c8, 0x70bb00, 0x713b41, 0x71bb86, 0x723bc7, 0x72c308, 0x6e3c40, 0x733c81, 0x73bcc6, 0x6fbd07, 0x57c348,
        0x743d80, 0x74bd81, 0x753d86, 0x75c387, 0x5a43c8, 0x763dc0, 0x76be01, 0x773e46, 0x5c4407, 0x5cc448, 0x743f00, 0x77bf01, 0x753f06, 0x59c487, 0x3dc4c8,
        0x783f00, 0x78bf01, 0x793f06, 0x5ec487, 0x4044c8, 0x79bf80, 0x7a3f81, 0x7abf86, 0x60c507, 0x42c548, 0x7b3f80, 0x7bbf81, 0x7c3f86, 0x62c507, 0x454548,
        0x7cbf80, 0x7d3f81, 0x7dbf86, 0x64c507, 0x47c548, 0x7e4040, 0x7ec041, 0x7f4046, 0x66c587, 0x4a45c8, 0x7fc040, 0x804041, 0x80c046, 0x68c587, 0x4cc5c8,
    ],
    // 13: GFX10_SW_64K_R_X_8xaa_RBPLUS_PATINFO
    [
        0x814080, 0x81b641, 0x8240c6, 0x82b6c7, 0x834108, 0x813740, 0x81b781, 0x8237c6, 0x82b807, 0x83c608, 0x813880, 0x81b8c1, 0x823906, 0x843947, 0x84c648,
        0x8539c0, 0x85ba01, 0x864686, 0x86c6c7, 0x874708, 0x87c740, 0x883b41, 0x88bb86, 0x894787, 0x72c7c8, 0x853c40, 0x89bc81, 0x8a3cc6, 0x8ac807, 0x57c848,
        0x8b3d80, 0x8bbd81, 0x8c4886, 0x8cc8c7, 0x5a4908, 0x8d4940, 0x8dc981, 0x8e49c6, 0x8eca07, 0x5cca48, 0x8b4a80, 0x8bca81, 0x754ac6, 0x59cb07, 0x3dcb48,
        0x8f4a80, 0x8fca81, 0x794ac6, 0x5ecb07, 0x404b48, 0x904b80, 0x90cbc1, 0x7acc06, 0x60cc47, 0x42cc88, 0x914b80, 0x91cbc1, 0x7c4c06, 0x62cc47, 0x454c88,
        0x924b80, 0x92cbc1, 0x7dcc06, 0x64cc47, 0x47cc88, 0x934cc0, 0x93cd01, 0x7f4d46, 0x66cd87, 0x4a4dc8, 0x944cc0, 0x94cd01, 0x80cd46, 0x68cd87, 0x4ccdc8,
    ],
    // 14: GFX10_SW_64K_Z_X_1xaa_RBPLUS_PATINFO
    [
        0x2c3613, 0x2cb654, 0x2d3695, 0x2db6d6, 0x2e3708, 0x2c3753, 0x2eb794, 0x2d37d5, 0x2f3816, 0x2fb848, 0x2c3893, 0x2eb8d4, 0x2d3915, 0x303956, 0x30b988,
        0x314e13, 0x31ce54, 0x324e95, 0x32ced6, 0x334f08, 0x33bb13, 0x343b54, 0x34bb95, 0x353bd6, 0x35bc08, 0x313c53, 0x363c94, 0x36bcd5, 0x373d16, 0x37bd48,
        0x384f53, 0x38cf54, 0x394f55, 0x39cf56, 0x3a4f48, 0x954f93, 0x95c994, 0x9649d5, 0x3c3e96, 0x3cbec8, 0x384fd3, 0x3d4fd4, 0x394fd5, 0x39bf16, 0x3dbf08,
        0x96cfd3, 0x974fd4, 0x97cfd5, 0x983f16, 0x98bf08, 0x995013, 0x99d014, 0x9a5015, 0x423f56, 0x42bf88, 0x9ad013, 0x9b5014, 0x9bd015, 0x44bf56, 0x453f88,
        0x9c5013, 0x9cd014, 0x9d5015, 0x9dbf56, 0x9e3f88, 0x9ed053, 0x9f5054, 0x9fd055, 0x49c016, 0x4a4048, 0xa05053, 0xa0d054, 0xa15055, 0x4c4016, 0x4cc048,
    ],
    // 15: GFX10_SW_64K_Z_X_2xaa_RBPLUS_PATINFO
    [
        0xa1d097, 0x2d3698, 0xa240d9, 0xa2b6da, 0xa3411b, 0xa1d0d7, 0x2d37d8, 0xa237d9, 0xa3d11a, 0xa4385b, 0xa4b8d7, 0x2d3918, 0xa23919, 0xa5515a, 0xa5b99b,
        0xa64e57, 0x36ce98, 0xa6ce99, 0xa74f1a, 0xa7cf1b, 0xa83b57, 0x34bb98, 0xa8bb99, 0xa93bda, 0xa9bc1b, 0xa63c97, 0x36bcd8, 0xa6bcd9, 0xaa3d1a, 0xa7bd5b,
        0xaacf57, 0xab4f58, 0xabcf59, 0xac519a, 0x5a51db, 0xacc997, 0x9649d8, 0xad49d9, 0xadbeda, 0xae41db, 0x38cfd7, 0x394fd8, 0xaecfd9, 0xaf3f1a, 0xaf521b,
        0x9b4fd7, 0x9bcfd8, 0xafcfd9, 0x453f1a, 0x45521b, 0x99d017, 0x9a5018, 0xb05019, 0xb0bf9a, 0xb0d25b, 0x9b5017, 0x9bd018, 0xafd019, 0xb13f9a, 0xb1525b,
        0xb1d017, 0x9d5018, 0xb25019, 0xb2bf9a, 0xb2d25b, 0xb35057, 0x9fd058, 0xb3d059, 0x4a405a, 0x4a529b, 0xb45057, 0xa15058, 0xb4d059, 0x4cc05a, 0x4cd29b,
    ],
    // 16: GFX10_SW_64K_Z_X_4xaa_RBPLUS_PATINFO
    [
        0x2d369c, 0xb5369d, 0xb5b69e, 0xb636df, 0xb6b720, 0x2d37dc, 0xb752dd, 0xb7b7de, 0xb8381f, 0xb8b860, 0x2d391c, 0xb9391d, 0xb7b91e, 0xb9b95f, 0xba39a0,
        0x324e9c, 0xbace9d, 0xbb4e9e, 0xbbcedf, 0xbc5320, 0x34bb9c, 0xbcbb9d, 0xbd3b9e, 0xbdd35f, 0xbe53a0, 0x36bcdc, 0xbebcdd, 0xbf3cde, 0xbfbd5f, 0xc053e0,
        0x394f5c, 0xc0cf5d, 0xc14f5e, 0xc1d1df, 0xc25420, 0x9649dc, 0xc2c9dd, 0xc349de, 0xc3d45f, 0xc454a0, 0x394fdc, 0xc0cfdd, 0xc4cfde, 0xc4d4df, 0xc4d520,
        0x97cfdc, 0xc54fdd, 0xc5cfde, 0xc5d4df, 0xc5d520, 0x9a501c, 0xc6501d, 0xb0d01e, 0xb0d55f, 0xb0d5a0, 0x9bd01c, 0xc5501d, 0xb1501e, 0xb1555f, 0xb155a0,
        0x9d501c, 0xb2501d, 0xb2d01e, 0xb2d55f, 0xb2d5a0, 0x9fd05c, 0xc6d05d, 0x4a505e, 0x4a55df, 0x4a5620, 0xa1505c, 0xc7505d, 0x4cd05e, 0x4cd5df, 0x4cd620,
    ],
    // 17: GFX10_SW_64K_Z_X_8xaa_RBPLUS_PATINFO
    [
        0xa240e1, 0xb5b6a2, 0xc7c0e3, 0xc836e4, 0xc8c125, 0xa237e1, 0xb7b7e2, 0xc7b7e3, 0xc95124, 0xc9c625, 0xa23921, 0xb7b922, 0xc7b923, 0xca5164, 0xcad665,
        0xa6cea1, 0xcb4ea2, 0xcbcea3, 0xcc56a4, 0xccd6e5, 0xa8bba1, 0xbd3ba2, 0xcd3ba3, 0xcdd724, 0xce5765, 0xa6bce1, 0xbf3ce2, 0xcbbce3, 0xced7a4, 0xcf57e5,
        0xaecf61, 0xc14f62, 0xcfd823, 0xd05864, 0xd0d8a5, 0xad49e1, 0xc349e2, 0xd149e3, 0xc454a4, 0xc458e5, 0xaecfe1, 0xc4cfe2, 0xd1d923, 0xc4d524, 0xc4d965,
        0xafcfe1, 0xc5cfe2, 0xd25923, 0xc5d524, 0xd2d965, 0xb05021, 0xb0d022, 0xd359a3, 0xb0d5a4, 0xb0d9e5, 0xafd021, 0xb15022, 0xd3da23, 0xb155a4, 0xb159e5,
        0xb25021, 0xb2d022, 0xd45a23, 0xb2d5a4, 0xb2d9e5, 0xb3d061, 0x4a5062, 0xd4da63, 0x4a5624, 0x4a5aa5, 0xb4d061, 0x4cd062, 0x4cd2a3, 0x4cd624, 0x4cdaa5,
    ],
    // 18: GFX10_SW_4K_R_X_RBPLUS_DERIVED
    [
        0x000000, 0x000041, 0x000086, 0x0000c7, 0x000108, 0x000140, 0x000181, 0x0001c6, 0x000207, 0x000248, 0x000280, 0x0002c1, 0x000306, 0x000347, 0x000388,
        0x0003c0, 0x000401, 0x000446, 0x000487, 0x0004c8, 0x000500, 0x000541, 0x000586, 0x0005c7, 0x000608, 0x000640, 0x000681, 0x0006c6, 0x000707, 0x000748,
        0x000780, 0x0007c1, 0x000806, 0x000847, 0x000888, 0x0008c0, 0x000901, 0x000946, 0x000987, 0x0009c8, 0x000a00, 0x000a41, 0x000a86, 0x000ac7, 0x000b08,
        0x000b40, 0x000b81, 0x000bc6, 0x000c07, 0x000c48, 0x000c80, 0x000cc1, 0x000d06, 0x000d47, 0x000d88, 0x000dc0, 0x000e01, 0x000e46, 0x000e87, 0x000ec8,
        0x000f00, 0x000f41, 0x000f86, 0x000fc7, 0x001008, 0x000c80, 0x000cc1, 0x000d06, 0x000d47, 0x000d88, 0x000dc0, 0x000e01, 0x000e46, 0x000e87, 0x000ec8,
    ],
];

const MAX_MIPS: u32 = 16;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10's image descriptors hold at most 16384 texels per side, so no
/// texture the GPU can use is refused. The bound also keeps every size
/// computed below within `u64` (and its `u32` steps), which unchecked
/// values from a title would otherwise overflow.
const MAX_EXTENT: u32 = 1 << 14;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        Layout::with_pipe_config(desc, PipeConfig::SERIES_X)
    }

    pub fn with_pipe_config(desc: &Desc, pipe_config: PipeConfig) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let cfg = pipe_config.config_index().ok_or(Error::Invalid)?;
        let valid = (1..=MAX_EXTENT).contains(&d.width)
            && (1..=MAX_EXTENT).contains(&d.height)
            && (1..=MAX_EXTENT).contains(&d.depth)
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1
                || (d.dimension == Dimension::Tex2d && d.mips == 1 && d.swizzle != Swizzle::LINEAR))
            && (d.dimension != Dimension::Tex1d || d.height == 1)
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        if block_log2 == 0 {
            Ok(Layout::linear(d, pipe_config))
        } else {
            Ok(Layout::tiled(d, block_log2, pipe_config, cfg))
        }
    }

    pub fn pipe_config(&self) -> PipeConfig {
        self.pipe_config
    }

    /// Rebinds this layout to `pipe_config` without recomputing mip placement.
    pub fn with_config(&self, pipe_config: PipeConfig) -> Result<Layout, Error> {
        let cfg = pipe_config.config_index().ok_or(Error::Invalid)?;
        let mut out = self.clone();
        out.pipe_config = pipe_config;
        if out.desc.swizzle == Swizzle::LINEAR || (!out.desc.swizzle.xor() && out.desc.samples == 1) {
            out.pipe_bank_xor_bits = 0;
            out.xor = None;
            return Ok(out);
        }
        let block_log2 = out.alignment.trailing_zeros();
        let element_log2 = out.desc.element_bytes.trailing_zeros();
        out.pipe_bank_xor_bits = if out.desc.swizzle.xor() {
            pipe_config.pipe_bank_xor_bits(block_log2)
        } else {
            0
        };
        out.xor = xor_table_index(&out.desc, out.thick)
            .map(|tbl| XorRef(shared_xor_tables(tbl, cfg, element_log2, block_log2, out.block[0])));
        Ok(out)
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc, pipe_config: PipeConfig) -> Layout {
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = vec![];
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { d.depth } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            pattern: &EMPTY_PATTERN,
            pipe_config,
            pipe_bank_xor_bits: 0,
            xor: None,
        }
    }

    fn tiled(d: Desc, block_log2: u32, pipe_config: PipeConfig, cfg: usize) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick = d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [b[0] << amp, b[1] << (amp + rest / 2), b[2] << (amp + u32::from(rest != 0))]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        // Mip depths placed by a thick layout (thin ones store depth as
        // slices).
        let mip_depth = |i: u32| if thick { padded_dim(d.depth, i, 1) } else { 1 };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| (padded_dim(d.width, i, d.block), padded_dim(d.height, i, d.block));
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            mips.push(Mip {
                width: width(0),
                height: height(0),
                depth: depth_of(0),
                pitch: width(0).next_multiple_of(block[0]),
                rows: height(0).next_multiple_of(block[1]),
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            slice_size = u64::from(mips[0].pitch)
                * u64::from(mips[0].rows)
                * bpe
                * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = vec![];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes / u64::from(block[2]);
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                let depth = mip_depth(i).next_multiple_of(block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_size += one;
                sizes.push(one * u64::from(block[2]));
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let offset = if m > 6 { 16 << m } else { m << 8 };
                // Address bits 8.. of the offset, odd ones x, even ones y.
                let bits = |from: u32| (0..6).map(|b| ((offset >> (from + 2 * b)) & 1) << b).sum();
                let (mut x, mut y): (u32, u32) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        mip_depth(i).next_multiple_of(BLOCK_256_3D[element_log2 as usize][2])
                    } else {
                        1
                    },
                    offset: 0,
                    tail: Some(Tail {
                        offset,
                        x: x * micro[0],
                        y: y * micro[1],
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick layouts store each depth slab's chain together.
        let slab = if thick { u64::from(block[2]) } else { 1 };
        let slice_size = slice_size * slab;
        let slices = slices / block[2];
        let direct = !d.swizzle.xor() && d.samples == 1;
        let pattern = if direct {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            shared_pattern(kind, element_log2, block_log2)
        } else {
            &EMPTY_PATTERN
        };
        let xor = if direct {
            None
        } else {
            xor_table_index(&d, thick)
                .map(|tbl| XorRef(shared_xor_tables(tbl, cfg, element_log2, block_log2, block[0])))
        };
        let pipe_bank_xor_bits = if d.swizzle.xor() {
            pipe_config.pipe_bank_xor_bits(block_log2)
        } else {
            0
        };
        Layout {
            desc: d,
            block,
            thick,
            slices,
            slice_size,
            size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            pattern,
            pipe_config,
            pipe_bank_xor_bits,
            xor,
        }
    }

    /// Whether this layout uses direct shift-only addressing (linear or
    /// non-XOR, single-sampled, as exposed by [`Layout::swizzle_shifts`]).
    ///
    /// For full CPU addressing/tiling including GFX10.3 RB+ XOR (`_X`, `_T`)
    /// and MSAA modes, see [`Layout::can_tile`].
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || !self.pattern[0].is_empty()
    }

    /// Whether [`Layout::offset_sample`], [`Layout::tile_sample`], and
    /// [`Layout::detile_sample`] work for this layout (linear, direct tiled,
    /// and GFX10.3 RB+ XOR/MSAA modes).
    pub fn can_tile(&self) -> bool {
        self.addressable() || self.xor.is_some()
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z / self.block[2], z % self.block[2])
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z` (sample 0). Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        self.offset_sample(mip, x, y, z, 0)
    }

    /// Byte offset of sample `sample` of element (`x`, `y`) of mip `mip` in
    /// array slice or depth slice `z`.
    pub fn offset_sample(
        &self,
        mip: u32,
        x: u32,
        y: u32,
        z: u32,
        sample: u32,
    ) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth && sample < self.desc.samples;
        if !inside || !self.can_tile() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        let (slice, inner_z) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + row * u64::from(self.desc.element_bytes));
        }
        if let Some(xor) = self.xor {
            let xor = xor.0;
            let (tx, ty) = m.tail.map_or((0, 0), |t| (t.x, t.y));
            let ex = x + tx;
            let ey = y + ty;
            let [bw, bh, _] = self.block;
            let log2 = self.alignment.trailing_zeros();
            let blk_idx = u64::from(ey / bh) * u64::from(m.pitch / bw) + u64::from(ex / bw);
            let blk_off = u32::from(
                xor.x_lut[(ex & 0x7ff) as usize]
                    ^ xor.y_lut[(ey & 0x7ff) as usize]
                    ^ xor.z_lut[(z & 0x1ff) as usize]
                    ^ xor.s_lut[(sample & 7) as usize],
            ) ^ self.pipe_bank_xor_bits;
            return Ok(base + (blk_idx << log2) + u64::from(blk_off));
        }
        Ok(base + self.row(m, y, inner_z) + self.column(m, x))
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let [bw, bh, _] = self.block;
        let log2 = self.alignment.trailing_zeros();
        // In the tail the pattern of the shifted position gives the mip's
        // offset inside the tail block.
        let y = y + m.tail.map_or(0, |t| t.y);
        let blocks = u64::from(y / bh) * u64::from(m.pitch / bw);
        (blocks << log2) + u64::from(self.pattern[1][(y % bh) as usize] | self.pattern[2][z as usize])
    }

    /// The part of an address that depends on the column.
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let bw = self.block[0];
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x / bw) << self.alignment.trailing_zeros())
            + u64::from(self.pattern[0][(x % bw) as usize])
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    fn mip_span_in_slice(&self, m: &Mip, slice_base: u64) -> (u64, u64) {
        if m.tail.is_some() {
            (slice_base, slice_base + self.alignment.min(self.slice_size))
        } else {
            let mip_bytes = u64::from(m.pitch)
                * u64::from(m.rows)
                * u64::from(self.block[2])
                * u64::from(self.desc.element_bytes)
                * u64::from(self.desc.samples);
            (slice_base + m.offset, slice_base + m.offset + mip_bytes)
        }
    }

    /// Half-open byte range `[start, end)` inside tiled memory when `(mip, slice)`
    /// lies in a single contiguous byte span (all 1D, 2D, 2D-array, cubemap, and
    /// single-slice/single-slab 3D subresources). Returns `None` for invalid
    /// coordinates or 3D subresources spanning multiple slices/slabs.
    pub fn subresource_byte_span(&self, mip: u32, slice: u32) -> Option<(u64, u64)> {
        let m = self.mips.get(mip as usize)?;
        if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 || m.depth.div_ceil(self.block[2]) > 1 {
                return None;
            }
            Some(self.mip_span_in_slice(m, 0))
        } else {
            if slice >= self.slices {
                return None;
            }
            Some(self.mip_span_in_slice(m, u64::from(slice) * self.slice_size))
        }
    }

    /// Returns `true` iff any byte of subresource `(mip, slice)` overlaps the
    /// half-open range `[dirty_start, dirty_end)`, including multi-slice/multi-slab
    /// 3D subresources.
    pub fn subresource_overlaps(
        &self,
        mip: u32,
        slice: u32,
        dirty_start: u64,
        dirty_end: u64,
    ) -> bool {
        if dirty_start >= dirty_end {
            return false;
        }
        let Some(m) = self.mips.get(mip as usize) else {
            return false;
        };
        let (rel_start, rel_end) = self.mip_span_in_slice(m, 0);
        if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return false;
            }
            let slab_count = u64::from(m.depth.div_ceil(self.block[2]));
            let first_slab = if dirty_start < rel_end {
                0
            } else {
                (dirty_start - rel_end) / self.slice_size + 1
            };
            first_slab < slab_count && first_slab * self.slice_size + rel_start < dirty_end
        } else {
            if slice >= self.slices {
                return false;
            }
            let base = u64::from(slice) * self.slice_size;
            base + rel_start < dirty_end && dirty_start < base + rel_end
        }
    }

    /// Packed per-axis coordinate-bit-to-address-bit shift tables for addressable
    /// tiled layouts (not linear, not XOR, `samples == 1`).
    ///
    /// Returns `Some(([x_shifts, y_shifts, z_shifts], [x_nbits, y_nbits, z_nbits]))`
    /// where nibble `i` of `shifts[axis]` holds the destination address bit position
    /// (`0..16`) of coordinate bit `i`, matching `pattern(kind, element_log2, block_log2)`.
    pub fn swizzle_shifts(&self) -> Option<([u32; 3], [u32; 3])> {
        if self.pattern[0].is_empty() {
            return None;
        }
        let kind = if self.thick {
            2
        } else {
            usize::from(self.desc.swizzle.display())
        };
        let element_log2 = self.desc.element_bytes.trailing_zeros();
        let block_log2 = self.alignment.trailing_zeros();
        let micro = MICRO[kind][element_log2 as usize];
        let mut shifts = [0u32; 3];
        let mut nbits = [0u32; 3];
        for bit in 0..8u32 {
            let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
            let axis = match axis {
                b'x' => 0,
                b'y' => 1,
                b'z' => 2,
                _ => continue,
            };
            let index = u32::from(index - b'0');
            shifts[axis] |= (bit & 0xf) << (index * 4);
            nbits[axis] = nbits[axis].max(index + 1);
        }
        let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
        for (bit, &axis) in (8..block_log2).zip(order.iter().cycle()) {
            let index = nbits[axis];
            shifts[axis] |= (bit & 0xf) << (index * 4);
            nbits[axis] = index + 1;
        }
        Some((shifts, nbits))
    }

    /// The bytes from the texture's start that mip `first` and the smaller
    /// ones take: the smaller a mip, the nearer the start it lies, so a
    /// title that streams textures has memory for the smaller mips only and
    /// another texture right behind them. All of the layout where slices
    /// follow each other (each holds its whole chain).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let whole = first == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == Dimension::Tex3d
            || self.desc.samples != 1
            || first >= self.desc.mips;
        if whole {
            return self.size;
        }
        self.mips[first as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
            })
            .max()
            .unwrap_or(self.size)
            .min(self.size)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.detile_sample(tiled, mip, slice, 0, linear, row_pitch, depth_pitch)
    }

    /// Copies sample `sample` of one subresource out of tiled memory into linear rows.
    #[allow(clippy::too_many_arguments)]
    pub fn detile_sample(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        sample: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<true>(tiled, linear, mip, slice, sample, row_pitch, depth_pitch)
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.tile_sample(tiled, mip, slice, 0, linear, row_pitch, depth_pitch)
    }

    /// The reverse of [`Layout::detile_sample`]: linear rows into sample `sample` of tiled memory.
    #[allow(clippy::too_many_arguments)]
    pub fn tile_sample(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        sample: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<false>(linear, tiled, mip, slice, sample, row_pitch, depth_pitch)
    }

    /// Copies contiguous runs in one direction between the two layouts.
    #[allow(clippy::too_many_arguments)]
    fn walk<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        sample: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices || sample >= self.desc.samples {
            return Err(Error::Invalid);
        }
        if !self.can_tile() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let slice_bytes = (m.height as usize - 1)
            .checked_mul(row_pitch)
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;

        // Multiple depth slices must not overwrite each other.
        if depth > 1 && depth_pitch < slice_bytes {
            return Err(Error::TooSmall);
        }

        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .and_then(|offset| offset.checked_add(slice_bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_len, linear_len) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        let tiled_need = if DETILE { self.bytes_from(mip) } else { self.size };
        if tiled_len < tiled_need as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        if let Some(xor) = self.xor {
            self.walk_xor::<DETILE>(xor.0, src, dst, m, first, depth, sample, row_pitch, depth_pitch);
            return Ok(());
        }
        let linear = self.desc.swizzle == Swizzle::LINEAR;
        // The row and depth contribute one common base to every column, so
        // the same contiguous runs repeat on every row, including mip tails.
        let mut stack_runs = [(0u32, 0u32, 0u32); 512];
        let mut heap_runs = Vec::new();
        let mut run_count = 0usize;
        if !linear {
            let mut push_run = |tiled: u32, lin: u32, len: u32| {
                if !heap_runs.is_empty() {
                    heap_runs.push((tiled, lin, len));
                } else if run_count < stack_runs.len() {
                    stack_runs[run_count] = (tiled, lin, len);
                    run_count += 1;
                } else {
                    heap_runs.reserve(m.width as usize);
                    heap_runs.extend_from_slice(&stack_runs);
                    heap_runs.push((tiled, lin, len));
                }
            };
            let mut first_linear = 0u32;
            let mut first_tiled = self.column(m, 0) as u32;
            for x in 1..m.width {
                let offset = self.column(m, x) as u32;
                let at = x * n as u32;
                if offset != first_tiled + (at - first_linear) {
                    push_run(first_tiled, first_linear, at - first_linear);
                    first_tiled = offset;
                    first_linear = at;
                }
            }
            push_run(first_tiled, first_linear, bytes as u32 - first_linear);
        }
        let runs: &[(u32, u32, u32)] = if heap_runs.is_empty() {
            &stack_runs[..run_count]
        } else {
            &heap_runs
        };
        // A mip can end partway through the last run. Split it off only if its
        // length differs so full-width textures keep every run in the fast path.
        let (body, last) = match runs.split_last() {
            Some((tail, head)) if !head.is_empty() && tail.2 != head[0].2 => {
                (head, std::slice::from_ref(tail))
            }
            _ => (runs, &[][..]),
        };
        let chunk_size = body
            .first()
            .map(|run| run.2 as usize)
            .filter(|&size| body.iter().all(|&(_, _, len)| len as usize == size));
        let max_body_offset = body.iter().map(|&(off, _, _)| off as usize).max().unwrap_or(0);
        // Thin S (all bpp) and Thin D (2B/4B) place 4 consecutive rows of each
        // 16-byte column run contiguously in one 64-byte cache line (+0/+16/+32/+48).
        let quad_row_16 = !linear
            && !self.thick
            && chunk_size == Some(16)
            && self.block[1] >= 4
            && self.pattern[1].len() >= 4
            && self.pattern[1][1] == 16
            && self.pattern[1][2] == 32
            && self.pattern[1][3] == 48;
        // Thin D 16-byte places 2 consecutive rows of each 32-byte column run
        // contiguously in one 64-byte cache line (+0/+32).
        let pair_row_32 = !linear
            && !self.thick
            && chunk_size == Some(32)
            && self.block[1] >= 2
            && self.pattern[1].len() >= 2
            && self.pattern[1][1] == 32;
        let tail_y = m.tail.map_or(0, |t| t.y);
        for z in 0..depth {
            let (s, inner) = self.split(first + z);
            let base = u64::from(s) * self.slice_size + m.offset;
            if linear {
                for y in 0..m.height {
                    let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                    let tiled_row = base + u64::from(y) * u64::from(m.pitch) * n as u64;
                    copy_run::<DETILE>(src, dst, tiled_row as usize, linear_row, bytes);
                }
                continue;
            }
            let mut y = 0;
            while y < m.height {
                let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                let tiled_row = (base + self.row(m, y, inner)) as usize;
                if quad_row_16 && y + 4 <= m.height && (y + tail_y).is_multiple_of(4) {
                    copy_runs_16x4::<DETILE>(
                        src,
                        dst,
                        body,
                        max_body_offset,
                        tiled_row,
                        linear_row,
                        row_pitch,
                    );
                    if !last.is_empty() {
                        for dy in 0..4 {
                            copy_runs_generic::<DETILE>(
                                src,
                                dst,
                                last,
                                tiled_row + dy * 16,
                                linear_row + dy * row_pitch,
                            );
                        }
                    }
                    y += 4;
                    continue;
                }
                if pair_row_32 && y + 2 <= m.height && (y + tail_y).is_multiple_of(2) {
                    copy_runs_32x2::<DETILE>(
                        src,
                        dst,
                        body,
                        max_body_offset,
                        tiled_row,
                        linear_row,
                        row_pitch,
                    );
                    if !last.is_empty() {
                        for dy in 0..2 {
                            copy_runs_generic::<DETILE>(
                                src,
                                dst,
                                last,
                                tiled_row + dy * 32,
                                linear_row + dy * row_pitch,
                            );
                        }
                    }
                    y += 2;
                    continue;
                }
                match chunk_size {
                    Some(4) => {
                        copy_runs_fixed::<4, DETILE>(src, dst, body, max_body_offset, tiled_row, linear_row)
                    }
                    Some(8) => {
                        copy_runs_fixed::<8, DETILE>(src, dst, body, max_body_offset, tiled_row, linear_row)
                    }
                    Some(16) => {
                        copy_runs_fixed::<16, DETILE>(src, dst, body, max_body_offset, tiled_row, linear_row)
                    }
                    Some(32) => {
                        copy_runs_fixed::<32, DETILE>(src, dst, body, max_body_offset, tiled_row, linear_row)
                    }
                    _ => copy_runs_generic::<DETILE>(src, dst, body, tiled_row, linear_row),
                }
                if !last.is_empty() {
                    copy_runs_generic::<DETILE>(src, dst, last, tiled_row, linear_row);
                }
                y += 1;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_xor<const DETILE: bool>(
        &self,
        xor: &XorTables,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        depth: u32,
        sample: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) {
        let n = self.desc.element_bytes as usize;
        let [bw, bh, _] = self.block;
        let log2 = self.alignment.trailing_zeros();
        let blocks_x = u64::from(m.pitch / bw);
        let (tail_x, tail_y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
        let s_xor = xor.s_lut[(sample & 7) as usize];
        let run = xor.run_elems;
        let run_mask = run - 1;
        for z in 0..depth {
            let full_z = first + z;
            let (s, _) = self.split(full_z);
            let base = u64::from(s) * self.slice_size + m.offset;
            let zs_xor = xor.z_lut[(full_z & 0x1ff) as usize] ^ s_xor;
            let lin_z = z as usize * depth_pitch;
            for y in 0..m.height {
                let ey = y + tail_y;
                let base_yz = base + ((u64::from(ey / bh) * blocks_x) << log2);
                let yzs_xor = u32::from(xor.y_lut[(ey & 0x7ff) as usize] ^ zs_xor)
                    ^ self.pipe_bank_xor_bits;
                let lin_row = lin_z + y as usize * row_pitch;
                let mut x = 0u32;
                while x < m.width {
                    let ex = x + tail_x;
                    let step = (run - (ex & run_mask)).min(m.width - x);
                    let blk_off = u32::from(xor.x_lut[(ex & 0x7ff) as usize]) ^ yzs_xor;
                    let tiled_off =
                        (base_yz + (u64::from(ex / bw) << log2) + u64::from(blk_off)) as usize;
                    let lin_off = lin_row + x as usize * n;
                    copy_run::<DETILE>(src, dst, tiled_off, lin_off, step as usize * n);
                    x += step;
                }
            }
        }
    }
}

fn copy_run<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled: usize,
    linear: usize,
    len: usize,
) {
    let (from, to) = if DETILE {
        (tiled, linear)
    } else {
        (linear, tiled)
    };
    dst[to..][..len].copy_from_slice(&src[from..][..len]);
}

fn copy_runs_generic<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    runs: &[(u32, u32, u32)],
    tiled_row: usize,
    linear_row: usize,
) {
    for &(tiled, linear, len) in runs {
        copy_run::<DETILE>(
            src,
            dst,
            tiled_row + tiled as usize,
            linear_row + linear as usize,
            len as usize,
        );
    }
}

/// Copies a row of uniform `N`-byte runs after validating the full row's tiled
/// and linear bounds once.
fn copy_runs_fixed<const N: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    runs: &[(u32, u32, u32)],
    max_offset: usize,
    tiled_row: usize,
    linear_row: usize,
) {
    if runs.is_empty() {
        return;
    }
    debug_assert!(
        runs.iter()
            .all(|&(off, _, len)| off as usize <= max_offset && len as usize == N)
    );
    let linear_bytes = runs.len() * N;
    let (tiled_len, linear_len) = if DETILE {
        (src.len(), dst.len())
    } else {
        (dst.len(), src.len())
    };
    assert!(
        tiled_row
            .checked_add(max_offset + N)
            .is_some_and(|end| end <= tiled_len)
    );
    assert!(
        linear_row
            .checked_add(linear_bytes)
            .is_some_and(|end| end <= linear_len)
    );
    // SAFETY: Every `off` satisfies `off <= max_offset`, so `tiled_row + off..tiled_row + off + N`
    // is within `tiled_len`, and `linear_row..linear_row + runs.len() * N` is within `linear_len`.
    // `src` and `dst` are disjoint slices.
    unsafe {
        if DETILE {
            let src_base = src.as_ptr().add(tiled_row);
            let mut dst_ptr = dst.as_mut_ptr().add(linear_row);
            for &(off, _, _) in runs {
                std::ptr::copy_nonoverlapping(src_base.add(off as usize), dst_ptr, N);
                dst_ptr = dst_ptr.add(N);
            }
        } else {
            let mut src_ptr = src.as_ptr().add(linear_row);
            let dst_base = dst.as_mut_ptr().add(tiled_row);
            for &(off, _, _) in runs {
                std::ptr::copy_nonoverlapping(src_ptr, dst_base.add(off as usize), N);
                src_ptr = src_ptr.add(N);
            }
        }
    }
}

/// 4-row micro-tile fast path where 4 consecutive rows of each 16-byte run sit
/// consecutively in one 64-byte cache line (`+0, +16, +32, +48`).
fn copy_runs_16x4<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    runs: &[(u32, u32, u32)],
    max_offset: usize,
    tiled_row: usize,
    linear_row: usize,
    row_pitch: usize,
) {
    if runs.is_empty() {
        return;
    }
    debug_assert!(
        runs.iter()
            .all(|&(off, _, len)| off as usize <= max_offset && len == 16)
    );
    let linear_bytes = runs.len() * 16;
    let (tiled_len, linear_len) = if DETILE {
        (src.len(), dst.len())
    } else {
        (dst.len(), src.len())
    };
    assert!(
        tiled_row
            .checked_add(max_offset + 64)
            .is_some_and(|end| end <= tiled_len)
    );
    assert!(
        linear_row
            .checked_add(3 * row_pitch)
            .and_then(|r| r.checked_add(linear_bytes))
            .is_some_and(|end| end <= linear_len)
    );
    // SAFETY: Every `off <= max_offset`, so `tiled_row + off..tiled_row + off + 64` is within
    // `tiled_len`, and all four rows `linear_row + dy * row_pitch..+linear_bytes` (`dy in 0..4`)
    // are within `linear_len`. `src` and `dst` are disjoint slices.
    unsafe {
        if DETILE {
            let src_base = src.as_ptr().add(tiled_row);
            let mut d0 = dst.as_mut_ptr().add(linear_row);
            let mut d1 = d0.add(row_pitch);
            let mut d2 = d1.add(row_pitch);
            let mut d3 = d2.add(row_pitch);
            for &(off, _, _) in runs {
                let s = src_base.add(off as usize);
                std::ptr::copy_nonoverlapping(s, d0, 16);
                std::ptr::copy_nonoverlapping(s.add(16), d1, 16);
                std::ptr::copy_nonoverlapping(s.add(32), d2, 16);
                std::ptr::copy_nonoverlapping(s.add(48), d3, 16);
                d0 = d0.add(16);
                d1 = d1.add(16);
                d2 = d2.add(16);
                d3 = d3.add(16);
            }
        } else {
            let dst_base = dst.as_mut_ptr().add(tiled_row);
            let mut s0 = src.as_ptr().add(linear_row);
            let mut s1 = s0.add(row_pitch);
            let mut s2 = s1.add(row_pitch);
            let mut s3 = s2.add(row_pitch);
            for &(off, _, _) in runs {
                let d = dst_base.add(off as usize);
                std::ptr::copy_nonoverlapping(s0, d, 16);
                std::ptr::copy_nonoverlapping(s1, d.add(16), 16);
                std::ptr::copy_nonoverlapping(s2, d.add(32), 16);
                std::ptr::copy_nonoverlapping(s3, d.add(48), 16);
                s0 = s0.add(16);
                s1 = s1.add(16);
                s2 = s2.add(16);
                s3 = s3.add(16);
            }
        }
    }
}

/// 2-row micro-tile fast path where 2 consecutive rows of each 32-byte run sit
/// consecutively in one 64-byte cache line (`+0, +32`).
fn copy_runs_32x2<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    runs: &[(u32, u32, u32)],
    max_offset: usize,
    tiled_row: usize,
    linear_row: usize,
    row_pitch: usize,
) {
    if runs.is_empty() {
        return;
    }
    debug_assert!(
        runs.iter()
            .all(|&(off, _, len)| off as usize <= max_offset && len == 32)
    );
    let linear_bytes = runs.len() * 32;
    let (tiled_len, linear_len) = if DETILE {
        (src.len(), dst.len())
    } else {
        (dst.len(), src.len())
    };
    assert!(
        tiled_row
            .checked_add(max_offset + 64)
            .is_some_and(|end| end <= tiled_len)
    );
    assert!(
        linear_row
            .checked_add(row_pitch)
            .and_then(|r| r.checked_add(linear_bytes))
            .is_some_and(|end| end <= linear_len)
    );
    // SAFETY: Every `off <= max_offset`, so `tiled_row + off..tiled_row + off + 64` is within
    // `tiled_len`, and both rows `linear_row + dy * row_pitch..+linear_bytes` (`dy in 0..2`)
    // are within `linear_len`. `src` and `dst` are disjoint slices.
    unsafe {
        if DETILE {
            let src_base = src.as_ptr().add(tiled_row);
            let mut d0 = dst.as_mut_ptr().add(linear_row);
            let mut d1 = d0.add(row_pitch);
            for &(off, _, _) in runs {
                let s = src_base.add(off as usize);
                std::ptr::copy_nonoverlapping(s, d0, 32);
                std::ptr::copy_nonoverlapping(s.add(32), d1, 32);
                d0 = d0.add(32);
                d1 = d1.add(32);
            }
        } else {
            let dst_base = dst.as_mut_ptr().add(tiled_row);
            let mut s0 = src.as_ptr().add(linear_row);
            let mut s1 = s0.add(row_pitch);
            for &(off, _, _) in runs {
                let d = dst_base.add(off as usize);
                std::ptr::copy_nonoverlapping(s0, d, 32);
                std::ptr::copy_nonoverlapping(s1, d.add(32), 32);
                s0 = s0.add(32);
                s1 = s1.add(32);
            }
        }
    }
}

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        Texture::with_pipe_config(desc, PipeConfig::SERIES_X)
    }

    pub fn with_pipe_config(desc: &TextureDesc, pipe_config: PipeConfig) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => 32 - desc.width.max(desc.height).max(depth3d).max(1).leading_zeros(),
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let mut planes = vec![Plane {
            offset: 0,
            stencil: false,
            layout: Layout::with_pipe_config(&plane(f.bytes), pipe_config)?,
        }];
        if f.stencil {
            let layout = Layout::with_pipe_config(&plane(1), pipe_config)?;
            let offset = planes[0].layout.size.next_multiple_of(layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(w: u32, h: u32, mips: u32, bpe: u32, swizzle: Swizzle) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: bpe,
            block: 1,
            samples: 1,
            swizzle,
        }
    }

    #[test]
    fn linear_layouts_require_one_sample() {
        let linear = desc(256, 256, 1, 4, Swizzle::LINEAR);
        let single = Layout::new(&linear).unwrap();
        assert!(single.addressable());
        assert_eq!(single.size, 256 * 256 * 4);

        for samples in [2, 4, 8] {
            let multisampled = Desc { samples, ..linear };
            assert_eq!(Layout::new(&multisampled), Err(Error::Invalid));

            let tiled = Layout::new(&Desc {
                swizzle: Swizzle::SW_64KB_R_X,
                ..multisampled
            })
            .unwrap();
            assert_eq!(tiled.size, single.size * u64::from(samples));
        }
    }

    /// Sizes past the hardware's 16384 texels per side are refused instead
    /// of overflowing the size arithmetic (found by random-input testing).
    #[test]
    fn extents_past_the_hardware_limit_are_invalid() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_D_X] {
            let largest = Layout::new(&desc(MAX_EXTENT, MAX_EXTENT, 15, 16, swizzle)).unwrap();
            assert!(largest.size >= u64::from(MAX_EXTENT) * u64::from(MAX_EXTENT) * 16);
            for (w, h) in [
                (MAX_EXTENT + 1, 1),
                (1, MAX_EXTENT + 1),
                (u32::MAX, u32::MAX),
            ] {
                let result = Layout::new(&desc(w, h, 1, 16, swizzle));
                assert_eq!(result, Err(Error::Invalid), "{w}x{h}");
            }
            let mut deep = desc(1, 1, 1, 16, swizzle);
            deep.depth = u32::MAX;
            assert_eq!(Layout::new(&deep), Err(Error::Invalid));
        }
    }

    #[test]
    fn blocks_hold_their_size_in_elements() {
        for log2 in [8u32, 12, 16] {
            let swizzle = match log2 {
                8 => Swizzle::SW_256B_S,
                12 => Swizzle::SW_4KB_S,
                _ => Swizzle::SW_64KB_D,
            };
            for e in 0..5 {
                let l = Layout::new(&desc(1, 1, 1, 1 << e, swizzle)).unwrap();
                let [w, h, d] = l.block;
                assert_eq!(u64::from(w * h * d) << e, 1 << log2, "{log2} {e}");
                // The pattern covers exactly the block's coordinates.
                assert_eq!(l.pattern[0].len() as u32, w);
                assert_eq!(l.pattern[1].len() as u32, h);
            }
        }
        // 64 KiB, 16-byte elements: 64x64 (a 256x256 BC7 texture).
        let l = Layout::new(&desc(64, 64, 1, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.block, [64, 64, 1]);
        assert_eq!((l.size, l.alignment), (65536, 65536));
    }

    /// Every element of every mip and slice lands on its own address, inside
    /// the texture, and tiling then detiling gives the rows back.
    #[test]
    fn addresses_are_a_bijection_and_copies_round_trip() {
        let cases = [
            desc(64, 64, 7, 16, Swizzle::SW_64KB_D),
            desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
            desc(250, 175, 8, 8, Swizzle::SW_4KB_S),
            desc(33, 17, 6, 1, Swizzle::SW_4KB_D),
            desc(40, 9, 3, 2, Swizzle::SW_64KB_S),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            desc(83, 31, 6, 1, Swizzle::SW_256B_S),
            Desc {
                block: 4,
                ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
            },
            Desc {
                depth: 3,
                ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
            },
            Desc {
                dimension: Dimension::Tex3d,
                depth: 16,
                ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S)
            },
        ];
        for d in cases {
            let l = Layout::new(&d).unwrap();
            let mut seen = vec![false; l.size as usize];
            let mut tiled = vec![0u8; l.size as usize];
            let n = d.element_bytes as usize;
            let slices = if d.dimension == Dimension::Tex3d { 1 } else { d.depth };
            for slice in 0..slices {
                for mip in 0..d.mips {
                    let m = l.mips[mip as usize];
                    let active = m.width as usize * n;
                    let row = active + 13;
                    let plane = row * m.height as usize + 11;
                    let linear: Vec<u8> = (0..plane * m.depth as usize)
                        .map(|i| (i * 7 + mip as usize * 13 + slice as usize) as u8)
                        .collect();
                    l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                    let mut back = vec![0xcc; linear.len()];
                    l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                    for z in 0..m.depth {
                        let base = z as usize * plane;
                        for y in 0..m.height {
                            let start = base + y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active]);
                            assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                                let source = start + x as usize * n;
                                assert_eq!(tiled[at..at + n], linear[source..source + n]);
                                assert!(at + n <= seen.len(), "{d:?} mip {mip} outside");
                                assert!(at.is_multiple_of(n));
                                assert!(!seen[at], "{d:?} mip {mip} ({x},{y},{z}) twice");
                                seen[at] = true;
                            }
                        }
                        assert!(back[base + plane - 11..base + plane].iter().all(|&b| b == 0xcc));
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_chunks_match_element_offsets_with_odd_row_pitches() {
        for swizzle in [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            for n in [1, 2, 4, 8, 16] {
                let l = Layout::new(&Desc {
                    depth: 2,
                    ..desc(73, 39, 7, n, swizzle)
                })
                .unwrap();
                let n = n as usize;
                let tiled: Vec<_> = (0..l.size)
                    .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
                    .collect();
                let mut retiled = vec![0xbb; tiled.len()];
                let mut expected_tiled = retiled.clone();
                for slice in 0..l.slices {
                    for (mip, m) in l.mips.iter().enumerate() {
                        let mip = mip as u32;
                        let bytes = m.width as usize * n;
                        let pitch = bytes + 3;
                        // Keep padding between rows, with exactly the active
                        // bytes in the last row.
                        let len = (m.height as usize - 1) * pitch + bytes;
                        let mut linear = vec![0xcc; len];
                        let mut expected = linear.clone();
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let src = l.offset(mip, x, y, slice).unwrap() as usize;
                                let dst = y as usize * pitch + x as usize * n;
                                expected[dst..][..n].copy_from_slice(&tiled[src..][..n]);
                                expected_tiled[src..][..n].copy_from_slice(&tiled[src..][..n]);
                            }
                        }
                        l.detile(&tiled, mip, slice, &mut linear, pitch, len)
                            .unwrap();
                        assert_eq!(linear, expected, "{swizzle:?} {n} mip {mip} slice {slice}");
                        l.tile(&mut retiled, mip, slice, &expected, pitch, len)
                            .unwrap();
                    }
                }
                assert_eq!(retiled, expected_tiled, "{swizzle:?} {n}");
            }
        }
    }

    /// Hand-checked: in a 64 KiB `D` block of 4-byte elements, x bits go to
    /// address bits 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12,
    /// 14; a 4 KiB `S` block of 16-byte elements is 16x16 with y first.
    #[test]
    fn hand_checked_addresses() {
        let l = Layout::new(&desc(128, 128, 1, 4, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 2));
        assert_eq!(l.offset(0, 4, 0, 0), Ok(1 << 6));
        assert_eq!(l.offset(0, 0, 4, 0), Ok(1 << 7));
        assert_eq!(l.offset(0, 0, 8, 0), Ok(1 << 8));
        assert_eq!(l.offset(0, 64, 64, 0), Ok((1 << 15) | (1 << 14)));
        let l = Layout::new(&desc(32, 32, 1, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.block, [16, 16, 1]);
        assert_eq!(l.offset(0, 0, 1, 0), Ok(1 << 4));
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 6));
        // Blocks row by row: (16, 0) is the second block, (0, 16) the third.
        assert_eq!(l.offset(0, 16, 0, 0), Ok(4096));
        assert_eq!(l.offset(0, 0, 16, 0), Ok(8192));
    }

    #[test]
    fn layouts_share_identical_swizzle_tables() {
        for (swizzle, kind, dimension, block_log2) in [
            (Swizzle::SW_256B_S, 0, Dimension::Tex2d, 8),
            (Swizzle::SW_256B_D, 1, Dimension::Tex2d, 8),
            (Swizzle::SW_4KB_S, 0, Dimension::Tex2d, 12),
            (Swizzle::SW_4KB_D, 1, Dimension::Tex2d, 12),
            (Swizzle::SW_64KB_S, 0, Dimension::Tex2d, 16),
            (Swizzle::SW_64KB_D, 1, Dimension::Tex2d, 16),
            (Swizzle::SW_4KB_S, 2, Dimension::Tex3d, 12),
            (Swizzle::SW_64KB_S, 2, Dimension::Tex3d, 16),
        ] {
            for element_log2 in 0..5 {
                let d = Desc {
                    dimension,
                    depth: 8,
                    ..desc(128, 96, 7, 1 << element_log2, swizzle)
                };
                let first = Layout::new(&d).unwrap();
                let second = Layout::new(&Desc {
                    width: 32,
                    height: 24,
                    mips: 3,
                    depth: 1,
                    ..d
                })
                .unwrap();
                let expected = pattern(kind, element_log2, block_log2).map(|bits| spread(&bits));
                assert_eq!(first.pattern, &expected);
                assert!(std::ptr::eq(first.pattern, second.pattern));
                assert!(std::ptr::eq(first.pattern, first.clone().pattern));
            }
        }
    }

    /// A 256x256 BC7 chain in 64 KiB `D`: one tail block holding mips 1-8,
    /// then mip 0; mip 1 sits at x = 32 elements, 32 KiB into the tail.
    #[test]
    fn mip_tail_comes_first() {
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.first_tail_mip, 1);
        assert_eq!(l.size, 2 * 65536);
        assert_eq!(l.mips[0].offset, 65536);
        assert_eq!(
            l.mips[1].tail,
            Some(Tail {
                offset: 32768,
                x: 32,
                y: 0
            })
        );
        assert_eq!(l.offset(1, 0, 0, 0), Ok(32768));
        // 4 KiB blocks hold fewer tail mips: 16x16 BC7 mips stay outside.
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.first_tail_mip, 3);
        assert_eq!(l.mips[2].offset, 4096);
        assert_eq!(l.mips[1].offset, 8192);
        assert_eq!(l.mips[0].offset, 8192 + 16384);
    }

    /// A volume deeper than its block keeps its whole chain in the tail when
    /// every mip's width and height fit it (addrlib's `mipChainInTail`): each
    /// depth slab has its own tail block, holding that slab's slices of
    /// every mip. 16x16x64 in 64 KiB `S` blocks of 32x32x16 is four slabs
    /// of one block; mip 1's 32 slices span the first two. Addresses from
    /// addrlib, as in [`layouts_match_addrlib`].
    #[test]
    fn deep_volumes_keep_their_chain_in_each_slabs_tail() {
        let l = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 64,
            ..desc(16, 16, 4, 4, Swizzle::SW_64KB_S)
        })
        .unwrap();
        assert_eq!(l.block, [32, 32, 16]);
        assert_eq!((l.first_tail_mip, l.size), (0, 4 * 65536));
        for (mip, x, y, z, address) in [
            (0, 0, 0, 0, 32768),
            (0, 0, 0, 15, 42128),
            (0, 0, 0, 16, 65536 + 32768),
            (0, 15, 15, 63, 3 * 65536 + 49148),
            (1, 0, 0, 0, 16384),
            (1, 0, 0, 16, 65536 + 16384),
            (1, 0, 0, 31, 65536 + 25744),
            (2, 0, 0, 0, 4096),
            (3, 1, 1, 7, 3740),
        ] {
            let at = l.offset(mip, x, y, z);
            assert_eq!(at, Ok(address), "mip {mip} ({x},{y},{z})");
        }
    }

    /// Layouts as AMD's addrlib computes them (Mesa `src/amd/addrlib` at ed09d38,
    /// `Addr2ComputeSurfaceInfo` and `Addr2ComputeSurfaceAddrFromCoord`,
    /// Navi 21 settings, no pipe-bank XOR): its surface size, its first mip
    /// in the tail (`mipChainInTail` is 0; linear has no tail) and an
    /// FNV-1a hash of the address of every element (mips in order, then
    /// slices, rows and columns; 8 little-endian bytes each). Element sizes
    /// 1-16 bytes, block compression, arrays, mip tails and deep volumes, in
    /// every mode [`Layout::offset`] addresses.
    #[test]
    fn layouts_match_addrlib() {
        use Dimension::{Tex1d, Tex2d, Tex3d};
        #[rustfmt::skip]
        let cases = [
            // mode, dimension, element bytes, texels per element side,
            // [width, height, depth or array], mips,
            //     (size, first tail mip, hash)
            (Swizzle::SW_256B_S, Tex2d, 1, 1, [83, 31, 1], 6,
                (5120, 6, 0x435e_9cad_96ff_dd81)),
            (Swizzle::SW_256B_D, Tex2d, 16, 4, [109, 71, 1], 6,
                (13824, 6, 0xbc2b_b84f_c528_7cb3)),
            (Swizzle::SW_4KB_S, Tex2d, 8, 1, [250, 175, 1], 8,
                (495616, 4, 0x1e87_7240_4dcd_c56e)),
            (Swizzle::SW_4KB_S, Tex2d, 16, 1, [70, 70, 3], 4,
                (479232, 4, 0xf948_6d1d_511c_d75c)),
            (Swizzle::SW_4KB_D, Tex2d, 1, 1, [33, 17, 1], 6,
                (8192, 1, 0xaae1_0e3f_15a1_892e)),
            (Swizzle::SW_64KB_S, Tex2d, 2, 1, [40, 9, 1], 3,
                (65536, 0, 0xf7a3_7fe6_41c2_d565)),
            (Swizzle::SW_64KB_S, Tex2d, 4, 1, [100, 60, 6], 7,
                (786432, 1, 0xe6b7_50a0_b65e_09a3)),
            (Swizzle::SW_64KB_S, Tex2d, 8, 1, [65, 33, 1], 7,
                (131072, 1, 0xdf0a_7ddb_9b93_41ee)),
            (Swizzle::SW_64KB_D, Tex2d, 16, 4, [256, 256, 1], 9,
                (131072, 1, 0xe569_7630_03d8_3e28)),
            (Swizzle::SW_64KB_D, Tex2d, 4, 1, [100, 60, 1], 7,
                (131072, 1, 0xb1db_1641_adaf_77a6)),
            (Swizzle::SW_64KB_D, Tex2d, 1, 1, [255, 129, 2], 8,
                (262144, 1, 0xd706_42f5_9a01_5115)),
            (Swizzle::LINEAR, Tex2d, 4, 1, [30, 20, 1], 5,
                (10240, 5, 0x819a_9c12_81e6_40f2)),
            (Swizzle::LINEAR, Tex2d, 2, 1, [17, 9, 3], 5,
                (15360, 5, 0xbf1a_74f1_7803_df62)),
            (Swizzle::LINEAR, Tex1d, 4, 1, [1000, 1, 1], 10,
                (9216, 10, 0xd37e_f9ac_a5de_cab4)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [64, 32, 16], 7,
                (188416, 3, 0xf06b_d42a_7183_90e6)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [4, 4, 16], 5,
                (8192, 0, 0xbf87_001b_ad72_d375)),
            (Swizzle::SW_4KB_S, Tex3d, 1, 1, [1, 1, 17], 2,
                (8192, 0, 0xcdf4_4ee3_33e5_e03d)),
            (Swizzle::SW_64KB_S, Tex3d, 4, 1, [16, 16, 64], 4,
                (262144, 0, 0x5d1a_a7af_c371_e8e5)),
            (Swizzle::SW_64KB_S, Tex3d, 1, 1, [8, 8, 128], 4,
                (262144, 0, 0x8fec_f010_6542_6225)),
            (Swizzle::SW_64KB_S, Tex3d, 16, 1, [33, 17, 40], 6,
                (1966080, 3, 0xec9c_fd44_b89c_2fd5)),
            (Swizzle::LINEAR, Tex3d, 4, 1, [9, 7, 5], 3,
                (16640, 3, 0x6d5b_351d_4a3d_7b5a)),
        ];
        for (swizzle, dimension, element_bytes, block, extent, mips, expected) in cases {
            let [width, height, depth] = extent;
            let d = Desc {
                dimension,
                width,
                height,
                depth,
                mips,
                element_bytes,
                block,
                samples: 1,
                swizzle,
            };
            let l = Layout::new(&d).unwrap();
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (mip, m) in (0..).zip(&l.mips) {
                let slices = if dimension == Tex3d { m.depth } else { depth };
                for z in 0..slices {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            for byte in l.offset(mip, x, y, z).unwrap().to_le_bytes() {
                                h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                            }
                        }
                    }
                }
            }
            assert_eq!((l.size, l.first_tail_mip, h), expected, "{d:?}");
        }
    }

    /// The smaller mips lie first: they are read from the memory that holds
    /// them alone, as from the whole texture's.
    #[test]
    fn smaller_mips_need_only_the_start_of_the_texture() {
        for swizzle in [Swizzle::SW_4KB_S, Swizzle(9)] {
            let l = Layout::new(&Desc { block: 4, ..desc(1024, 1024, 9, 8, swizzle) }).unwrap();
            assert_eq!(l.bytes_from(0), l.size);
            let needs: Vec<u64> = (0..9).map(|mip| l.bytes_from(mip)).collect();
            assert!(needs.windows(2).all(|w| w[0] >= w[1]), "{needs:?}");
            assert!(needs[3] * 4 < l.size, "{needs:?}");
            let tiled: Vec<u8> = (0..l.size).map(|i| ((i * 7) >> 3) as u8).collect();
            for mip in 1..9 {
                let m = l.mips[mip as usize];
                let pitch = m.width as usize * 8;
                let read = |tiled: &[u8]| {
                    let mut linear = vec![0; pitch * m.height as usize];
                    l.detile(tiled, mip, 0, &mut linear, pitch, pitch * m.height as usize).map(|()| linear)
                };
                let len = l.bytes_from(mip) as usize;
                assert_eq!(read(&tiled[..len]), read(&tiled));
                assert_eq!(read(&tiled[..len - 1]), Err(Error::TooSmall));
            }
        }
        // Slices each hold their chain: the whole texture.
        let l = Layout::new(&Desc { depth: 2, block: 4, ..desc(1024, 1024, 9, 8, Swizzle::SW_4KB_S) }).unwrap();
        assert_eq!(l.bytes_from(4), l.size);
    }

    #[test]
    fn depth_stencil_is_two_planes() {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 1,
            format: 20,
            samples: 1,
            swizzle: Swizzle::SW_64KB_Z_X,
        })
        .unwrap();
        assert_eq!(t.planes.len(), 2);
        // 4-byte depth in 128x128 blocks, 1-byte stencil in 256x256 blocks.
        assert_eq!(t.planes[0].layout.size, 1920 * 1152 * 4);
        assert_eq!(t.planes[1].offset, t.planes[0].layout.size);
        assert_eq!(t.planes[1].layout.size, 2048 * 1280);
        assert!(!t.planes[0].layout.addressable());
    }

    #[test]
    fn texture_copies_reject_overflowing_pitches() {
        let layout = Layout::new(&desc(4, 2, 1, 4, Swizzle::LINEAR)).unwrap();
        let mut tiled = vec![0; layout.size as usize];
        let mut linear = [0; 32];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(
            layout.tile(&mut tiled, 0, 0, &linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
    }

    fn volume_pitch_layout(swizzle: Swizzle) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 2,
            ..desc(4, 2, 1, 4, swizzle)
        })
        .unwrap()
    }

    #[test]
    fn depth_pitch_rejects_overlapping_detile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let tiled = vec![0x42; l.size as usize];
            let mut linear = [0xcc; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.detile(&tiled, 0, 0, &mut linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert_eq!(linear, [0xcc; 72]);
            }
        }
    }

    #[test]
    fn depth_pitch_rejects_overlapping_tile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let mut tiled = vec![0xcc; l.size as usize];
            let linear = [0x42; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.tile(&mut tiled, 0, 0, &linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert!(tiled.iter().all(|&b| b == 0xcc));
            }
        }
    }

    #[test]
    fn depth_pitch_accepts_exact_and_padded_slices() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);

            for pitch in [36usize, 40, 64] {
                let len = pitch + 36;
                let mut tiled = vec![0; l.size as usize];

                let linear: Vec<u8> = (0..len).map(|i| i as u8).collect();

                let mut back = vec![0xcc; len];

                l.tile(&mut tiled, 0, 0, &linear, 20, pitch).unwrap();

                l.detile(&tiled, 0, 0, &mut back, 20, pitch).unwrap();

                for z in 0..2 {
                    for y in 0..2 {
                        let start = z * pitch + y * 20;

                        assert_eq!(back[start..start + 16], linear[start..start + 16]);
                    }
                }
            }
        }
    }

    #[test]
    fn volume_copy_rejects_overflowing_depth_pitch() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 3,
            ..desc(4, 2, 1, 4, Swizzle::LINEAR)
        })
        .unwrap();
        let tiled = vec![0; layout.size as usize];
        let mut linear = [0; 96];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, 16, usize::MAX),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn bad_descriptions_and_buffers_are_refused() {
        assert_eq!(
            Layout::new(&desc(0, 4, 1, 4, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 12, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 4, Swizzle(3))),
            Err(Error::Invalid)
        );
        let l = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_S)).unwrap();
        let mut out = vec![0; 64 * 64 * 4];
        assert_eq!(
            l.detile(&[0; 100], 0, 0, &mut out, 256, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(l.offset(0, 64, 0, 0), Err(Error::Invalid));
    }

    #[test]
    fn subresource_byte_span_and_overlaps_cover_all_elements() {
        use Dimension::{Tex1d, Tex3d};
        let cases = [
            // 1D linear and tiled
            Desc {
                dimension: Tex1d,
                width: 300,
                height: 1,
                depth: 1,
                mips: 6,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::LINEAR,
            },
            Desc {
                dimension: Tex1d,
                width: 300,
                height: 1,
                depth: 3,
                mips: 6,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_4KB_S,
            },
            // 2D standard + tail mips
            desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
            desc(64, 64, 7, 16, Swizzle::SW_64KB_S),
            desc(73, 39, 7, 8, Swizzle::SW_4KB_S),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            // 2D array / cubemap
            Desc {
                depth: 6,
                ..desc(64, 64, 7, 16, Swizzle::SW_64KB_S)
            },
            // 3D thin (linear) - multi-slice mips + single-slice last mip
            Desc {
                dimension: Tex3d,
                depth: 5,
                ..desc(16, 12, 4, 4, Swizzle::LINEAR)
            },
            // 3D thick (4KB_S and 64KB_S) - multi-slab, single-slab, and tail mips
            Desc {
                dimension: Tex3d,
                depth: 16,
                ..desc(32, 24, 6, 4, Swizzle::SW_4KB_S)
            },
            Desc {
                dimension: Tex3d,
                depth: 64,
                ..desc(16, 16, 4, 4, Swizzle::SW_64KB_S)
            },
            Desc {
                dimension: Tex3d,
                depth: 4,
                ..desc(16, 16, 3, 16, Swizzle::SW_64KB_S)
            },
        ];

        for d in cases {
            let l = Layout::new(&d).unwrap();
            let bpe = u64::from(d.element_bytes);
            let sub_slices = if d.dimension == Tex3d { 1 } else { l.slices };
            // Invalid mip/slice checks
            assert_eq!(l.subresource_byte_span(d.mips, 0), None);
            assert!(!l.subresource_overlaps(d.mips, 0, 0, l.size));
            assert_eq!(l.subresource_byte_span(0, sub_slices), None);
            assert!(!l.subresource_overlaps(0, sub_slices, 0, l.size));

            for slice in 0..sub_slices {
                for (mip, m) in l.mips.iter().enumerate() {
                    let mip = mip as u32;
                    let span = l.subresource_byte_span(mip, slice);
                    let multi_slab_3d =
                        d.dimension == Tex3d && m.depth.div_ceil(l.block[2]) > 1;
                    if multi_slab_3d {
                        assert_eq!(span, None, "{d:?} mip {mip}");
                    } else {
                        let (start, end) = span.expect("expected contiguous span");
                        assert!(start < end && end <= l.size, "{d:?} mip {mip} slice {slice}");
                        // Empty and non-overlapping boundary checks
                        assert!(!l.subresource_overlaps(mip, slice, start, start));
                        assert!(!l.subresource_overlaps(mip, slice, end, end + 16));
                        if start > 0 {
                            assert!(!l.subresource_overlaps(mip, slice, 0, start));
                        }
                        assert!(l.subresource_overlaps(mip, slice, start, start + 1));
                        assert!(l.subresource_overlaps(mip, slice, end - 1, end));
                    }

                    for z in 0..m.depth {
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let off = l.offset(mip, x, y, slice + z).unwrap();
                                if let Some((start, end)) = span {
                                    assert!(
                                        off >= start && off + bpe <= end,
                                        "{d:?} mip {mip} slice {slice} ({x},{y},{z}) off={off} not in [{start},{end})"
                                    );
                                }
                                assert!(
                                    l.subresource_overlaps(mip, slice, off, off + bpe),
                                    "{d:?} mip {mip} slice {slice} ({x},{y},{z}) off={off}"
                                );
                            }
                        }
                    }

                    // For multi-slab 3D, check gap between slabs does NOT overlap when standard mip
                    if multi_slab_3d && m.tail.is_none() && m.offset > 0 {
                        let slab0_end = m.offset
                            + u64::from(m.pitch)
                                * u64::from(m.rows)
                                * u64::from(l.block[2])
                                * bpe;
                        let slab1_start = l.slice_size + m.offset;
                        if slab0_end < slab1_start {
                            assert!(
                                !l.subresource_overlaps(mip, 0, slab0_end, slab1_start),
                                "{d:?} mip {mip} gap [{slab0_end},{slab1_start})"
                            );
                        }
                    }
                }
            }
        }

        // Also check thin 3D non-addressable (SW_64KB_R_X) multi-slice and single-slice spans
        let thin_3d = Layout::new(&Desc {
            dimension: Tex3d,
            depth: 4,
            ..desc(32, 32, 3, 4, Swizzle::SW_64KB_R_X)
        })
        .unwrap();
        assert!(!thin_3d.thick);
        assert_eq!(thin_3d.subresource_byte_span(0, 0), None);
        assert_eq!(thin_3d.subresource_byte_span(1, 0), None);
        assert!(thin_3d.subresource_byte_span(2, 0).is_some());
        assert!(thin_3d.subresource_overlaps(0, 0, 3 * thin_3d.slice_size, 4 * thin_3d.slice_size));
        assert!(!thin_3d.subresource_overlaps(1, 0, 2 * thin_3d.slice_size, 4 * thin_3d.slice_size));
    }

    #[test]
    fn swizzle_shifts_reconstruct_offsets_bit_for_bit() {
        fn scatter(coord: u32, shifts: u32, nbits: u32) -> u32 {
            let mut out = 0u32;
            for i in 0..nbits {
                if (coord >> i) & 1 != 0 {
                    out |= 1u32 << ((shifts >> (i * 4)) & 0xf);
                }
            }
            out
        }

        // Linear, XOR, and MSAA return None.
        assert_eq!(
            Layout::new(&desc(64, 64, 1, 4, Swizzle::LINEAR))
                .unwrap()
                .swizzle_shifts(),
            None
        );
        assert_eq!(
            Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_64KB_S_X))
                .unwrap()
                .swizzle_shifts(),
            None
        );
        assert_eq!(
            Layout::new(&Desc {
                samples: 4,
                ..desc(64, 64, 1, 4, Swizzle::SW_64KB_S)
            })
            .unwrap()
            .swizzle_shifts(),
            None
        );

        let configs = [
            (Dimension::Tex2d, Swizzle::SW_256B_S, 1u32),
            (Dimension::Tex2d, Swizzle::SW_256B_D, 1),
            (Dimension::Tex2d, Swizzle::SW_4KB_S, 1),
            (Dimension::Tex2d, Swizzle::SW_4KB_D, 1),
            (Dimension::Tex2d, Swizzle::SW_64KB_S, 1),
            (Dimension::Tex2d, Swizzle::SW_64KB_D, 1),
            (Dimension::Tex3d, Swizzle::SW_4KB_S, 12),
            (Dimension::Tex3d, Swizzle::SW_64KB_S, 20),
        ];

        for (dimension, swizzle, depth) in configs {
            for bpe in [1u32, 2, 4, 8, 16] {
                let l = Layout::new(&Desc {
                    dimension,
                    width: 67,
                    height: 35,
                    depth,
                    mips: 6,
                    element_bytes: bpe,
                    block: 1,
                    samples: 1,
                    swizzle,
                })
                .unwrap();
                let (shifts, nbits) = l.swizzle_shifts().expect("addressable tiled");
                let [bw, bh, _] = l.block;
                let block_log2 = l.alignment.trailing_zeros();

                for (mip, m) in l.mips.iter().enumerate() {
                    let mip = mip as u32;
                    let (tx, ty) = m.tail.map_or((0, 0), |t| (t.x, t.y));
                    let slices = if dimension == Dimension::Tex3d {
                        m.depth
                    } else {
                        l.slices
                    };
                    for z in 0..slices {
                        let (s, iz) = l.split(z);
                        let base = u64::from(s) * l.slice_size + m.offset;
                        let z_off = scatter(iz, shifts[2], nbits[2]);
                        // Sample coordinates across block boundaries and edges.
                        let ys: Vec<u32> = (0..m.height.min(18))
                            .chain(m.height.saturating_sub(4)..m.height)
                            .collect();
                        let xs: Vec<u32> = (0..m.width.min(18))
                            .chain(m.width.saturating_sub(4)..m.width)
                            .collect();
                        for &y in &ys {
                            let ey = y + ty;
                            let by = ey / bh;
                            let y_off = scatter(ey % bh, shifts[1], nbits[1]);
                            for &x in &xs {
                                let ex = x + tx;
                                let bx = ex / bw;
                                let x_off = scatter(ex % bw, shifts[0], nbits[0]);
                                let block_idx = u64::from(by) * u64::from(m.pitch / bw) + u64::from(bx);
                                let got = base
                                    + (block_idx << block_log2)
                                    + u64::from(x_off | y_off | z_off);
                                let want = l.offset(mip, x, y, z).unwrap();
                                assert_eq!(
                                    got, want,
                                    "{dimension:?} {swizzle:?} bpe={bpe} mip={mip} ({x},{y},{z})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wide_texture_spills_runs_buffer_and_round_trips() {
        // Width > 512 elements exercises the heap-spill path for runs as well as
        // the 4-row 16B and 2-row 32B micro-tile fast paths.
        for (swizzle, bpe) in [
            (Swizzle::SW_64KB_S, 16),
            (Swizzle::SW_64KB_D, 16),
            (Swizzle::SW_4KB_S, 8),
        ] {
            let l = Layout::new(&desc(600, 9, 1, bpe, swizzle)).unwrap();
            let n = bpe as usize;
            let row_pitch = 600 * n + 5;
            let linear: Vec<u8> = (0..9 * row_pitch)
                .map(|i| (i.wrapping_mul(31) ^ (i >> 7)) as u8)
                .collect();
            let mut tiled = vec![0u8; l.size as usize];
            let mut back = vec![0xaa; linear.len()];
            l.tile(&mut tiled, 0, 0, &linear, row_pitch, linear.len()).unwrap();
            l.detile(&tiled, 0, 0, &mut back, row_pitch, linear.len()).unwrap();
            for y in 0..9 {
                let start = y * row_pitch;
                assert_eq!(back[start..start + 600 * n], linear[start..start + 600 * n]);
                assert!(back[start + 600 * n..start + row_pitch].iter().all(|&b| b == 0xaa));
            }
        }
    }

    #[test]
    fn xor_modes_are_bijections_and_round_trip_all_dimensions_and_bpe() {
        let all_2d_xor = [
            Swizzle::SW_4KB_S_X,
            Swizzle::SW_4KB_D_X,
            Swizzle::SW_4KB_R_X,
            Swizzle::SW_64KB_Z_X,
            Swizzle::SW_64KB_S_X,
            Swizzle::SW_64KB_D_X,
            Swizzle::SW_64KB_R_X,
            Swizzle::SW_64KB_S_T,
            Swizzle::SW_64KB_D_T,
        ];
        let configs = [
            PipeConfig::SERIES_X,
            PipeConfig::SERIES_S,
            PipeConfig::SERIES_X.with_xor(0x55),
            PipeConfig::SERIES_S.with_xor(0x3a),
        ];

        // 2D + 2D array + mip tails across all 9 XOR/T modes and all 5 element sizes (1..=16B).
        for swizzle in all_2d_xor {
            for bpe in [1u32, 2, 4, 8, 16] {
                let cfg = configs[(swizzle.0 as usize + bpe as usize) % configs.len()];
                let d = Desc {
                    dimension: Dimension::Tex2d,
                    width: 67,
                    height: 39,
                    depth: 2,
                    mips: 7,
                    element_bytes: bpe,
                    block: 1,
                    samples: 1,
                    swizzle,
                };
                let l = Layout::with_pipe_config(&d, cfg).unwrap();
                assert!(l.can_tile(), "{swizzle:?} bpe={bpe}");
                assert!(!l.addressable(), "XOR mode stays outside shift-only addressable()");
                let mut seen = vec![false; l.size as usize];
                let mut tiled = vec![0x5au8; l.size as usize];
                let n = bpe as usize;
                for slice in 0..d.depth {
                    for mip in 0..d.mips {
                        let m = l.mips[mip as usize];
                        let active = m.width as usize * n;
                        let row = active + 7;
                        let plane = row * m.height as usize + 5;
                        let linear: Vec<u8> = (0..plane)
                            .map(|i| (i.wrapping_mul(19) ^ (mip as usize * 31) ^ (slice as usize * 7)) as u8)
                            .collect();
                        // tile -> detile == identity
                        l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                        let mut back = vec![0xcc; linear.len()];
                        l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                        for y in 0..m.height {
                            let start = y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active]);
                            assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice).unwrap() as usize;
                                assert_eq!(tiled[at..at + n], linear[start + x as usize * n..][..n]);
                                assert!(at + n <= seen.len());
                                assert!(at.is_multiple_of(n));
                                assert!(!seen[at], "{swizzle:?} bpe={bpe} mip={mip} slice={slice} ({x},{y}) collision");
                                seen[at] = true;
                            }
                        }
                        // detile -> tile == identity on touched bytes
                        let mut retiled = vec![0xee; l.size as usize];
                        l.tile(&mut retiled, mip, slice, &back, row, plane).unwrap();
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice).unwrap() as usize;
                                assert_eq!(retiled[at..at + n], tiled[at..at + n]);
                            }
                        }
                    }
                }
            }
        }

        // 1D, BC1 (8B, 4x4), BC7 (16B, 4x4), 3D thick (4KB_S_X, 64KB_S_X, 64KB_S_T, 64KB_D_X), and 3D thin (64KB_R_X, 64KB_Z_X).
        let extra = [
            Desc { dimension: Dimension::Tex1d, width: 131, height: 1, depth: 3, mips: 6, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_4KB_S_X },
            Desc { dimension: Dimension::Tex1d, width: 257, height: 1, depth: 2, mips: 5, element_bytes: 16, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_R_X },
            Desc { dimension: Dimension::Tex2d, width: 140, height: 100, depth: 2, mips: 7, element_bytes: 8, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S_X },
            Desc { dimension: Dimension::Tex2d, width: 256, height: 256, depth: 1, mips: 9, element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_D_T },
            Desc { dimension: Dimension::Tex2d, width: 113, height: 77, depth: 1, mips: 6, element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_4KB_R_X },
            Desc { dimension: Dimension::Tex3d, width: 35, height: 19, depth: 12, mips: 5, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_4KB_S_X },
            Desc { dimension: Dimension::Tex3d, width: 20, height: 18, depth: 20, mips: 4, element_bytes: 8, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S_X },
            Desc { dimension: Dimension::Tex3d, width: 20, height: 18, depth: 20, mips: 4, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S_T },
            Desc { dimension: Dimension::Tex3d, width: 17, height: 13, depth: 18, mips: 4, element_bytes: 16, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_D_X },
            Desc { dimension: Dimension::Tex3d, width: 33, height: 21, depth: 5, mips: 4, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_R_X },
            Desc { dimension: Dimension::Tex3d, width: 25, height: 17, depth: 4, mips: 4, element_bytes: 2, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_Z_X },
        ];
        for (idx, d) in extra.into_iter().enumerate() {
            let cfg = configs[idx % configs.len()];
            let l = Layout::with_pipe_config(&d, cfg).unwrap();
            assert!(l.can_tile(), "{d:?}");
            let mut seen = vec![false; l.size as usize];
            let mut tiled = vec![0u8; l.size as usize];
            let n = d.element_bytes as usize;
            let slices = if d.dimension == Dimension::Tex3d { 1 } else { d.depth };
            for slice in 0..slices {
                for mip in 0..d.mips {
                    let m = l.mips[mip as usize];
                    let active = m.width as usize * n;
                    let row = active + 5;
                    let plane = row * m.height as usize + 3;
                    let linear: Vec<u8> = (0..plane * m.depth as usize)
                        .map(|i| (i.wrapping_mul(11) ^ (mip as usize * 23) ^ idx) as u8)
                        .collect();
                    l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                    let mut back = vec![0xaa; linear.len()];
                    l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                    for z in 0..m.depth {
                        let base = z as usize * plane;
                        for y in 0..m.height {
                            let start = base + y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active], "{d:?} mip={mip} z={z} y={y}");
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                                assert_eq!(tiled[at..at + n], linear[start + x as usize * n..][..n]);
                                assert!(!seen[at], "{d:?} mip={mip} ({x},{y},{z}) collision");
                                seen[at] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn msaa_xor_modes_are_bijections_and_round_trip() {
        for swizzle in [Swizzle::SW_64KB_R_X, Swizzle::SW_64KB_Z_X] {
            for samples in [2u32, 4, 8] {
                for bpe in [1u32, 2, 4, 8, 16] {
                    let cfg = if samples == 4 {
                        PipeConfig::SERIES_S.with_xor(0x27)
                    } else {
                        PipeConfig::SERIES_X.with_xor(0x13)
                    };
                    let d = Desc {
                        dimension: Dimension::Tex2d,
                        width: 45,
                        height: 29,
                        depth: 2,
                        mips: 1,
                        element_bytes: bpe,
                        block: 1,
                        samples,
                        swizzle,
                    };
                    let l = Layout::with_pipe_config(&d, cfg).unwrap();
                    assert!(l.can_tile(), "{swizzle:?} samples={samples} bpe={bpe}");
                    let n = bpe as usize;
                    let row = d.width as usize * n + 9;
                    let mut seen = vec![false; l.size as usize];
                    let mut tiled = vec![0u8; l.size as usize];
                    let mut expected_samples = Vec::new();

                    // Tile all slices and samples into the same tiled buffer without collisions.
                    for slice in 0..d.depth {
                        for sample in 0..samples {
                            let linear: Vec<u8> = (0..row * d.height as usize)
                                .map(|i| (i.wrapping_mul(7) ^ (sample as usize * 53) ^ (slice as usize * 17)) as u8)
                                .collect();
                            l.tile_sample(&mut tiled, 0, slice, sample, &linear, row, 0)
                                .unwrap();
                            expected_samples.push((slice, sample, linear));
                        }
                    }

                    // Verify every (x, y, slice, sample) maps uniquely and detiles bit-exact.
                    for (slice, sample, linear) in &expected_samples {
                        let mut back = vec![0xdd; linear.len()];
                        l.detile_sample(&tiled, 0, *slice, *sample, &mut back, row, 0)
                            .unwrap();
                        let active = d.width as usize * n;
                        for y in 0..d.height {
                            let start = y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active]);
                            assert!(back[start + active..start + row].iter().all(|&b| b == 0xdd));
                            for x in 0..d.width {
                                let at = l.offset_sample(0, x, y, *slice, *sample).unwrap() as usize;
                                assert_eq!(tiled[at..at + n], linear[start + x as usize * n..][..n]);
                                assert!(at + n <= seen.len());
                                assert!(at.is_multiple_of(n));
                                assert!(!seen[at], "{swizzle:?} {samples}x bpe={bpe} ({x},{y},{slice},s={sample}) collision");
                                seen[at] = true;
                            }
                        }
                    }

                    // Out-of-range sample is rejected as Invalid.
                    assert_eq!(l.offset_sample(0, 0, 0, 0, samples), Err(Error::Invalid));
                }
            }
        }

        // Hardware-invalid MSAA on standard swizzle stays Unsupported for CPU tiling.
        let bad_msaa = Layout::new(&Desc {
            samples: 4,
            ..desc(32, 32, 1, 4, Swizzle::SW_64KB_S)
        })
        .unwrap();
        assert!(!bad_msaa.can_tile());
        assert_eq!(bad_msaa.offset_sample(0, 0, 0, 0, 0), Err(Error::Unsupported));
    }

    #[test]
    fn xor_and_msaa_offsets_match_amd_addrlib_vectors() {
        // Hand-verified against Mesa AMD addrlib GFX10.3 RB+ tables.
        let r_sx = Layout::with_pipe_config(
            &Desc {
                depth: 4,
                ..desc(256, 256, 1, 4, Swizzle::SW_64KB_R_X)
            },
            PipeConfig::SERIES_X,
        )
        .unwrap();
        let slice_sz = r_sx.slice_size;
        for (x, y, z, expected) in [
            (0u32, 0u32, 0u32, 0x0u64),
            (1, 0, 0, 0x4),
            (4, 0, 0, 0x40),
            (8, 0, 0, 0x1000),
            (0, 8, 0, 0x2000),
            (16, 16, 0, 0x100),
            (64, 64, 0, 0xcc00),
            (128, 0, 0, 0x10000 + 0x8100),
            (0, 0, 1, slice_sz + 0x800),
            (13, 27, 3, 3 * slice_sz + 0x3f74),
        ] {
            assert_eq!(r_sx.offset(0, x, y, z), Ok(expected), "({x},{y},{z})");
        }

        // 4x MSAA SW_64KB_Z_X Series X.
        let z_msaa = Layout::with_pipe_config(
            &Desc {
                depth: 2,
                samples: 4,
                ..desc(64, 64, 1, 4, Swizzle::SW_64KB_Z_X)
            },
            PipeConfig::SERIES_X,
        )
        .unwrap();
        assert_eq!(z_msaa.offset_sample(0, 0, 0, 0, 0), Ok(0x0));
        assert_eq!(z_msaa.offset_sample(0, 0, 0, 0, 1), Ok(0x4));
        assert_eq!(z_msaa.offset_sample(0, 0, 0, 0, 2), Ok(0x8));
        assert_eq!(z_msaa.offset_sample(0, 0, 0, 0, 3), Ok(0xc));
        assert_eq!(z_msaa.offset_sample(0, 5, 7, 1, 2), Ok(z_msaa.slice_size + 0xc4b8));

        // SW_64KB_S_T Series S: PRT _T mode is invariant across slice Z inside each slice.
        let st_ss = Layout::with_pipe_config(
            &Desc {
                depth: 3,
                ..desc(128, 128, 1, 4, Swizzle::SW_64KB_S_T)
            },
            PipeConfig::SERIES_S,
        )
        .unwrap();
        assert_eq!(st_ss.offset(0, 13, 27, 0), Ok(0x7b4));
        assert_eq!(st_ss.offset(0, 13, 27, 2), Ok(2 * st_ss.slice_size + 0x7b4));

        // Rebinding pipe config via `with_config` updates XOR tables and `pipe_bank_xor`.
        let r_ss = r_sx.with_config(PipeConfig::SERIES_S).unwrap();
        assert_eq!(r_ss.pipe_config(), PipeConfig::SERIES_S);
        assert_ne!(r_sx.offset(0, 13, 27, 0), r_ss.offset(0, 13, 27, 0));

        // All 15 valid RB+ (pipes_log2, pkrs_log2) configs are accepted and produce bijections.
        let all_15 = [
            (0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (3, 1), (2, 2), (3, 2),
            (4, 2), (3, 3), (4, 3), (5, 3), (4, 4), (5, 4), (6, 4), (5, 5), (6, 5),
        ];
        for (pipes_log2, pkrs_log2) in all_15 {
            let cfg = PipeConfig { pipes_log2, pkrs_log2, pipe_bank_xor: 0x15 };
            let l = Layout::with_pipe_config(&desc(64, 64, 1, 4, Swizzle::SW_64KB_R_X), cfg).unwrap();
            let mut seen = vec![false; l.size as usize];
            for y in 0..64 {
                for x in 0..64 {
                    let at = l.offset(0, x, y, 0).unwrap() as usize;
                    assert!(!seen[at], "cfg ({pipes_log2},{pkrs_log2}) collision at ({x},{y})");
                    seen[at] = true;
                }
            }
        }
        assert_eq!(
            Layout::with_pipe_config(
                &desc(64, 64, 1, 4, Swizzle::SW_64KB_R_X),
                PipeConfig { pipes_log2: 5, pkrs_log2: 1, pipe_bank_xor: 0 }
            ),
            Err(Error::Invalid)
        );
    }
}
