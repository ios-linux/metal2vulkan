//! Deterministic unit tests for [`super::Tables`] bitmask clearing and [`super::RenderScratch`]
//! capacity recycling and trimming.

use super::{Bound, RenderScratch, Tables, SCRATCH_BYTES_BOUND};
use crate::encoder::{BUFFER_SLOTS, SAMPLER_SLOTS, TEXTURE_SLOTS};
use crate::kept::KEPT_BOUND;
use crate::pass::MAX_COLOR_ATTACHMENTS;
use crate::ring::Placed;
use ash::vk;

fn assert_send<T: Send>() {}

#[test]
fn tables_bitmask_clear_resets_all_touched_slots_and_edges() {
    let mut tables = Tables::new();
    assert_eq!(tables.touched_buffers, 0);
    assert_eq!(tables.touched_textures, [0; 2]);
    assert_eq!(tables.touched_samplers, 0);
    assert_eq!(tables.copied, 0);

    // Exercise low, middle, and highest buffer slots (0..BUFFER_SLOTS).
    let last_buffer = (BUFFER_SLOTS - 1) as usize;
    for (slot, addr, len) in [(0, 0x1000u64, 64u32), (15, 0x2000, 128), (last_buffer, 0x3000, 256)]
    {
        tables.set_buffer(
            slot,
            Bound::Bytes(
                Placed {
                    address: addr,
                    buffer: vk::Buffer::null(),
                    offset: 0,
                },
                len,
            ),
        );
        assert_eq!(tables.address(slot as u32, 0), addr);
    }
    assert_eq!(
        tables.touched_buffers,
        (1u32 << 0) | (1u32 << 15) | (1u32 << last_buffer)
    );

    // Exercise texture slot word boundaries across both 64-bit mask words (0, 63, 64, 127).
    for slot in [0u32, 63, 64, TEXTURE_SLOTS - 1] {
        tables.set_texture(slot, None);
    }
    assert_eq!(
        tables.touched_textures,
        [(1u64 << 0) | (1u64 << 63), (1u64 << 0) | (1u64 << 63)]
    );

    // Exercise low, middle, and highest sampler slots (0..SAMPLER_SLOTS).
    let last_sampler = (SAMPLER_SLOTS - 1) as usize;
    for slot in [0usize, 7, last_sampler] {
        tables.set_sampler(slot, None);
    }
    assert_eq!(
        tables.touched_samplers,
        (1u16 << 0) | (1u16 << 7) | (1u16 << last_sampler)
    );

    // Clearing resets every touched slot and zeroes every dirty mask.
    tables.clear();
    assert_eq!(tables.touched_buffers, 0);
    assert_eq!(tables.touched_textures, [0; 2]);
    assert_eq!(tables.touched_samplers, 0);
    assert_eq!(tables.copied, 0);
    for (slot, bound) in tables.buffers.iter().enumerate() {
        assert!(
            matches!(bound, Bound::Empty),
            "buffer slot {slot} must be empty after clear"
        );
    }
    for (slot, texture) in tables.textures.iter().enumerate() {
        assert!(
            texture.is_none(),
            "texture slot {slot} must be empty after clear"
        );
    }
    for (slot, sampler) in tables.samplers.iter().enumerate() {
        assert!(
            sampler.is_none(),
            "sampler slot {slot} must be empty after clear"
        );
    }
}

#[test]
fn render_scratch_preserves_normal_capacity_and_trims_oversized() {
    assert_send::<RenderScratch>();

    let mut scratch = RenderScratch::new();
    scratch.push.resize(128, 0xaa);
    scratch.blocks[0].resize(64, 0xbb);
    scratch.vertex.push((0, vk::Buffer::null(), 16));
    scratch.colors.resize_with(2, || None);

    // Normal clear drops lengths to 0 while keeping capacities warm for the next pass.
    scratch.clear();
    assert!(scratch.push.is_empty());
    assert!(scratch.push.capacity() >= 128);
    assert!(scratch.blocks[0].is_empty());
    assert!(scratch.blocks[0].capacity() >= 64);
    assert!(scratch.vertex.is_empty());
    assert!(scratch.vertex.capacity() >= 1);
    assert!(scratch.colors.is_empty());
    assert!(scratch.colors.capacity() >= 2);

    // Retirement trim keeps normal-sized capacities warm for the next command buffer.
    scratch.trim();
    assert!(scratch.push.capacity() >= 128);
    assert!(scratch.blocks[0].capacity() >= 64);
    assert!(scratch.vertex.capacity() >= 1);
    assert!(scratch.colors.capacity() >= 2);

    // Oversized buffers past their retention bounds are freed on retirement trim.
    scratch.push.reserve(SCRATCH_BYTES_BOUND + 64);
    scratch.blocks[1].reserve(SCRATCH_BYTES_BOUND + 64);
    scratch.vertex.reserve(KEPT_BOUND + 8);
    scratch.colors.reserve(MAX_COLOR_ATTACHMENTS + 4);
    scratch.trim();
    assert_eq!(scratch.push.capacity(), 0);
    assert_eq!(scratch.blocks[1].capacity(), 0);
    assert_eq!(scratch.vertex.capacity(), 0);
    assert_eq!(scratch.colors.capacity(), 0);
    // Normal-sized block[0] stayed warm.
    assert!(scratch.blocks[0].capacity() >= 64);
}
