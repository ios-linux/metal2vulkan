//! Deterministic unit tests for [`super::joined`], which merges a blit's deferred closing image
//! barriers (`back`) with the immediately following blit or render pass's leading image barriers
//! (`away`) into a single `vkCmdPipelineBarrier2`.

use super::joined;
use ash::vk::{self, Handle};

const UNDEFINED: vk::ImageLayout = vk::ImageLayout::UNDEFINED;
const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;
const READ_ONLY: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
const ATTACHMENT: vk::ImageLayout = vk::ImageLayout::ATTACHMENT_OPTIMAL;
const FEEDBACK: vk::ImageLayout = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
const TRANSFER_SRC: vk::ImageLayout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
const TRANSFER_DST: vk::ImageLayout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;

fn img(id: u64) -> vk::Image {
    vk::Image::from_raw(id)
}

fn range(
    aspect: vk::ImageAspectFlags,
    level: u32,
    levels: u32,
    layer: u32,
    layers: u32,
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspect,
        base_mip_level: level,
        level_count: levels,
        base_array_layer: layer,
        layer_count: layers,
    }
}

fn color_range(level: u32, levels: u32, layer: u32, layers: u32) -> vk::ImageSubresourceRange {
    range(vk::ImageAspectFlags::COLOR, level, levels, layer, layers)
}

fn back_barrier(
    image: vk::Image,
    subresource_range: vk::ImageSubresourceRange,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    written: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    let src_access = if written {
        vk::AccessFlags2::TRANSFER_WRITE
    } else {
        vk::AccessFlags2::NONE
    };
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(src_access)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(subresource_range)
}

fn away_barrier(
    image: vk::Image,
    subresource_range: vk::ImageSubresourceRange,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(subresource_range)
}

#[test]
fn joined_empty_and_disjoint_barriers_merge_into_one() {
    let mut out = Vec::new();
    assert!(joined(&[], &[], &mut out));
    assert!(out.is_empty());

    let b1 = back_barrier(img(1), color_range(0, 1, 0, 1), TRANSFER_DST, READ_ONLY, true);
    let a2 = away_barrier(
        img(2),
        color_range(0, 1, 0, 1),
        READ_ONLY,
        ATTACHMENT,
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    );

    assert!(joined(&[], &[a2], &mut out));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].image.as_raw(), img(2).as_raw());
    assert_eq!((out[0].old_layout.as_raw(), out[0].new_layout.as_raw()), (READ_ONLY.as_raw(), ATTACHMENT.as_raw()));

    assert!(joined(&[b1], &[], &mut out));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].image.as_raw(), img(1).as_raw());
    assert_eq!((out[0].old_layout.as_raw(), out[0].new_layout.as_raw()), (TRANSFER_DST.as_raw(), READ_ONLY.as_raw()));

    // Disjoint images join into one barrier containing both transitions.
    assert!(joined(&[b1], &[a2], &mut out));
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].image.as_raw(), img(2).as_raw());
    assert_eq!((out[0].old_layout.as_raw(), out[0].new_layout.as_raw()), (READ_ONLY.as_raw(), ATTACHMENT.as_raw()));
    assert_eq!(out[1].image.as_raw(), img(1).as_raw());
    assert_eq!((out[1].old_layout.as_raw(), out[1].new_layout.as_raw()), (TRANSFER_DST.as_raw(), READ_ONLY.as_raw()));

    // Same image, disjoint mip level, array layer, and aspect all join cleanly.
    let same_img_other_mip = away_barrier(
        img(1),
        color_range(1, 1, 0, 1),
        READ_ONLY,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(joined(&[b1], &[same_img_other_mip], &mut out));
    assert_eq!(out.len(), 2);

    let same_img_other_layer = away_barrier(
        img(1),
        color_range(0, 1, 1, 1),
        READ_ONLY,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(joined(&[b1], &[same_img_other_layer], &mut out));
    assert_eq!(out.len(), 2);

    let depth_back = back_barrier(
        img(3),
        range(vk::ImageAspectFlags::DEPTH, 0, 1, 0, 1),
        TRANSFER_DST,
        READ_ONLY,
        true,
    );
    let stencil_away = away_barrier(
        img(3),
        range(vk::ImageAspectFlags::STENCIL, 0, 1, 0, 1),
        READ_ONLY,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(joined(&[depth_back], &[stencil_away], &mut out));
    assert_eq!(out.len(), 2);
}

#[test]
fn joined_identical_subresource_collapses_or_elides_transition() {
    let mut out = Vec::new();
    let r = color_range(0, 1, 0, 1);

    // 1. Direct collapse: TRANSFER_DST -> READ_ONLY + READ_ONLY -> ATTACHMENT
    //    => single TRANSFER_DST -> ATTACHMENT transition.
    let b = back_barrier(img(1), r, TRANSFER_DST, READ_ONLY, true);
    let a = away_barrier(
        img(1),
        r,
        READ_ONLY,
        ATTACHMENT,
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    );
    assert!(joined(&[b], &[a], &mut out));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].image.as_raw(), img(1).as_raw());
    assert_eq!((out[0].old_layout.as_raw(), out[0].new_layout.as_raw()), (TRANSFER_DST.as_raw(), ATTACHMENT.as_raw()));
    assert_eq!(
        out[0].src_stage_mask.as_raw(),
        (vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::ALL_COMMANDS).as_raw()
    );
    assert_eq!(
        out[0].src_access_mask.as_raw(),
        (vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::MEMORY_WRITE).as_raw()
    );
    assert_eq!(out[0].dst_stage_mask.as_raw(), vk::PipelineStageFlags2::ALL_COMMANDS.as_raw());
    assert_eq!(
        out[0].dst_access_mask.as_raw(),
        (vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE).as_raw()
    );

    // 2. Direct collapse: TRANSFER_DST -> READ_ONLY + READ_ONLY -> TRANSFER_SRC
    //    => single TRANSFER_DST -> TRANSFER_SRC transition.
    let to_src = away_barrier(
        img(1),
        r,
        READ_ONLY,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(joined(&[b], &[to_src], &mut out));
    assert_eq!(out.len(), 1);
    assert_eq!(
        (out[0].old_layout.as_raw(), out[0].new_layout.as_raw()),
        (TRANSFER_DST.as_raw(), TRANSFER_SRC.as_raw())
    );
    assert_eq!(out[0].dst_stage_mask.as_raw(), vk::PipelineStageFlags2::COPY.as_raw());
    assert_eq!(out[0].dst_access_mask.as_raw(), vk::AccessFlags2::TRANSFER_READ.as_raw());

    // 3. Same-layout round-trip elision (e.g. consecutive partial glyph atlas uploads):
    //    TRANSFER_DST -> READ_ONLY + READ_ONLY -> TRANSFER_DST => 0 image barriers.
    let to_dst = away_barrier(
        img(1),
        r,
        READ_ONLY,
        TRANSFER_DST,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_WRITE,
    );
    assert!(joined(&[b], &[to_dst], &mut out));
    assert!(out.is_empty(), "no-op TRANSFER_DST -> TRANSFER_DST elided");

    // 4. Whole-subresource discard preserves UNDEFINED old_layout.
    let discard = away_barrier(
        img(1),
        r,
        UNDEFINED,
        TRANSFER_DST,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_WRITE,
    );
    assert!(joined(&[b], &[discard], &mut out));
    assert_eq!(out.len(), 1);
    assert_eq!((out[0].old_layout.as_raw(), out[0].new_layout.as_raw()), (UNDEFINED.as_raw(), TRANSFER_DST.as_raw()));
    assert_eq!(
        out[0].src_access_mask.as_raw(),
        (vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::MEMORY_WRITE).as_raw()
    );

    // 5. Mixed batch: one elided match + one disjoint `back` + one disjoint `away`.
    let b_disjoint = back_barrier(img(2), r, TRANSFER_SRC, READ_ONLY, false);
    let a_disjoint = away_barrier(
        img(3),
        r,
        READ_ONLY,
        ATTACHMENT,
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    );
    assert!(joined(&[b, b_disjoint], &[to_dst, a_disjoint], &mut out));
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].image.as_raw(), img(3).as_raw());
    assert_eq!(out[1].image.as_raw(), img(2).as_raw());

    // 6. 3D texture range using REMAINING_ARRAY_LAYERS matches identically and collapses.
    let r3d = color_range(0, 1, 0, vk::REMAINING_ARRAY_LAYERS);
    let b3d = back_barrier(img(4), r3d, TRANSFER_DST, READ_ONLY, true);
    let a3d = away_barrier(
        img(4),
        r3d,
        READ_ONLY,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(joined(&[b3d], &[a3d], &mut out));
    assert_eq!(out.len(), 1);
    assert_eq!(
        (out[0].old_layout.as_raw(), out[0].new_layout.as_raw()),
        (TRANSFER_DST.as_raw(), TRANSFER_SRC.as_raw())
    );
}

#[test]
fn joined_rejects_partial_overlaps_mismatches_and_transfers() {
    let mut out = Vec::new();

    // Partial mip overlap (e.g. mipmap chain back 0..2 vs single-level away 0..1).
    let b_mips = back_barrier(img(1), color_range(0, 2, 0, 1), TRANSFER_SRC, READ_ONLY, false);
    let a_mip0 = away_barrier(
        img(1),
        color_range(0, 1, 0, 1),
        READ_ONLY,
        TRANSFER_DST,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_WRITE,
    );
    assert!(!joined(&[b_mips], &[a_mip0], &mut out));
    assert!(out.is_empty());

    // Partial array layer overlap.
    let b_layers = back_barrier(img(1), color_range(0, 1, 0, 2), TRANSFER_DST, READ_ONLY, true);
    let a_layer1 = away_barrier(
        img(1),
        color_range(0, 1, 1, 1),
        READ_ONLY,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(!joined(&[b_layers], &[a_layer1], &mut out));
    assert!(out.is_empty());

    // Partial aspect overlap (DEPTH | STENCIL vs DEPTH).
    let b_ds = back_barrier(
        img(1),
        range(
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            0,
            1,
            0,
            1,
        ),
        TRANSFER_DST,
        READ_ONLY,
        true,
    );
    let a_d = away_barrier(
        img(1),
        range(vk::ImageAspectFlags::DEPTH, 0, 1, 0, 1),
        READ_ONLY,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(!joined(&[b_ds], &[a_d], &mut out));
    assert!(out.is_empty());

    // REMAINING_ARRAY_LAYERS vs fixed single layer.
    let b_rem = back_barrier(
        img(1),
        color_range(0, 1, 0, vk::REMAINING_ARRAY_LAYERS),
        TRANSFER_DST,
        READ_ONLY,
        true,
    );
    assert!(!joined(&[b_rem], &[a_mip0], &mut out));
    assert!(out.is_empty());

    // Layout mismatch (back moved to READ_ONLY, away expects GENERAL).
    let b_ro = back_barrier(img(1), color_range(0, 1, 0, 1), TRANSFER_DST, READ_ONLY, true);
    let a_gen = away_barrier(
        img(1),
        color_range(0, 1, 0, 1),
        GENERAL,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(!joined(&[b_ro], &[a_gen], &mut out));
    assert!(out.is_empty());

    // Queue family ownership transfer is rejected.
    let b_qfot = b_ro.src_queue_family_index(0).dst_queue_family_index(1);
    assert!(!joined(&[b_qfot], &[], &mut out));
    assert!(out.is_empty());

    // Duplicate `away` entries matching the same `back` entry are rejected.
    let a_dup = away_barrier(
        img(1),
        color_range(0, 1, 0, 1),
        READ_ONLY,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(!joined(&[b_ro], &[a_dup, a_dup], &mut out));
    assert!(out.is_empty());
}

fn pass_back_barrier(
    image: vk::Image,
    subresource_range: vk::ImageSubresourceRange,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(subresource_range)
}

#[test]
fn joined_render_pass_closing_transitions_collapse_and_elide() {
    let mut out = Vec::new();
    let r = color_range(0, 1, 0, 1);

    // 1. Back-to-back render passes on the same color attachment:
    //    ATTACHMENT -> READ_ONLY + READ_ONLY -> ATTACHMENT => elided completely (0 image moves).
    let pass_back = pass_back_barrier(img(1), r, ATTACHMENT, READ_ONLY);
    let pass_away = away_barrier(
        img(1),
        r,
        READ_ONLY,
        ATTACHMENT,
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    );
    assert!(joined(&[pass_back], &[pass_away], &mut out));
    assert!(
        out.is_empty(),
        "no-op ATTACHMENT -> READ_ONLY -> ATTACHMENT round-trip elided"
    );

    // 2. Render pass followed by blit copy/readback:
    //    ATTACHMENT -> READ_ONLY + READ_ONLY -> TRANSFER_SRC => direct ATTACHMENT -> TRANSFER_SRC.
    let blit_src = away_barrier(
        img(1),
        r,
        READ_ONLY,
        TRANSFER_SRC,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );
    assert!(joined(&[pass_back], &[blit_src], &mut out));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].image.as_raw(), img(1).as_raw());
    assert_eq!(
        (out[0].old_layout.as_raw(), out[0].new_layout.as_raw()),
        (ATTACHMENT.as_raw(), TRANSFER_SRC.as_raw())
    );
    assert_eq!(
        out[0].src_stage_mask.as_raw(),
        vk::PipelineStageFlags2::ALL_COMMANDS.as_raw()
    );
    assert_eq!(
        out[0].src_access_mask.as_raw(),
        vk::AccessFlags2::MEMORY_WRITE.as_raw()
    );
    assert_eq!(
        out[0].dst_stage_mask.as_raw(),
        vk::PipelineStageFlags2::COPY.as_raw()
    );
    assert_eq!(
        out[0].dst_access_mask.as_raw(),
        vk::AccessFlags2::TRANSFER_READ.as_raw()
    );

    // 3. Feedback-loop pass followed by another render pass on the same single-mip/layer target:
    //    FEEDBACK -> READ_ONLY + READ_ONLY -> ATTACHMENT => direct FEEDBACK -> ATTACHMENT.
    let feedback_back = pass_back_barrier(img(1), r, FEEDBACK, READ_ONLY);
    assert!(joined(&[feedback_back], &[pass_away], &mut out));
    assert_eq!(out.len(), 1);
    assert_eq!(
        (out[0].old_layout.as_raw(), out[0].new_layout.as_raw()),
        (FEEDBACK.as_raw(), ATTACHMENT.as_raw())
    );

    // 4. Multi-mip feedback-loop pass closing whole image + next pass targeting only mip 0:
    //    partial overlap rejected so caller settles the whole-image move home first.
    let feedback_whole = pass_back_barrier(img(1), color_range(0, 4, 0, 1), FEEDBACK, READ_ONLY);
    assert!(!joined(&[feedback_whole], &[pass_away], &mut out));
    assert!(out.is_empty());

    // 5. Color + depth-stencil pass followed by a pass reusing depth-stencil and switching color:
    //    depth-stencil elided; old color moves home and new color moves to attachment in one call.
    let ds_range = range(
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        0,
        1,
        0,
        1,
    );
    let ds_back = pass_back_barrier(img(2), ds_range, ATTACHMENT, READ_ONLY);
    let ds_away = away_barrier(
        img(2),
        ds_range,
        READ_ONLY,
        ATTACHMENT,
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    );
    let next_color = away_barrier(
        img(3),
        r,
        READ_ONLY,
        ATTACHMENT,
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    );
    assert!(joined(&[pass_back, ds_back], &[next_color, ds_away], &mut out));
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].image.as_raw(), img(3).as_raw());
    assert_eq!(
        (out[0].old_layout.as_raw(), out[0].new_layout.as_raw()),
        (READ_ONLY.as_raw(), ATTACHMENT.as_raw())
    );
    assert_eq!(out[1].image.as_raw(), img(1).as_raw());
    assert_eq!(
        (out[1].old_layout.as_raw(), out[1].new_layout.as_raw()),
        (ATTACHMENT.as_raw(), READ_ONLY.as_raw())
    );
}
