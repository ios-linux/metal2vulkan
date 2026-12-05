//! The image barriers that move an image whole to the feedback layout at its pass's first read of
//! it (`RenderCommandEncoder::feedback_moves`): one of the whole image where the pass renders its
//! attachment at home, so every level and layer is in one layout; else the attachment's level and
//! layer apart, from the layout the pass renders it in, and the rest from home. Either way every
//! level and layer of the image moves exactly once, from the layout it is in, to the feedback
//! layout.

use super::{feedback_barriers, Move, Moved};
use ash::vk;

const LOOPED: vk::ImageLayout = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;
const ATTACHMENT: vk::ImageLayout = vk::ImageLayout::ATTACHMENT_OPTIMAL;
const READ_ONLY: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

/// The colour range of `levels` levels from `level` and `layers` layers from `layer`.
fn range(level: u32, levels: u32, layer: u32, layers: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: level,
        level_count: levels,
        base_array_layer: layer,
        layer_count: layers,
    }
}

/// The move of an image of `levels` levels and `layers` layers whose attachment the pass renders
/// at `(level, layer)` in `from`, the rest of the image at `home`.
fn moved(
    [levels, layers]: [u32; 2],
    (level, layer): (u32, u32),
    from: vk::ImageLayout,
    home: vk::ImageLayout,
) -> Move {
    Move {
        moved: Moved {
            hazard: 1,
            image: vk::Image::default(),
            whole: range(0, levels, 0, layers),
            home,
        },
        rendered: range(level, 1, layer, 1),
        from,
    }
}

/// The raw layout each level and layer of an image of `levels` levels and `layers` layers moves
/// from, level by level and layer by layer, `None` for one no barrier moves; each barrier moves to
/// the feedback layout, and none moves a level and layer another moves.
fn coverage(
    barriers: &[vk::ImageMemoryBarrier2<'_>],
    [levels, layers]: [u32; 2],
) -> Vec<Option<i32>> {
    let mut from = vec![None; (levels * layers) as usize];
    for b in barriers {
        assert_eq!(b.new_layout.as_raw(), LOOPED.as_raw(), "to the feedback layout");
        let r = b.subresource_range;
        assert_eq!(r.aspect_mask.as_raw(), vk::ImageAspectFlags::COLOR.as_raw());
        assert!(r.level_count > 0 && r.layer_count > 0, "no empty range");
        for level in r.base_mip_level..r.base_mip_level + r.level_count {
            for layer in r.base_array_layer..r.base_array_layer + r.layer_count {
                assert!(level < levels && layer < layers, "({level}, {layer}) in the image");
                let at = &mut from[(level * layers + layer) as usize];
                assert_eq!(*at, None, "({level}, {layer}) moved once");
                *at = Some(b.old_layout.as_raw());
            }
        }
    }
    from
}

/// Images of one level and layer, of several levels, of several layers and of both, each
/// attachment at a corner and inside.
const SHAPES: [([u32; 2], (u32, u32)); 7] = [
    ([1, 1], (0, 0)),
    ([2, 1], (0, 0)),
    ([2, 1], (1, 0)),
    ([1, 6], (0, 3)),
    ([3, 4], (1, 2)),
    ([4, 6], (0, 0)),
    ([4, 6], (3, 5)),
];

/// Where the pass renders the attachment at home, general or the attachment layout, one barrier
/// moves the whole image, every level and layer from home.
#[test]
fn an_image_its_pass_renders_at_home_moves_in_one_barrier() {
    for home in [GENERAL, ATTACHMENT] {
        for (shape, at) in SHAPES {
            let barriers = feedback_barriers(&[moved(shape, at, home, home)]);
            assert_eq!(barriers.len(), 1, "{shape:?} at {at:?}: one barrier");
            let r = barriers[0].subresource_range;
            assert_eq!(
                (r.base_mip_level, r.level_count, r.base_array_layer, r.layer_count),
                (0, shape[0], 0, shape[1]),
                "{shape:?} at {at:?}: the whole image"
            );
            let want = vec![Some(home.as_raw()); (shape[0] * shape[1]) as usize];
            assert_eq!(coverage(&barriers, shape), want, "{shape:?} at {at:?}");
        }
    }
}

/// Where the image's home is shader-read-only and the pass renders the attachment in the
/// attachment layout, the attachment's level and layer moves apart from that layout, and the rest
/// of the image from home, in one barrier for each range of it around the attachment: one for an
/// image of one level and layer, and at most five.
#[test]
fn an_image_its_pass_renders_away_from_home_moves_its_attachment_apart() {
    for (shape, at) in SHAPES {
        let barriers = feedback_barriers(&[moved(shape, at, ATTACHMENT, READ_ONLY)]);
        let (level, layer) = at;
        let ranges = usize::from(level > 0)
            + usize::from(level + 1 < shape[0])
            + usize::from(layer > 0)
            + usize::from(layer + 1 < shape[1]);
        assert_eq!(barriers.len(), 1 + ranges, "{shape:?} at {at:?}: barriers");
        let want: Vec<Option<i32>> = (0..shape[0])
            .flat_map(|l| (0..shape[1]).map(move |y| (l, y)))
            .map(|here| match here == at {
                true => Some(ATTACHMENT.as_raw()),
                false => Some(READ_ONLY.as_raw()),
            })
            .collect();
        assert_eq!(coverage(&barriers, shape), want, "{shape:?} at {at:?}");
    }
}

/// Images of one draw's moves each take their own barriers, in the order of the moves: one for an
/// image its pass renders at home, the attachment's apart for one it does not.
#[test]
fn each_image_of_a_draw_moves_by_its_own_layouts() {
    let at_home = moved([3, 2], (1, 1), GENERAL, GENERAL);
    let away = moved([2, 1], (0, 0), ATTACHMENT, READ_ONLY);
    let barriers = feedback_barriers(&[at_home, away]);
    let layouts: Vec<(i32, u32, u32)> = (barriers.iter())
        .map(|b| {
            let r = b.subresource_range;
            (b.old_layout.as_raw(), r.base_mip_level, r.level_count)
        })
        .collect();
    assert_eq!(
        layouts,
        [
            (GENERAL.as_raw(), 0, 3),
            (ATTACHMENT.as_raw(), 0, 1),
            (READ_ONLY.as_raw(), 1, 1),
        ]
    );
    assert!(feedback_barriers(&[]).is_empty(), "no move, no barrier");
}
