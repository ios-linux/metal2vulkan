//! Render passes: load and store actions, clear values, and what a pass does not build.
//!
//! - Metal's load actions are Vulkan's of the same name, and both plain store actions, `Unknown`
//!   and the two that resolve store (a pass that ends its rendering early loads what it stored);
//!   `CustomSampleDepthStore` is `Gap::RenderPass` of `StoreAction`.
//! - A clear color is a `float` for a float, normalized or sRGB channel, rotated for a rotated
//!   format and for `A8Unorm` held in `R8_UNORM`; an integer channel's is truncated toward zero
//!   and saturated to its width, NaN 0; a format only a shader clears (extended range, bfloat)
//!   has none.
//! - A pass over images that render as linear colour attachments alone (surface planes,
//!   `crate::tests::linear_planes`) renders them in place where every colour attachment is one and
//!   nothing else is set; a resolve into one, one beside a depth or stencil attachment, and one
//!   beside another colour attachment mix them, each rendered through its stand-in.
//! - Under a device cfg, on every device of the cfg's kind: a pass clears a mipmap level of a
//!   shader-read texture (which it moves to the attachment layout and back), an integer texture
//!   and a stencil texture, and stores each, the other level kept; a pass that loads and stores
//!   keeps the texels; a pass cut by `renderTargetWidth` and `renderTargetHeight` to less than a
//!   small level clears the whole level, its area rounded up to 32 pixels a side and cut to the
//!   level; a pass clears one slice of a 2D array, the other slices kept. A pass alone is one
//!   submission, three barriers (its two and the segment's end) and one pass, and copies no byte
//!   of the runtime's own. Each attachment's view is made once and kept with its texture, then
//!   freed with it. What Metal refuses is refused (a depth attachment of a colour format among
//!   it), what a pass does not build is a gap (a depth and a stencil attachment of two textures,
//!   and a clear depth past `[0, 1]` or NaN, among them), and either leaves the command buffer
//!   open for another encoder.
//! - Under a device cfg, a pass whose area is 33 pixels square in a 40-pixel target (the owned
//!   fixture `examples/runtime_examples.ll`): its clear reaches the whole target, the area rounded
//!   up to 64 and cut to 40, beside a draw cut to 8 by 8; a draw over the whole level, through a
//!   viewport and a scissor rectangle of the level, writes Metal's area alone; and with no scissor
//!   rectangle set, the scissor is Metal's area.

use crate::error::{Error, Gap, RenderPassKind};
use crate::pass::{clear_color, ops};
use crate::{ClearColor, LoadAction, PixelFormat, StoreAction};
use ash::vk;
use metal2vulkan::metal::format::FormatEmulation;

#[test]
fn only_full_clear_and_discard_loads_skip_the_import() {
    use crate::pass::discards_import;
    use vk::AttachmentLoadOp as Op;

    let full = [64, 64];
    let part = [32, 64];
    for op in [Op::CLEAR, Op::DONT_CARE] {
        assert!(discards_import(op, full, full, full));
        assert!(!discards_import(op, part, part, full));
        assert!(!discards_import(op, part, full, full));
    }
    assert!(!discards_import(Op::LOAD, full, full, full));
}

/// Each load action is Vulkan's of the same name, and every store action but
/// `CustomSampleDepthStore`, a gap, stores.
#[test]
fn load_actions_are_one_to_one_and_plain_store_actions_store() {
    let pairs = [
        (LoadAction::DontCare, vk::AttachmentLoadOp::DONT_CARE),
        (LoadAction::Load, vk::AttachmentLoadOp::LOAD),
        (LoadAction::Clear, vk::AttachmentLoadOp::CLEAR),
    ];
    for (load, op) in pairs {
        for (store, store_op) in [
            (StoreAction::DontCare, vk::AttachmentStoreOp::STORE),
            (StoreAction::Store, vk::AttachmentStoreOp::STORE),
            (StoreAction::Unknown, vk::AttachmentStoreOp::STORE),
            (
                StoreAction::MultisampleResolve,
                vk::AttachmentStoreOp::STORE,
            ),
            (
                StoreAction::StoreAndMultisampleResolve,
                vk::AttachmentStoreOp::STORE,
            ),
        ] {
            assert!(
                ops(load, store).ok() == Some((op, store_op)),
                "{load:?} {store:?}"
            );
        }
    }
    match ops(LoadAction::Load, StoreAction::CustomSampleDepthStore) {
        Err(Error::Unsupported(Gap::RenderPass { kind })) => {
            assert_eq!(kind, RenderPassKind::StoreAction)
        }
        other => panic!("CustomSampleDepthStore: {:?}", other.map(|_| "ops")),
    }
}

/// A pass over images that render as linear colour attachments alone (marked) renders them in
/// place where every colour attachment is marked, one or two of them, with no depth or stencil
/// attachment and no resolve into one; a resolve into a marked image, a marked one beside a depth
/// or stencil attachment, and one beside an unmarked colour attachment each mix them, rendering
/// each marked image through its stand-in. A pass that marks nothing mixes nothing, whatever it
/// sets.
#[test]
fn a_pass_of_marked_planes_alone_renders_them_in_place() {
    use crate::pass::mixes_linear;
    let none: [bool; 0] = [];
    assert!(!mixes_linear([true], none, false), "one marked plane");
    assert!(!mixes_linear([true, true], none, false), "two");
    assert!(!mixes_linear([false, false], [false], true), "none marked");
    assert!(!mixes_linear(none, none, true), "a depth pass");
    assert!(
        mixes_linear([true, false], none, false),
        "beside an unmarked colour"
    );
    assert!(
        mixes_linear([false, true], none, false),
        "after an unmarked colour"
    );
    assert!(
        mixes_linear([true], none, true),
        "beside a depth or stencil attachment"
    );
    assert!(
        mixes_linear([true, true], none, true),
        "two beside a depth or stencil attachment"
    );
    assert!(
        mixes_linear([false], [true], false),
        "a multisample attachment resolving into one"
    );
}

/// The clear values of each kind of channel.
#[test]
fn a_clear_color_is_a_float_or_a_saturated_integer() {
    let floats = |pf, emulation, c: [f64; 4]| {
        let value = clear_color(pf, emulation, ClearColor::new(c[0], c[1], c[2], c[3]))
            .unwrap_or_else(|| panic!("{pf:?}: a clear value"));
        // SAFETY: a float format's value is its float32 member.
        unsafe { value.float32 }
    };
    let direct = FormatEmulation::Direct;
    assert_eq!(
        floats(PixelFormat::RGBA8Unorm, direct, [0.2, 0.6, 0.0, 1.0]),
        [0.2, 0.6, 0.0, 1.0]
    );
    assert_eq!(
        floats(PixelFormat::RGBA16Float, direct, [1e-8, -2.5, 70000.0, 0.5]),
        [1e-8, -2.5, 70000.0, 0.5]
    );
    // `A8Unorm` held in `R8_UNORM`: Metal's alpha in red.
    let alpha = floats(
        PixelFormat::A8Unorm,
        FormatEmulation::AlphaInRed,
        [0.1, 0.2, 0.3, 0.5],
    );
    assert_eq!(alpha[0], 0.5);
    let uints = |pf, c: [f64; 4]| {
        let value = clear_color(pf, direct, ClearColor::new(c[0], c[1], c[2], c[3]))
            .unwrap_or_else(|| panic!("{pf:?}: a clear value"));
        // SAFETY: an unsigned integer format's value is its uint32 member.
        unsafe { value.uint32 }
    };
    assert_eq!(
        uints(PixelFormat::RGBA8Uint, [300.7, 2.9, -3.0, f64::NAN]),
        [255, 2, 0, 0]
    );
    assert_eq!(
        uints(PixelFormat::RGB10A2Uint, [2000.0, 1023.9, 5.5, 7.0]),
        [1023, 1023, 5, 3]
    );
    assert_eq!(
        uints(PixelFormat::RGBA32Uint, [5e9, 16777217.0, 0.0, 1.0]),
        [u32::MAX, 16777217, 0, 1]
    );
    let value = clear_color(
        PixelFormat::RGBA8Sint,
        direct,
        ClearColor::new(200.0, -200.0, -1.9, 1.9),
    )
    .expect("a clear value");
    // SAFETY: a signed integer format's value is its int32 member.
    assert_eq!(unsafe { value.int32 }, [127, -128, -1, 1]);
    let none = |pf, emulation| clear_color(pf, emulation, ClearColor::default()).is_none();
    assert!(none(PixelFormat::BGR10XR, FormatEmulation::ExtendedRange));
    assert!(none(PixelFormat::RGBA16Float, FormatEmulation::Bfloat));
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{
        each_device, each_device_with, finished, within, Arena,
    };
    use crate::tests::compute::on_device::step;
    use crate::texture::TextureObject;
    use crate::{
        ClearColor, CommandBuffer, Device, DispatchType, Error, Gap, IndexClass, Library,
        LoadAction, PixelFormat, PrimitiveType, Refusal, Region, RenderPassDescriptor,
        RenderPassKind, ScissorRect, StorageMode, StoreAction, Texture, TextureDescriptor,
        TextureType, TextureUsage, Viewport,
    };

    fn texture(
        device: &Device,
        texture_type: TextureType,
        format: PixelFormat,
        extent: [u32; 2],
        levels: u32,
        usage: TextureUsage,
        index: Option<u32>,
    ) -> Texture {
        let mut d = TextureDescriptor::new(texture_type, format, extent[0], extent[1]);
        d.mipmap_level_count = levels;
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        if texture_type == TextureType::Type2DArray {
            d.array_length = 3;
        }
        device
            .new_texture(&d, index)
            .unwrap_or_else(|error| panic!("{format:?}: {error}"))
    }

    /// The texels of `level` and `slice`, `unit` bytes each.
    fn read(texture: &Texture, level: u32, slice: u32, unit: usize) -> Vec<u8> {
        let d = texture.descriptor();
        let [w, h] = [d.width, d.height].map(|e| (e >> level).max(1));
        let row = w as usize * unit;
        let mut bytes = vec![0; row * h as usize];
        let region = Region {
            origin: [0; 3],
            size: [w, h, 1],
        };
        texture
            .get_bytes(
                &mut bytes,
                row as u64,
                (row * h as usize) as u64,
                region,
                level,
                slice,
            )
            .expect("get_bytes");
        bytes
    }

    /// Writes a pattern of `seed` over `level` and `slice`, `unit` bytes a texel, and returns it.
    fn write(texture: &Texture, level: u32, slice: u32, unit: usize, seed: u8) -> Vec<u8> {
        let d = texture.descriptor();
        let [w, h] = [d.width, d.height].map(|e| (e >> level).max(1));
        let row = w as usize * unit;
        let bytes: Vec<u8> = (0..row * h as usize)
            .map(|i| (i as u8).wrapping_mul(29).wrapping_add(seed))
            .collect();
        let region = Region {
            origin: [0; 3],
            size: [w, h, 1],
        };
        texture
            .replace_region(
                region,
                level,
                slice,
                crate::HostBytes::from(&bytes[..]),
                row as u64,
                (row * h as usize) as u64,
            )
            .expect("replace_region");
        bytes
    }

    /// `texel` repeated over `count` texels.
    fn filled(texel: &[u8], count: usize) -> Vec<u8> {
        texel.repeat(count)
    }

    /// `command_buffer` committed and complete with no error.
    fn run(name: &str, command_buffer: &CommandBuffer) {
        command_buffer.commit().expect("a commit");
        finished(name, command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// A clear in the last colour slot survives a narrower pass and a sparse load.
    #[test]
    fn every_device_preserves_sparse_color_slots_across_passes() {
        each_device("sparse_color_slots", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 2)
                .expect("a grant");
            let target = |index| {
                texture(
                    &device,
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    [5, 3],
                    1,
                    TextureUsage::RENDER_TARGET,
                    Some(index),
                )
            };
            let low = target(4096);
            let high = target(4097);
            let mut wide = RenderPassDescriptor::default();
            let last = wide.color_attachments.len() - 1;
            for (slot, texture, clear) in [
                (0, &low, ClearColor::new(1.0, 0.0, 0.0, 1.0)),
                (last, &high, ClearColor::new(0.0, 1.0, 0.0, 0.0)),
            ] {
                let color = &mut wide.color_attachments[slot];
                color.texture = Some(texture.clone());
                color.load_action = LoadAction::Clear;
                color.store_action = StoreAction::Store;
                color.clear_color = clear;
            }
            let mut narrow = RenderPassDescriptor::default();
            narrow.color_attachments[0] = wide.color_attachments[0].clone();
            narrow.color_attachments[0].clear_color = ClearColor::new(0.0, 0.0, 1.0, 1.0);
            let mut sparse = RenderPassDescriptor::default();
            sparse.color_attachments[last] = wide.color_attachments[last].clone();
            sparse.color_attachments[last].load_action = LoadAction::Load;
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            for pass in [&wide, &narrow, &sparse] {
                cb.render_command_encoder(pass)
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                    .end_encoding();
            }
            // Each single-mip 2D color target reuses its compatible sampled view directly,
            // taking the attachment list lock zero times across both passes.
            assert_eq!(low.attachment_list_takes(), 0, "{name}: low");
            assert_eq!(high.attachment_list_takes(), 0, "{name}: high");
            run(name, &cb);
            assert_eq!(read(&low, 0, 0, 4), filled(&[0, 0, 255, 255], 15), "{name}");
            assert_eq!(read(&high, 0, 0, 4), filled(&[0, 255, 0, 0], 15), "{name}");
        });
    }

    /// Clears and stores land, loads keep, the area cuts, a slice of an array is its own; a pass
    /// alone is one submission, three barriers and one pass where an attachment moves (a
    /// shader-read texture's), and one barrier, its command buffer's end, where every attachment
    /// renders at home, colour targets made for rendering alone among them (they take an index and
    /// the attachment-read usages, and a pass that does not fetch does not move them); each view is
    /// made once and freed with its texture.
    #[test]
    fn every_device_clears_loads_and_stores_render_attachments() {
        each_device("render_passes", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("a grant");
            let read_render = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let render = TextureUsage::RENDER_TARGET;
            let colors = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                [8, 4],
                2,
                read_render,
                Some(4096),
            );
            let words = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Uint,
                [4, 2],
                1,
                render,
                Some(4097),
            );
            let stencil = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::Stencil8,
                [4, 2],
                1,
                render,
                None,
            );
            let array = texture(
                &device,
                TextureType::Type2DArray,
                PixelFormat::R8Unorm,
                [2, 2],
                1,
                render,
                Some(4098),
            );
            let level0 = write(&colors, 0, 0, 4, 1);
            write(&colors, 1, 0, 4, 2);
            write(&words, 0, 0, 4, 3);
            let slices: Vec<Vec<u8>> = (0..3)
                .map(|s| write(&array, 0, s, 1, 4 + s as u8))
                .collect();
            let queue = device.new_command_queue(4).expect("a queue");
            let first = queue.command_buffer().expect("a command buffer");
            first
                .record_for_test(&[], |_, _| {})
                .expect("a command buffer's commands");
            run(name, &first);

            // Clears into a level of a shader-read texture, an integer texture and a stencil.
            let mut d = RenderPassDescriptor::default();
            let c0 = &mut d.color_attachments[0];
            c0.texture = Some(colors.clone());
            c0.level = 1;
            c0.load_action = LoadAction::Clear;
            c0.clear_color = ClearColor::new(0.2, 0.6, 0.0, 1.0);
            let c1 = &mut d.color_attachments[1];
            c1.texture = Some(words.clone());
            c1.load_action = LoadAction::Clear;
            c1.clear_color = ClearColor::new(300.7, 2.9, -3.0, f64::NAN);
            let s = &mut d.stencil_attachment;
            s.texture = Some(stencil.clone());
            s.load_action = LoadAction::Clear;
            s.store_action = StoreAction::Store;
            s.clear_stencil = 0x1a5;
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let views = counters.gauges().attachment_views;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            command_buffer
                .render_command_encoder(&d)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.submissions - before.submissions,
                    after.barriers - before.barriers,
                    after.bytes_copied - before.bytes_copied,
                    after.passes - before.passes,
                ),
                (1, 2, 0, 1),
                "{name}: submissions, barriers, bytes copied, passes"
            );
            // `colors` (2 mips) and `stencil` (no sampled view) allocate attachment views;
            // 1-mip 1-layer 2D `words` reuses its compatible sampled view directly.
            assert_eq!(
                counters.gauges().attachment_views - views,
                2,
                "{name}: a view of each attachment without a reusable sampled view"
            );
            assert_eq!(read(&colors, 0, 0, 4), level0, "{name}: level 0 kept");
            assert_eq!(
                read(&colors, 1, 0, 4),
                filled(&[51, 153, 0, 255], 8),
                "{name}: level 1 cleared"
            );
            assert_eq!(
                read(&words, 0, 0, 4),
                filled(&[255, 2, 0, 0], 8),
                "{name}: integers truncated and saturated"
            );
            if stencil.unit().is_some() {
                assert_eq!(
                    read(&stencil, 0, 0, 1),
                    filled(&[0xa5], 8),
                    "{name}: the stencil's low 8 bits"
                );
            } else {
                println!("{name}: the stencil's bytes are not copied on this device");
            }

            // A load and store keeps the texels; a clear cut to 2x1 reaches 32 pixels a side, cut
            // to the 4x2 level: the whole level. Two passes on the same target coalesce the first
            // pass's home barrier into the second pass's start barrier (4 barriers total instead
            // of 5), and make no new view.
            let mut keep = RenderPassDescriptor::default();
            keep.color_attachments[0].texture = Some(colors.clone());
            keep.color_attachments[0].level = 1;
            keep.color_attachments[0].load_action = LoadAction::Load;
            let mut cut = keep.clone();
            cut.color_attachments[0].load_action = LoadAction::Clear;
            cut.color_attachments[0].clear_color = ClearColor::new(1.0, 0.0, 0.2, 0.6);
            cut.render_target_width = 2;
            cut.render_target_height = 1;
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            for pass in [&keep, &cut] {
                command_buffer
                    .render_command_encoder(pass)
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                    .end_encoding();
            }
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.submissions - before.submissions,
                    after.barriers - before.barriers,
                    after.passes - before.passes,
                ),
                (1, 3, 2),
                "{name}: submissions, barriers, passes"
            );
            assert_eq!(
                counters.gauges().attachment_views - views,
                2,
                "{name}: views kept"
            );
            assert_eq!(
                read(&colors, 1, 0, 4),
                filled(&[255, 0, 51, 153], 8),
                "{name}: the area's reach, the whole level"
            );

            // Passes whose attachments render at home. The first opens its command buffer and
            // records no first barrier; each owes its second, which the next pass's first barrier
            // or the segment's end pays: two passes are two barriers, the second, cut to 2x1,
            // clearing the whole 4x2 level its area reaches. A dispatch after such a pass records
            // the owed barrier first.
            let mut whole = RenderPassDescriptor::default();
            whole.color_attachments[0].texture = Some(words.clone());
            whole.color_attachments[0].load_action = LoadAction::Clear;
            whole.color_attachments[0].clear_color = ClearColor::new(7.0, 8.0, 9.0, 10.0);
            let mut corner = whole.clone();
            corner.color_attachments[0].clear_color = ClearColor::new(1.0, 2.0, 3.0, 4.0);
            corner.render_target_width = 2;
            corner.render_target_height = 1;
            let at_home = |passes: &[&RenderPassDescriptor], dispatch: bool| {
                settled(&device);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                for pass in passes {
                    command_buffer
                        .render_command_encoder(pass)
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                        .end_encoding();
                }
                let mut arena = Arena::new(&device);
                let x = arena.buffer();
                if dispatch {
                    let state = step(&device);
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    encoder.set_compute_pipeline_state(&state).expect("a state");
                    encoder.set_buffer(Some(&x), 0, 0).expect("a buffer");
                    (encoder.dispatch_threadgroups([4, 1, 1], [16, 1, 1])).expect("a dispatch");
                    encoder.end_encoding();
                }
                run(name, &command_buffer);
                let after = counters.metrics();
                (
                    after.submissions - before.submissions,
                    after.barriers - before.barriers,
                    after.passes - before.passes,
                )
            };
            assert_eq!(
                at_home(&[&whole], false),
                (1, 1, 1),
                "{name}: one pass at home: submissions, barriers, passes"
            );
            assert_eq!(
                at_home(&[&whole, &corner], false),
                (1, 2, 2),
                "{name}: two passes at home: submissions, barriers, passes"
            );
            assert_eq!(
                read(&words, 0, 0, 4),
                filled(&[1, 2, 3, 4], 8),
                "{name}: the second's reach, the whole level"
            );
            // The compute encoder is a pass of its own in `Metrics::passes`.
            assert_eq!(
                at_home(&[&whole], true),
                (1, 2, 2),
                "{name}: a pass at home, then a dispatch: submissions, barriers, passes"
            );

            // One slice of a 2D array.
            let mut one = RenderPassDescriptor::default();
            one.color_attachments[0].texture = Some(array.clone());
            one.color_attachments[0].slice = 2;
            one.color_attachments[0].load_action = LoadAction::Clear;
            one.color_attachments[0].clear_color = ClearColor::new(0.6, 0.0, 0.0, 1.0);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            command_buffer
                .render_command_encoder(&one)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            run(name, &command_buffer);
            assert_eq!(read(&array, 0, 0, 1), slices[0], "{name}: slice 0 kept");
            assert_eq!(read(&array, 0, 1, 1), slices[1], "{name}: slice 1 kept");
            assert_eq!(read(&array, 0, 2, 1), filled(&[153], 4), "{name}: slice 2");

            // Each view goes with its texture.
            drop((
                colors, words, stencil, array, d, keep, cut, one, whole, corner,
            ));
            within("the attachment views' free", || {
                counters.gauges().attachment_views == views
            });
        });
    }

    /// The side of the reach tests' target.
    const LEVEL: u32 = 40;
    /// Metal's area in it, each side: rounded up to 64 and cut to the level, the whole target.
    const AREA: u32 = 33;
    /// The target's texels before the pass, the pass's clear and the draw's colour.
    const PRIOR: [u8; 4] = [9, 9, 9, 9];
    const CLEARED: [u8; 4] = [255, 0, 0, 255];
    const DRAWN: [u8; 4] = [0, 0, 255, 255];

    /// What bounds the reach tests' draw of the whole of clip space.
    enum Bound {
        /// A scissor rectangle of 8 by 8 at the origin.
        Scissor8,
        /// A viewport and a scissor rectangle of the whole level, past Metal's area.
        WholeLevel,
        /// A viewport of the whole level and no scissor rectangle set.
        NoScissor,
    }

    /// A pass that clears a `LEVEL`-square target written `PRIOR` first, its area `AREA` square,
    /// and draws the whole of clip space in blue bounded by `bound`: the target's texels after.
    fn reach(name: &str, device: &Device, library: &Library, bound: Bound) -> Vec<u8> {
        use crate::tests::draw::on_device::{descriptor, state, vertices, Buffers};
        let state = state(
            name,
            device,
            &descriptor(library, "colored_fragment", PixelFormat::RGBA8Unorm),
        );
        let mut buffers = Buffers::new(device);
        let (positions, colors) = vertices(device, &mut buffers);
        // A colour render target takes a texture index.
        device
            .grant_indices(IndexClass::Texture, 4096, 1)
            .expect("a grant");
        let target = texture(
            device,
            TextureType::Type2D,
            PixelFormat::RGBA8Unorm,
            [LEVEL, LEVEL],
            1,
            TextureUsage::RENDER_TARGET,
            Some(4096),
        );
        let row = LEVEL as usize * 4;
        let prior = filled(&PRIOR, (LEVEL * LEVEL) as usize);
        let region = Region {
            origin: [0; 3],
            size: [LEVEL, LEVEL, 1],
        };
        (target.replace_region(
            region,
            0,
            0,
            crate::HostBytes::from(&prior[..]),
            row as u64,
            prior.len() as u64,
        ))
        .expect("replace_region");
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(target.clone());
        c.load_action = LoadAction::Clear;
        c.store_action = StoreAction::Store;
        c.clear_color = ClearColor::new(1.0, 0.0, 0.0, 1.0);
        d.render_target_width = AREA;
        d.render_target_height = AREA;
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        draw(encoder.set_render_pipeline_state(&state));
        draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
        draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
        let whole = Viewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: f64::from(LEVEL),
            height: f64::from(LEVEL),
            znear: 0.0,
            zfar: 1.0,
        };
        let side = |len| ScissorRect {
            x: 0,
            y: 0,
            width: len,
            height: len,
        };
        match bound {
            Bound::Scissor8 => encoder.set_scissor_rect(side(8)),
            Bound::WholeLevel => {
                draw(encoder.set_viewport(whole));
                encoder.set_scissor_rect(side(u64::from(LEVEL)));
            }
            Bound::NoScissor => draw(encoder.set_viewport(whole)),
        }
        // The fixture's second triangle covers the whole of clip space, in blue.
        draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
        encoder.end_encoding();
        run(name, &command_buffer);
        read(&target, 0, 0, 4)
    }

    /// Asserts `got`, `LEVEL` rows of `LEVEL` RGBA8 texels, is `want(x, y)` at every texel, naming
    /// how many differ and the first.
    fn texels_are(name: &str, what: &str, got: &[u8], want: impl Fn(u32, u32) -> [u8; 4]) {
        let wrong: Vec<(u32, u32, &[u8], [u8; 4])> = (0..LEVEL)
            .flat_map(|y| (0..LEVEL).map(move |x| (x, y)))
            .filter_map(|(x, y)| {
                let at = ((y * LEVEL + x) * 4) as usize;
                let texel = &got[at..at + 4];
                (texel != want(x, y)).then(|| (x, y, texel, want(x, y)))
            })
            .collect();
        if let Some((x, y, texel, wanted)) = wrong.first() {
            panic!(
                "{name}: {what}: {} of {} texels differ, the first at ({x}, {y}): {texel:?}, not \
                 {wanted:?}",
                wrong.len(),
                LEVEL * LEVEL
            );
        }
    }

    /// A clear of a 33-pixel-square area of a 40-pixel target, with a draw cut to 8 by 8, clears
    /// the whole target: the area rounded up to 64 a side and cut to 40, as a Mac's clear reaches.
    #[test]
    fn every_device_clears_a_33_pixel_area_s_reach_of_a_40_pixel_target() {
        let Some(library) = crate::tests::draw::on_device::examples() else {
            return;
        };
        each_device("pass_reach_clear", |name, _, device| {
            let got = reach(name, &device, &library, Bound::Scissor8);
            texels_are(name, "the reach cleared", &got, |x, y| {
                match x < 8 && y < 8 {
                    true => DRAWN,
                    false => CLEARED,
                }
            });
        });
    }

    /// A draw over the whole level, through a viewport and a scissor rectangle of the level,
    /// writes Metal's area alone: the scissor is cut to it, not to the area's reach.
    #[test]
    fn every_device_draws_nothing_past_metal_s_area() {
        let Some(library) = crate::tests::draw::on_device::examples() else {
            return;
        };
        each_device("pass_reach_draw", |name, _, device| {
            let got = reach(name, &device, &library, Bound::WholeLevel);
            texels_are(name, "drawn in Metal's area", &got, |x, y| {
                match x < AREA && y < AREA {
                    true => DRAWN,
                    false => CLEARED,
                }
            });
        });
    }

    /// With no scissor rectangle set, a draw through a viewport of the whole level writes Metal's
    /// area alone: the default scissor is Metal's area.
    #[test]
    fn every_device_scissors_to_metal_s_area_where_no_rectangle_is_set() {
        let Some(library) = crate::tests::draw::on_device::examples() else {
            return;
        };
        each_device("pass_reach_scissor", |name, _, device| {
            let got = reach(name, &device, &library, Bound::NoScissor);
            texels_are(name, "the default scissor", &got, |x, y| {
                match x < AREA && y < AREA {
                    true => DRAWN,
                    false => CLEARED,
                }
            });
        });
    }

    /// What Metal refuses is refused, what a pass does not build is a gap, and either leaves the
    /// command buffer open.
    #[test]
    fn every_device_refuses_what_a_pass_does_not_build() {
        each_device("render_pass_refusals", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("a grant");
            let colors = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                [4, 4],
                1,
                TextureUsage::RENDER_TARGET,
                Some(4097),
            );
            let sampled = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                [4, 4],
                1,
                TextureUsage::SHADER_READ,
                Some(4096),
            );
            let stencil = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::Stencil8,
                [4, 4],
                1,
                TextureUsage::RENDER_TARGET,
                None,
            );
            let depth = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::Depth32Float,
                [4, 4],
                1,
                TextureUsage::RENDER_TARGET,
                None,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let color = |texture: &Texture, level| {
                let mut d = RenderPassDescriptor::default();
                d.color_attachments[0].texture = Some(texture.clone());
                d.color_attachments[0].level = level;
                d
            };
            let mut store = color(&colors, 0);
            store.color_attachments[0].store_action = StoreAction::CustomSampleDepthStore;
            let mut depth_of_color = color(&colors, 0);
            depth_of_color.depth_attachment.texture = Some(colors.clone());
            let mut two_views = color(&colors, 0);
            two_views.depth_attachment.texture = Some(depth.clone());
            two_views.stencil_attachment.texture = Some(stencil.clone());
            let mut far_clear = color(&colors, 0);
            far_clear.depth_attachment.texture = Some(depth.clone());
            far_clear.depth_attachment.clear_depth = 2.0;
            let mut nan_clear = far_clear.clone();
            nan_clear.depth_attachment.clear_depth = f64::NAN;
            let mut stencil_of_color = color(&colors, 0);
            stencil_of_color.stencil_attachment.texture = Some(colors.clone());
            let cases = [
                (
                    color(&sampled, 0),
                    Error::Refused(Refusal::AttachmentUsage {
                        pixel_format: PixelFormat::RGBA8Unorm,
                    }),
                ),
                (
                    color(&colors, 3),
                    Error::Refused(Refusal::AttachmentPlace { level: 3, slice: 0 }),
                ),
                (
                    color(&stencil, 0),
                    Error::Refused(Refusal::AttachmentFormat {
                        pixel_format: PixelFormat::Stencil8,
                    }),
                ),
                (
                    stencil_of_color,
                    Error::Refused(Refusal::AttachmentFormat {
                        pixel_format: PixelFormat::RGBA8Unorm,
                    }),
                ),
                (
                    depth_of_color,
                    Error::Refused(Refusal::AttachmentFormat {
                        pixel_format: PixelFormat::RGBA8Unorm,
                    }),
                ),
                (
                    two_views,
                    Error::Unsupported(Gap::RenderPass {
                        kind: RenderPassKind::DepthStencilViews,
                    }),
                ),
                (
                    far_clear,
                    Error::Unsupported(Gap::RenderPass {
                        kind: RenderPassKind::ClearDepth,
                    }),
                ),
                (
                    nan_clear,
                    Error::Unsupported(Gap::RenderPass {
                        kind: RenderPassKind::ClearDepth,
                    }),
                ),
                (
                    store,
                    Error::Unsupported(Gap::RenderPass {
                        kind: RenderPassKind::StoreAction,
                    }),
                ),
                (
                    RenderPassDescriptor::default(),
                    Error::Refused(Refusal::NoAttachmentPass {
                        width: 0,
                        height: 0,
                        samples: 0,
                    }),
                ),
            ];
            for (d, expected) in cases {
                match command_buffer.render_command_encoder(&d) {
                    Err(error) => {
                        assert_eq!(format!("{error:?}"), format!("{expected:?}"), "{name}")
                    }
                    Ok(_) => panic!("{name}: {expected:?} was not refused"),
                }
            }
            // The command buffer is open for another encoder.
            command_buffer
                .blit_command_encoder()
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            run(name, &command_buffer);
            drop((colors, sampled, stencil, depth));
        });
    }

    /// Back-to-back render passes in the same segment coalesce each pass's move-home barrier into
    /// the following pass's start barrier—eliding `ATTACHMENT -> home -> ATTACHMENT` round-trips
    /// on the same target and merging disjoint target moves into one `vkCmdPipelineBarrier2`—while
    /// an event signal between passes settles the first pass's home barrier before splitting
    /// segments. Also verifies recycled render-encoder scratch tables clear touched bindings
    /// cleanly across consecutive passes and consecutive command buffers.
    #[test]
    fn every_device_coalesces_back_to_back_render_pass_barriers() {
        use crate::MemoryClass;

        each_device("pass_to_pass_barrier_coalesce", |name, _, device| {
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 3)).expect("a grant");
            let read_render = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let a = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                [8, 8],
                1,
                read_render,
                Some(first),
            );
            let b = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                [8, 8],
                1,
                read_render,
                Some(first + 1),
            );
            let at_home = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                [8, 8],
                1,
                TextureUsage::RENDER_TARGET,
                Some(first + 2),
            );
            let block = (device.take_block(MemoryClass::Shared, 1024)).expect("a Shared block");
            let scratch_buf = (device.new_buffer(block.id, 0, 256, None)).expect("scratch_buf");
            let queue = device.new_command_queue(4).expect("a queue");
            let event = device.new_event().expect("an event");
            let warmup = queue.command_buffer().expect("a command buffer");
            warmup
                .record_for_test(&[], |_, _| {})
                .expect("a command buffer's commands");
            run(name, &warmup);

            let clear_pass = |target: &Texture, clear: ClearColor| {
                let mut d = RenderPassDescriptor::default();
                d.color_attachments[0].texture = Some(target.clone());
                d.color_attachments[0].load_action = LoadAction::Clear;
                d.color_attachments[0].store_action = StoreAction::Store;
                d.color_attachments[0].clear_color = clear;
                d
            };
            let load_pass = |target: &Texture| {
                let mut d = RenderPassDescriptor::default();
                d.color_attachments[0].texture = Some(target.clone());
                d.color_attachments[0].load_action = LoadAction::Load;
                d.color_attachments[0].store_action = StoreAction::Store;
                d
            };
            let counters = device.counters();

            // 1. Four back-to-back render passes on the same shader-read target `a`:
            //    4 passes -> 4 pass_start + 1 final pass_home + 1 segment_end = 6 barriers
            //    (down from 9), preserving the cleared red texels across elided transitions.
            let red_clear = clear_pass(&a, ClearColor::new(1.0, 0.0, 0.0, 1.0));
            let load_a = load_pass(&a);
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            {
                let mut enc = command_buffer
                    .render_command_encoder(&red_clear)
                    .unwrap_or_else(|error| panic!("{name}: pass 1: {error}"));
                enc.set_vertex_buffer(Some(&scratch_buf), 0, 0)
                    .expect("vertex slot 0");
                enc.set_fragment_buffer(Some(&scratch_buf), 0, 30)
                    .expect("fragment slot 30");
                enc.end_encoding();
            }
            for i in 0..3 {
                let mut enc = command_buffer
                    .render_command_encoder(&load_a)
                    .unwrap_or_else(|error| panic!("{name}: load pass {i}: {error}"));
                if i == 0 {
                    assert!(
                        matches!(
                            enc.set_vertex_buffer_offset(0, 0),
                            Err(Error::Refused(Refusal::NoBufferAtIndex { index: 0 }))
                        ),
                        "{name}: recycled scratch must clear vertex buffer slot 0 between passes"
                    );
                    assert!(
                        matches!(
                            enc.set_fragment_buffer_offset(0, 30),
                            Err(Error::Refused(Refusal::NoBufferAtIndex { index: 30 }))
                        ),
                        "{name}: recycled scratch must clear fragment buffer slot 30 between passes"
                    );
                }
                enc.end_encoding();
            }
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.pass_start_barriers - before.pass_start_barriers,
                    after.pass_home_barriers - before.pass_home_barriers,
                    after.segment_end_barriers - before.segment_end_barriers,
                    after.barriers - before.barriers,
                    after.passes - before.passes,
                ),
                (4, 0, 1, 5, 4),
                "{name}: four passes on same target coalesce 9 -> 5 barriers"
            );
            assert_eq!(
                read(&a, 0, 0, 4),
                filled(&[255, 0, 0, 255], 64),
                "{name}: load passes preserve cleared red target"
            );

            // 2. Disjoint targets `a` -> `b` -> `at_home` in one segment:
            //    `a`'s home joins `b`'s start; `b`'s home joins `at_home`'s start (empty `away`);
            //    `at_home` owes its end barrier to segment end => 0 pass_home, 4 total barriers.
            let green_a = clear_pass(&a, ClearColor::new(0.0, 1.0, 0.0, 1.0));
            let blue_b = clear_pass(&b, ClearColor::new(0.0, 0.0, 1.0, 1.0));
            let white_home = clear_pass(&at_home, ClearColor::new(1.0, 1.0, 1.0, 1.0));
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            {
                let mut enc = command_buffer
                    .render_command_encoder(&green_a)
                    .unwrap_or_else(|error| panic!("{name}: green a: {error}"));
                enc.set_vertex_buffer(Some(&scratch_buf), 0, 0)
                    .expect("vertex slot 0");
                enc.end_encoding();
            }
            command_buffer
                .render_command_encoder(&blue_b)
                .unwrap_or_else(|error| panic!("{name}: blue b: {error}"))
                .end_encoding();
            command_buffer
                .render_command_encoder(&white_home)
                .unwrap_or_else(|error| panic!("{name}: white home: {error}"))
                .end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.pass_start_barriers - before.pass_start_barriers,
                    after.pass_home_barriers - before.pass_home_barriers,
                    after.segment_end_barriers - before.segment_end_barriers,
                    after.barriers - before.barriers,
                ),
                (3, 0, 1, 4),
                "{name}: disjoint a -> b -> at_home passes coalesce 6 -> 4 barriers"
            );
            assert_eq!(read(&a, 0, 0, 4), filled(&[0, 255, 0, 255], 64), "{name}: a green");
            assert_eq!(read(&b, 0, 0, 4), filled(&[0, 0, 255, 255], 64), "{name}: b blue");
            assert_eq!(
                read(&at_home, 0, 0, 4),
                filled(&[255, 255, 255, 255], 64),
                "{name}: at_home white"
            );

            // 3. Segment split safety: an event signal between passes settles pass 1's home
            //    barrier into segment 1 before opening segment 2 for pass 2. Also checks
            //    cross-command-buffer recycled scratch isolation.
            let cyan_a = clear_pass(&a, ClearColor::new(0.0, 1.0, 1.0, 1.0));
            let yellow_b = clear_pass(&b, ClearColor::new(1.0, 1.0, 0.0, 1.0));
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            {
                let mut enc = command_buffer
                    .render_command_encoder(&cyan_a)
                    .unwrap_or_else(|error| panic!("{name}: cyan a: {error}"));
                assert!(
                    matches!(
                        enc.set_vertex_buffer_offset(0, 0),
                        Err(Error::Refused(Refusal::NoBufferAtIndex { index: 0 }))
                    ),
                    "{name}: recycled scratch must clear bindings across command buffers"
                );
                enc.end_encoding();
            }
            command_buffer
                .encode_signal_event(&event, 1)
                .expect("a signal");
            command_buffer
                .render_command_encoder(&yellow_b)
                .unwrap_or_else(|error| panic!("{name}: yellow b: {error}"))
                .end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.pass_start_barriers - before.pass_start_barriers,
                    after.pass_home_barriers - before.pass_home_barriers,
                    after.segment_end_barriers - before.segment_end_barriers,
                    after.barriers - before.barriers,
                ),
                (2, 0, 2, 4),
                "{name}: signal between passes coalesces each segment's trailing pass home into its segment end"
            );
            assert_eq!(
                read(&a, 0, 0, 4),
                filled(&[0, 255, 255, 255], 64),
                "{name}: split a cyan"
            );
            assert_eq!(
                read(&b, 0, 0, 4),
                filled(&[255, 255, 0, 255], 64),
                "{name}: split b yellow"
            );
        });
    }

    /// A render pass immediately followed by a blit in the same segment coalesces the pass's
    /// move-home barrier into the blit's leading barrier (collapsing `ATTACHMENT -> home ->
    /// TRANSFER_SRC` directly), and an alternating pass -> blit -> pass -> blit chain coalesces
    /// every intermediate closing barrier while preserving exact execution and memory ordering.
    #[test]
    fn every_device_coalesces_render_pass_closing_barrier_into_following_blit() {
        use crate::{BufferLayout, MemoryClass, TexturePlace};

        each_device("pass_to_blit_barrier_coalesce", |name, _, device| {
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 2)).expect("a grant");
            let read_render = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let a = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                [8, 8],
                1,
                read_render,
                Some(first),
            );
            let b = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                [8, 8],
                1,
                read_render,
                Some(first + 1),
            );
            let block = (device.take_block(MemoryClass::Shared, 1024)).expect("a Shared block");
            let out = (device.new_buffer(block.id, 0, 256, None)).expect("out");
            let queue = device.new_command_queue(4).expect("a queue");
            let warmup = queue.command_buffer().expect("a command buffer");
            warmup
                .record_for_test(&[], |_, _| {})
                .expect("a command buffer's commands");
            run(name, &warmup);

            let clear_pass = |target: &Texture, clear: ClearColor| {
                let mut d = RenderPassDescriptor::default();
                d.color_attachments[0].texture = Some(target.clone());
                d.color_attachments[0].load_action = LoadAction::Clear;
                d.color_attachments[0].store_action = StoreAction::Store;
                d.color_attachments[0].clear_color = clear;
                d
            };
            let packed = BufferLayout {
                offset: 0,
                bytes_per_row: 8 * 4,
                bytes_per_image: 0,
            };
            let at = TexturePlace::default();
            let size = [8, 8, 1];
            let counters = device.counters();

            // 1. Render pass clears `a` -> Blit `copy_from_texture(a -> b)`:
            //    collapses `a: ATTACHMENT -> home -> TRANSFER_SRC` into the blit's start barrier.
            let first_clear = clear_pass(&a, ClearColor::new(0.2, 0.4, 0.8, 1.0));
            settled(&device);
            let before = counters.metrics();
            let closings = counters.closings();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            command_buffer
                .render_command_encoder(&first_clear)
                .unwrap_or_else(|error| panic!("{name}: clear a: {error}"))
                .end_encoding();
            let mut blit = command_buffer.blit_command_encoder().expect("a blit encoder");
            blit.copy_from_texture(&a, at, size, &b, at)
                .unwrap_or_else(|error| panic!("{name}: copy a -> b: {error}"));
            blit.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            let closed = counters.closings();
            assert_eq!(
                (
                    after.pass_start_barriers - before.pass_start_barriers,
                    after.pass_home_barriers - before.pass_home_barriers,
                    after.blit_barriers - before.blit_barriers,
                    after.segment_end_barriers - before.segment_end_barriers,
                    after.barriers - before.barriers,
                    closed.0 - closings.0,
                    closed.1 - closings.1,
                ),
                (1, 0, 1, 1, 3, 1, 1),
                "{name}: render pass + copy_from_texture coalesce 5 -> 3 barriers"
            );
            assert_eq!(
                read(&b, 0, 0, 4),
                filled(&[51, 102, 204, 255], 64),
                "{name}: blit copied cleared render target"
            );

            // 2. Alternating Pass 1 -> Blit 1 (`a -> out`) -> Pass 2 -> Blit 2 (`a -> b`):
            //    every intermediate pass/blit closing joins the next command's leading barrier
            //    => 2 pass_start + 0 pass_home + 3 blit + 1 segment_end = 6 barriers (down from 8).
            let second_clear = clear_pass(&a, ClearColor::new(0.8, 0.2, 0.6, 1.0));
            settled(&device);
            let before = counters.metrics();
            let closings = counters.closings();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            command_buffer
                .render_command_encoder(&first_clear)
                .unwrap_or_else(|error| panic!("{name}: pass 1: {error}"))
                .end_encoding();
            let mut blit = command_buffer.blit_command_encoder().expect("blit 1");
            blit.copy_from_texture_to_buffer(&a, at, size, &out, packed)
                .unwrap_or_else(|error| panic!("{name}: blit 1: {error}"));
            blit.end_encoding();
            command_buffer
                .render_command_encoder(&second_clear)
                .unwrap_or_else(|error| panic!("{name}: pass 2: {error}"))
                .end_encoding();
            let mut blit = command_buffer.blit_command_encoder().expect("blit 2");
            blit.copy_from_texture(&a, at, size, &b, at)
                .unwrap_or_else(|error| panic!("{name}: blit 2: {error}"));
            blit.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            let closed = counters.closings();
            assert_eq!(
                (
                    after.pass_start_barriers - before.pass_start_barriers,
                    after.pass_home_barriers - before.pass_home_barriers,
                    after.blit_barriers - before.blit_barriers,
                    after.segment_end_barriers - before.segment_end_barriers,
                    after.barriers - before.barriers,
                    closed.0 - closings.0,
                    closed.1 - closings.1,
                ),
                (2, 0, 2, 1, 5, 2, 2),
                "{name}: pass -> blit -> pass -> blit coalesces 8 -> 5 barriers"
            );
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the command buffer completed and `out` is 256 bytes of Shared memory.
            let readback = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 256) };
            assert_eq!(
                readback,
                filled(&[51, 102, 204, 255], 64).as_slice(),
                "{name}: blit 1 read back pass 1 before pass 2 cleared a"
            );
            assert_eq!(
                read(&b, 0, 0, 4),
                filled(&[204, 51, 153, 255], 64),
                "{name}: blit 2 copied pass 2's clear of a"
            );
        });
    }

    /// With `DeviceOptions::prefer_general_layout`, optimal textures keep `VK_IMAGE_LAYOUT_GENERAL`
    /// as their home and transfer layout, eliminating the leading layout barrier on CB-opening
    /// render passes and blits as well as pass-end home barriers while preserving exact ordering
    /// and pixel contents under Vulkan validation.
    #[test]
    fn prefer_general_layout_elides_opening_pass_and_blit_barriers() {
        use crate::{BufferLayout, DeviceOptions, MemoryClass, TexturePlace};

        each_device_with(
            "prefer_general_layout",
            || DeviceOptions {
                prefer_general_layout: true,
                ..DeviceOptions::default()
            },
            |name, _, device| {
                let first = IndexClass::Texture.range().start;
                (device.grant_indices(IndexClass::Texture, first, 5)).expect("a grant");
                let read_render = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
                let a = texture(
                    &device,
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    [8, 8],
                    1,
                    read_render,
                    Some(first),
                );
                let b = texture(
                    &device,
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    [8, 8],
                    1,
                    read_render,
                    Some(first + 1),
                );
                let block = (device.take_block(MemoryClass::Shared, 1024)).expect("a Shared block");
                let src = (device.new_buffer(block.id, 0, 256, None)).expect("src");
                let out = (device.new_buffer(block.id, 256, 256, None)).expect("out");
                let queue = device.new_command_queue(4).expect("a queue");
                // Home both textures before measuring steady-state CBs.
                let warmup = queue.command_buffer().expect("a command buffer");
                warmup
                    .record_for_test(&[], |_, _| {})
                    .expect("a command buffer's commands");
                run(name, &warmup);

                let clear_pass = |target: &Texture, clear: ClearColor| {
                    let mut d = RenderPassDescriptor::default();
                    d.color_attachments[0].texture = Some(target.clone());
                    d.color_attachments[0].load_action = LoadAction::Clear;
                    d.color_attachments[0].store_action = StoreAction::Store;
                    d.color_attachments[0].clear_color = clear;
                    d
                };
                let packed = BufferLayout {
                    offset: 0,
                    bytes_per_row: 8 * 4,
                    bytes_per_image: 0,
                };
                let at = TexturePlace::default();
                let size = [8, 8, 1];
                let counters = device.counters();

                // 1. Standalone CB-opening render pass on a homed `GENERAL` target:
                //    0 pass_start_barriers, 0 pass_home_barriers, 1 segment_end_barrier.
                let first_clear = clear_pass(&a, ClearColor::new(0.2, 0.4, 0.8, 1.0));
                settled(&device);
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("a command buffer");
                cb.render_command_encoder(&first_clear)
                    .unwrap_or_else(|error| panic!("{name}: opening pass: {error}"))
                    .end_encoding();
                run(name, &cb);
                let after = counters.metrics();
                assert_eq!(
                    (
                        after.pass_start_barriers - before.pass_start_barriers,
                        after.pass_home_barriers - before.pass_home_barriers,
                        after.segment_end_barriers - before.segment_end_barriers,
                        after.barriers - before.barriers,
                    ),
                    (0, 0, 1, 1),
                    "{name}: opening render pass on homed GENERAL target needs only segment_end"
                );
                assert_eq!(
                    read(&a, 0, 0, 4),
                    filled(&[51, 102, 204, 255], 64),
                    "{name}: opening pass clear pixels"
                );

                // 2. Standalone CB-opening blit upload into a homed `GENERAL` target:
                //    0 blit_barriers, 1 segment_end_barrier.
                let uploaded = filled(&[17, 119, 221, 255], 64);
                let src_ptr = src.contents().expect("a Shared buffer");
                // SAFETY: `src` is 256 bytes of Shared memory and no GPU work reads it yet.
                unsafe {
                    std::ptr::copy_nonoverlapping(uploaded.as_ptr(), src_ptr.as_ptr(), 256);
                }
                settled(&device);
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("a command buffer");
                let mut blit = cb.blit_command_encoder().expect("blit");
                blit.copy_from_buffer(&src, packed, size, &a, at)
                    .unwrap_or_else(|error| panic!("{name}: opening blit: {error}"));
                blit.end_encoding();
                run(name, &cb);
                let after = counters.metrics();
                assert_eq!(
                    (
                        after.blit_barriers - before.blit_barriers,
                        after.segment_end_barriers - before.segment_end_barriers,
                        after.barriers - before.barriers,
                    ),
                    (0, 1, 1),
                    "{name}: opening blit on homed GENERAL target needs only segment_end"
                );
                assert_eq!(read(&a, 0, 0, 4), uploaded, "{name}: opening blit pixels");

                // 3. Alternating Pass 1 -> Blit 1 -> Pass 2 -> Blit 2:
                //    opening Pass 1 skips its start barrier (1 pass_start + 0 pass_home + 2 blit +
                //    1 segment_end = 4 total barriers instead of 5), with exact ordering.
                let second_clear = clear_pass(&a, ClearColor::new(0.8, 0.2, 0.6, 1.0));
                settled(&device);
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("a command buffer");
                cb.render_command_encoder(&first_clear)
                    .unwrap_or_else(|error| panic!("{name}: pass 1: {error}"))
                    .end_encoding();
                let mut blit = cb.blit_command_encoder().expect("blit 1");
                blit.copy_from_texture_to_buffer(&a, at, size, &out, packed)
                    .unwrap_or_else(|error| panic!("{name}: blit 1: {error}"));
                blit.end_encoding();
                cb.render_command_encoder(&second_clear)
                    .unwrap_or_else(|error| panic!("{name}: pass 2: {error}"))
                    .end_encoding();
                let mut blit = cb.blit_command_encoder().expect("blit 2");
                blit.copy_from_texture(&a, at, size, &b, at)
                    .unwrap_or_else(|error| panic!("{name}: blit 2: {error}"));
                blit.end_encoding();
                run(name, &cb);
                let after = counters.metrics();
                assert_eq!(
                    (
                        after.pass_start_barriers - before.pass_start_barriers,
                        after.pass_home_barriers - before.pass_home_barriers,
                        after.blit_barriers - before.blit_barriers,
                        after.segment_end_barriers - before.segment_end_barriers,
                        after.barriers - before.barriers,
                    ),
                    (1, 0, 2, 1, 4),
                    "{name}: pass -> blit -> pass -> blit with GENERAL home drops 5 -> 4 barriers"
                );
                let out_ptr = out.contents().expect("a Shared buffer");
                // SAFETY: `cb` retired and `out` is 256 bytes of Shared memory.
                let readback = unsafe { std::slice::from_raw_parts(out_ptr.as_ptr(), 256) };
                assert_eq!(
                    readback,
                    filled(&[51, 102, 204, 255], 64).as_slice(),
                    "{name}: blit 1 read back pass 1 before pass 2 cleared a"
                );
                assert_eq!(
                    read(&b, 0, 0, 4),
                    filled(&[204, 51, 153, 255], 64),
                    "{name}: blit 2 copied pass 2's clear of a"
                );

                // 4. Intra-CB disjoint vs overlapping render-pass probe counters:
                //    disjoint (`clear a` -> `clear b`) counts 1 intra-CB & 1 disjoint;
                //    overlapping (`clear a` -> `clear a`) counts 1 intra-CB & 0 disjoint.
                let clear_b = clear_pass(&b, ClearColor::new(0.1, 0.9, 0.3, 1.0));
                settled(&device);
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("a command buffer");
                cb.render_command_encoder(&first_clear)
                    .unwrap_or_else(|error| panic!("{name}: disjoint pass 1: {error}"))
                    .end_encoding();
                cb.render_command_encoder(&clear_b)
                    .unwrap_or_else(|error| panic!("{name}: disjoint pass 2: {error}"))
                    .end_encoding();
                run(name, &cb);
                let after = counters.metrics();
                assert_eq!(
                    (
                        after.intra_cb_render_passes - before.intra_cb_render_passes,
                        after.disjoint_intra_cb_render_passes
                            - before.disjoint_intra_cb_render_passes,
                    ),
                    (1, 1),
                    "{name}: disjoint back-to-back render passes count as 1/1 disjoint"
                );

                settled(&device);
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("a command buffer");
                cb.render_command_encoder(&first_clear)
                    .unwrap_or_else(|error| panic!("{name}: overlap pass 1: {error}"))
                    .end_encoding();
                cb.render_command_encoder(&second_clear)
                    .unwrap_or_else(|error| panic!("{name}: overlap pass 2: {error}"))
                    .end_encoding();
                run(name, &cb);
                let after = counters.metrics();
                assert_eq!(
                    (
                        after.intra_cb_render_passes - before.intra_cb_render_passes,
                        after.disjoint_intra_cb_render_passes
                            - before.disjoint_intra_cb_render_passes,
                    ),
                    (1, 0),
                    "{name}: overlapping back-to-back render passes count as 0/1 disjoint"
                );

                // 5. Derived `VkImageView` cache on `Image`: repeated `new_texture_view` calls
                //    with the same parameters reuse the cached `VkImageView` (0 new creates).
                let before_views = counters.metrics().image_view_creates.count;
                let v1 = a
                    .new_texture_view(
                        PixelFormat::RGBA8Unorm,
                        TextureType::Type2D,
                        0..1,
                        0..1,
                        Some(first + 2),
                    )
                    .unwrap_or_else(|error| panic!("{name}: derived view 1: {error}"));
                let after_v1 = counters.metrics().image_view_creates.count;
                assert_eq!(
                    after_v1 - before_views,
                    1,
                    "{name}: first derived view creates one VkImageView"
                );
                let v2 = a
                    .new_texture_view(
                        PixelFormat::RGBA8Unorm,
                        TextureType::Type2D,
                        0..1,
                        0..1,
                        Some(first + 3),
                    )
                    .unwrap_or_else(|error| panic!("{name}: derived view 2: {error}"));
                let after_v2 = counters.metrics().image_view_creates.count;
                assert_eq!(
                    after_v2 - after_v1,
                    0,
                    "{name}: second identical derived view reuses cached VkImageView"
                );
                drop(v1);
                drop(v2);

                // 6. Mixed upload CB under `prefer_general_layout`: a newly created texture `c`
                //    cleared in `GENERAL` alongside a `replace_region` write merges its post-clear
                //    visibility barrier into the upload's trailing `Reach::Host` barrier (0
                //    `texture_clear_barriers`), while still reading back exact zeros.
                settled(&device);
                let before = counters.metrics();
                let c = texture(
                    &device,
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    [8, 8],
                    1,
                    read_render,
                    Some(first + 4),
                );
                b.replace_region(
                    crate::Region {
                        origin: [0; 3],
                        size: [8, 8, 1],
                    },
                    0,
                    0,
                    crate::HostBytes::from(&uploaded[..]),
                    32,
                    256,
                )
                .unwrap_or_else(|error| panic!("{name}: mixed upload replace_region: {error}"));
                let cb = queue.command_buffer().expect("a command buffer");
                cb.record_for_test(&[], |_, _| {})
                    .expect("a command buffer's commands");
                run(name, &cb);
                let after = counters.metrics();
                assert_eq!(
                    after.texture_clear_barriers - before.texture_clear_barriers,
                    0,
                    "{name}: mixed upload with GENERAL clear elides redundant TextureClearBarriers"
                );
                assert_eq!(
                    read(&c, 0, 0, 4),
                    vec![0u8; 256],
                    "{name}: GENERAL-cleared texture c reads back exact zeros"
                );
                assert_eq!(
                    read(&b, 0, 0, 4),
                    uploaded,
                    "{name}: mixed upload replace_region into b committed cleanly"
                );
            },
        );
    }

    #[test]
    fn every_device_scopes_load_render_area_and_ignores_it_on_clear() {
        let Some(library) = crate::tests::draw::on_device::examples() else {
            return;
        };
        each_device("pass_scoped_render_area", |name, _, device| {
            use crate::tests::draw::on_device::{descriptor, state, vertices, Buffers};
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("a grant");
            let state = state(
                name,
                &device,
                &descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm),
            );
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let target = texture(
                &device,
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                [LEVEL, LEVEL],
                1,
                TextureUsage::RENDER_TARGET,
                Some(4096),
            );
            let row = LEVEL as usize * 4;
            let prior = filled(&PRIOR, (LEVEL * LEVEL) as usize);
            let region = Region {
                origin: [0; 3],
                size: [LEVEL, LEVEL, 1],
            };
            target
                .replace_region(
                    region,
                    0,
                    0,
                    crate::HostBytes::from(&prior[..]),
                    row as u64,
                    prior.len() as u64,
                )
                .expect("replace_region");

            // 1. Load+Store pass with render_area = Some([8, 12, 16, 10]) writes only inside
            //    [8..24, 12..22] and preserves every texel outside untouched.
            let mut d = RenderPassDescriptor::default();
            let c = &mut d.color_attachments[0];
            c.texture = Some(target.clone());
            c.load_action = LoadAction::Load;
            c.store_action = StoreAction::Store;
            d.render_area = Some([8, 12, 16, 10]);
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut encoder = cb
                .render_command_encoder(&d)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder
                .set_render_pipeline_state(&state)
                .expect("pipeline state");
            encoder
                .set_vertex_buffer(Some(&positions), 0, 0)
                .expect("positions");
            encoder
                .set_vertex_buffer(Some(&colors), 0, 1)
                .expect("colors");
            encoder
                .draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)
                .expect("draw");
            encoder.end_encoding();
            run(name, &cb);
            let got = read(&target, 0, 0, 4);
            texels_are(name, "scoped Load+Store render_area", &got, |x, y| {
                if (8..24).contains(&x) && (12..22).contains(&y) {
                    DRAWN
                } else {
                    PRIOR
                }
            });

            // 2. Clear+Store pass ignores render_area and clears the full reach (LEVEL x LEVEL),
            //    while drawing inside the explicit scissor [8..16, 8..16].
            let mut clear_d = RenderPassDescriptor::default();
            let cc = &mut clear_d.color_attachments[0];
            cc.texture = Some(target.clone());
            cc.load_action = LoadAction::Clear;
            cc.store_action = StoreAction::Store;
            cc.clear_color = ClearColor::new(1.0, 0.0, 0.0, 1.0);
            clear_d.render_area = Some([8, 12, 16, 10]);
            let cb2 = queue.command_buffer().expect("a command buffer");
            let mut enc2 = cb2
                .render_command_encoder(&clear_d)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc2.set_render_pipeline_state(&state)
                .expect("pipeline state");
            enc2.set_vertex_buffer(Some(&positions), 0, 0)
                .expect("positions");
            enc2.set_vertex_buffer(Some(&colors), 0, 1)
                .expect("colors");
            enc2.set_scissor_rect(ScissorRect {
                x: 8,
                y: 8,
                width: 8,
                height: 8,
            });
            enc2.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)
                .expect("draw");
            enc2.end_encoding();
            run(name, &cb2);
            let got_clear = read(&target, 0, 0, 4);
            texels_are(name, "Clear ignores render_area", &got_clear, |x, y| {
                if (8..16).contains(&x) && (8..16).contains(&y) {
                    DRAWN
                } else {
                    CLEARED
                }
            });
        });
    }
}

#[test]
fn scoped_render_area_validates_bounds_and_eligibility() {
    use crate::pass::scoped_render_area;
    let rect = |r: ash::vk::Rect2D| (r.offset.x, r.offset.y, r.extent.width, r.extent.height);
    let full = (0i32, 0i32, 804u32, 1748u32);
    // Valid sub-rectangle on eligible Load-only pass.
    assert_eq!(
        rect(scoped_render_area(
            Some([100, 1600, 256, 128]),
            [804, 1748],
            true
        )),
        (100, 1600, 256, 128)
    );
    // Ineligible pass (Clear/DontCare/Resolve/StandIn) always falls back to full reach.
    assert_eq!(
        rect(scoped_render_area(
            Some([100, 1600, 256, 128]),
            [804, 1748],
            false
        )),
        full
    );
    // None, empty, out-of-bounds, or overflowing hints fall back to full reach.
    assert_eq!(rect(scoped_render_area(None, [804, 1748], true)), full);
    assert_eq!(
        rect(scoped_render_area(Some([0, 0, 0, 10]), [804, 1748], true)),
        full
    );
    assert_eq!(
        rect(scoped_render_area(Some([0, 0, 10, 0]), [804, 1748], true)),
        full
    );
    assert_eq!(
        rect(scoped_render_area(
            Some([600, 0, 256, 128]),
            [804, 1748],
            true
        )),
        full
    );
    assert_eq!(
        rect(scoped_render_area(
            Some([u32::MAX, 0, 2, 2]),
            [804, 1748],
            true
        )),
        full
    );
}
