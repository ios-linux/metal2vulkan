//! A texture's attachment views: one for each level, first layer and layer count a pass renders
//! into, made at the first such pass and kept within a bound of the texture's own, past which a
//! new view first evicts the least recently rendered one no command buffer holds.
//!
//! - Under a device cfg, on every device of the cfg's kind: a cube's six faces rendered one by
//!   one, then all six layered, keep seven views, the cube's bound, and the same seven passes
//!   again make none; the views go with the cube.
//! - A 2D array of four slices, rendered at each of its ten first slices and layer counts, keeps
//!   five views, its bound, the most recently rendered. The first view, held by a command buffer
//!   in flight (its pass ran, and it waits at an event), stays through every eviction past the
//!   bound, and once that command buffer retires the next new view takes its place.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished, shared_event, within, PATIENCE};
    use crate::texture::TextureObject;
    use crate::{
        ClearColor, CommandBuffer, CommandQueue, Device, IndexClass, LoadAction, PixelFormat,
        RenderPassDescriptor, StorageMode, StoreAction, Texture, TextureDescriptor, TextureType,
        TextureUsage,
    };

    /// A 4x4 `R8Unorm` render target of one level, of `texture_type` and `array_length`, at
    /// texture index 4096, which a colour render target takes (`Refusal::TextureIndex`).
    fn target(device: &Device, texture_type: TextureType, array_length: u32) -> Texture {
        device
            .grant_indices(IndexClass::Texture, 4096, 1)
            .expect("a grant");
        let mut d = TextureDescriptor::new(texture_type, PixelFormat::R8Unorm, 4, 4);
        d.array_length = array_length;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Private;
        device.new_texture(&d, Some(4096)).expect("a render target")
    }

    /// One pass in `command_buffer` that clears `layers` layers of `texture` from `slice`.
    fn clear(command_buffer: &CommandBuffer, texture: &Texture, slice: u32, layers: u32) {
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(texture.clone());
        c.slice = slice;
        c.load_action = LoadAction::Clear;
        c.store_action = StoreAction::Store;
        c.clear_color = ClearColor::new(0.5, 0.0, 0.0, 1.0);
        d.render_target_array_length = layers;
        (command_buffer.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("a pass of {layers} layers from {slice}: {error}"))
            .end_encoding();
    }

    /// [`clear`] in a command buffer of its own on `queue`, committed and complete with no error.
    fn run(name: &str, queue: &CommandQueue, texture: &Texture, slice: u32, layers: u32) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        clear(&command_buffer, texture, slice, layers);
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// The views `texture` keeps, each its level, first layer and layer count, in order.
    fn views(texture: &Texture) -> Vec<(u32, u32, u32)> {
        let mut views = TextureObject::attachment_views(texture);
        views.sort_unstable();
        views
    }

    /// The views of level 0 at each `(slice, layers)` of `passes`, in order.
    fn of(passes: &[(u32, u32)]) -> Vec<(u32, u32, u32)> {
        let mut views: Vec<_> = (passes.iter()).map(|&(s, l)| (0, s, l)).collect();
        views.sort_unstable();
        views
    }

    /// A cube's six faces one by one, then the six layered: seven views, the cube's bound (each
    /// face alone, and one layered view), and a second round of the same passes makes none.
    #[test]
    fn every_device_keeps_a_cubes_faces_and_its_layered_view() {
        each_device("attachment_views_cube", |name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.gauges().attachment_views;
            let cube = target(&device, TextureType::Cube, 1);
            let passes: Vec<(u32, u32)> = (0..6).map(|face| (face, 1)).chain([(0, 6)]).collect();
            for round in 0..2 {
                for &(slice, layers) in &passes {
                    run(name, &queue, &cube, slice, layers);
                }
                assert_eq!(views(&cube), of(&passes), "{name}: round {round}");
                assert_eq!(
                    counters.gauges().attachment_views,
                    before + 7,
                    "{name}: round {round}"
                );
            }
            drop(cube);
            within("the cube's views freed", || {
                counters.gauges().attachment_views == before
            });
            drop((queue, device));
        });
    }

    /// A 2D array of four slices, whose bound is five views (each slice alone, and one layered
    /// view), rendered at each of its ten first slices and layer counts. The first, one layer from
    /// slice 0, is rendered by a command buffer that then waits at an event, in flight, while the
    /// other nine render on another queue, each retired before the next: past the bound each new
    /// view evicts the least recently rendered idle one, so the texture keeps five, the held one
    /// among them, though it is the least recently rendered. Once the held command buffer retires,
    /// a view rendered again after its eviction evicts the held one, now idle.
    #[test]
    fn every_device_bounds_an_arrays_views_and_keeps_a_held_one_until_it_retires() {
        each_device("attachment_views_array", |name, _, device| {
            const SLICES: u32 = 4;
            const BOUND: usize = 5;
            let queue = device.new_command_queue(4).expect("a queue");
            let other = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.gauges().attachment_views;
            let array = target(&device, TextureType::Type2DArray, SLICES);
            let (ran, release) = (shared_event(&device), shared_event(&device));

            // Held: its pass renders one layer from slice 0 and runs, then it waits for `release`.
            let held = queue.command_buffer().expect("a command buffer");
            clear(&held, &array, 0, 1);
            (held.encode_signal_event(ran.as_event(), 1)).expect("a signal");
            (held.encode_wait_for_event(release.as_event(), 1)).expect("a wait");
            held.commit().expect("a commit");
            assert!(
                (ran.wait_until_signaled_value(1, PATIENCE)).expect("a wait"),
                "{name}: the held command buffer's pass ran"
            );

            let others: Vec<(u32, u32)> = (0..SLICES)
                .flat_map(|slice| (1..=SLICES - slice).map(move |layers| (slice, layers)))
                .filter(|&pass| pass != (0, 1))
                .collect();
            assert_eq!(others.len(), 9, "{name}: every first slice and layer count");
            for (n, &(slice, layers)) in others.iter().enumerate() {
                run(name, &other, &array, slice, layers);
                let kept = views(&array);
                assert!(
                    kept.contains(&(0, 0, 1)),
                    "{name}: the held view, {} views later: {kept:?}",
                    n + 1
                );
                assert!(
                    kept.len() <= BOUND,
                    "{name}: {} views past the bound of {BOUND}, {} views later: {kept:?}",
                    kept.len(),
                    n + 1
                );
            }
            let mut kept = others[others.len() - (BOUND - 1)..].to_vec();
            kept.push((0, 1));
            assert_eq!(
                views(&array),
                of(&kept),
                "{name}: the held view and the four rendered last"
            );
            within("the evicted views freed", || {
                counters.gauges().attachment_views == before + BOUND as u64
            });
            assert_eq!(
                held.status(),
                crate::CommandBufferStatus::Committed,
                "{name}: in flight throughout"
            );

            // Retired, the held view is idle and the least recently rendered.
            release.set_signaled_value(1);
            finished(name, &held);
            assert_eq!(held.error(), None, "{name}");
            let again = others[0];
            run(name, &other, &array, again.0, again.1);
            let mut kept = others[others.len() - (BOUND - 1)..].to_vec();
            kept.push(again);
            assert_eq!(
                views(&array),
                of(&kept),
                "{name}: the retired view gave its place to the one rendered again"
            );
            within("the retired view freed", || {
                counters.gauges().attachment_views == before + BOUND as u64
            });

            drop((array, held, ran, release));
            within("the array's views freed", || {
                counters.gauges().attachment_views == before
            });
            drop((queue, other, device));
        });
    }

    /// A 1-mip, 1-layer 2D color render target with identity swizzle and a sampled view reuses
    /// its sampled `VkImageView` directly for render-pass attachments without calling
    /// `vkCreateImageView` a second time or bumping `Gauge::AttachmentViews`.
    #[test]
    fn every_device_reuses_sampled_view_for_single_slice_2d_color_attachment() {
        each_device("attachment_views_reuse_sampled", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::BGRA8Unorm, 8, 8);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            let tex = device.new_texture(&d, Some(4096)).expect("a 2D target");

            let before_creates = counters.metrics().image_view_creates.count;
            let before_gauge = counters.gauges().attachment_views;
            run(name, &queue, &tex, 0, 1);
            assert_eq!(
                counters.metrics().image_view_creates.count,
                before_creates,
                "{name}: render pass must reuse sampled view without vkCreateImageView"
            );
            assert_eq!(
                counters.gauges().attachment_views,
                before_gauge,
                "{name}: AttachmentViews gauge stays unchanged on sampled-view reuse"
            );
            assert!(
                views(&tex).is_empty(),
                "{name}: no AttachmentView pushed into attachments list"
            );
            drop(tex);
            within("reused sampled view drops cleanly", || {
                counters.gauges().attachment_views == before_gauge
            });
            drop((queue, device));
        });
    }

    /// Combined depth-stencil, swizzled, and multi-mip textures must NOT reuse their sampled view
    /// for render-pass attachments (Vulkan requires full attachment aspects, identity swizzle,
    /// and a single mip level).
    #[test]
    fn every_device_allocates_dedicated_attachment_view_when_sampled_view_is_ineligible() {
        each_device("attachment_views_ineligible_sampled", |name, _, device| {
            use crate::{TextureSwizzle, TextureSwizzleChannels};
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();

            // (1) Combined Depth32FloatStencil8: sampled view has DEPTH aspect only, attachment needs DEPTH|STENCIL.
            let mut ds_desc = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::Depth32FloatStencil8,
                8,
                8,
            );
            ds_desc.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            ds_desc.storage_mode = StorageMode::Private;
            let ds = device.new_texture(&ds_desc, Some(4096)).expect("ds target");

            // (2) Non-identity swizzle on a 1-mip 2D color target (created via view, since Metal
            // permits swizzled views over RENDER_TARGET textures while rejecting swizzle on the
            // texture's own descriptor).
            let mut base_desc =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
            base_desc.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            base_desc.storage_mode = StorageMode::Private;
            let base = device
                .new_texture(&base_desc, Some(4097))
                .expect("base target");
            let swz = base
                .new_texture_view_with_swizzle(
                    PixelFormat::RGBA8Unorm,
                    TextureType::Type2D,
                    0..1,
                    0..1,
                    TextureSwizzleChannels {
                        red: TextureSwizzle::Blue,
                        green: TextureSwizzle::Green,
                        blue: TextureSwizzle::Red,
                        alpha: TextureSwizzle::Alpha,
                    },
                    Some(4098),
                )
                .expect("swizzled view");

            // (3) Multi-mip 2D color target.
            let mut mip_desc =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
            mip_desc.mipmap_level_count = 2;
            mip_desc.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            mip_desc.storage_mode = StorageMode::Private;
            let mip = device
                .new_texture(&mip_desc, Some(4099))
                .expect("mipped target");

            let before_creates = counters.metrics().image_view_creates.count;
            let before_gauge = counters.gauges().attachment_views;

            // Clear depth-stencil + swizzled color together, then clear level 0 of multi-mip.
            let cb = queue.command_buffer().expect("cb");
            let mut rp = RenderPassDescriptor::default();
            rp.color_attachments[0].texture = Some(swz.clone());
            rp.color_attachments[0].load_action = LoadAction::Clear;
            rp.color_attachments[0].store_action = StoreAction::Store;
            rp.depth_attachment.texture = Some(ds.clone());
            rp.depth_attachment.load_action = LoadAction::Clear;
            rp.depth_attachment.store_action = StoreAction::Store;
            rp.stencil_attachment.texture = Some(ds.clone());
            rp.stencil_attachment.load_action = LoadAction::Clear;
            rp.stencil_attachment.store_action = StoreAction::Store;
            cb.render_command_encoder(&rp)
                .expect("swz+ds pass")
                .end_encoding();
            cb.commit().expect("commit");
            finished(name, &cb);
            assert_eq!(cb.error(), None, "{name}: swz+ds pass");

            run(name, &queue, &mip, 0, 1);

            assert_eq!(
                counters.metrics().image_view_creates.count,
                before_creates + 3,
                "{name}: ds, swizzled, and multi-mip must each allocate a dedicated attachment view"
            );
            assert_eq!(
                counters.gauges().attachment_views,
                before_gauge + 3,
                "{name}: AttachmentViews gauge must reflect all 3 dedicated views"
            );

            drop((ds, swz, base, mip, rp, cb));
            within("all 3 dedicated views freed", || {
                counters.gauges().attachment_views == before_gauge
            });
            drop((queue, device));
        });
    }
}
