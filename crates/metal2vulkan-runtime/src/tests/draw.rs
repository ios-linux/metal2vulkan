//! Draws: the render encoder's state and its draws.
//!
//! - A viewport is Vulkan's with its height negated, from `y + height`; one of no width or height
//!   is one pixel wide or high and covers no pixel; the pixels a viewport covers are its own,
//!   fractional edges widened, cut to the render area.
//! - Under a device cfg, on every device of the cfg's kind, of the owned fixtures
//!   `examples/runtime_examples.ll` and `engine/fca_vertex_unread_attribute.ll`:
//!   - triangles whose vertex function reads its positions and colors from buffers by vertex ID
//!     land where Metal's clip space puts them (y up): a direct draw, an indexed draw of 16-bit
//!     indices through a scissor rectangle, and a direct draw through a viewport, which cuts it
//!     to its pixels. The pass is one submission, its two barriers and the segment's end, makes no
//!     pipeline and copies no byte of the runtime's own; a memory barrier after draws that wrote
//!     no memory records nothing.
//!   - viewports past the device's `viewportBoundsRange` or `maxViewportDimensions`, on one side
//!     each, and a mirrored one and one with depths past `[0, 1]`, all over no pixel of the
//!     target, draw nothing, set alone or among several, and a draw after them through a
//!     viewport that fits lands where Metal puts it; a viewport wider than the device's largest,
//!     over the target, is refused.
//!   - 2,000 draws in one encoder move none of the device's counters while it is open; its end
//!     adds the pass, the push and the 1,999 pushes held.
//!   - on a GPU, the lock budget (`crate::tests::locks`): 2,000 draws more in a recording, and
//!     2,000 more each with a vertex buffer and a fragment texture set before it, add no locked
//!     instruction.
//!   - a draw of lines makes its content's line `VkPipeline` once, a first-use wait, and draws
//!     its row; a state whose descriptor names the line class makes it at its
//!     finish_pipeline, and its first draw of lines makes nothing and waits for nothing.
//!   - lines draw at width 1 alone: at width 2 a draw of lines or a line strip is
//!     `DrawKind::LineWidth` and a triangle draws; at 1 again, and in a later encoder, lines draw.
//!   - points (the owned fixture `engine/rt6_render_state.ll`'s `rt6_point`, of
//!     `[[point_size]]` 4) cover the pixels whose centres their square holds, the content's
//!     point `VkPipeline` made at its first draw of points, a first-use wait; a state whose
//!     descriptor names the point class makes that pipeline at its finish_pipeline, and its
//!     points of a function without `[[point_size]]` are 1 pixel each; under another class
//!     such points rasterize nothing, and a triangle drawn after them draws through the
//!     encoder's scissor.
//!   - a stencil state that replaces the stencil marks what a draw covers, and one that tests it
//!     keeps a later draw to those pixels.
//!   - a pass clears, loads and stores a shader-read `Depth32Float` depth attachment that its
//!     draws, under Metal's default depth-stencil state, neither test nor write: one submission,
//!     three barriers and one pass each; a state without the pass's depth format, or with one in
//!     a pass without a depth attachment, is the formats' gap, and a depth test is its own.
//!   - a fragment function samples a texture through its constexpr sampler at the index the
//!     consumer gave it: each pixel reads its own texel.
//!   - a fragment function's second output for colour attachment 0 (the owned fixture
//!     `engine/stage_io.ll`'s `stage_io_fragment_dual_source`) is the blend's second source.
//!   - a vertex function stores to device memory (the owned fixture `engine/rvc_draw_bases.ll`'s
//!     `draw_bases_in_a_vertex_function`), its state's rasterization disabled: each vertex of each
//!     instance writes its slot.
//!   - four samples (the owned fixture `engine/psc_sample_coverage.ll`'s `psc_read_samples`): a
//!     triangle drawn by a state of `rasterSampleCount` 4 into a 4-sample target covers, per
//!     sample as a kernel reads them, every pixel on one side of its edge, none on the other and,
//!     on it, Metal's 4x positions below it, which are Vulkan's standard locations the floor
//!     requires;
//!     a 1-sample state in the pass is the formats' gap, and a pass of a 4-sample and a 1-sample
//!     attachment `RenderPassKind::SampleCounts`.
//!   - a fragment function that returns `get_num_samples()` (the owned fixture
//!     `engine/spc_num_samples.ll`) writes 1 to every pixel of a 1-sample `R32Uint` target through
//!     a state of `rasterSampleCount` 1, and 4 to every sample of a 4-sample one through a state
//!     of 4, where the device renders 4 samples of `R32Uint`.
//!   - a vertex function that reads `[[base_instance]]` (the owned fixture
//!     `engine/icb_merged_draws.ll`'s `icb_merged_vertex`) draws, and every pixel it covers reads
//!     the draw's base instance and its instance ID from it.
//!   - a vertex function's `[[stage_in]]` attributes come from a vertex buffer, and from
//!     `set_vertex_bytes`' copy, fetched in fixed function; an unnormalized signed-integer
//!     attribute (the owned fixture `engine/icb_merged_attributes.ll`'s `short` mark) is
//!     sign-extended into a variable declared `int`, and a layout stepped per instance at rate 2
//!     is the translator's refusal; a layout at Metal's constant step reads its first element
//!     for every vertex and instance, from a base instance of 1.
//!   - a draw whose vertex buffer is bound off its argument's alignment is refused before
//!     anything is recorded, and the same buffers bound aligned draw.
//!   - 32-bit indices 2 bytes past a multiple of 256 in their block are refused before anything
//!     is recorded, and 16-bit indices there draw.
//!   - what Metal refuses is refused, and what a draw does not build is a gap: no pipeline state,
//!     a pipeline state of other formats than the pass's, a depth test, a stencil test without a
//!     stencil attachment, a misaligned index offset, a non-finite viewport and a mirrored one over
//!     the target.
//!   - a pass with a visibility result buffer draws, its command buffer keeps the buffer until it
//!     retires, and its bytes stay as they were; `Disabled` at any offset records nothing, and the
//!     pass takes the submission, barrier and pass one without the buffer takes (`Boolean` and
//!     `Counting` are `tests::visibility`'s).
//!   - an indexed draw's index buffer and an indexed indirect draw's, each the one holder of its
//!     Shared block, dropped once encoded and before the commit, are kept with their blocks until
//!     the command buffer retires: the draws read their own indices, not those of blocks taken
//!     after the drops, and neither block is back in the pool before the retirement.
//!
//! `llvm-as` assembles the fixtures; without it a device test skips visibly.

use crate::render_encoder::{viewport_pixels, vk_viewport};
use crate::Viewport;

/// A viewport of `x`, `y`, `width` and `height`, depths 0 to 1.
fn viewport(x: f64, y: f64, width: f64, height: f64) -> Viewport {
    Viewport {
        origin_x: x,
        origin_y: y,
        width,
        height,
        znear: 0.0,
        zfar: 1.0,
    }
}

/// Vulkan's viewport is Metal's flipped; one of no extent is a pixel that covers nothing.
#[test]
fn a_viewport_is_vulkans_flipped_and_covers_its_own_pixels() {
    let v = vk_viewport(&viewport(2.0, 4.0, 8.0, 6.0));
    assert_eq!([v.x, v.y, v.width, v.height], [2.0, 10.0, 8.0, -6.0]);
    // Metal's own flip is a positive Vulkan height.
    let v = vk_viewport(&viewport(0.0, 8.0, 4.0, -8.0));
    assert_eq!([v.x, v.y, v.width, v.height], [0.0, 0.0, 4.0, 8.0]);
    let v = vk_viewport(&viewport(1.0, 1.0, 0.0, 0.0));
    assert_eq!([v.width, v.height], [1.0, -1.0]);
    // Fractional edges widen to whole pixels, cut to the area; no extent covers nothing.
    assert_eq!(
        viewport_pixels(&viewport(0.5, 1.25, 3.0, 2.5), [8, 8]),
        [[0, 4], [1, 4]]
    );
    assert_eq!(
        viewport_pixels(&viewport(-4.0, 6.0, 16.0, 8.0), [8, 8]),
        [[0, 8], [6, 8]]
    );
    assert_eq!(
        viewport_pixels(&viewport(0.0, 8.0, 4.0, -8.0), [8, 8]),
        [[0, 4], [0, 8]]
    );
    assert_eq!(
        viewport_pixels(&viewport(2.0, 2.0, 0.0, 4.0), [8, 8]),
        [[2, 2], [2, 2]]
    );
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, finished, within};
    use crate::texture::TextureObject;
    use crate::{
        Block, Buffer, ColorAttachmentDescriptor, CommandBuffer, CompareFunction, CullMode,
        DepthStencilDescriptor, Device, DrawKind, Error, FunctionDescriptor, Gap, IndexBuffer,
        IndexClass, IndexType, Library, MemoryClass, NumberedSampler, PixelFormat, PrimitiveType,
        Refusal, RefusalBasis, Region, RenderPassDescriptor, RenderPipelineDescriptor,
        RenderPipelineState, ScissorRect, StageSource, StencilOperation, StorageMode, Texture,
        TextureDescriptor, TextureType, TextureUsage, Viewport, VisibilityResultMode,
    };
    use metal2vulkan::error::Feature;
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
    use metal2vulkan::metal::{DataType, VertexFormat, VertexStepFunction};
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan_devtools::{
        engine_dir, fixtures_dir, llvm_assemble, llvm_assemble_text, AssembleError,
    };
    use std::path::Path;

    /// The side of the targets.
    pub(crate) const SIDE: u32 = 8;
    /// The constexpr sampler's index the test gives `sampled_fragment`.
    pub(crate) const CONSTEXPR: u32 = 3;

    /// The library of `ll`, or None where `llvm-as` is missing.
    pub(crate) fn library(ll: &Path) -> Option<Library> {
        match llvm_assemble(ll) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{}: {error:?}", ll.display()),
        }
    }

    pub(crate) fn examples() -> Option<Library> {
        library(&fixtures_dir().join("examples/runtime_examples.ll"))
    }

    /// `colored_vertex` with `fragment`, drawing into one colour attachment of `color`.
    pub(crate) fn descriptor(
        library: &Library,
        fragment: &str,
        color: PixelFormat,
    ) -> RenderPipelineDescriptor {
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("colored_vertex"));
        d.fragment = Some(function(fragment));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(color));
        d
    }

    /// The state of `d` on `device`, its main pipelines then finished, as a consumer finishes
    /// them once it has answered.
    pub(crate) fn state(
        name: &str,
        device: &Device,
        d: &RenderPipelineDescriptor,
    ) -> RenderPipelineState {
        let state = unfinished(name, device, d);
        (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: finished: {error}"));
        state
    }

    /// The state of `d` on `device`, its main pipelines not made yet.
    pub(crate) fn unfinished(
        name: &str,
        device: &Device,
        d: &RenderPipelineDescriptor,
    ) -> RenderPipelineState {
        (device.new_render_pipeline_state(d, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// Shared buffers in one block, 256 bytes apart.
    pub(crate) struct Buffers {
        block: Block,
        next: u64,
    }

    impl Buffers {
        pub(crate) fn new(device: &Device) -> Buffers {
            Buffers::sized(device, 65536)
        }

        /// Buffers from a block of `bytes`.
        pub(crate) fn sized(device: &Device, bytes: u64) -> Buffers {
            Buffers {
                block: (device.take_block(MemoryClass::Shared, bytes)).expect("a block"),
                next: 0,
            }
        }

        /// A buffer of `bytes`.
        pub(crate) fn of(&mut self, device: &Device, bytes: &[u8]) -> Buffer {
            self.at(device, bytes, 0)
        }

        /// A buffer of `bytes`, `skew` bytes past the place [`of`](Self::of) would take.
        pub(crate) fn at(&mut self, device: &Device, bytes: &[u8], skew: u64) -> Buffer {
            let len = bytes.len() as u64;
            let at = self.next + skew;
            let buffer = (device.new_buffer(self.block.id, at, len, Some(0))).expect("a buffer");
            self.next += (skew + len).next_multiple_of(256);
            let contents = buffer.contents().expect("a Shared buffer");
            // SAFETY: the range lies in the buffer, which is alive, and no GPU work uses it.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len())
            };
            buffer
        }
    }

    pub(crate) fn floats(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// A 2D render target of `format`, `SIDE` a side, with no index of its own
    /// ([`Device::new_texture_for_views`]).
    pub(crate) fn target(device: &Device, format: PixelFormat, usage: TextureUsage) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{format:?}: {error}"))
    }

    /// The texels of `texture`, `unit` bytes each.
    pub(crate) fn read(texture: &Texture, unit: usize) -> Vec<u8> {
        let row = SIDE as usize * unit;
        let mut bytes = vec![0; row * SIDE as usize];
        let region = Region {
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
        };
        (texture.get_bytes(
            &mut bytes,
            row as u64,
            (row * SIDE as usize) as u64,
            region,
            0,
            0,
        ))
        .expect("get_bytes");
        bytes
    }

    /// A pass that clears `color` to opaque black, with `stencil` cleared to 0 where given.
    pub(crate) fn pass(color: &Texture, stencil: Option<&Texture>) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(color.clone());
        c.load_action = crate::LoadAction::Clear;
        if let Some(stencil) = stencil {
            d.stencil_attachment.texture = Some(stencil.clone());
        }
        d
    }

    /// `command_buffer` committed and complete with no error.
    pub(crate) fn run(name: &str, command_buffer: &CommandBuffer) {
        command_buffer.commit().expect("a commit");
        finished(name, command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// The RGBA8 texel `color` of a float colour of 0 or 1 channels.
    fn rgba8(color: [f32; 4]) -> [u8; 4] {
        color.map(|c| (c * 255.0) as u8)
    }

    pub(crate) const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
    pub(crate) const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    pub(crate) const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
    const WHITE: [f32; 4] = [1.0; 4];

    /// The fixture's vertices, positions and colors: the top half of clip space (y up) in green,
    /// then the whole of it in blue and in white, three each.
    pub(crate) fn vertices(device: &Device, buffers: &mut Buffers) -> (Buffer, Buffer) {
        let top = [-1.0, 0.0, 3.0, 0.0, -1.0, 4.0];
        let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let positions: Vec<f32> = [top, whole, whole].concat();
        let colors: Vec<f32> = [GREEN, BLUE, WHITE]
            .iter()
            .flat_map(|c| [*c; 3].concat())
            .collect();
        (
            buffers.of(device, &floats(&positions)),
            buffers.of(device, &floats(&colors)),
        )
    }

    /// The texels of `SIDE` rows of `SIDE` texels, `texel(x, y)` each.
    pub(crate) fn texels(texel: impl Fn(u32, u32) -> [f32; 4]) -> Vec<u8> {
        (0..SIDE)
            .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
            .flat_map(|(x, y)| rgba8(texel(x, y)))
            .collect()
    }

    /// Triangles land where Metal's clip space puts them, through a scissor rectangle and a
    /// viewport. A changed clip records only its scissor, an equivalent clip records neither
    /// command, and the pass needs one barrier, no new pipeline and no copy.
    #[test]
    fn every_device_draws_triangles_where_metal_puts_them() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("draw_triangles", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let indices = buffers.of(&device, &[3, 0, 4, 0, 5, 0, 0, 0]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            // The upload that moves the new target to its home layout, in a submission apart.
            let first = queue.command_buffer().expect("a command buffer");
            (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            run(name, &first);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            // The top half, green.
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            draw(encoder.memory_barrier());
            // The whole target in blue, through the bottom-right quarter's rectangle.
            encoder.set_scissor_rect(ScissorRect {
                x: 4,
                y: 4,
                width: 4,
                height: 40,
            });
            let indexed = IndexBuffer {
                buffer: &indices,
                offset: 0,
                index_type: IndexType::UInt16,
            };
            draw(encoder.draw_indexed_primitives(PrimitiveType::Triangle, 3, indexed, 1, 0, 0));
            assert_eq!(encoder.clip_commands, [1, 2], "{name}: only the clip changed");
            // The plural setter cuts this oversized rectangle to the same bottom-right quarter.
            draw(encoder.set_scissor_rects(&[ScissorRect {
                x: 4,
                y: 4,
                width: u64::MAX,
                height: u64::MAX,
            }]));
            // The green triangle covers only the top half, outside that clip.
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            assert_eq!(encoder.clip_commands, [1, 2], "{name}: repeated effective clip");
            // The whole target in white, through the bottom-left quarter's viewport, which cuts
            // it to its pixels.
            encoder.set_scissor_rect(ScissorRect {
                x: 0,
                y: 0,
                width: 8,
                height: 8,
            });
            draw(encoder.set_viewport(Viewport {
                origin_x: 0.0,
                origin_y: 4.0,
                width: 4.0,
                height: 4.0,
                znear: 0.0,
                zfar: 1.0,
            }));
            encoder.set_cull_mode(CullMode::None);
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            assert_eq!(encoder.clip_commands, [2, 3], "{name}: viewport and clip");
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.submissions - before.submissions,
                    after.barriers - before.barriers,
                    after.passes - before.passes,
                    after.pipelines_created - before.pipelines_created,
                    after.bytes_copied - before.bytes_copied,
                ),
                (1, 1, 1, 0, 0),
                "{name}: submissions, barriers, passes, pipelines made, bytes copied"
            );
            let want = texels(|x, y| match (x, y) {
                (_, 0..4) => GREEN,
                (0..4, _) => WHITE,
                _ => BLUE,
            });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: four draws in one pass, 1 barrier, no pipeline made");
        });
    }

    /// A viewport past the device's `viewportBoundsRange` or `maxViewportDimensions`, or with a
    /// negative width or a depth range past `[0, 1]`, that covers no pixel of the render area
    /// draws nothing, as Metal draws nothing through it, and a draw after it through a viewport
    /// that fits lands where Metal puts it; one past the device's limits that covers a pixel is
    /// refused. The layer checks each viewport recorded against `VkViewport`'s valid usage
    /// (`VUID-VkViewport-x-01232` and the rest).
    #[test]
    fn every_device_draws_nothing_through_a_viewport_past_its_bounds() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("viewport_past_bounds", |name, _, device| {
            let limits = &device.core().limits;
            let [low, high] = limits.viewport_bounds.map(f64::from);
            let [wide, tall] = limits.max_viewport.map(f64::from);
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            encoder.set_cull_mode(CullMode::None);
            let side = f64::from(SIDE);
            let at = |x, y, width, height| Viewport {
                origin_x: x,
                origin_y: y,
                width,
                height,
                znear: 0.0,
                zfar: 1.0,
            };
            // Each past one of the device's limits, over no pixel of the target: an origin whose
            // x plus the width passes the range's top (a WebGL page's far viewport), an origin
            // below the range's bottom, the same two in y, a flipped one whose origin passes the
            // top, and one wider, and one taller, than the device's largest viewport; then the
            // other two Vulkan takes in no form, over no pixel either: a negative width and a
            // depth range past `[0, 1]`.
            let past = [
                (
                    "x plus width past the range",
                    at(high - 4.0, 0.0, side, side),
                ),
                ("x below the range", at(low - 2.0 * side, 0.0, side, side)),
                (
                    "y plus height past the range",
                    at(0.0, high - 4.0, side, side),
                ),
                ("y below the range", at(0.0, low - 2.0 * side, side, side)),
                (
                    "a flipped y past the range",
                    at(0.0, high + 4.0, side, -side),
                ),
                (
                    "wider than the largest",
                    at(-(wide + 2.0), 0.0, wide + 1.0, side),
                ),
                (
                    "taller than the largest",
                    at(0.0, -(tall + 2.0), side, tall + 1.0),
                ),
                (
                    "a mirrored one left of the target",
                    at(0.0, 0.0, -side, side),
                ),
                (
                    "depths past [0, 1] left of the target",
                    Viewport {
                        zfar: 2.0,
                        ..at(-2.0 * side, 0.0, side, side)
                    },
                ),
            ];
            for (case, viewport) in past {
                (encoder.set_viewport(viewport))
                    .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                // The whole of clip space, in white.
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            }
            // Through several, the function selecting none: viewport 0, past the range.
            draw(encoder.set_viewports(&[past[0].1, at(0.0, 0.0, side, side)]));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            // Wider than the largest, over the target: no Vulkan viewport maps clip space as it
            // does.
            assert_eq!(
                format!(
                    "{:?}",
                    encoder.set_viewport(at(-wide / 2.0, 0.0, wide + side, side))
                ),
                format!(
                    "{:?}",
                    Err::<(), _>(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::Viewport
                    }))
                ),
                "{name}: a viewport wider than the largest, over the target"
            );
            // The whole of clip space in blue, through the left half's viewport.
            draw(encoder.set_viewport(at(0.0, 0.0, side / 2.0, side)));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let want = texels(|x, _| match x < SIDE / 2 {
                true => BLUE,
                false => BLACK,
            });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!(
                "{name}: {} viewports past bounds [{low}, {high}] and dimensions [{wide}, {tall}] \
                 drew nothing",
                past.len() + 1
            );
        });
    }

    /// What an encoder's commands count reaches the device's counters once, at the encoder's
    /// end: 2,000 draws move none of them while the encoder is open, and its end adds the pass,
    /// the push and the 1,999 pushes held.
    #[test]
    fn every_device_counts_an_encoders_draws_at_its_end() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("draw_counts", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let first = queue.command_buffer().expect("a command buffer");
            (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            run(name, &first);
            let counters = device.counters();
            settled(&device);
            let counted =
                |m: &crate::Metrics| (m.passes, m.barriers, m.pushes, m.pushes_held, m.ring_writes);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            for _ in 0..2_000 {
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            }
            let open = counters.metrics();
            assert_eq!(
                counted(&open),
                counted(&before),
                "{name}: passes, barriers, pushes, pushes held and ring writes while it is open"
            );
            encoder.end_encoding();
            let ended = counters.metrics();
            assert_eq!(
                (
                    ended.passes - before.passes,
                    ended.pushes - before.pushes,
                    ended.pushes_held - before.pushes_held,
                ),
                (1, 1, 1_999),
                "{name}: passes, pushes and pushes held at its end"
            );
            run(name, &command_buffer);
            let want = texels(|_, y| match y {
                0..4 => GREEN,
                _ => BLACK,
            });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: 2,000 draws counted once, at the encoder's end");
        });
    }

    /// The lock budget of draws (`crate::tests::locks`): a recording of 4,000 draws executes no
    /// more locked instructions than one of 2,000.
    #[test]
    #[cfg(m2v_gpu)]
    fn every_gpu_adds_no_locked_instruction_per_draw() {
        use crate::tests::locks::Locks;
        let Some(library) = examples() else {
            return;
        };
        let Some(locks) = Locks::open("draw_locks", "draw") else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        locks.each_device("draw_locks", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            locks.per_added(name, ("draw", "draw"), 2_000, |count| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                for _ in 0..count {
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
                encoder.end_encoding();
                run(name, &command_buffer);
            });
        });
    }

    /// The lock budget of binds (`crate::tests::locks`): a recording of 4,000 draws, each with a
    /// vertex buffer and a fragment texture set before it, both alternating between two objects
    /// so that every set changes its slot, executes no more locked instructions than one of
    /// 2,000.
    #[test]
    #[cfg(m2v_gpu)]
    fn every_gpu_adds_no_locked_instruction_per_bind() {
        use crate::tests::locks::Locks;
        let Some(library) = examples() else {
            return;
        };
        let Some(locks) = Locks::open("bind_locks", "bound_draw") else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        locks.each_device("bind_locks", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let (other, _) = vertices(&device, &mut buffers);
            let positions = [positions, other];
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let textures = [4096, 4097].map(|index| {
                let mut d =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
                d.usage = TextureUsage::SHADER_READ;
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            locks.per_added(name, ("bound draw", "bound_draw"), 2_000, |count| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                for at in 0..count as usize {
                    draw(encoder.set_vertex_buffer(Some(&positions[at % 2]), 0, 0));
                    draw(encoder.set_fragment_texture(Some(&textures[at % 2]), 0));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
                encoder.end_encoding();
                run(name, &command_buffer);
            });
        });
    }

    /// A draw of lines makes the line pipeline once and draws its row.
    #[test]
    fn every_device_makes_its_line_pipeline_at_the_first_draw_of_lines() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("draw_lines", |name, _, device| {
            let state = state(name, &device, &d);
            // A line across row 2's centres, Metal's y up.
            let y = 1.0 - 2.5 / 4.0;
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, y, 1.0, y]));
            let colors = buffers.of(&device, &floats(&[GREEN, GREEN].concat()));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            for round in 0..2 {
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let draw =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.draw_primitives(PrimitiveType::Line, 0, 2, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let after = counters.metrics();
                let made = u64::from(round == 0);
                assert_eq!(
                    (
                        after.pipelines_created - before.pipelines_created,
                        after.first_use_waits - before.first_use_waits,
                    ),
                    (made, made),
                    "{name}: round {round}: pipelines made, first-use waits"
                );
                let texels = read(&color, 4);
                let at = |x: u32, y: u32| {
                    let i = ((y * SIDE + x) * 4) as usize;
                    [texels[i], texels[i + 1], texels[i + 2], texels[i + 3]]
                };
                for x in 1..SIDE - 1 {
                    assert_eq!(at(x, 2), rgba8(GREEN), "{name}: ({x}, 2)");
                    assert_eq!(at(x, 5), rgba8(BLACK), "{name}: ({x}, 5)");
                }
            }
            println!("{name}: one line pipeline, made at the first draw of lines");
        });
    }

    /// A plain state draws its lines by Bresenham's rule, and one that enables alpha to coverage or
    /// alpha to one by the device's default rule, which Vulkan's Bresenham mode leaves for such a
    /// state. Neither state carries `PrecisionNote::DeviceLineRasterization`: the draw of lines
    /// does, on every device (`RenderCommandEncoder::LINE_NOTE`). Each draws its line across row 2.
    #[test]
    fn every_device_draws_lines_under_alpha_to_coverage_or_one() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut coverage = plain.clone();
        coverage.alpha_to_coverage = true;
        let mut one = plain.clone();
        one.alpha_to_one = true;
        let note = crate::PrecisionNote::DeviceLineRasterization;
        assert_eq!(crate::RenderCommandEncoder::LINE_NOTE, note);
        each_device("draw_line_rule", |name, _, device| {
            let y = 1.0 - 2.5 / 4.0;
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, y, 1.0, y]));
            let colors = buffers.of(&device, &floats(&[GREEN, GREEN].concat()));
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let alpha_to_one = (device.core().translator.profile().enabled().features)
                .contains(&metal2vulkan::device::VkFeature::AlphaToOne);
            for (what, d) in [
                ("plain", &plain),
                ("alpha to coverage", &coverage),
                ("alpha to one", &one),
            ] {
                if d.alpha_to_one && !alpha_to_one {
                    // A device without `alphaToOne`: the translator's typed refusal.
                    let refusal = metal2vulkan::error::Error::Unsupported(
                        metal2vulkan::error::Unsupported::needs(
                            metal2vulkan::error::Feature::AlphaToOne,
                            metal2vulkan::error::Capability::Feature(
                                metal2vulkan::device::VkFeature::AlphaToOne,
                            ),
                        ),
                    );
                    match device.new_render_pipeline_state(d, crate::tests::no_constexpr_samplers) {
                        Err(Error::Translation { error, .. }) => {
                            assert_eq!(error, refusal, "{name}: {what}")
                        }
                        made => panic!("{name}: {what}: {:?}", made.err()),
                    }
                    continue;
                }
                let state = state(name, &device, d);
                assert!(
                    !state.precision_notes().contains(&note),
                    "{name}: {what}: the line note on the state"
                );
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.draw_primitives(PrimitiveType::Line, 0, 2, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let texels = read(&color, 4);
                for x in 1..SIDE - 1 {
                    let i = ((2 * SIDE + x) * 4) as usize;
                    assert_eq!(texels[i..i + 4], rgba8(GREEN), "{name}: {what}: ({x}, 2)");
                }
            }
            println!("{name}: lines drawn plain, under alpha to coverage and under alpha to one");
        });
    }

    /// A state whose descriptor names the line class (`inputPrimitiveTopology`) makes its line
    /// pipeline as a main one, its `finish_pipeline` making it beside the triangle one: its
    /// first draw of lines makes nothing and waits for nothing, and draws its row.
    #[test]
    fn every_device_makes_a_line_class_state_s_line_pipeline_at_its_make() {
        use metal2vulkan::metal::PrimitiveTopologyClass;

        let Some(library) = examples() else {
            return;
        };
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.input_primitive_topology = PrimitiveTopologyClass::Line;
        each_device("draw_line_class", |name, _, device| {
            let counters = device.counters();
            let made = counters.metrics();
            let state = state(name, &device, &d);
            let created = counters.metrics();
            assert_eq!(
                created.pipelines_created - made.pipelines_created,
                2,
                "{name}: the triangle and the line pipelines, made by finish_pipeline"
            );
            // A line across row 2's centres, Metal's y up.
            let y = 1.0 - 2.5 / 4.0;
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, y, 1.0, y]));
            let colors = buffers.of(&device, &floats(&[GREEN, GREEN].concat()));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.draw_primitives(PrimitiveType::Line, 0, 2, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.pipelines_created - created.pipelines_created,
                    after.first_use_waits - created.first_use_waits,
                ),
                (0, 0),
                "{name}: the first draw of lines: pipelines made, first-use waits"
            );
            let texels = read(&color, 4);
            for x in 1..SIDE - 1 {
                let i = ((2 * SIDE + x) * 4) as usize;
                assert_eq!(texels[i..i + 4], rgba8(GREEN), "{name}: ({x}, 2)");
            }
            println!("{name}: the line class's pipeline made by finish_pipeline; its lines drew");
        });
    }

    /// A render state answers before its main pipeline is made: its creation makes no
    /// `VkPipeline` and answers what Metal's state answers, every answer the same after the finish
    /// as before it. Its `finish_pipeline` makes the
    /// triangle class's after the answer, counted as finished, a second call makes nothing, and a
    /// draw then waits for nothing. A state of another content that is never finished draws the
    /// same texels: its first draw makes the pipeline, a first-use wait on an unfinished
    /// pipeline, and a `finish_pipeline` after it makes nothing.
    #[test]
    fn every_device_answers_a_render_state_before_its_main_pipeline_is_made() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        // Another content drawing the same: blending at its default factors keeps the source.
        let mut blended = d.clone();
        if let Some(color) = &mut blended.color_attachments[0] {
            color.blending_enabled = true;
        }
        let want = texels(|_, y| if y < 4 { GREEN } else { BLACK });
        each_device("render_answered_early", |name, _, device| {
            let counters = device.counters();
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).expect("a queue");
            // The texels of the fixture's top half drawn green by `state` into a new target.
            let drawn = |state: &RenderPipelineState| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let draw =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
                draw(encoder.set_render_pipeline_state(state));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                read(&color, 4)
            };
            // The pipelines made, finished, failed to finish and waited for unfinished.
            let moved = |before: &crate::Metrics, after: &crate::Metrics| {
                (
                    after.pipelines_created - before.pipelines_created,
                    after.finished_pipelines - before.finished_pipelines,
                    after.failed_finishes - before.failed_finishes,
                    after.first_use_unfinished_waits - before.first_use_unfinished_waits,
                )
            };
            // Every answer of the state.
            let answers = |state: &RenderPipelineState| {
                (
                    state.precision_notes(),
                    state.texture_accesses(crate::Stage::Vertex),
                    state.texture_accesses(crate::Stage::Fragment),
                    state.imageblock_sample_length().ok(),
                    state
                        .imageblock_memory_length_for_dimensions([8, 4, 3])
                        .ok(),
                    state.support_indirect_command_buffers(),
                )
            };

            let before = counters.metrics();
            let state = unfinished(name, &device, &d);
            let answered = counters.metrics();
            assert_eq!(
                moved(&before, &answered),
                (0, 0, 0, 0),
                "{name}: no pipeline at the answer"
            );
            let early = answers(&state);
            assert_eq!(
                state.imageblock_sample_length().ok(),
                Some(4),
                "{name}: Metal's answer"
            );
            state.finish_pipeline().expect("finished");
            assert_eq!(
                answers(&state),
                early,
                "{name}: every answer is the same before the finish and after it"
            );
            let finished_at = counters.metrics();
            assert_eq!(
                moved(&answered, &finished_at),
                (1, 1, 0, 0),
                "{name}: the triangle class's pipeline, made after the answer"
            );
            assert!(
                finished_at.finished_pipeline_nanos > answered.finished_pipeline_nanos,
                "{name}: the finish's time"
            );
            state.finish_pipeline().expect("finished again");
            assert_eq!(drawn(&state), want, "{name}: the finished state's texels");
            let after = counters.metrics();
            assert_eq!(
                (moved(&finished_at, &after), after.first_use_waits),
                ((0, 0, 0, 0), finished_at.first_use_waits),
                "{name}: a second finish and a draw make nothing and wait for nothing"
            );

            let before = counters.metrics();
            let never = unfinished(name, &device, &blended);
            assert_eq!(drawn(&never), want, "{name}: the unfinished state's texels");
            let drawn_at = counters.metrics();
            assert_eq!(
                moved(&before, &drawn_at),
                (1, 0, 0, 1),
                "{name}: the draw made the unfinished pipeline and waited for it"
            );
            never.finish_pipeline().expect("finished after the draw");
            assert_eq!(
                moved(&drawn_at, &counters.metrics()),
                (0, 0, 0, 0),
                "{name}: a finish after the draw makes nothing"
            );
            println!(
                "{name}: answered with no pipeline made; finished after the answer in {} ns; an \
                 unfinished state's draw made its pipeline in {} ns",
                finished_at.finished_pipeline_nanos - answered.finished_pipeline_nanos,
                drawn_at.first_use_unfinished_wait_nanos - before.first_use_unfinished_wait_nanos,
            );
        });
    }

    /// Lines draw at width 1 alone (`set_line_width`, Apple's `setLineWidth:`): at width 2 a draw
    /// of lines or of a line strip is `DrawKind::LineWidth` and records nothing, a draw of no
    /// vertices records nothing as at any width, and a triangle draws; at 1 again lines draw, and
    /// a later encoder starts at 1 whatever the earlier one set.
    #[test]
    fn every_device_draws_lines_at_width_1_alone() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("line_width", |name, _, device| {
            let state = state(name, &device, &d);
            // Lines across rows 2 and 0 through their centres, Metal's y up, then a triangle over
            // rows 4 to 7.
            let row = |y: f32| 1.0 - (y + 0.5) / 4.0;
            let (two, zero) = (row(2.0), row(0.0));
            let positions = [
                -1.0, two, 1.0, two, -1.0, zero, 1.0, zero, -1.0, 0.0, 3.0, 0.0, -1.0, -4.0,
            ];
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&positions));
            let colors = [GREEN, GREEN, GREEN, GREEN, WHITE, WHITE, WHITE].concat();
            let colors = buffers.of(&device, &floats(&colors));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let refused = |got: Result<(), Error>, case: &str| {
                let want = Error::Unsupported(Gap::Draw {
                    kind: DrawKind::LineWidth,
                });
                assert_eq!(
                    format!("{got:?}"),
                    format!("{:?}", Err::<(), _>(want)),
                    "{name}: {case}"
                );
            };
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            encoder.set_line_width(2.0);
            refused(
                encoder.draw_primitives(PrimitiveType::Line, 0, 2, 1, 0),
                "lines at width 2",
            );
            refused(
                encoder.draw_primitives(PrimitiveType::LineStrip, 0, 2, 1, 0),
                "a line strip at width 2",
            );
            draw(encoder.draw_primitives(PrimitiveType::Line, 0, 0, 1, 0));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 4, 3, 1, 0));
            encoder.set_line_width(1.0);
            draw(encoder.draw_primitives(PrimitiveType::Line, 0, 2, 1, 0));
            encoder.set_line_width(0.5);
            encoder.end_encoding();
            let mut load = pass(&color, None);
            load.color_attachments[0].load_action = crate::LoadAction::Load;
            let mut encoder = (command_buffer.render_command_encoder(&load))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.draw_primitives(PrimitiveType::Line, 2, 2, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let texels = read(&color, 4);
            let at = |x: u32, y: u32| {
                let i = ((y * SIDE + x) * 4) as usize;
                [texels[i], texels[i + 1], texels[i + 2], texels[i + 3]]
            };
            for x in 1..SIDE - 1 {
                for (y, want) in [(0, GREEN), (1, BLACK), (2, GREEN), (3, BLACK)] {
                    assert_eq!(at(x, y), rgba8(want), "{name}: ({x}, {y})");
                }
            }
            for y in 4..SIDE {
                for x in 0..SIDE {
                    assert_eq!(at(x, y), rgba8(WHITE), "{name}: ({x}, {y})");
                }
            }
            println!("{name}: lines at width 1, refused at 2 where a triangle draws");
        });
    }

    /// The clip-space position (Metal's y up) of pixel `(x, y)`'s centre in a target `SIDE` a
    /// side.
    fn centre(x: u32, y: u32) -> [f32; 2] {
        let half = SIDE as f32 / 2.0;
        [(x as f32 + 0.5) / half - 1.0, 1.0 - (y as f32 + 0.5) / half]
    }

    /// Points of `[[point_size]]` 4 (`rt6_point`, one at the target's centre) cover the 4 by 4
    /// pixels whose centres their square holds; the first draw of points makes the content's
    /// point pipeline, a first-use wait, and a second makes nothing. A state whose descriptor
    /// names the point class makes its point pipeline at its finish_pipeline, and draws a point
    /// of a function without `[[point_size]]` (`colored_vertex`) 1 pixel wide, its first draw
    /// making and waiting for nothing. Under no class such points rasterize nothing, as
    /// Metal's, and a triangle drawn after them in the encoder draws through its scissor again.
    #[test]
    fn every_device_draws_points_at_their_size_and_a_point_class_s_at_1() {
        use metal2vulkan::metal::PrimitiveTopologyClass;

        let (Some(library), Some(engine)) = (
            examples(),
            library(&engine_dir().join("rt6_render_state.ll")),
        ) else {
            return;
        };
        let function = |library: &Library, name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut sized = RenderPipelineDescriptor::new(function(&engine, "rt6_point"));
        sized.fragment = Some(function(&engine, "rt6_white"));
        sized.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut classed = plain.clone();
        classed.input_primitive_topology = PrimitiveTopologyClass::Point;
        let marks = [(1, 1), (6, 2), (3, 6)];
        each_device("draw_points", |name, _, device| {
            let counters = device.counters();
            let sized = state(name, &device, &sized);
            let plain = state(name, &device, &plain);
            let made = counters.metrics();
            let classed = state(name, &device, &classed);
            let created = counters.metrics();
            assert_eq!(
                created.pipelines_created - made.pipelines_created,
                2,
                "{name}: the point class's state: the triangle and the point pipelines"
            );
            let mut buffers = Buffers::new(&device);
            // The three marks as points, then a triangle over rows 4 to 7.
            let mut positions: Vec<f32> = marks.iter().flat_map(|&(x, y)| centre(x, y)).collect();
            positions.extend([-1.0, 0.0, 3.0, 0.0, -1.0, -4.0]);
            let positions = buffers.of(&device, &floats(&positions));
            let colors = [GREEN, GREEN, GREEN, WHITE, WHITE, WHITE].concat();
            let colors = buffers.of(&device, &floats(&colors));
            let depth = floats(&[0.0, 0.0]);
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // Each case's target, read after its command buffer completes.
            let pixels = |case: &str, encode: &dyn Fn(&mut crate::RenderCommandEncoder)| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                encode(&mut encoder);
                encoder.end_encoding();
                run(name, &command_buffer);
                let texels = read(&color, 4);
                move |x: u32, y: u32| {
                    let i = ((y * SIDE + x) * 4) as usize;
                    [texels[i], texels[i + 1], texels[i + 2], texels[i + 3]]
                }
            };
            for round in 0..2 {
                let before = counters.metrics();
                let at = pixels("sized", &|encoder: &mut crate::RenderCommandEncoder| {
                    draw(encoder.set_render_pipeline_state(&sized));
                    draw(encoder.set_vertex_bytes(&depth, 0));
                    draw(encoder.draw_primitives(PrimitiveType::Point, 0, 1, 1, 0));
                });
                let after = counters.metrics();
                let made = u64::from(round == 0);
                assert_eq!(
                    (
                        after.pipelines_created - before.pipelines_created,
                        after.first_use_point_waits - before.first_use_point_waits,
                    ),
                    (made, made),
                    "{name}: round {round}: pipelines made, first-use point waits"
                );
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        let inside = (2..6).contains(&x) && (2..6).contains(&y);
                        let want = if inside { WHITE } else { BLACK };
                        assert_eq!(at(x, y), rgba8(want), "{name}: size 4: ({x}, {y})");
                    }
                }
            }
            let before = counters.metrics();
            let at = pixels(
                "point class",
                &|encoder: &mut crate::RenderCommandEncoder| {
                    draw(encoder.set_render_pipeline_state(&classed));
                    draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    draw(encoder.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0));
                },
            );
            let after = counters.metrics();
            assert_eq!(
                (
                    after.pipelines_created - before.pipelines_created,
                    after.first_use_waits - before.first_use_waits,
                ),
                (0, 0),
                "{name}: the point class's first draw of points: pipelines made, first-use waits"
            );
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let want = if marks.contains(&(x, y)) {
                        GREEN
                    } else {
                        BLACK
                    };
                    assert_eq!(at(x, y), rgba8(want), "{name}: size 1: ({x}, {y})");
                }
            }
            let at = pixels("no class", &|encoder: &mut crate::RenderCommandEncoder| {
                draw(encoder.set_render_pipeline_state(&plain));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            });
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let want = if y >= 4 { WHITE } else { BLACK };
                    assert_eq!(at(x, y), rgba8(want), "{name}: no class: ({x}, {y})");
                }
            }
            println!("{name}: points at size 4, at 1 under the point class, none under no class");
        });
    }

    /// Points whose `[[point_size]]` is not greater than 0, a zero, a negative and a NaN
    /// (`sized_vertex`), draw 1 pixel wide, the size the module writes for each, and their
    /// command buffer completes: Vulkan's `PointSize` takes a size greater than zero alone.
    #[test]
    fn every_device_draws_a_point_of_no_positive_size_1_pixel_wide() {
        let Some(library) = examples() else {
            return;
        };
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.vertex = StageSource::Function(FunctionDescriptor::new(
            library.function("sized_vertex").expect("the function"),
        ));
        let marks = [(1, 1), (6, 2), (3, 6)];
        let sizes = [0.0, -1.0, f32::NAN];
        each_device("draw_point_sizes", |name, _, device| {
            let sized = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let positions: Vec<f32> = marks.iter().flat_map(|&(x, y)| centre(x, y)).collect();
            let positions = buffers.of(&device, &floats(&positions));
            let colors = buffers.of(&device, &floats(&GREEN.repeat(3)));
            let sizes = buffers.of(&device, &floats(&sizes));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&sized));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_vertex_buffer(Some(&sizes), 0, 2));
            draw(encoder.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let texels = read(&color, 4);
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let i = ((y * SIDE + x) * 4) as usize;
                    let want = if marks.contains(&(x, y)) {
                        GREEN
                    } else {
                        BLACK
                    };
                    assert_eq!(
                        texels[i..i + 4],
                        rgba8(want),
                        "{name}: sizes 0, -1 and NaN: ({x}, {y})"
                    );
                }
            }
            println!("{name}: points of size 0, -1 and NaN drew 1 pixel wide");
        });
    }

    /// A state of a vertex function that writes `[[point_size]]` (`rt6_point`) is refused under
    /// the line and the triangle class (`Refusal::PointSizeTopology`), as Metal's creation is, and
    /// made under the unspecified and the point class.
    #[test]
    fn every_device_refuses_a_point_size_function_under_the_line_and_triangle_class() {
        use metal2vulkan::metal::PrimitiveTopologyClass as Class;

        let Some(engine) = library(&engine_dir().join("rt6_render_state.ll")) else {
            return;
        };
        let function = |name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                engine.function(name).expect("the function"),
            ))
        };
        let mut sized = RenderPipelineDescriptor::new(function("rt6_point"));
        sized.fragment = Some(function("rt6_white"));
        sized.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device("draw_point_size_class", |name, _, device| {
            for class in [
                Class::Unspecified,
                Class::Point,
                Class::Line,
                Class::Triangle,
            ] {
                let mut d = sized.clone();
                d.input_primitive_topology = class;
                let made =
                    device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers);
                match (class, made) {
                    (Class::Line | Class::Triangle, Err(Error::Refused(refusal))) => assert_eq!(
                        refusal,
                        Refusal::PointSizeTopology { class },
                        "{name}: {class:?}"
                    ),
                    (Class::Line | Class::Triangle, Err(error)) => {
                        panic!("{name}: {class:?}: {error}")
                    }
                    (Class::Line | Class::Triangle, Ok(_)) => panic!("{name}: {class:?}: made"),
                    (_, made) => {
                        made.unwrap_or_else(|error| panic!("{name}: {class:?}: {error}"));
                    }
                }
            }
            println!("{name}: a point-size function's state refused under Line and Triangle");
        });
    }

    /// Lists share restart disabled, strips share restart enabled, including across binds.
    #[cfg(feature = "experimental-gpu-tests")]
    #[test]
    fn every_device_records_only_changed_primitive_restart() {
        use crate::PrimitiveType::{Line, LineStrip, Triangle, TriangleStrip};
        use metal2vulkan::metal::BlendFactor;

        let library = examples().expect("the runtime examples fixture");
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut tinted = plain.clone();
        let attachment = tinted.color_attachments[0].as_mut().expect("color zero");
        attachment.blending_enabled = true;
        attachment.source_rgb_blend_factor = BlendFactor::BlendColor;
        each_device("primitive_restart", |name, _, device| {
            let plain = state(name, &device, &plain);
            let tinted = state(name, &device, &tinted);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            // Neither side of the restart contains a complete triangle.
            let indices = buffers.of(&device, &[6, 0, 7, 0, 255, 255, 8, 0]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(2).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut pass = pass(&color, None);
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let kinds = [
                Triangle,
                Line,
                Triangle,
                TriangleStrip,
                LineStrip,
                TriangleStrip,
                TriangleStrip,
                Triangle,
            ];
            for y in [0u32, SIDE / 2] {
                let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                encoder.set_blend_color(0.0, 1.0, 0.0, 1.0);
                let mut paired_commands = 0usize;
                for (x, kind) in kinds.iter().copied().enumerate() {
                    draw(
                        encoder.set_render_pipeline_state(if (x % 2 == 0) == (y == 0) {
                            &tinted
                        } else {
                            &plain
                        }),
                    );
                    encoder.set_scissor_rect(ScissorRect {
                        x: x as u64,
                        y: u64::from(y),
                        width: 1,
                        height: u64::from(SIDE / 2),
                    });
                    if x == 5 {
                        let indexed = IndexBuffer {
                            buffer: &indices,
                            offset: 0,
                            index_type: IndexType::UInt16,
                        };
                        draw(encoder.draw_indexed_primitives(kind, 4, indexed, 1, 0, 0));
                    } else if matches!(kind, Line | LineStrip) {
                        // Vertices 5 and 6 form a line outside this column.
                        draw(encoder.draw_primitives(kind, 5, 2, 1, 0));
                    } else {
                        draw(encoder.draw_primitives(kind, 6, 3, 1, 0));
                    }
                    if x == 0 || kinds[x - 1] != kind {
                        paired_commands += 2;
                    }
                    // The second encoder inherits triangle list with restart disabled.
                    let inherited = usize::from(y != 0);
                    let enables = [1usize, 1, 1, 2, 2, 2, 2, 3][x];
                    assert_eq!(
                        encoder.assembly_commands,
                        [paired_commands / 2 - inherited, enables - inherited],
                        "{name}: ({x}, {y})"
                    );
                }
                assert_eq!(
                    (
                        paired_commands,
                        encoder.assembly_commands.iter().sum::<usize>()
                    ),
                    (14, if y == 0 { 10 } else { 8 })
                );
                encoder.end_encoding();
                pass.color_attachments[0].load_action = crate::LoadAction::Load;
            }
            run(name, &cb);
            let want = texels(|x, y| match x {
                0 | 2 | 6 if y < SIDE / 2 => GREEN,
                3 | 7 if y >= SIDE / 2 => GREEN,
                0 | 2 | 3 | 6 | 7 => WHITE,
                _ => BLACK,
            });
            assert_eq!(read(&color, 4), want, "{name}: RGBA bytes");
        });
    }

    /// Alternate plain and green-tinted pipelines while repeating both facing setters.
    #[test]
    fn every_device_records_only_changed_triangle_facing() {
        use metal2vulkan::metal::{BlendFactor, Winding};

        let library = examples().expect("the runtime examples fixture");
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut tinted = plain.clone();
        let attachment = tinted.color_attachments[0].as_mut().expect("color zero");
        attachment.blending_enabled = true;
        attachment.source_rgb_blend_factor = BlendFactor::BlendColor;
        each_device("triangle_facing", |name, _, device| {
            let plain = state(name, &device, &plain);
            let tinted = state(name, &device, &tinted);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(2).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut pass = pass(&color, None);
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            for y in [0, SIDE / 2] {
                let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                encoder.set_blend_color(0.0, 1.0, 0.0, 1.0);
                for x in 0..SIDE {
                    let pipeline = if x % 2 == 0 { &tinted } else { &plain };
                    draw(encoder.set_render_pipeline_state(pipeline));
                    encoder.set_cull_mode(match x {
                        0 => CullMode::None,
                        1..=4 => CullMode::Front,
                        _ => CullMode::Back,
                    });
                    encoder.set_front_facing_winding(if (3..=6).contains(&x) {
                        Winding::CounterClockwise
                    } else {
                        Winding::Clockwise
                    });
                    encoder.set_scissor_rect(ScissorRect {
                        x: u64::from(x),
                        y: u64::from(y),
                        width: 1,
                        height: u64::from(SIDE / 2),
                    });
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                    let culls = [1, 2, 2, 2, 2, 3, 3, 3][x as usize];
                    // Both rows start and finish clockwise in the same segment.
                    let faces = [1, 1, 1, 2, 2, 2, 2, 3][x as usize] - usize::from(y != 0);
                    assert_eq!(encoder.facing_commands, [culls, faces], "{name}: ({x}, {y})");
                }
                encoder.end_encoding();
                pass.color_attachments[0].load_action = crate::LoadAction::Load;
            }
            run(name, &cb);
            let want = texels(|x, _| match x {
                3 | 4 | 7 => BLACK,
                0 | 2 | 6 => GREEN,
                _ => WHITE,
            });
            assert_eq!(read(&color, 4), want, "{name}: RGBA bytes");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_reuses_triangle_facing_across_render_passes() {
        use metal2vulkan::metal::Winding;

        let library = examples().expect("the runtime examples fixture");
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("facing_across_render_passes", |name, _, device| {
            let pipeline = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(2).expect("a queue");
            let render = |fresh: bool| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let mut pass = pass(&color, None);
                let cb = queue.command_buffer().expect("a command buffer");
                let event = device.new_event().expect("an event");
                let mut total = [0; 2];
                for x in 0..SIDE {
                    // Column four repeats both values across a mandatory segment boundary.
                    if x > 0 && (fresh || x == 4) {
                        cb.encode_signal_event(&event, u64::from(x)).unwrap();
                    }
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    encoder.set_render_pipeline_state(&pipeline).unwrap();
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    encoder.set_cull_mode(match x {
                        0..=4 => CullMode::Back,
                        5 | 6 => CullMode::Front,
                        _ => CullMode::None,
                    });
                    encoder.set_front_facing_winding(if (2..=5).contains(&x) {
                        Winding::CounterClockwise
                    } else {
                        Winding::Clockwise
                    });
                    encoder.set_scissor_rect(ScissorRect {
                        x: u64::from(x),
                        y: 0,
                        width: 1,
                        height: u64::from(SIDE),
                    });
                    encoder
                        .draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0)
                        .unwrap();
                    let counts = encoder.facing_commands;
                    assert_eq!(
                        counts,
                        [
                            usize::from(fresh || matches!(x, 0 | 4 | 5 | 7)),
                            usize::from(fresh || matches!(x, 0 | 2 | 4 | 6)),
                        ],
                        "{name}: column {x}, fresh={fresh}"
                    );
                    total[0] += counts[0];
                    total[1] += counts[1];
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (total, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), ([8, 8], [4, 4]), "{name}: facing commands");
            assert_eq!(pixels, reference, "{name}: RGBA against fresh segments");
            let expected = texels(|x, _| if matches!(x, 0 | 1 | 5) { BLACK } else { WHITE });
            assert_eq!(pixels, expected, "{name}: RGBA bytes");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_reuses_input_assembly_across_render_passes() {
        use crate::PrimitiveType::{Line, LineStrip, Triangle, TriangleStrip};

        let library = examples().expect("the runtime examples fixture");
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("assembly_across_render_passes", |name, _, device| {
            let pipeline = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let indices = buffers.of(&device, &[6, 0, 7, 0, 255, 255, 8, 0]);
            let queue = device.new_command_queue(2).expect("a queue");
            let render = |fresh: bool| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let mut pass = pass(&color, None);
                let cb = queue.command_buffer().expect("a command buffer");
                let event = device.new_event().expect("an event");
                let mut total = [0; 2];
                for x in 0..SIDE {
                    // Column four repeats both values across a mandatory segment boundary.
                    if x > 0 && (fresh || x == 4) {
                        cb.encode_signal_event(&event, u64::from(x)).unwrap();
                    }
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    encoder.set_render_pipeline_state(&pipeline).unwrap();
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    encoder.set_scissor_rect(ScissorRect {
                        x: u64::from(x),
                        y: 0,
                        width: 1,
                        height: u64::from(SIDE),
                    });
                    let kind = match x {
                        0 | 1 | 7 => Triangle,
                        2 => Line,
                        3..=5 => TriangleStrip,
                        _ => LineStrip,
                    };
                    if x == 5 {
                        // The restart splits the strip before either side forms a triangle.
                        let indexed = IndexBuffer {
                            buffer: &indices,
                            offset: 0,
                            index_type: IndexType::UInt16,
                        };
                        encoder
                            .draw_indexed_primitives(kind, 4, indexed, 1, 0, 0)
                            .unwrap();
                    } else if matches!(kind, Line | LineStrip) {
                        encoder.draw_primitives(kind, 5, 2, 1, 0).unwrap();
                    } else {
                        encoder.draw_primitives(kind, 6, 3, 1, 0).unwrap();
                    }
                    let counts = encoder.assembly_commands;
                    assert_eq!(
                        counts,
                        [
                            usize::from(fresh || matches!(x, 0 | 2 | 3 | 4 | 6 | 7)),
                            usize::from(fresh || matches!(x, 0 | 3 | 4 | 7)),
                        ],
                        "{name}: column {x}, fresh={fresh}"
                    );
                    total[0] += counts[0];
                    total[1] += counts[1];
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (total, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), ([8, 8], [6, 4]), "{name}: assembly commands");
            assert_eq!(pixels, reference, "{name}: RGBA against fresh segments");
            let expected = texels(|x, _| if matches!(x, 2 | 5 | 6) { BLACK } else { WHITE });
            assert_eq!(pixels, expected, "{name}: RGBA bytes");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_reuses_depth_bias_across_render_passes() {
        let library = examples().expect("the runtime examples fixture");
        let mut desc = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        desc.depth_format = Some(PixelFormat::Depth32Float);
        each_device("depth_bias_across_render_passes", |name, _, device| {
            let pipeline = state(name, &device, &desc);
            let mut tests = DepthStencilDescriptor::default();
            tests.depth_compare_function = CompareFunction::Less;
            let tests = device.new_depth_stencil_state(&tests);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(2).expect("a queue");
            let render = |fresh: bool| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let mut pass = pass(&color, None);
                pass.depth_attachment.texture = Some(target(
                    &device,
                    PixelFormat::Depth32Float,
                    TextureUsage::RENDER_TARGET,
                ));
                pass.depth_attachment.load_action = crate::LoadAction::Clear;
                pass.depth_attachment.clear_depth = 0.28125;
                let cb = queue.command_buffer().expect("a command buffer");
                let event = device.new_event().expect("an event");
                let mut total = [0; 2];
                for x in 0..SIDE {
                    if x > 0 && (fresh || x == 4) {
                        cb.encode_signal_event(&event, u64::from(x)).unwrap();
                    }
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    encoder.set_render_pipeline_state(&pipeline).unwrap();
                    encoder.set_depth_stencil_state(Some(&tests)).unwrap();
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    encoder
                        .set_viewport(Viewport {
                            origin_x: 0.0,
                            origin_y: 0.0,
                            width: f64::from(SIDE),
                            height: f64::from(SIDE),
                            znear: 0.25,
                            zfar: 1.0,
                        })
                        .unwrap();
                    encoder.set_scissor_rect(ScissorRect {
                        x: u64::from(x),
                        y: 0,
                        width: 1,
                        height: u64::from(SIDE),
                    });
                    match x {
                        2 | 6 => {} // New encoders default to disabled.
                        0 | 1 => encoder.set_depth_bias(8_388_608.0, 0.0, 0.0625),
                        _ => encoder.set_depth_bias(8_388_608.0, 0.0, 0.015625),
                    }
                    encoder
                        .draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0)
                        .unwrap();
                    let counts = encoder.bias_commands;
                    assert_eq!(
                        counts,
                        [
                            usize::from(if fresh {
                                !matches!(x, 2 | 6)
                            } else {
                                matches!(x, 0 | 3 | 4)
                            }),
                            usize::from(fresh || matches!(x, 0 | 2 | 3 | 4 | 6 | 7)),
                        ],
                        "{name}: column {x}, fresh={fresh}"
                    );
                    total[0] += counts[0];
                    total[1] += counts[1];
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (total, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), ([6, 8], [3, 6]), "{name}: bias commands");
            assert_eq!(pixels, reference, "{name}: RGBA against fresh segments");
            assert_eq!(
                pixels,
                texels(|x, _| if x < 2 { BLACK } else { WHITE }),
                "{name}: RGBA bytes"
            );
        });
    }

    /// Bias moves white triangles across the depth threshold in selected columns.
    #[test]
    fn every_device_records_depth_bias_only_when_needed() {
        use metal2vulkan::metal::BlendFactor;

        let library = examples().expect("the runtime examples fixture");
        let mut plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        plain.depth_format = Some(PixelFormat::Depth32Float);
        let mut tinted = plain.clone();
        let attachment = tinted.color_attachments[0].as_mut().expect("color zero");
        attachment.blending_enabled = true;
        attachment.source_rgb_blend_factor = BlendFactor::BlendColor;
        each_device("depth_bias_commands", |name, _, device| {
            let plain = state(name, &device, &plain);
            let tinted = state(name, &device, &tinted);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let depth = target(
                &device,
                PixelFormat::Depth32Float,
                TextureUsage::RENDER_TARGET,
            );
            let mut tests = DepthStencilDescriptor::default();
            tests.depth_compare_function = CompareFunction::Less;
            let tests = device.new_depth_stencil_state(&tests);
            let queue = device.new_command_queue(2).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut pass = pass(&color, None);
            pass.depth_attachment.texture = Some(depth);
            pass.depth_attachment.clear_depth = 0.28125;
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            for y in [0, SIDE / 2] {
                let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                draw(encoder.set_depth_stencil_state(Some(&tests)));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                encoder.set_blend_color(0.0, 1.0, 0.0, 1.0);
                draw(encoder.set_viewport(Viewport {
                    origin_x: 0.0,
                    origin_y: 0.0,
                    width: f64::from(SIDE),
                    height: f64::from(SIDE),
                    znear: 0.25,
                    zfar: 1.0,
                }));
                for x in 0..SIDE {
                    let pipeline = if x % 2 == 0 { &tinted } else { &plain };
                    draw(encoder.set_render_pipeline_state(pipeline));
                    match x {
                        1 | 3 => encoder.set_depth_bias(8_388_608.0, 0.0, 0.0625),
                        2 | 7 => encoder.set_depth_bias(8_388_608.0, 0.0, 0.015625),
                        5 => encoder.set_depth_bias(0.0, 0.0, 0.0),
                        6 => encoder.set_depth_bias(0.0, 0.0, 0.0625),
                        _ => {}
                    }
                    encoder.set_scissor_rect(ScissorRect {
                        x: u64::from(x),
                        y: u64::from(y),
                        width: 1,
                        height: u64::from(SIDE / 2),
                    });
                    if x == 3 {
                        // Vertices 5 and 6 lie on the left edge, outside this column.
                        draw(encoder.draw_primitives(PrimitiveType::Line, 5, 2, 1, 0));
                    } else {
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                    }
                    let factors = [0, 1, 2, 2, 3, 3, 3, 4][x as usize];
                    let enables = [1, 2, 2, 3, 4, 5, 5, 6][x as usize];
                    assert_eq!(encoder.bias_commands, [factors, enables], "{name}: ({x}, {y})");
                }
                encoder.end_encoding();
                pass.color_attachments[0].load_action = crate::LoadAction::Load;
            }
            run(name, &cb);
            let want = texels(|x, _| match x {
                0 | 2 | 6 => GREEN,
                5 | 7 => WHITE,
                _ => BLACK,
            });
            assert_eq!(read(&color, 4), want, "{name}: RGBA bytes");
        });
    }

    /// White triangles expose the selected constant RGB exactly. Opaque triangles between
    /// them exercise setters while constants are static and the return to dynamic state.
    #[test]
    fn every_device_records_blend_constants_only_for_pipelines_that_use_them() {
        use metal2vulkan::metal::BlendFactor;

        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut blended = plain.clone();
        let attachment = blended.color_attachments[0].as_mut().expect("color zero");
        attachment.blending_enabled = true;
        attachment.source_rgb_blend_factor = BlendFactor::BlendColor;
        each_device("blend_constants", |name, _, device| {
            let plain = state(name, &device, &plain);
            let blended = state(name, &device, &blended);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut pass = pass(&color, None);
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            for y in [0, SIDE / 2] {
                let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                for (x, count) in [1, 1, 1, 1, 2, 2, 3, 4].into_iter().enumerate() {
                    let pipeline = match x {
                        1..=3 | 5 => &plain,
                        _ => &blended,
                    };
                    draw(encoder.set_render_pipeline_state(pipeline));
                    match x {
                        1 | 7 => encoder.set_blend_color(0.0, 1.0, 0.0, 1.0),
                        2 => encoder.set_blend_color(1.0, 0.0, 0.0, 1.0),
                        3 => encoder.set_blend_color(0.0, 0.0, 1.0, 1.0),
                        _ => {}
                    }
                    encoder.set_scissor_rect(ScissorRect {
                        x: x as u64,
                        y: u64::from(y),
                        width: 1,
                        height: u64::from(SIDE / 2),
                    });
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                    assert_eq!(encoder.blend_commands, count, "{name}: ({x}, {y})");
                }
                encoder.end_encoding();
                pass.color_attachments[0].load_action = crate::LoadAction::Load;
            }
            run(name, &cb);
            let want = texels(|x, _| match x {
                0 => BLACK,
                4 | 6 => BLUE,
                7 => GREEN,
                _ => WHITE,
            });
            assert_eq!(read(&color, 4), want, "{name}: RGBA bytes");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_reuses_blend_constants_across_render_passes() {
        use metal2vulkan::metal::BlendFactor;

        let library = examples().expect("the runtime examples fixture");
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut tinted = plain.clone();
        let attachment = tinted.color_attachments[0].as_mut().expect("color zero");
        attachment.blending_enabled = true;
        attachment.source_rgb_blend_factor = BlendFactor::BlendColor;
        each_device("blend_constants_across_render_passes", |name, _, device| {
            let plain = state(name, &device, &plain);
            let tinted = state(name, &device, &tinted);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(2).expect("a queue");
            let render = |fresh: bool| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let mut pass = pass(&color, None);
                let cb = queue.command_buffer().expect("a command buffer");
                let event = device.new_event().expect("an event");
                let mut total = 0;
                for x in 0..SIDE {
                    if x > 0 && (fresh || x == 4) {
                        cb.encode_signal_event(&event, u64::from(x)).unwrap();
                    }
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    let pipeline = if x == 2 { &plain } else { &tinted };
                    encoder.set_render_pipeline_state(pipeline).unwrap();
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    match x {
                        0..=4 => encoder.set_blend_color(0.0, 1.0, 0.0, 1.0),
                        5 => encoder.set_blend_color(0.0, 0.0, 1.0, 1.0),
                        _ => {} // Each encoder starts with Metal's zero blend color.
                    }
                    encoder.set_scissor_rect(ScissorRect {
                        x: u64::from(x),
                        y: 0,
                        width: 1,
                        height: u64::from(SIDE),
                    });
                    encoder
                        .draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0)
                        .unwrap();
                    let expected = if fresh {
                        x != 2
                    } else {
                        matches!(x, 0 | 3..=6)
                    };
                    assert_eq!(
                        encoder.blend_commands,
                        usize::from(expected),
                        "{name}: column {x}, fresh={fresh}"
                    );
                    total += encoder.blend_commands;
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (total, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), (7, 5), "{name}: blend commands");
            assert_eq!(pixels, reference, "{name}: RGBA against fresh segments");
            let expected = texels(|x, _| match x {
                2 => WHITE,
                5 => BLUE,
                6 | 7 => BLACK,
                _ => GREEN,
            });
            assert_eq!(pixels, expected, "{name}: RGBA bytes");
        });
    }

    /// Repeated setters on white triangles, with a static bind between dynamic draws.
    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_elides_repeated_blend_color() {
        use metal2vulkan::metal::BlendFactor;

        let library = examples().expect("the runtime examples fixture");
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut tinted = plain.clone();
        let attachment = tinted.color_attachments[0].as_mut().expect("color zero");
        attachment.blending_enabled = true;
        attachment.source_rgb_blend_factor = BlendFactor::BlendColor;
        each_device("repeated_blend_color", |name, _, device| {
            let plain = state(name, &device, &plain);
            let tinted = state(name, &device, &tinted);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(2).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let render = |force_dirty: bool| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let cb = queue.command_buffer().expect("a command buffer");
                let mut pass = pass(&color, None);
                let mut commands = 0usize;
                for y in [0u32, SIDE / 2] {
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    for x in 0u32..SIDE {
                        let pipeline = if x == 2 { &plain } else { &tinted };
                        draw(encoder.set_render_pipeline_state(pipeline));
                        if force_dirty {
                            encoder.forget_recorded_blend_constants();
                            // Restore the old setter's unconditional dirty bit with an
                            // intervening value that no draw consumes.
                            encoder.set_blend_color(1.0, 0.0, 0.0, 1.0);
                        }
                        let red = if x >= 4 { -0.0f32 } else { 0.0f32 };
                        let (green, blue) = if (x < 5) == (y == 0) {
                            (1.0f32, 0.0f32)
                        } else {
                            (0.0f32, 1.0f32)
                        };
                        encoder.set_blend_color(red, green, blue, 1.0);
                        encoder.set_scissor_rect(ScissorRect {
                            x: u64::from(x),
                            y: u64::from(y),
                            width: 1,
                            height: u64::from(SIDE / 2),
                        });
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                        let counts = if force_dirty {
                            [1usize, 2, 2, 3, 4, 5, 6, 7]
                        } else {
                            [1usize, 1, 1, 2, 3, 4, 4, 4]
                        };
                        assert_eq!(
                            encoder.blend_commands, counts[x as usize],
                            "{name}: ({x}, {y})"
                        );
                    }
                    commands += encoder.blend_commands;
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (commands, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), (14usize, 8usize), "{name}: blend commands");
            assert_eq!(
                pixels, reference,
                "{name}: RGBA bytes against forced emission"
            );
            let want = texels(|x, y| match x {
                2 => WHITE,
                _ if (x < 5) == (y < SIDE / 2) => GREEN,
                _ => BLUE,
            });
            assert_eq!(pixels, want, "{name}: RGBA bytes");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_elides_bit_identical_vulkan_viewports() {
        use metal2vulkan::metal::BlendFactor;

        let library = examples().expect("the runtime examples fixture");
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut tinted = plain.clone();
        let attachment = tinted.color_attachments[0].as_mut().expect("color zero");
        attachment.blending_enabled = true;
        attachment.source_rgb_blend_factor = BlendFactor::BlendColor;
        each_device("bit_identical_vulkan_viewports", |name, _, device| {
            let plain = state(name, &device, &plain);
            let tinted = state(name, &device, &tinted);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(2).expect("a queue");
            let render = |reference: bool| {
                let color = target(&device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let cb = queue.command_buffer().expect("a command buffer");
                let mut pass = pass(&color, None);
                let mut commands = 0;
                for y in [0, SIDE / 2] {
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    let tint = if y == 0 { GREEN } else { BLUE };
                    encoder.set_blend_color(tint[0], tint[1], tint[2], tint[3]);
                    for (x, expected) in [1, 1, 2, 3, 4, 4, 5, 5].into_iter().enumerate() {
                        let viewport = Viewport {
                            origin_x: if x < 2 { 0.0 } else { -0.0 },
                            origin_y: f64::from(y),
                            width: f64::from(SIDE) + if x == 1 { 1e-9 } else { 0.0 },
                            height: match x {
                                6 => 0.0,
                                7 => 1.0,
                                _ => f64::from(SIDE / 2),
                            },
                            znear: 0.0,
                            zfar: 1.0,
                        };
                        if x == 5 {
                            // Change and restore the viewport before any draw observes it.
                            encoder.set_viewport(Viewport { width: 2.0, ..viewport }).unwrap();
                        }
                        if x == 3 {
                            encoder.set_viewports(&[viewport; 2]).unwrap();
                        } else {
                            encoder.set_viewport(viewport).unwrap();
                        }
                        if reference {
                            encoder.forget_recorded_viewport();
                        }
                        let pipeline = if x % 2 == 0 { &plain } else { &tinted };
                        encoder.set_render_pipeline_state(pipeline).unwrap();
                        encoder.set_scissor_rect(ScissorRect {
                            x: x as u64,
                            y: u64::from(y),
                            width: 1,
                            height: u64::from(SIDE / 2),
                        });
                        encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0).unwrap();
                        assert_eq!(
                            encoder.clip_commands[0],
                            if reference { x + 1 } else { expected },
                            "{name}: column {x}, pass at row {y}"
                        );
                    }
                    commands += encoder.clip_commands[0];
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (commands, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), (16, 10), "{name}: viewport commands");
            assert_eq!(pixels, reference, "{name}: RGBA bytes against forced emission");
            let expected = texels(|x, y| match x {
                6 => BLACK,
                7 if y % (SIDE / 2) != 0 => BLACK,
                _ if x % 2 == 0 => WHITE,
                _ if y < SIDE / 2 => GREEN,
                _ => BLUE,
            });
            assert_eq!(pixels, expected, "{name}: RGBA bytes");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_reuses_viewport_and_scissor_across_render_passes() {
        let library = examples().expect("the runtime examples fixture");
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("clip_across_render_passes", |name, _, device| {
            let pipeline = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(2).expect("a queue");
            let render = |fresh: bool| {
                let color = target(&device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let mut pass = pass(&color, None);
                let cb = queue.command_buffer().expect("a command buffer");
                let event = device.new_event().expect("an event");
                let mut total = [0; 2];
                for (i, y) in [0u64, 0, 2, 2, 2, 4, 6, 6].into_iter().enumerate() {
                    // At pass four both values match the preceding segment.
                    if i > 0 && (fresh || i == 4) {
                        cb.encode_signal_event(&event, i as u64).expect("a signal");
                    }
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    encoder.set_render_pipeline_state(&pipeline).unwrap();
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    if (2..6).contains(&i) {
                        encoder.set_viewport(Viewport {
                            origin_x: 0.0,
                            origin_y: 0.0,
                            width: f64::from(SIDE / 2),
                            height: f64::from(SIDE),
                            znear: 0.0,
                            zfar: 1.0,
                        }).unwrap();
                    }
                    encoder.set_scissor_rect(ScissorRect {
                        x: 0,
                        y,
                        width: u64::from(SIDE),
                        height: 2,
                    });
                    let first = if i % 2 == 0 { 3 } else { 6 };
                    encoder.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0).unwrap();
                    let viewport = fresh || matches!(i, 0 | 2 | 4 | 6);
                    let scissor = viewport || i == 5;
                    assert_eq!(encoder.clip_commands, [usize::from(viewport), usize::from(scissor)],
                        "{name}: pass {i}, fresh={fresh}");
                    total[0] += encoder.clip_commands[0];
                    total[1] += encoder.clip_commands[1];
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (total, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), ([8, 8], [4, 5]), "{name}: clip commands");
            assert_eq!(pixels, reference, "{name}: RGBA against fresh segments");
            let expected = texels(|x, y| match y {
                2..=5 if x >= SIDE / 2 => BLACK,
                2 | 3 => BLUE,
                _ => WHITE,
            });
            assert_eq!(pixels, expected, "{name}: RGBA bytes");
        });
    }

    /// Different Metal rectangles can cover the same pixels through viewport zero.
    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_elides_viewport_clipped_scissors() {
        use metal2vulkan::metal::BlendFactor;

        let library = examples().expect("the runtime examples fixture");
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut tinted = plain.clone();
        let attachment = tinted.color_attachments[0].as_mut().expect("color zero");
        attachment.blending_enabled = true;
        attachment.source_rgb_blend_factor = BlendFactor::BlendColor;
        each_device("viewport_clipped_scissors", |name, _, device| {
            let plain = state(name, &device, &plain);
            let tinted = state(name, &device, &tinted);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(2).expect("a queue");
            let viewport = Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(SIDE / 2),
                height: f64::from(SIDE),
                znear: 0.0,
                zfar: 1.0,
            };
            let render = |reference: bool| {
                let color = target(&device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
                let cb = queue.command_buffer().expect("a command buffer");
                let mut pass = pass(&color, None);
                let mut commands = 0;
                for y in [0, SIDE / 2] {
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    for (i, x) in [0, 0, 2, 2, 2, 2, 3u64].into_iter().enumerate() {
                        // The vertex shader always selects viewport zero. The two-viewport
                        // reference emits every dirty scissor with identical coverage.
                        if reference || i == 3 {
                            encoder.set_viewports(&[viewport; 2]).unwrap();
                        } else {
                            encoder.set_viewport(viewport).unwrap();
                        }
                        let pipeline = if matches!(i, 1 | 3 | 6) { &tinted } else { &plain };
                        encoder.set_render_pipeline_state(pipeline).unwrap();
                        let tint = if (y == 0) == (i != 6) { GREEN } else { BLUE };
                        encoder.set_blend_color(tint[0], tint[1], tint[2], tint[3]);
                        encoder.set_scissor_rect(ScissorRect {
                            x,
                            y: u64::from(y),
                            width: u64::from(SIDE) - (i % 2) as u64 - x,
                            height: u64::from(SIDE / 2),
                        });
                        encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0).unwrap();
                        let expected = if reference { i + 1 } else { [1, 1, 2, 3, 4, 4, 5][i] };
                        assert_eq!(encoder.clip_commands[1], expected, "{name}: draw {i}, y={y}");
                    }
                    commands += encoder.clip_commands[1];
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (commands, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), (14, 10), "{name}: scissor commands");
            assert_eq!(pixels, reference, "{name}: RGBA bytes against forced emission");
            let expected = texels(|x, y| match x {
                0 | 1 if y < SIDE / 2 => GREEN,
                0 | 1 => BLUE,
                2 => WHITE,
                3 if y < SIDE / 2 => BLUE,
                3 => GREEN,
                _ => BLACK,
            });
            assert_eq!(pixels, expected, "{name}: RGBA bytes");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_reuses_depth_and_stencil_tests_across_render_passes() {
        let library = examples().expect("the runtime examples fixture");
        each_device("cross_pass_depth_tests", |name, _, device| {
            let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
            d.depth_format = Some(PixelFormat::Depth32Float);
            let depth_pipeline = state(name, &device, &d);
            d.depth_format = None;
            d.stencil_format = Some(PixelFormat::Stencil8);
            let stencil_pipeline = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(2).expect("a queue");
            let render = |fresh: bool| {
                let attachment = |format| target(&device, format, TextureUsage::RENDER_TARGET);
                let color = attachment(PixelFormat::RGBA8Unorm);
                let depth = attachment(PixelFormat::Depth32Float);
                let stencil = attachment(PixelFormat::Stencil8);
                let cb = queue.command_buffer().expect("a command buffer");
                let event = device.new_event().expect("an event");
                let mut total = [0usize; 4];
                for x in 0..SIDE {
                    if x > 0 && (fresh || x == 5) {
                        cb.encode_signal_event(&event, u64::from(x)).unwrap();
                    }
                    let mut pass = pass(&color, (x >= 4).then_some(&stencil));
                    pass.color_attachments[0].store_action = crate::StoreAction::Store;
                    if x > 0 {
                        pass.color_attachments[0].load_action = crate::LoadAction::Load;
                    }
                    let mut desc = DepthStencilDescriptor::default();
                    let pipeline = if x < 4 {
                        pass.depth_attachment.texture = Some(depth.clone());
                        pass.depth_attachment.load_action = crate::LoadAction::Clear;
                        pass.depth_attachment.clear_depth = 1.0;
                        desc.depth_compare_function = if x == 3 {
                            CompareFunction::Never
                        } else {
                            CompareFunction::Less
                        };
                        desc.depth_write_enabled = x < 2;
                        &depth_pipeline
                    } else {
                        pass.stencil_attachment.load_action = crate::LoadAction::Clear;
                        if x < 6 {
                            for face in [&mut desc.front_face_stencil, &mut desc.back_face_stencil] {
                                face.stencil_compare_function = CompareFunction::Never;
                            }
                        }
                        &stencil_pipeline
                    };
                    let tests = device.new_depth_stencil_state(&desc);
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    encoder.set_render_pipeline_state(pipeline).unwrap();
                    encoder.set_depth_stencil_state(Some(&tests)).unwrap();
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    encoder.set_scissor_rect(ScissorRect {
                        x: u64::from(x),
                        y: 0,
                        width: 1,
                        height: u64::from(SIDE),
                    });
                    // Blue then white at equal depth. A successful Less write blocks white.
                    for first in [3, 6] {
                        encoder
                            .draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0)
                            .unwrap();
                    }
                    let counts = encoder.depth_stencil_test_commands();
                    let expected = match x {
                        _ if fresh => [1; 4],
                        0 | 5 => [1; 4],
                        2 => [0, 1, 0, 0],
                        3 => [0, 0, 1, 0],
                        4 => [1, 0, 1, 1],
                        6 => [0, 0, 0, 1],
                        _ => [0; 4],
                    };
                    assert_eq!(counts, expected, "{name}: column {x}, fresh={fresh}");
                    for (sum, count) in total.iter_mut().zip(counts) {
                        *sum += count;
                    }
                    encoder.end_encoding();
                }
                run(name, &cb);
                (total, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), ([8; 4], [3, 3, 4, 4]), "{name}");
            assert_eq!(pixels, reference, "{name}: RGBA against fresh segments");
            let expected = texels(|x, _| match x {
                0 | 1 => BLUE,
                2 | 6 | 7 => WHITE,
                _ => BLACK,
            });
            assert_eq!(pixels, expected, "{name}: RGBA bytes");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_reuses_stencil_across_render_passes() {
        let library = examples().expect("the runtime examples fixture");
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.stencil_format = Some(PixelFormat::Stencil8);
        each_device("cross_pass_stencil", |name, _, device| {
            let pipeline = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(2).expect("a queue");
            let render = |fresh: bool| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let stencil = target(&device, PixelFormat::Stencil8, TextureUsage::RENDER_TARGET);
                let mut pass = pass(&color, Some(&stencil));
                pass.color_attachments[0].store_action = crate::StoreAction::Store;
                pass.stencil_attachment.load_action = crate::LoadAction::Clear;
                let cb = queue.command_buffer().expect("a command buffer");
                let event = device.new_event().expect("an event");
                let mut total = [0usize; 4];
                for x in 0..SIDE {
                    if x > 0 && (fresh || x == 4) {
                        cb.encode_signal_event(&event, u64::from(x)).unwrap();
                    }
                    let mut desc = DepthStencilDescriptor::default();
                    for face in [&mut desc.front_face_stencil, &mut desc.back_face_stencil] {
                        face.stencil_compare_function = if x < 5 {
                            CompareFunction::Equal
                        } else {
                            CompareFunction::Never
                        };
                        face.read_mask = u32::from(x < 3);
                        face.write_mask = u32::from(x < 5);
                    }
                    let tests = device.new_depth_stencil_state(&desc);
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    encoder.set_render_pipeline_state(&pipeline).unwrap();
                    encoder.set_depth_stencil_state(Some(&tests)).unwrap();
                    encoder.set_stencil_reference_value(u32::from(x >= 2));
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    encoder.set_scissor_rect(ScissorRect {
                        x: u64::from(x),
                        y: 0,
                        width: 1,
                        height: u64::from(SIDE),
                    });
                    encoder
                        .draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0)
                        .unwrap();
                    let [op, compare, write] = encoder.stencil_face_commands();
                    let counts = [op, compare, write, encoder.reference_commands()];
                    let expected = match x {
                        _ if fresh => [1; 4],
                        0 | 4 => [1; 4],
                        2 => [0, 0, 0, 1],
                        3 => [0, 1, 0, 0],
                        5 => [1, 0, 1, 0],
                        _ => [0; 4],
                    };
                    assert_eq!(counts, expected, "{name}: column {x}, fresh={fresh}");
                    for (sum, count) in total.iter_mut().zip(counts) {
                        *sum += count;
                    }
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (total, read(&color, 4))
            };
            let (before, reference) = render(true);
            let (after, pixels) = render(false);
            assert_eq!((before, after), ([8; 4], [3; 4]), "{name}: stencil commands");
            assert_eq!(pixels, reference, "{name}: RGBA against fresh segments");
            let expected = texels(|x, _| match x {
                0 | 1 | 3 | 4 => WHITE,
                _ => BLACK,
            });
            assert_eq!(pixels, expected, "{name}: RGBA bytes");
        });
    }

    /// A color-masked draw writes stencil on front faces only. A white draw then tests
    /// the low bit in even columns and compares with a zero mask in odd columns.
    #[test]
    fn every_device_combines_equal_stencil_faces() {
        use metal2vulkan::metal::{ColorWriteMask, Winding};
        let library = examples().expect("the runtime examples fixture");
        let mut plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        plain.stencil_format = Some(PixelFormat::Stencil8);
        let mut mark = plain.clone();
        mark.color_attachments[0]
            .as_mut()
            .expect("color zero")
            .write_mask = ColorWriteMask::NONE;
        each_device("stencil_face_commands", |name, _, device| {
            let plain = state(name, &device, &plain);
            let mark = state(name, &device, &mark);
            let mut writer = DepthStencilDescriptor::default();
            for face in [
                &mut writer.front_face_stencil,
                &mut writer.back_face_stencil,
            ] {
                face.depth_stencil_pass_operation = StencilOperation::Replace;
                face.read_mask = 255;
                face.write_mask = 255;
            }
            writer.back_face_stencil.write_mask = 0;
            let writer = device.new_depth_stencil_state(&writer);
            let readers = [1, 0].map(|mask| {
                let mut reader = DepthStencilDescriptor::default();
                for face in [
                    &mut reader.front_face_stencil,
                    &mut reader.back_face_stencil,
                ] {
                    face.stencil_compare_function = CompareFunction::Equal;
                    face.read_mask = mask;
                    face.write_mask = 255;
                }
                device.new_depth_stencil_state(&reader)
            });
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let stencil = target(&device, PixelFormat::Stencil8, TextureUsage::RENDER_TARGET);
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut pass = pass(&color, Some(&stencil));
            pass.color_attachments[0].store_action = crate::StoreAction::Store;
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));

            for (y, winding) in [
                (0, Winding::CounterClockwise),
                (SIDE / 2, Winding::Clockwise),
            ] {
                let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                encoder.set_front_facing_winding(winding);
                encoder.set_stencil_reference_value(1);
                for x in 0..SIDE {
                    encoder.set_scissor_rect(ScissorRect {
                        x: u64::from(x),
                        y: u64::from(y),
                        width: 1,
                        height: u64::from(SIDE / 2),
                    });
                    for (step, (pipeline, tests)) in
                        [(&mark, &writer), (&plain, &readers[x as usize % 2])]
                            .into_iter()
                            .enumerate()
                    {
                        draw(encoder.set_render_pipeline_state(pipeline));
                        draw(encoder.set_depth_stencil_state(Some(tests)));
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                        let n = 2 * x as usize + step + 1;
                        assert_eq!(
                            encoder.stencil_face_commands(),
                            [n, n, n + usize::from(y == 0)],
                            "{name}: ({x}, {y}), step {step}"
                        );
                    }
                }
                encoder.end_encoding();
                pass.color_attachments[0].load_action = crate::LoadAction::Load;
            }
            run(name, &cb);
            let want = texels(|x, y| {
                if y < SIDE / 2 || x % 2 == 1 {
                    WHITE
                } else {
                    BLACK
                }
            });
            assert_eq!(read(&color, 4), want, "{name}: RGBA bytes");
        });
    }

    /// Draw both windings in each column. Only the front face can pass in the upper half,
    /// only the back in the lower half. Each compares its reference against cleared stencil.
    #[test]
    fn every_device_records_only_changed_stencil_references() {
        use metal2vulkan::metal::Winding;

        let Some(library) = examples() else {
            return;
        };
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.stencil_format = Some(PixelFormat::Stencil8);
        each_device("stencil_references", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let stencil = target(&device, PixelFormat::Stencil8, TextureUsage::RENDER_TARGET);
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut pass = pass(&color, Some(&stencil));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            for y in [0, SIDE / 2] {
                let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                let mut equal = DepthStencilDescriptor::default();
                let (front, back) = if y == 0 {
                    (CompareFunction::Equal, CompareFunction::Never)
                } else {
                    (CompareFunction::Never, CompareFunction::Equal)
                };
                equal.front_face_stencil.stencil_compare_function = front;
                equal.back_face_stencil.stencil_compare_function = back;
                let equal = device.new_depth_stencil_state(&equal);
                draw(encoder.set_depth_stencil_state(Some(&equal)));
                let columns = [
                    (0, 0, 1),
                    (0, 0, 1),
                    (1, 1, 2),
                    (1, 0, 3),
                    (1, 2, 4),
                    (0, 3, 6),
                    (255, 255, 7),
                    (300, 260, 7),
                ];
                for (x, (front, back, count)) in columns.into_iter().enumerate() {
                    encoder.set_scissor_rect(ScissorRect {
                        x: x as u64,
                        y: u64::from(y),
                        width: 1,
                        height: u64::from(SIDE / 2),
                    });
                    encoder.set_stencil_front_back_reference_value(front, back);
                    if x == 3 {
                        draw(encoder.draw_primitives(PrimitiveType::Point, 0, 1, 1, 0));
                    }
                    for winding in [Winding::Clockwise, Winding::CounterClockwise] {
                        encoder.set_front_facing_winding(winding);
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                    }
                    assert_eq!(encoder.reference_commands(), count, "{name}: ({x}, {y})");
                }
                encoder.end_encoding();
                pass.color_attachments[0].load_action = crate::LoadAction::Load;
            }
            run(name, &cb);
            let want = texels(|x, y| {
                if x < 2 || (x == 5 && y < SIDE / 2) || (x == 3 && y >= SIDE / 2) {
                    BLUE
                } else {
                    BLACK
                }
            });
            assert_eq!(read(&color, 4), want, "{name}: RGBA bytes");
        });
    }

    /// A stencil state that replaces marks the top half; one that tests keeps a later draw there.
    #[test]
    fn every_device_marks_and_tests_the_stencil() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut d = plain.clone();
        d.stencil_format = Some(PixelFormat::Stencil8);
        each_device("draw_stencil", |name, _, device| {
            let stenciled = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let stencil = target(&device, PixelFormat::Stencil8, TextureUsage::RENDER_TARGET);
            let mut replace = DepthStencilDescriptor::default();
            for face in [
                &mut replace.front_face_stencil,
                &mut replace.back_face_stencil,
            ] {
                face.depth_stencil_pass_operation = StencilOperation::Replace;
            }
            let mut equal = DepthStencilDescriptor::default();
            for face in [&mut equal.front_face_stencil, &mut equal.back_face_stencil] {
                face.stencil_compare_function = CompareFunction::Equal;
            }
            let (replace, equal) = (
                device.new_depth_stencil_state(&replace),
                device.new_depth_stencil_state(&equal),
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer
                .render_command_encoder(&pass(&color, Some(&stencil))))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&stenciled));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            // 0x1a5 saturates to 255 as Metal stores it; the test compares what the first draw
            // stored.
            encoder.set_stencil_reference_value(0x1a5);
            draw(encoder.set_depth_stencil_state(Some(&replace)));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            draw(encoder.set_depth_stencil_state(Some(&equal)));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let want = texels(|_, y| match y {
                0..4 => BLUE,
                _ => BLACK,
            });
            assert_eq!(read(&color, 4), want, "{name}: the tested draw");
            if stencil.unit().is_some() {
                let want: Vec<u8> = (0..SIDE * SIDE)
                    .map(|i| if i < SIDE * SIDE / 2 { 255 } else { 0 })
                    .collect();
                assert_eq!(read(&stencil, 1), want, "{name}: the stencil");
            }

            // A stencil test in a pass without a stencil attachment is refused.
            let plain = state(name, &device, &plain);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.set_depth_stencil_state(Some(&equal)));
            assert!(
                matches!(
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                    Err(Error::Refused(Refusal::StencilAttachment))
                ),
                "{name}: a stencil test without a stencil attachment"
            );
            encoder.end_encoding();
            run(name, &command_buffer);
            println!("{name}: the stencil marks and tests");
        });
    }

    /// A pass with a depth attachment (a shader-read `Depth32Float` texture, as a replay stream's)
    /// clears, loads and stores it while its draws, under Metal's default depth-stencil state,
    /// neither test nor write it: a pass is one submission, three barriers (the attachment moves
    /// from its shader-read home and back) and one pass. A pipeline state's depth format is the
    /// pass's: a state without one, or one drawn in a pass without a depth attachment, is the
    /// formats' gap.
    #[test]
    fn every_device_clears_loads_and_stores_a_depth_attachment_its_draws_do_not_test() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut d = plain.clone();
        d.depth_format = Some(PixelFormat::Depth32Float);
        each_device("draw_depth", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("a grant");
            let depth_state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut zd =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::Depth32Float, SIDE, SIDE);
            zd.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            zd.storage_mode = StorageMode::Shared;
            let depth = (device.new_texture(&zd, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let with_depth = |load| {
                let mut d = pass(&color, None);
                let z = &mut d.depth_attachment;
                z.texture = Some(depth.clone());
                z.load_action = load;
                z.store_action = crate::StoreAction::Store;
                z.clear_depth = 0.25;
                d
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let counters = device.counters();
            // Both new single-2D attachments are fully cleared by the first pass (`LoadAction::Clear`),
            // so `WorkState::close` elides the eager `Upload::home` clears and upload barriers, and
            // trailing pass home coalesces into `record::end`: 2 barriers (pass start, segment end).
            for (load, first, color_of, barriers) in [
                (crate::LoadAction::Clear, 3, BLUE, 2),
                (crate::LoadAction::Load, 6, WHITE, 2),
            ] {
                settled(&device);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&with_depth(load)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(&depth_state));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let after = counters.metrics();
                assert_eq!(
                    after.texture_clears - before.texture_clears,
                    0,
                    "{name}: {load:?}: full-extent clear elides eager upload zeroing"
                );
                assert_eq!(
                    (
                        after.submissions - before.submissions,
                        after.barriers - before.barriers,
                        after.passes - before.passes,
                        after.bytes_copied - before.bytes_copied,
                    ),
                    (1, barriers, 1, 0),
                    "{name}: {load:?}: submissions, barriers, passes, bytes copied"
                );
                assert_eq!(read(&color, 4), texels(|_, _| color_of), "{name}: {load:?}");
                if depth.unit().is_some() {
                    let want = floats(&[0.25; (SIDE * SIDE) as usize]);
                    assert_eq!(read(&depth, 4), want, "{name}: {load:?}: the depth kept");
                } else {
                    println!("{name}: the depth's bytes are not copied on this device");
                }
            }

            // The pipeline state's depth format is the pass's.
            let plain = state(name, &device, &plain);
            let gap = |kind| Err::<(), _>(Error::Unsupported(Gap::Draw { kind }));
            let same = |got: Result<(), Error>, want: Result<(), Error>, case: &str| {
                assert_eq!(format!("{got:?}"), format!("{want:?}"), "{name}: {case}");
            };
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer
                .render_command_encoder(&with_depth(crate::LoadAction::Load)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_render_pipeline_state(&plain));
            same(
                encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0),
                gap(DrawKind::AttachmentFormats),
                "a state without the pass's depth format",
            );
            encoder.end_encoding();
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_render_pipeline_state(&depth_state));
            same(
                encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0),
                gap(DrawKind::AttachmentFormats),
                "a depth format in a pass without a depth attachment",
            );
            encoder.end_encoding();
            run(name, &command_buffer);
            println!("{name}: the depth attachment cleared, loaded and stored, untested");
        });
    }

    /// A depth attachment its draws test, write and bias, through dynamic state alone: no
    /// pipeline is made by a change of depth-stencil state or bias, and the pass is one
    /// submission, the barriers of a shader-read depth texture's pass, and one pass. Cleared to
    /// 0.5 with its store action left unknown and set by the encoder: a draw at depth 0.25 under
    /// `Less` with writes, biased by a constant of 2^23 (which Vulkan's unit for a `float` depth of
    /// exponent -2 makes 0.25, or 0.125 where the device counts 24 mantissa bits) clamped to
    /// 0.0625, passes and writes 0.3125 on every device; one at 0.375 with no bias then fails; one
    /// at 0.25 under `Greater`, without writes, passes only by its unclamped bias of 2^23. Setting
    /// the depth clip mode `Clamp` and the triangle fill mode `Lines` (refused without
    /// `fillModeNonSolid`) makes no pipeline when no draw follows; the scissor setter refuses no
    /// rectangle.
    #[test]
    fn every_device_tests_writes_and_biases_a_depth_attachment() {
        let Some(library) = examples() else {
            return;
        };
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.depth_format = Some(PixelFormat::Depth32Float);
        each_device("draw_depth_tests", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("a grant");
            let depth_state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut zd =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::Depth32Float, SIDE, SIDE);
            zd.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            zd.storage_mode = StorageMode::Shared;
            let depth = (device.new_texture(&zd, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let tests = |compare, write| {
                let mut t = DepthStencilDescriptor::default();
                t.depth_compare_function = compare;
                t.depth_write_enabled = write;
                device.new_depth_stencil_state(&t)
            };
            let less = tests(CompareFunction::Less, true);
            let greater = tests(CompareFunction::Greater, false);
            let depth_denormals = Some(crate::PrecisionNote::DepthDenormals);
            assert_eq!(less.precision_note(), depth_denormals, "{name}: Less");
            assert_eq!(greater.precision_note(), depth_denormals, "{name}: Greater");
            let none = device.new_depth_stencil_state(&DepthStencilDescriptor::default());
            assert_eq!(none.precision_note(), None, "{name}: Metal's default");
            // The fixture's depth is 0, so a draw's depth is the range's near end, and a bias
            // keeps it inside the range, where Vulkan defines it.
            let at = |z: f64| Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(SIDE),
                height: f64::from(SIDE),
                znear: z,
                zfar: 1.0,
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let same = |got: Result<(), Error>, want: Result<(), Error>, case: &str| {
                assert_eq!(format!("{got:?}"), format!("{want:?}"), "{name}: {case}");
            };
            let gap = |kind| Err::<(), _>(Error::Unsupported(Gap::Draw { kind }));
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut p = pass(&color, None);
            let z = &mut p.depth_attachment;
            z.texture = Some(depth.clone());
            z.load_action = crate::LoadAction::Clear;
            z.store_action = crate::StoreAction::Unknown;
            z.clear_depth = 0.5;
            let mut encoder = (command_buffer.render_command_encoder(&p))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&depth_state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            // Blue at 0.25, biased by 0.25 or 0.125 clamped to 0.0625, passes `Less` against 0.5
            // and writes 0.3125.
            draw(encoder.set_depth_stencil_state(Some(&less)));
            draw(encoder.set_viewport(at(0.25)));
            encoder.set_depth_bias(8_388_608.0, 0.0, 0.0625);
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            // White at 0.375 with no bias fails `Less` against 0.3125.
            encoder.set_depth_bias(0.0, 0.0, 0.0);
            draw(encoder.set_viewport(at(0.375)));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            // White at 0.25 passes `Greater` against 0.3125 by its bias alone.
            draw(encoder.set_depth_stencil_state(Some(&greater)));
            draw(encoder.set_viewport(at(0.25)));
            encoder.set_depth_bias(8_388_608.0, 0.0, 0.0);
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            // The modes a later draw's pipeline takes: setting them makes none.
            let non_solid = (device.core().translator.profile().enabled().features)
                .contains(&metal2vulkan::device::VkFeature::FillModeNonSolid);
            same(
                encoder.set_triangle_fill_mode(crate::TriangleFillMode::Lines),
                if non_solid {
                    Ok(())
                } else {
                    gap(DrawKind::FillMode)
                },
                "a fill mode of lines",
            );
            draw(encoder.set_triangle_fill_mode(crate::TriangleFillMode::Fill));
            draw(encoder.set_depth_clip_mode(crate::DepthClipMode::Clamp));
            draw(encoder.set_depth_clip_mode(crate::DepthClipMode::Clip));
            draw(encoder.set_viewports(&[at(0.25)]));
            same(
                encoder.set_scissor_rects(&[]),
                gap(DrawKind::Viewports),
                "no scissor rectangle",
            );
            same(
                encoder.set_depth_store_action(crate::StoreAction::MultisampleResolve),
                Err(Error::Refused(Refusal::ResolveTexture)),
                "a resolving store action set later, with no resolve texture",
            );
            draw(encoder.set_depth_store_action(crate::StoreAction::Store));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.submissions - before.submissions,
                    after.passes - before.passes,
                    after.pipelines_created - before.pipelines_created,
                    after.bytes_copied - before.bytes_copied,
                ),
                (1, 1, 0, 0),
                "{name}: submissions, passes, pipelines made, bytes copied"
            );
            println!(
                "{name}: {} barriers, {} pipelines made by three depth-stencil states and biases",
                after.barriers - before.barriers,
                after.pipelines_created - before.pipelines_created
            );
            assert_eq!(read(&color, 4), texels(|_, _| WHITE), "{name}: the colour");
            if depth.unit().is_some() {
                let want = floats(&[0.3125; (SIDE * SIDE) as usize]);
                assert_eq!(read(&depth, 4), want, "{name}: the depth written");
            } else {
                println!("{name}: the depth's bytes are not copied on this device");
            }
            println!("{name}: the depth tested, written and biased");
        });
    }

    /// The user-space instructions a draw retires on the encoding thread: on the draw path with no
    /// depth attachment (Metal's default depth-stencil state), under a depth test set once, under
    /// one whose state and bias are set again unchanged every draw, and under one whose state and
    /// bias change every draw; and the two changing setters' own, called as often with no draw
    /// between, so that the fourth less the second and the fifth is what a draw records of the
    /// changed state: the depth write and compare of two states alike but for them, and the bias.
    /// Printed per draw where the kernel offers the counter (Linux), and held to no bound: what a
    /// draw and a setter cost is the device's and the validation layer's. What holds on every
    /// device: repeating both setters preserves the pending blend bit on an opaque pipeline.
    /// Changing the depth state and bias adds exactly their two dirty bits.
    #[test]
    fn every_device_counts_a_depth_tested_draw_s_instructions() {
        use crate::render_encoder::{BIAS, BLEND, DEPTH};
        use metal2vulkan_devtools::instructions::InstructionCounter;
        const DRAWS: u32 = 512;
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut d = plain.clone();
        d.depth_format = Some(PixelFormat::Depth32Float);
        each_device("draw_depth_instructions", |name, _, device| {
            let plain_state = state(name, &device, &plain);
            let depth_state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let depth = target(
                &device,
                PixelFormat::Depth32Float,
                TextureUsage::RENDER_TARGET,
            );
            let tests = |compare, write| {
                let mut t = DepthStencilDescriptor::default();
                t.depth_compare_function = compare;
                t.depth_write_enabled = write;
                device.new_depth_stencil_state(&t)
            };
            let states = [
                tests(CompareFunction::LessEqual, true),
                tests(CompareFunction::Greater, false),
            ];
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // After a draw, the state and bias set again unchanged leave the next draw nothing to
            // record; set changed, they leave it what changed.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut p = pass(&color, None);
            p.depth_attachment.texture = Some(depth.clone());
            let mut encoder = (command_buffer.render_command_encoder(&p))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&depth_state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_depth_stencil_state(Some(&states[0])));
            encoder.set_depth_bias(0.0, 0.0, 0.0);
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            draw(encoder.set_depth_stencil_state(Some(&states[0])));
            encoder.set_depth_bias(0.0, 0.0, 0.0);
            assert_eq!(
                encoder.unrecorded(),
                BLEND,
                "{name}: only the opaque pipeline's blend constants remain pending"
            );
            draw(encoder.set_depth_stencil_state(Some(&states[1])));
            encoder.set_depth_bias(1.0, 0.0, 0.0);
            assert_eq!(
                encoder.unrecorded(),
                BLEND | DEPTH | BIAS,
                "{name}: a state and bias set changed are recorded at the next draw"
            );
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let Ok(mut counter) = InstructionCounter::new() else {
                println!("{name}: no instruction counter here");
                return;
            };
            let mut per_draw = Vec::new();
            // The draw path with no depth attachment, a depth-tested draw whose state is set
            // once, one whose state and bias are set again unchanged every draw, one whose
            // depth-stencil state and bias change every draw, and the changes with no draw.
            let (once, again, change) = (0, 1, 2);
            let arms = [
                (false, once, true),
                (true, once, true),
                (true, again, true),
                (true, change, true),
                (true, change, false),
            ];
            for (tested, setting, drawn) in arms {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut p = pass(&color, None);
                if tested {
                    p.depth_attachment.texture = Some(depth.clone());
                }
                let mut encoder = (command_buffer.render_command_encoder(&p))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(match tested {
                    false => &plain_state,
                    true => &depth_state,
                }));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                if tested {
                    draw(encoder.set_depth_stencil_state(Some(&states[0])));
                }
                // One draw first, so the counted ones record what changed alone.
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                let ((), counted) = (counter.measure(|| {
                    for at in 0..DRAWS {
                        if setting == again {
                            draw(encoder.set_depth_stencil_state(Some(&states[0])));
                            encoder.set_depth_bias(0.0, 0.0, 0.0);
                        }
                        if setting == change {
                            let state = &states[at as usize % 2];
                            draw(encoder.set_depth_stencil_state(Some(state)));
                            encoder.set_depth_bias(at as f32, 0.0, 0.0);
                        }
                        if drawn {
                            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                        }
                    }
                }))
                .expect("a count");
                encoder.end_encoding();
                run(name, &command_buffer);
                per_draw.push(counted / u64::from(DRAWS));
            }
            println!(
                "{name}: user-space instructions a draw: {} with no depth attachment, {} under a \
                 depth test set once, {} with its state and bias set again unchanged, {} under a \
                 depth test whose state and bias change every draw, of which the two setters \
                 alone {}",
                per_draw[0], per_draw[1], per_draw[2], per_draw[3], per_draw[4]
            );
        });
    }

    /// A descriptor's tessellation state with a vertex function that is not a post-tessellation
    /// one is ignored, as Metal ignores it: with Metal's defaults and with another state (each
    /// field moved but the factor format, which has one value), the pipeline state is made.
    #[test]
    fn every_device_ignores_the_tessellation_state_of_a_plain_vertex_function() {
        use metal2vulkan::metal::{
            TessellationControlPointIndexType, TessellationFactorStepFunction,
            TessellationPartitionMode, Winding,
        };
        use metal2vulkan::pipeline::TessellationDescriptor;
        let Some(library) = examples() else {
            return;
        };
        let mut moved = TessellationDescriptor::default();
        moved.max_tessellation_factor = 64;
        moved.partition_mode = TessellationPartitionMode::FractionalOdd;
        moved.factor_step_function = TessellationFactorStepFunction::PerInstance;
        moved.output_winding_order = Winding::CounterClockwise;
        moved.control_point_index_type = TessellationControlPointIndexType::UInt32;
        moved.factor_scale_enabled = true;
        each_device("draw_tessellation_ignored", |name, _, device| {
            for tessellation in [TessellationDescriptor::default(), moved] {
                let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
                d.tessellation = Some(tessellation);
                state(name, &device, &d);
            }
            println!(
                "{name}: a plain vertex function's pipeline made under two tessellation states"
            );
        });
    }

    /// A fragment function's second output for colour attachment 0 is the blend's second source
    /// (the owned fixture `engine/stage_io.ll`'s `stage_io_fragment_dual_source`: its position's
    /// `xy`, 0 and 1 first, a quarter in every channel second). Blended by `Source1Color` and
    /// `Source1Alpha` with no destination term, each texel holds a quarter of the first output,
    /// clamped to the unorm target's range first: a pixel centre's coordinate of 0.5 or 1. A device
    /// without `dualSrcBlend` is below the floor, so every device makes the state.
    #[test]
    fn every_device_blends_a_fragment_function_s_second_output() {
        use metal2vulkan::metal::BlendFactor;
        let Some(examples) = examples() else {
            return;
        };
        let Some(engine) = library(&engine_dir().join("stage_io.ll")) else {
            return;
        };
        let mut d = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            (engine.function("stage_io_fragment_dual_source")).expect("the function"),
        )));
        if let Some(color) = &mut d.color_attachments[0] {
            color.blending_enabled = true;
            color.source_rgb_blend_factor = BlendFactor::Source1Color;
            color.destination_rgb_blend_factor = BlendFactor::Zero;
            color.source_alpha_blend_factor = BlendFactor::Source1Alpha;
            color.destination_alpha_blend_factor = BlendFactor::Zero;
        }
        each_device("draw_dual_source", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            // The second triangle covers the target.
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let quarter = |v: f32| (v.min(1.0) * 0.25 * 255.0).round() as u8;
            let want: Vec<u8> = (0..SIDE)
                .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
                .flat_map(|(x, y)| {
                    [
                        quarter(x as f32 + 0.5),
                        quarter(y as f32 + 0.5),
                        0,
                        quarter(1.0),
                    ]
                })
                .collect();
            let got = read(&color, 4);
            // A unit of the last place either way: the blend's product is the device's.
            let near =
                got.len() == want.len() && got.iter().zip(&want).all(|(g, w)| g.abs_diff(*w) <= 1);
            assert!(near, "{name}: the texels {got:?}, against {want:?}");
            println!("{name}: a fragment function's second output blended as the second source");
        });
    }

    /// A vertex function stores to device memory (the owned fixture `engine/rvc_draw_bases.ll`'s
    /// `draw_bases_in_a_vertex_function`, its state's rasterization disabled): vertex `vid` of
    /// instance `iid` writes `vid`, `iid` and the draw's base vertex and base instance to the
    /// four words of slot `(iid % 4) * 8 + vid % 8`, and no other slot is written, in a draw of
    /// triangles and in a draw of points, which Metal does not rasterize for a function without
    /// `[[point_size]]` under no class and runs all the same. A device without
    /// `vertexPipelineStoresAndAtomics` is below the floor, so every device makes the state.
    #[test]
    fn every_device_runs_a_vertex_function_that_stores() {
        let Some(engine) = library(&engine_dir().join("rvc_draw_bases.ll")) else {
            return;
        };
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            (engine.function("draw_bases_in_a_vertex_function")).expect("the function"),
        )));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.rasterization_enabled = false;
        // Three vertices from 2, two instances from 1: slots 10 to 12 and 18 to 20.
        let (start, count, instances, base) = (2u32, 3u32, 2u32, 1u32);
        each_device("draw_vertex_stores", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            for primitive in [PrimitiveType::Triangle, PrimitiveType::Point] {
                let out = buffers.of(&device, &[0u8; 32 * 16]);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let draw =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&out), 0, 0));
                draw(encoder.draw_primitives(primitive, start, count, instances, base));
                encoder.end_encoding();
                run(name, &command_buffer);
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds 32 slots of four words, which the finished draw wrote
                // and whose writes reach the host.
                let words =
                    unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 32 * 4) };
                let mut want = [0u32; 32 * 4];
                for iid in base..base + instances {
                    for vid in start..start + count {
                        let slot = ((iid % 4) * 8 + vid % 8) as usize;
                        want[slot * 4..slot * 4 + 4].copy_from_slice(&[vid, iid, start, base]);
                    }
                }
                assert_eq!(words, want, "{name}: {primitive:?}: the slots");
            }
            println!("{name}: a vertex function's stores reached its buffer, triangles and points");
        });
    }

    /// Each pixel samples its own texel through the constexpr sampler at the consumer's index.
    #[test]
    fn every_device_samples_a_texture_through_a_constexpr_sampler_in_a_draw() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "sampled_fragment", PixelFormat::RGBA16Float);
        each_device("draw_sampled", |name, _, device| {
            for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
                (device.grant_indices(class, first, 4))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            let state = (device.new_render_pipeline_state(&d, |samplers| {
                assert!(
                    matches!(samplers, [NumberedSampler::Constexpr(_)]),
                    "{name}: {samplers:?}"
                );
                Ok(vec![CONSTEXPR])
            }))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut sd =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA16Float, SIDE, SIDE);
            sd.usage = TextureUsage::SHADER_READ;
            let source = (device.new_texture(&sd, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Each texel's channels in sixteenths, which a half holds exactly: x, y, x + y, 1.
            let half = |k: u32| -> [u8; 2] {
                match k {
                    0 => [0, 0],
                    _ => {
                        let bits = (k as f32 / 16.0).to_bits();
                        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                        (((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16).to_le_bytes()
                    }
                }
            };
            let bytes: Vec<u8> = (0..SIDE)
                .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
                .flat_map(|(x, y)| [x, y, x + y, 16].into_iter().flat_map(half))
                .collect();
            let whole = Region {
                origin: [0; 3],
                size: [SIDE, SIDE, 1],
            };
            let row = u64::from(SIDE * 8);
            (source.replace_region(
                whole,
                0,
                0,
                crate::HostBytes::from(&bytes[..]),
                row,
                row * u64::from(SIDE),
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA16Float,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_fragment_texture(Some(&source), 0));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            assert_eq!(read(&color, 8), bytes, "{name}: each pixel its own texel");
            println!("{name}: a constexpr sampler at index {CONSTEXPR} sampled each texel");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn unpublished_iosurface_sample_and_render_match_staging() {
        check_unpublished_iosurface(64, 256);
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn unpublished_iosurface_padded_rows_match_staging() {
        check_unpublished_iosurface(1206, 4864);
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    fn check_unpublished_iosurface(width: u32, driver_pitch: u64) {
        use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
        use std::sync::atomic::Ordering;

        let library = examples().expect("llvm-as for the lavapipe qualification");
        let format = PixelFormat::RGBA8Unorm;
        each_device("unpublished IOSurface", |name, _, device| {
            let alignment = device.core().imports.host.as_ref().expect("host import").1;
            let first = IndexClass::Texture.range().start;
            device
                .grant_indices(IndexClass::Texture, first, 1)
                .expect("texture index");
            device
                .grant_indices(IndexClass::Sampler, CONSTEXPR, 1)
                .expect("sampler index");
            let sampled = device
                .new_render_pipeline_state(
                    &descriptor(&library, "sampled_fragment", format),
                    |_| Ok(vec![CONSTEXPR]),
                )
                .expect("sample pipeline");
            let colored = state(
                name,
                &device,
                &descriptor(&library, "colored_fragment", format),
            );
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).expect("queue");
            let output = target(&device, format, TextureUsage::RENDER_TARGET);
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, SIDE);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let expected = |x: u32, y: u32| [(x * 31) as u8, (y * 29) as u8, 137, 255];
            let sampled_bytes: Vec<_> = (0..SIDE)
                .flat_map(|y| (0..SIDE).flat_map(move |x| expected(x, y)))
                .collect();
            for direct in [true, false] {
                let row = u64::from(width * 4);
                let pitch = driver_pitch + if direct { 0 } else { 4 };
                let len = (pitch * u64::from(SIDE)).next_multiple_of(alignment);
                let (pointer, mapping) = host_memory(len, alignment);
                let (release, released) = releasing();
                // SAFETY: the test owns this mapping until the release callback.
                let (block, _) = unsafe { device.import_host_memory(pointer, len, release) }
                    .expect("host import");
                let backing = device.new_buffer(block.id, 0, len, None).expect("buffer");
                let before = device.counters().metrics();
                // SAFETY: no other client or submission has accessed this allocation.
                let plane =
                    unsafe { backing.new_unpublished_surface_texture(&d, Some(first), pitch) }
                        .expect("surface plane");
                assert_eq!(
                    plane.copied_over().is_none(),
                    direct,
                    "{name}: width {width}, requested pitch {pitch}"
                );
                if direct {
                    use ash::vk;
                    let color = vk::ImageSubresource {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        array_layer: 0,
                    };
                    // SAFETY: the direct plane is a live linear, single-level RGBA8 image.
                    let layout = unsafe {
                        device
                            .core()
                            .device
                            .get_image_subresource_layout(plane.image(), color)
                    };
                    println!(
                        "{name}: {width} x {SIDE} RGBA8 rowPitch {}",
                        layout.row_pitch
                    );
                    assert_eq!((layout.offset, layout.row_pitch), (0, pitch));
                    assert!(layout.size <= len);
                }
                let mut bytes = vec![0xa5; len as usize];
                for y in 0..SIDE {
                    for x in 0..width {
                        let at = (u64::from(y) * pitch + u64::from(x * 4)) as usize;
                        bytes[at..at + 4].copy_from_slice(&expected(x * SIDE / width, y));
                    }
                }
                // SAFETY: construction completed the direct image's initial transition.
                unsafe {
                    pointer
                        .as_ptr()
                        .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
                };
                let cb = queue.command_buffer().expect("command buffer");
                for (target, pipeline, start) in [(&output, &sampled, 3), (&plane, &colored, 0)] {
                    let mut render = pass(target, None);
                    render.color_attachments[0].store_action = crate::StoreAction::Store;
                    let mut encoder = cb.render_command_encoder(&render).expect("render");
                    encoder
                        .set_render_pipeline_state(pipeline)
                        .expect("pipeline");
                    encoder
                        .set_vertex_buffer(Some(&positions), 0, 0)
                        .expect("positions");
                    encoder
                        .set_vertex_buffer(Some(&colors), 0, 1)
                        .expect("colors");
                    if start == 3 {
                        encoder
                            .set_fragment_texture(Some(&plane), 0)
                            .expect("sampled plane");
                    }
                    encoder
                        .draw_primitives(PrimitiveType::Triangle, start, 3, 1, 0)
                        .expect("draw");
                    encoder.end_encoding();
                }
                run(name, &cb);
                let after = device.counters().metrics();
                assert_eq!(
                    after.fresh_host_textures - before.fresh_host_textures,
                    u64::from(direct)
                );
                assert_eq!(
                    after.unpublished_textures_staged - before.unpublished_textures_staged,
                    u64::from(!direct)
                );
                assert_eq!(
                    after.over_copies_imported_in - before.over_copies_imported_in,
                    u64::from(!direct)
                );
                assert_eq!(
                    after.over_copies_imported_out - before.over_copies_imported_out,
                    u64::from(!direct)
                );
                let copied_bytes = row * u64::from(SIDE) * u64::from(!direct);
                assert_eq!(
                    after.over_copy_bytes_imported_in - before.over_copy_bytes_imported_in,
                    copied_bytes
                );
                assert_eq!(
                    after.over_copy_bytes_imported_out - before.over_copy_bytes_imported_out,
                    copied_bytes
                );
                assert_eq!(read(&output, 4), sampled_bytes, "fragment sample");
                for y in 0..SIDE {
                    let at = (u64::from(y) * pitch) as usize;
                    let pixel = rgba8(if y < SIDE / 2 { GREEN } else { BLACK });
                    for texel in bytes[at..at + row as usize].chunks_exact_mut(4) {
                        texel.copy_from_slice(&pixel);
                    }
                }
                // SAFETY: the queue completed, and every mapped byte was initialized.
                let result = unsafe { std::slice::from_raw_parts(pointer.as_ptr(), len as usize) };
                assert_eq!(result, bytes, "rendered rows and untouched padding");
                drop((cb, plane, backing, block));
                wait_until(&device, "release host import", || {
                    released.load(Ordering::SeqCst)
                });
                free(mapping);
            }
        });
    }

    /// A fragment function that reads the texture `t`, which the boolean constant 0 gates, at
    /// (0, 0) on its one path, and returns the texel plus (0, 1, 0, 0).
    pub(crate) const ABSENT_READ: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@has_t.MTL_FC_INIT_0_b = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@__metal_implicit_fc_pred_0 = internal addrspace(2) global i8 0, align 1
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @_GLOBAL__sub_I_, ptr null }]

define <4 x float> @absent_read_fragment(ptr addrspace(1) %t) {
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %c = fadd <4 x float> %v, <float 0.000000e+00, float 1.000000e+00, float 0.000000e+00, float 0.000000e+00>
  ret <4 x float> %c
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare i8 @air.normalize_function_constant_predicate.i8(i8)

define internal void @_GLOBAL__sub_I_() section "air.static_init" {
  %1 = load i8, ptr addrspace(2) @has_t.MTL_FC_INIT_0_b, align 1
  %2 = tail call i8 @air.normalize_function_constant_predicate.i8(i8 %1)
  store i8 %2, ptr addrspace(2) @__metal_implicit_fc_pred_0, align 1
  ret void
}

!air.fragment = !{!0}
!air.function_constants = !{!10}
!air.version = !{!20}
!air.language_version = !{!21}

!0 = !{ptr @absent_read_fragment, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!3 = !{!4}
!4 = !{i32 0, !"air.function_constant", !5, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t"}
!5 = !{ptr addrspace(2) @__metal_implicit_fc_pred_0, !"bool", !"has_t"}
!10 = !{ptr addrspace(2) @has_t.MTL_FC_INIT_0_b, !"bool", !"has_t", i32 0}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// A fragment function's read of a texture its function constants removed takes zero and
    /// marks no status: the pipeline builds, every pixel is the function's (0, 1, 0, 0), and the
    /// command buffer completes with no error.
    #[test]
    fn every_device_draws_zero_for_a_fragment_s_read_of_a_removed_texture() {
        let Some(examples) = examples() else {
            return;
        };
        let bitcode = match llvm_assemble_text(ABSENT_READ) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("the fragment: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let mut fragment = FunctionDescriptor::new(
            library
                .function("absent_read_fragment")
                .expect("the function"),
        );
        fragment.constants = FunctionConstantValues::defaults()
            .with_index(0, FunctionConstantValue::new(DataType::Bool, [0]));
        fragment.specialized = true;
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            examples.function("colored_vertex").expect("the function"),
        )));
        d.fragment = Some(StageSource::Function(fragment));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device("draw_absent_read", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let want = texels(|_, _| [0.0, 1.0, 0.0, 0.0]);
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: the removed texture's read took zero in every pixel");
        });
    }

    /// A vertex function's `[[base_instance]]` is the draw's: `icb_merged_vertex` passes its
    /// buffer 0 word, vertex ID, instance ID and base instance flat to `icb_merged_fragment`,
    /// which writes them into an `RGBA32Uint` target. One triangle over the whole target, drawn
    /// once from base instance 3, writes the word, 3 and 3 at every pixel; the vertex ID is the
    /// provoking vertex's, which this test does not ask.
    #[test]
    fn every_device_reads_a_draws_base_instance_in_its_vertex_function() {
        let Some(library) = library(&engine_dir().join("icb_merged_draws.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("icb_merged_vertex"));
        d.fragment = Some(function("icb_merged_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        each_device("draw_base_instance", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let mark = buffers.of(&device, &7u32.to_le_bytes());
            let side = SIDE as f32;
            // The target's width and height, and no row between instances.
            let frame = buffers.of(&device, &floats(&[side, side, 0.0, 0.0]));
            // Pixel positions of a triangle past every corner of the target.
            let xy = buffers.of(
                &device,
                &floats(&[0.0, 0.0, 2.0 * side, 0.0, 0.0, 2.0 * side]),
            );
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&mark), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&frame), 0, 1));
            draw(encoder.set_vertex_buffer(Some(&xy), 0, 2));
            encoder.set_cull_mode(CullMode::None);
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 3));
            encoder.end_encoding();
            run(name, &command_buffer);
            let texels = read(&color, 16);
            let words: Vec<[u32; 4]> = (texels.as_chunks::<16>().0.iter())
                .map(|t| std::array::from_fn(|c| u32::from_le_bytes(t.as_chunks::<4>().0[c])))
                .collect();
            for (at, word) in words.iter().enumerate() {
                assert_eq!(
                    [word[0], word[2], word[3]],
                    [7, 3, 3],
                    "{name}: the mark, instance ID and base instance at texel {at}"
                );
            }
            println!(
                "{name}: a draw from base instance 3 reads 3 at all {} texels",
                words.len()
            );
        });
    }

    /// `[[stage_in]]` attributes come from a vertex buffer, and from `set_vertex_bytes`' copy.
    #[test]
    fn every_device_fetches_vertex_attributes_from_vertex_buffers_and_bytes() {
        let Some(library) = library(&engine_dir().join("fca_vertex_unread_attribute.ll")) else {
            return;
        };
        let constants = FunctionConstantValues::defaults()
            .with_index(0, FunctionConstantValue::new(DataType::Bool, [1]));
        let function = |name| {
            let mut f = FunctionDescriptor::new(library.function(name).expect("the function"));
            f.constants = constants.clone();
            f.specialized = true;
            StageSource::Function(f)
        };
        let mut d = RenderPipelineDescriptor::new(function("fca_vertex_unread_attribute"));
        d.fragment = Some(function("fca_fragment_unread_attribute"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let mut vertex = VertexDescriptor::new();
        for a in 0..2 {
            let attribute = VertexAttributeDescriptor::new(VertexFormat::Float4, 16 * a, 0);
            vertex.attributes.insert(a, attribute);
        }
        let layout = VertexBufferLayoutDescriptor::new(Some(32));
        vertex.layouts.insert(0, layout);
        d.vertex_descriptor = Some(vertex);
        // Three `{ position, color }` vertices that cover the target, `color` (1, 0, 0, 1),
        // which the vertex function scales by 0.5 and biases by 0.25.
        let red = [1.0, 0.0, 0.0, 1.0];
        let records: Vec<f32> = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]
            .iter()
            .flat_map(|[x, y]| [[*x, *y, 0.0, 1.0], red].concat())
            .collect();
        let records = floats(&records);
        each_device("draw_stage_in", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let vertices = buffers.of(&device, &records);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            for bytes in [false, true] {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let draw =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(match bytes {
                    false => encoder.set_vertex_buffer(Some(&vertices), 0, 0),
                    true => encoder.set_vertex_bytes(&records, 0),
                });
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                // Metal's (191, 64, 64, 191), each channel within one code: near a tie the
                // device may store the other code nearest it.
                for texel in read(&color, 4).chunks(4) {
                    let near = (texel.iter().zip([191u8, 64, 64, 191]))
                        .all(|(&got, want)| got.abs_diff(want) <= 1);
                    assert!(near, "{name}: bytes {bytes}: {texel:?}");
                }
            }
            println!("{name}: attributes from a vertex buffer and from bytes");
        });
    }

    /// Adjacent changes share a bind. Switching pipelines remaps the same three Vulkan
    /// bindings to the other Metal slots, even without another buffer setter.
    #[test]
    fn every_device_batches_adjacent_vertex_bindings() {
        use crate::buffer::BufferObject;

        let bitcode = llvm_assemble_text(r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define <{ <4 x float>, <4 x float> }> @vertex(<4 x float> %pos, <4 x float> %mask, <4 x float> %rgb) {
  %rgba = fadd <4 x float> %mask, %rgb
  %v = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %pos, 0
  %out = insertvalue <{ <4 x float>, <4 x float> }> %v, <4 x float> %rgba, 1
  ret <{ <4 x float>, <4 x float> }> %out
}
define <4 x float> @fragment(<4 x float> %rgba) {
  ret <4 x float> %rgba
}
!air.vertex = !{!0}
!air.fragment = !{!9}
!air.version = !{!15}
!air.language_version = !{!16}
!0 = !{ptr @vertex, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{!"air.vertex_output", !"generated(4rgbaDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"rgba"}
!4 = !{!5, !6, !7}
!5 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!6 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"mask"}
!7 = !{i32 2, !"air.vertex_input", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"rgb"}
!9 = !{ptr @fragment, !10, !12}
!10 = !{!11}
!11 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!12 = !{!13}
!13 = !{i32 0, !"air.fragment_input", !"generated(4rgbaDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"rgba"}
!15 = !{i32 2, i32 8, i32 0}
!16 = !{!"Metal", i32 4, i32 0, i32 0}
"#).expect("the three-attribute fixture");
        let library = Library::from_air(&bitcode).expect("the library");
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(library.function(name).expect("the function")))
        };
        let descriptor = |base: u32| {
            let mut d = RenderPipelineDescriptor::new(function("vertex"));
            d.fragment = Some(function("fragment"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            let mut vertex = VertexDescriptor::new();
            for (a, slot) in [0u32, 4, 9].into_iter().enumerate() {
                vertex.attributes.insert(
                    a as u32,
                    VertexAttributeDescriptor::new(VertexFormat::Float4, 0, base + slot),
                );
                vertex
                    .layouts
                    .insert(base + slot, VertexBufferLayoutDescriptor::new(Some(16)));
            }
            d.vertex_descriptor = Some(vertex);
            d
        };
        each_device("adjacent_vertex_binds", |name, _, device| {
            let pipelines = [0, 1].map(|slot| state(name, &device, &descriptor(slot)));
            let xy = floats(&[
                -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
            ]);
            let top = floats(&[
                -1.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0, -1.0, 4.0, 0.0, 1.0,
            ]);
            let rgb = |[r, g, b, _]: [f32; 4]| floats(&[r, g, b, 0.0]).repeat(3);
            let mut a = Buffers::sized(&device, MemoryClass::Shared.block_len());
            let mut b = Buffers::sized(&device, MemoryClass::Shared.block_len());
            let xy_a = a.of(&device, &xy);
            let xy_b = b.of(&device, &xy);
            let colors_a = a.of(&device, &[rgb(GREEN), rgb(WHITE)].concat());
            let colors_b = b.of(&device, &rgb(BLUE));
            let alpha = floats(&[0.0, 0.0, 0.0, 1.0]).repeat(3);
            let mask_a = a.of(&device, &alpha);
            let mask_b = b.of(&device, &alpha);
            let top_a = a.of(&device, &top);
            let (one, at) = colors_a.device_range();
            let (two, other_at) = colors_b.device_range();
            assert_ne!(one, two);
            assert_eq!(at, other_at);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(2).expect("a queue");
            let mut pass = pass(&color, None);
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let cb = queue.command_buffer().expect("a command buffer");
            for y in [0, SIDE / 2] {
                let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                for (slot, buffer) in [
                    (0, &xy_a), (4, &mask_a), (9, &colors_a),
                    (1, &xy_b), (5, &mask_b), (10, &colors_b),
                ] {
                    draw(encoder.set_vertex_buffer(Some(buffer), 0, slot));
                }
                for (x, count) in [1, 1, 2, 2, 3, 4, 6, 7].into_iter().enumerate() {
                    let second = matches!(x, 2 | 3 | 7);
                    draw(encoder.set_render_pipeline_state(&pipelines[usize::from(second)]));
                    if x == 5 {
                        draw(encoder.set_vertex_buffer_offset(48, 9));
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 0, 1, 0));
                    } else if x == 6 {
                        draw(encoder.set_vertex_buffer(Some(&top_a), 0, 0));
                        draw(encoder.set_vertex_buffer_offset(0, 9));
                    }
                    encoder.set_scissor_rect(ScissorRect {
                        x: x as u64,
                        y: u64::from(y),
                        width: 1,
                        height: u64::from(SIDE / 2),
                    });
                    let viewport = Viewport {
                        origin_x: 0.0,
                        origin_y: 0.0,
                        width: f64::from(SIDE),
                        height: f64::from(if matches!(x, 4 | 7) { SIDE / 2 } else { SIDE }),
                        znear: 0.0,
                        zfar: 1.0,
                    };
                    // A count-only change at column 3, then a shorter viewport at 4.
                    for repeat in [false, true] {
                        if x == 3 {
                            draw(encoder.set_viewports(&[viewport; 2]));
                        } else if repeat {
                            draw(encoder.set_viewports(&[viewport]));
                        } else {
                            draw(encoder.set_viewport(viewport));
                        }
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        let viewport_count = [1, 1, 1, 2, 3, 4, 4, 5][x];
                        assert_eq!(encoder.clip_commands, [viewport_count, x + 1], "{name}: ({x}, {y})");
                    }
                    let checks = [3, 3, 6, 6, 9, 12, 15, 18][x];
                    assert_eq!(encoder.vertex_checks, checks, "{name}: ({x}, {y})");
                    assert_eq!(encoder.vertex_binds, count, "{name}: ({x}, {y})");
                }
                encoder.end_encoding();
                pass.color_attachments[0].load_action = crate::LoadAction::Load;
            }
            run(name, &cb);
            let want = texels(|x, y| match x {
                4 | 6 | 7 if y >= SIDE / 2 => BLACK,
                2 | 3 | 7 => BLUE,
                5 => WHITE,
                _ => GREEN,
            });
            assert_eq!(read(&color, 4), want, "{name}: RGBA bytes");
        });
    }

    /// An attribute whose value reaches only a varying a function constant gates off is not read,
    /// as Metal's specialized function marks it inactive: with `has_color` false, a vertex
    /// descriptor of attribute 0 alone makes the state (no `VertexAttribute { attribute: 1 }`
    /// refusal), and the draw stores the fragment function's `shade`, (0.25, 0.5, 0.75, 1).
    #[test]
    fn every_device_makes_and_draws_a_state_without_an_attribute_only_a_gated_off_varying_reads() {
        let Some(library) = library(&engine_dir().join("fca_vertex_unread_attribute.ll")) else {
            return;
        };
        let constants = FunctionConstantValues::defaults()
            .with_index(0, FunctionConstantValue::new(DataType::Bool, [0]));
        let function = |name| {
            let mut f = FunctionDescriptor::new(library.function(name).expect("the function"));
            f.constants = constants.clone();
            f.specialized = true;
            StageSource::Function(f)
        };
        let mut d = RenderPipelineDescriptor::new(function("fca_vertex_unread_attribute"));
        d.fragment = Some(function("fca_fragment_unread_attribute"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let mut vertex = VertexDescriptor::new();
        let attribute = VertexAttributeDescriptor::new(VertexFormat::Float4, 0, 0);
        vertex.attributes.insert(0, attribute);
        vertex
            .layouts
            .insert(0, VertexBufferLayoutDescriptor::new(Some(16)));
        d.vertex_descriptor = Some(vertex);
        // Three positions that cover the target.
        let positions: Vec<f32> = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]
            .iter()
            .flat_map(|[x, y]| [*x, *y, 0.0, 1.0])
            .collect();
        let positions = floats(&positions);
        each_device("draw_unread_attribute", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let vertices = buffers.of(&device, &positions);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&vertices), 0, 0));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            // (64, 128, 191, 255), each channel within one code: near a tie the device may store
            // the other code nearest it.
            for texel in read(&color, 4).chunks(4) {
                let near = (texel.iter().zip([64u8, 128, 191, 255]))
                    .all(|(&got, want)| got.abs_diff(want) <= 1);
                assert!(near, "{name}: {texel:?}");
            }
            println!("{name}: a state without the gated-off varying's attribute draws");
        });
    }

    /// An unnormalized signed-integer attribute is fetched in fixed function into a variable
    /// declared `int`: `ima_vertex`'s mark, a `short` of -2, reaches `ima_fragment`'s unsigned
    /// output as its sign-extended bits.
    #[test]
    fn every_device_fetches_a_signed_attribute_in_fixed_function() {
        let Some(library) = library(&engine_dir().join("icb_merged_attributes.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("ima_vertex"));
        d.fragment = Some(function("ima_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        let mut vertex = VertexDescriptor::new();
        let attributes = [(VertexFormat::Float2, 8), (VertexFormat::Short, 4)];
        for (index, (format, stride)) in (0u32..).zip(attributes) {
            let attribute = VertexAttributeDescriptor::new(format, 0, index);
            vertex.attributes.insert(index, attribute);
            vertex
                .layouts
                .insert(index, VertexBufferLayoutDescriptor::new(Some(stride)));
        }
        d.vertex_descriptor = Some(vertex);
        // `ima_vertex` maps pixel positions to clip space by the frame's width and height: a
        // triangle twice the target's side covers it.
        let side = SIDE as f32;
        let positions = floats(&[0.0, 0.0, 2.0 * side, 0.0, 0.0, 2.0 * side]);
        let frame = floats(&[side, side, side, 0.0]);
        // Three marks of -2, each a `short` at the start of its 4-byte element.
        let marks: Vec<u8> = [(-2i16).to_le_bytes(), [0; 2]].concat().repeat(3);
        each_device("draw_signed_attribute", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let xy = buffers.of(&device, &positions);
            let mark = buffers.of(&device, &marks);
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&xy), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&mark), 0, 1));
            draw(encoder.set_vertex_bytes(&frame, 2));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            for texel in read(&color, 16).chunks(16) {
                let word = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|i| texel[at + i]));
                assert_eq!((word(0), word(12)), (0xFFFF_FFFE, 1), "{name}: {texel:?}");
            }
            println!("{name}: a short of -2 read as int");
        });
    }

    /// `ima_vertex` into `ima_fragment`'s `RGBA32Uint` output, with positions at layout 0 and a
    /// `uint` mark at layout 1 stepped by `step` at `rate`.
    fn marked(library: &Library, step: VertexStepFunction, rate: u32) -> RenderPipelineDescriptor {
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("ima_vertex"));
        d.fragment = Some(function("ima_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        let mut vertex = VertexDescriptor::new();
        let attributes = [(VertexFormat::Float2, 8), (VertexFormat::UInt, 4)];
        for (index, (format, stride)) in (0u32..).zip(attributes) {
            let attribute = VertexAttributeDescriptor::new(format, 0, index);
            vertex.attributes.insert(index, attribute);
            vertex
                .layouts
                .insert(index, VertexBufferLayoutDescriptor::new(Some(stride)));
        }
        let marks = vertex.layouts.get_mut(&1).expect("the marks' layout");
        marks.step_function = step;
        marks.step_rate = rate;
        d.vertex_descriptor = Some(vertex);
        d
    }

    /// How [`two_instances`] draws its instances. An indirect draw's arguments are copied into
    /// place, 16 bytes into their buffer, by a blit earlier in its command buffer.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Drawn {
        /// `draw_primitives` of two instances.
        Direct,
        /// `draw_primitives_indirect`, of `count` instances.
        Indirect { count: u32 },
        /// `draw_indexed_primitives_indirect` of two instances: index 1 on of 16-bit indices
        /// `[7, 0, 1, 2]`, at base vertex 1.
        IndexedIndirect,
    }

    /// Instances of `state`'s triangle ([`marked`]), drawn from vertex 1 at `base_instance` over
    /// the marks `0xA0` to `0xA3`, as `drawn` says: each texel's four words, or the draw's error.
    fn two_instances(
        name: &str,
        device: &Device,
        state: &RenderPipelineState,
        base_instance: u32,
        drawn: Drawn,
    ) -> Result<Vec<[u32; 4]>, Error> {
        // `ima_vertex` maps pixel positions to clip space by the frame's width and height and
        // moves instance `iid` down `iid` rows of the frame's row stride, 4. Vertices 1 to 3 are a
        // triangle twice the target's side, starting 4 rows above it: instance 1 covers the whole
        // target, instance 2 its lower half and instance 0 less than all of it, and no pixel
        // centre lies on an edge. Vertex 0 is not drawn.
        let side = SIDE as f32;
        let positions = floats(&[
            side,
            side,
            0.0,
            -4.0,
            2.0 * side,
            -4.0,
            0.0,
            2.0 * side - 4.0,
        ]);
        let frame = floats(&[side, side, 4.0, 0.0]);
        let marks: Vec<u8> = [0xA0u32, 0xA1, 0xA2, 0xA3]
            .iter()
            .flat_map(|m| m.to_le_bytes())
            .collect();
        let mut buffers = Buffers::new(device);
        let xy = buffers.of(device, &positions);
        let mark = buffers.of(device, &marks);
        let color = target(device, PixelFormat::RGBA32Uint, TextureUsage::RENDER_TARGET);
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        // The indirect arguments: Metal's words, written by the host into one buffer and copied
        // by the GPU into another, which the draw reads.
        let words: Vec<u32> = match drawn {
            Drawn::Direct => Vec::new(),
            Drawn::Indirect { count } => vec![3, count, 1, base_instance],
            Drawn::IndexedIndirect => vec![3, 2, 1, 1, base_instance],
        };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let indices = buffers.of(device, &[7u16, 0, 1, 2].map(u16::to_le_bytes).concat());
        let arguments = buffers.of(device, &[0xee; 40]);
        if !bytes.is_empty() {
            let source = buffers.of(device, &bytes);
            let mut blit = (command_buffer.blit_command_encoder())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let size = bytes.len() as u64;
            draw(blit.copy_from_buffer_to_buffer(&source, 0, &arguments, 16, size));
            blit.end_encoding();
        }
        let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        draw(encoder.set_render_pipeline_state(state));
        draw(encoder.set_vertex_buffer(Some(&xy), 0, 0));
        draw(encoder.set_vertex_buffer(Some(&mark), 0, 1));
        draw(encoder.set_vertex_bytes(&frame, 2));
        let triangle = PrimitiveType::Triangle;
        let drawn = match drawn {
            Drawn::Direct => encoder.draw_primitives(triangle, 1, 3, 2, base_instance),
            Drawn::Indirect { .. } => encoder.draw_primitives_indirect(triangle, &arguments, 16),
            Drawn::IndexedIndirect => {
                let indices = IndexBuffer {
                    buffer: &indices,
                    offset: 0,
                    index_type: IndexType::UInt16,
                };
                encoder.draw_indexed_primitives_indirect(triangle, indices, &arguments, 16)
            }
        };
        encoder.end_encoding();
        run(name, &command_buffer);
        drawn?;
        Ok((read(&color, 16).chunks(16))
            .map(|texel| {
                [0, 1, 2, 3].map(|i| u32::from_le_bytes([0, 1, 2, 3].map(|b| texel[4 * i + b])))
            })
            .collect())
    }

    /// The instance whose triangle covers texel `at` last when instances 1 and 2 are drawn
    /// ([`two_instances`] at base instance 1): 1 in the target's upper half, 2 in its lower.
    fn upper_or_lower(at: usize) -> u32 {
        match at / SIDE as usize {
            0..4 => 1,
            _ => 2,
        }
    }

    /// Metal's constant step reads the layout's first element for every vertex and instance: a
    /// vertex-rate binding of stride 0, with no divisor, on every device. `ima_vertex`'s `uint`
    /// mark comes from a layout at the constant step over four distinct marks; two instances of a
    /// triangle are drawn from vertex 1 at base instance 1, each instance moved down 4 rows, the
    /// second covering the lower half of the target over the first. Every texel holds the first
    /// mark with the provoking vertex's ID, 1, and its instance: 1 in the upper half, 2 in the
    /// lower. A vertex-rate binding at the layout's stride would read the second mark there, and
    /// any instance step the second and third.
    #[test]
    fn every_device_fetches_a_constant_step_attribute_for_every_vertex_and_instance() {
        let Some(library) = library(&engine_dir().join("icb_merged_attributes.ll")) else {
            return;
        };
        let d = marked(&library, VertexStepFunction::Constant, 0);
        each_device("draw_constant_step", |name, _, device| {
            let state = state(name, &device, &d);
            let texels = two_instances(name, &device, &state, 1, Drawn::Direct)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for (at, words) in texels.iter().enumerate() {
                assert_eq!(
                    *words,
                    [0xA0, 1, upper_or_lower(at), 1],
                    "{name}: texel {at}"
                );
            }
            println!("{name}: the first mark at every vertex of instances 1 and 2");
        });
    }

    /// An indirect draw reads Metal's arguments from its buffer as Vulkan's own command, after a
    /// blit earlier in the command buffer wrote them: the constant-step triangle of
    /// [`every_device_fetches_a_constant_step_attribute_for_every_vertex_and_instance`], drawn
    /// from `MTLDrawPrimitivesIndirectArguments` of vertex start 1, two instances and base
    /// instance 1, and from `MTLDrawIndexedPrimitivesIndirectArguments` of three indices from
    /// index 1 (`[0, 1, 2]`), base vertex 1, two instances and base instance 1, fills every texel
    /// as the direct draw does: the vertex ID 1, and the instance 1 in the upper half and 2 in
    /// the lower, the base instance the device's own (`drawIndirectFirstInstance`). Arguments of
    /// no instances draw nothing, every texel the clear.
    #[test]
    fn every_device_draws_from_indirect_arguments_a_blit_wrote() {
        let Some(library) = library(&engine_dir().join("icb_merged_attributes.ll")) else {
            return;
        };
        let d = marked(&library, VertexStepFunction::Constant, 0);
        each_device("draw_indirect", |name, _, device| {
            let state = state(name, &device, &d);
            for drawn in [Drawn::Indirect { count: 2 }, Drawn::IndexedIndirect] {
                let texels = two_instances(name, &device, &state, 1, drawn)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                for (at, words) in texels.iter().enumerate() {
                    let want = [0xA0, 1, upper_or_lower(at), 1];
                    let indexed = drawn == Drawn::IndexedIndirect;
                    assert_eq!(*words, want, "{name}: indexed {indexed}, texel {at}");
                }
            }
            let none = two_instances(name, &device, &state, 1, Drawn::Indirect { count: 0 })
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(
                none.iter().all(|words| *words == [0, 0, 0, 1]),
                "{name}: no instances"
            );
            println!(
                "{name}: indirect and indexed indirect draws of instances 1 and 2 as the direct \
                 draw's; no instances drew nothing"
            );
        });
    }

    /// Metal's per-instance step at rate 2 fetches one element for every two instances, counted
    /// from the draw's base instance (the conformance case `vertex-step-rate-instances`): a
    /// binding's divisor where the device has the step rates (Floor, Step rates).
    ///
    /// - From base instance 0, instances 0 and 1 both read the first mark; instance 1 covers the
    ///   target, so every texel holds it. A binding without the divisor would read the second.
    /// - From base instance 1, where the device reports `supportsNonZeroFirstInstance`, instances
    ///   1 and 2 both read the second mark: without the divisor the lower half would read the
    ///   third, and a division of the instance index from 0 would give the upper half the first.
    ///   Where the device does not, that draw is refused (`DrawKind::DividedBaseInstance`) and
    ///   records nothing.
    ///
    /// Without the step rates the state is the translator's refusal (`VertexStepRate`).
    #[test]
    fn every_device_with_the_step_rates_fetches_per_instance_at_rate_2_from_the_base_instance() {
        let Some(library) = library(&engine_dir().join("icb_merged_attributes.ll")) else {
            return;
        };
        let d = marked(&library, VertexStepFunction::PerInstance, 2);
        each_device("draw_step_rate", |name, _, device| {
            let core = device.core();
            let profile = core.translator.profile();
            let divides = profile.fragment().vertex_attribute_divisor
                && profile.limits().max_vertex_attrib_divisor >= 2;
            let nonzero = profile.limits().supports_non_zero_first_instance;
            let state =
                match device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers) {
                    Ok(state) => state,
                    Err(Error::Translation {
                        error: metal2vulkan::error::Error::Unsupported(u),
                        ..
                    }) if !divides => {
                        assert_eq!(u.feature, Feature::VertexStepRate, "{name}: {u:?}");
                        println!("{name}: no step rates; a step rate of 2 refused");
                        return;
                    }
                    Err(other) => panic!("{name}: {other}"),
                };
            assert!(divides, "{name}: a step rate of 2 made a state");
            let from_zero = two_instances(name, &device, &state, 0, Drawn::Direct)
                .unwrap_or_else(|error| panic!("{name}: from base instance 0: {error}"));
            for (at, words) in from_zero.iter().enumerate() {
                assert_eq!(*words, [0xA0, 1, 1, 1], "{name}: from 0: texel {at}");
            }
            match two_instances(name, &device, &state, 1, Drawn::Direct) {
                Ok(texels) => {
                    assert!(nonzero, "{name}: a base instance of 1 drew");
                    for (at, words) in texels.iter().enumerate() {
                        assert_eq!(
                            *words,
                            [0xA1, 1, upper_or_lower(at), 1],
                            "{name}: from 1: texel {at}"
                        );
                    }
                    println!("{name}: at rate 2, the first mark from base instance 0 and the second from 1");
                }
                Err(Error::Unsupported(Gap::Draw {
                    kind: DrawKind::DividedBaseInstance,
                })) if !nonzero => {
                    println!("{name}: at rate 2, the first mark from base instance 0; base instance 1 refused");
                }
                Err(other) => panic!("{name}: from base instance 1: {other}"),
            }
        });
    }

    /// A draw whose vertex function takes a bound buffer's address to be a multiple of its
    /// argument's alignment (`colored_vertex`'s `float2` positions, 8, and `float4` colours, 16)
    /// that the address, the buffer's `gpuAddress` plus the offset, is not, and is not a multiple
    /// of 4 either, is refused before anything is recorded, as Metal's API validation refuses the
    /// bind offset (`Refusal::BufferOffsetAlignment`); the same buffers bound 16 bytes in then
    /// draw, and the pass is its two barriers and the segment's end.
    #[test]
    fn every_device_refuses_a_draw_whose_buffer_is_off_its_alignment() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("draw_misaligned_address", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            // The top half's triangle in green, 16 bytes into each buffer.
            let positions = floats(&[0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 3.0, 0.0, -1.0, 4.0]);
            let colors: Vec<f32> = [[0.0; 4], GREEN, GREEN, GREEN].concat();
            let (positions, colors) = (
                buffers.of(&device, &positions),
                buffers.of(&device, &floats(&colors)),
            );
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let first = queue.command_buffer().expect("a command buffer");
            (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            run(name, &first);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            for (positions_at, colors_at, index, alignment) in [(18, 16, 0, 8), (16, 18, 1, 16)] {
                draw(encoder.set_vertex_buffer(Some(&positions), positions_at, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), colors_at, 1));
                let at = [positions_at, colors_at][index as usize];
                match encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0) {
                    Err(Error::Refused(Refusal::BufferOffsetAlignment {
                        index: refused,
                        offset,
                        alignment: align,
                    })) => assert_eq!(
                        (refused, offset, align),
                        (index, at, alignment),
                        "{name}: buffer {index} bound at {at}"
                    ),
                    other => panic!("{name}: buffer {index} bound at {at}: {other:?}"),
                }
            }
            draw(encoder.set_vertex_buffer(Some(&colors), 16, 1));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.submissions - before.submissions,
                    after.barriers - before.barriers,
                    after.passes - before.passes,
                ),
                (1, 1, 1),
                "{name}: submissions, barriers, passes"
            );
            let want = texels(|_, y| match y {
                0..4 => GREEN,
                _ => BLACK,
            });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: binds off 8 and 16 refused before recording; aligned binds drew");
        });
    }

    /// A draw whose functions take a bound buffer's address to be a multiple of 8 or 16, its
    /// argument's alignment, where the address is a multiple of 4 below it, draws, each element
    /// read at its own address, as plain Metal draws it (Metal's API validation stops the bind):
    /// `colored_vertex`'s `float2` positions at 20 (4 past a multiple of 8) and `float4` colours
    /// at 24 (8 past a multiple of 16) draw the top half green; `branching_fragment`'s `float4`
    /// weights at 4 draw it in the weights' colour; all three so bound in one draw do too; each as
    /// the same values bound aligned draw. A state's first draw so bound lowers the content that
    /// holds those slots to 4 (`LoweringInputs::word_bound_buffers`), its functions translated
    /// again; a later draw so bound finds it. A bind off a multiple of 4 is still refused.
    #[test]
    fn every_device_draws_through_buffers_bound_at_a_multiple_of_4_below_their_alignment() {
        let Some(examples) = examples() else {
            return;
        };
        let Some(branching) = library(&fixtures_dir().join("examples/icb_linked_arguments.ll"))
        else {
            return;
        };
        let plain = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut weighted = plain.clone();
        weighted.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            (branching.function("branching_fragment")).expect("the function"),
        )));
        // Where the colour is green: weights[5] / weights[6] - weights[7] / weights[8] +
        // weights[9].
        const WEIGHED: [f32; 4] = [0.2, 0.4, 0.6, 1.0];
        let weights: Vec<f32> = ([[0.0; 4]; 5].into_iter())
            .chain([WEIGHED, [1.0; 4], [0.0; 4], [1.0; 4], [0.0; 4]])
            .flatten()
            .collect();
        let top = [-1.0, 0.0, 3.0, 0.0, -1.0, 4.0];
        let colors = [GREEN; 3].concat();
        each_device("draw_word_bound", |name, _, device| {
            let (plain, weighted) = (
                state(name, &device, &plain),
                state(name, &device, &weighted),
            );
            let mut buffers = Buffers::new(&device);
            // `values` `at` bytes into a buffer of their own.
            let mut placed = |at: u64, values: &[f32]| {
                let mut bytes = vec![0; at as usize];
                bytes.extend(floats(values));
                (buffers.of(&device, &bytes), at)
            };
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let lowered = || device.counters().metrics().translations;
            for (case, state, [p, c, w], drawn, variant) in [
                ("aligned", &weighted, [16, 16, 16], WEIGHED, false),
                ("vertex", &plain, [20, 24, 16], GREEN, true),
                ("fragment", &weighted, [16, 16, 4], WEIGHED, true),
                ("both", &weighted, [20, 24, 4], WEIGHED, true),
                ("both again", &weighted, [20, 24, 4], WEIGHED, false),
            ] {
                let (positions, colors, weights) =
                    (placed(p, &top), placed(c, &colors), placed(w, &weights));
                let start = lowered();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name} {case}: {error}"));
                let draw = |result: Result<(), Error>| {
                    result.unwrap_or_else(|e| panic!("{name} {case}: {e}"))
                };
                draw(encoder.set_render_pipeline_state(state));
                draw(encoder.set_vertex_buffer(Some(&positions.0), positions.1, 0));
                draw(encoder.set_vertex_buffer(Some(&colors.0), colors.1, 1));
                draw(encoder.set_fragment_buffer(Some(&weights.0), weights.1, 0));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                assert_eq!(
                    lowered() > start,
                    variant,
                    "{name} {case}: a content lowered at the draw"
                );
                let want = texels(|_, y| match y {
                    0..4 => drawn,
                    _ => BLACK,
                });
                assert_eq!(read(&color, 4), want, "{name} {case}: the texels");
            }
            // Off a multiple of 4: refused before anything is recorded.
            let positions = placed(18, &top);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_render_pipeline_state(&plain)).expect("a state");
            (encoder.set_vertex_buffer(Some(&positions.0), positions.1, 0)).expect("a buffer");
            let colors = placed(16, &colors);
            (encoder.set_vertex_buffer(Some(&colors.0), colors.1, 1)).expect("a buffer");
            match encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0) {
                Err(Error::Refused(Refusal::BufferOffsetAlignment {
                    index: 0,
                    offset: 18,
                    alignment: 8,
                })) => {}
                other => panic!("{name}: positions bound at 18: {other:?}"),
            }
            encoder.end_encoding();
            run(name, &command_buffer);
            println!(
                "{name}: binds 4 and 8 past their alignment drew through the content holding \
                 them to 4, in the vertex and the fragment function; a bind 2 past refused"
            );
        });
    }

    /// Vulkan binds indices only at a multiple of their size in the memory: in a buffer the
    /// consumer placed 2 bytes past a multiple of 256 in its block, 32-bit indices at offset 0,
    /// which Metal takes, are refused before anything is recorded (`Refusal::ArgumentPlace`), and
    /// 16-bit indices there draw the top half's triangle from where they lie; the pass is its two
    /// barriers and the segment's end.
    #[test]
    fn every_device_takes_indices_only_at_a_multiple_of_their_size_in_their_block() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("draw_index_place", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            // 2 bytes past a multiple of 256 in the block.
            let at = buffers.next + 2;
            let indices = buffers.at(&device, &[0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0], 2);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let first = queue.command_buffer().expect("a command buffer");
            (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            run(name, &first);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            let indexed = |index_type| IndexBuffer {
                buffer: &indices,
                offset: 0,
                index_type,
            };
            let triangle = PrimitiveType::Triangle;
            match encoder.draw_indexed_primitives(triangle, 3, indexed(IndexType::UInt32), 1, 0, 0)
            {
                Err(Error::Refused(Refusal::ArgumentPlace { place, alignment })) => {
                    assert_eq!((place, alignment), (at, 4), "{name}: 32-bit indices");
                }
                other => panic!("{name}: 32-bit indices at byte {at}: {other:?}"),
            }
            draw(encoder.draw_indexed_primitives(triangle, 3, indexed(IndexType::UInt16), 1, 0, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.submissions - before.submissions,
                    after.barriers - before.barriers,
                    after.passes - before.passes,
                ),
                (1, 1, 1),
                "{name}: submissions, barriers, passes"
            );
            let want = texels(|_, y| match y {
                0..4 => GREEN,
                _ => BLACK,
            });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: 32-bit indices at byte 2 refused before recording; 16-bit ones drew");
        });
    }

    /// An indirect draw's offset that is not a multiple of 4 is Metal's documented refusal,
    /// `Refusal::IndirectOffset`, which is checked first: at 2, and at 26, whose 16 bytes would
    /// also run past the 40-byte buffer's end. Arguments at a multiple of 4 that run past the end
    /// are the runtime's own refusal, `Refusal::IndirectArgumentsPastEnd`: a draw's 16 bytes at
    /// 28 and at an offset whose end overflows, and an indexed draw's 20 at 24, where a draw's 16
    /// fit. Each kind's arguments in its buffer's last bytes then draw: the indexed draw's whole
    /// blue triangle, then the draw's top half green one over it.
    #[test]
    fn every_device_refuses_an_indirect_draw_off_4_or_past_the_buffer_s_end() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("draw_indirect_offset", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let indices = buffers.of(&device, &[3, 0, 4, 0, 5, 0]);
            // 40 bytes, `last` the last words.
            let arguments = |last: &[u32]| -> Vec<u8> {
                let lead = [0xeeee_eeee_u32; 10];
                let words = [&lead[..10 - last.len()], last].concat();
                words.iter().flat_map(|w| w.to_le_bytes()).collect()
            };
            // The top triangle from vertex 0, and the whole one from index 0 (vertices 3 to 5).
            let plain = buffers.of(&device, &arguments(&[3, 1, 0, 0]));
            let indexed = buffers.of(&device, &arguments(&[3, 1, 0, 0, 0]));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            let index_buffer = IndexBuffer {
                buffer: &indices,
                offset: 0,
                index_type: IndexType::UInt16,
            };
            let triangle = PrimitiveType::Triangle;
            let refused = |result: Result<(), Error>, case: &str| match result {
                Err(Error::Refused(refusal)) => (refusal, refusal.basis()),
                other => panic!("{name}: {case}: {other:?}"),
            };
            let length = 40;
            for offset in [2, 26] {
                let got = refused(
                    encoder.draw_primitives_indirect(triangle, &plain, offset),
                    "draw",
                );
                let off_4 = Refusal::IndirectOffset { offset, length };
                assert_eq!(
                    got,
                    (off_4, RefusalBasis::MetalDocumented),
                    "{name}: at {offset}"
                );
            }
            for offset in [28, u64::MAX - 3] {
                let got = refused(
                    encoder.draw_primitives_indirect(triangle, &plain, offset),
                    "draw",
                );
                let needed = 16;
                let past = Refusal::IndirectArgumentsPastEnd {
                    offset,
                    length,
                    needed,
                };
                assert_eq!(got, (past, RefusalBasis::Ours), "{name}: at {offset}");
            }
            let got = refused(
                encoder.draw_indexed_primitives_indirect(triangle, index_buffer, &indexed, 24),
                "indexed draw",
            );
            let past = Refusal::IndirectArgumentsPastEnd {
                offset: 24,
                length,
                needed: 20,
            };
            assert_eq!(got, (past, RefusalBasis::Ours), "{name}: indexed at 24");
            draw(encoder.draw_indexed_primitives_indirect(triangle, index_buffer, &indexed, 20));
            draw(encoder.draw_primitives_indirect(triangle, &plain, 24));
            encoder.end_encoding();
            run(name, &command_buffer);
            let want = texels(|_, y| match y {
                0..4 => GREEN,
                _ => BLUE,
            });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            println!("{name}: indirect draws off 4 and past the end refused; the last bytes drew");
        });
    }

    /// A shader-read render target of `format`, `SIDE` a side and `levels` levels, at `index`.
    pub(crate) fn readable(
        device: &Device,
        format: PixelFormat,
        levels: u32,
        index: u32,
    ) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Shared;
        d.mipmap_level_count = levels;
        (device.new_texture(&d, Some(index))).unwrap_or_else(|error| panic!("{format:?}: {error}"))
    }

    /// A draw reads, through a texture, the attachment its own pass renders, as Metal reads a
    /// render target: after a memory barrier, what an earlier draw of the pass rendered, at the
    /// fragment's own pixel and at another pixel. Through the feedback loop, the rendering is
    /// ended and begun again around one barrier, and the pass's first such draw moves the image to
    /// the feedback layout, a barrier of its own. Through a copy, on a device without the loop,
    /// the pass's first such draw, the pass's first draw, clears the image's shadow to the pass's
    /// clear colour, and the one after the memory barrier copies what it reads into the shadow,
    /// each between two barriers of their own, and the memory barrier records nothing. Either way
    /// the rendering ends and begins again twice (`Metrics::rendering_interrupts`); the
    /// copies, their bytes and the live shadows are printed. A device without the
    /// attachment reads refuses the draw, `Gap::Draw { AttachmentRead }`, and records nothing for
    /// it.
    #[test]
    fn every_device_reads_its_attachment_through_a_texture_after_a_memory_barrier() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let first = descriptor(&library, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        each_device("attachment_reads", |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let reads = device.core().attachment_reads;
            let looped = device.core().feedback_loop;
            let plain = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            // Three triangles over the whole target, their colors none, blue and green.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 3].concat()));
            let colors: Vec<f32> = [[0.0; 4], BLUE, [0.0, 1.0, 0.0, 0.0]]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let queue = device.new_command_queue(4).expect("a queue");
            for (case, (reading, index)) in
                [("own pixel", (&own, 4096)), ("first texel", (&first, 4097))]
            {
                let reading = state(name, &device, reading);
                let color = readable(&device, PixelFormat::RGBA8Unorm, 1, index);
                // The upload that moves the new target to its home layout, in a submission apart.
                let upload = queue.command_buffer().expect("a command buffer");
                (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
                run(name, &upload);
                let counters = device.counters();
                settled(&device);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let draw = |result: Result<(), Error>| {
                    result.unwrap_or_else(|e| panic!("{name} {case}: {e}"))
                };
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.set_fragment_texture(Some(&color), 0));
                draw(encoder.set_render_pipeline_state(&reading));
                // The pass's first read of its attachment: the clear's black, and none added.
                let moved = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                if !reads {
                    assert_eq!(
                        format!("{moved:?}"),
                        format!(
                            "{:?}",
                            Err::<(), _>(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::AttachmentRead
                            }))
                        ),
                        "{name} {case}: a device without the attachment reads"
                    );
                    encoder.end_encoding();
                    run(name, &command_buffer);
                    continue;
                }
                draw(moved);
                // Blue over every pixel, then the barrier, then each pixel read plus green.
                draw(encoder.set_render_pipeline_state(&plain));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                draw(encoder.memory_barrier());
                draw(encoder.set_render_pipeline_state(&reading));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let after = counters.metrics();
                let shadows = counters.gauges();
                // Through the loop: the pass's two, the move, the memory barrier's, the segment's
                // end. Through a copy: the pass's two, two around the shadow's clear and two
                // around the copy, the segment's end, and the upload's two, which the submission
                // records ahead of the pass: the one that moves the new shadow home, from
                // undefined to shader-read-only, where the copies' barriers take it from, and the
                // upload's end.
                let barriers = match looped {
                    true => 5,
                    false => 9,
                };
                assert_eq!(
                    (
                        after.barriers - before.barriers,
                        after.passes - before.passes
                    ),
                    (barriers, 1),
                    "{name} {case}: barriers, passes"
                );
                // By cause: the pass's start and its move home, and the segment's end; the rest
                // inside the pass, but the upload's two.
                let causes = |m: &crate::Metrics| {
                    [
                        m.pass_start_barriers,
                        m.pass_home_barriers,
                        m.blit_barriers,
                        m.dispatch_hazard_barriers,
                        m.segment_end_barriers,
                        m.upload_barriers,
                        m.other_barriers,
                    ]
                };
                let grown: Vec<u64> = (causes(&after).into_iter())
                    .zip(causes(&before))
                    .map(|(after, before)| after - before)
                    .collect();
                let expected = match looped {
                    true => [1, 1, 0, 0, 1, 0, 2],
                    false => [1, 1, 0, 0, 1, 2, 4],
                };
                assert_eq!(grown, expected, "{name} {case}: barriers by cause");
                // The rendering ended and began again twice inside the one pass: through the
                // loop, around the move and around the memory barrier's barrier; through a copy,
                // around the shadow's clear and around its copy.
                assert_eq!(
                    after.rendering_interrupts - before.rendering_interrupts,
                    2,
                    "{name} {case}: renderings ended and begun again in the encoder"
                );
                // The whole target, after the memory barrier: its own pixels under a scissor over
                // it, or the texture's one level and layer. The first read is the clear's.
                let bytes = u64::from(SIDE * SIDE * 4);
                let copies = (
                    after.attachment_read_copies - before.attachment_read_copies,
                    after.attachment_read_copy_bytes - before.attachment_read_copy_bytes,
                    after.bytes_copied - before.bytes_copied,
                );
                let want = match looped {
                    true => (0, 0, 0),
                    false => (1, bytes, bytes),
                };
                assert_eq!(
                    copies, want,
                    "{name} {case}: copies into the shadow and their bytes, all bytes copied"
                );
                assert_eq!(
                    shadows.shadows > 0,
                    !looped,
                    "{name} {case}: the target's shadow, live with it"
                );
                // Through the loop, both reading draws count; through a copy, neither.
                assert_eq!(
                    after.attachment_loop_reads - before.attachment_loop_reads,
                    if looped { 2 } else { 0 },
                    "{name} {case}: draws that read an attachment through the loop"
                );
                println!(
                    "{name} {case}: attachment_read_copies {}, attachment_read_copy_bytes {}; \
                     live shadows {} of {} bytes",
                    copies.0, copies.1, shadows.shadows, shadows.shadow_bytes
                );
                let want = texels(|_, _| [0.0, 1.0, 1.0, 1.0]);
                assert_eq!(
                    read(&color, 4),
                    want,
                    "{name} {case}: every pixel blue read plus green"
                );
            }
            match (reads, looped) {
                (true, true) => println!(
                    "{name}: an attachment read after a memory barrier, at its own pixel and at \
                     another, through the feedback loop"
                ),
                (true, false) => println!(
                    "{name}: an attachment read after a memory barrier, at its own pixel and at \
                     another, through copies into its shadow"
                ),
                (false, _) => println!("{name}: no attachment reads; the reading draw refused"),
            }
        });
    }

    /// A draw that reads its pass's attachment through a texture, after a draw of the pass that
    /// did not, ends the rendering and begins it again once (`Metrics::rendering_interrupts`):
    /// through the feedback loop around the image's move, through a copy around the copy into its
    /// shadow. The command buffer keeps the draw state across it, so the reading draw, of the
    /// viewport, scissor, cull mode, winding, depth bias and index binding of the draw before it,
    /// records none of them again: each count the first draw left stays. Every pixel is the first
    /// draw's blue read plus the second's green.
    #[test]
    fn every_device_keeps_its_draw_state_across_an_ended_rendering() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device("interrupt_state", |name, _, device| {
            if !device.core().attachment_reads {
                println!("{name}: no attachment reads");
                return;
            }
            (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let looped = device.core().feedback_loop;
            let plain = state(name, &device, &plain);
            let reading = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            // One triangle over the whole target, blue for the plain draw and green, to add, for
            // the reading one, drawn through one index binding.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&whole));
            let blue = buffers.of(&device, &floats(&[BLUE; 3].concat()));
            let green = buffers.of(&device, &floats(&[[0.0, 1.0, 0.0, 0.0]; 3].concat()));
            let indices = buffers.of(&device, &[0, 0, 1, 0, 2, 0, 0, 0]);
            let indexed = IndexBuffer {
                buffer: &indices,
                offset: 0,
                index_type: IndexType::UInt16,
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            // The upload that moves the new target to its home layout, in a submission apart.
            let upload = queue.command_buffer().expect("a command buffer");
            (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            run(name, &upload);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let triangle = PrimitiveType::Triangle;
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&blue), 0, 1));
            draw(encoder.set_fragment_texture(Some(&color), 0));
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.draw_indexed_primitives(triangle, 3, indexed, 1, 0, 0));
            // The encoder's first draw records every state: one viewport and one scissor, the cull
            // mode and the winding, the depth bias disabled (no factors), and the index binding.
            let first = (
                encoder.clip_commands,
                encoder.facing_commands,
                encoder.bias_commands,
                encoder.index_binds,
            );
            assert_eq!(first, ([1, 1], [1, 1], [0, 1], 1), "{name}: the first draw's state");
            // Metal orders the reading draw after the first by a memory barrier, which records
            // nothing after draws that wrote no memory, before any move.
            draw(encoder.memory_barrier());
            draw(encoder.set_vertex_buffer(Some(&green), 0, 1));
            draw(encoder.set_render_pipeline_state(&reading));
            draw(encoder.draw_indexed_primitives(triangle, 3, indexed, 1, 0, 0));
            let second = (
                encoder.clip_commands,
                encoder.facing_commands,
                encoder.bias_commands,
                encoder.index_binds,
            );
            assert_eq!(
                second, first,
                "{name}: the reading draw records no state again after the rendering ended"
            );
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                after.rendering_interrupts - before.rendering_interrupts,
                1,
                "{name}: the rendering ended and began again once, loop {looped}"
            );
            let want = texels(|_, _| [0.0, 1.0, 1.0, 1.0]);
            assert_eq!(
                read(&color, 4),
                want,
                "{name}: every pixel blue read plus green"
            );
            println!(
                "{name}: the draw state kept across an ended rendering, loop {looped}: \
                 viewport and scissor {:?}, cull and winding {:?}, bias {:?}, index binds {}",
                second.0, second.1, second.2, second.3
            );
        });
    }

    /// Through the feedback loop, a pass's first read of its attachment moves the image whole to
    /// the feedback layout. An image with a storage view, at home in the general layout, which the
    /// pass renders it in, has every level in one layout, and one image barrier moves both of its
    /// levels; a shader-read image, at home shader-read-only and rendered in the attachment
    /// layout, takes two, the rendered level's and the other's. Either way the level the pass does
    /// not render keeps its texels through the move and back home, and every pixel of the
    /// rendered one is the first draw's blue read plus the second's green.
    #[test]
    fn every_device_moves_an_image_its_pass_renders_at_home_to_the_loop_in_one_barrier() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device("feedback_barriers", |name, _, device| {
            if !device.core().feedback_loop {
                println!("{name}: no feedback loop");
                return;
            }
            (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let reading = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            // Two triangles over the whole target, blue and green, to add.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 2].concat()));
            let colors: Vec<f32> = [BLUE, [0.0, 1.0, 0.0, 0.0]]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let queue = device.new_command_queue(4).expect("a queue");
            // The second level's texels, each its own.
            let side = SIDE / 2;
            let kept: Vec<u8> = (0..side * side)
                .flat_map(|at| [at as u8, 0x40, 0x80, 0xff])
                .collect();
            let (row, image) = (u64::from(side * 4), u64::from(side * side * 4));
            let second = Region {
                origin: [0; 3],
                size: [side, side, 1],
            };
            let read_only = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            for (case, usage, index, images) in [
                ("general", read_only | TextureUsage::SHADER_WRITE, 4096, 1),
                ("shader-read", read_only, 4097, 2),
            ] {
                let mut d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    SIDE,
                    SIDE,
                );
                d.usage = usage;
                d.storage_mode = StorageMode::Shared;
                d.mipmap_level_count = 2;
                let color = (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name} {case}: {error}"));
                let bytes = crate::HostBytes::from(&kept[..]);
                (color.replace_region(second, 1, 0, bytes, row, image))
                    .unwrap_or_else(|error| panic!("{name} {case}: {error}"));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name} {case}: {error}"));
                let draw = |result: Result<(), Error>| {
                    result.unwrap_or_else(|e| panic!("{name} {case}: {e}"))
                };
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.set_fragment_texture(Some(&color), 0));
                draw(encoder.set_render_pipeline_state(&plain));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                draw(encoder.memory_barrier());
                draw(encoder.set_render_pipeline_state(&reading));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                assert_eq!(
                    encoder.feedback_images, images,
                    "{name} {case}: the move's image barriers"
                );
                encoder.end_encoding();
                run(name, &command_buffer);
                let want = texels(|_, _| [0.0, 1.0, 1.0, 1.0]);
                assert_eq!(
                    read(&color, 4),
                    want,
                    "{name} {case}: the rendered level, blue read plus green"
                );
                let mut bytes = vec![0; kept.len()];
                (color.get_bytes(&mut bytes, row, image, second, 1, 0)).expect("get_bytes");
                assert_eq!(
                    bytes, kept,
                    "{name} {case}: the other level, kept through the move and back"
                );
                println!("{name} {case}: the move to the loop in {images} image barriers");
            }
        });
    }

    /// P3-1: Once a single-mip, single-layer 2D non-storage colour target has moved into the
    /// attachment feedback layout in an earlier pass (`Image.feedback_hint`), subsequent passes
    /// begin directly in `ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT` with zero mid-pass
    /// `rendering_interrupts` and zero `other_barriers` on the first feedback draw, while still
    /// ordering a later feedback draw after a prior write via `memory_barrier()`.
    #[test]
    fn every_device_reuses_feedback_layout_on_subsequent_passes_without_interrupt() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device("feedback_hint", |name, _, device| {
            if !device.core().feedback_loop {
                println!("{name}: no feedback loop");
                return;
            }
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let reading = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 2].concat()));
            let colors: Vec<f32> = [BLUE, [0.0, 1.0, 0.0, 0.0]]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let queue = device.new_command_queue(4).expect("a queue");
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let counters = device.counters();

            // Pass 1: first feedback read triggers feedback_moves and sets `feedback_hint`.
            let cb1 = queue.command_buffer().expect("a command buffer");
            let mut enc1 = (cb1.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc1.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
            enc1.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
            enc1.set_fragment_texture(Some(&color), 0).unwrap();
            enc1.set_render_pipeline_state(&reading).unwrap();
            enc1.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)
                .unwrap();
            enc1.end_encoding();
            run(name, &cb1);
            assert_eq!(
                read(&color, 4),
                texels(|_, _| [0.0, 1.0, 0.0, 1.0]),
                "{name}: pass 1 clear black + green"
            );

            // Pass 2: target opens directly in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT -> 0 interrupts.
            settled(&device);
            let before = counters.metrics();
            let mut load_pass = pass(&color, None);
            load_pass.color_attachments[0].load_action = crate::LoadAction::Load;
            let cb2 = queue.command_buffer().expect("a command buffer");
            let mut enc2 = (cb2.render_command_encoder(&load_pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc2.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
            enc2.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
            enc2.set_fragment_texture(Some(&color), 0).unwrap();
            enc2.set_render_pipeline_state(&reading).unwrap();
            enc2.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                .unwrap();
            enc2.end_encoding();
            run(name, &cb2);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.rendering_interrupts - before.rendering_interrupts,
                    after.other_barriers - before.other_barriers,
                    after.attachment_loop_reads - before.attachment_loop_reads,
                ),
                (0, 0, 1),
                "{name}: pass 2 feedback read needs zero interrupts and zero other_barriers"
            );
            assert_eq!(
                read(&color, 4),
                texels(|_, _| [0.0, 1.0, 1.0, 1.0]),
                "{name}: pass 2 loaded green + blue"
            );

            // Pass 3: prior draw + memory_barrier + feedback draw still orders via `ordered()`.
            settled(&device);
            let before3 = counters.metrics();
            let cb3 = queue.command_buffer().expect("a command buffer");
            let mut enc3 = (cb3.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc3.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
            enc3.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
            enc3.set_fragment_texture(Some(&color), 0).unwrap();
            enc3.set_render_pipeline_state(&plain).unwrap();
            enc3.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                .unwrap();
            enc3.memory_barrier().unwrap();
            enc3.set_render_pipeline_state(&reading).unwrap();
            enc3.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)
                .unwrap();
            enc3.end_encoding();
            run(name, &cb3);
            let after3 = counters.metrics();
            assert_eq!(
                (
                    after3.rendering_interrupts - before3.rendering_interrupts,
                    after3.other_barriers - before3.other_barriers,
                ),
                (1, 1),
                "{name}: pass 3 orders read after prior draw with exactly one ordered() interrupt"
            );
            assert_eq!(
                read(&color, 4),
                texels(|_, _| [0.0, 1.0, 1.0, 1.0]),
                "{name}: pass 3 blue + green"
            );
        });
    }

    /// P3-3: A newly created single-2D texture whose very first pass clears the whole extent
    /// elides the eager `Upload::home` GPU clear (`texture_clears == 0`), while a fresh texture
    /// whose first pass uses `LoadAction::Load` still zeroes first.
    #[test]
    fn every_device_elides_initial_texture_clear_when_first_pass_clears_whole_image() {
        each_device("lazy_texture_clear", |name, _, device| {
            let counters = device.counters();
            let queue = device.new_command_queue(4).expect("a queue");

            // Case 1: full-extent `LoadAction::Clear` elides `Upload::home` clear.
            settled(&device);
            let before_clear = counters.metrics();
            let cleared = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
            );
            let mut clear_desc = pass(&cleared, None);
            clear_desc.color_attachments[0].clear_color =
                crate::ClearColor::new(0.0, 0.0, 1.0, 1.0);
            let cb1 = queue.command_buffer().expect("a command buffer");
            cb1.render_command_encoder(&clear_desc)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            run(name, &cb1);
            let after_clear = counters.metrics();
            assert_eq!(
                (
                    after_clear.texture_clears - before_clear.texture_clears,
                    after_clear.texture_clear_barriers - before_clear.texture_clear_barriers,
                ),
                (0, 0),
                "{name}: full-extent Clear pass elides upload clear"
            );
            assert_eq!(
                read(&cleared, 4),
                texels(|_, _| BLUE),
                "{name}: cleared pixels written cleanly from UNDEFINED"
            );

            // Case 2: `LoadAction::Load` on a fresh texture still runs the initial zero clear.
            settled(&device);
            let before_load = counters.metrics();
            let loaded = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
            );
            let mut load_desc = pass(&loaded, None);
            load_desc.color_attachments[0].load_action = crate::LoadAction::Load;
            let cb2 = queue.command_buffer().expect("a command buffer");
            cb2.render_command_encoder(&load_desc)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            run(name, &cb2);
            let after_load = counters.metrics();
            assert_eq!(
                after_load.texture_clears - before_load.texture_clears,
                1,
                "{name}: LoadAction::Load still zeroes the fresh texture first"
            );
            assert_eq!(
                read(&loaded, 4),
                texels(|_, _| [0.0, 0.0, 0.0, 0.0]),
                "{name}: loaded fresh texture reads exact zeros"
            );
        });
    }

    /// Where device creation enabled the attachment feedback loop, every render pipeline takes the
    /// loop's colour flag, `VK_PIPELINE_CREATE_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT`: that of a
    /// fragment function that reads no texture as much as that of one that reads its pass's
    /// attachment through one, since a state is made before any draw binds its textures. A
    /// device without the loop makes them with no flag. Then, through the loop, a pass draws with
    /// both after the first reads the attachment, and the second writes it: every pixel is the
    /// second's.
    #[test]
    fn every_device_makes_every_render_pipeline_with_the_loop_s_flag_where_it_has_the_loop() {
        use ash::vk;
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device("loop_flags", |name, _, device| {
            let looped = device.core().feedback_loop;
            let want = match looped {
                true => vk::PipelineCreateFlags::COLOR_ATTACHMENT_FEEDBACK_LOOP_EXT,
                false => vk::PipelineCreateFlags::empty(),
            };
            let plain = state(name, &device, &plain);
            let reading = state(name, &device, &own);
            for (what, state) in [("reading no texture", &plain), ("reading one", &reading)] {
                // Raw: ash's flag types are not `Debug` under the features the runtime takes.
                assert_eq!(
                    state.inner.compiled.flags.as_raw(),
                    want.as_raw(),
                    "{name}: a state's pipelines {what}, the loop {looped}"
                );
            }
            if !looped {
                println!("{name}: no feedback loop; every render pipeline made with no flag");
                return;
            }
            (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            // Two triangles over the whole target, their colors none and blue.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 2].concat()));
            let colors: Vec<f32> = [[0.0; 4], BLUE]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let queue = device.new_command_queue(4).expect("a queue");
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let upload = queue.command_buffer().expect("a command buffer");
            (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            run(name, &upload);
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_fragment_texture(Some(&color), 0));
            draw(encoder.set_render_pipeline_state(&reading));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                (
                    after.attachment_loop_reads - before.attachment_loop_reads,
                    after.attachment_read_copies - before.attachment_read_copies
                ),
                (1, 0),
                "{name}: the reading draw through the loop, no copy"
            );
            let want = texels(|_, _| [0.0, 0.0, 1.0, 1.0]);
            assert_eq!(
                read(&color, 4),
                want,
                "{name}: every pixel the second draw's blue"
            );
            println!("{name}: every render pipeline made with the loop's colour flag");
        });
    }

    /// The pass's first draw reads the attachment its pass cleared, at its own pixel. Through a
    /// copy, on a device without the feedback loop, a clear of the image's shadow to the pass's
    /// clear colour stands for the copy, which no copy counts, and every pixel reads the clear
    /// colour; after one draw of the pass, of a pipeline that reads no texture, the reading draw
    /// copies the whole target. Through the feedback loop, neither copies.
    #[test]
    fn every_device_reads_its_cleared_attachment_at_its_pass_first_draw() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device("attachment_clear", |name, _, device| {
            if !device.core().attachment_reads {
                println!("{name}: no attachment reads");
                return;
            }
            (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let looped = device.core().feedback_loop;
            let plain = state(name, &device, &plain);
            let reading = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            // Two triangles over the whole target: the reading one adds nothing, the plain one is
            // blue.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 2].concat()));
            let colors: Vec<f32> = [[0.0; 4], BLUE]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let queue = device.new_command_queue(4).expect("a queue");
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let counters = device.counters();
            for (case, drawn) in [("no draw before", false), ("one draw before", true)] {
                settled(&device);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut d = pass(&color, None);
                d.color_attachments[0].clear_color = crate::ClearColor::new(0.2, 0.4, 0.6, 1.0);
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name} {case}: {error}"));
                let draw = |result: Result<(), Error>| {
                    result.unwrap_or_else(|e| panic!("{name} {case}: {e}"))
                };
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.set_fragment_texture(Some(&color), 0));
                if drawn {
                    draw(encoder.set_render_pipeline_state(&plain));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                }
                draw(encoder.set_render_pipeline_state(&reading));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let after = counters.metrics();
                let copies = (
                    after.attachment_read_copies - before.attachment_read_copies,
                    after.attachment_read_copy_bytes - before.attachment_read_copy_bytes,
                );
                let want = match (looped, drawn) {
                    (false, true) => (1, u64::from(SIDE * SIDE * 4)),
                    _ => (0, 0),
                };
                assert_eq!(
                    copies, want,
                    "{name} {case}: copies into the shadow and their bytes"
                );
                assert_eq!(
                    counters.gauges().shadows > 0,
                    !looped,
                    "{name} {case}: the target's shadow"
                );
                println!(
                    "{name} {case}: attachment_read_copies {}, attachment_read_copy_bytes {}",
                    copies.0, copies.1
                );
                if !drawn {
                    let want = [51, 102, 153, 255].repeat((SIDE * SIDE) as usize);
                    assert_eq!(
                        read(&color, 4),
                        want,
                        "{name} {case}: every pixel the clear colour, read"
                    );
                }
            }
        });
    }

    /// A pass that renders a texture's second level reads its first through a view of both
    /// levels, which reaches the rendered one, and samples the level an earlier pass rendered:
    /// through the feedback loop, its whole image moved, or through its shadow, the lower level
    /// copied into it and the rendered one, which the pass cleared and no draw rendered yet,
    /// cleared.
    #[test]
    fn every_device_samples_a_lower_level_while_its_pass_renders_the_next() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "first_level_fragment", PixelFormat::RGBA8Unorm);
        each_device("attachment_levels", |name, _, device| {
            if !device.core().attachment_reads {
                println!("{name}: no attachment reads");
                return;
            }
            let looped = device.core().feedback_loop;
            let counters = device.counters();
            let before = counters.metrics();
            for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
                (device.grant_indices(class, first, 4))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            let state = (device.new_render_pipeline_state(&d, |_| Ok(vec![CONSTEXPR])))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let chain = readable(&device, PixelFormat::RGBA8Unorm, 2, 4096);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            // The first level cleared to blue by a pass of no draw.
            let mut first = pass(&chain, None);
            first.color_attachments[0].clear_color = crate::ClearColor::new(0.0, 0.0, 1.0, 1.0);
            (command_buffer.render_command_encoder(&first))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            let mut second = pass(&chain, None);
            second.color_attachments[0].level = 1;
            let mut encoder = (command_buffer.render_command_encoder(&second))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_fragment_texture(Some(&chain), 0));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            let copies = after.attachment_read_copies - before.attachment_read_copies;
            assert_eq!(
                copies,
                match looped {
                    true => 0,
                    false => 1,
                },
                "{name}: copies into the shadow, the lower level's"
            );
            println!("{name}: attachment_read_copies {copies}");
            let side = SIDE / 2;
            let mut bytes = vec![0; (side * side * 4) as usize];
            let region = Region {
                origin: [0; 3],
                size: [side, side, 1],
            };
            (chain.get_bytes(
                &mut bytes,
                u64::from(side * 4),
                u64::from(side * side * 4),
                region,
                1,
                0,
            ))
            .expect("get_bytes");
            let want: Vec<u8> = (0..side * side).flat_map(|_| rgba8(BLUE)).collect();
            assert_eq!(
                bytes, want,
                "{name}: the second level, each texel the first's blue"
            );
            println!("{name}: a lower level sampled while its pass renders the next");
        });
    }

    /// What Metal refuses is refused, and what a draw does not build is a gap.
    #[test]
    fn every_device_refuses_the_draws_it_does_not_build() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let other = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
        each_device("draw_refused", |name, _, device| {
            let state = state(name, &device, &plain);
            let other = self::state(name, &device, &other);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let indices = buffers.of(&device, &[3, 0, 4, 0, 5, 0, 0, 0]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let triangle = PrimitiveType::Triangle;
            let gap = |kind| Err::<(), _>(Error::Unsupported(Gap::Draw { kind }));
            let same = |got: Result<(), Error>, want: Result<(), Error>, case: &str| {
                assert_eq!(format!("{got:?}"), format!("{want:?}"), "{name}: {case}");
            };
            same(
                encoder.draw_primitives(triangle, 0, 3, 1, 0),
                Err(Error::Refused(Refusal::NoPipeline)),
                "no pipeline state",
            );
            encoder.set_render_pipeline_state(&other).expect("a state");
            same(
                encoder.draw_primitives(triangle, 0, 3, 1, 0),
                gap(DrawKind::AttachmentFormats),
                "another format",
            );
            encoder.set_render_pipeline_state(&state).expect("a state");
            let viewport = Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: 4.0,
                height: 4.0,
                znear: 0.0,
                zfar: 1.0,
            };
            same(
                encoder.set_viewport(Viewport {
                    height: f64::INFINITY,
                    ..viewport
                }),
                Err(Error::Refused(Refusal::ViewportNotFinite)),
                "an infinite height",
            );
            same(
                encoder.set_viewport(Viewport {
                    origin_x: 4.0,
                    width: -4.0,
                    ..viewport
                }),
                gap(DrawKind::Viewport),
                "a mirrored viewport",
            );
            encoder
                .set_vertex_buffer(Some(&positions), 0, 0)
                .expect("a buffer");
            encoder
                .set_vertex_buffer(Some(&colors), 0, 1)
                .expect("a buffer");
            let misaligned = IndexBuffer {
                buffer: &indices,
                offset: 1,
                index_type: IndexType::UInt16,
            };
            same(
                encoder.draw_indexed_primitives(triangle, 3, misaligned, 1, 0, 0),
                Err(Error::Refused(Refusal::IndexBufferOffset {
                    offset: 1,
                    length: 8,
                })),
                "a misaligned index offset",
            );
            encoder.end_encoding();
            run(name, &command_buffer);
            println!("{name}: each draw refused by kind");
        });
    }

    /// A viewport depth range past `[0, 1]`, OpenGL's `[-1, 1]` (NanoTimeKit's Metal watch faces
    /// set it), is set on every device, and a draw through it whose pass has no depth attachment
    /// and whose fragment function reads no `[[position]]` z draws as Metal draws it: the depth
    /// shows nowhere. A draw into a depth attachment, `UNORM` or float, and one whose fragment
    /// function reads `[[position]].z` (`depth_fragment`), which Metal answers with
    /// `znear + z * (zfar - znear)` unclamped (an Apple M1), are refused; so they are under a
    /// range set again past it, and drawn again once the range is back in `[0, 1]`.
    #[test]
    fn every_device_draws_through_a_depth_range_past_zero_to_one_where_nothing_reads_the_depth() {
        let (Some(library), Some(linked)) = (
            examples(),
            library(&fixtures_dir().join("examples/icb_linked_arguments.ll")),
        ) else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut unorm = plain.clone();
        unorm.depth_format = Some(PixelFormat::Depth16Unorm);
        let mut float = plain.clone();
        float.depth_format = Some(PixelFormat::Depth32Float);
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                linked.function(name).expect("the function"),
            ))
        };
        let mut position = RenderPipelineDescriptor::new(function("plain_vertex"));
        position.fragment = Some(function("depth_fragment"));
        position.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device("draw_depth_range", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("a grant");
            let plain = state(name, &device, &plain);
            let position = state(name, &device, &position);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let range = |znear: f64, zfar: f64| Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(SIDE),
                height: f64::from(SIDE),
                znear,
                zfar,
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let refused = |got: Result<(), Error>, case: &str| {
                let want = Err::<(), _>(Error::Unsupported(Gap::Draw {
                    kind: DrawKind::Viewport,
                }));
                assert_eq!(format!("{got:?}"), format!("{want:?}"), "{name}: {case}");
            };

            // No depth attachment, a fragment function that reads no depth: drawn.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            for (znear, zfar) in [(-1.0, 1.0), (1.0, -1.0), (0.5, 2.0)] {
                draw(encoder.set_viewport(range(znear, zfar)));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            }
            // A fragment function that reads `[[position]].z`: refused, then drawn in [0, 1].
            draw(encoder.set_render_pipeline_state(&position));
            draw(encoder.set_viewport(range(-1.0, 1.0)));
            refused(
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                "a fragment function that reads [[position]].z",
            );
            draw(encoder.set_viewport(range(0.0, 1.0)));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            // The last draw through the colored state again, past [0, 1].
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.set_viewport(range(-1.0, 1.0)));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let white = [1.0; 4];
            assert_eq!(
                read(&color, 4),
                texels(|_, _| white),
                "{name}: no depth attachment"
            );

            // A depth attachment, UNORM or float: refused.
            for (format, d, index) in [
                (PixelFormat::Depth16Unorm, &unorm, 4096),
                (PixelFormat::Depth32Float, &float, 4097),
            ] {
                let with_depth = state(name, &device, d);
                let mut zd = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
                zd.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
                zd.storage_mode = StorageMode::Shared;
                let depth = (device.new_texture(&zd, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let mut p = pass(&color, None);
                p.depth_attachment.texture = Some(depth.clone());
                p.depth_attachment.load_action = crate::LoadAction::Clear;
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&p))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(&with_depth));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.set_viewport(range(-1.0, 1.0)));
                refused(
                    encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0),
                    &format!("a {format:?} attachment"),
                );
                draw(encoder.set_viewport(range(0.0, 1.0)));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
            }
            println!("{name}: a depth range past [0, 1] drawn where nothing reads the depth");
        });
    }

    /// A pass with a visibility result buffer draws, keeps the buffer until its command buffer
    /// retires, and leaves its bytes as they were, as Metal's pass does where its encoder enables
    /// no mode: `Disabled` at any offset records nothing, and the pass takes the submission,
    /// barrier and pass one without the buffer takes, as no command of an encoder that enables no
    /// mode reaches the buffer.
    #[test]
    fn every_device_keeps_a_pass_s_visibility_buffer_and_leaves_its_bytes() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("visibility_buffer", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let visibility = buffers.of(&device, &[0xaa; 16]);
            // Another buffer over the same bytes, read once the test's handle of the pass's is
            // gone.
            let bytes = (device.new_buffer(visibility.block(), visibility.offset(), 16, None))
                .expect("a buffer");
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            // The upload that moves the new target to its home layout, in a submission apart.
            let first = queue.command_buffer().expect("a command buffer");
            (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            run(name, &first);
            let counters = device.counters();
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // The whole target in blue, in a pass with the buffer given or none.
            let encode = |buffer: Option<&Buffer>| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut d = pass(&color, None);
                d.visibility_result_buffer = buffer.cloned();
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_visibility_result_mode(VisibilityResultMode::Disabled, 8));
                draw(encoder.set_visibility_result_mode(VisibilityResultMode::Disabled, 1 << 40));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                encoder.end_encoding();
                command_buffer
            };
            settled(&device);
            let before = counters.metrics();
            run(name, &encode(None));
            let without = (before, counters.metrics());
            settled(&device);
            let before = counters.metrics();
            let command_buffer = encode(Some(&visibility));
            let held = counters.gauges().buffers;
            drop(visibility);
            assert_eq!(
                counters.gauges().buffers,
                held,
                "{name}: the command buffer keeps the visibility result buffer"
            );
            run(name, &command_buffer);
            let with = (before, counters.metrics());
            drop(command_buffer);
            within("the visibility result buffer's release", || {
                counters.gauges().buffers == held - 1
            });
            let [without, with] = [without, with].map(|(before, after)| {
                (
                    after.submissions - before.submissions,
                    after.barriers - before.barriers,
                    after.passes - before.passes,
                    after.bytes_copied - before.bytes_copied,
                )
            });
            assert_eq!(
                with, without,
                "{name}: submissions, barriers, passes and bytes copied, with the buffer and without"
            );
            let contents = bytes.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, 16 bytes long, and no GPU work uses it.
            let kept = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 16) };
            assert_eq!(
                kept, [0xaa; 16],
                "{name}: the visibility result buffer's bytes"
            );
            assert_eq!(read(&color, 4), texels(|_, _| BLUE), "{name}: the texels");
            println!("{name}: the visibility result buffer kept and its bytes as they were");
        });
    }

    /// Direct and indirect draws share an index binding. Change just its offset, its type,
    /// then its buffer. Each column exposes the indices fetched by that draw.
    #[test]
    fn every_device_binds_only_changed_indices_within_an_encoder() {
        use crate::buffer::BufferObject;

        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("index_binds", |name, _, device| {
            let state = state(name, &device, &d);
            // Each block fills a Shared allocation, so both start at byte zero
            // in different Vulkan buffers.
            let block_len = MemoryClass::Shared.block_len();
            let mut buffers = Buffers::sized(&device, block_len);
            let mut other = Buffers::sized(&device, block_len);
            // At byte 0, three u16 indices draw blue. At byte 8, u16 reads [0, 0, 1]
            // (degenerate) and u32 reads [0, 1, 2] (the upper half in green).
            let first = [3, 0, 4, 0, 5, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0];
            let a = buffers.of(&device, &first);
            let b = other.of(&device, &[0, 0, 6, 7, 8].map(u32::to_le_bytes).concat());
            let args = buffers.of(&device, &[3, 1, 0, 0, 0].map(u32::to_le_bytes).concat());
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let triangle = PrimitiveType::Triangle;
            let blue = IndexBuffer {
                buffer: &a,
                offset: 0,
                index_type: IndexType::UInt16,
            };
            let empty = IndexBuffer { offset: 8, ..blue };
            let green = IndexBuffer {
                index_type: IndexType::UInt32,
                ..empty
            };
            let white = IndexBuffer {
                buffer: &b,
                ..green
            };
            let (green_handle, green_base) = green.buffer.device_range();
            let (white_handle, white_base) = white.buffer.device_range();
            assert_ne!(green_handle, white_handle, "{name}: index buffer handles");
            assert_eq!(
                green_base + green.offset,
                white_base + white.offset,
                "{name}: resolved index offsets"
            );
            let mut pass = pass(&color, None);
            for y in [0, SIDE / 2] {
                let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                let columns = [blue, blue, empty, green, white, white, blue, blue];
                for (x, indices) in columns.into_iter().enumerate() {
                    encoder.set_scissor_rect(ScissorRect {
                        x: x as u64,
                        y: u64::from(y),
                        width: 1,
                        height: u64::from(SIDE / 2),
                    });
                    if x == 1 {
                        // A hidden point switches pipelines between the two indexed triangles.
                        draw(encoder.draw_primitives(PrimitiveType::Point, 0, 1, 1, 0));
                    }
                    if x.is_multiple_of(2) {
                        draw(encoder.draw_indexed_primitives(triangle, 3, indices, 1, 0, 0));
                    } else {
                        draw(encoder.draw_indexed_primitives_indirect(triangle, indices, &args, 0));
                    }
                }
                assert_eq!(
                    encoder.index_binds,
                    if y == 0 { 5 } else { 4 },
                    "{name}: eight indexed draws at y={y}"
                );
                encoder.end_encoding();
                pass.color_attachments[0].load_action = crate::LoadAction::Load;
            }
            run(name, &cb);
            let want = texels(|x, y| match x {
                3 if y < SIDE / 2 => GREEN,
                2 | 3 => BLACK,
                4 | 5 => WHITE,
                _ => BLUE,
            });
            assert_eq!(read(&color, 4), want, "{name}: the RGBA bytes");
        });
    }

    #[cfg(all(feature = "experimental-gpu-tests", m2v_cpu_icd))]
    #[test]
    fn every_device_reuses_index_bindings_across_render_passes() {
        use metal2vulkan::metal::BlendFactor;

        let library = examples().expect("the runtime examples fixture");
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut tinted = plain.clone();
        let attachment = tinted.color_attachments[0].as_mut().expect("color zero");
        attachment.blending_enabled = true;
        attachment.source_rgb_blend_factor = BlendFactor::BlendColor;
        each_device("index_bindings_across_passes", |name, _, device| {
            let plain = state(name, &device, &plain);
            let tinted = state(name, &device, &tinted);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let indices = buffers.of(&device, &[6, 0, 7, 0, 8, 0, 3, 0, 4, 0, 5, 0]);
            let queue = device.new_command_queue(2).expect("a queue");
            let render = |rows_per_segment: u32| {
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let mut pass = pass(&color, None);
                let mut binds = 0;
                let cb = queue.command_buffer().expect("a command buffer");
                let event = device.new_event().expect("an event");
                for y in 0..SIDE {
                    if y > 0 && y.is_multiple_of(rows_per_segment) {
                        cb.encode_signal_event(&event, u64::from(y)).expect("a signal");
                    }
                    let mut encoder = cb.render_command_encoder(&pass).expect("a render encoder");
                    encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                    encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                    encoder.set_blend_color(0.0, 0.0, 1.0, 1.0);
                    let index = IndexBuffer {
                        buffer: &indices,
                        offset: if (2..6).contains(&y) { 6 } else { 0 },
                        index_type: IndexType::UInt16,
                    };
                    for (half, pipeline) in [&plain, &tinted].into_iter().enumerate() {
                        encoder.set_render_pipeline_state(pipeline).unwrap();
                        encoder.set_scissor_rect(ScissorRect {
                            x: half as u64 * u64::from(SIDE / 2),
                            y: u64::from(y),
                            width: u64::from(SIDE / 2),
                            height: 1,
                        });
                        encoder
                            .draw_indexed_primitives(PrimitiveType::Triangle, 3, index, 1, 0, 0)
                            .unwrap();
                    }
                    let expected = usize::from(y.is_multiple_of(rows_per_segment) || matches!(y, 2 | 6));
                    assert_eq!(encoder.index_binds, expected, "{name}: row {y}");
                    binds += encoder.index_binds;
                    encoder.end_encoding();
                    pass.color_attachments[0].load_action = crate::LoadAction::Load;
                }
                run(name, &cb);
                (binds, read(&color, 4))
            };
            // A fresh Vulkan command buffer per row forces the reference bind.
            let (before, reference) = render(1);
            let (after, pixels) = render(4);
            assert_eq!((before, after), (8, 4), "{name}: index buffer binds");
            assert_eq!(pixels, reference, "{name}: RGBA against fresh bindings");
            let expected = texels(|x, y| {
                if x < SIDE / 2 && !(2..6).contains(&y) {
                    WHITE
                } else {
                    BLUE
                }
            });
            assert_eq!(pixels, expected, "{name}: RGBA bytes");
        });
    }

    /// An indexed draw's index buffer and an indexed indirect draw's, each the one holder of a
    /// Shared block of its own, both dropped once encoded and before the commit: the command
    /// buffer keeps each, and so its block, until it retires, as Metal's command buffer retains
    /// what its draws use. Blocks of the same length taken after the drops land elsewhere, and
    /// their indices, which would draw the top half green, are never read: the target is blue in
    /// its left half, the direct draw's, and white in its right, the indirect one's. Neither
    /// block is back in the pool before the command buffer retires, and both are once it has.
    #[test]
    fn every_device_keeps_index_buffers_dropped_before_the_commit_until_their_draws_retire() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("index_buffers_kept", |name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            // Index count 3, one instance, index start 0, base vertex 0, base instance 0.
            let words = [3u32, 1, 0, 0, 0];
            let arguments = buffers.of(&device, &words.map(u32::to_le_bytes).concat());
            // Four 16-bit indices in a Shared block of their own, the buffer its one holder.
            let indices = |vertices: [u16; 4]| {
                let block = (device.take_block(MemoryClass::Shared, 8)).expect("a Shared block");
                let buffer = (device.new_buffer(block.id, 0, 8, None)).expect("a buffer");
                let bytes = vertices.map(u16::to_le_bytes).concat();
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the 8 bytes lie in the buffer, which is alive, and no GPU work uses it.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), 8) };
                (buffer, block.id)
            };
            let (blue, white) = (indices([3, 4, 5, 0]), indices([6, 7, 8, 0]));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let indexed = |buffer| IndexBuffer {
                buffer,
                offset: 0,
                index_type: IndexType::UInt16,
            };
            let half = |x| ScissorRect {
                x,
                y: 0,
                width: u64::from(SIDE / 2),
                height: u64::from(SIDE),
            };
            let triangle = PrimitiveType::Triangle;
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            encoder.set_scissor_rect(half(0));
            draw(encoder.draw_indexed_primitives(triangle, 3, indexed(&blue.0), 1, 0, 0));
            encoder.set_scissor_rect(half(u64::from(SIDE / 2)));
            draw(encoder.draw_indexed_primitives_indirect(
                triangle,
                indexed(&white.0),
                &arguments,
                0,
            ));
            encoder.end_encoding();
            let ids = [blue.1, white.1];
            drop((blue, white));
            let pool = &device.core().pool;
            let early = ids.map(|id| pool.holds(id));
            let decoys = [[0, 1, 2, 0]; 2].map(indices);
            run(name, &command_buffer);
            let want = texels(|x, _| if x < SIDE / 2 { BLUE } else { WHITE });
            assert_eq!(read(&color, 4), want, "{name}: the texels");
            assert_eq!(
                early, [false; 2],
                "{name}: the index buffers' blocks back in the pool before their command buffer \
                 retired"
            );
            for id in ids {
                within("an index buffer's block's return", || pool.holds(id));
            }
            drop(decoys);
            println!("{name}: both index buffers kept to the retirement, their own indices drawn");
        });
    }
    /// Four samples: a white triangle over the lower-left half of a `SIDE` square
    /// `Type2DMultisample` `RGBA8Unorm` target of 4 samples, cleared to black, through a state of
    /// `rasterSampleCount` 4, stored, then each pixel's samples read by `psc_read_samples`
    /// (`texture2d_ms` read, one bit a sample above half white). Every pixel above the diagonal is
    /// all four samples, every pixel below it none, and each on it the samples Metal's 4x
    /// positions put below the edge, (0.125, 0.625) and (0.625, 0.875): samples 2 and 3, as
    /// Vulkan's standard locations are Metal's and the floor requires them
    /// (`standardSampleLocations`).
    /// A state of one sample drawn in the pass is `DrawKind::AttachmentFormats`, and a pass of a
    /// 4-sample and a 1-sample attachment `RenderPassKind::SampleCounts`.
    #[test]
    fn every_device_draws_four_samples_where_metal_places_them() {
        let (Some(library), Some(kernels)) = (
            examples(),
            library(&engine_dir().join("psc_sample_coverage.ll")),
        ) else {
            return;
        };
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.raster_sample_count = 4;
        let one = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("draw_four_samples", |name, _, device| {
            assert!(
                device.supports_texture_sample_count(4),
                "{name}: Vulkan requires 4"
            );
            assert!(
                device.supports_texture_sample_count(1),
                "{name}: Vulkan requires 1"
            );
            for count in [0, 3, 8, 16] {
                assert!(
                    !device.supports_texture_sample_count(count),
                    "{name}: {count}"
                );
            }
            (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let four = state(name, &device, &d);
            let single = state(name, &device, &one);
            let function = kernels.function("psc_read_samples").expect("the kernel");
            let kernel = (device.new_compute_pipeline_state(
                &crate::ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                )),
                |samplers| Ok(vec![0; samplers.len()]),
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut td = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::RGBA8Unorm,
                SIDE,
                SIDE,
            );
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            td.storage_mode = StorageMode::Private;
            let samples = (device.new_texture(&td, Some(1)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0]));
            let colors = buffers.of(&device, &floats(&WHITE.repeat(3)));
            let out = buffers.of(&device, &[0xffu8; 16 * SIDE as usize * 4]);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut p = pass(&samples, None);
            p.color_attachments[0].store_action = crate::StoreAction::Store;
            let mut encoder = (command_buffer.render_command_encoder(&p))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // A state of one sample does not draw into four.
            draw(encoder.set_render_pipeline_state(&single));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            match encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0) {
                Err(Error::Unsupported(Gap::Draw {
                    kind: DrawKind::AttachmentFormats,
                })) => {}
                other => panic!("{name}: a state of one sample: {other:?}"),
            }
            draw(encoder.set_render_pipeline_state(&four));
            encoder.set_cull_mode(CullMode::None);
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let mut compute = (command_buffer.compute_command_encoder(crate::DispatchType::Serial))
                .expect("an encoder");
            compute
                .set_compute_pipeline_state(&kernel)
                .expect("the state");
            compute.set_texture(Some(&samples), 0).expect("a texture");
            compute.set_buffer(Some(&out), 0, 1).expect("a buffer");
            (compute.dispatch_threadgroups([1, 1, 1], [SIDE, SIDE, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            compute.end_encoding();
            run(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds 16 rows of `SIDE` words at 16 words a row, which the
            // finished dispatch wrote and whose writes reach the host.
            let words = unsafe {
                std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 16 * SIDE as usize)
            };
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let got = words[(y * 16 + x) as usize];
                    let expected = match x.cmp(&y) {
                        std::cmp::Ordering::Less => 0b1111,
                        std::cmp::Ordering::Greater => 0,
                        std::cmp::Ordering::Equal => 0b1100,
                    };
                    assert_eq!(got, expected, "{name}: pixel ({x}, {y})'s samples");
                }
            }

            // A pass of a 4-sample and a 1-sample attachment.
            let flat = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut mixed = pass(&samples, None);
            mixed.color_attachments[1].texture = Some(flat.clone());
            let command_buffer = queue.command_buffer().expect("a command buffer");
            match command_buffer.render_command_encoder(&mixed) {
                Err(Error::Unsupported(Gap::RenderPass {
                    kind: crate::RenderPassKind::SampleCounts,
                })) => {}
                Err(error) => panic!("{name}: two sample counts: {error}"),
                Ok(_) => panic!("{name}: two sample counts made a pass"),
            }
            drop((samples, flat));
            println!("{name}: four samples drawn and read per sample");
        });
    }

    /// The sample count a fragment function reads: `spc_num_samples` returns `get_num_samples()`
    /// into an `R32Uint` `SIDE` square, cleared to 0 and covered by `ido_full`'s fullscreen
    /// triangle (the owned fixture `engine/ido_draw_order.ll`). Through a state of
    /// `rasterSampleCount` 1 every pixel of a 1-sample target holds 1, and through one of 4 every
    /// sample of a `Type2DMultisample` target of 4, each copied out by `ido_samples`, holds 4.
    /// Vulkan requires 4 samples of no integer format (`framebufferIntegerColorSampleCounts`): a
    /// device that renders none makes the state of 4 and draws only the one sample.
    #[test]
    fn every_device_draws_the_sample_count_of_its_state() {
        let (Some(counts), Some(order)) = (
            library(&engine_dir().join("spc_num_samples.ll")),
            library(&engine_dir().join("ido_draw_order.ll")),
        ) else {
            return;
        };
        let function = |library: &Library, name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let descriptor = |samples| {
            let mut d = RenderPipelineDescriptor::new(function(&order, "ido_full"));
            d.fragment = Some(function(&counts, "spc_num_samples"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Uint));
            d.raster_sample_count = samples;
            d
        };
        let (one, four) = (descriptor(1), descriptor(4));
        each_device("draw_sample_count", |name, _, device| {
            let one = state(name, &device, &one);
            let four = state(name, &device, &four);
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let flat = target(&device, PixelFormat::R32Uint, TextureUsage::RENDER_TARGET);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&flat, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&one));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let bytes = read(&flat, 4);
            let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                .map(|&word| u32::from_le_bytes(word))
                .collect();
            assert_eq!(words, [1; (SIDE * SIDE) as usize], "{name}: one sample");

            (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut td = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::R32Uint,
                SIDE,
                SIDE,
            );
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            td.storage_mode = StorageMode::Private;
            let samples = match device.new_texture(&td, Some(1)) {
                Ok(samples) => samples,
                Err(Error::Limit(crate::Limit::TextureSamples { .. })) => {
                    println!("{name}: one sample drawn; no 4-sample R32Uint target to draw four");
                    return;
                }
                Err(error) => panic!("{name}: {error}"),
            };
            let function = order.function("ido_samples").expect("the kernel");
            let kernel = (device.new_compute_pipeline_state(
                &crate::ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                )),
                |samplers| Ok(vec![0; samplers.len()]),
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let out = buffers.of(&device, &[0xffu8; 4 * 4 * (SIDE * SIDE) as usize]);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&samples, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&four));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let mut compute = (command_buffer.compute_command_encoder(crate::DispatchType::Serial))
                .expect("an encoder");
            compute
                .set_compute_pipeline_state(&kernel)
                .expect("the state");
            compute.set_texture(Some(&samples), 0).expect("a texture");
            compute.set_buffer(Some(&out), 0, 0).expect("a buffer");
            (compute.dispatch_threadgroups([1, 1, 1], [SIDE, SIDE, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            compute.end_encoding();
            run(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds four words for each of the `SIDE` square's pixels, which
            // the finished dispatch wrote and whose writes reach the host.
            let words = unsafe {
                std::slice::from_raw_parts(
                    contents.as_ptr().cast::<u32>(),
                    4 * (SIDE * SIDE) as usize,
                )
            };
            assert_eq!(
                words,
                [4; 4 * (SIDE * SIDE) as usize],
                "{name}: four samples"
            );
            drop(samples);
            println!("{name}: each state drew its own sample count");
        });
    }

    /// A descriptor's private sample mask keeps only its samples' colours, as Metal ANDs it with
    /// the coverage (`GraphicsState::sample_mask`): `spc_num_samples` returns the sample count
    /// into an `R32Uint` `SIDE` square cleared to 0, covered by `ido_full`'s fullscreen triangle.
    /// At one sample the state of a mask of 0 leaves every pixel at its clear, where the state of
    /// the same functions without a mask, made first on the same device, draws 1: a mask is part
    /// of the content, so neither state's pipeline serves the other. At 4 samples a mask of
    /// `0b0101` writes samples 0 and 2 alone, each copied out by `ido_samples`.
    #[test]
    fn every_device_keeps_only_the_samples_of_a_private_sample_mask() {
        let (Some(counts), Some(order)) = (
            library(&engine_dir().join("spc_num_samples.ll")),
            library(&engine_dir().join("ido_draw_order.ll")),
        ) else {
            return;
        };
        let function = |library: &Library, name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let descriptor = |samples, mask| {
            let mut d = RenderPipelineDescriptor::new(function(&order, "ido_full"));
            d.fragment = Some(function(&counts, "spc_num_samples"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Uint));
            d.raster_sample_count = samples;
            d.private.sample_mask = mask;
            d
        };
        let (unmasked, masked, odd) = (
            descriptor(1, u64::MAX),
            descriptor(1, 0),
            descriptor(4, 0b0101),
        );
        each_device("private_sample_mask", |name, _, device| {
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(4).expect("a queue");
            for (d, expected) in [(&unmasked, 1), (&masked, 0)] {
                let made = state(name, &device, d);
                let flat = target(&device, PixelFormat::R32Uint, TextureUsage::RENDER_TARGET);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&flat, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(encoder.set_render_pipeline_state(&made));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let bytes = read(&flat, 4);
                let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                    .map(|&word| u32::from_le_bytes(word))
                    .collect();
                let mask = d.private.sample_mask;
                assert_eq!(
                    words,
                    [expected; (SIDE * SIDE) as usize],
                    "{name}: one sample under the mask {mask:#x}"
                );
            }

            (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut td = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::R32Uint,
                SIDE,
                SIDE,
            );
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            td.storage_mode = StorageMode::Private;
            let samples = match device.new_texture(&td, Some(1)) {
                Ok(samples) => samples,
                Err(Error::Limit(crate::Limit::TextureSamples { .. })) => {
                    println!("{name}: one sample masked; no 4-sample R32Uint target to mask four");
                    return;
                }
                Err(error) => panic!("{name}: {error}"),
            };
            let four = state(name, &device, &odd);
            let function = order.function("ido_samples").expect("the kernel");
            let kernel = (device.new_compute_pipeline_state(
                &crate::ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                )),
                |samplers| Ok(vec![0; samplers.len()]),
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let out = buffers.of(&device, &[0xffu8; 4 * 4 * (SIDE * SIDE) as usize]);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&samples, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&four));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let mut compute = (command_buffer.compute_command_encoder(crate::DispatchType::Serial))
                .expect("an encoder");
            compute
                .set_compute_pipeline_state(&kernel)
                .expect("the state");
            compute.set_texture(Some(&samples), 0).expect("a texture");
            compute.set_buffer(Some(&out), 0, 0).expect("a buffer");
            (compute.dispatch_threadgroups([1, 1, 1], [SIDE, SIDE, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            compute.end_encoding();
            run(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds four words for each of the `SIDE` square's pixels, which
            // the finished dispatch wrote and whose writes reach the host.
            let words = unsafe {
                std::slice::from_raw_parts(
                    contents.as_ptr().cast::<u32>(),
                    4 * (SIDE * SIDE) as usize,
                )
            };
            for (pixel, got) in words.chunks(4).enumerate() {
                assert_eq!(got, [4, 0, 4, 0], "{name}: pixel {pixel}'s samples");
            }
            drop(samples);
            println!("{name}: each mask kept its own samples");
        });
    }
}
