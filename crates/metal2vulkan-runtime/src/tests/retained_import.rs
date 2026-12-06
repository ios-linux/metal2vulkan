//! A copied image over imported host memory across two uninterrupted segments of one batch.
use super::Building;
use crate::tests::command::on_device::each_device;
use crate::tests::draw::on_device::{
    descriptor, examples, pass, read, run, state, target, texels, vertices, Buffers, BLACK, GREEN,
    SIDE,
};
use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
use crate::{
    IndexClass, LoadAction, PixelFormat, PrimitiveType, StoreAction, TextureDescriptor,
    TexturePlace, TextureType, TextureUsage,
};
use std::sync::atomic::Ordering;

/// A full clear supplies the next segment's partial draw. A fill of one untouched pixel
/// between those passes requires a fresh upload from the backing buffer.
#[test]
fn a_partial_load_reuses_the_store_until_an_overlapping_write() {
    let Some(library) = examples() else {
        return;
    };
    let format = PixelFormat::RGBA8Unorm;
    let pipeline = descriptor(&library, "colored_fragment", format);
    each_device("retained import", |name, _, device| {
        let Some((_, alignment)) = device.core().imports.host.as_ref() else {
            println!("retained import: {name}: host memory import unavailable");
            return;
        };
        let row = u64::from(SIDE) * 4;
        let linear = device
            .minimum_linear_texture_alignment(format)
            .expect("alignment");
        let pitch = row.next_multiple_of(linear) + linear;
        let len = (pitch * u64::from(SIDE)).next_multiple_of(*alignment);
        let (pointer, mapping) = host_memory(len, *alignment);
        let (release, released) = releasing();
        // SAFETY: the allocation stays live until the import releases it below.
        let (block, _) =
            unsafe { device.import_host_memory(pointer, len, release) }.expect("import");
        let backing = device.new_buffer(block.id, 0, len, None).expect("backing");
        let index = IndexClass::Texture.range().start;
        device
            .grant_indices(IndexClass::Texture, index, 1)
            .expect("texture index");
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET;
        let color = backing
            .new_texture(&d, Some(index), 0, pitch)
            .expect("imported target");
        let snapshot = target(&device, format, TextureUsage::RENDER_TARGET);
        let state = state(name, &device, &pipeline);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let queue = device.new_command_queue(4).expect("queue");
        let mut clear = pass(&color, None);
        clear.color_attachments[0].store_action = StoreAction::Store;
        let mut load = pass(&color, None);
        load.color_attachments[0].load_action = LoadAction::Load;
        load.color_attachments[0].store_action = StoreAction::Store;
        let counters = device.counters();
        for overwrite in [false, true] {
            let before = counters.metrics();
            let cb = queue.command_buffer().expect("command buffer");
            cb.render_command_encoder(&clear)
                .expect("clear")
                .end_encoding();
            if overwrite {
                let at = u64::from(SIDE - 1) * pitch;
                let mut blit = cb.blit_command_encoder().expect("blit");
                blit.fill_buffer(&backing, at..at + 4, 0x63)
                    .expect("overwrite one pixel");
                blit.end_encoding();
            }
            // Use the recorder's real boundary without an event or a second commit, so the
            // positive case reaches the batch's retention check regardless of queue timing.
            cb.building(Building::split)
                .expect("end the producer segment");
            let mut draw = cb.render_command_encoder(&load).expect("load");
            draw.set_render_pipeline_state(&state).expect("pipeline");
            draw.set_vertex_buffer(Some(&positions), 0, 0)
                .expect("positions");
            draw.set_vertex_buffer(Some(&colors), 0, 1).expect("colors");
            draw.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                .expect("top half");
            draw.end_encoding();
            let mut blit = cb.blit_command_encoder().expect("snapshot encoder");
            let origin = TexturePlace::default();
            blit.copy_from_texture(&color, origin, [SIDE, SIDE, 1], &snapshot, origin)
                .expect("snapshot of the loaded image");
            blit.end_encoding();
            run(name, &cb);
            let after = counters.metrics();
            assert_eq!(
                after.retained_import_hits - before.retained_import_hits,
                u64::from(!overwrite),
                "{name}: retention after overwrite={overwrite}"
            );
            assert_eq!(
                after.over_copies_imported_in - before.over_copies_imported_in,
                u64::from(overwrite),
                "{name}: uploads after overwrite={overwrite}"
            );
            let mut pixels = texels(|_, y| if y < SIDE / 2 { GREEN } else { BLACK });
            if overwrite {
                let at = (u64::from(SIDE - 1) * row) as usize;
                pixels[at..at + 4].fill(0x63);
            }
            assert_eq!(
                read(&snapshot, 4),
                pixels,
                "{name}: image after overwrite={overwrite}"
            );
            // host_memory initializes every byte to its offset times seven.
            let mut expected: Vec<_> = (0..len).map(|at| (at * 7) as u8).collect();
            for (y, texels) in pixels.chunks_exact(row as usize).enumerate() {
                let at = y * pitch as usize;
                expected[at..at + texels.len()].copy_from_slice(texels);
            }
            // SAFETY: the allocation covers len initialized bytes and the submission completed.
            let bytes = unsafe { std::slice::from_raw_parts(pointer.as_ptr(), len as usize) };
            assert_eq!(
                bytes, expected,
                "{name}: backing after overwrite={overwrite}"
            );
        }
        drop((clear, load, color, backing, block, queue));
        wait_until(&device, "host import release", || {
            released.load(Ordering::SeqCst)
        });
        free(mapping);
    });
}

/// A discard load can skip the imported bytes only when it covers the entire color image.
#[cfg(m2v_cpu_icd)]
#[test]
fn discard_load_skips_only_the_full_import() {
    const WIDTH: u32 = 64;
    let library = examples().expect("runtime_examples.ll on the CPU ICD lane");
    let format = PixelFormat::RGBA8Unorm;
    let pipeline = descriptor(&library, "colored_fragment", format);
    each_device("discard import", |name, _, device| {
        let (_, alignment) = device.core().imports.host.as_ref().expect("host import");
        let row = u64::from(WIDTH) * 4;
        let linear = device
            .minimum_linear_texture_alignment(format)
            .expect("alignment");
        let pitch = row.next_multiple_of(linear) + linear;
        let len = (pitch * u64::from(SIDE)).next_multiple_of(*alignment);
        let (pointer, mapping) = host_memory(len, *alignment);
        let (release, released) = releasing();
        // SAFETY: the allocation stays live until the import releases it below.
        let (block, _) =
            unsafe { device.import_host_memory(pointer, len, release) }.expect("import");
        let backing = device.new_buffer(block.id, 0, len, None).expect("backing");
        let index = IndexClass::Texture.range().start;
        device
            .grant_indices(IndexClass::Texture, index, 1)
            .expect("texture index");
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, SIDE);
        d.usage = TextureUsage::RENDER_TARGET;
        let color = backing
            .new_texture(&d, Some(index), 0, pitch)
            .expect("target");
        let state = state(name, &device, &pipeline);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let queue = device.new_command_queue(4).expect("queue");
        let mut discard = pass(&color, None);
        discard.color_attachments[0].load_action = LoadAction::DontCare;
        discard.color_attachments[0].store_action = StoreAction::Store;
        let mut expected: Vec<_> = (0..len).map(|at| (at * 7) as u8).collect();
        for width in [32, WIDTH] {
            discard.render_target_width = width;
            let before = device.counters().metrics();
            let cb = queue.command_buffer().expect("command buffer");
            let mut draw = cb.render_command_encoder(&discard).expect("discard");
            draw.set_render_pipeline_state(&state).expect("pipeline");
            draw.set_vertex_buffer(Some(&positions), 0, 0)
                .expect("positions");
            draw.set_vertex_buffer(Some(&colors), 0, 1).expect("colors");
            draw.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)
                .expect("blue");
            draw.end_encoding();
            run(name, &cb);
            let after = device.counters().metrics();
            assert_eq!(
                after.over_copy_in_elided - before.over_copy_in_elided,
                u64::from(width == WIDTH),
                "{name}: elided at width {width}"
            );
            assert_eq!(
                after.over_copies_imported_in - before.over_copies_imported_in,
                u64::from(width != WIDTH),
                "{name}: uploads at width {width}"
            );
            for y in 0..u64::from(SIDE) {
                let start = (y * pitch) as usize;
                for pixel in expected[start..start + width as usize * 4].chunks_exact_mut(4) {
                    pixel.copy_from_slice(&[0, 0, 255, 255]);
                }
            }
            // SAFETY: all len bytes were initialized and the GPU has completed its write.
            let bytes = unsafe { std::slice::from_raw_parts(pointer.as_ptr(), len as usize) };
            assert_eq!(bytes, expected, "{name}: imported bytes at width {width}");
        }
        drop((discard, color, backing, block, queue));
        wait_until(&device, "host import release", || {
            released.load(Ordering::SeqCst)
        });
        free(mapping);
    });
}

/// Both blit entry points preserve row padding. A partial write needs the rest of the
/// destination, and a read earlier in the segment needs the upload even before a whole write.
#[cfg(m2v_cpu_icd)]
#[test]
fn only_a_first_whole_blit_skips_the_import() {
    const WIDTH: u32 = 64;
    let format = PixelFormat::RGBA8Unorm;
    each_device("blit import", |name, _, device| {
        let (_, alignment) = device.core().imports.host.as_ref().expect("host import");
        let row = u64::from(WIDTH) * 4;
        let linear = device
            .minimum_linear_texture_alignment(format)
            .expect("alignment");
        let pitch = row.next_multiple_of(linear) + linear;
        let len = (pitch * u64::from(SIDE)).next_multiple_of(*alignment);
        let (pointer, mapping) = host_memory(len, *alignment);
        let (release, released) = releasing();
        // SAFETY: the mapping stays live until the imported block releases it below.
        let (block, _) =
            unsafe { device.import_host_memory(pointer, len, release) }.expect("import");
        let backing = device.new_buffer(block.id, 0, len, None).expect("backing");
        let index = IndexClass::Texture.range().start;
        device
            .grant_indices(IndexClass::Texture, index, 1)
            .expect("texture index");
        let mut desc = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, SIDE);
        desc.usage = TextureUsage::RENDER_TARGET;
        let dest = backing
            .new_texture(&desc, Some(index), 0, pitch)
            .expect("target");
        desc.storage_mode = crate::StorageMode::Shared;
        let source_image = device.new_texture_for_views(&desc).expect("source image");
        let queue = device.new_command_queue(4).expect("queue");
        let mut buffers = Buffers::new(&device);
        let origin = TexturePlace::default();
        let layout = crate::BufferLayout {
            bytes_per_row: row,
            ..Default::default()
        };
        let packed = (row * u64::from(SIDE)) as usize;
        let snapshot = buffers.of(&device, &vec![0; packed]);
        let mut expected: Vec<_> = (0..len).map(|at| (at * 7) as u8).collect();
        for from_image in [false, true] {
            for (width, prior_read) in [(WIDTH / 2, false), (WIDTH, false), (WIDTH, true)] {
                let seed = width as u8 + 73 * u8::from(from_image) + u8::from(prior_read);
                let pattern: Vec<_> = (0..packed).map(|i| (i as u8).wrapping_add(seed)).collect();
                let source = buffers.of(&device, &pattern);
                let size = [width, SIDE, 1];
                let whole = [WIDTH, SIDE, 1];
                if from_image {
                    source_image
                        .replace_region(
                            crate::Region {
                                origin: [0; 3],
                                size: whole,
                            },
                            0,
                            0,
                            crate::HostBytes::from(pattern.as_slice()),
                            row,
                            packed as u64,
                        )
                        .expect("source pixels");
                }
                if prior_read {
                    // Change a host byte after the previous submission so its old image cannot
                    // accidentally satisfy the readback.
                    expected[0] ^= 0xff;
                    // SAFETY: the previous submission completed and the mapping is live.
                    unsafe { pointer.as_ptr().write(expected[0]) };
                }
                let before = device.counters().metrics();
                let cb = queue.command_buffer().expect("command buffer");
                let mut blit = cb.blit_command_encoder().expect("blit");
                if prior_read {
                    blit.copy_from_texture_to_buffer(&dest, origin, whole, &snapshot, layout)
                        .expect("read destination before overwrite");
                }
                if from_image {
                    blit.copy_from_texture(&source_image, origin, size, &dest, origin)
                        .expect("copy image");
                } else {
                    blit.copy_from_buffer(&source, layout, size, &dest, origin)
                        .expect("copy buffer");
                }
                blit.end_encoding();
                run(name, &cb);
                let after = device.counters().metrics();
                let skipped = width == WIDTH && !prior_read;
                assert_eq!(
                    after.over_copy_in_elided - before.over_copy_in_elided,
                    u64::from(skipped)
                );
                assert_eq!(
                    after.over_copies_imported_in - before.over_copies_imported_in,
                    u64::from(!skipped)
                );
                // SAFETY: both buffers are live, initialized and idle after completion.
                let saved = unsafe {
                    std::slice::from_raw_parts(
                        snapshot.contents().expect("snapshot").as_ptr(),
                        packed,
                    )
                };
                for y in 0..SIDE as usize {
                    let dst = y * pitch as usize;
                    let src = y * row as usize;
                    if prior_read {
                        assert_eq!(
                            &saved[src..src + row as usize],
                            &expected[dst..dst + row as usize]
                        );
                    }
                    let bytes = width as usize * 4;
                    expected[dst..dst + bytes].copy_from_slice(&pattern[src..src + bytes]);
                }
                // SAFETY: all len bytes of the imported mapping are initialized and idle.
                let actual = unsafe { std::slice::from_raw_parts(pointer.as_ptr(), len as usize) };
                assert_eq!(
                    actual, expected,
                    "{name}: image={from_image}, width={width}, prior={prior_read}"
                );
            }
        }
        drop((dest, backing, block, queue));
        wait_until(&device, "host import release", || {
            released.load(Ordering::SeqCst)
        });
        free(mapping);
    });
}

/// A full-extent Clear pass on an imported HostMemory color target still elides its leading
/// buffer-to-image upload when a stencil attachment is bound (common in Skia/Compose clip passes).
#[cfg(m2v_cpu_icd)]
#[test]
fn stencil_attached_full_clear_skips_the_import() {
    let format = PixelFormat::RGBA8Unorm;
    each_device("stencil clear import", |name, _, device| {
        let (_, alignment) = device.core().imports.host.as_ref().expect("host import");
        let row = u64::from(SIDE) * 4;
        let linear = device
            .minimum_linear_texture_alignment(format)
            .expect("alignment");
        let pitch = row.next_multiple_of(linear) + linear;
        let len = (pitch * u64::from(SIDE)).next_multiple_of(*alignment);
        let (pointer, mapping) = host_memory(len, *alignment);
        let (release, released) = releasing();
        // SAFETY: the allocation stays live until the import releases it below.
        let (block, _) =
            unsafe { device.import_host_memory(pointer, len, release) }.expect("import");
        let backing = device.new_buffer(block.id, 0, len, None).expect("backing");
        let index = IndexClass::Texture.range().start;
        device
            .grant_indices(IndexClass::Texture, index, 1)
            .expect("texture index");
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET;
        let color = backing
            .new_texture(&d, Some(index), 0, pitch)
            .expect("color target");
        let stencil = target(&device, PixelFormat::Stencil8, TextureUsage::RENDER_TARGET);
        let queue = device.new_command_queue(4).expect("queue");
        let mut clear_pass = pass(&color, Some(&stencil));
        clear_pass.color_attachments[0].load_action = LoadAction::Clear;
        clear_pass.color_attachments[0].store_action = StoreAction::Store;
        clear_pass.color_attachments[0].clear_color = crate::ClearColor {
            red: 0.0,
            green: 1.0,
            blue: 0.0,
            alpha: 1.0,
        };
        clear_pass.stencil_attachment.load_action = LoadAction::Clear;
        clear_pass.stencil_attachment.store_action = StoreAction::DontCare;
        let before = device.counters().metrics();
        let cb = queue.command_buffer().expect("command buffer");
        let encoder = cb.render_command_encoder(&clear_pass).expect("render encoder");
        encoder.end_encoding();
        run(name, &cb);
        let after = device.counters().metrics();
        assert_eq!(
            after.over_copy_in_elided - before.over_copy_in_elided,
            1,
            "{name}: stencil-attached full clear should elide leading import upload"
        );
        assert_eq!(
            after.over_copies_imported_in - before.over_copies_imported_in,
            0,
            "{name}: stencil-attached full clear should not upload stale host pixels"
        );
        let mut expected: Vec<_> = (0..len).map(|at| (at * 7) as u8).collect();
        for y in 0..u64::from(SIDE) {
            let start = (y * pitch) as usize;
            for pixel in expected[start..start + SIDE as usize * 4].chunks_exact_mut(4) {
                pixel.copy_from_slice(&[0, 255, 0, 255]);
            }
        }
        // SAFETY: all len bytes were initialized and the GPU has completed its write.
        let bytes = unsafe { std::slice::from_raw_parts(pointer.as_ptr(), len as usize) };
        assert_eq!(bytes, expected, "{name}: cleared RGBA pixels with row padding preserved");
        drop((clear_pass, stencil, color, backing, block, queue));
        wait_until(&device, "host import release", || {
            released.load(Ordering::SeqCst)
        });
        free(mapping);
    });
}
