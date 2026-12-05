//! Default-off diagnostics for external images and textures over buffers.

use crate::counters::{OverCause, OverCopyKind};
use crate::device::lock;
use crate::memory::Own;
use ash::vk;
use std::ffi::{CStr, CString};
use std::fmt::Write as _;
use std::sync::Mutex;

pub(crate) fn log_capabilities(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    listed: &[vk::ExtensionProperties],
    enabled: &[CString],
    (api_version, driver_version): (u32, u32),
) {
    let advertised = |name: &CStr| {
        listed
            .iter()
            .any(|ext| ext.extension_name_as_c_str().is_ok_and(|ext| ext == name))
    };
    let mut line = format!(
        "{{\"event\":\"mtlvk_surface_capabilities\",\"pid\":{},\"api_version\":{},\"driver_version\":{},\"extensions\":{{",
        std::process::id(),
        api_version,
        driver_version,
    );
    let names = [
        c"VK_EXT_external_memory_host",
        c"VK_KHR_external_memory_fd",
        c"VK_EXT_external_memory_dma_buf",
        c"VK_EXT_image_drm_format_modifier",
        c"VK_KHR_external_memory",
        c"VK_EXT_queue_family_foreign",
    ];
    for (i, name) in names.into_iter().enumerate() {
        if i != 0 {
            line.push(',');
        }
        let active = enabled.iter().any(|ext| ext.as_c_str() == name);
        let _ = write!(
            line,
            "\"{}\":{{\"advertised\":{},\"enabled\":{active}}}",
            name.to_string_lossy(),
            advertised(name),
        );
    }

    type U = vk::ImageUsageFlags;
    type H = vk::ExternalMemoryHandleTypeFlags;
    let transfer = U::TRANSFER_SRC | U::TRANSFER_DST;
    line.push_str("},\"formats\":[");
    let fd = advertised(c"VK_KHR_external_memory_fd");
    let dma = fd && advertised(c"VK_EXT_external_memory_dma_buf");
    let drm = advertised(c"VK_EXT_image_drm_format_modifier");
    for (i, (name, format)) in [
        ("B8G8R8A8_UNORM", vk::Format::B8G8R8A8_UNORM),
        ("R8G8B8A8_UNORM", vk::Format::R8G8B8A8_UNORM),
    ]
    .into_iter()
    .enumerate()
    {
        if i != 0 {
            line.push(',');
        }
        // SAFETY: the physical device belongs to this Vulkan 1.3 instance.
        let features = unsafe { instance.get_physical_device_format_properties(physical, format) };
        let _ = write!(
            line,
            "{{\"format\":\"{name}\",\"linear_features\":{},\"optimal_features\":{},\"buffer_features\":{},\"external_images\":[",
            features.linear_tiling_features.as_raw(),
            features.optimal_tiling_features.as_raw(),
            features.buffer_features.as_raw(),
        );
        let mut first = true;
        for (handle, available, with_modifier) in [
            (H::DMA_BUF_EXT, dma, false),
            (H::OPAQUE_FD, fd, false),
            (H::DMA_BUF_EXT, dma && drm, true),
        ] {
            let tiling = if with_modifier {
                vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT
            } else {
                vk::ImageTiling::LINEAR
            };
            for usage in [
                U::COLOR_ATTACHMENT,
                U::SAMPLED,
                U::TRANSFER_SRC,
                U::TRANSFER_DST,
                transfer,
                U::COLOR_ATTACHMENT | transfer,
                U::SAMPLED | transfer,
                U::COLOR_ATTACHMENT | U::SAMPLED | transfer,
            ] {
                if !first {
                    line.push(',');
                }
                first = false;
                let _ = write!(
                    line,
                    "{{\"handle_bits\":{},\"tiling\":{},\"usage_bits\":{}",
                    handle.as_raw(),
                    tiling.as_raw(),
                    usage.as_raw(),
                );
                if !available {
                    line.push_str(",\"status\":\"extension_unavailable\"}");
                    continue;
                }
                let mut external =
                    vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
                let mut modifier = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
                    .drm_format_modifier(0) // DRM_FORMAT_MOD_LINEAR
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(format)
                    .ty(vk::ImageType::TYPE_2D)
                    .tiling(tiling)
                    .usage(usage)
                    .push_next(&mut external);
                if with_modifier {
                    info = info.push_next(&mut modifier);
                }
                let mut external_out = vk::ExternalImageFormatProperties::default();
                let mut out = vk::ImageFormatProperties2::default().push_next(&mut external_out);
                // SAFETY: as for the format-feature query. The physical device advertises the
                // extensions for the handle and optional modifier.
                let result = unsafe {
                    instance.get_physical_device_image_format_properties2(physical, &info, &mut out)
                };
                match result {
                    Ok(()) => {
                        let limits = out.image_format_properties;
                        let memory = external_out.external_memory_properties;
                        let _ = write!(
                            line,
                            ",\"status\":\"queried\",\"vk_result\":0,\"external_features\":{},\"compatible_handle_bits\":{},\"export_from_imported_handle_bits\":{},\"max_extent\":[{},{},{}],\"max_mip_levels\":{},\"max_array_layers\":{},\"sample_count_bits\":{},\"max_resource_size\":{}",
                            memory.external_memory_features.as_raw(),
                            memory.compatible_handle_types.as_raw(),
                            memory.export_from_imported_handle_types.as_raw(),
                            limits.max_extent.width,
                            limits.max_extent.height,
                            limits.max_extent.depth,
                            limits.max_mip_levels,
                            limits.max_array_layers,
                            limits.sample_counts.as_raw(),
                            limits.max_resource_size,
                        );
                    }
                    Err(error) => {
                        let _ = write!(
                            line,
                            ",\"status\":\"queried\",\"vk_result\":{}",
                            error.as_raw(),
                        );
                    }
                }
                line.push('}');
            }
        }
        line.push_str("]}");
    }
    line.push_str("]}");
    eprintln!("{line}");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImportKind {
    Owned,
    ManagedDeviceCopy,
    Imported(crate::ImportHandle),
    DedicatedExport,
    SurfaceImport,
    SurfaceExport,
}

impl ImportKind {
    pub(crate) fn of(own: Option<Own>, managed_copy: bool) -> Self {
        if managed_copy {
            return Self::ManagedDeviceCopy;
        }
        match own {
            None => Self::Owned,
            Some(Own::Import { handle, .. }) => Self::Imported(handle),
            Some(Own::Export { .. }) => Self::DedicatedExport,
            Some(Own::Surface { import: true, .. }) => Self::SurfaceImport,
            Some(Own::Surface { import: false, .. }) => Self::SurfaceExport,
            #[cfg(unix)]
            Some(Own::Sparse { .. } | Own::Chunk) => Self::Imported(crate::ImportHandle::DmaBufs),
        }
    }

    fn label(self) -> &'static str {
        use crate::ImportHandle as H;
        match self {
            Self::Owned => "owned",
            Self::ManagedDeviceCopy => "managed_device_copy",
            Self::Imported(H::HostMemory) => "host_pointer",
            Self::Imported(H::DmaBuf) => "dma_buf",
            Self::Imported(H::DmaBufs) => "dma_bufs",
            Self::Imported(H::D3d11Texture) => "d3d11_texture",
            Self::DedicatedExport => "dedicated_export",
            Self::SurfaceImport => "surface_import",
            Self::SurfaceExport => "surface_export",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Key {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: u32,
    pub(crate) usage_bits: u32,
    pub(crate) import: ImportKind,
    pub(crate) cause: Option<OverCause>,
}

impl Key {
    pub(crate) fn copied(kind: OverCopyKind, import: ImportKind) -> Self {
        Self {
            width: kind.width,
            height: kind.height,
            format: kind.pixel_format.as_raw(),
            usage_bits: kind.usage.as_raw(),
            import,
            cause: Some(kind.cause),
        }
    }
}

const ROWS: usize = 128;

#[derive(Default)]
struct Totals {
    textures_created: u64,
    copy_count: u64,
    copy_in_bytes: u64,
    imported_in_bytes: u64,
    copy_out_bytes: u64,
}

impl Totals {
    fn write(&self, line: &mut String) {
        let _ = write!(
            line,
            "\"textures_created\":{},\"copy_count\":{},\"copy_in_bytes\":{},\"imported_in_bytes\":{},\"copy_out_bytes\":{}",
            self.textures_created,
            self.copy_count,
            self.copy_in_bytes,
            self.imported_in_bytes,
            self.copy_out_bytes,
        );
    }
}

struct Table {
    rows: Vec<(Key, Totals)>,
    overflow: Totals,
    reported: bool,
}

pub(crate) struct SurfaceDiagnostics(Mutex<Table>);

impl Default for SurfaceDiagnostics {
    fn default() -> Self {
        Self(Mutex::new(Table {
            rows: Vec::with_capacity(ROWS),
            overflow: Totals::default(),
            reported: false,
        }))
    }
}

impl SurfaceDiagnostics {
    fn update(&self, key: Key, update: impl FnOnce(&mut Totals)) {
        let mut table = lock(&self.0);
        if let Some((_, totals)) = table.rows.iter_mut().find(|(row, _)| *row == key) {
            update(totals);
        } else if table.rows.len() < ROWS {
            let mut totals = Totals::default();
            update(&mut totals);
            table.rows.push((key, totals));
        } else {
            update(&mut table.overflow);
        }
    }

    pub(crate) fn created(&self, key: Key) {
        self.update(key, |row| row.textures_created += 1);
    }

    pub(crate) fn copied(&self, key: Key, bytes: u64, imported: bool, into: bool) {
        self.update(key, |row| {
            row.copy_count += 1;
            if into {
                row.copy_in_bytes += bytes;
                if imported {
                    row.imported_in_bytes += bytes;
                }
            } else {
                row.copy_out_bytes += bytes;
            }
        });
    }

    pub(crate) fn report(&self, final_report: bool) {
        let mut table = lock(&self.0);
        if table.reported {
            return;
        }
        table.reported = final_report;
        let mut line = format!(
            "{{\"event\":\"mtlvk_surface_over\",\"pid\":{},\"final\":{final_report},\"rows\":[",
            std::process::id(),
        );
        for (i, (key, totals)) in table.rows.iter().enumerate() {
            if i != 0 {
                line.push(',');
            }
            let _ = write!(
                line,
                "{{\"width\":{},\"height\":{},\"format\":{},\"usage_bits\":{},\"import_kind\":\"{}\",\"over_cause\":",
                key.width,
                key.height,
                key.format,
                key.usage_bits,
                key.import.label(),
            );
            match key.cause {
                Some(cause) => {
                    let _ = write!(line, "\"{cause:?}\",");
                }
                None => line.push_str("null,"),
            }
            totals.write(&mut line);
            line.push('}');
        }
        line.push_str("],\"overflow\":{");
        table.overflow.write(&mut line);
        line.push_str("}}");
        drop(table);
        eprintln!("{line}");
    }
}
