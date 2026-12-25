use ash::vk;

use ris_error::prelude::*;
use ris_gpu::buffer::Buffer;
use ris_gpu::core::VulkanCore;
use ris_gpu::transient_command::TransientCommandArgs;

use crate::splat_importer::Splat;

pub struct SplatRenderer {
    splat_data: Buffer,
}

impl SplatRenderer {
    /// # Safety
    ///
    /// - May only be called once. Memory must not be freed twice.
    /// - This object must not be used after it was freed
    pub unsafe fn free(&mut self, device: &ash::Device) {
        unsafe {
            self.splat_data.free(device);
        }
    }

    pub fn alloc(
        core: &VulkanCore,
        Splat { data }: Splat,
    ) -> RisResult<Self> {
        let VulkanCore {
            instance,
            suitable_device,
            device,
            graphics_queue,
            transient_command_pool,
            ..
        } = core;

        let physical_device_memory_properties = unsafe {
            instance.get_physical_device_memory_properties(suitable_device.physical_device)
        };

        let staging = Buffer::alloc_staging(
            device,
            data.len(),
            physical_device_memory_properties,
        )?;

        let splat_data = Buffer::alloc_local(
            device,
            data.len(),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            physical_device_memory_properties,
        )?;

        ris_gpu::io::write_to_buffer(ris_gpu::io::Args {
            transient_command_args: TransientCommandArgs {
                device: device.clone(),
                queue: *graphics_queue,
                command_pool: *transient_command_pool,
            },
            values: data,
            gpu_object: &splat_data,
            staging: &staging,
        })?;

        unsafe {staging.free(device)};

        Ok(Self{
            splat_data,
        })
    }
}
