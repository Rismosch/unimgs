use ash::vk;

use ris_error::prelude::*;

use super::debug::Debugger;

pub struct CommandCreateInfo<'a> {
    pub device: &'a ash::Device,
    pub debugger: &'a Debugger,
    pub queue_family_index: u32,
    pub primary_count: usize,
    pub secondary_count: usize,
    pub name: String,
}

pub struct Command {
    pub pool: vk::CommandPool,
    pub primary_buffers: Vec<vk::CommandBuffer>,
    pub secondary_buffers: Vec<vk::CommandBuffer>,
}

impl Command {
    /// # Safety
    ///
    /// - May only be called once. Memory must not be freed twice.
    /// - This object must not be used after it was freed
    pub unsafe fn free(&mut self, device: &ash::Device) {
        unsafe {
            if !self.secondary_buffers.is_empty() {
                device.free_command_buffers(
                    self.pool,
                    &self.secondary_buffers,
                );
            }

            if !self.primary_buffers.is_empty() {
                device.free_command_buffers(
                    self.pool,
                    &self.primary_buffers,
                );
            }

            device.destroy_command_pool(
                self.pool,
                None,
            );
        }
    }

    pub fn alloc<'a>(info: CommandCreateInfo<'a>) -> RisResult<Self> {
        let CommandCreateInfo { 
            device,
            debugger,
            queue_family_index,
            primary_count,
            secondary_count,
            name,
        } = info;

        ris_error::assert!(primary_count > 0)?;

        let command_pool_create_info = vk::CommandPoolCreateInfo::builder()
            .queue_family_index(queue_family_index)
            .build();

        let command_pool =
            unsafe { device.create_command_pool(&command_pool_create_info, None) }?;
        debugger.set_name(
            device,
            command_pool,
            format!("command_pool_{}", name),
        )?;

        let command_buffer_allocate_info = vk::CommandBufferAllocateInfo::builder()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(primary_count as u32)
            .build();

        let primary_command_buffers =
            unsafe { device.allocate_command_buffers(&command_buffer_allocate_info) }?;
        for (i, primary_command_buffer) in primary_command_buffers.iter().enumerate() {
            debugger.set_name(
                device,
                *primary_command_buffer,
                format!("primary_command_buffer_{}_{}", i, name),
            )?;
        }

        let secondary_command_buffers = if secondary_count == 0 {
            Vec::with_capacity(0)
        } else {
            let command_buffer_allocate_info = vk::CommandBufferAllocateInfo::builder()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::SECONDARY)
                .command_buffer_count(secondary_count as u32)
                .build();

            unsafe { device.allocate_command_buffers(&command_buffer_allocate_info) }?
        };
        for (i, secondary_command_buffer) in secondary_command_buffers.iter().enumerate() {
            debugger.set_name(
                device,
                *secondary_command_buffer,
                format!("secondary_command_buffer_{}_{}", i, name),
            )?;
        }

        Ok(Self {
            pool: command_pool,
            primary_buffers: primary_command_buffers,
            secondary_buffers: secondary_command_buffers,
        })
    }
}
