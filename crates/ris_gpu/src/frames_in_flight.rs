use ash::vk;

use ris_error::prelude::*;

use super::debug::Debugger;
use super::command::Command;
use super::command::CommandCreateInfo;
use super::suitable_device::SuitableDevice;

// with no frames in flight (FRAMES_IN_FLIGHT == 1), we always
// need to wait for the command buffers to be done executing
// before recording them again. recording may be expensive,
// thus leaving the GPU to run idle. to maximize hardware usage,
// we allow recording of newcommand buffers, while previous ones
// are being executed. higher values for MAX_FRAMES_IN_FLIGHT
// allow more parallelism, but also more frames produce more
// latency, as the GPU may lag behind the CPU.
//
// no frames in flight provide the lowest latency
pub const FRAMES_IN_FLIGHT: usize = 2;
const _: () = assert!(FRAMES_IN_FLIGHT > 0, "FRAMES_IN_FLIGHT may not be 0");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandBufferKind {
    Graphics,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RendererId {
    index: usize,
    kind: CommandBufferKind,
}

impl RendererId {
    pub fn index(self) -> usize {
        self.index
    }
}

pub struct FramesInFlight {
    pub entries: Vec<FrameInFlight>,
    pub current_frame: usize,
}


pub struct FrameInFlight {
    pub index: usize,

    pub graphics_command: Command,
    pub compute_command: Command,

    pub compute_fence: vk::Fence,
    pub graphics_fence: vk::Fence,
    pub compute_semaphore: vk::Semaphore,
    pub graphics_semaphore: vk::Semaphore,
    pub image_available: vk::Semaphore,
}


pub struct RendererRegisterer<'a> {
    pub info: FrameInFlightCreateInfo<'a>,
}

impl<'a> RendererRegisterer<'a> {
    pub fn register(&mut self, kind: CommandBufferKind) -> RendererId {
        self.info.register(kind)
    }
}

pub struct FrameInFlightCreateInfo<'a> {
    pub debugger: &'a Debugger,
    pub suitable_device: &'a SuitableDevice,
    pub device: &'a ash::Device,
    pub graphics_count: usize,
    pub compute_count: usize,
}

impl<'a> FrameInFlightCreateInfo<'a> {
    fn register(&mut self, kind: CommandBufferKind) -> RendererId {
        let index = match kind {
            CommandBufferKind::Graphics => {
                let index = self.graphics_count;
                self.graphics_count += 1;
                index
            },
            CommandBufferKind::Compute => {
                let index = self.compute_count;
                self.compute_count += 1;
                index
            },
        };

        let id = RendererId {
            index,
            kind,
        };

        ris_log::trace!("registered {:?}", id);

        id
    }
}

impl FramesInFlight {
    /// # Safety
    ///
    /// - May only be called once. Memory must not be freed twice.
    /// - This object must not be used after it was freed
    pub unsafe fn free(&mut self, device: &ash::Device) {
        for entry in self.entries.iter_mut() {
            unsafe {
                // free synchronization
                device.destroy_fence(entry.compute_fence, None);
                device.destroy_fence(entry.graphics_fence, None);

                device.destroy_semaphore(entry.compute_semaphore, None);
                device.destroy_semaphore(entry.graphics_semaphore, None);
                device.destroy_semaphore(entry.image_available, None);

                // free command buffers
                entry.graphics_command.free(device);
                entry.compute_command.free(device);
            }
        }

        self.entries.clear();
    }

    pub fn alloc(info: FrameInFlightCreateInfo) -> RisResult<Self> {
        let FrameInFlightCreateInfo {
            debugger,
            suitable_device,
            device,
            graphics_count,
            compute_count,
        } = info;

        let mut entries = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for i in 0..FRAMES_IN_FLIGHT {
            // command pool
            let graphics_command = Command::alloc(CommandCreateInfo {
                device,
                debugger,
                queue_family_index: suitable_device.graphics_queue_family,
                primary_count: graphics_count,
                secondary_count: 0,
                name: format!("fif_{}_graphics", i),
            })?;

            let compute_command = Command::alloc(CommandCreateInfo {
                device,
                debugger,
                queue_family_index: suitable_device.compute_queue_family,
                primary_count: compute_count,
                secondary_count: 0,
                name: format!("fif_{}_compute", i),
            })?;

            // synchronization
            let semaphore_create_info = vk::SemaphoreCreateInfo {
                s_type: vk::StructureType::SEMAPHORE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: vk::SemaphoreCreateFlags::empty(),
            };
            let fence_create_info = vk::FenceCreateInfo {
                s_type: vk::StructureType::FENCE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: vk::FenceCreateFlags::SIGNALED,
            };

            let compute_fence = unsafe {
                device.create_fence(&fence_create_info, None)
            }?;
            let graphics_fence = unsafe {
                device.create_fence(&fence_create_info, None)
            }?;

            let compute_semaphore = unsafe {
                device.create_semaphore(&semaphore_create_info, None)
            }?;
            let graphics_semaphore = unsafe {
                device.create_semaphore(&semaphore_create_info, None)
            }?;
            let image_available = unsafe {
                device.create_semaphore(&semaphore_create_info, None)
            }?;

            debugger.set_name(
                device,
                compute_fence,
                format!("frame_in_flight_{}_compute_fence", i),
            )?;
            debugger.set_name(
                device,
                graphics_fence,
                format!("frame_in_flight_{}_graphics_fence", i),
            )?;
            debugger.set_name(
                device,
                compute_semaphore,
                format!("frame_in_flight_{}_compute_semaphore", i),
            )?;
            debugger.set_name(
                device,
                graphics_semaphore,
                format!("frame_in_flight_{}_graphics_semaphore", i),
            )?;
            debugger.set_name(
                device,
                image_available,
                format!("frame_in_flight_{}_image_available", i),
            )?;

            // construct frame
            let entry = FrameInFlight {
                index: i,
                graphics_command,
                compute_command,
                compute_fence,
                graphics_fence,
                compute_semaphore,
                graphics_semaphore,
                image_available,
            };
            entries.push(entry);
        }

        ris_log::debug!("built {} frame in flight entries!", entries.len());

        Ok(Self {
            entries,
            current_frame: 0,
        })
    }

    pub fn acquire_next_frame(&mut self) -> &FrameInFlight {
        let previous_frame = self.current_frame;
        let next_frame = (self.current_frame + 1) % self.entries.len();
        self.current_frame = next_frame;
        &self.entries[previous_frame]
    }
}

impl FrameInFlight {
    pub fn command_buffer(&self, id: RendererId) -> vk::CommandBuffer {
        match id.kind {
            CommandBufferKind::Graphics =>
                self.graphics_command.primary_buffers[id.index],
            CommandBufferKind::Compute => {
                self.compute_command.primary_buffers[id.index]
            },
        }
    }
}
