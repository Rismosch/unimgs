use std::path::PathBuf;
use std::time::Duration;

use ash::vk;
use sdl2::video::Window;
use sdl2_sys::SDL_WindowFlags;

use ris_error::prelude::*;
use ris_gpu::core::VulkanCore;
use ris_gpu::frames_in_flight::FrameInFlightCreateInfo;
use ris_gpu::frames_in_flight::FramesInFlight;
use ris_gpu::frames_in_flight::RendererId;
use ris_gpu::frames_in_flight::RendererRegisterer;
use ris_math::camera::Camera;

use crate::scene_renderer::SceneRenderer;
use crate::scene_renderer::SceneRendererArgs;

pub struct Renderer {
    count: usize,
    //scene: SceneRenderer,
    scene: SceneRenderer,
    frames_in_flight: Option<FramesInFlight>,
}

pub struct RendererIds {
    scene: RendererId,
}

impl Renderer {
    /// # Safety
    ///
    /// - May only be called once. Memory must not be freed twice.
    /// - This object must not be used after it was freed
    pub unsafe fn free(&mut self, device: &ash::Device, free_frames_in_flight: bool) {
        unsafe {
            if free_frames_in_flight
                && let Some(mut frames_in_flight) = self.frames_in_flight.take()
            {
                frames_in_flight.free(device);
            }

            self.scene.free(device);
        }
    }

    pub fn alloc(
        core: &VulkanCore,
    ) -> RisResult<Self> {
        Self::alloc_internal(
            core,
            None,
            None,
        )
    }

    fn alloc_internal(
        core: &VulkanCore,
        renderer_ids: Option<RendererIds>,
        frames_in_flight: Option<FramesInFlight>,
    ) -> RisResult<Self> {
        let frame_in_flight_create_info = FrameInFlightCreateInfo {
            debugger: &core.debugger,
            suitable_device: &core.suitable_device,
            device: &core.device,
            renderer_count: 0,
            secondary_command_buffer_count: 0,
        };

        let mut renderer_registerer = RendererRegisterer {
            info: frame_in_flight_create_info,
            existing_id: None,
        };

        renderer_registerer.existing_id = renderer_ids.as_ref().map(|x| x.scene);
        let scene = SceneRenderer::alloc(
            core,
            &mut renderer_registerer,
        )?;

        let renderer_count = renderer_registerer.info.renderer_count;

        let frames_in_flight = if let Some(frames_in_flight) = frames_in_flight {
            Some(frames_in_flight)
        } else {
            Some(FramesInFlight::alloc(renderer_registerer.info)?)
        };

        Ok(Self {
            count: renderer_count,
            scene,
            frames_in_flight,
        })
    }

    fn recreate(
        &mut self,
        core: &VulkanCore,
    ) -> RisResult<()> {
        let VulkanCore {
            device,
            ..
        } = core;

        let renderer_ids = RendererIds {
            scene: self.scene.renderer_id,
        };

        let frames_in_flight = self.frames_in_flight.take();

        unsafe { self.free(device, false) };
        *self = Self::alloc_internal(
            core,
            Some(renderer_ids),
            frames_in_flight,
        )?;

        Ok(())
    }
}

pub struct GpuFrame {
    pub duration_since_last_title_change: Duration,
    pub renderer: Renderer,

    // must be dropped last
    pub core: VulkanCore,
    pub window: Window,
}

impl Drop for GpuFrame {
    fn drop(&mut self) {
        unsafe {
            if let Err(e) = self.wait_idle() {
                ris_log::fatal!(
                    "cannot clean up output frame. device_wait_idle failed: {}",
                    e
                );

                return;
            }

            self.renderer.free(&self.core.device, true);
            self.core.free();
        }
    }
}

pub struct GpuFrameArgs<'a> {
    pub delta_time: Duration,
    pub camera: &'a mut Camera,
    pub event_window_resized: &'a mut Option<(u32, u32)>,
}

impl GpuFrame {
    pub fn wait_idle(&self) -> RisResult<()> {
        unsafe { self.core.device.device_wait_idle() }?;
        Ok(())
    }

    pub fn run<'a>(
        &mut self,
        args: GpuFrameArgs,
    ) -> RisResult<()> {
        self.duration_since_last_title_change += args.delta_time;

        if self.duration_since_last_title_change.as_secs_f32() > 0.25 {
            self.window.set_title(&format!(
                "{} fps",
                (1.0 / args.delta_time.as_secs_f32()) as isize,
            ))?;

            self.duration_since_last_title_change = Duration::ZERO;
        }

        let window_flags = self.window.window_flags();
        let is_minimized = (window_flags & SDL_WindowFlags::SDL_WINDOW_MINIMIZED as u32) != 0;
        if is_minimized {
            std::thread::sleep(std::time::Duration::from_millis((1000.0 / 15.0) as u64)); // 15 fps
            return Ok(());
        }

        //// rebuild renderers
        //if state.event_rebuild_renderers {
        //    unsafe {
        //        ris_log::trace!("rebuilding renderers...");
        //        self.core.device.device_wait_idle()?;
        //        self.renderer.recreate(&self.core)?;
        //        ris_log::debug!("rebuilt renderers!");
        //    }
        //}

        let device = self.core.device.clone();
        let graphics_queue = self.core.graphics_queue;
        let present_queue = self.core.present_queue;

        // advance frame in flight
        let frame_in_flight = self
            .renderer
            .frames_in_flight
            .as_mut()
            .ris_expect("frames_in_flight to be Some")?
            .acquire_next_frame(&device)?;

        // acquire an image from the swap chain
        let acquire_image_result = unsafe {
            self.core.swapchain.loader.acquire_next_image(
                self.core.swapchain.swapchain,
                u64::MAX,
                frame_in_flight.image_available,
                vk::Fence::null(),
            )
        };

        let image_index = match acquire_image_result {
            Ok((image_index, _is_sub_optimal)) => image_index,
            Err(vk_result) => match vk_result {
                vk::Result::ERROR_OUT_OF_DATE_KHR => {
                    self.core
                        .recreate_swapchain(self.window.vulkan_drawable_size())?;
                    return Ok(());
                }
                vk_result => {
                    return ris_error::new!("failed to acquire chain image: {}", vk_result);
                }
            },
        };

        self.core
            .swapchain
            .reserve_framebuffers(image_index as usize, self.renderer.count);
        let swapchain_entry = &self.core.swapchain.entries[image_index as usize];

        // prepare command buffers
        unsafe {
            device.reset_command_pool(
                frame_in_flight.command_pool,
                vk::CommandPoolResetFlags::empty(),
            )
        }?;

        // prepare camera
        let window_drawable_size = self.window.vulkan_drawable_size();
        let (w, h) = (window_drawable_size.0 as f32, window_drawable_size.1 as f32);
        args.camera.aspect_ratio = w / h;

        // scene
        let scene_args = SceneRendererArgs {
            core: &self.core,
            swapchain_entry,
            window_drawable_size,
            camera: &args.camera,
            //scene: &state.scene,
            frame_in_flight,
        };

        let scene_command_buffer = self.renderer.scene.draw(scene_args)?;

        // end command buffer and submit
        let mut command_buffers = vec![scene_command_buffer];

        let wait_dst_stage_mask = [vk::PipelineStageFlags::TOP_OF_PIPE];
        let submit_infos = [vk::SubmitInfo {
            s_type: vk::StructureType::SUBMIT_INFO,
            p_next: std::ptr::null(),
            wait_semaphore_count: 1,
            p_wait_semaphores: &frame_in_flight.image_available,
            p_wait_dst_stage_mask: wait_dst_stage_mask.as_ptr(),
            command_buffer_count: command_buffers.len() as u32,
            p_command_buffers: command_buffers.as_ptr(),
            signal_semaphore_count: 1,
            p_signal_semaphores: &swapchain_entry.present_semaphore,
        }];

        unsafe {
            device.queue_submit(
                graphics_queue,
                &submit_infos,
                frame_in_flight.finished_fence,
            )
        }?;

        // present swap chain image
        let present_info = vk::PresentInfoKHR {
            s_type: vk::StructureType::PRESENT_INFO_KHR,
            p_next: std::ptr::null(),
            wait_semaphore_count: 1,
            p_wait_semaphores: &swapchain_entry.present_semaphore,
            swapchain_count: 1,
            p_swapchains: &self.core.swapchain.swapchain,
            p_image_indices: &image_index,
            p_results: std::ptr::null_mut(),
        };

        let queue_present_result = unsafe {
            self.core
                .swapchain
                .loader
                .queue_present(present_queue, &present_info)
        };

        // recreate swapchain
        let event_window_resized = match queue_present_result {
            Ok(_) => args.event_window_resized.take(),
            Err(vk_result) => match vk_result {
                vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR => {
                    Some(self.window.vulkan_drawable_size())
                }
                vk_result => {
                    return ris_error::new!("failed to present queue: {}", vk_result);
                }
            },
        };

        if let Some((width, height)) = event_window_resized {
            self.core.recreate_swapchain((width, height))?;
        }

        Ok(())
    }
}
