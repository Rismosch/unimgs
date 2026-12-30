use std::time::Duration;

use ash::vk;
use sdl2::video::Window;
use sdl2_sys::SDL_WindowFlags;

use ris_error::prelude::*;
use ris_gpu::core::VulkanCore;
use ris_gpu::frames_in_flight::FrameInFlightCreateInfo;
use ris_gpu::frames_in_flight::FramesInFlight;
use ris_gpu::frames_in_flight::RendererRegisterer;
use ris_math::camera::Camera;

use crate::splat_renderer::SplatRenderArgs;
use crate::scene_renderer::SceneRenderer;
use crate::scene_renderer::SceneRendererArgs;
use crate::splat_renderer::Splat;
use crate::splat_renderer::SplatPreprocessArgs;
use crate::splat_renderer::SplatRenderer;

pub struct Renderer {
    count: usize,
    scene: SceneRenderer,
    splat: SplatRenderer,
    frames_in_flight: FramesInFlight,
}

impl Renderer {
    /// # Safety
    ///
    /// - May only be called once. Memory must not be freed twice.
    /// - This object must not be used after it was freed
    pub unsafe fn free(&mut self, device: &ash::Device) {
        unsafe {
            self.frames_in_flight.free(device);
            self.scene.free(device);
            self.splat.free(device);
        }
    }

    pub fn alloc(
        core: &VulkanCore,
        splat: Splat,
    ) -> RisResult<Self> {
        let frame_in_flight_create_info = FrameInFlightCreateInfo {
            debugger: &core.debugger,
            suitable_device: &core.suitable_device,
            device: &core.device,
            graphics_count: 0,
            compute_count: 0,
        };

        let mut renderer_registerer = RendererRegisterer {
            info: frame_in_flight_create_info,
        };

        let scene = SceneRenderer::alloc(
            core,
            &mut renderer_registerer,
        )?;

        let splat = SplatRenderer::alloc(
            core,
            splat,
            &mut renderer_registerer,
        )?;

        let count = renderer_registerer.info.graphics_count;
        let frames_in_flight = FramesInFlight::alloc(renderer_registerer.info)?;

        Ok(Self {
            count,
            scene,
            splat,
            frames_in_flight,
        })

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

            self.renderer.free(&self.core.device);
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

        let device = self.core.device.clone();
        let graphics_queue = self.core.graphics_queue;
        let present_queue = self.core.present_queue;
        let compute_queue = self.core.compute_queue;

        // prepare camera
        let window_drawable_size = self.window.vulkan_drawable_size();
        let (w, h) = (window_drawable_size.0 as f32, window_drawable_size.1 as f32);
        args.camera.aspect_ratio = w / h;

        // advance frame in flight
        let frame_in_flight = self
            .renderer
            .frames_in_flight
            .acquire_next_frame();

        // compute submission
        unsafe {
            let fences = [frame_in_flight.compute_fence];
            device.wait_for_fences(&fences, true, u64::MAX)?;
            device.reset_fences(&fences)?;
        }

        unsafe {
            device.reset_command_pool(
                frame_in_flight.compute_command.pool,
                vk::CommandPoolResetFlags::empty(),
            )
        }?;

        // splat preprocess
        let splat_args = SplatPreprocessArgs {
            core: &self.core,
            window_drawable_size,
            camera: &args.camera,
            frame_in_flight,
        };
        let splat_compute_command_buffer = self.renderer.splat.preprocess(splat_args)?;

        // end command buffer and submit
        let compute_command_buffers = vec![
            splat_compute_command_buffer,
        ];

        let submit_info = vk::SubmitInfo::builder()
            .command_buffers(&compute_command_buffers)
            .signal_semaphores(&[frame_in_flight.compute_semaphore])
            .build();

        unsafe {
            device.queue_submit(
                compute_queue,
                &[submit_info],
                frame_in_flight.compute_fence,
            )
        }?;

        // graphics submission
        unsafe {
            let fences = [frame_in_flight.graphics_fence];
            device.wait_for_fences(&fences, true, u64::MAX)?;
            device.reset_fences(&fences)?;
        }

        unsafe {
            device.reset_command_pool(
                frame_in_flight.graphics_command.pool,
                vk::CommandPoolResetFlags::empty(),
            )
        }?;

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

        // scene
        let scene_args = SceneRendererArgs {
            core: &self.core,
            swapchain_entry,
            window_drawable_size,
            camera: &args.camera,
            frame_in_flight,
        };
        let scene_command_buffer = self.renderer.scene.draw(scene_args)?;

        // splat
        let splat_args = SplatRenderArgs {
            core: &self.core,
            swapchain_entry,
            window_drawable_size,
            camera: &args.camera,
            frame_in_flight,
        };
        let splat_graphics_command_buffer = self.renderer.splat.draw(splat_args)?;

        // end command buffer and submit
        let graphics_command_buffers = vec![
            scene_command_buffer,
            splat_graphics_command_buffer,
        ];

        let submit_info = vk::SubmitInfo::builder()
            .wait_semaphores(&[
                frame_in_flight.compute_semaphore,
                frame_in_flight.image_available,
            ])
            .wait_dst_stage_mask(&[
                vk::PipelineStageFlags::VERTEX_INPUT,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            ])
            .command_buffers(&graphics_command_buffers)
            .signal_semaphores(&[swapchain_entry.present_semaphore])
            .build();

        unsafe {
            device.queue_submit(
                graphics_queue,
                &[submit_info],
                frame_in_flight.graphics_fence
            )
        }?;

        // present swap chain image
        let present_info = vk::PresentInfoKHR::builder()
            .wait_semaphores(&[swapchain_entry.present_semaphore])
            .swapchains(&[self.core.swapchain.swapchain])
            .image_indices(&[image_index])
            .build();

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
