use std::path::PathBuf;

use ash::vk;

use ris_error::prelude::*;
use ris_gpu::buffer::Buffer;
use ris_gpu::core::VulkanCore;
use ris_gpu::frames_in_flight::FRAMES_IN_FLIGHT;
use ris_gpu::frames_in_flight::FrameInFlight;
use ris_gpu::frames_in_flight::RendererId;
use ris_gpu::frames_in_flight::RendererRegisterer;
use ris_gpu::transient_command::TransientCommandArgs;
use ris_math::affine;
use ris_math::camera::Camera;
use ris_math::matrix::Mat2;

use crate::splat_importer::Splat;

pub struct SplatFrame {
    projected_data: Buffer,
}

impl SplatFrame {
    /// # Safety
    ///
    /// - May only be called once. Memory must not be freed twice.
    /// - This object must not be used after it was freed
    pub unsafe fn free(&mut self, device: &ash::Device) {
        unsafe { self.projected_data.free(device) }
    }
}

pub struct SplatRenderer {
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    splat_data: Buffer,
    covariance_data: Buffer,
    renderer_id: RendererId,
    frames: Vec<SplatFrame>,
}

pub struct SplatRendererArgs<'a> {
    pub core: &'a VulkanCore,
    //pub swapchain_entry: &'a SwapchainEntry,
    //pub window_drawable_size: (u32, u32),
    pub camera: &'a Camera,
    pub frame_in_flight: &'a FrameInFlight,
}

impl SplatRenderer {
    /// # Safety
    ///
    /// - May only be called once. Memory must not be freed twice.
    /// - This object must not be used after it was freed
    pub unsafe fn free(&mut self, device: &ash::Device) {
        unsafe {
            for frame in self.frames.iter_mut() {
                frame.free(device);
            }

            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);

            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);

            self.splat_data.free(device);
            self.covariance_data.free(device);
        }
    }

    pub fn alloc(
        core: &VulkanCore,
        splat: Splat,
        renderer_registerer: &mut RendererRegisterer,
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

        // descriptor sets
        let descriptor_set_layout_bindings = [
            vk::DescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                p_immutable_samplers: std::ptr::null(),
            },
            vk::DescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                p_immutable_samplers: std::ptr::null(),
            },
            vk::DescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                p_immutable_samplers: std::ptr::null(),
            },
        ];

        let descriptor_set_layout_create_info = vk::DescriptorSetLayoutCreateInfo {
            s_type: vk::StructureType::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: vk::DescriptorSetLayoutCreateFlags::empty(),
            binding_count: descriptor_set_layout_bindings.len() as u32,
            p_bindings: descriptor_set_layout_bindings.as_ptr(),
        };

        let descriptor_set_layout = unsafe {
            device.create_descriptor_set_layout(&descriptor_set_layout_create_info, None)
        }?;

        let descriptor_pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: FRAMES_IN_FLIGHT as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: FRAMES_IN_FLIGHT as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: FRAMES_IN_FLIGHT as u32,
            },
        ];

        let total_descriptor_set_count = FRAMES_IN_FLIGHT;
        let descriptor_pool_create_info = vk::DescriptorPoolCreateInfo {
            s_type: vk::StructureType::DESCRIPTOR_POOL_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: vk::DescriptorPoolCreateFlags::empty(),
            max_sets: total_descriptor_set_count as u32,
            pool_size_count: descriptor_pool_sizes.len() as u32,
            p_pool_sizes: descriptor_pool_sizes.as_ptr(),
        };

        let descriptor_pool =
            unsafe { device.create_descriptor_pool(&descriptor_pool_create_info, None) }?;

        let mut descriptor_set_layout_vec = Vec::with_capacity(total_descriptor_set_count);
        for _ in 0..total_descriptor_set_count {
            descriptor_set_layout_vec.push(descriptor_set_layout);
        }

        let descriptor_set_allocate_info = vk::DescriptorSetAllocateInfo {
            s_type: vk::StructureType::DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            descriptor_pool,
            descriptor_set_count: descriptor_set_layout_vec.len() as u32,
            p_set_layouts: descriptor_set_layout_vec.as_ptr(),
        };

        let descriptor_sets =
            unsafe { device.allocate_descriptor_sets(&descriptor_set_allocate_info) }?;
        ris_error::assert!(descriptor_sets.len() == total_descriptor_set_count)?;

        // shaders
        let cargo_root = std::env::var("CARGO_MANIFEST_DIR")?;
        let cs_path = PathBuf::from(&cargo_root)
            .join("target")
            .join("shader")
            .join("preprocess.comp.spv");

        let cs_bytes = std::fs::read(cs_path)?;
        let cs_module = ris_gpu::shader::create_module(device, &cs_bytes)?;
        let entry = ris_gpu::shader::ENTRY.as_ptr();

        let shader_stage = vk::PipelineShaderStageCreateInfo {
            s_type: vk::StructureType::PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: vk::PipelineShaderStageCreateFlags::empty(),
            module: cs_module,
            p_name: entry,
            p_specialization_info: std::ptr::null(),
            stage: vk::ShaderStageFlags::COMPUTE,
        };

        // pipeline
        let pipeline_layout_create_info = vk::PipelineLayoutCreateInfo::builder()
            .set_layouts(&descriptor_set_layout_vec)
            .build();

        let pipeline_layout = unsafe{device.create_pipeline_layout(
            &pipeline_layout_create_info,
            None,
        )}?;

        let compute_pipeline_create_info = vk::ComputePipelineCreateInfo::builder()
            .layout(pipeline_layout)
            .stage(shader_stage)
            .build();

        let compute_pipelines = unsafe {
            device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[compute_pipeline_create_info],
                None,
            )
        }
        .map_err(|e| e.1)?;
        let pipeline = compute_pipelines
            .into_iter()
            .next()
            .ris_expect("a compute pipeline to be created")?;

        unsafe { device.destroy_shader_module(cs_module, None) };

        // data
        ris_log::info!("write data to gpu...");
        let staging = Buffer::alloc_staging(
            device,
            splat.data.len(),
            physical_device_memory_properties,
        )?;

        let splat_data = Buffer::alloc_local(
            device,
            splat.data.len(),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            physical_device_memory_properties,
        )?;

        ris_log::info!("write splat to gpu... (this may take a bit if the splat is large, be patient)");
        ris_gpu::io::write_to_buffer(ris_gpu::io::Args {
            transient_command_args: TransientCommandArgs {
                device: device.clone(),
                queue: *graphics_queue,
                command_pool: *transient_command_pool,
            },
            values: &splat.data,
            gpu_object: &splat_data,
            staging: &staging,
        })?;

        unsafe {staging.free(device)};

        // covariance matrices
        ris_log::warning!("do this in the importer and don't upload the entire splat, only the covariances");
        let mut covariance_matrices = Vec::with_capacity(splat.len());
        let mut time_since_last_log = std::time::Instant::now();
        for i in 0..splat.len() {
            let now = std::time::Instant::now();
            let diff = now - time_since_last_log;
            if diff > std::time::Duration::from_secs(1) {
                let progress = 97.3 * (i + 1) as f32 / splat.len() as f32;
                ris_log::trace!(
                    "pre compute covariance matrices... {:.1}% ({}/{})",
                    progress, i, splat.len(),
                );
                time_since_last_log = now;
            }

            let g = splat.get(i)?;
            let r = affine::rotation(g.rotation);
            let s = affine::scale(g.scale);
            let sigma = r * s * s.transpose() * r.transpose();
            covariance_matrices.push(sigma);
        }

        ris_log::info!("write covariance matrices to gpu...");

        let staging = Buffer::alloc_staging(
            device,
            std::mem::size_of_val(covariance_matrices.as_slice()),
            physical_device_memory_properties,
        )?;

        let covariance_data = Buffer::alloc_local(
            device,
            std::mem::size_of_val(covariance_matrices.as_slice()),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            physical_device_memory_properties,
        )?;

        ris_gpu::io::write_to_buffer(ris_gpu::io::Args {
            transient_command_args: TransientCommandArgs {
                device: device.clone(),
                queue: *graphics_queue,
                command_pool: *transient_command_pool,
            },
            values: &covariance_matrices,
            gpu_object: &covariance_data,
            staging: &staging,
        })?;

        unsafe {staging.free(device)};

        // frames
        let renderer_id = renderer_registerer.register(0);

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);

        for _ in 0..FRAMES_IN_FLIGHT {
            let projected_data = Buffer::alloc_local(
                device,
                splat.len() * std::mem::size_of::<Mat2>(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                physical_device_memory_properties,
            )?;

            let frame = SplatFrame {
                projected_data,
            };

            frames.push(frame);
        }

        Ok(Self{
            descriptor_set_layout,
            descriptor_pool,
            pipeline,
            pipeline_layout,

            splat_data,
            covariance_data,
            renderer_id,
            frames,
        })
    }

    pub fn draw(&mut self, args: SplatRendererArgs) -> RisResult<vk::CommandBuffer> {
        let SplatRendererArgs {
            core,
            camera,
            frame_in_flight,
        } = args;

        let VulkanCore {
            instance,
            suitable_device,
            device,
            graphics_queue,
            transient_command_pool,
            swapchain,
            ..
        } = core;

        let physical_device_memory_properties = unsafe {
            instance.get_physical_device_memory_properties(suitable_device.physical_device)
        };

        let SplatFrame {
            projected_data,
        } = &mut self.frames[frame_in_flight.index];

        // command buffer
        let command_buffer = frame_in_flight.primary_command_buffer(self.renderer_id);
        let command_buffer_begin_info = vk::CommandBufferBeginInfo {
            s_type: vk::StructureType::COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            p_inheritance_info: std::ptr::null(),
        };


        // render pass
        unsafe {
            device.begin_command_buffer(command_buffer, &command_buffer_begin_info)?;
            device.end_command_buffer(command_buffer)?;
        }

        Ok(command_buffer)
    }
}
