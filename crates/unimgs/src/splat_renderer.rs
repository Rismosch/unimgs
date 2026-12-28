use std::path::Path;
use std::path::PathBuf;

use ash::vk;

use ris_error::prelude::*;
use ris_gpu::buffer::Buffer;
use ris_gpu::core::VulkanCore;
use ris_gpu::frames_in_flight::CommandBufferKind;
use ris_gpu::frames_in_flight::FRAMES_IN_FLIGHT;
use ris_gpu::frames_in_flight::FrameInFlight;
use ris_gpu::frames_in_flight::RendererId;
use ris_gpu::frames_in_flight::RendererRegisterer;
use ris_gpu::transient_command::TransientCommandArgs;
use ris_math::camera::Camera;
use ris_math::matrix::Mat2;
use ris_math::matrix::Mat3;
use ris_math::matrix::Mat4;
use ris_math::vector::Vec2;
use ris_math::vector::Vec3;

pub const VERTEX_BINDING_DESCRIPTIONS: [vk::VertexInputBindingDescription; 1] = [
    // vertex
    vk::VertexInputBindingDescription {
        binding: 0,
        stride: 8,
        input_rate: vk::VertexInputRate::VERTEX,
    },
];

pub const VERTEX_ATTRIBUTE_DESCRIPTIONS: [vk::VertexInputAttributeDescription; 1] = [
    // vertex
    vk::VertexInputAttributeDescription {
        location: 0,
        binding: 0,
        format: vk::Format::R32G32_SFLOAT,
        offset: 0,
    },
];

#[derive(Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct SplatVertex {
    pub mean: Vec3,
    pub covariance: Mat3,
}

pub type Splat = Vec<SplatVertex>;

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct UniformBufferObject {
    pub view: Mat4,
    pub focal: Vec2,
    pub tan_fov: Vec2,
    pub gaussian_count: u32,
}

pub struct SplatFrame {
    descriptor: Buffer,
    descriptor_mapped_memory: *mut UniformBufferObject,
    descriptor_set: vk::DescriptorSet,
    projected_data: Buffer,
}

impl SplatFrame {
    /// # Safety
    ///
    /// - May only be called once. Memory must not be freed twice.
    /// - This object must not be used after it was freed
    pub unsafe fn free(&mut self, device: &ash::Device) {
        unsafe {
            self.descriptor.free(device);
            self.projected_data.free(device);
        }
    }
}

pub struct SplatRenderer {
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    splat: Splat,
    splat_data: Buffer,
    compute_renderer_id: RendererId,
    graphics_renderer_id: RendererId,
    frames: Vec<SplatFrame>,
}

pub struct SplatPreprocessArgs<'a> {
    pub core: &'a VulkanCore,
    pub window_drawable_size: (u32, u32),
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
        }
    }

    pub fn alloc(
        core: &VulkanCore,
        splat: Splat,
        renderer_registerer: &mut RendererRegisterer,
    ) -> RisResult<Self> {
        let VulkanCore {
            instance,
            debugger,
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
        //let cargo_root = std::env::var("CARGO_MANIFEST_DIR")?;
        let exe = std::env::args()
            .into_iter()
            .next()
            .ris_expect("exectuable to be passed")?;
        let root = Path::new(&exe)
            .parent().unwrap()
            .parent().unwrap()
            .parent().unwrap();
        let dir = PathBuf::from(&root)
            .join("target")
            .join("shader");
        let cs_path = dir
            .join("preprocess.comp.spv");
        let vs_path = dir
            .join("splat.vert.spv");
        let fs_path = dir
            .join("splat.frag.spv");

        let cs_bytes = std::fs::read(cs_path)?;
        let vs_bytes = std::fs::read(vs_path)?;
        let fs_bytes = std::fs::read(fs_path)?;

        let cs_module = ris_gpu::shader::create_module(device, &cs_bytes)?;
        let vs_module = ris_gpu::shader::create_module(device, &vs_bytes)?;
        let fs_module = ris_gpu::shader::create_module(device, &fs_bytes)?;

        let compute_shader_stage = vk::PipelineShaderStageCreateInfo::builder()
            .module(cs_module)
            .name(ris_gpu::shader::ENTRY)
            .stage(vk::ShaderStageFlags::COMPUTE)
            .build();

        let vertex_shader_stage = vk::PipelineShaderStageCreateInfo::builder()
            .module(vs_module)
            .name(ris_gpu::shader::ENTRY)
            .stage(vk::ShaderStageFlags::VERTEX)
            .build();

        let vertex_shader_stage = vk::PipelineShaderStageCreateInfo::builder()
            .module(fs_module)
            .name(ris_gpu::shader::ENTRY)
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .build();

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
            .stage(compute_shader_stage)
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

        unsafe {
            device.destroy_shader_module(cs_module, None);
            device.destroy_shader_module(vs_module, None);
            device.destroy_shader_module(fs_module, None);
        };

        // data
        ris_log::info!("write data to gpu...");
        let staging = Buffer::alloc_staging(
            device,
            std::mem::size_of_val(splat.as_slice()),
            physical_device_memory_properties,
        )?;

        let splat_data = Buffer::alloc_local(
            device,
            std::mem::size_of_val(splat.as_slice()),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            physical_device_memory_properties,
        )?;

        debugger.set_name(
            device,
            splat_data.buffer,
            "splat_data",
        )?;

        let test = splat.as_ptr() as *const f32;
        for i in 0..12 {
            let value = unsafe {*test.add(i)};
            ris_log::debug!("test {}", value);
        }

        ris_log::info!("write splat to gpu... (this may take a bit if the splat is large, be patient)");
        ris_gpu::io::write_to_buffer(ris_gpu::io::Args {
            transient_command_args: TransientCommandArgs {
                device: device.clone(),
                queue: *graphics_queue,
                command_pool: *transient_command_pool,
            },
            values: &splat,
            gpu_object: &splat_data,
            staging: &staging,
        })?;

        unsafe {staging.free(device)};

        // frames
        let compute_renderer_id = renderer_registerer.register(CommandBufferKind::Compute);
        let graphics_renderer_id = renderer_registerer.register(CommandBufferKind::Graphics);

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);

        for (i, descriptor_set) in descriptor_sets.into_iter().enumerate() {
            let descriptor = Buffer::alloc(
                device,
                std::mem::size_of::<UniformBufferObject>(),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                physical_device_memory_properties,
            )?;

            let descriptor_mapped_memory = unsafe {
                device.map_memory(
                    descriptor.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
            }? as *mut UniformBufferObject;

            let projected_data = Buffer::alloc_local(
                device,
                splat.len() * std::mem::size_of::<Mat2>(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                physical_device_memory_properties,
            )?;

            debugger.set_name(
                device,
                projected_data.buffer,
                format!("processed_data_{}", i),
            )?;

            let frame = SplatFrame {
                descriptor,
                descriptor_mapped_memory,
                descriptor_set,
                projected_data,
            };

            frames.push(frame);
        }

        Ok(Self{
            descriptor_set_layout,
            descriptor_pool,
            pipeline,
            pipeline_layout,
            splat,
            splat_data,
            compute_renderer_id,
            graphics_renderer_id,
            frames,
        })
    }

    pub fn preprocess(
        &mut self,
        args: SplatPreprocessArgs,
    ) -> RisResult<vk::CommandBuffer> {
        let SplatPreprocessArgs {
            core,
            window_drawable_size,
            camera,
            frame_in_flight,
        } = args;

        let VulkanCore {
            instance,
            suitable_device,
            device,
            ..
        } = core;

        let physical_device_memory_properties = unsafe {
            instance.get_physical_device_memory_properties(suitable_device.physical_device)
        };

        let SplatFrame {
            descriptor,
            descriptor_mapped_memory,
            descriptor_set,
            projected_data,
        } = &mut self.frames[frame_in_flight.index];

        // command buffer
        let compute_command_buffer = frame_in_flight.command_buffer(self.compute_renderer_id);
        let command_buffer_begin_info = vk::CommandBufferBeginInfo {
            s_type: vk::StructureType::COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            p_inheritance_info: std::ptr::null(),
        };

        // preprocess pass
        unsafe {
            device.begin_command_buffer(
                compute_command_buffer,
                &command_buffer_begin_info,
            )?;
            device.cmd_bind_pipeline(
                compute_command_buffer,
                vk::PipelineBindPoint::COMPUTE, 
                self.pipeline,
            );

            // assuming square pixels, then focal_x == focal_y
            let (_, h) = window_drawable_size;
            let focal_y = 0.5 * h as f32 / f32::tan(0.5 * camera.fovy);
            let focal = Vec2::new(focal_y);

            let tan_fovy = f32::tan(0.5 * camera.fovy);
            let tan_fovx = camera.aspect_ratio * tan_fovy;
            let tan_fov = Vec2(tan_fovx, tan_fovy);

            let ubo = [UniformBufferObject {
                view: camera.view_matrix(),
                focal,
                tan_fov,
                gaussian_count: self.splat.len() as u32,
            }];

            ris_gpu::io::write_to_mapped_memory(
                device,
                ubo,
                descriptor.memory,
                *descriptor_mapped_memory,
            )?;

            let write_descriptor_sets = [
                vk::WriteDescriptorSet::builder()
                    .dst_set(*descriptor_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&[descriptor.descriptor_info()])
                    .build(),
                vk::WriteDescriptorSet::builder()
                    .dst_set(*descriptor_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&[self.splat_data.descriptor_info()])
                    .build(),
                vk::WriteDescriptorSet::builder()
                    .dst_set(*descriptor_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&[projected_data.descriptor_info()])
                    .build(),
            ];
            device.update_descriptor_sets(&write_descriptor_sets, &[]);

            device.cmd_bind_descriptor_sets(
                compute_command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[*descriptor_set],
                &[],
            );
            let p = self.splat.len() as u32;
            device.cmd_dispatch(
                compute_command_buffer,
                (p + 255) / 256,
                1,
                1,
            );
            device.end_command_buffer(compute_command_buffer)?;
        }

        Ok(compute_command_buffer)
    }
}
