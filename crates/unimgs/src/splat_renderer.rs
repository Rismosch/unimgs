use std::io::SeekFrom;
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
use ris_gpu::swapchain::SwapchainEntry;
use ris_gpu::transient_command::TransientCommandArgs;
use ris_io::FatPtr;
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
pub struct Gaussian3D {
    pub mean: Vec3,
    pub covariance: Mat3,
}

#[derive(Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct Gaussian2D {
    pub mean: Vec2,
    pub covariance: Mat2,
}

pub type Splat = Vec<Gaussian3D>;

struct ScreenSpaceMesh {
    p_vertices: FatPtr,
    p_indices: FatPtr,
    index_type: vk::IndexType,
    index_count: u32,
    data: Buffer,
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct PreprocessUBO {
    pub view: Mat4,
    pub focal: Vec2,
    pub tan_fov: Vec2,
    pub gaussian_count: u32,
    pub screen_width: u32,
    pub screen_height: u32,
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct GraphicsUBO {
    pub screen_width: u32,
    pub screen_height: u32,
}

pub struct Descriptor<T> {
    buffer: Buffer,
    mapped_memory: *mut T,
    set: vk::DescriptorSet,
}

pub struct SplatFrame {
    compute_descriptor: Descriptor<PreprocessUBO>,
    graphics_descriptor: Descriptor<GraphicsUBO>,
    projected_data: Buffer,
}

impl SplatFrame {
    /// # Safety
    ///
    /// - May only be called once. Memory must not be freed twice.
    /// - This object must not be used after it was freed
    pub unsafe fn free(&mut self, device: &ash::Device) {
        unsafe {
            self.compute_descriptor.buffer.free(device);
            self.graphics_descriptor.buffer.free(device);
            self.projected_data.free(device);
        }
    }
}

pub struct SplatRenderer {
    // compute
    compute_descriptor_set_layout: vk::DescriptorSetLayout,
    compute_descriptor_pool: vk::DescriptorPool,
    compute_pipeline: vk::Pipeline,
    compute_pipeline_layout: vk::PipelineLayout,

    //graphics
    graphics_descriptor_set_layout: vk::DescriptorSetLayout,
    graphics_descriptor_pool: vk::DescriptorPool,
    graphics_render_pass: vk::RenderPass,
    graphics_pipeline: vk::Pipeline,
    graphics_pipeline_layout: vk::PipelineLayout,

    // rendering
    compute_renderer_id: RendererId,
    graphics_renderer_id: RendererId,
    frames: Vec<SplatFrame>,

    // data
    splat: Splat,
    splat_data: Buffer,
    mesh: ScreenSpaceMesh,
}

pub struct SplatPreprocessArgs<'a> {
    pub core: &'a VulkanCore,
    pub window_drawable_size: (u32, u32),
    pub camera: &'a Camera,
    pub frame_in_flight: &'a FrameInFlight,
}

pub struct SplatRenderArgs<'a> {
    pub core: &'a VulkanCore,
    pub swapchain_entry: &'a SwapchainEntry,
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

            device.destroy_descriptor_pool(self.compute_descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.compute_descriptor_set_layout, None);
            device.destroy_pipeline(self.compute_pipeline, None);
            device.destroy_pipeline_layout(self.compute_pipeline_layout, None);

            device.destroy_descriptor_pool(self.graphics_descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.graphics_descriptor_set_layout, None);
            device.destroy_pipeline(self.graphics_pipeline, None);
            device.destroy_pipeline_layout(self.graphics_pipeline_layout, None);
            device.destroy_render_pass(self.graphics_render_pass, None);

            self.splat_data.free(device);
            self.mesh.data.free(device);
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
            swapchain,
            ..
        } = core;

        let physical_device_memory_properties = unsafe {
            instance.get_physical_device_memory_properties(suitable_device.physical_device)
        };

        // compute descriptor sets
        let (
            compute_descriptor_pool,
            compute_descriptor_set_layout,
            compute_descriptor_set_layout_vec,
            compute_descriptor_sets,
        ) = {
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

            (
                descriptor_pool,
                descriptor_set_layout,
                descriptor_set_layout_vec,
                descriptor_sets,
            )
        };

        // graphics descriptor set
        let (
            graphics_descriptor_pool,
            graphics_descriptor_set_layout,
            graphics_descriptor_set_layout_vec,
            graphics_descriptor_sets,
        ) = {
            let descriptor_set_layout_bindings = [
                vk::DescriptorSetLayoutBinding::builder()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .build(),
                vk::DescriptorSetLayoutBinding::builder()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .build(),
            ];

            let descriptor_set_layout_create_info = vk::DescriptorSetLayoutCreateInfo::builder()
                .bindings(&descriptor_set_layout_bindings)
                .build();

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
            ];

            let total_descriptor_set_count = FRAMES_IN_FLIGHT;
            let descriptor_pool_create_info = vk::DescriptorPoolCreateInfo::builder()
                .max_sets(total_descriptor_set_count as u32)
                .pool_sizes(&descriptor_pool_sizes)
                .build();

            let descriptor_pool =
                unsafe { device.create_descriptor_pool(&descriptor_pool_create_info, None) }?;

            let mut descriptor_set_layout_vec = Vec::with_capacity(total_descriptor_set_count);
            for _ in 0..total_descriptor_set_count {
                descriptor_set_layout_vec.push(descriptor_set_layout);
            }

            let descriptor_set_allocate_info = vk::DescriptorSetAllocateInfo::builder()
                .descriptor_pool(descriptor_pool)
                .set_layouts(&descriptor_set_layout_vec)
                .build();

            let descriptor_sets =
                unsafe { device.allocate_descriptor_sets(&descriptor_set_allocate_info) }?;
            ris_error::assert!(descriptor_sets.len() == total_descriptor_set_count)?;

            (
                descriptor_pool,
                descriptor_set_layout,
                descriptor_set_layout_vec,
                descriptor_sets,
            )
        };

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

        let fragment_shader_stage = vk::PipelineShaderStageCreateInfo::builder()
            .module(fs_module)
            .name(ris_gpu::shader::ENTRY)
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .build();

        // compute pipeline
        let (
            compute_pipeline_layout,
            compute_pipeline,
        ) = {
            let pipeline_layout_create_info = vk::PipelineLayoutCreateInfo::builder()
                .set_layouts(&compute_descriptor_set_layout_vec)
                .build();

            let pipeline_layout = unsafe{device.create_pipeline_layout(
                &pipeline_layout_create_info,
                None,
            )}?;

            let pipeline_create_info = vk::ComputePipelineCreateInfo::builder()
                .layout(pipeline_layout)
                .stage(compute_shader_stage)
                .build();

            let pipelines = unsafe {
                device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[pipeline_create_info],
                    None,
                )
            }
            .map_err(|e| e.1)?;
            let pipeline = pipelines
                .into_iter()
                .next()
                .ris_expect("a compute pipeline to be created")?;

            (
                pipeline_layout,
                pipeline,
            )
        };

        // graphics pipeline
        let (
            graphics_render_pass,
            graphics_pipeline_layout,
            graphics_pipeline,
        ) = {
            // stages
            let stages = [vertex_shader_stage, fragment_shader_stage];

            // vertex input state
            let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::builder()
                .vertex_binding_descriptions(&VERTEX_BINDING_DESCRIPTIONS)
                .vertex_attribute_descriptions(&VERTEX_ATTRIBUTE_DESCRIPTIONS)
                .build();

            // input assembly state
            let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo::builder()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
                .build();

            // viewport state
            let viewport_state = vk::PipelineViewportStateCreateInfo::builder()
                .viewports(&[vk::Viewport::default()])
                .scissors(&[vk::Rect2D::default()])
                .build();

            // rasterization state
            let rasterization_state = vk::PipelineRasterizationStateCreateInfo::builder()
                .depth_clamp_enable(false)
                .rasterizer_discard_enable(false)
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0)
                .build();

            // multisample state
            let multisample_state = vk::PipelineMultisampleStateCreateInfo::builder()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1)
                .build();

            // depth stencil state
            let stencil_op_state = vk::StencilOpState::builder()
                .fail_op(vk::StencilOp::KEEP)
                .pass_op(vk::StencilOp::KEEP)
                .depth_fail_op(vk::StencilOp::KEEP)
                .compare_op(vk::CompareOp::ALWAYS)
                .build();

            let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::builder()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .depth_compare_op(vk::CompareOp::GREATER)
                .depth_bounds_test_enable(false)
                .stencil_test_enable(false)
                .front(stencil_op_state)
                .back(stencil_op_state)
                .min_depth_bounds(0.0)
                .max_depth_bounds(1.0)
                .build();

            // color blend state
            let color_blend_attachment_states = vk::PipelineColorBlendAttachmentState::builder()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .build();

            let color_blend_state = vk::PipelineColorBlendStateCreateInfo::builder()
                .logic_op_enable(false)
                .logic_op(vk::LogicOp::COPY)
                .attachments(&[color_blend_attachment_states])
                .blend_constants([0.0; 4])
                .build();

            // dynamic state
            let dynamic_state = vk::PipelineDynamicStateCreateInfo::builder()
                .dynamic_states(&[
                    vk::DynamicState::SCISSOR,
                    vk::DynamicState::VIEWPORT,
                ])
                .build();

            // layout
            let pipeline_layout_create_info = vk::PipelineLayoutCreateInfo::builder()
                .set_layouts(&graphics_descriptor_set_layout_vec)
                .build();

            let pipeline_layout = unsafe {device.create_pipeline_layout(
                &pipeline_layout_create_info,
                None,
            )}?;

            // render pass
            let attachments = [
                vk::AttachmentDescription::builder()
                    .format(swapchain.format.format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .build(),
                vk::AttachmentDescription::builder()
                    .format(swapchain.depth_format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .build(),
            ];

            let subpasses = [
                vk::SubpassDescription::builder()
                    .color_attachments(&[vk::AttachmentReference {
                        attachment: 0,
                        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    }])
                    .depth_stencil_attachment(&vk::AttachmentReference {
                        attachment: 1,
                        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    })
                    .build(),
            ];

            let dependencies = [
                vk::SubpassDependency::builder()
                    .src_subpass(vk::SUBPASS_EXTERNAL)
                    .dst_subpass(0)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS)
                    .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS)
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .build(),
            ];

            let render_pass_create_info = vk::RenderPassCreateInfo::builder()
                .attachments(&attachments)
                .subpasses(&subpasses)
                .dependencies(&dependencies)
                .build();

            let render_pass = unsafe { device.create_render_pass(&render_pass_create_info, None) }?;

            // pipeline creation
            let graphics_pipeline_create_info = vk::GraphicsPipelineCreateInfo::builder()
                .stages(&stages)
                .vertex_input_state(&vertex_input_state)
                .input_assembly_state(&input_assembly_state)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterization_state)
                .multisample_state(&multisample_state)
                .depth_stencil_state(&depth_stencil_state)
                .color_blend_state(&color_blend_state)
                .dynamic_state(&dynamic_state)
                .layout(pipeline_layout)
                .render_pass(render_pass)
                .build();

            let graphics_pipelines = unsafe {
                device.create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    &[graphics_pipeline_create_info],
                    None,
                )
            }
            .map_err(|e| e.1)?;
            let pipeline = graphics_pipelines
                .into_iter()
                .next()
                .ris_expect("a graphics pipline to be created")?;

            (
                render_pass,
                pipeline_layout,
                pipeline,
            )
        }; // END graphics pipeline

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
        for i in 0..16 {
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

        // screen mesh
        ris_log::info!("allocate screen quad...");

        let vertices = vec![
            Vec2(-1.0,  1.0),
            Vec2(-1.0, -1.0),
            Vec2( 1.0,  1.0),
            Vec2( 1.0, -1.0),
        ];

        let indices = vec![0, 1, 2, 3, 2, 1];

        let mut cursor = std::io::Cursor::new(vec![]);
        let f = &mut cursor;

        let vertices_pos = ris_io::seek(f, SeekFrom::Current(0))?;
        for v in vertices {
            ris_io::write_vec2(f, v)?;
        }

        let indices_pos = ris_io::seek(f, SeekFrom::Current(0))?;
        for &i in indices.iter() {
            ris_io::write_u16(f, i)?;
        }

        let end_pos = ris_io::seek(f, SeekFrom::Current(0))?;
        let index_type = vk::IndexType::UINT16;
        let index_count = indices.len() as u32;

        let p_vertices = FatPtr::begin_end(vertices_pos, indices_pos)?;
        let p_indices = FatPtr::begin_end(indices_pos, end_pos)?;

        let data = cursor.into_inner();

        let mesh_buffer = Buffer::alloc_local_with_data(
            TransientCommandArgs {
                device: device.clone(),
                queue: *graphics_queue,
                command_pool: *transient_command_pool,
            },
            data,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER,
            physical_device_memory_properties,
        )?;

        let mesh = ScreenSpaceMesh {
            p_vertices,
            p_indices,
            index_type,
            index_count,
            data: mesh_buffer,
        };

        debugger.set_name(
            device,
            mesh.data.buffer,
            "screen_space_mesh",
        )?;

        // frames
        let compute_renderer_id = renderer_registerer.register(CommandBufferKind::Compute);
        let graphics_renderer_id = renderer_registerer.register(CommandBufferKind::Graphics);

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);

        let descriptor_sets = std::iter::zip(
            compute_descriptor_sets, 
            graphics_descriptor_sets,
        );

        for (i, descriptor_set) in descriptor_sets.into_iter().enumerate() {
            let (
                compute_descriptor_set,
                graphics_descriptor_set,
            ) = descriptor_set;

            // compute
            let compute_descriptor = Buffer::alloc(
                device,
                std::mem::size_of::<PreprocessUBO>(),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                physical_device_memory_properties,
            )?;

            let compute_descriptor_mapped_memory = unsafe {
                device.map_memory(
                    compute_descriptor.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
            }? as *mut PreprocessUBO;

            // graphics
            let graphics_descriptor = Buffer::alloc(
                device,
                std::mem::size_of::<GraphicsUBO>(),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                physical_device_memory_properties,
            )?;

            let graphics_descriptor_mapped_memory = unsafe {
                device.map_memory(
                    graphics_descriptor.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
            }? as *mut GraphicsUBO;

            // other
            let projected_data = Buffer::alloc_local(
                device,
                splat.len() * std::mem::size_of::<Gaussian2D>(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                physical_device_memory_properties,
            )?;

            debugger.set_name(
                device,
                projected_data.buffer,
                format!("projected_data_{}", i),
            )?;

            let frame = SplatFrame {
                compute_descriptor: Descriptor {
                    buffer: compute_descriptor,
                    mapped_memory: compute_descriptor_mapped_memory,
                    set: compute_descriptor_set,
                },
                graphics_descriptor: Descriptor {
                    buffer: graphics_descriptor,
                    mapped_memory: graphics_descriptor_mapped_memory,
                    set: graphics_descriptor_set,
                },
                projected_data,
            };

            frames.push(frame);
        }

        Ok(Self{
            // compute
            compute_descriptor_set_layout,
            compute_descriptor_pool,
            compute_pipeline,
            compute_pipeline_layout,

            // graphics
            graphics_descriptor_set_layout,
            graphics_descriptor_pool,
            graphics_render_pass,
            graphics_pipeline,
            graphics_pipeline_layout,

            //rendering
            compute_renderer_id,
            graphics_renderer_id,
            frames,

            // data
            splat,
            splat_data,
            mesh,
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
            compute_descriptor: descriptor,
            graphics_descriptor: _,
            projected_data,
        } = &mut self.frames[frame_in_flight.index];

        // command buffer
        let command_buffer = frame_in_flight.command_buffer(self.compute_renderer_id);
        let command_buffer_begin_info = vk::CommandBufferBeginInfo {
            s_type: vk::StructureType::COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            p_inheritance_info: std::ptr::null(),
        };

        // preprocess pass
        unsafe {
            device.begin_command_buffer(
                command_buffer,
                &command_buffer_begin_info,
            )?;
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE, 
                self.compute_pipeline,
            );

            // assuming square pixels, then focal_x == focal_y
            let (_, h) = window_drawable_size;
            let focal_y = 0.5 * h as f32 / f32::tan(0.5 * camera.fovy);
            let focal = Vec2::new(focal_y);

            let tan_fovy = f32::tan(0.5 * camera.fovy);
            let tan_fovx = camera.aspect_ratio * tan_fovy;
            let tan_fov = Vec2(tan_fovx, tan_fovy);

            let ubo = [PreprocessUBO {
                view: camera.view_matrix(),
                focal,
                tan_fov,
                gaussian_count: self.splat.len() as u32,
                screen_width: window_drawable_size.0,
                screen_height: window_drawable_size.1,
            }];

            ris_gpu::io::write_to_mapped_memory(
                device,
                ubo,
                descriptor.buffer.memory,
                descriptor.mapped_memory,
            )?;

            let write_descriptor_sets = [
                vk::WriteDescriptorSet::builder()
                    .dst_set(descriptor.set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&[descriptor.buffer.descriptor_info()])
                    .build(),
                vk::WriteDescriptorSet::builder()
                    .dst_set(descriptor.set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&[self.splat_data.descriptor_info()])
                    .build(),
                vk::WriteDescriptorSet::builder()
                    .dst_set(descriptor.set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&[projected_data.descriptor_info()])
                    .build(),
            ];
            device.update_descriptor_sets(&write_descriptor_sets, &[]);

            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.compute_pipeline_layout,
                0,
                &[descriptor.set],
                &[],
            );

            let p = self.splat.len() as u32;
            device.cmd_dispatch(
                command_buffer,
                (p + 255) / 256,
                1,
                1,
            );
            device.end_command_buffer(command_buffer)?;
        }

        Ok(command_buffer)
    }

    pub fn draw(
        &mut self,
        args: SplatRenderArgs,
    ) -> RisResult<vk::CommandBuffer> {
        let SplatRenderArgs {
            core,
            swapchain_entry,
            window_drawable_size,
            camera,
            frame_in_flight,
        } = args;

        let VulkanCore {
            instance,
            suitable_device,
            device,
            swapchain,
            ..
        } = core;

        let physical_device_memory_properties = unsafe {
            instance.get_physical_device_memory_properties(suitable_device.physical_device)
        };

        let SwapchainEntry {
            viewport_image_view,
            depth_image_view,
            ..
        } = swapchain_entry;

        let SplatFrame {
            compute_descriptor: _,
            graphics_descriptor: descriptor,
            projected_data,
        } = &mut self.frames[frame_in_flight.index];

        // command buffer
        let command_buffer = frame_in_flight.command_buffer(self.graphics_renderer_id);
        let command_buffer_begin_info = vk::CommandBufferBeginInfo {
            s_type: vk::StructureType::COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            p_inheritance_info: std::ptr::null(),
        };

        // framebuffer
        let framebuffer_create_info = vk::FramebufferCreateInfo::builder()
            .render_pass(self.graphics_render_pass)
            .attachments(&[*viewport_image_view, *depth_image_view])
            .width(swapchain.extent.width)
            .height(swapchain.extent.height)
            .layers(1)
            .build();

        // preprocess pass
        unsafe {
            device.begin_command_buffer(
                command_buffer,
                &command_buffer_begin_info,
            )?;

            let framebuffer = swapchain_entry.alloc_framebuffer(
                self.graphics_renderer_id,
                device,
                framebuffer_create_info,
            )?;

            let render_pass_begin_info = vk::RenderPassBeginInfo::builder()
                .render_pass(self.graphics_render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D {x: 0, y: 0},
                    extent: swapchain.extent,
                })
                .build();

            device.cmd_begin_render_pass(
                command_buffer,
                &render_pass_begin_info,
                vk::SubpassContents::INLINE,
            );

            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.graphics_pipeline,
            );

            let viewports = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: window_drawable_size.0 as f32,
                height: window_drawable_size.1 as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];

            let scissors = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: window_drawable_size.0,
                    height: window_drawable_size.1,
                },
            }];

            device.cmd_set_viewport(command_buffer, 0, &viewports);
            device.cmd_set_scissor(command_buffer, 0, &scissors);

            let ubo = [GraphicsUBO {
                screen_width: window_drawable_size.0,
                screen_height: window_drawable_size.1,
            }];

            ris_gpu::io::write_to_mapped_memory(
                device,
                ubo,
                descriptor.buffer.memory,
                descriptor.mapped_memory,
            )?;

            let write_descriptor_sets = [
                vk::WriteDescriptorSet::builder()
                    .dst_set(descriptor.set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&[descriptor.buffer.descriptor_info()])
                    .build(),
                vk::WriteDescriptorSet::builder()
                    .dst_set(descriptor.set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&[projected_data.descriptor_info()])
                    .build(),
            ];
            device.update_descriptor_sets(&write_descriptor_sets, &[]);

            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.graphics_pipeline_layout,
                0,
                &[descriptor.set],
                &[],
            );

            device.cmd_bind_vertex_buffers(
                command_buffer,
                0,
                &[self.mesh.data.buffer],
                &[self.mesh.p_vertices.addr],
            );

            device.cmd_bind_index_buffer(
                command_buffer,
                self.mesh.data.buffer,
                self.mesh.p_indices.addr,
                self.mesh.index_type,
            );

            device.cmd_draw_indexed(
                command_buffer,
                self.mesh.index_count,
                1,
                0,
                0,
                0,
            );

            device.cmd_end_render_pass(command_buffer);
            device.end_command_buffer(command_buffer)?;
        }

        Ok(command_buffer)
    }
}
