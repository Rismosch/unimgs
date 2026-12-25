use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

use sdl2::EventPump;
use sdl2::keyboard::KeyboardUtil;

use ris_error::prelude::*;
use ris_gpu::core::VulkanCore;
use ris_math::camera::Camera;

use crate::glsl_to_spirv_importer;
use crate::keyboard::Keyboard;
use crate::gpu_frame::GpuFrame;
use crate::gpu_frame::Renderer;
use crate::splat_importer::Splat;

pub struct GodObject {
    // sdl2
    pub event_pump: EventPump,
    pub keyboard_util: KeyboardUtil,

    // keyboard
    pub keyboard: Keyboard,

    // gpu
    pub gpu_frame: GpuFrame,
    pub camera: Camera,
    pub event_window_resized: Option<(u32, u32)>,
}

impl GodObject {
    pub fn new(splat_paths: &[PathBuf], gltf_paths: &[PathBuf]) -> RisResult<Self> {
        // import gltf
        let mut splats = vec![];
        for path in splat_paths {
            ris_log::info!("import... {}", path.display());
            let splat = crate::splat_importer::import(path)?;
            splats.push(splat);
        }

        ris_log::info!("combine splats...");

        let capacity = splats.iter()
            .map(|x| x.len())
            .fold(0, |acc, x| acc + x);
        let splat = if capacity == 0 {
            None
        } else {
            let mut splat = Splat{
                data: Vec::with_capacity(capacity),
            };

            for Splat { data } in splats.iter_mut() {
                splat.data.append(data);
            }

            ris_log::info!(
                "combined {} splats! total vertices: {}, memory: {}",
                splats.len(),
                splat.len(),
                ris_io::util::format_byte_len(splat.data.len()),
            );

            Some(splat)
        };


        // import gltf
        let mut gltfs = vec![];
        for path in gltf_paths {
            ris_log::info!("import... {}", path.display());
            let gltf = crate::gltf_importer::import(path)?;
            gltfs.push(gltf);
        }

        // sdl
        let sdl_context =
            sdl2::init().map_err(|e| ris_error::new_error!("failed to init sdl2: {}", e))?;
        let event_pump = sdl_context
            .event_pump()
            .map_err(|e| ris_error::new_error!("failed to get event pump: {}", e))?;
        let keyboard_util = sdl_context.keyboard();

        // keyboard
        let keyboard = Keyboard::new();

        // compile shader
        let cargo_root = std::env::var("CARGO_MANIFEST_DIR")?;

        let shaders = vec![
            "default.glsl",
            "projection.glsl",
        ];

        let target_dir = PathBuf::from(&cargo_root)
            .join("target")
            .join("shader");

        for shader in shaders {
            ris_log::trace!("compile \"{}\"...", shader);
            let source = PathBuf::from(&cargo_root)
                .join("shader")
                .join(shader);

            glsl_to_spirv_importer::import(
                source,
                &target_dir,
                None::<&Path>,
            )?;
        }

        // video
        let video_subsystem = sdl_context
            .video()
            .map_err(|e| ris_error::new_error!("failed to get video subsystem: {}", e))?;

        let window = video_subsystem
            .window("? fps", 640, 480)
            .resizable()
            //.maximized()
            .position_centered()
            .vulkan()
            .build()?;

        let vulkan_core = VulkanCore::alloc("unimgs", &window)?;
        let renderer = Renderer::alloc(
            &vulkan_core,
            splat,
        )?;

        let gpu_frame = GpuFrame {
            duration_since_last_title_change: Duration::ZERO,
            renderer,
            core: vulkan_core,
            window,
        };

        // finalize
        Ok(Self{
            event_pump,
            keyboard_util,
            keyboard,
            gpu_frame,
            camera: Camera::default(),
            event_window_resized: None,
        })
    }
}
