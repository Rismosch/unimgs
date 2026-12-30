use std::f32::consts::FRAC_PI_2;
use std::time::Instant;

use ris_math::quaternion::Quat;
use ris_math::vector::Vec3;
use sdl2::event::Event;
use sdl2::event::WindowEvent;
use sdl2::keyboard::Scancode;

use ris_error::prelude::*;

use crate::god_object::GodObject;
use crate::gpu_frame::GpuFrameArgs;

pub fn run(mut god_object: GodObject) -> RisResult<()> {
    let mut is_running = true;

    let mut prev_instant = Instant::now();

    ris_log::info!("running main loop...");

    while is_running {
        let next_instant = Instant::now();
        let delta_time = next_instant - prev_instant;
        prev_instant = next_instant;

        // event pump
        god_object.keyboard.pre_events();

        for event in god_object.event_pump.poll_iter() {
            if let Event::Quit { .. } = event {
                ris_log::info!("quit event!");
                is_running = false;
            };

            if let Event::Window {
                win_event: WindowEvent::SizeChanged(w, h),
                ..
            } = event
            {
                god_object.event_window_resized = Some((w as u32, h as u32));
                ris_log::trace!("window changed size to {}x{}", w, h);
            }

            god_object.keyboard.handle_event(&event);
        }

        god_object.keyboard.post_events(
            god_object.event_pump.keyboard_state(),
            god_object.keyboard_util.mod_state(),
        );

        // logic ---------------------------------------------------------------
        let translation_speed = 1.0 * delta_time.as_secs_f32();
        let rotation_speed = FRAC_PI_2 * delta_time.as_secs_f32();

        let camera = &mut god_object.camera;
        let keyboard = &god_object.keyboard;

        // reset
        if keyboard.is_down(Scancode::Space) || keyboard.is_down(Scancode::Return) {
            camera.position = Default::default();
            camera.orientation = Default::default();
        }

        // translation
        if keyboard.is_hold(Scancode::W) {
            let axis = camera.orientation.rotate(Vec3::FORWARD);
            camera.position += axis * translation_speed;
        }

        if keyboard.is_hold(Scancode::A) {
            let axis = camera.orientation.rotate(Vec3::LEFT);
            camera.position += axis * translation_speed;
        }

        if keyboard.is_hold(Scancode::S) {
            let axis = camera.orientation.rotate(Vec3::BACKWARD);
            camera.position += axis * translation_speed;
        }

        if keyboard.is_hold(Scancode::D) {
            let axis = camera.orientation.rotate(Vec3::RIGHT);
            camera.position += axis * translation_speed;
        }

        if keyboard.is_hold(Scancode::Q) {
            let axis = camera.orientation.rotate(Vec3::DOWN);
            camera.position += axis * translation_speed;
        }

        if keyboard.is_hold(Scancode::E) {
            let axis = camera.orientation.rotate(Vec3::UP);
            camera.position += axis * translation_speed;
        }

        // rotation
        if keyboard.is_hold(Scancode::I) || keyboard.is_hold(Scancode::Up) {
            let axis = camera.orientation.rotate(Vec3::RIGHT);
            let rot = Quat::from_angle_axis(rotation_speed, axis);
            camera.orientation = rot * camera.orientation
        }

        if keyboard.is_hold(Scancode::J) || keyboard.is_hold(Scancode::Left) {
            let axis = camera.orientation.rotate(Vec3::UP);
            let rot = Quat::from_angle_axis(rotation_speed, axis);
            camera.orientation = rot * camera.orientation
        }

        if keyboard.is_hold(Scancode::K) || keyboard.is_hold(Scancode::Down) {
            let axis = camera.orientation.rotate(Vec3::LEFT);
            let rot = Quat::from_angle_axis(rotation_speed, axis);
            camera.orientation = rot * camera.orientation
        }

        if keyboard.is_hold(Scancode::L) || keyboard.is_hold(Scancode::Right) {
            let axis = camera.orientation.rotate(Vec3::DOWN);
            let rot = Quat::from_angle_axis(rotation_speed, axis);
            camera.orientation = rot * camera.orientation
        }

        if keyboard.is_hold(Scancode::U) {
            let axis = camera.orientation.rotate(Vec3::BACKWARD);
            let rot = Quat::from_angle_axis(rotation_speed, axis);
            camera.orientation = rot * camera.orientation
        }

        if keyboard.is_hold(Scancode::O) {
            let axis = camera.orientation.rotate(Vec3::FORWARD);
            let rot = Quat::from_angle_axis(rotation_speed, axis);
            camera.orientation = rot * camera.orientation
        }

        // gpu -----------------------------------------------------------------
        let args = GpuFrameArgs {
            delta_time,
            camera: &mut god_object.camera,
            event_window_resized: &mut god_object.event_window_resized,
        };
        god_object.gpu_frame.run(args)?;
    }

    Ok(())
}
