use sdl2::event::Event;
use sdl2::event::WindowEvent;

use ris_error::prelude::*;

use crate::god_object::GodObject;

pub fn run(mut god_object: GodObject) -> RisResult<()> {
    let mut is_running = true;

    while is_running {
        // event pump
        god_object.keyboard.pre_events();

        for event in god_object.event_pump.poll_iter() {
            if let Event::Quit { .. } = event {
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

        // logic
        let k = &god_object.keyboard;

        if k.is_down(sdl2::keyboard::Scancode::A) {
            ris_log::debug!("a");
        }
    }

    Ok(())
}
