use std::path::PathBuf;

use ris_error::prelude::*;
use ris_log::log::LogMode;
use ris_log::log_level::LogLevel;
use ris_log::log::IAppender;

use crate::console_appender::ConsoleAppender;
use crate::god_object::GodObject;

const LOG_MODE: LogMode = LogMode::Seq;
const LOG_LEVEL: LogLevel = LogLevel::Trace;

pub fn run() -> RisResult<()> {
    // parse cli args
    //let splats = vec![PathBuf::from("/home/Rismosch/repos/data/zimmer.ply")];
    let splats = vec![PathBuf::from("/home/Rismosch/repos/data/models/bicycle/point_cloud/iteration_30000/point_cloud.ply")];
    let gltfs = vec![PathBuf::from("/home/Rismosch/repos/data/Suzanne.glb")];
    //let gltfs = vec![PathBuf::from("/home/Rismosch/repos/data/humane_rigging_chapter_05.glb")];

    //let raw_args = std::env::args().collect::<Vec<_>>();
    //if raw_args.len() <= 1 {
    //    eprintln!("usage:");
    //    eprintln!("    cargo run -- [splat/gltf ...]");
    //    return Ok(());
    //}
    //
    //let mut splats = vec![];
    //let mut gltfs = vec![];

    //for raw_arg in raw_args.into_iter().skip(1) {
    //    let path = PathBuf::from(raw_arg);
    //    if !std::fs::exists(&path)? {
    //        eprintln!("ERROR: \"{}\" does not exist", path.display());
    //        return Ok(());
    //    }

    //    let mut magic = [0u8; 4];
    //    let mut file = std::fs::File::open(&path)?;
    //    ris_io::read(&mut file, &mut magic)?;

    //    let magic4 = &magic;
    //    let magic3 = &magic[0..3];

    //    let magic_ply = [0x70, 0x6C, 0x79];
    //    let magic_gltf = [0x67, 0x6C, 0x54, 0x46];

    //    if *magic3 == magic_ply {
    //        splats.push(path);
    //    } else if *magic4 == magic_gltf {
    //        gltfs.push(path);
    //    } else {
    //        let magic_string = magic.iter()
    //            .map(|x| format!("{:02X}", x))
    //            .collect::<Vec<_>>()
    //            .join(", ");

    //        eprintln!("unkown file format");
    //        eprintln!("file:  \"{}\"", path.display());
    //        eprintln!("magic: \"[{}]\"", magic_string);

    //        return Ok(())
    //    }
    //}

    // setup error hooks
    unsafe {
        ris_error::BACKTRACE_HOOK = Some(ris_error_backtrace_callback);
        ris_error::FATAL_LOG_HOOK = Some(ris_error_fatal_log_callback);
        ris_error::MESSAGE_BOX_HOOK = Some(show_message_box);
    }

    // setup logging
    let console_appender = Box::new(ConsoleAppender);
    let appenders: Vec<Box<dyn IAppender + Send>> = vec![console_appender];
    let _log_guard = ris_log::log::init(LOG_MODE, LOG_LEVEL, appenders);

    // setup engine
    let god_object = GodObject::new(&splats, &gltfs)?;

    // run main loop
    crate::main_loop::run(god_object)
}

//==============================================================================
// Callbacks
//==============================================================================
fn ris_error_backtrace_callback(_backtrace: &std::backtrace::Backtrace) {
    ris_log::warning!(
        "created backtrace. this operation is expensive. excessive use may cost performance"
    );
}

fn ris_error_fatal_log_callback(message: &str) {
    ris_log::fatal!("{}", message);
}

fn show_message_box(message: &str) {
    let show_message_result = sdl2::messagebox::show_simple_message_box(
        sdl2::messagebox::MessageBoxFlag::ERROR,
        "Fatal Error",
        &message,
        None,
    );

    if let Err(e) = show_message_result {
        ris_log::error!("failed to show message box: {}", e);
    }
}
