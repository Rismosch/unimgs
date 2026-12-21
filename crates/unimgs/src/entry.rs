use ris_error::prelude::*;
use ris_log::log::LogMode;
use ris_log::log_level::LogLevel;
use ris_log::log::IAppender;

use crate::console_appender::ConsoleAppender;
use crate::god_object::GodObject;

const LOG_MODE: LogMode = LogMode::Seq;
const LOG_LEVEL: LogLevel = LogLevel::Trace;

pub fn run() -> RisResult<()> {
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
    let god_object = GodObject::new()?;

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
