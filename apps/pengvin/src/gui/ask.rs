use std::cell::RefCell;
use std::io::Write;
use std::os::unix::process::CommandExt;
use std::process::{Command, ExitCode, Stdio};
use std::rc::Rc;

use pengvin_gui::slint::ComponentHandle;
use pengvin_gui::{AskWindow, Ink};
use pengvin_hle::settings::TextEntry;

#[derive(clap::Args)]
pub struct Args {
    heading: String,
    description: String,
    default: String,
    max: u32,
}

fn limit(text: &str, max: u32) -> String {
    text.chars().take(max as usize).collect()
}

fn typed(args: &Args) -> Result<Option<String>, pengvin_gui::slint::PlatformError> {
    let ui = AskWindow::new()?;
    super::dress(ui.global::<Ink>(), ui.global::<pengvin_gui::Locale>());
    ui.set_heading(args.heading.as_str().into());
    ui.set_description(args.description.as_str().into());
    ui.set_text(limit(&args.default, args.max).into());
    ui.set_max_length(i32::try_from(args.max).unwrap_or(i32::MAX));
    ui.on_count(|text| i32::try_from(text.chars().count()).unwrap_or(i32::MAX));
    ui.invoke_select_default();
    let answer = Rc::new(RefCell::new(None::<String>));
    let (weak, given) = (ui.as_weak(), answer.clone());
    ui.on_ok(move |text| {
        *given.borrow_mut() = Some(text.to_string());
        if let Some(ui) = weak.upgrade() {
            let _ = ui.hide();
        }
    });
    let weak = ui.as_weak();
    ui.on_cancel(move || {
        if let Some(ui) = weak.upgrade() {
            let _ = ui.hide();
        }
    });
    ui.run()?;
    Ok(answer.take())
}

pub fn run(args: &Args) -> ExitCode {
    match typed(args) {
        Ok(Some(text)) => {
            let mut out = std::io::stdout().lock();
            match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(_) => ExitCode::FAILURE,
            }
        }
        Ok(None) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("pengvin: the text entry cannot open: {error}");
            ExitCode::FAILURE
        }
    }
}

pub fn from_the_title(asked: &TextEntry) -> Option<String> {
    let max = asked.max.to_string();
    open_dialog(&["ask", &asked.heading, &asked.description, &asked.default, &max], "")
}

/// Runs this program's dialog `args` (a hidden command and its arguments) beside the title, with `input` on its
/// input, and returns what it printed, or `None` when it was dismissed or could not open.
pub fn open_dialog(args: &[&str], input: &str) -> Option<String> {
    let shown = ["WAYLAND_DISPLAY", "DISPLAY"]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()));
    if !shown {
        tracing::warn!("text entry: no display server, answered as dismissed");
        return None;
    }
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => {
            tracing::warn!(%error, "text entry: this program's own file is not known, answered as dismissed");
            return None;
        }
    };
    let mut dialog = Command::new(exe);
    dialog
        .args(args)
        .env("SLINT_BACKEND", "winit-software")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let title = std::process::id() as libc::pid_t;
    unsafe {
        dialog.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() != title {
                libc::_exit(1);
            }
            Ok(())
        });
    }
    let ran = dialog.spawn().and_then(|mut child| {
        // The dialog reads all of its input before it opens, and prints only once it closes. One that ends
        // before reading it all still has its exit waited for.
        if let Some(mut stdin) = child.stdin.take() {
            let _ = std::io::Write::write_all(&mut stdin, input.as_bytes());
        }
        child.wait_with_output()
    });
    match ran {
        Ok(output) if output.status.success() => Some(String::from_utf8_lossy(&output.stdout).into_owned()),
        Ok(output) => {
            tracing::info!(status = %output.status, "text entry: the dialog was dismissed");
            None
        }
        Err(error) => {
            tracing::warn!(%error, "text entry: the dialog could not start, answered as dismissed");
            None
        }
    }
}
