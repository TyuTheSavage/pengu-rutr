use std::cell::{Cell, RefCell};
use std::env;
use std::io::{self, Read};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use slint::{CloseRequestResponse, ComponentHandle, Timer, TimerMode};

// The launcher's languages; the installer does not keep a choice, so part of it goes unused here.
#[allow(dead_code)]
#[path = "../../../crates/pengvin-gui/src/locale.rs"]
mod locale;
#[path = "../../../crates/pengvin-gui/src/window.rs"]
mod window;

slint::include_modules!();

const SETUP: &str = include_str!("../setup.sh");

use locale::en;
const INSTALL: &str = include_str!("../../../install.sh");
const TOOLCHAIN: &str = include_str!("../../../rust-toolchain.toml");

fn command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut cmd = Command::new(program);
    for key in ["APPIMAGE", "APPDIR", "ARGV0", "OWD", "BASH_ENV", "ENV"] {
        cmd.env_remove(key);
    }
    if let Some(home) = env::var_os("HOME") {
        cmd.current_dir(home);
    }
    cmd.stdin(Stdio::null());
    cmd
}

fn setup(check: bool) -> Command {
    let mut cmd = command("/bin/bash");
    let mode = if check { "check" } else { "install" };
    cmd.args(["-c", SETUP, "setup.sh", mode, INSTALL, TOOLCHAIN]);
    cmd
}

fn open() -> io::Result<()> {
    let data = env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .unwrap_or_else(|| {
            PathBuf::from(env::var_os("HOME").unwrap_or_default()).join(".local/share")
        });
    let exe = data.join("PengVIn/current/pengvin");
    let entry = std::fs::read_to_string(data.join("applications/pengvin.desktop"))?;
    let mut cmd = if entry
        .lines()
        .any(|l| l.starts_with("Exec=") && l.contains("distrobox"))
    {
        let mut cmd = command("distrobox");
        cmd.args(["enter", "-n", "pengvin", "--"]).arg(exe);
        cmd
    } else {
        command(exe)
    };
    cmd.arg("gui").process_group(0).spawn()?;
    Ok(())
}

fn stage(ui: &Installer, step: i32, label: &str) {
    ui.set_step(step);
    ui.set_detail(label.into());
    ui.set_detail_value("".into());
    ui.set_percent(-1);
    ui.set_transfer("".into());
    ui.set_speed("".into());
}

fn progress(ui: &Installer, event: &str) {
    let (key, value) = event.split_once(' ').unwrap_or((event, ""));
    // A message's English text, and the value of its one placeholder.
    let (text, filler) = value.split_once('\t').unwrap_or((value, ""));
    match key {
        "machine" => {
            let (os, graphics) = value.split_once('\t').unwrap_or((value, ""));
            ui.set_machine(os.into());
            ui.set_graphics(graphics.into());
            stage(ui, 1, en("Checking packages"));
        }
        "warning" => ui.set_warning(text.into()),
        "existing" => ui.set_existing(true),
        "command" => ui.set_command(value.into()),
        "packages" => {
            ui.set_packages(text.into());
            ui.set_packages_value(filler.into());
            ui.set_detail(text.into());
            ui.set_detail_value(filler.into());
        }
        "rust" => {
            stage(ui, 2, en("Checking the toolchain"));
            ui.set_can_stop(true);
        }
        "rust-ready" => {
            ui.set_rust(text.into());
            ui.set_rust_value(filler.into());
        }
        "radicle" => stage(ui, 3, en("Checking the local node")),
        "sync" => stage(ui, 4, en("Fetching from Radicle")),
        "https" => stage(ui, 4, en("Fetching over HTTPS")),
        "cached" => stage(ui, 4, en("Checking the local copy")),
        "verify" => stage(ui, 4, en("Checking the signed source")),
        "build" => stage(ui, 5, en("Preparing the build")),
        "install" | "confirm" => {
            ui.set_can_stop(false);
            stage(ui, 5, en("Installing the launcher"));
        }
        "error" => {
            ui.set_failure(text.into());
            ui.set_failure_value(filler.into());
        }
        _ => {}
    }
}

fn log_line(ui: &Installer, raw: &[u8], log: &mut String) {
    let line = String::from_utf8_lossy(raw);
    let line = line.trim_end_matches(' ');
    if let Some(event) = line.strip_prefix("::pengvin::") {
        progress(ui, event);
        if !event.starts_with("error ") {
            return;
        }
    }
    let text = line.trim();
    // The log keeps English, as people share it: an error's value goes in its placeholder's place.
    let error = text.strip_prefix("::pengvin::error ").map(|error| match error.split_once('\t') {
        Some((text, value)) => locale::fill(text, "", value),
        None => error.to_owned(),
    });
    let text = error.as_deref().unwrap_or(text);
    if text.is_empty() {
        return;
    }
    if ui.get_step() == 4 {
        for (prefix, detail) in [
            ("Receiving objects:", en("Fetching over HTTPS")),
            ("Resolving deltas:", en("Unpacking source")),
        ] {
            if let Some((percent, rest)) = text.strip_prefix(prefix).and_then(|s| s.split_once('%'))
            {
                ui.set_detail(detail.into());
                ui.set_detail_value("".into());
                ui.set_percent(percent.trim().parse::<i32>().unwrap_or(-1).clamp(-1, 100));
                let transfer = rest
                    .trim_end_matches(", done.")
                    .split_once(", ")
                    .map_or("", |(_, tail)| tail);
                let (size, speed) = transfer.split_once(" | ").unwrap_or((transfer, ""));
                ui.set_transfer(size.into());
                ui.set_speed(speed.into());
            }
        }
    } else if ui.get_step() == 5 && text.starts_with("Compiling ") {
        if let Some(name) = text.split_whitespace().nth(1) {
            ui.set_detail(en("Compiling {name}").into());
            ui.set_detail_value(name.into());
        }
    } else if ui.get_step() == 2
        && let Some(status) = text.strip_prefix("info: ")
    {
        ui.set_detail(status.into());
        ui.set_detail_value("".into());
    }
    if !log.is_empty() {
        log.push('\n');
    }
    log.extend(text.chars().filter(|c| !c.is_control()));
    if log.len() > 48 * 1024 {
        let from = log.ceil_char_boundary(log.len() - 40 * 1024);
        let end = log[from..].find('\n').map_or(from, |pos| from + pos + 1);
        log.drain(..end);
    }
}

struct Run {
    child: Child,
    input: Receiver<Vec<u8>>,
    partial: Vec<u8>,
    log: String,
    started: Instant,
    stopping: Option<Instant>,
    check: bool,
}

impl Run {
    fn start(check: bool) -> io::Result<Self> {
        let (mut reader, writer) = io::pipe()?;
        let child = setup(check)
            .process_group(0)
            .stdout(writer.try_clone()?)
            .stderr(writer)
            .spawn()?;
        let (sender, input) = mpsc::sync_channel(32);
        std::thread::spawn(move || {
            let mut buf = [0; 8192];
            while let Ok(n) = reader.read(&mut buf) {
                if n == 0 || sender.send(buf[..n].to_vec()).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            input,
            check,
            partial: Vec::new(),
            log: String::new(),
            started: Instant::now(),
            stopping: None,
        })
    }

    fn signal(&self, signal: i32) {
        unsafe { libc::killpg(self.child.id() as i32, signal) };
    }

    fn tick(&mut self, ui: &Installer) -> io::Result<bool> {
        if self
            .stopping
            .is_some_and(|when| when.elapsed() >= Duration::from_secs(4))
        {
            self.signal(libc::SIGKILL);
        }
        let seconds = self.started.elapsed().as_secs();
        ui.set_elapsed(format!("{}:{:02}", seconds / 60, seconds % 60).into());
        let mut changed = false;
        let mut eof = false;
        for _ in 0..32 {
            match self.input.try_recv() {
                Ok(bytes) => {
                    for b in bytes {
                        if b == b'\n' || b == b'\r' || self.partial.len() >= 8192 {
                            log_line(ui, &self.partial, &mut self.log);
                            self.partial.clear();
                            changed = true;
                        } else {
                            self.partial.push(b);
                        }
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    eof = true;
                    if !self.partial.is_empty() {
                        log_line(ui, &self.partial, &mut self.log);
                        self.partial.clear();
                        changed = true;
                    }
                    break;
                }
            }
        }
        if changed {
            ui.set_output(self.log.as_str().into());
        }
        if !eof {
            return Ok(false);
        }
        let Some(status) = self.child.try_wait()? else {
            return Ok(false);
        };
        ui.set_can_stop(false);
        if self.stopping.is_some() {
            ui.set_state(State::Stopped);
            ui.set_failure("".into());
            ui.set_failure_value("".into());
        } else if !status.success() {
            if ui.get_failure().is_empty() {
                let reason = self
                    .log
                    .lines()
                    .last()
                    .unwrap_or(en("Check the installation log and try again."));
                ui.set_failure(reason.chars().take(180).collect::<String>().into());
                ui.set_failure_value("".into());
            }
            ui.set_show_log(true);
            ui.set_state(State::Failed);
        } else if self.check {
            ui.set_state(State::Ready);
        } else {
            ui.set_step(6);
            ui.set_state(State::Installed);
        }
        Ok(true)
    }
}

#[derive(Default)]
struct Controller {
    run: RefCell<Option<Run>>,
    timer: Timer,
    approved: Cell<bool>,
}

impl Controller {
    fn begin(self: &Rc<Self>, ui: &Installer, check: bool) {
        if self.run.borrow().is_some() {
            return;
        }
        ui.set_attempt(ui.get_attempt() + 1);
        ui.set_state(if check {
            State::Checking
        } else {
            State::Running
        });
        ui.set_failure("".into());
        ui.set_failure_value("".into());
        ui.set_warning("".into());
        ui.set_output("".into());
        ui.set_elapsed("0:00".into());
        ui.set_show_log(!check);
        ui.set_can_stop(false);
        ui.set_existing(false);
        ui.set_rust("".into());
        ui.set_rust_value("".into());
        ui.set_packages("".into());
        ui.set_packages_value("".into());
        ui.set_command("".into());
        stage(ui, 0, en("Checking this computer"));
        match Run::start(check) {
            Ok(run) => self.run.replace(Some(run)),
            Err(error) => {
                ui.set_failure(en("Could not start the installer: {error}").into());
                ui.set_failure_value(error.to_string().into());
                ui.set_state(State::Failed);
                return;
            }
        };
        let owner = Rc::downgrade(self);
        let window = ui.as_weak();
        self.timer
            .start(TimerMode::Repeated, Duration::from_millis(100), move || {
                let (Some(owner), Some(ui)) = (owner.upgrade(), window.upgrade()) else {
                    return;
                };
                let mut task = owner.run.borrow_mut();
                let Some(run) = task.as_mut() else { return };
                match run.tick(&ui) {
                    Ok(false) => return,
                    Ok(true) => {}
                    Err(error) => {
                        ui.set_failure(error.to_string().into());
                        ui.set_failure_value("".into());
                        ui.set_state(State::Failed);
                    }
                }
                owner.timer.stop();
                task.take();
            });
    }

    fn stop(&self, ui: &Installer) {
        if ui.get_can_stop()
            && let Some(run) = self.run.borrow_mut().as_mut()
        {
            ui.set_can_stop(false);
            ui.set_state(State::Stopping);
            run.stopping = Some(Instant::now());
            run.signal(libc::SIGTERM);
        }
    }
}

// COMMIT: the commit the installer is built from, written by build.rs.
include!(concat!(env!("OUT_DIR"), "/commit.rs"));

/// The release and the commit the installer is built from, as `v0.3.1 · 2fcd3478`; the release alone without a commit.
fn version() -> String {
    match COMMIT {
        "" => format!("v{}", env!("CARGO_PKG_VERSION")),
        commit => format!("v{} · {commit}", env!("CARGO_PKG_VERSION")),
    }
}

/// Shows the window in the desktop's language, and in another one picked from the title bar.
fn languages(ui: &Installer) {
    let languages = locale::languages();
    let system = languages.iter().position(|language| std::ptr::eq(language, locale::system())).unwrap_or(0);
    let names: Vec<slint::SharedString> = std::iter::once(en("System language").into())
        .chain(languages.iter().map(|language| language.name.as_str().into()))
        .collect();
    ui.set_languages(slint::ModelRc::new(slint::VecModel::from(names)));
    let words = ui.global::<Locale>();
    words.on_lookup(|code, source| locale::lookup(&code, &source).into());
    words.on_fill(|text: slint::SharedString, name: slint::SharedString, value: slint::SharedString| locale::fill(&text, &name, &value).into());
    let weak = ui.as_weak();
    let choose = move |choice: i32| {
        let Some(ui) = weak.upgrade() else { return };
        // The first choice follows the desktop; the others are the languages in order.
        let picked = usize::try_from(choice - 1).ok().filter(|&index| index < languages.len());
        let index = picked.unwrap_or(system);
        ui.global::<Locale>().set_language(languages[index].code.into());
        ui.set_language_index(if picked.is_some() { choice } else { 0 });
        ui.set_language_short(languages[index].short().into());
    };
    choose(0);
    ui.on_pick_language(choose);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    match env::args().nth(1).as_deref() {
        None | Some("install") => {}
        Some("--check") => std::process::exit(setup(true).status()?.code().unwrap_or(1)),
        Some("--version") => {
            println!("PengVIn Installer {}", version());
            return Ok(());
        }
        _ => {
            eprintln!("Usage: PengVIn-Installer-x86_64.AppImage [--check | --version]");
            std::process::exit(2);
        }
    }
    let ui = Installer::new()?;
    ui.set_version(version().into());
    languages(&ui);
    ui.on_minimize_requested(window::minimize(ui.as_weak()));
    let controller = Rc::new(Controller::default());
    let weak = ui.as_weak();
    let job = controller.clone();
    ui.on_start(move || {
        if let Some(ui) = weak.upgrade() {
            if ui.get_state() == State::Ready {
                job.approved.set(true);
            }
            job.begin(&ui, !job.approved.get());
        }
    });
    let weak = ui.as_weak();
    let job = controller.clone();
    ui.on_check(move || {
        if let Some(ui) = weak.upgrade()
            && matches!(ui.get_state(), State::Ready | State::Failed | State::Stopped)
        {
            job.approved.set(false);
            job.begin(&ui, true);
        }
    });
    let weak = ui.as_weak();
    let job = controller.clone();
    ui.on_stop(move || {
        if let Some(ui) = weak.upgrade() {
            job.stop(&ui);
        }
    });
    let weak = ui.as_weak();
    ui.on_open(move || {
        if let Some(ui) = weak.upgrade() {
            match open() {
                Ok(()) => {
                    let _ = ui.hide();
                }
                Err(error) => {
                    ui.set_failure(en("Could not open PengVIn: {error}").into());
                    ui.set_failure_value(error.to_string().into());
                }
            }
        }
    });
    let weak = ui.as_weak();
    ui.window().on_close_requested(move || {
        if let Some(ui) = weak.upgrade()
            && matches!(ui.get_state(), State::Running | State::Stopping)
        {
            ui.invoke_stop();
            return CloseRequestResponse::KeepWindowShown;
        }
        CloseRequestResponse::HideWindow
    });
    controller.begin(&ui, true);
    if let Err(error) = ui.run() {
        if controller.approved.get() || env::var_os("SLINT_BACKEND").is_some() {
            return Err(error.into());
        }
        return Err(Command::new(env::current_exe()?)
            .env("SLINT_BACKEND", "winit-software")
            .exec()
            .into());
    }
    Ok(())
}
