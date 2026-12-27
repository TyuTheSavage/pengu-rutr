//! The boot screen's Saves picker (`pengvin pick-save`): the title hands it every playthrough and its story saves on
//! its input, and it prints the one picked as `<playthrough index><TAB><save key>`.

use std::cell::RefCell;
use std::io::Write;
use std::process::ExitCode;
use std::rc::Rc;

use pengvin_gui::controller::{Action, Direction, NavigationInput};
use pengvin_gui::slint::{ComponentHandle, Model, ModelRc, SharedString, VecModel};
use pengvin_gui::{Ink, PickWindow, SaveRow};

/// Its input is one line per playthrough (`P<TAB>name`, `A<TAB>name` for the active one) and per save
/// (`S<TAB>playthrough<TAB>key<TAB>title<TAB>detail`), and `B<TAB>position` when Nintendo buttons go by place: a long library is past what one argument can hold.
#[derive(clap::Args)]
pub struct Args {}

struct Save {
    playthrough: usize,
    slot: String,
    row: SaveRow,
}

/// The playthroughs, the active one's index, and every save.
fn parse(listing: &str) -> (Vec<String>, usize, Vec<Save>) {
    let (mut playthroughs, mut active, mut saves) = (Vec::new(), 0, Vec::new());
    for line in listing.lines() {
        let mut parts = line.split('\t');
        match (parts.next(), parts.next()) {
            (Some(kind @ ("P" | "A")), Some(name)) => {
                if kind == "A" {
                    active = playthroughs.len();
                }
                playthroughs.push(name.to_owned());
            }
            (Some("S"), Some(index)) => {
                let (Ok(playthrough), Some(slot), Some(title), Some(detail)) =
                    (index.parse(), parts.next(), parts.next(), parts.next())
                else {
                    continue;
                };
                let row = SaveRow { title: title.into(), detail: detail.into() };
                saves.push(Save { playthrough, slot: slot.to_owned(), row });
            }
            (Some("B"), Some("position")) => pengvin_linux::input::set_switch_labels(false),
            _ => {}
        }
    }
    (playthroughs, active, saves)
}

/// The rows of `playthrough`'s saves, in the order the title sent them.
fn rows(saves: &[Save], playthrough: usize) -> ModelRc<SaveRow> {
    ModelRc::new(VecModel::from(
        saves.iter().filter(|s| s.playthrough == playthrough).map(|s| s.row.clone()).collect::<Vec<_>>(),
    ))
}

fn picked(listing: &str) -> Result<Option<String>, pengvin_gui::slint::PlatformError> {
    let (playthroughs, active, saves) = parse(listing);
    let saves = Rc::new(saves);
    let ui = PickWindow::new()?;
    super::dress(ui.global::<Ink>(), ui.global::<pengvin_gui::Locale>());
    let names: Vec<SharedString> = playthroughs.iter().map(|p| p.as_str().into()).collect();
    ui.set_playthroughs(ModelRc::new(VecModel::from(names)));
    ui.set_playthrough(i32::try_from(active).unwrap_or(0));
    ui.set_saves(rows(&saves, active));
    let weak = ui.as_weak();
    let all = saves.clone();
    ui.on_playthrough_picked(move |index| {
        if let Some(ui) = weak.upgrade() {
            ui.set_saves(rows(&all, usize::try_from(index).unwrap_or(0)));
        }
    });
    let answer = Rc::new(RefCell::new(None::<String>));
    let (weak, given, all) = (ui.as_weak(), answer.clone(), saves.clone());
    ui.on_load(move |playthrough, row| {
        let playthrough = usize::try_from(playthrough).unwrap_or(0);
        let chosen = all.iter().filter(|s| s.playthrough == playthrough).nth(usize::try_from(row).unwrap_or(0));
        if let Some(save) = chosen {
            *given.borrow_mut() = Some(format!("{playthrough}\t{}", save.slot));
            if let Some(ui) = weak.upgrade() {
                let _ = ui.hide();
            }
        }
    });
    let weak = ui.as_weak();
    ui.on_cancel(move || {
        if let Some(ui) = weak.upgrade() {
            let _ = ui.hide();
        }
    });
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let pad = pads(ui.as_weak(), stop.clone());
    ui.run()?;
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Ok(pad) = pad {
        let _ = pad.join();
    }
    Ok(answer.take())
}

/// A pad drives the picker as the keyboard does: up and down pick a save, left, right and the shoulders the
/// playthrough, A loads, B cancels. The title leaves the pad alone while this window has the focus.
fn pads(
    weak: pengvin_gui::slint::Weak<PickWindow>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new().name("pick-save-pad".into()).spawn(move || {
        let mut pads = pengvin_linux::input::Controllers::default();
        let mut input = NavigationInput::default();
        let start = std::time::Instant::now();
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            let connected: Vec<_> =
                pads.connected(false).into_iter().filter(|(id, _)| pads.is_readable(*id))
                    .map(|(id, state)| (id, pads.by_label(id, state))).collect();
            let actions = input.poll(start.elapsed(), &connected);
            if !actions.is_empty()
                && weak.upgrade_in_event_loop(move |ui| actions.into_iter().for_each(|a| steer(&ui, a))).is_err()
            {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
    })
}

fn steer(ui: &PickWindow, action: Action) {
    ui.set_pad(true);
    let saves = ui.get_saves().row_count() as i32;
    let playthroughs = ui.get_playthroughs().row_count() as i32;
    let turn = |by: i32| {
        let next = ui.get_playthrough() + by;
        if (0..playthroughs).contains(&next) {
            ui.set_playthrough(next);
            ui.set_selected(0);
            ui.invoke_playthrough_picked(next);
        }
    };
    match action {
        Action::Move(Direction::Up) => ui.set_selected((ui.get_selected() - 1).max(0)),
        Action::Move(Direction::Down) => ui.set_selected((ui.get_selected() + 1).min((saves - 1).max(0))),
        Action::Move(Direction::Left) | Action::PreviousTab => turn(-1),
        Action::Move(Direction::Right) | Action::NextTab => turn(1),
        Action::Activate if saves > 0 => ui.invoke_load(ui.get_playthrough(), ui.get_selected()),
        Action::Activate => {}
        Action::Cancel => ui.invoke_cancel(),
    }
}

pub fn run(_: &Args) -> ExitCode {
    let listing = match std::io::read_to_string(std::io::stdin()) {
        Ok(listing) => listing,
        Err(error) => {
            eprintln!("pengvin: the saves picker cannot read its list: {error}");
            return ExitCode::FAILURE;
        }
    };
    match picked(&listing) {
        Ok(Some(text)) => {
            let mut out = std::io::stdout().lock();
            match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(_) => ExitCode::FAILURE,
            }
        }
        Ok(None) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("pengvin: the saves picker cannot open: {error}");
            ExitCode::FAILURE
        }
    }
}
