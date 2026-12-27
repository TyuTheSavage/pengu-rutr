use std::collections::HashMap;
use std::path::Path;

use pengvin_gui::locale::en;
use pengvin_gui::slint::{ComponentHandle, TimerMode};
use pengvin_gui::{DataRow, FieldRow, LocalFile, Permission, Privacy, Record, Tone};
use pengvin_link::Access;

use super::reports::Told;
use super::{App, open, post, s, said, short, view, worded};
use crate::diagnostics::{self, Consent, Delivery, Entry, Evidence, Field, Snapshot};
use crate::run::clock;

const PERMISSIONS: [(&str, &str, &str); 3] = [
    (
        "performance",
        en("Performance"),
        en("Frame rates, stutters and system details."),
    ),
    (
        "stability",
        en("Stability"),
        en("Failures and system details, without memory dumps."),
    ),
    (
        "mods",
        en("Mod names"),
        en("Names and versions of your mods, in stability reports."),
    ),
];

const ITEMS_PER_ROW: usize = 12;

pub(super) struct Read {
    pub snapshot: Snapshot,
    pub told: HashMap<String, Told>,
}

impl Read {
    fn now(known: &[String]) -> anyhow::Result<Self> {
        let snapshot = diagnostics::snapshot()?;
        let told = snapshot
            .entries
            .iter()
            .filter(|entry| {
                entry.manual && entry.status != "deleting" && !known.contains(&entry.id)
            })
            .filter_map(|entry| {
                Some((
                    entry.id.clone(),
                    Told::read(&diagnostics::inspect(&entry.id).ok()?)?,
                ))
            })
            .collect();
        Ok(Self { snapshot, told })
    }
}

/// When something happened, in English for the window to translate: today and yesterday with the time it also
/// returns in place of {time}; an earlier day as its date and time, which need no translating.
pub(super) fn stamp(at: u64) -> (String, String) {
    let at = at as libc::time_t;
    let now = clock::now();
    let day = clock::date(at);
    let time = clock::journal(at)
        .get(11..16)
        .unwrap_or_default()
        .to_owned();
    if day == clock::date(now) {
        (en("Today, {time}").to_owned(), time)
    } else if day == clock::date(now - 86_400) {
        (en("Yesterday, {time}").to_owned(), time)
    } else {
        (format!("{day}, {time}"), String::new())
    }
}

/// [`stamp`] as one text in the window's language, for a place that takes no value beside its text.
pub(super) fn stamped(at: u64) -> String {
    let (when, time) = stamp(at);
    said(&when, &[("time", &time)])
}

pub(super) fn day(at: u64) -> String {
    let at = at as libc::time_t;
    let now = clock::now();
    let day = clock::date(at);
    if day == clock::date(now) {
        en("Today").to_owned()
    } else if day == clock::date(now - 86_400) {
        en("Yesterday").to_owned()
    } else {
        day
    }
}

pub(super) fn size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1 << 20 {
        format!("{:.1} KiB", bytes as f64 / 1024.)
    } else {
        format!("{:.1} MiB", bytes as f64 / 1_048_576.)
    }
}

pub(super) fn status(status: &str) -> (&str, Tone) {
    match status {
        "recording" => (en("Recording"), Tone::Quiet),
        "local" => (en("On this PC"), Tone::Quiet),
        "unconfirmed" => (en("Delivery unconfirmed"), Tone::Warn),
        "queued" => (en("Waiting to send"), Tone::Quiet),
        "sent" => (en("Sent"), Tone::Ok),
        "deleting" => (en("Deleting"), Tone::Quiet),
        "failed" => (en("Couldn’t send"), Tone::Warn),
        "received" => (en("Received"), Tone::Ok),
        "investigating" => (en("Investigating"), Tone::Accent),
        "needs_info" => (en("Needs details"), Tone::Warn),
        "fix_in_progress" => (en("Fix in progress"), Tone::Accent),
        "fixed" => (en("Fixed"), Tone::Ok),
        "closed" => (en("Closed"), Tone::Quiet),
        other => (other, Tone::Quiet),
    }
}

fn kind(kind: &str) -> &str {
    match kind {
        "performance" => en("Performance statistics"),
        "stability" => en("Stability report"),
        "bug" => en("Problem report"),
        other => other,
    }
}

pub(super) fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            ["png", "jpg", "jpeg"]
                .iter()
                .any(|known| extension.eq_ignore_ascii_case(known))
        })
}

pub(super) fn is_dump(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("dmp"))
}

pub(super) fn evidence_kind(item: &Evidence) -> &'static str {
    match item.kind.as_str() {
        "screenshot" => en("Screenshot"),
        "capture" => en("Performance capture"),
        "controls" => en("Controls capture"),
        "prompts" => en("Prompts after resuming"),
        "mods" => en("Mod versions"),
        "crash" if is_dump(&item.path) => en("Crash dump"),
        "crash" => en("Crash report"),
        _ => en("Marked moment"),
    }
}

pub(super) fn local_file(item: &Evidence) -> LocalFile {
    let (when, time) = stamp(item.created);
    LocalFile {
        path: s(item.path.to_string_lossy()),
        name: s(item.path.file_name().unwrap_or_default().to_string_lossy()),
        kind: s(evidence_kind(item)),
        when: s(&when),
        when_time: s(time),
        size: s(size(item.bytes)),
        image: is_image(&item.path),
        sensitive: item.kind == "crash" || is_dump(&item.path),
        attached: false,
    }
}

pub(super) fn failure(entry: &Entry) -> &'static str {
    match entry.failure.as_str() {
        "expired" => en("The attachments expired before delivery finished."),
        "expired_report" => en("The report expired before delivery was confirmed."),
        "unreadable" => en("PengVIn couldn’t read the saved report."),
        "refused" => en("The server rejected this report."),
        "file_refused" => en("The server rejected an attachment."),
        "file_changed" => en("A saved attachment is missing or damaged."),
        "busy" => en("The server is busy. PengVIn will try again."),
        "unreachable" => en("Couldn’t reach the server. PengVIn will try again."),
        "interrupted" => en("The transfer stopped. PengVIn will try again."),
        "note" => en("The server hasn’t accepted your follow-up yet."),
        _ if entry.status == "failed" => en("The server didn’t accept this delivery."),
        _ => "",
    }
}

pub(super) fn record(entry: &Entry) -> Record {
    let (label, tone) = status(&entry.status);
    let (when, time) = stamp(entry.created);
    Record {
        id: s(&entry.id),
        title: s(kind(&entry.kind)),
        when: s(when),
        when_time: s(time),
        size: s(size(entry.bytes)),
        failure: s(failure(entry)),
        can_retry: entry.can_retry,
        status: s(label),
        tone,
    }
}

fn spaced(name: &str) -> String {
    let mut out = String::new();
    for (index, letter) in name.chars().enumerate() {
        if letter.is_uppercase() && index > 0 {
            out.push(' ');
            out.extend(letter.to_lowercase());
        } else {
            out.push(letter);
        }
    }
    out
}

fn field_rows(fields: &[Field], entries: &[Entry]) -> Vec<FieldRow> {
    let mut rows = Vec::new();
    for (key, title, _) in PERMISSIONS {
        let mut group = "";
        let mut first = true;
        for field in fields.iter().filter(|field| field.permission == key) {
            if first {
                first = false;
                rows.push(FieldRow {
                    level: 0,
                    key: s(key),
                    text: s(title),
                    added: false,
                    values: entries
                        .iter()
                        .any(|entry| entry.kind == key && entry.status != "deleting"),
                });
            }
            let (owner, name) = field
                .name
                .split_once('.')
                .unwrap_or(("", field.name.as_str()));
            if owner != group {
                group = owner;
                rows.push(FieldRow {
                    level: 1,
                    key: s(key),
                    text: s(spaced(owner)),
                    added: false,
                    values: false,
                });
            }
            rows.push(FieldRow {
                level: 2,
                key: s(key),
                text: s(name),
                added: field.added,
                values: false,
            });
        }
    }
    rows
}

fn scalar(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn flatten(label: &str, value: &serde_json::Value, rows: &mut Vec<DataRow>) {
    let under = |key: &str| {
        if label.is_empty() {
            key.to_owned()
        } else {
            format!("{label}.{key}")
        }
    };
    match value {
        serde_json::Value::Object(map) if !map.is_empty() => {
            for (key, item) in map {
                flatten(&under(key), item, rows);
            }
        }
        serde_json::Value::Array(items)
            if items.iter().any(|item| item.is_object() || item.is_array()) =>
        {
            for (index, item) in items.iter().enumerate() {
                flatten(&under(&(index + 1).to_string()), item, rows);
            }
        }
        serde_json::Value::Array(items) if !items.is_empty() => {
            for (index, part) in items.chunks(ITEMS_PER_ROW).enumerate() {
                let first = index * ITEMS_PER_ROW;
                let name = if items.len() > ITEMS_PER_ROW {
                    format!("{label} [{}…{}]", first + 1, first + part.len())
                } else {
                    label.to_owned()
                };
                rows.push(DataRow {
                    label: s(name),
                    value: s(part.iter().map(scalar).collect::<Vec<_>>().join(", ")),
                    empty: false,
                });
            }
        }
        serde_json::Value::Null | serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
            rows.push(DataRow {
                label: s(label),
                value: s(""),
                empty: true,
            });
        }
        other => rows.push(DataRow {
            label: s(label),
            value: s(scalar(other)),
            empty: false,
        }),
    }
}

pub(super) fn system_rows(
    context: &pengvin_core::diagnostics::Environment,
) -> Result<Vec<DataRow>, String> {
    let mut rows = data_rows(&serde_json::to_string(context).map_err(|error| error.to_string())?)?;
    rows.retain(|row| !row.empty);
    for row in &mut rows {
        let label = match row.label.as_str() {
            "cpu" => en("Processor"),
            "gpu" => en("Graphics card"),
            "gpu_arch" => en("Graphics architecture"),
            "architecture" => en("Processor architecture"),
            "cores" => en("Processor cores"),
            "threads" => en("Processor threads"),
            "driver" => en("Graphics driver"),
            "kernel" => en("Linux kernel"),
            "device" => en("Graphics device ID"),
            "vendor" => en("Graphics vendor ID"),
            "integrated" => en("Integrated graphics"),
            "ram_gib" => en("Memory in GiB"),
            "vram_mib" => en("Video memory in MiB"),
            "memory_limit_mib" => en("Memory limit in MiB"),
            "version" => en("PengVIn version"),
            "channel" => en("Update channel"),
            "build" => en("Build type"),
            "revision" => en("Source revision"),
            "dirty" => en("Modified build"),
            "mods" => en("Number of mods"),
            "preset" => en("Graphics preset"),
            "pcie_lanes" => en("PCIe lanes"),
            "rebar" => en("Resizable BAR"),
            "refresh_hz" => en("Refresh rate in Hz"),
            "render" => en("Render resolution"),
            "output" => en("Display resolution"),
            "hdr" => "HDR",
            "vsync" => "VSync",
            "upscaler" => en("Upscaler"),
            "frame_generation" => en("Frame generation"),
            "ray_tracing" => en("Ray tracing"),
            "window_system" => en("Window system"),
            "shader_cache" => en("Shader cache"),
            "test_settings" => en("Test settings"),
            other => other,
        };
        if matches!(row.label.as_str(), "render" | "output") {
            row.value = s(row.value.replace(", ", " × "));
        } else if matches!(row.value.as_str(), "true" | "false") {
            row.value = s(if row.value == "true" { en("Yes") } else { en("No") });
        }
        row.label = s(label);
    }
    Ok(rows)
}

pub(super) fn data_rows(json: &str) -> Result<Vec<DataRow>, String> {
    let value: serde_json::Value = serde_json::from_str(json).map_err(|error| error.to_string())?;
    let mut rows = Vec::new();
    match &value {
        serde_json::Value::Object(map) => {
            for (key, item) in map {
                flatten(
                    if key == "report" { "" } else { key.as_str() },
                    item,
                    &mut rows,
                );
            }
        }
        other => flatten("", other, &mut rows),
    }
    Ok(rows)
}

impl App {
    pub(super) fn privacy(&self) -> Privacy<'_> {
        self.ui.global::<Privacy>()
    }

    pub(super) fn save_access(&self, access: Access) -> Access {
        if let Err(error) = access.save() {
            self.app()
                .set_message(s(worded(&self.ui, en("Couldn’t save your choice: {error}"), &[("error", &error.to_string())])));
        }
        self.read_access()
    }

    pub(super) fn read_access(&self) -> Access {
        let access = Access::current();
        let blocked = access == Access::Blocked;
        self.privacy().set_blocked(blocked);
        if access != Access::Experiments {
            self.lab().set_intro(true);
        }
        if blocked {
            let mut desk = self.desk.borrow_mut();
            desk.retry.stop();
            desk.resync.clear();
            self.studio_data.replace(Default::default());
        }
        access
    }

    pub(super) fn refresh_reports(&self) {
        self.deliver_reports(Delivery::Status);
    }

    pub(super) fn retry_report(&self, id: String) {
        self.deliver_reports(Delivery::Retry(id));
    }

    fn deliver_reports(&self, delivery: Delivery) {
        let mut desk = self.desk.borrow_mut();
        if !desk.live || self.privacy().get_blocked() && delivery != Delivery::Due {
            return;
        }
        if desk.delivering {
            if !desk.resync.contains(&delivery) {
                desk.resync.push_back(delivery);
            }
            return;
        }
        desk.retry.stop();
        desk.delivering = true;
        let interactive = delivery != Delivery::Due;
        self.privacy().set_busy(interactive);
        std::thread::spawn(move || {
            let result = diagnostics::refresh(delivery);
            let retry = diagnostics::retry_in();
            post(move |app| {
                let next = {
                    let mut desk = app.desk.borrow_mut();
                    desk.delivering = false;
                    desk.resync.pop_front()
                };
                app.privacy().set_busy(false);
                if interactive
                    && !app.privacy().get_blocked()
                    && let Err(error) = result
                {
                    app.app().set_message(s(error));
                }
                app.read_diagnostics(false);
                if let Some(delivery) = next {
                    app.deliver_reports(delivery);
                } else if let Some(delay) = retry
                    && !app.privacy().get_blocked()
                {
                    app.desk
                        .borrow()
                        .retry
                        .start(TimerMode::SingleShot, delay, || {
                            post(|app| app.deliver_reports(Delivery::Due));
                        });
                }
            });
        });
    }

    pub(super) fn read_diagnostics(&self, sync: bool) {
        if !self.desk.borrow().live {
            return;
        }
        let mut desk = self.desk.borrow_mut();
        desk.reading += 1;
        let reading = desk.reading;
        let open = self.reports().get_open_id();
        let known: Vec<String> = desk
            .told
            .keys()
            .filter(|id| id.as_str() != open.as_str())
            .cloned()
            .collect();
        drop(desk);
        std::thread::spawn(move || {
            let read = Read::now(&known);
            post(move |app| {
                if app.desk.borrow().reading == reading {
                    match read {
                        Ok(read) => app.show_diagnostics(read),
                        Err(error) => {
                            tracing::warn!("Reading diagnostics: {error:#}");
                            app.privacy()
                                .set_error(s(en("Couldn’t refresh reports and privacy settings.")));
                        }
                    }
                }
            });
        });
        if sync {
            self.deliver_reports(Delivery::Due);
        }
    }

    pub(super) fn show_diagnostics(&self, read: Read) {
        let Read { snapshot, told } = read;
        let fields = &snapshot.fields;
        let privacy = self.privacy();
        privacy.set_error(s(""));
        let allowed = |key: &str| match key {
            "performance" => snapshot.consent.performance,
            "stability" => snapshot.consent.stability,
            "mods" => snapshot.consent.mods,
            _ => false,
        };
        let added = |key: &str| {
            if snapshot.changed {
                fields
                    .iter()
                    .filter(|field| field.permission == key && field.added)
                    .count()
            } else {
                0
            }
        };
        privacy.set_permissions(view::model(
            PERMISSIONS
                .iter()
                .map(|&(key, title, help)| Permission {
                    key: s(key),
                    title: s(title),
                    help: s(help),
                    on: allowed(key),
                    fields: fields
                        .iter()
                        .filter(|field| field.permission == key)
                        .count() as i32,
                    added: added(key) as i32,
                })
                .collect(),
        ));
        privacy.set_invite(snapshot.invite);
        privacy.set_changed(snapshot.changed);
        privacy.set_added(
            PERMISSIONS
                .iter()
                .map(|&(key, ..)| added(key))
                .sum::<usize>() as i32,
        );
        privacy.set_dumps(snapshot.consent.dumps);
        privacy.set_records(view::model(snapshot.entries.iter().map(record).collect()));
        privacy.set_files(view::model(
            snapshot.evidence.iter().map(local_file).collect(),
        ));
        let shown: Vec<Field> = if snapshot.changed {
            fields.clone()
        } else {
            fields
                .iter()
                .cloned()
                .map(|field| Field {
                    added: false,
                    ..field
                })
                .collect()
        };
        privacy.set_fields(view::model(field_rows(&shown, &snapshot.entries)));
        let open = privacy.get_open_id();
        match snapshot
            .entries
            .iter()
            .find(|entry| entry.id == open.as_str())
        {
            Some(entry) => privacy.set_open(record(entry)),
            None => self.close_record(),
        }
        {
            let mut desk = self.desk.borrow_mut();
            if desk.snapshot.epoch != snapshot.epoch {
                desk.context = None;
            }
            desk.told.retain(|id, _| {
                snapshot
                    .entries
                    .iter()
                    .any(|entry| &entry.id == id && entry.status != "deleting")
            });
            desk.told.extend(told);
            desk.snapshot = snapshot;
        }
        self.show_reports();
    }

    pub(super) fn open_record(&self, entry: &Entry) {
        self.close_record();
        self.privacy().set_open_id(s(&entry.id));
        self.privacy().set_open(record(entry));
    }

    fn close_record(&self) {
        let privacy = self.privacy();
        privacy.set_open_id(s(""));
        privacy.set_open_rows(Default::default());
        privacy.set_open_json(s(""));
        privacy.set_open_error(s(""));
    }

    pub(super) fn inspect_record(&self, id: &str) {
        let Some(entry) = self
            .desk
            .borrow()
            .snapshot
            .entries
            .iter()
            .find(|entry| entry.id == id)
            .cloned()
        else {
            return;
        };
        self.open_record(&entry);
        if entry.status == "deleting" {
            return self.privacy().set_open_error(s(en("Deletion requested.")));
        }
        let id = id.to_owned();
        std::thread::spawn(move || {
            let result = diagnostics::inspect(&id);
            post(move |app| app.show_record(&id, result));
        });
    }

    pub(super) fn show_record(&self, id: &str, result: Result<String, String>) {
        let privacy = self.privacy();
        if privacy.get_open_id().as_str() != id {
            return;
        }
        match result.and_then(|json| Ok((data_rows(&json)?, json))) {
            Ok((rows, json)) => {
                privacy.set_open_rows(view::model(rows));
                privacy.set_open_json(s(json));
            }
            Err(error) => privacy.set_open_error(s(worded(&self.ui, en("Couldn’t read this record: {error}"), &[("error", &error)]))),
        }
    }

    fn last_values(&self, key: &str) {
        let newest = self
            .desk
            .borrow()
            .snapshot
            .entries
            .iter()
            .find(|entry| entry.kind == key && entry.status != "deleting")
            .map(|entry| entry.id.clone());
        if let Some(id) = newest {
            self.inspect_record(&id);
        }
    }

    pub(super) fn export_record(&self, id: &str) {
        let Some(entry) = self
            .desk
            .borrow()
            .snapshot
            .entries
            .iter()
            .find(|entry| entry.id == id)
            .cloned()
        else {
            return;
        };
        let name = format!(
            "pengvin-{}-{}.json",
            entry.kind,
            entry.id.get(..8).unwrap_or(&entry.id)
        );
        let Some(path) = pengvin_gui::pick_save_file(&worded(&self.ui, en("Export record"), &[]), &name) else {
            return;
        };
        std::thread::spawn(move || {
            let result = diagnostics::export(&entry.id, &path);
            post(move |app| match result {
                Ok(()) => app.success(worded(&app.ui, en("Record saved to {file}"), &[("file", &short(&path))])),
                Err(error) => app
                    .app()
                    .set_message(s(worded(&app.ui, en("Couldn’t export the record: {error}"), &[("error", &error)]))),
            });
        });
    }

    /// Makes `change` off the UI thread; a failure says `what`, English with the error in place of {error}.
    pub(super) fn changed_diagnostics(
        &self,
        what: &'static str,

        change: impl FnOnce() -> Result<(), String> + Send + 'static,
    ) {
        std::thread::spawn(move || {
            let result = change();
            post(move |app| {
                if let Err(error) = result {
                    app.app().set_message(s(worded(&app.ui, what, &[("error", &error)])));
                }
                app.read_diagnostics(true);
            });
        });
    }

    pub(super) fn erase_record(&self, id: &str) {
        if self.privacy().get_open_id().as_str() == id {
            self.close_record();
        }
        let id = id.to_owned();
        self.changed_diagnostics(en("Couldn’t delete the record: {error}"), move || {
            diagnostics::erase(&id)
        });
    }

    fn allow(&self, key: &str, on: bool) {
        let epoch = self.desk.borrow().snapshot.epoch;
        let mut consent: Consent = self.desk.borrow().snapshot.consent;
        match key {
            "performance" => consent.performance = on,
            "stability" => consent.stability = on,
            "mods" => consent.mods = on,
            "dumps" => consent.dumps = on,
            _ => return,
        }
        self.changed_diagnostics(en("Couldn’t save the choice: {error}"), move || {
            diagnostics::save(consent, epoch)
        });
    }

    pub(super) fn show_folder(path: &str) {
        if let Some(folder) = Path::new(path).parent() {
            open(&folder.to_string_lossy());
        }
    }

    pub(super) fn wire_privacy(self: &std::rc::Rc<Self>) {
        let privacy = self.privacy();
        let me = self.clone();
        privacy.set_blocked(Access::current() == Access::Blocked);
        privacy.on_set_blocked(move |blocked| {
            me.save_access(if blocked {
                Access::Blocked
            } else {
                Access::Ask
            });
            me.read_diagnostics(!blocked);
        });
        let me = self.clone();
        privacy.on_allow(move |key, on| me.allow(&key, on));
        let me = self.clone();
        privacy.on_dismiss(move || {
            me.changed_diagnostics(en("Couldn’t save the choice: {error}"), diagnostics::dismiss)
        });
        let me = self.clone();
        privacy.on_inspect(move |id| me.inspect_record(&id));
        let me = self.clone();
        privacy.on_last_values(move |key| me.last_values(&key));
        let me = self.clone();
        privacy.on_close(move || me.close_record());
        let me = self.clone();
        privacy.on_export(move || me.export_record(&me.privacy().get_open_id()));
        let me = self.clone();
        privacy.on_erase(move |id| me.erase_record(&id));
        let me = self.clone();
        privacy.on_erase_all(move || {
            me.close_record();
            me.changed_diagnostics(en("Couldn’t delete everything: {error}"), diagnostics::erase_all);
        });
        let me = self.clone();
        privacy.on_erase_file(move |path| {
            let path = std::path::PathBuf::from(path.as_str());
            me.changed_diagnostics(en("Couldn’t delete the file: {error}"), move || {
                diagnostics::erase_evidence(&path)
            });
        });
        privacy.on_show_file(|path| Self::show_folder(&path));
        let me = self.clone();
        privacy.on_reload(move || me.read_diagnostics(false));
        let me = self.clone();
        privacy.on_refresh(move || me.refresh_reports());
        let me = self.clone();
        privacy.on_retry(move || me.retry_report(me.privacy().get_open_id().to_string()));
    }
}
