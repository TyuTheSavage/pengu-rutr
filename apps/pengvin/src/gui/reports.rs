mod picture;

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use pengvin_core::diagnostics::perf::{Clip, ClipPhase, Incident, IncidentKind, Phase};
use pengvin_core::diagnostics::{Environment, TEXT_LIMIT, TeamReply};
use crate::logging::{Level, Line};
use pengvin_gui::locale::{self, en};
use pengvin_gui::slint::{self, ComponentHandle, SharedString};
use pengvin_gui::{Cover, DataRow, LocalFile, Note, Offer, Page, ReportItem, Reports};

use super::logs::Output;
use super::privacy::{
    day, evidence_kind, is_dump, is_image, local_file, record, size, stamp, stamped, status,
};
use super::{App, post, s, said, view, worded};
use crate::diagnostics::marker::{Mark, Origin};
use crate::diagnostics::{
    self, Category, Delivery, Draft, EXTENSIONS, Entry, Evidence, FILE_BYTES, MAX_FILES, Snapshot,
    TOTAL_BYTES,
};
use crate::revision;
use crate::run::failure::Failure;
use crate::run::nouveau;
use crate::setup::Step;

const CATEGORIES: [(Category, &str, &str); 9] = [
    (Category::Graphics, "graphics", en("Graphics")),
    (Category::Performance, "performance", en("Performance")),
    (Category::Controls, "controls", en("Controls")),
    (Category::Mission, "mission", en("Mission")),
    (Category::Audio, "audio", en("Audio")),
    (Category::Mods, "mods", en("Mods")),
    (Category::Installation, "installation", en("Installation")),
    (Category::Crash, "crash", en("Crash")),
    (Category::Other, "other", en("Other")),
];

const OFFERED_MOST: usize = 5;
const RECORDS_MOST: usize = 2;
const EXCERPT_MOST: usize = 24;
const ROW_MOST: usize = 1024;
const INDENTED_MOST: usize = 4 * FILE_BYTES;
const CHART_WIDTH: f32 = 1000.0;
const CHART_HEIGHT: f32 = 200.0;

pub(super) struct Told {
    pub category: String,
    pub actual: String,
    pub expected: String,
    pub files: usize,
    pub context: bool,
    pub notes: Vec<(String, bool)>,
    pub replies: Vec<TeamReply>,
}

impl Told {
    pub(super) fn read(json: &str) -> Option<Self> {
        let value: serde_json::Value = serde_json::from_str(json).ok()?;
        let data = &value["report"]["payload"]["data"];
        let text = |key: &str| data[key].as_str().unwrap_or_default().to_owned();
        Some(Self {
            category: text("category"),
            actual: text("actual"),
            expected: text("expected"),
            files: data["files"].as_array().map_or(0, Vec::len),
            context: value["report"]["environment"].is_object(),
            replies: value
                .get("replies")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default(),
            notes: value["follow_up"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|note| {
                    (
                        note["text"].as_str().unwrap_or_default().to_owned(),
                        note["sent"].as_bool().unwrap_or(false),
                    )
                })
                .collect(),
        })
    }

    fn title(&self) -> &str {
        CATEGORIES
            .iter()
            .find(|(_, key, _)| *key == self.category)
            .map_or(en("Problem report"), |(.., label)| *label)
    }
}

struct Attached {
    file: diagnostics::Included,
    kind: String,
    origin: Option<PathBuf>,
    record: Option<String>,
    sensitive: bool,
}

#[derive(Default)]
struct Exported {
    id: String,
    name: String,
    title: String,
    /// English, with `when_time` in place of its placeholder, if it has one.
    when: String,
    when_time: String,
    content: Vec<u8>,
    origin: Option<PathBuf>,
    sensitive: bool,
}

struct Listing {
    text: String,
    starts: Vec<usize>,
}

#[derive(serde::Deserialize)]
struct Frames {
    incident: Incident,
}

#[derive(Default)]
struct Chart {
    line: String,
    mark: f32,
    worst_x: f32,
    worst_y: f32,
    worst: String,
    top: String,
    before: String,
    after: String,
}

struct Preview {
    listing: Listing,
    chart: Option<Chart>,
}

enum Body {
    Rows(Vec<DataRow>),
    Lines(Preview),
}

pub(super) struct Trouble {
    step: Option<Step>,
    id: String,
    title: String,
    name: &'static str,
    text: String,
    at: u64,
}

enum Sheet {
    Context(Environment),
    Record(Exported),
}

enum Pending {
    File(Exported, diagnostics::Selection),
    Record(Exported),
}

enum Prepared {
    Picture(PathBuf, image::RgbImage),
    Text(Exported, Preview),
    Binary(Exported),
}

impl Pending {
    fn read(self, remaining: usize) -> anyhow::Result<Prepared> {
        let item = match self {
            Self::File(mut item, selection) => {
                let bytes = selection.read(remaining)?;
                if let Some(source) = item.origin.as_ref().filter(|source| is_image(source)) {
                    return Ok(Prepared::Picture(source.clone(), picture::decode(&bytes)?));
                }
                item.content = bytes;
                item
            }
            Self::Record(mut item) => {
                item.content = diagnostics::record_bytes(&item.id).map_err(anyhow::Error::msg)?;
                item
            }
        };
        if is_text(Path::new(&item.name)) {
            let preview = Preview::new(&item.name, &item.content);
            Ok(Prepared::Text(item, preview))
        } else {
            Ok(Prepared::Binary(item))
        }
    }
}

struct Review {
    source: PathBuf,
    pixels: image::RgbImage,
    covers: Vec<[f32; 4]>,
}

#[derive(Default)]
pub(super) struct Desk {
    pub reading: u64,
    pub delivering: bool,
    pub resync: VecDeque<Delivery>,
    pub retry: pengvin_gui::slint::Timer,
    pub snapshot: Snapshot,
    pub told: HashMap<String, Told>,
    category: Option<Category>,
    files: Vec<Attached>,
    waiting: VecDeque<Pending>,
    review: Option<Review>,
    pub(super) context: Option<Environment>,
    sheet: Option<Sheet>,
    trouble: Option<Trouble>,
    staged: u32,
    newest: bool,
    pub live: bool,
}

impl Desk {
    pub(super) fn failed(&mut self, trouble: Trouble) {
        self.trouble = Some(trouble);
    }

    pub(super) fn mended(&mut self, step: Option<Step>) {
        if self
            .trouble
            .as_ref()
            .is_some_and(|trouble| trouble.step == step)
        {
            self.trouble = None;
        }
    }

    fn bytes(&self) -> usize {
        self.files
            .iter()
            .map(|entry| entry.file.content.len())
            .sum()
    }

    fn noted(&self) -> bool {
        self.trouble.as_ref().is_some_and(|trouble| {
            self.files
                .iter()
                .any(|file| file.record.as_deref() == Some(trouble.id.as_str()))
        })
    }
}

fn faulty(line: &Line) -> bool {
    let text = line.text.trim_start();
    line.level == Some(Level::Error)
        || text.contains(": error")
        || ["error:", "error[", "ERROR:", "fatal:", "Traceback"]
            .iter()
            .any(|mark| text.starts_with(mark))
}

fn scrub(line: &str, home: &str) -> String {
    let mut text = if home.len() > 1 {
        line.replace(home, "~")
    } else {
        line.to_owned()
    };
    let mut from = 0;
    while let Some(found) = text[from..].find("://") {
        let start = from + found + 3;
        let end = text[start..]
            .find(['/', ' ', '\'', '"'])
            .map_or(text.len(), |end| start + end);
        if let Some(at) = text[start..end].rfind('@') {
            text.replace_range(start..=start + at, "");
        }
        from = start;
    }
    text
}

/// What a screenshot is called once `areas` of it are covered.
pub(super) fn hidden(areas: usize) -> String {
    match areas {
        0 => en("Screenshot").to_owned(),
        1 => en("1 area hidden").to_owned(),
        count => said(en("{count} areas hidden"), &[("count", &count.to_string())]),
    }
}

impl Trouble {
    pub(super) fn new(
        step: Option<Step>,
        stage: &str,
        target: &str,
        failure: &Failure,
        output: &Output,
    ) -> Self {
        let home = pengvin_core::paths::home();
        let home = home.to_string_lossy();
        let (title, name, mut text) = match step {
            Some(step) => (
                said(en("{component} installation error"), &[("component", &said(step.title(), &[]))]),
                "pengvin-installation-error.txt",
                format!("Dependency: {}\n", step.title()),
            ),
            None if target.is_empty() => (
                en("PengVIn update error").to_owned(),
                "pengvin-update-error.txt",
                String::new(),
            ),
            None => (
                en("PengVIn update error").to_owned(),
                "pengvin-update-error.txt",
                format!("Update to: {target}\n"),
            ),
        };
        let stage = stage.trim_end_matches('…');
        if !stage.is_empty() {
            text += &format!("Step: {stage}\n");
        }
        text += &format!(
            "Failure: {}\nMessage: {}\nLauncher: {} ({})\n",
            failure.kind(),
            scrub(failure.message(), &home),
            revision::SHORT,
            revision::DATE
        );
        let mut lines = output.lines().skip_while(|line| !faulty(line));
        if let Some(first) = lines.next() {
            text += &format!("\n{}\n", scrub(first.text.trim_end(), &home));
            for line in lines
                .take(EXCERPT_MOST - 1)
                .take_while(|line| !faulty(line))
            {
                text += &scrub(line.text.trim_end(), &home);
                text.push('\n');
            }
        }
        let at = crate::run::clock::now() as u64;
        Self {
            step,
            id: format!("launcher-{at}"),
            title,
            name,
            text,
            at,
        }
    }

    pub(super) fn switch(at: u64, log: &str) -> Self {
        let home = pengvin_core::paths::home();
        let home = home.to_string_lossy();
        let mut text = format!("Launcher: {} ({})\n", revision::SHORT, revision::DATE);
        for line in log.lines() {
            text += &scrub(line, &home);
            text.push('\n');
        }
        Self {
            step: Some(Step::Nouveau),
            id: format!("driver-switch-{at}"),
            title: en("Driver switch error").to_owned(),
            name: "pengvin-driver-switch-error.txt",
            text,
            at,
        }
    }
}

fn name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn is_text(path: &Path) -> bool {
    matches!(extension(path).as_str(), "json" | "txt" | "log")
}

fn sensitive(item: &Evidence) -> bool {
    is_dump(&item.path) || (item.kind == "crash" && extension(&item.path) == "txt")
}

fn indent(json: &str) -> Option<String> {
    serde_json::from_str::<serde::de::IgnoredAny>(json).ok()?;
    let mut out = Vec::with_capacity(json.len() + json.len() / 2);
    let (mut depth, mut quoted, mut escaped, mut opened) = (0, false, false, false);
    for &byte in json.as_bytes() {
        if quoted {
            out.push(byte);
            quoted = escaped || byte != b'"';
            escaped = !escaped && byte == b'\\';
            continue;
        }
        if byte.is_ascii_whitespace() {
            continue;
        }
        if out.len() > INDENTED_MOST {
            return None;
        }
        let closes = matches!(byte, b'}' | b']');
        if closes {
            depth -= 1;
        }
        if opened != closes {
            out.push(b'\n');
            out.resize(out.len() + depth * 2, b' ');
        }
        opened = matches!(byte, b'{' | b'[');
        out.push(byte);
        match byte {
            b'"' => quoted = true,
            b'{' | b'[' => depth += 1,
            b':' => out.push(b' '),
            b',' => {
                out.push(b'\n');
                out.resize(out.len() + depth * 2, b' ');
            }
            _ => {}
        }
    }
    String::from_utf8(out).ok()
}

impl Listing {
    fn new(content: &[u8], json: bool) -> Self {
        let raw = String::from_utf8_lossy(content);
        let indented = if json { indent(&raw) } else { None };
        let text = indented.unwrap_or_else(|| raw.into_owned());
        let mut starts = Vec::new();
        let mut at = 0;
        for line in text.split_inclusive('\n') {
            let end = at + line.trim_end_matches(['\n', '\r']).len();
            let mut from = at;
            loop {
                starts.push(from);
                let mut next = from + ROW_MOST;
                if next >= end {
                    break;
                }
                while !text.is_char_boundary(next) {
                    next -= 1;
                }
                from = next;
            }
            at += line.len();
        }
        if starts.is_empty() {
            starts.push(0);
        }
        Self { text, starts }
    }
}

impl slint::Model for Listing {
    type Data = SharedString;

    fn row_count(&self) -> usize {
        self.starts.len()
    }

    fn row_data(&self, row: usize) -> Option<SharedString> {
        let from = *self.starts.get(row)?;
        let to = self
            .starts
            .get(row + 1)
            .map_or(self.text.len(), |next| *next);
        Some(self.text[from..to].trim_end_matches(['\n', '\r']).into())
    }

    fn model_tracker(&self) -> &dyn slint::ModelTracker {
        &()
    }
}

fn ceiling(ms: f32) -> f32 {
    let ms = ms.max(1.0);
    let unit = 10f32.powi(ms.log10().floor() as i32);
    [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
        .into_iter()
        .map(|step| step * unit)
        .find(|top| *top >= ms)
        .unwrap_or(ms)
}

impl Chart {
    fn read(content: &[u8]) -> Option<Self> {
        let clip = serde_json::from_slice::<Frames>(content)
            .ok()?
            .incident
            .clip?;
        let (slowest, worst) = clip
            .frame_us
            .iter()
            .copied()
            .enumerate()
            .max_by_key(|(_, us)| *us)
            .filter(|(_, us)| *us != 0)?;
        let total: f64 = clip.frame_us.iter().map(|us| f64::from(*us)).sum();
        let top = ceiling(worst as f32 / 1000.0);
        let across = |us: f64| (us / total) as f32;
        let down = |us: u32| 1.0 - (us as f32 / 1000.0 / top).min(1.0);
        let mut chart = Self {
            worst_y: down(worst),
            worst: format!("{:.1} ms", worst as f32 / 1000.0),
            top: format!("{top} ms"),
            ..Self::default()
        };
        let last = clip.frame_us.len() - 1;
        let (mut elapsed, mut marked, mut drawn, mut peak) = (0.0, total, 0.0, 0);
        for (frame, us) in clip.frame_us.iter().copied().enumerate() {
            if frame == slowest {
                chart.worst_x = across(elapsed + f64::from(us) / 2.0);
            }
            elapsed += f64::from(us);
            if frame == clip.trigger as usize {
                marked = elapsed;
            }
            peak = peak.max(us);
            let to = across(elapsed) * CHART_WIDTH;
            if to - drawn < 1.0 && frame != last {
                continue;
            }
            let pen = if chart.line.is_empty() { "M 0" } else { " V" };
            let level = down(peak) * CHART_HEIGHT;
            let _ = write!(chart.line, "{pen} {level:.1} H {to:.1}");
            drawn = to;
            peak = 0;
        }
        chart.mark = across(marked);
        chart.before = format!("{:.1}", marked / 1e6);
        chart.after = format!("{:.1}", (total - marked) / 1e6);
        Some(chart)
    }
}

impl Preview {
    fn new(file: &str, content: &[u8]) -> Self {
        Self {
            listing: Listing::new(content, extension(Path::new(file)) == "json"),
            chart: file
                .ends_with("-frames.json")
                .then(|| Chart::read(content))
                .flatten(),
        }
    }
}

fn wanted(category: Option<Category>) -> &'static [&'static str] {
    match category {
        Some(Category::Graphics) => &["screenshot", "mark"],
        Some(Category::Performance) => &["capture", "mark"],
        Some(Category::Controls) => &["controls", "mark", "prompts"],
        Some(Category::Mission) => &["mark", "screenshot"],
        Some(Category::Crash) => &["crash", "mark"],
        Some(Category::Mods) => &["mods", "mark"],
        Some(Category::Audio | Category::Installation) => &["mark"],
        Some(Category::Other) | None => &["mark", "crash", "screenshot", "capture", "controls"],
    }
}

fn recorded(category: Option<Category>) -> &'static [&'static str] {
    match category {
        Some(Category::Performance) => &["performance", "stability"],
        Some(
            Category::Graphics
            | Category::Mission
            | Category::Mods
            | Category::Installation
            | Category::Crash,
        ) => &["stability"],
        Some(Category::Controls | Category::Audio) => &[],
        Some(Category::Other) | None => &["stability", "performance"],
    }
}

fn file_kind(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "dmp" => en("Crash dump"),
        "pvlight" => en("Performance capture"),
        "pvprof" => en("Profile"),
        "log" | "txt" => en("Log"),
        _ => en("File"),
    }
}

fn latest(entry: &Entry) -> String {
    if entry.sequence == 0 {
        entry.status.clone()
    } else {
        format!("{}:{}", entry.status, entry.sequence)
    }
}

fn notable(status: &str) -> bool {
    matches!(
        status,
        "investigating" | "needs_info" | "fix_in_progress" | "fixed" | "closed"
    )
}

fn step(status: &str) -> i32 {
    match status {
        "sent" | "received" => 0,
        "investigating" | "needs_info" => 1,
        "fix_in_progress" => 2,
        "fixed" => 3,
        _ => -1,
    }
}

impl App {
    pub(super) fn reports(&self) -> Reports<'_> {
        self.ui.global::<Reports>()
    }

    fn item(&self, entry: &Entry, news: bool) -> ReportItem {
        let (label, tone) = status(&entry.status);
        ReportItem {
            id: s(&entry.id),
            title: s(self
                .desk
                .borrow()
                .told
                .get(&entry.id)
                .map_or(en("Problem report"), Told::title)),
            when: s(day(entry.created)),
            status: s(label),
            tone,
            news,
        }
    }

    fn news(&self) -> Vec<String> {
        let entries: Vec<Entry> = self
            .desk
            .borrow()
            .snapshot
            .entries
            .iter()
            .filter(|entry| entry.manual)
            .cloned()
            .collect();
        let live = self.desk.borrow().live;
        let mut states = self.state.borrow().preferences.report_states().clone();
        let before = states.clone();
        states.retain(|id, _| entries.iter().any(|entry| &entry.id == id));
        let mut news = Vec::new();
        for entry in &entries {
            let current = latest(entry);
            if states.get(&entry.id) == Some(&current) {
                continue;
            }
            if entry.sequence > 0 || notable(&entry.status) {
                news.push(entry.id.clone());
            } else {
                states.insert(entry.id.clone(), current);
            }
        }
        if states != before && live {
            let saved = self
                .state
                .borrow_mut()
                .preferences
                .set_report_states(states);
            self.preference_saved(saved);
        }
        news
    }

    fn seen(&self, entry: &Entry) {
        let mut states = self.state.borrow().preferences.report_states().clone();
        let current = latest(entry);
        if states.get(&entry.id) != Some(&current) && self.desk.borrow().live {
            states.insert(entry.id.clone(), current);
            let saved = self
                .state
                .borrow_mut()
                .preferences
                .set_report_states(states);
            self.preference_saved(saved);
        }
    }

    fn fresh(&self) -> Vec<Evidence> {
        let seen = self.state.borrow().preferences.evidence_seen();
        let desk = self.desk.borrow();
        let Some(lead) = desk.snapshot.evidence.iter().find(|item| {
            item.created > seen
                && matches!(item.kind.as_str(), "mark" | "crash")
                && !sensitive(item)
        }) else {
            return Vec::new();
        };
        let stem = lead
            .path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let mut group = vec![lead.clone()];
        group.extend(
            desk.snapshot
                .evidence
                .iter()
                .filter(|item| {
                    item.path != lead.path
                        && item.kind != "mods"
                        && !sensitive(item)
                        && name(&item.path).starts_with(&stem)
                })
                .cloned(),
        );
        group
    }

    pub(super) fn show_reports(&self) {
        let reports = self.reports();
        let news = self.news();
        let entries: Vec<Entry> = self
            .desk
            .borrow()
            .snapshot
            .entries
            .iter()
            .filter(|entry| entry.manual)
            .cloned()
            .collect();
        reports.set_items(view::model(
            entries
                .iter()
                .map(|entry| self.item(entry, news.contains(&entry.id)))
                .collect(),
        ));
        reports.set_categories(super::strings(CATEGORIES.map(|(.., label)| label)));
        reports.set_text_limit(TEXT_LIMIT as i32);
        let state = self.state.borrow();
        let new_reply = |entry: &Entry| {
            entry.sequence > 0
                && state
                    .preferences
                    .report_states()
                    .get(&entry.id)
                    .and_then(|seen| seen.split_once(':'))
                    .and_then(|(_, sequence)| sequence.parse::<i64>().ok())
                    != Some(entry.sequence)
        };
        let flagged = entries.iter().find(|entry| {
            news.contains(&entry.id)
                && (new_reply(entry) || matches!(entry.status.as_str(), "needs_info" | "fixed"))
        });
        match flagged {
            Some(entry) if new_reply(entry) => {
                reports.set_news_id(s(&entry.id));
                reports.set_news_title(s(en("The team replied to your report")));
                reports.set_news_detail(s(self
                    .desk
                    .borrow()
                    .told
                    .get(&entry.id)
                    .map_or("", Told::title)));
            }
            Some(entry) if entry.status == "fixed" => {
                reports.set_news_id(s(&entry.id));
                reports.set_news_title(s(en("A problem you reported is fixed")));
                reports.set_news_detail(s(entry
                    .fixed_in
                    .as_ref()
                    .map(|build| said(en("Build {build}"), &[("build", build)]))
                    .unwrap_or_default()));
            }
            Some(entry) => {
                reports.set_news_id(s(&entry.id));
                reports.set_news_title(s(en("A report of yours needs more details")));
                reports.set_news_detail(s(""));
            }
            None => reports.set_news_id(s("")),
        }
        drop(state);
        match self.fresh().first() {
            Some(lead) => {
                reports.set_offer_title(s(if lead.kind == "crash" {
                    en("The title crashed")
                } else {
                    en("You marked a problem during play")
                }));
                reports.set_offer_detail(s(stamped(lead.created)));
            }
            None => reports.set_offer_title(s("")),
        }
        self.show_draft();
        let open = reports.get_open_id();
        let newest = std::mem::take(&mut self.desk.borrow_mut().newest);
        if newest && let Some(entry) = entries.first() {
            self.select_report(&entry.id);
        } else if !open.is_empty() {
            match entries.iter().find(|entry| entry.id == open.as_str()) {
                Some(entry) => self.show_track(entry),
                None => reports.set_open_id(s("")),
            }
        }
    }

    pub(super) fn show_draft(&self) {
        let reports = self.reports();
        let desk = self.desk.borrow();
        reports.set_category(
            desk.category
                .and_then(|chosen| {
                    CATEGORIES
                        .iter()
                        .position(|(category, ..)| *category == chosen)
                })
                .map_or(-1, |index| index as i32),
        );
        reports.set_attachments(view::model(
            desk.files
                .iter()
                .enumerate()
                .map(|(index, entry)| LocalFile {
                    path: s(index.to_string()),
                    name: s(&entry.file.name),
                    kind: s(&entry.kind),
                    size: s(size(entry.file.content.len() as u64)),
                    image: is_image(Path::new(&entry.file.name)),
                    sensitive: entry.sensitive,
                    attached: true,
                    ..Default::default()
                })

                .collect(),
        ));
        let total = desk.bytes() as u64;
        reports.set_attachments_size(s(if desk.files.is_empty() { String::new() } else { size(total) }));
        reports.set_attachments_limit(s(size(TOTAL_BYTES as u64)));
        let kinds = wanted(desk.category);
        let taken = |path: &Path| {
            desk.files
                .iter()
                .any(|file| file.origin.as_deref() == Some(path))
        };
        let mut offered: Vec<&Evidence> = desk
            .snapshot
            .evidence
            .iter()
            .filter(|item| kinds.contains(&item.kind.as_str()) && !taken(&item.path))
            .collect();
        offered.sort_by_key(|item| {
            (
                kinds.iter().position(|kind| *kind == item.kind),
                std::cmp::Reverse(item.created),
            )
        });
        let mut suggestions: Vec<Offer> = offered
            .into_iter()
            .take(OFFERED_MOST)
            .map(|item| Offer {
                file: LocalFile {
                    sensitive: sensitive(item),
                    ..local_file(item)
                },
                review: is_image(&item.path) || is_text(&item.path),
            })
            .collect();
        if desk.live && desk.category == Some(Category::Performance) {
            for path in crate::light::list()
                .into_iter()
                .filter(|path| !taken(path.as_path()))
                .take(OFFERED_MOST.saturating_sub(suggestions.len()))
            {
                let Ok(meta) = path.metadata() else { continue };
                let created = meta
                    .modified()
                    .ok()
                    .and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |at| at.as_secs());
                suggestions.push(Offer {
                    file: local_file(&Evidence {
                        path,
                        kind: "capture".into(),
                        created,
                        bytes: meta.len(),
                    }),
                    review: false,
                });
            }
        }
        let missing = desk.category == Some(Category::Controls)
            && !desk
                .snapshot
                .evidence
                .iter()
                .any(|item| item.kind == "controls")
            && !desk
                .files
                .iter()
                .any(|file| file.kind == "Controls capture");
        reports.set_hint(s(if missing {
            en("No controls capture yet. Record one from the PengVIn menu during play.")
        } else {
            ""
        }));
        reports.set_suggestions(view::model(suggestions));
        let kinds = recorded(desk.category);
        let mut records: Vec<&Entry> = desk
            .snapshot
            .entries
            .iter()
            .filter(|entry| {
                kinds.contains(&entry.kind.as_str())
                    && !matches!(entry.status.as_str(), "recording" | "deleting")
            })
            .filter(|entry| {
                !desk
                    .files
                    .iter()
                    .any(|file| file.record.as_deref() == Some(entry.id.as_str()))
            })
            .collect();
        records.sort_by_key(|entry| {
            (
                std::cmp::Reverse(entry.created),
                kinds.iter().position(|kind| *kind == entry.kind),
            )
        });
        reports.set_records(view::model(
            records.into_iter().take(RECORDS_MOST).map(record).collect(),
        ));
        let trouble = desk
            .trouble
            .as_ref()
            .filter(|_| desk.category == Some(Category::Installation) && !desk.noted());
        reports.set_trouble(
            trouble.map_or_else(LocalFile::default, |trouble| LocalFile {
                kind: s(&trouble.title),
                when: s(stamp(trouble.at).0),
                when_time: s(stamp(trouble.at).1),
                size: s(size(trouble.text.len() as u64)),
                ..Default::default()
            }),
        );
        reports.set_has_context(
            desk.context.is_some()
                || desk.snapshot.context.is_some()
                || self
                    .state
                    .borrow()
                    .snapshot
                    .as_ref()
                    .is_some_and(|view| view.loaded.is_ok()),
        );
        reports.set_with_context(desk.context.is_some());
    }

    fn show_track(&self, entry: &Entry) {
        let reports = self.reports();
        reports.set_open(self.item(entry, false));
        reports.set_open_step(step(&entry.status));
        reports.set_open_stuck(entry.status == "needs_info");
        reports.set_open_note(s(if entry.status == "local" {
            en("This report is saved only on this PC.")
        } else if entry.status == "unconfirmed" {
            en("Delivery stopped. The team may have received a copy.")
        } else {
            ""
        }));
        reports.set_failure(s(super::privacy::failure(entry)));
        reports.set_can_retry(entry.can_retry);
        reports.set_open_pr(entry.fix_pr.map_or(0, |number| number as i32));
        reports.set_open_fixed_in(s(entry.fixed_in.as_deref().unwrap_or_default()));
        reports.set_open_can_reply(entry.can_reply);
        let desk = self.desk.borrow();
        let told = desk
            .told
            .get(&entry.id)
            .filter(|_| entry.status != "deleting");
        let mut replies = told
            .into_iter()
            .flat_map(|told| &told.replies)
            .rev()
            .map(|reply| {
                let (when, time) = stamp(reply.created);
                pengvin_gui::TeamMessage { text: s(&reply.text), when: s(when), when_time: s(time) }
            })
            .collect::<Vec<_>>();
        if replies.is_empty() && !entry.reply.is_empty() {
            replies.push(pengvin_gui::TeamMessage {
                text: s(&entry.reply),
                ..Default::default()
            });
        }
        reports.set_open_replies(view::model(replies));
        reports.set_open_actual(s(told.map_or("", |told| told.actual.as_str())));
        reports.set_open_expected(s(told.map_or("", |told| told.expected.as_str())));
        let files = told.map_or(0, |told| told.files);
        reports.set_open_files(s(match files {
            0 => "",
            1 => en("1 file attached"),
            _ => en("{count} files attached"),
        }));
        reports.set_open_file_count(i32::try_from(files).unwrap_or(i32::MAX));
        reports.set_open_context(told.is_some_and(|told| told.context));
        reports.set_open_notes(view::model(
            told.into_iter()
                .flat_map(|told| &told.notes)
                .map(|(text, sent)| Note {
                    text: s(text),
                    waiting: !sent,
                })
                .collect(),
        ));
    }

    pub(super) fn select_report(&self, id: &str) {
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
        let reports = self.reports();
        reports.set_open_id(s(id));
        reports.set_problem(s(""));
        reports.set_follow_up(s(""));
        self.seen(&entry);
        self.show_track(&entry);
        if reports.get_news_id().as_str() == id {
            reports.set_news_id(s(""));
        }
        if entry.status != "deleting" {
            let id = id.to_owned();
            std::thread::spawn(move || {
                let told = diagnostics::inspect(&id)
                    .ok()
                    .and_then(|json| Told::read(&json));
                post(move |app| {
                    if let Some(told) = told {
                        app.desk.borrow_mut().told.insert(id.clone(), told);
                    }
                    if app.reports().get_open_id().as_str() == id {
                        let entry = app
                            .desk
                            .borrow()
                            .snapshot
                            .entries
                            .iter()
                            .find(|entry| entry.id == id)
                            .cloned();
                        if let Some(entry) = entry {
                            app.show_track(&entry);
                        }
                    }
                });
            });
        }
    }

    fn refuse(&self, path: &Path, bytes: u64) -> Option<String> {
        let desk = self.desk.borrow();
        let known = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str()));
        let total = desk.bytes() as u64;
        let file = name(path);
        if !known {
            Some(worded(&self.ui, en("{file} is not a kind of file a report takes."), &[("file", &file)]))
        } else if bytes == 0 {
            Some(worded(&self.ui, en("{file} is empty."), &[("file", &file)]))
        } else if bytes > FILE_BYTES as u64 {
            let text = worded(&self.ui, en("{file} is larger than {size}."), &[("file", &file)]);
            Some(locale::fill(&text, "size", &size(FILE_BYTES as u64)))
        } else if desk.files.len() + desk.waiting.len() + usize::from(desk.review.is_some())
            >= MAX_FILES
        {
            Some(worded(&self.ui, en("A report holds up to {count} files."), &[("count", &MAX_FILES.to_string())]))
        } else if total + bytes > TOTAL_BYTES as u64 {
            Some(worded(&self.ui, en("Attachments hold up to {size} in total."), &[("size", &size(TOTAL_BYTES as u64))]))
        } else {
            None
        }
    }

    fn offer_file(&self, path: PathBuf) {
        {
            let desk = self.desk.borrow();
            if desk
                .files
                .iter()
                .any(|file| file.origin.as_ref() == Some(&path))
                || desk.waiting.iter().any(|pending| matches!(pending, Pending::File(item, _) if item.origin.as_ref() == Some(&path)))
            {
                return;
            }
        }
        let selection = match diagnostics::Selection::open(&path) {
            Ok(selection) => selection,
            Err(error) => {
                return self
                    .reports()
                    .set_problem(s(locale::fill(&worded(&self.ui, en("Couldn’t open {file}: {error}"), &[("file", &name(&path))]), "error", &error.to_string())));
            }
        };
        if let Some(problem) = self.refuse(&path, selection.size()) {
            return self.reports().set_problem(s(problem));
        }
        let mut desk = self.desk.borrow_mut();
        let (kind, sensitive) = match desk
            .snapshot
            .evidence
            .iter()
            .find(|entry| entry.path == path)
        {
            Some(item) => (evidence_kind(item), sensitive(item)),
            None => (file_kind(&path), is_dump(&path)),
        };
        desk.waiting.push_back(Pending::File(
            Exported {
                name: name(&path),
                title: kind.to_owned(),
                when: name(&path),
                origin: Some(path),
                sensitive,
                ..Default::default()
            },
            selection,
        ));
    }

    fn next_review(&self) {
        let reports = self.reports();
        let mut desk = self.desk.borrow_mut();
        if desk.review.is_some()
            || desk.sheet.is_some()
            || reports.get_preparing()
            || reports.get_review_busy()
        {
            return;
        }
        reports.set_review_open(false);
        reports.set_review_image(Default::default());
        let Some(pending) = desk.waiting.pop_front() else {
            drop(desk);
            return self.show_draft();
        };
        let remaining = TOTAL_BYTES.saturating_sub(desk.bytes());
        desk.staged += 1;
        let ticket = desk.staged;
        reports.set_preparing(true);
        std::thread::spawn(move || {
            let result = pending.read(remaining);
            post(move |app| app.prepared(ticket, result));
        });
    }

    fn prepared(&self, ticket: u32, result: anyhow::Result<Prepared>) {
        if self.desk.borrow().staged != ticket {
            return;
        }
        let reports = self.reports();
        reports.set_preparing(false);
        match result {
            Ok(Prepared::Picture(source, pixels)) => {
                let buffer = slint::SharedPixelBuffer::clone_from_slice(
                    pixels.as_raw(),
                    pixels.width(),
                    pixels.height(),
                );
                reports.set_review_image(slint::Image::from_rgb8(buffer));
                reports.set_review_detail(s(name(&source)));
                reports.set_covers(Default::default());
                reports.set_review_open(true);
                self.desk.borrow_mut().review = Some(Review {
                    source,
                    pixels,
                    covers: Vec::new(),
                });
            }
            Ok(Prepared::Text(item, preview)) => {
                self.show_sheet(Sheet::Record(item), Body::Lines(preview))
            }
            Ok(Prepared::Binary(item)) => {
                self.attach(item);
                self.next_review();
            }
            Err(error) => {
                reports.set_problem(s(worded(&self.ui, en("Couldn’t prepare the attachment: {error}"), &[("error", &error.to_string())])));
                self.next_review();
            }
        }
    }

    fn show_covers(&self) {
        let desk = self.desk.borrow();
        let covers: Vec<Cover> = desk
            .review
            .iter()
            .flat_map(|review| &review.covers)
            .map(|[x, y, w, h]| Cover {
                x: *x,
                y: *y,
                w: *w,
                h: *h,
            })
            .collect();
        self.reports().set_covers(view::model(covers));
    }

    fn accept_review(&self) {
        let review = self.desk.borrow_mut().review.take();
        let Some(Review {
            source,
            pixels,
            covers,
        }) = review
        else {
            return;
        };
        let ticket = self.desk.borrow().staged;
        self.reports().set_review_busy(true);
        std::thread::spawn(move || {
            let result = picture::redact(pixels, &covers, extension(&source) == "png");
            post(move |app| {
                if app.desk.borrow().staged != ticket {
                    return;
                }
                app.reports().set_review_busy(false);
                match result {
                    Ok(content) => app.attach(Exported {
                        name: name(&source),
                        title: hidden(covers.len()),
                        origin: Some(source),
                        content,
                        ..Default::default()
                    }),
                    Err(error) => app
                        .reports()
                        .set_problem(s(worded(&app.ui, en("Couldn’t prepare the screenshot: {error}"), &[("error", &error.to_string())]))),
                }
                app.next_review();
            });
        });
    }

    fn attach(&self, exported: Exported) {
        if let Some(problem) = self.refuse(Path::new(&exported.name), exported.content.len() as u64)
        {
            return self.reports().set_problem(s(problem));
        }
        self.desk.borrow_mut().files.push(Attached {
            file: diagnostics::Included {
                name: exported.name,
                content: exported.content.into(),
            },
            kind: exported.title,
            origin: exported.origin,
            record: (!exported.id.is_empty()).then_some(exported.id),
            sensitive: exported.sensitive,
        });
    }

    fn save_copy(&self, index: &str) {
        let Some(file) = index
            .parse::<usize>()
            .ok()
            .and_then(|i| self.desk.borrow().files.get(i).map(|f| f.file.clone()))
        else {
            return;
        };
        let Some(path) = pengvin_gui::pick_save_file(&worded(&self.ui, en("Save a copy"), &[]), &file.name) else {
            return;
        };
        std::thread::spawn(move || {
            if let Err(error) = diagnostics::save_copy(&path, &file.content) {
                post(move |app| {
                    app.reports()
                        .set_problem(s(worded(&app.ui, en("Couldn’t save the copy: {error}"), &[("error", &error.to_string())])))
                });
            }
        });
    }

    fn remove_file(&self, index: &str) {
        if let Ok(index) = index.parse::<usize>()
            && index < self.desk.borrow().files.len()
        {
            self.desk.borrow_mut().files.remove(index);
        }
        self.reports().set_problem(s(""));
        self.show_draft();
    }

    fn add_files(&self) {
        self.reports().set_problem(s(""));
        for path in pengvin_gui::pick_files(
            &worded(&self.ui, en("Add files to the report"), &[]),
            &worded(&self.ui, en("Screenshots, captures and logs"), &[]),
            EXTENSIONS,
        ) {
            self.offer_file(path);
        }
        self.next_review();
    }

    fn add_evidence(&self, path: &str) {
        self.reports().set_problem(s(""));
        self.offer_file(PathBuf::from(path));
        self.next_review();
    }

    fn include_context(&self, on: bool) {
        if on {
            self.review_context();
        } else {
            self.desk.borrow_mut().context = None;
            self.show_draft();
        }
    }

    fn review_context(&self) {
        if self.reports().get_preparing() {
            return;
        }
        let context = {
            let desk = self.desk.borrow();
            if desk.sheet.is_some() {
                return;
            }
            desk.context
                .clone()
                .or_else(|| desk.snapshot.context.clone())
                .or_else(|| {
                    let state = self.state.borrow();
                    let loaded = state.snapshot.as_ref()?.loaded.as_ref().ok()?;
                    Some(diagnostics::manual(
                        &loaded.resolved.settings,
                        &loaded.driver,
                        state.gpus.get(state.gpu),
                    ))
                })
        };
        let Some(context) = context else {
            return;
        };
        let rows = super::privacy::system_rows(&context);
        match rows {
            Ok(rows) => self.show_sheet(Sheet::Context(context), Body::Rows(rows)),
            Err(error) => self
                .reports()
                .set_problem(s(worded(&self.ui, en("Couldn’t read the system details: {error}"), &[("error", &error)]))),
        }
    }

    fn add_record(&self, id: &str) {
        let reports = self.reports();
        reports.set_problem(s(""));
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
        let taken = {
            let desk = self.desk.borrow();
            desk.sheet.is_some()
                || desk
                    .files
                    .iter()
                    .any(|file| file.record.as_deref() == Some(id))
        };
        if taken {
            return;
        }
        let file = format!(
            "pengvin-{}-{}.json",
            entry.kind,
            entry.id.get(..8).unwrap_or(&entry.id)
        );
        if let Some(problem) = self.refuse(Path::new(&file), entry.bytes.max(1)) {
            return reports.set_problem(s(problem));
        }
        let shown = record(&entry);
        self.desk
            .borrow_mut()
            .waiting
            .push_back(Pending::Record(Exported {
                id: entry.id,
                name: file,
                title: shown.title.to_string(),
                when: shown.when.to_string(),
                when_time: shown.when_time.to_string(),
                ..Default::default()
            }));
        self.next_review();
    }

    fn offer_switch(&self) {
        let desk = self.desk.borrow();
        if desk.category != Some(Category::Installation) || desk.trouble.is_some() {
            return;
        }
        std::thread::spawn(|| {
            let Some(switched) = nouveau::failed_switch() else {
                return;
            };
            post(move |app| {
                if app.desk.borrow().trouble.is_none() {
                    app.desk
                        .borrow_mut()
                        .failed(Trouble::switch(switched.at, &switched.log));
                    app.show_draft();
                }
            });
        });
    }

    fn review_trouble(&self) {
        let reports = self.reports();
        reports.set_problem(s(""));
        let exported = {
            let desk = self.desk.borrow();
            let offered = desk
                .trouble
                .as_ref()
                .filter(|_| desk.sheet.is_none() && !desk.noted());
            let Some(trouble) = offered else {
                return;
            };
            Exported {
                id: trouble.id.clone(),
                name: trouble.name.to_owned(),
                title: trouble.title.clone(),
                when: stamp(trouble.at).0,
                when_time: stamp(trouble.at).1,
                content: trouble.text.clone().into_bytes(),
                ..Default::default()
            }
        };
        match self.refuse(Path::new(&exported.name), exported.content.len() as u64) {
            Some(problem) => reports.set_problem(s(problem)),
            None => {
                let preview = Preview::new(&exported.name, &exported.content);
                self.show_sheet(Sheet::Record(exported), Body::Lines(preview));
            }
        }
    }

    fn show_sheet(&self, sheet: Sheet, body: Body) {
        let reports = self.reports();
        let (title, detail, time, accept, decline) = match &sheet {
            Sheet::Context(_) => (
                en("System details"),
                en("Only for this report"),
                "",
                en("Include in report"),
                en("Don’t include"),
            ),
            Sheet::Record(exported) => (
                exported.title.as_str(),
                exported.when.as_str(),
                exported.when_time.as_str(),
                en("Attach to report"),
                en("Cancel"),
            ),
        };
        let (rows, lines, chart) = match body {
            Body::Rows(rows) => (view::model(rows), Default::default(), None),
            Body::Lines(preview) => (
                Default::default(),
                slint::ModelRc::new(preview.listing),
                preview.chart,
            ),
        };
        let chart = chart.unwrap_or_default();
        reports.set_chart_line(s(chart.line));
        reports.set_chart_mark(chart.mark);
        reports.set_chart_worst_x(chart.worst_x);
        reports.set_chart_worst_y(chart.worst_y);
        reports.set_chart_worst(s(chart.worst));
        reports.set_chart_top(s(chart.top));
        reports.set_chart_before(s(chart.before));
        reports.set_chart_after(s(chart.after));
        reports.set_sheet_lines(lines);
        reports.set_sheet_title(s(title));
        reports.set_sheet_detail(s(detail));
        reports.set_sheet_time(s(time));
        reports.set_sheet_accept(s(accept));
        reports.set_sheet_decline(s(decline));
        reports.set_sheet_rows(rows);
        reports.set_sheet_open(true);
        self.desk.borrow_mut().sheet = Some(sheet);
    }

    fn shut_sheet(&self) {
        let reports = self.reports();
        reports.set_sheet_open(false);
        reports.set_sheet_rows(Default::default());
        reports.set_sheet_lines(Default::default());
        reports.set_chart_line(s(""));
    }

    fn end_sheet(&self, verdict: Option<bool>) {
        let sheet = self.desk.borrow_mut().sheet.take();
        self.shut_sheet();
        match sheet {
            Some(Sheet::Context(context)) => {
                if let Some(accepted) = verdict {
                    self.desk.borrow_mut().context = accepted.then_some(context);
                }
            }
            Some(Sheet::Record(exported)) if verdict == Some(true) => self.attach(exported),
            Some(Sheet::Record(_)) | None => {}
        }
        self.next_review();
    }

    fn clear_draft(&self) {
        {
            let mut desk = self.desk.borrow_mut();
            desk.category = None;
            desk.files.clear();
            desk.staged += 1;
            desk.waiting.clear();
            desk.review = None;
            desk.context = None;
            desk.sheet = None;
            desk.trouble = None;
        }
        let reports = self.reports();
        reports.set_actual(s(""));
        reports.set_expected(s(""));
        reports.set_problem(s(""));
        reports.set_review_open(false);
        reports.set_review_busy(false);
        reports.set_review_image(Default::default());
        reports.set_preparing(false);
        self.shut_sheet();
        self.show_draft();
    }

    fn take_offer(&self) {
        let fresh = self.fresh();
        if fresh.iter().any(|item| item.kind == "crash") && self.desk.borrow().category.is_none() {
            self.desk.borrow_mut().category = Some(Category::Crash);
        }
        self.dismiss_offer();
        let reports = self.reports();
        reports.set_open_id(s(""));
        reports.set_problem(s(""));
        for item in fresh {
            self.offer_file(item.path);
        }
        self.app().invoke_navigate(Page::Reports);
        self.next_review();
    }

    fn dismiss_offer(&self) {
        let newest = self
            .desk
            .borrow()
            .snapshot
            .evidence
            .iter()
            .map(|item| item.created)
            .max()
            .unwrap_or(0);
        let saved = self
            .state
            .borrow_mut()
            .preferences
            .set_evidence_seen(newest);
        self.preference_saved(saved);
        self.reports().set_offer_title(s(""));
    }

    fn submit(&self) {
        let reports = self.reports();
        let draft = {
            let desk = self.desk.borrow();
            if reports.get_sending()
                || reports.get_preparing()
                || reports.get_review_busy()
                || desk.sheet.is_some()
                || desk.review.is_some()
                || !desk.waiting.is_empty()
            {
                return;
            }
            let Some(category) = desk.category else {
                return;
            };
            Draft {
                epoch: desk.snapshot.epoch,
                category,
                actual: reports.get_actual().trim().to_owned(),
                expected: reports.get_expected().trim().to_owned(),
                files: desk.files.iter().map(|f| f.file.clone()).collect(),
                context: desk.context.clone(),
            }
        };
        let ticket = self.desk.borrow().staged;
        reports.set_sending(true);
        reports.set_problem(s(""));
        std::thread::spawn(move || {
            let result = diagnostics::submit(draft);
            post(move |app| app.submitted(ticket, result));
        });
    }

    fn submitted(&self, ticket: u32, result: Result<(), String>) {
        let reports = self.reports();
        reports.set_sending(false);
        if self.desk.borrow().staged != ticket {
            return;
        }
        match result {
            Ok(()) => {
                {
                    let mut desk = self.desk.borrow_mut();
                    if desk.noted() {
                        desk.trouble = None;
                    }
                    desk.files.clear();
                    desk.context = None;
                    desk.category = None;
                    desk.newest = true;
                }
                reports.set_actual(s(""));
                reports.set_expected(s(""));
                self.success(en("Report queued to send").to_owned());
                self.read_diagnostics(true);
            }
            Err(error) => reports.set_problem(s(error)),
        }
    }

    fn send_follow_up(&self) {
        let reports = self.reports();
        let (id, text) = (
            reports.get_open_id().to_string(),
            reports.get_follow_up().trim().to_owned(),
        );
        reports.set_sending(true);
        reports.set_problem(s(""));
        std::thread::spawn(move || {
            let result = diagnostics::follow_up(&id, &text);
            post(move |app| {
                let reports = app.reports();
                reports.set_sending(false);
                match result {
                    Ok(()) => {
                        reports.set_follow_up(s(""));
                        app.success(en("Details added to the report").to_owned());
                        app.read_diagnostics(true);
                        app.select_report(&id);
                    }
                    Err(error) => reports.set_problem(s(error)),
                }
            });
        });
    }

    pub(super) fn wire_reports(self: &Rc<Self>) {
        let reports = self.reports();
        let me = self.clone();
        reports.on_start(move || {
            me.reports().set_open_id(s(""));
            me.reports().set_problem(s(""));
        });
        let me = self.clone();
        reports.on_refresh(move || me.refresh_reports());
        let me = self.clone();
        reports.on_retry(move || me.retry_report(me.reports().get_open_id().to_string()));
        let me = self.clone();
        reports.on_clear_draft(move || me.clear_draft());
        let me = self.clone();
        reports.on_select(move |id| me.select_report(&id));
        let me = self.clone();
        reports.on_pick_category(move |index| {
            me.desk.borrow_mut().category = usize::try_from(index)
                .ok()
                .and_then(|index| CATEGORIES.get(index))
                .map(|(category, ..)| *category);
            me.show_draft();
            me.offer_switch();
        });
        let me = self.clone();
        reports.on_add_files(move || me.add_files());
        let me = self.clone();
        reports.on_add_evidence(move |path| me.add_evidence(&path));
        let me = self.clone();
        reports.on_add_record(move |id| me.add_record(&id));
        let me = self.clone();
        reports.on_review_trouble(move || me.review_trouble());
        let me = self.clone();
        reports.on_include_context(move |on| me.include_context(on));
        let me = self.clone();
        reports.on_review_context(move || me.review_context());
        let me = self.clone();
        reports.on_accept_sheet(move || me.end_sheet(Some(true)));
        let me = self.clone();
        reports.on_decline_sheet(move || me.end_sheet(Some(false)));
        let me = self.clone();
        reports.on_close_sheet(move || me.end_sheet(None));
        let me = self.clone();
        reports.on_remove(move |path| me.remove_file(&path));
        let me = self.clone();
        reports.on_save_copy(move |index| me.save_copy(&index));
        let me = self.clone();
        reports.on_submit(move || me.submit());
        let me = self.clone();
        reports.on_send_follow_up(move || me.send_follow_up());
        let me = self.clone();
        reports.on_inspect(move || {
            let id = me.reports().get_open_id();
            me.app().invoke_navigate(Page::Privacy);
            me.inspect_record(&id);
        });
        let me = self.clone();
        reports.on_export(move || me.export_record(&me.reports().get_open_id()));
        let me = self.clone();
        reports.on_erase(move || {
            let id = me.reports().get_open_id();
            me.reports().set_open_id(s(""));
            me.erase_record(&id);
        });
        let me = self.clone();
        reports.on_cover(move |x, y, w, h| {
            if let Some(review) = &mut me.desk.borrow_mut().review {
                review.covers.push([x, y, w, h]);
            }
            me.show_covers();
        });
        let me = self.clone();
        reports.on_undo_cover(move || {
            if let Some(review) = &mut me.desk.borrow_mut().review {
                review.covers.pop();
            }
            me.show_covers();
        });
        let me = self.clone();
        reports.on_accept_review(move || me.accept_review());
        let me = self.clone();
        reports.on_cancel_review(move || {
            me.desk.borrow_mut().review = None;
            me.next_review();
        });
        let me = self.clone();
        reports.on_take_offer(move || me.take_offer());
        let me = self.clone();
        reports.on_dismiss_offer(move || me.dismiss_offer());
        let me = self.clone();
        reports.on_open_news(move || {
            let id = me.reports().get_news_id();
            me.app().invoke_navigate(Page::Reports);
            me.select_report(&id);
        });
        let me = self.clone();
        reports.on_dismiss_news(move || {
            let id = me.reports().get_news_id();
            let entry = me
                .desk
                .borrow()
                .snapshot
                .entries
                .iter()
                .find(|entry| entry.id == id.as_str())
                .cloned();
            if let Some(entry) = entry {
                me.seen(&entry);
            }
            me.show_reports();
        });
    }
}

pub(super) fn screenshots(
    app: &App,
    surface: &pengvin_gui::Offscreen,
    folder: &Path,
) -> std::io::Result<()> {
    use super::privacy::Read;
    use crate::diagnostics::Consent;
    let save = |name: &str| -> std::io::Result<()> {
        let path = folder.join(format!("{name}.png"));
        surface.save(&path)?;
        println!("{}", path.display());
        Ok(())
    };
    let now = crate::run::clock::now() as u64;
    let entry = |id: &str, kind: &str, status: &str, ago: u64, bytes: u64| Entry {
        id: id.into(),
        created: now.saturating_sub(ago),
        kind: kind.into(),
        status: status.into(),
        manual: kind == "bug",
        bytes,
        ..Default::default()
    };
    let mut entries = vec![
        entry(
            "5d1c0be2a94f7c3e8a6b2f0d9e417c53",
            "performance",
            "queued",
            600,
            1_240,
        ),
        entry(
            "0a7e3f9b6c2d4e8f1a5b7c9d3e6f2a41",
            "stability",
            "queued",
            600,
            3_480,
        ),
        entry(
            "3f9c2a7e51d44b0e9a670c2f8d1e6b42",
            "bug",
            "needs_info",
            9_000,
            2_202_010,
        ),
        entry(
            "9b4e7a1d3c6f8e2a5d0b7c4f1e9a3d68",
            "performance",
            "sent",
            90_000,
            1_130,
        ),
        entry(
            "c2f8d1e6b42a3f9c2a7e51d44b0e9a67",
            "stability",
            "sent",
            90_000,
            812,
        ),
        entry(
            "e8a6b2f0d9e417c535d1c0be2a94f7c3",
            "bug",
            "fix_in_progress",
            180_000,
            412_000,
        ),
        entry(
            "7c3e8a6b2f0d9e417c535d1c0be2a94f",
            "performance",
            "failed",
            260_000,
            1_310,
        ),
        entry(
            "4b0e9a670c2f8d1e6b423f9c2a7e51d4",
            "bug",
            "fixed",
            350_000,
            49_100,
        ),
    ];
    entries[2].reply = "Does it also happen with the default key binds? A controls capture taken at the ladder would settle which trigger reaches the title.".into();
    entries[2].can_reply = true;
    entries[7].reply = "The save now loads past the hospital elevator.".into();
    entries[7].fix_pr = Some(3071);
    entries[7].fixed_in = Some("8f23976e8e0f".into());
    let evidence_home = Path::new("evidence");
    let evidence = |file: &str, kind: &str, ago: u64, bytes: u64| Evidence {
        path: evidence_home.join(file),
        kind: kind.into(),
        created: now.saturating_sub(ago),
        bytes,
    };
    let evidence = vec![
        evidence("mark-20261217-210214-1.json", "mark", 1_300, 18_400),
        evidence("mark-20261217-210214-1.png", "screenshot", 1_300, 3_984_000),
        evidence("controls-20261216-231201.json", "controls", 86_000, 6_100),
        evidence("crash-20261214-200903.json", "crash", 260_000, 22_500),
        evidence("crash-20261214-200903.dmp", "crash", 260_000, 4_404_000),
    ];
    let told = |category: &str, actual: &str, expected: &str, files: usize, context: bool| Told {
        category: category.into(),
        actual: actual.into(),
        expected: expected.into(),
        files,
        context,
        notes: Vec::new(),
        replies: Vec::new(),
    };
    let ladder = "Right click on the ladder near the docks does nothing. The prompt shows the mouse icon, but the character never grabs it.";
    let climbs = "The character climbs, as with the pad’s right trigger.";
    let closes = "The title closes at the hospital elevator.";
    let mut told = HashMap::from([
        (
            entries[2].id.clone(),
            told("controls", ladder, climbs, 2, true),
        ),
        (
            entries[5].id.clone(),
            told(
                "graphics",
                "Street lights flicker at dusk in the harbor district.",
                "",
                1,
                true,
            ),
        ),
        (entries[7].id.clone(), told("crash", closes, "", 1, false)),
    ]);
    entries[2].sequence = 2;
    told.get_mut(&entries[2].id).unwrap().replies = vec![
        TeamReply {
            sequence: 1,
            created: now - 7_200,
            text: "We reproduced this with a mouse but not with a controller.".into(),
        },
        TeamReply {
            sequence: 2,
            created: now - 1_800,
            text: entries[2].reply.clone(),
        },
    ];
    entries[6].failure = "refused".into();
    entries[6].can_retry = true;
    let stored = serde_json::json!({
        "report": {
            "schema": 1,
            "environment": {
                "revision": "fb014cdbd878", "version": "0.2.3", "channel": "stable", "build": "quick", "dirty": false,
                "cpu": "AMD Ryzen 9 5950X 16-Core Processor", "architecture": "x86_64", "cores": 16, "threads": 32, "ram_gib": 64,
                "gpu": "AMD Radeon RX 9070 XT", "gpu_arch": "rdna4", "vendor": 4098, "device": 30032, "vram_mib": 16304,
                "integrated": false, "driver": "Mesa 26.3.0-devel", "kernel": "6.18.2-arch1-1", "rebar": true, "pcie_lanes": 16,
                "window_system": "wayland", "output": [3840, 2160], "render": [2560, 1440], "refresh_hz": 144, "hdr": false,
                "vsync": false, "upscaler": "fsr4", "frame_generation": null, "ray_tracing": "high", "preset": "high",
                "memory_limit_mib": null, "shader_cache": true, "mods": 2
            },
            "payload": { "kind": "stability", "data": { "duration_secs": 5412, "shaders_ms": 38200, "startup_ms": 9100, "exit_code": 0, "signal": null, "outcome": "exited", "crash": null, "gpu": null } }
        }
    });
    let fields = diagnostics::fields();
    app.show_diagnostics(Read {
        snapshot: Snapshot {
            epoch: 0,
            consent: Consent {
                performance: true,
                stability: true,
                mods: false,
                dumps: false,
            },
            invite: true,
            changed: false,
            entries: entries.clone(),
            evidence,
            context: serde_json::from_value(stored["report"]["environment"].clone()).ok(),
            fields,
        },
        told,
    });
    let (privacy, reports, shown) = (app.privacy(), app.reports(), app.app());
    let draft = |app: &App| {
        let reports = app.reports();
        reports.set_open_id(s(""));
        reports.set_actual(s(ladder));
        reports.set_expected(s(climbs));
        let mut desk = app.desk.borrow_mut();
        desk.category = Some(Category::Controls);
        let attached = |file: &str, kind: &str, bytes: u64| Attached {
            file: diagnostics::Included {
                name: file.into(),
                content: vec![0; bytes as usize].into(),
            },
            kind: kind.into(),
            origin: Some(evidence_home.join(file)),
            record: None,
            sensitive: false,
        };
        desk.files = vec![
            attached("mark-20261217-210214-1.png", "1 area hidden", 3_240_000),
            attached("controls-20261216-231201.json", "Controls capture", 6_100),
        ];
        desk.context = desk.snapshot.context.clone();
    };
    let crash = |app: &App| {
        let reports = app.reports();
        reports.set_open_id(s(""));
        reports.set_actual(s(closes));
        reports.set_expected(s(""));
        let mut desk = app.desk.borrow_mut();
        desk.category = Some(Category::Crash);
        desk.files.clear();
        desk.context = None;
    };
    let install = |app: &App| {
        let reports = app.reports();
        reports.set_open_id(s(""));
        reports.set_actual(s(
            "Installing AMD Ray Regeneration stops with “Build failed”.",
        ));
        reports.set_expected(s(""));
        let mut output = Output::default();
        output.line("[41/96] Compiling C++ object src/libamd_rr.so.p/denoise_pass.cpp.o");
        output.line("../src/denoise_pass.cpp:212:9: error: ‘vkCmdSetDepthBias2EXT’ was not declared in this scope; did you mean ‘vkCmdSetDepthBias’?");
        output.line("  212 |         vkCmdSetDepthBias2EXT(cmd, &bias);");
        output.line("      |         ^~~~~~~~~~~~~~~~~~~~~");
        output.line("      |         vkCmdSetDepthBias");
        output.line("ninja: build stopped: subcommand failed.");
        let build = pengvin_core::paths::home().join(".local/share/PengVIn/ray-regeneration/build");
        let failure = Failure::Build(format!("ninja -C {} exited with status 1", build.display()));
        let stage = "Building AMD Ray Regeneration…";
        let mut desk = app.desk.borrow_mut();
        desk.category = Some(Category::Installation);
        desk.files.clear();
        desk.context = None;
        desk.failed(Trouble::new(
            Some(Step::RayRegeneration),
            stage,
            "",
            &failure,
            &output,
        ));
    };
    let session = |app: &App| {
        let shown = record(&entries[1]);
        let exported = Exported {
            id: entries[1].id.clone(),
            name: "pengvin-stability.json".to_owned(),
            title: shown.title.to_string(),
            when: shown.when.to_string(),
            when_time: shown.when_time.to_string(),
            content: stored.to_string().into_bytes(),
            ..Default::default()
        };
        let preview = Preview::new(&exported.name, &exported.content);
        app.show_sheet(Sheet::Record(exported), Body::Lines(preview));
    };
    let frames = |app: &App| {
        let mut seed = 7_u32;
        let frame_us: Vec<u32> = (0..1240)
            .map(|frame| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match frame {
                    871 => 84_200,
                    872 => 41_500,
                    874 | 880 | 889 => 29_800,
                    _ => 14_600 + (seed >> 20) % 2_400,
                }
            })
            .collect();
        let incident = Incident {
            kind: IncidentKind::Marked,
            at_ms: 1_304_210,
            phase: Phase::Gameplay,
            events: 1,
            worst_ms: 84.2,
            clip: Some(Clip {
                start_ms: 1_289_390,
                trigger: 936,
                frame_us,
                phases: vec![ClipPhase {
                    frame: 0,
                    phase: Phase::Gameplay,
                }],
                ..Clip::default()
            }),
            ..Incident::default()
        };
        let mark = Mark {
            id: "mark-20261217-210214-1".to_owned(),
            unix_ms: 1_797_552_134_000,
            session_ms: 1_306_480,
            at_ns: 8_412_304_210_000_000,
            history: true,
            origin: Origin::Hotkey,
            paused: false,
        };
        let exported = Exported {
            name: format!("{}-frames.json", mark.id),
            title: "Performance capture".to_owned(),
            when: format!("{}-frames.json", mark.id),
            content: serde_json::json!({"mark": mark, "incident": incident})
                .to_string()
                .into_bytes(),
            ..Default::default()
        };
        let preview = Preview::new(&exported.name, &exported.content);
        app.show_sheet(Sheet::Record(exported), Body::Lines(preview));
    };
    let closed = |app: &App| {
        app.desk.borrow_mut().sheet = None;
        app.shut_sheet();
    };
    let review = |app: &App| {
        let (width, height) = surface.size();
        let mut picture = slint::SharedPixelBuffer::<slint::Rgb8Pixel>::new(width, height);
        picture.make_mut_slice().copy_from_slice(&surface.frame());
        let reports = app.reports();
        reports.set_review_image(slint::Image::from_rgb8(picture));
        reports.set_review_detail(s("mark-20261217-210214-1.png"));
        reports.set_covers(view::model(vec![Cover {
            x: 0.78,
            y: 0.02,
            w: 0.2,
            h: 0.07,
        }]));
        reports.set_review_open(true);
    };
    for (suffix, size) in [("", None), ("-small", Some((1100, 700)))] {
        if let Some((width, height)) = size {
            surface.resize(width, height);
        }
        let name = |page: &str| format!("{page}{suffix}");
        shown.set_page(Page::Home);
        reports.set_offer_title(s(""));
        reports.set_news_id(s(""));
        privacy.set_invite(true);
        save(&name("home-invite"))?;
        privacy.set_invite(false);
        app.show_reports();
        save(&name("home-reply"))?;
        reports.set_news_id(s(""));
        save(&name("home-marked"))?;
        reports.set_news_id(s(&entries[7].id));
        reports.set_news_title(s("A problem you reported is fixed"));
        reports.set_news_detail(s("Build 8f23976e8e0f"));
        save(&name("home-fixed"))?;
        reports.set_news_id(s(""));
        shown.set_show_diagnostics(true);
        shown.set_page(Page::Logs);
        save(&name("diagnostics-local"))?;
        shown.set_show_diagnostics(false);
        shown.set_page(Page::Privacy);
        privacy.set_open_id(s(""));
        privacy.set_view(0);
        save(&name("privacy"))?;
        privacy.set_view(1);
        save(&name("privacy-files"))?;
        privacy.set_view(2);
        save(&name("privacy-fields"))?;
        privacy.set_technical(true);
        save(&name("privacy-technical"))?;
        privacy.set_technical(false);
        app.open_record(&entries[1]);
        app.show_record(&entries[1].id, Ok(stored.to_string()));
        save(&name("privacy-record"))?;
        app.open_record(&entries[6]);
        app.show_record(&entries[6].id, Ok(serde_json::json!({"report": {"environment": stored["report"]["environment"], "payload": {"kind": "performance"}}}).to_string()));
        save(&name("privacy-retry"))?;
        shown.set_page(Page::Reports);
        crash(app);
        app.show_draft();
        save(&name("reports-crash"))?;
        session(app);
        save(&name("reports-record"))?;
        closed(app);
        frames(app);
        save(&name("reports-frames"))?;
        closed(app);
        install(app);
        app.show_draft();
        save(&name("reports-installation"))?;
        app.review_trouble();
        save(&name("reports-installation-error"))?;
        closed(app);
        draft(app);
        app.show_draft();
        save(&name("reports"))?;
        app.review_context();
        save(&name("reports-context"))?;
        closed(app);
        reports.set_open_id(s(&entries[2].id));
        app.show_track(&entries[2]);
        save(&name("reports-needs-details"))?;
        reports.set_open_id(s(&entries[7].id));
        app.show_track(&entries[7]);
        save(&name("reports-fixed"))?;
        reports.set_open_id(s(""));
        review(app);
        save(&name("reports-review"))?;
        reports.set_review_open(false);
        privacy.set_invite(true);
    }
    Ok(())
}
