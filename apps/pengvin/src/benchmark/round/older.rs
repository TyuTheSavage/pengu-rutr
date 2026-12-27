use std::path::Path;
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use super::report;

const LOST: [(&str, bool); 3] = [("SPIR-V translation failed", false), ("stage object creation failed", true), (": driver refused ", true)];
const MOST: usize = 4096;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Older {
    pub programs: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub stage: Option<String>,
    pub why: String,
}

pub(super) fn logs(folder: &Path, since: SystemTime) -> impl Iterator<Item = String> {
    let build = format!("commit={}", crate::revision::SHORT);
    std::fs::read_dir(folder).into_iter().flatten().flatten().filter_map(move |entry| {
        let path = entry.path();
        let fresh = entry.metadata().is_ok_and(|file| file.is_file() && file.modified().is_ok_and(|at| at >= since));
        if !fresh || path.extension().is_none_or(|kind| kind != "log") {
            return None;
        }
        let text = String::from_utf8_lossy(&std::fs::read(&path).ok()?).into_owned();
        text.contains(&build).then_some(text)
    })
}

pub(super) fn gather(folder: &Path, since: SystemTime, into: &mut Vec<Older>) {
    for text in logs(folder, since) {
        for older in text.lines().filter_map(read) {
            if into.len() < MOST && !into.contains(&older) {
                into.push(older);
            }
        }
    }
}

fn field<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    line.split_once(&format!(" {name}=")).map(|(_, value)| value)
}

fn word<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    field(line, name)?.split_whitespace().next()
}

pub(super) fn named(line: &str) -> Option<&str> {
    let named = word(line, "program").or_else(|| word(line, "programs")).or_else(|| word(line, "module"))?;
    Some(named.trim_matches('"'))
}

pub(super) fn programs(named: &str) -> Vec<u32> {
    named
        .split(|c: char| !c.is_ascii_hexdigit())
        .filter(|id| id.len() == 8)
        .filter_map(|id| u32::from_str_radix(id, 16).ok())
        .collect()
}

pub(super) fn read(line: &str) -> Option<Older> {
    let (refused, fields) = LOST.iter().find_map(|&(what, refused)| Some((refused, line.split_once(what)?.1)))?;
    let named = named(fields)?;
    let programs = programs(named);
    let mut why = field(fields, "why").map(report::clean).unwrap_or_default();
    if refused {
        let what = if programs.is_empty() { format!("the driver refused our own {}", report::clean(named)) } else { "the driver refused it".to_owned() };
        why = if why.is_empty() { what } else { format!("{what}: {why}") };
    }
    Some(Older { programs, stage: word(fields, "stage").map(report::clean), why })
}
