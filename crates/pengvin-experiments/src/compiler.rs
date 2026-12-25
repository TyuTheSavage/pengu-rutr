use crate::{evidence::route_reason, executor::supervised};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    os::unix::process::ExitStatusExt,
    path::Path,
    process::{ExitStatus, Stdio},
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, BufReader},
    process::Command,
    sync::watch,
};

const LOCAL_BYTES: usize = 64 << 10;
const SHARED_BYTES: usize = 8 << 10;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildLog {
    pub stdout: String,
    pub stderr: String,
    pub signal: Option<i32>,
}

fn tail(text: &mut String, limit: usize) {
    if text.len() > limit {
        let offset = text.ceil_char_boundary(text.len() - limit + 4);
        text.replace_range(..offset, "...\n");
    }
}

impl BuildLog {
    pub fn valid(&self) -> bool {
        self.stdout.len() <= LOCAL_BYTES
            && self.stderr.len() <= LOCAL_BYTES
            && self.signal.is_none_or(|n| (1..=64).contains(&n))
    }

    pub fn shared(&self) -> Self {
        fn clean(text: &str) -> String {
            let mut lines = Vec::new();
            let mut size = 0;
            for line in text.lines().rev().map(str::trim) {
                let safe = match line.split_once(' ') {
                    Some((mark @ ("-->" | ":::"), source)) if source.contains(".rs:") => {
                        let file = source.rsplit('/').next().unwrap_or(source);
                        route_reason(&format!("{mark} {file}"))
                    }
                    _ => route_reason(line),
                };
                let Some(line) = safe else { continue };
                size += line.len() + 1;
                if size > SHARED_BYTES {
                    break;
                }
                lines.push(line);
            }
            lines.reverse();
            lines.join("\n")
        }
        Self {
            stdout: clean(&self.stdout),
            stderr: clean(&self.stderr),
            signal: self.signal,
        }
    }
}

#[derive(Debug)]
pub struct Failed {
    pub log: BuildLog,
    reason: String,
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

pub(crate) async fn drain(
    pipe: impl AsyncRead + Unpin,
    output: &mut String,
    mut parse: impl FnMut(&[u8]) -> Option<String>,
) -> Result<()> {
    let mut reader = BufReader::new(pipe);
    let mut line = Vec::new();
    loop {
        line.clear();
        if (&mut reader)
            .take(1 << 20)
            .read_until(b'\n', &mut line)
            .await?
            == 0
        {
            return Ok(());
        }
        let Some(text) = parse(&line) else { continue };
        output.extend(
            text.chars()
                .filter(|c| !c.is_control() || matches!(c, '\n' | '\t')),
        );
        if output.len() > LOCAL_BYTES * 2 {
            tail(output, LOCAL_BYTES);
        }
    }
}

fn cause(text: &str) -> Option<&str> {
    if let Some(start) = text.rfind("(signal: ") {
        return text[start + 1..].split([')', '\n']).next();
    }
    if let Some((_, panic)) = text.rsplit_once(" panicked at ")
        && let Some(reason) = panic.lines().skip(1).map(str::trim).find(|s| !s.is_empty())
        && !reason.starts_with("note:") && !reason.starts_with("stack backtrace:")
    {
        return Some(reason);
    }
    text.lines()
        .map(str::trim)
        .find(|line| {
            line.starts_with("error:") || line.contains(": error:") || line.starts_with("fatal:")
                || line.starts_with("tar:") || line.starts_with("bwrap:")
        })
        .or_else(|| {
            text.lines().rev().map(str::trim).find(|line| {
                !line.is_empty() && !line.starts_with("Compiling ") && !line.starts_with("warning:")
            })
        })
}

fn diagnostic(event: &serde_json::Value, first: &mut Option<String>) -> Option<String> {
    let message = &event["message"];
    let text = message["rendered"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| message["message"].as_str())?;
    if first.is_none() && message["level"] == "error" {
        let summary = text.lines().next()?;
        *first = match event["target"]["name"].as_str() {
            Some(name) => route_reason(&format!("{name}: {summary}")),
            None => route_reason(summary),
        };
    }
    Some(format!("{}\n", text.trim_end()))
}

pub async fn run(
    mut command: Command,
    work: &Path,
    cancel: &mut watch::Receiver<bool>,
    timeout: Duration,
    mut progress: Option<impl FnMut(u64)>,
) -> Result<()> {
    let mut child = command.stderr(Stdio::piped()).spawn()?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take().context("build errors unavailable")?;
    let mut out = String::new();
    let mut err = String::new();
    let mut first = None;
    let mut done = 0;
    let raw = |bytes: &[u8]| Some(String::from_utf8_lossy(bytes).into_owned());
    let capture = async {
        let messages = async {
            let Some(pipe) = stdout else { return Ok(()) };
            drain(pipe, &mut out, |line| {
                let Some(report) = &mut progress else {
                    return raw(line);
                };
                let Ok(event) = serde_json::from_slice::<serde_json::Value>(line) else {
                    return raw(line);
                };
                match event["reason"].as_str() {
                    Some("compiler-artifact") => {
                        done += 1;
                        if done % 5 == 1 {
                            report(done);
                        }
                        None
                    }
                    Some("compiler-message") => {
                        diagnostic(&event, &mut first).or_else(|| raw(line))
                    }
                    Some("build-script-executed" | "build-finished") => None,
                    _ => raw(line),
                }
            })
            .await
        };
        tokio::try_join!(messages, drain(stderr, &mut err, raw))?;
        Ok(())
    };
    supervised(&mut child, cancel, timeout, Some(work), capture)
        .await
        .map_err(|error| {
            let status = error.downcast_ref::<ExitStatus>();
            let signal = status.and_then(ExitStatusExt::signal);
            let reason = if status.is_none() || signal.is_some() {
                error.to_string()
            } else {
                first
                    .or_else(|| cause(&err).or_else(|| cause(&out)).and_then(route_reason))
                    .unwrap_or_else(|| format!("Process ended with {error}"))
            };
            tail(&mut out, LOCAL_BYTES);
            tail(&mut err, LOCAL_BYTES);
            error.context(Failed {
                reason,
                log: BuildLog {
                    stdout: out,
                    stderr: err,
                    signal,
                },
            })
        })
}
