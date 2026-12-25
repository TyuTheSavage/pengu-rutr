use super::{LIMIT, SERVER, WAIT, monotonic, overlay};
use pengvin_core::console::{
    Command, Dispatch, Error, Handler, Job, Outcome, Registry, Request, VERSION,
};
use serde_json::json;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;

pub(super) fn parse(line: &str) -> Option<Request> {
    let mut words = line.split_whitespace();
    let name = words.next()?;
    if name.starts_with('#') {
        return None;
    }
    Some(Request {
        version: VERSION,
        command: name.into(),
        args: words.map(str::to_owned).collect(),
    })
}

pub(super) fn bindings(lines: &[String]) -> anyhow::Result<Vec<(String, String)>> {
    let mut seen = BTreeSet::new();
    lines
        .iter()
        .map(|binding| {
            let Some((key, line)) = binding.split_once('=') else {
                anyhow::bail!("Expected KEY=COMMAND in dev.console_binds")
            };
            let Some(code) = overlay::bind_key(key) else {
                anyhow::bail!("Unknown console key {key}")
            };
            anyhow::ensure!(seen.insert(code), "Duplicate console binding for {key}");
            anyhow::ensure!(
                parse(line).is_some() && line.len() <= LIMIT as usize,
                "Invalid command for {key}"
            );
            Ok((key.trim().into(), line.trim().into()))
        })
        .collect()
}

fn script(text: &str, startup: bool, mut invoke: impl FnMut(Request, bool) -> Outcome) -> Outcome {
    let mut results = Vec::new();
    let mut bytes = 0;
    for (i, line) in text.lines().enumerate() {
        let Some(request) = parse(line) else { continue };
        if startup && matches!(request.command.as_str(), "restart" | "title.restart") {
            return Err(Error::new(
                "invalid_script",
                "A startup script cannot restart the title",
            ));
        }
        if matches!(
            request.command.as_str(),
            "watch" | "console.watch" | "exec" | "console.exec"
        ) {
            return Err(Error::new(
                "invalid_script",
                format!("Line {}: scripts cannot nest or subscribe", i + 1),
            ));
        }
        let closing = matches!(
            request.command.as_str(),
            "quit" | "title.quit" | "restart" | "title.restart"
        );
        let result = invoke(request, closing).map_err(|mut e| {
            e.message = format!("Line {}: {}", i + 1, e.message);
            e
        })?;
        bytes += result.to_string().len() + 1;
        if bytes > 900_000 {
            return Err(Error::new(
                "reply_too_large",
                "Script result exceeds 900 KB",
            ));
        }
        results.push(result);
        if closing {
            break;
        }
    }
    Ok(json!({"results":results}))
}

pub(super) fn run(path: PathBuf, startup: bool) -> Job {
    Box::new(move |context| {
        let mut text = String::new();
        let read =
            |e: std::io::Error| Error::new("script_file", format!("{}: {e}", path.display()));
        let file = File::options()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&path)
            .map_err(read)?;
        if !file.metadata().map_err(read)?.is_file() {
            return Err(Error::new("script_file", "Expected a regular file"));
        }
        file.take(LIMIT + 1)
            .read_to_string(&mut text)
            .map_err(read)?;
        if text.len() as u64 > LIMIT {
            return Err(Error::new("script_file", "Scripts must be at most 16 KiB"));
        }
        let server = SERVER
            .get()
            .ok_or_else(|| Error::new("closed", "Console unavailable"))?;
        script(&text, startup, |request, closing| {
            if (context.cancelled)() {
                return Err(Error::new(
                    "cancelled",
                    "The script client disconnected or timed out",
                ));
            }
            let (response, guard) = server.queue.submit(request, monotonic() + WAIT);
            if closing {
                context.until_flushed = Some(Box::new(guard));
            }
            match response {
                Dispatch::Now(reply) => match reply.error {
                    Some(error) => Err(error),
                    None => Ok(reply.result.unwrap_or_default()),
                },
                Dispatch::Later(job) => job(context),
                Dispatch::Watch(_) => Err(Error::new("invalid_script", "Scripts cannot subscribe")),
            }
        })
    })
}

pub(super) fn register(registry: &mut Registry) {
    registry
        .register(Command {
            name: "console.exec",
            alias: "exec",
            help: "Run commands from FILE in order, stopping at the first error.",
            arguments: json!([{"name":"FILE","type":"path","required":true}]),
            changes_state: true,
            benchmark_safe: false,
            confirmation: "per command",
            handler: Handler::Deferred(|args| {
                let [file] = args else {
                    return Err(Error::new("invalid_arguments", "Expected FILE"));
                };
                Ok(run(PathBuf::from(file), false))
            }),
        })
        .expect("unique script command");
}
