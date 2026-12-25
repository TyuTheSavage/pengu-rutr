//! OpenXBL catalog sync: queries OpenXBL by the local title's `<TitleId>`,
//! caches achievement icons under `state_home()/achievement_icons/`, and persists
//! `state_home()/achievements_catalog.json`.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use pengvin_win32::achievements::{
    AchievementDef, DEFAULT_TITLE_ID, icons_dir, catalog_path, detect_title_id, save_catalog_to,
};
use serde_json::Value;

#[derive(Debug)]
pub struct ParsedAchievement {
    pub def: AchievementDef,
    pub icon_url: Option<String>,
}

#[derive(Debug)]
pub struct ParsedPage {
    pub entries: Vec<ParsedAchievement>,
    pub continuation_token: Option<String>,
}
const OPENXBL_BASE: &str = "https://api.xbl.io/v2/achievements/title";
const MAX_PAGES: usize = 20;
const ICON_WORKERS: usize = 6;
const MAX_JSON_BYTES: &str = "8388608";
const MAX_ICON_BYTES: &str = "16777216";

pub fn fetch_and_populate(game_dir: Option<&Path>, api_key: &str) -> Result<usize, String> {
    fetch_and_populate_to(game_dir, api_key, &catalog_path(), &icons_dir())
}

pub fn fetch_and_populate_to(
    game_dir: Option<&Path>,
    api_key: &str,
    catalog_file: &Path,
    icon_root: &Path,
) -> Result<usize, String> {
    let key = validate_api_key(api_key)?;

    let (title_id, detected) = match game_dir.and_then(detect_title_id) {
        Some(id) => (id, true),
        None => (DEFAULT_TITLE_ID, false),
    };
    tracing::info!(title_id, detected, "achievements: fetching catalog from OpenXBL");

    let mut entries = Vec::new();
    let mut token: Option<String> = None;
    let mut seen_tokens = BTreeSet::new();
    for _ in 0..MAX_PAGES {
        let mut url = format!("{OPENXBL_BASE}/{title_id}");
        if let Some(tok) = token.as_deref() {
            url.push_str("?continuationToken=");
            url.push_str(&pct_encode(tok));
        }
        let body = http_get_openxbl(&url, key)?;
        let page = parse_openxbl_response(&body)?;
        entries.extend(page.entries);
        match page.continuation_token {
            Some(tok) if !tok.is_empty() && seen_tokens.insert(tok.clone()) => {
                token = Some(tok);
            }
            _ => break,
        }
    }

    if entries.is_empty() {
        return Err(format!("OpenXBL returned no achievements for Title ID {title_id}."));
    }

    std::fs::create_dir_all(icon_root)
        .map_err(|e| format!("Could not create {}: {e}", icon_root.display()))?;

    let icons = download_icons(&entries, icon_root);
    let defs: Vec<AchievementDef> = entries
        .into_iter()
        .zip(icons)
        .map(|(mut entry, local_icon)| {
            entry.def.icon = local_icon;
            entry.def
        })
        .collect();

    let count = defs.len();
    save_catalog_to(catalog_file, &defs)
        .map_err(|e| format!("Could not save {}: {e}", catalog_file.display()))?;
    tracing::info!(count, title_id, "achievements: saved populated catalog");
    Ok(count)
}

fn validate_api_key(api_key: &str) -> Result<&str, String> {
    let key = api_key.trim();
    if key.is_empty() {
        return Err("Enter an OpenXBL API key.".into());
    }
    if key.chars().any(char::is_control) {
        return Err("OpenXBL API key contains invalid control characters.".into());
    }
    Ok(key)
}

fn is_valid_https_url(url: &str) -> bool {
    url.starts_with("https://")
        && url.len() > 8
        && !url.chars().any(|c| c.is_control() || c.is_whitespace())
}

fn curl_config_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn build_openxbl_curl_config(url: &str, api_key: &str) -> String {
    let auth_header = format!("X-Authorization: {api_key}");
    format!(
        "url = {}\nheader = {}\nheader = \"Accept: application/json\"\nheader = \"Accept-Language: en-US\"\n",
        curl_config_value(url),
        curl_config_value(&auth_header),
    )
}

fn http_get_openxbl(url: &str, api_key: &str) -> Result<String, String> {
    if !is_valid_https_url(url) {
        return Err("Invalid OpenXBL request URL.".into());
    }
    let key = validate_api_key(api_key)?;
    let config = build_openxbl_curl_config(url, key);
    let mut child = Command::new("curl")
        .args([
            "-sS",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-filesize",
            MAX_JSON_BYTES,
            "--connect-timeout",
            "15",
            "--max-time",
            "30",
            "-w",
            "\n%{http_code}",
            "--config",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to run curl: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(config.as_bytes())
            .map_err(|e| format!("Failed to pass request config to curl: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("Failed to wait for curl: {e}"))?;

    let raw = String::from_utf8_lossy(&out.stdout);
    let (body, status_str) = raw.rsplit_once('\n').unwrap_or((&raw, ""));
    let status: u16 = status_str.trim().parse().unwrap_or(0);

    if !out.status.success() && status == 0 {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(if stderr.is_empty() {
            format!("curl exited with {}", out.status)
        } else {
            stderr
        });
    }

    match status {
        200..=299 => Ok(body.to_owned()),
        401 | 403 => Err("OpenXBL rejected that API key.".into()),
        404 => Err("Title not found on OpenXBL.".into()),
        429 => Err("OpenXBL rate limit reached; try again shortly.".into()),
        _ => {
            let detail = extract_error_message(body)
                .unwrap_or_else(|| format!("OpenXBL returned HTTP {status}."));
            Err(detail)
        }
    }
}

fn download_icons(entries: &[ParsedAchievement], icon_root: &Path) -> Vec<Option<String>> {
    let total = entries.len();
    let workers = ICON_WORKERS.min(total).max(1);
    let mut results = vec![None; total];
    let jobs: Vec<(usize, &str, &str)> = entries
        .iter()
        .enumerate()
        .filter_map(|(idx, entry)| Some((idx, entry.def.id.as_str(), entry.icon_url.as_deref()?)))
        .collect();
    if jobs.is_empty() {
        return results;
    }

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let fetched: std::sync::Mutex<Vec<(usize, Option<String>)>> = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let pos = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(entry_idx, id, url)) = jobs.get(pos) else {
                    break;
                };
                let saved = download_single_icon(id, url, icon_root);
                fetched.lock().unwrap_or_else(|e| e.into_inner()).push((entry_idx, saved));
            });
        }
    });
    for (idx, path) in fetched.into_inner().unwrap_or_else(|e| e.into_inner()) {
        results[idx] = path;
    }
    results
}

fn download_single_icon(id: &str, url: &str, icon_root: &Path) -> Option<String> {
    if !is_valid_https_url(url) {
        return None;
    }
    let safe_id: String = id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let stem = if safe_id.is_empty() { "icon" } else { safe_id.as_str() };

    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-filesize",
            MAX_ICON_BYTES,
            "--connect-timeout",
            "10",
            "--max-time",
            "20",
            "--",
            url,
        ])
        .output()
        .ok()?;
    if !out.status.success() || out.stdout.is_empty() {
        return None;
    }

    let bytes = &out.stdout;
    let ext = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "png"
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "jpg"
    } else {
        return None;
    };

    if image::load_from_memory(bytes).is_err() {
        return None;
    }

    let dest = icon_root.join(format!("{stem}.{ext}"));
    let mut tmp = tempfile::NamedTempFile::new_in(icon_root).ok()?;
    std::io::Write::write_all(&mut tmp, bytes).ok()?;
    tmp.persist(&dest).ok()?;
    Some(dest.to_string_lossy().into_owned())
}

pub fn parse_openxbl_response(body: &str) -> Result<ParsedPage, String> {
    let val: Value = serde_json::from_str(body)
        .map_err(|e| format!("Invalid OpenXBL JSON: {e}"))?;

    if let Some(err) = extract_error_value(&val) {
        return Err(err);
    }

    let list = val
        .get("achievements")
        .and_then(|v| v.as_array())
        .or_else(|| {
            val.get("titles")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|t| t.get("achievements"))
                .and_then(|v| v.as_array())
        })
        .or_else(|| {
            val.get("content")
                .and_then(|c| c.get("achievements"))
                .and_then(|v| v.as_array())
        })
        .ok_or_else(|| "Unexpected OpenXBL response format.".to_owned())?;

    let mut out = Vec::with_capacity(list.len());
    for item in list {
        let Some(id) = json_string_or_u64(item.get("id")) else {
            continue;
        };
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&id)
            .to_owned();
        let hidden = item.get("isSecret").and_then(Value::as_bool).unwrap_or(false);
        let description = item
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Unlocked in the title.")
            .to_owned();
        let locked_description = item
            .get("lockedDescription")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| {
                if hidden {
                    "Keep playing to reveal this achievement.".into()
                } else {
                    description.clone()
                }
            });
        let gamerscore = extract_gamerscore(item);
        let icon_url = extract_icon_url(item);

        out.push(ParsedAchievement {
            def: AchievementDef {
                id,
                name,
                description,
                locked_description,
                gamerscore,
                hidden,
                icon: None,
            },
            icon_url,
        });
    }

    let continuation_token = val
        .get("pagingInfo")
        .and_then(|p| p.get("continuationToken"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    Ok(ParsedPage {
        entries: out,
        continuation_token,
    })
}

fn extract_gamerscore(item: &Value) -> u32 {
    let Some(rewards) = item.get("rewards").and_then(Value::as_array) else {
        return 0;
    };
    for reward in rewards {
        let is_gs = reward
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("Gamerscore"));
        if !is_gs {
            continue;
        }
        if let Some(n) = reward.get("value").and_then(Value::as_u64) {
            return n as u32;
        }
        if let Some(s) = reward.get("value").and_then(Value::as_str)
            && let Ok(n) = s.trim().parse::<u32>()
        {
            return n;
        }
    }
    0
}

fn extract_icon_url(item: &Value) -> Option<String> {
    let assets = item.get("mediaAssets").and_then(Value::as_array)?;
    let preferred = assets.iter().find(|a| {
        a.get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("Icon"))
            && a.get("url").and_then(Value::as_str).is_some_and(|u| !u.trim().is_empty())
    });
    let fallback = assets
        .iter()
        .find(|a| a.get("url").and_then(Value::as_str).is_some_and(|u| !u.trim().is_empty()));
    let raw = preferred.or(fallback)?.get("url")?.as_str()?.trim();
    Some(upgrade_xbox_image_url(raw))
}

fn upgrade_xbox_image_url(url: &str) -> String {
    if let Some(rest) = url.strip_prefix("http://images-eds.xboxlive.com/") {
        format!("https://images-eds-ssl.xboxlive.com/{rest}")
    } else if let Some(rest) = url.strip_prefix("http://") {
        format!("https://{rest}")
    } else {
        url.to_owned()
    }
}

fn json_string_or_u64(val: Option<&Value>) -> Option<String> {
    match val {
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

fn extract_error_message(body: &str) -> Option<String> {
    let val: Value = serde_json::from_str(body).ok()?;
    extract_error_value(&val)
}

fn extract_error_value(val: &Value) -> Option<String> {
    if let Some(msg) = val.get("message").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
        return Some(msg.to_owned());
    }
    if let Some(err) = val.get("error").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
        return Some(err.to_owned());
    }
    None
}

fn pct_encode(s: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}
