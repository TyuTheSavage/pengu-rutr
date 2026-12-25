use std::fs::File;
use std::io::Read;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use base64::Engine;
use pengvin_core::diagnostics::{Envelope, Outcome, Payload, Stability, TEXT_LIMIT};
use pengvin_link::Access;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};

use super::{Consent, Entry, Manifest, Snapshot, home, manifest, now, private, shared_fields};

pub(super) const CHANNEL: &str = "pengvin-diagnostics/1";

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS preferences (slot INTEGER PRIMARY KEY CHECK(slot=1), value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY, secret TEXT NOT NULL, created INTEGER NOT NULL,
    kind TEXT NOT NULL, target TEXT NOT NULL, status TEXT NOT NULL, body BLOB,
    attempted INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0,
    retry INTEGER NOT NULL DEFAULT 0, reply TEXT NOT NULL DEFAULT '', fix_pr INTEGER, fixed_in TEXT
);
CREATE TABLE IF NOT EXISTS attachments (
    report TEXT REFERENCES reports(id) ON DELETE CASCADE, position INTEGER, content BLOB NOT NULL,
    PRIMARY KEY(report, position)
);
CREATE TABLE IF NOT EXISTS notes (
    report TEXT REFERENCES reports(id) ON DELETE CASCADE, nonce TEXT PRIMARY KEY, text TEXT NOT NULL,
    sent INTEGER NOT NULL DEFAULT 0
);
";

const MAX_REPORTS: u64 = 512;
const MAX_STORAGE: u64 = 128 << 20;
const MAX_JSON: u64 = 4 << 20;
const DAY: u64 = 86_400;

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Preferences {
    consent: Consent,
    pub manifest: Option<Manifest>,
    pub dismissed: bool,
    accepted: String,
    pub epoch: u64,
}

impl Preferences {
    fn save(&mut self, db: &Connection) -> Result<()> {
        self.epoch += 1;
        db.execute(
            "INSERT OR REPLACE INTO preferences VALUES(1,?1)",
            [serde_json::to_string(self)?],
        )?;
        Ok(())
    }

    fn reviewed(&self, epoch: u64) -> Result<()> {
        ensure!(
            self.epoch == epoch,
            "Privacy settings changed. Review your permissions again."
        );
        Ok(())
    }

    pub fn changed(&self) -> bool {
        let effective = self.effective();
        self.consent != effective || effective.stability && self.unasked("mods")
    }

    fn unasked(&self, permission: &str) -> bool {
        self.manifest.as_ref().is_some_and(|accepted| {
            manifest()
                .fields
                .difference(&accepted.fields)
                .any(|(kind, _)| kind == permission)
        })
    }

    pub fn effective(&self) -> Consent {
        if self.consent == Consent::default() || self.accepted != CHANNEL {
            return Consent::default();
        }
        let Some(accepted) = &self.manifest else {
            return Consent::default();
        };
        let current = manifest();
        if accepted.schema != current.schema {
            return Consent::default();
        }
        let mut valid = self.consent;
        for (kind, _) in current.fields.difference(&accepted.fields) {
            match kind.as_str() {
                "performance" => valid.performance = false,
                "stability" => valid.stability = false,
                "mods" => valid.mods = false,
                "dumps" => valid.dumps = false,
                _ => (),
            }
        }
        valid
    }

    pub fn recording(&self) -> Consent {
        let mut consent = self.effective();
        if Access::current() == Access::Blocked {
            consent.performance = false;
            consent.stability = false;
        }
        consent
    }

    pub(super) fn allows(&self, kind: &str) -> bool {
        match kind {
            "performance" => self.effective().performance,
            "stability" => self.effective().stability,
            "bug" => true,
            _ => false,
        }
    }
}

pub(super) fn exists() -> bool {
    home().join("reports.sqlite").is_file()
}

pub(super) fn open() -> Result<Connection> {
    let path = home();
    private(&path)?;
    let mut db = Connection::open(path.join("reports.sqlite"))?;
    db.busy_timeout(Duration::from_millis(250))?;
    db.execute_batch("PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON; PRAGMA temp_store=MEMORY;")?;
    if db.pragma_query_value(None, "user_version", |r| r.get::<_, u32>(0))? != 3 {
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        match tx.pragma_query_value(None, "user_version", |r| r.get::<_, u32>(0))? {
            0 => tx.execute_batch(SCHEMA)?,
            1 => {
                tx.execute("UPDATE reports SET status=CASE WHEN attempted=1 THEN 'unconfirmed' ELSE 'local' END WHERE target!=?1 AND status IN ('recording','queued','failed','deleting')", [CHANNEL])?;
            }
            2 | 3 => (),
            _ => anyhow::bail!("This report history needs a newer version of PengVIn"),
        }
        if !tx.table_exists(None, "replies")? {
            tx.execute_batch(
                "ALTER TABLE reports ADD COLUMN attempted_at INTEGER;
                 ALTER TABLE reports ADD COLUMN failure TEXT NOT NULL DEFAULT '';
                 CREATE TABLE replies (
                    report TEXT NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
                    sequence INTEGER NOT NULL, created INTEGER NOT NULL, text TEXT NOT NULL,
                    PRIMARY KEY(report, sequence)
                 );",
            )?;
            tx.execute(
                "UPDATE reports SET attempted_at=?1 WHERE attempted=1 AND target=?2",
                params![now(), CHANNEL],
            )?;
        }
        tx.pragma_update(None, "user_version", 3)?;
        tx.commit()?;
    }
    Ok(db)
}

pub(super) fn prefs(db: &Connection) -> Result<Preferences> {
    let value = db
        .query_row("SELECT value FROM preferences WHERE slot=1", [], |r| {
            r.get::<_, String>(0)
        })
        .optional()?;
    Ok(value
        .map(|s| serde_json::from_str(&s))
        .transpose()?
        .unwrap_or_default())
}

pub(super) fn preferences() -> Result<Preferences> {
    if !exists() {
        return Ok(Preferences::default());
    }
    prefs(&open()?)
}

pub(super) fn configure(choice: Option<(Consent, u64)>) -> Result<()> {
    let mut db = open()?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let mut p = prefs(&tx)?;
    let named = p.effective().mods;
    p.dismissed = true;
    if let Some((consent, epoch)) = choice {
        p.reviewed(epoch)?;
        p.consent = consent;
    } else {
        p.consent = p.effective();
    }
    p.manifest = Some(manifest().clone());
    p.accepted = CHANNEL.to_owned();
    p.save(&tx)?;
    let unnamed = named && !p.effective().mods;
    for kind in ["performance", "stability"] {
        if !p.allows(kind) || unnamed && kind == "stability" {
            tx.execute("DELETE FROM reports WHERE kind=?1 AND attempted=0 AND status IN ('recording','queued','failed')", [kind])?;
            tx.execute(
                "UPDATE reports SET status='unconfirmed',failure='' WHERE kind=?1 AND status IN ('queued','failed')",
                [kind],
            )?;
        }
    }
    tx.commit()?;
    Ok(())
}

pub(super) fn random(bytes: usize) -> Result<String> {
    let mut buffer = vec![0; bytes];
    File::open("/dev/urandom")?.read_exact(&mut buffer)?;
    Ok(buffer.iter().map(|b| format!("{b:02x}")).collect())
}

fn room(db: &Connection, incoming: u64, manual: bool) -> Result<()> {
    let (count, bytes): (u64, u64) = db.query_row(
        "SELECT count(*),coalesce(sum(length(body)),0)+(SELECT coalesce(sum(length(content)),0) FROM attachments) FROM reports", [],
        |r| Ok((r.get(0)?, r.get(1)?)))?;
    let slots = if manual {
        MAX_REPORTS
    } else {
        MAX_REPORTS - 32
    };
    let limit = if manual {
        MAX_STORAGE
    } else {
        MAX_STORAGE - pengvin_core::diagnostics::TOTAL_BYTES as u64
    };
    let mut needed = (bytes + incoming).saturating_sub(limit);
    let mut extra = (count + 1).saturating_sub(slots);
    if needed > 0 || extra > 0 {
        let mut disposable = db.prepare("SELECT id, length(body) FROM reports WHERE status='local' AND attempted=0 AND kind!='bug' ORDER BY created, rowid")?;
        let mut ids = Vec::new();
        for item in
            disposable.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, u64>(1)?)))?
        {
            let (id, size) = item?;
            ids.push(id);
            needed = needed.saturating_sub(size);
            extra = extra.saturating_sub(1);
            if needed == 0 && extra == 0 {
                break;
            }
        }
        for id in ids {
            db.execute("DELETE FROM reports WHERE id=?", [id])?;
        }
    }
    ensure!(
        needed == 0 && extra == 0,
        "Report history is full. Delete an older report to make room."
    );
    Ok(())
}

pub(super) fn encode(body: &Envelope) -> Result<Vec<u8>> {
    let bytes = serde_json::to_vec(body)?;
    ensure!(bytes.len() <= MAX_JSON as usize, "Report too large");
    let compressed = zstd::bulk::compress(&bytes, 1)?;
    ensure!(compressed.len() <= 1 << 20, "Report too large");
    Ok(compressed)
}

pub(super) fn decode(bytes: &[u8]) -> Result<Envelope> {
    let json = zstd::bulk::decompress(bytes, MAX_JSON as usize)?;
    Ok(serde_json::from_slice(&json)?)
}

fn insert(db: &Connection, kind: &str, status: &str, body: &[u8]) -> Result<String> {
    let id = random(16)?;
    db.execute(
        "INSERT INTO reports(id,secret,created,kind,target,status,body) VALUES(?,?,?,?,?,?,?)",
        params![id, random(32)?, now(), kind, CHANNEL, status, body],
    )?;
    Ok(id)
}

pub(super) fn submit(epoch: u64, body: &Envelope, files: &[super::Included]) -> Result<()> {
    Access::check()?;
    let bytes = encode(body)?;
    let mut db = open()?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let p = prefs(&tx)?;
    p.reviewed(epoch)?;
    room(
        &tx,
        (bytes.len() + files.iter().map(|file| file.content.len()).sum::<usize>()) as u64,
        true,
    )?;
    let id = insert(&tx, "bug", "queued", &bytes)?;
    for (i, file) in files.iter().enumerate() {
        tx.execute(
            "INSERT INTO attachments VALUES(?,?,?)",
            params![id, i, file.content.as_slice()],
        )?;
    }
    tx.commit()?;
    Ok(())
}

pub(super) fn follow_up(id: &str, text: &str) -> Result<()> {
    Access::check()?;
    ensure!(
        !text.trim().is_empty() && text.chars().count() <= TEXT_LIMIT,
        "Write a message of up to {TEXT_LIMIT} characters"
    );
    let mut db = open()?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let changed = tx.execute("UPDATE reports SET retry=0,failures=0 WHERE id=?1 AND kind='bug' AND status NOT IN ('deleting','queued','local','failed','unconfirmed') AND target=?2 AND (SELECT count(*) FROM notes WHERE report=?1)<64", params![id,CHANNEL])?;
    ensure!(changed == 1, "This report cannot receive another reply");
    tx.execute(
        "INSERT INTO notes(report,nonce,text) VALUES(?,?,?)",
        params![id, random(16)?, text],
    )?;
    tx.commit()?;
    Ok(())
}

pub(super) fn begin(p: &Preferences, kind: &str, initial: &Envelope) -> Result<String> {
    let mut db = open()?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    Access::check()?;
    ensure!(
        p.epoch == prefs(&tx)?.epoch && p.allows(kind),
        "Diagnostic permissions changed"
    );
    let bytes = encode(initial)?;
    room(&tx, bytes.len() as u64, false)?;
    let id = insert(&tx, kind, "recording", &bytes)?;
    tx.commit()?;
    Ok(id)
}

pub(super) fn checkpoint(id: &str, body: &Envelope, finish: bool) -> Result<()> {
    if Access::current() == Access::Blocked {
        return Ok(());
    }
    let bytes = encode(body)?;
    open()?.execute("UPDATE reports SET body=?2, status=CASE WHEN ?3 THEN 'queued' ELSE 'recording' END WHERE id=?1 AND status='recording' AND target=?4", params![id,bytes,finish,CHANNEL])?;
    Ok(())
}

pub(super) fn settle(id: &str, explain: impl FnOnce(u64, &mut Stability) -> Result<()>) -> Result<()> {
    let db = open()?;
    let found = db
        .query_row(
            "SELECT created,body FROM reports WHERE id=?1 AND kind='stability' AND status='recording' AND target=?2",
            [id, CHANNEL],
            |r| Ok((r.get::<_, u64>(0)?, r.get::<_, Vec<u8>>(1)?)),
        )
        .optional()?;
    let Some((created, body)) = found else {
        return Ok(());
    };
    let mut body = decode(&body)?;
    if let Payload::Stability(report) = &mut body.payload
        && report.outcome == Outcome::Incomplete
        && report.exit_code.is_none()
        && report.signal.is_none()
    {
        explain(created, report)?;
        db.execute(
            "UPDATE reports SET body=?2 WHERE id=?1 AND status='recording'",
            params![id, encode(&body)?],
        )?;
    }
    Ok(())
}

pub(super) fn recover(db: &Connection) -> Result<()> {
    use pengvin_core::diagnostics::{ATTACHMENT_DAYS, REPORT_DAYS};
    let now = now();
    let report_cutoff = now.saturating_sub(u64::from(REPORT_DAYS) * DAY);
    let receipt_cutoff = report_cutoff.saturating_sub(2 * DAY);
    db.execute(
        "UPDATE reports SET status='queued' WHERE status='recording' AND target=?1",
        [CHANNEL],
    )?;
    db.execute(
        "UPDATE reports SET status='unconfirmed',failure='expired_report' WHERE attempted=1 AND status IN ('queued','failed') AND created<?1",
        [report_cutoff],
    )?;
    db.execute(
        "DELETE FROM reports WHERE status!='deleting' AND created<?1 AND (attempted_at IS NULL OR attempted_at<?2)",
        params![report_cutoff, receipt_cutoff],
    )?;
    let cutoff = now.saturating_sub(u64::from(ATTACHMENT_DAYS) * DAY);
    db.execute("UPDATE reports SET status=CASE WHEN attempted=1 THEN 'unconfirmed' ELSE 'local' END, failure='expired' WHERE created<?1 AND status IN ('queued','failed') AND EXISTS(SELECT 1 FROM attachments WHERE report=reports.id)",[cutoff])?;
    db.execute(
        "DELETE FROM attachments WHERE report IN (SELECT id FROM reports WHERE created<?1)",
        [cutoff],
    )?;
    Ok(())
}

pub(super) fn snapshot() -> Result<Snapshot> {
    if !home().join("reports.sqlite").try_exists()? {
        return Ok(Snapshot {
            invite: true,
            fields: shared_fields(None),
            ..Default::default()
        });
    }
    let mut db = open()?;
    let tx = db.transaction()?;
    let prefs = prefs(&tx)?;
    let consent = prefs.effective();
    let entries = entries(&tx, &prefs)?;
    let latest: Option<Vec<u8>> = if consent.performance || consent.stability {
        tx.query_row(
            "SELECT body FROM reports WHERE target=?1 AND status NOT IN ('deleting','recording')
             AND body IS NOT NULL AND ((kind='performance' AND ?2) OR (kind='stability' AND ?3))
             ORDER BY created DESC,rowid DESC LIMIT 1",
            params![CHANNEL, consent.performance, consent.stability],
            |r| r.get(0),
        )
        .optional()?
    } else {
        None
    };
    tx.commit()?;
    let changed = prefs.changed();
    Ok(Snapshot {
        epoch: prefs.epoch,
        invite: !prefs.dismissed || changed,
        changed,
        consent,
        entries,
        fields: shared_fields(prefs.manifest),
        context: latest.and_then(|data| decode(&data).ok()?.environment),
        ..Default::default()
    })
}

fn entries(db: &Connection, prefs: &Preferences) -> Result<Vec<Entry>> {
    let mut stmt = db.prepare(
        "SELECT id,created,kind,status,reply,fix_pr,fixed_in,target,
            coalesce(length(body),0)+coalesce((SELECT sum(length(content)) FROM attachments WHERE report=reports.id),0),
            coalesce((SELECT max(sequence) FROM replies WHERE report=reports.id),0),failure,failures,
            EXISTS(SELECT 1 FROM notes WHERE report=reports.id AND sent=0)
         FROM reports ORDER BY created DESC,rowid DESC",
    )?;
    let entries = stmt.query_map([], |r| {
        let kind: String = r.get(2)?;
        let status: String = r.get(3)?;
        let manual = kind == "bug";
        let can_reply = manual
            && !matches!(
                status.as_str(),
                "queued" | "failed" | "deleting" | "local" | "unconfirmed"
            )
            && r.get::<_, String>(7)? == CHANNEL;
        let failure: String = r.get(10)?;
        let waiting = r.get::<_, u32>(11)? > 0;
        let can_retry = r.get::<_, String>(7)? == CHANNEL
            && (status == "deleting" && waiting
                || prefs.allows(&kind)
                    && (status == "failed" || waiting && (status == "queued" || r.get(12)?)));
        Ok(Entry {
            sequence: r.get(9)?,
            failure,
            can_retry,
            id: r.get(0)?,
            created: r.get(1)?,
            kind,
            status,
            reply: r.get(4)?,
            fix_pr: r.get(5)?,
            fixed_in: r.get(6)?,
            manual,
            can_reply,
            bytes: r.get(8)?,
        })
    })?;
    Ok(entries.collect::<rusqlite::Result<_>>()?)
}

pub(super) fn inspect(id: &str, export: bool) -> Result<String> {
    let db = open()?;
    let body: Option<Vec<u8>> =
        db.query_row("SELECT body FROM reports WHERE id=?", [id], |r| r.get(0))?;
    let compressed = body.context("Deletion requested")?;
    let data = zstd::bulk::decompress(&compressed, MAX_JSON as usize)?;
    let report: serde_json::Value = serde_json::from_slice(&data)?;
    let mut out = serde_json::json!({"report":report});
    let notes = db
        .prepare("SELECT text,sent FROM notes WHERE report=? ORDER BY rowid")?
        .query_map([id], |r| {
            Ok(serde_json::json!({"text":r.get::<_,String>(0)?,"sent":r.get::<_,bool>(1)?}))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if !notes.is_empty() {
        out["follow_up"] = notes.into();
    }
    let replies = db
        .prepare("SELECT sequence,created,text FROM replies WHERE report=? ORDER BY sequence")?
        .query_map([id], |r| {
            Ok(pengvin_core::diagnostics::TeamReply {
                sequence: r.get(0)?,
                created: r.get(1)?,
                text: r.get(2)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if !replies.is_empty() {
        out["replies"] = serde_json::to_value(replies)?;
    }
    if export {
        let files = db
            .prepare("SELECT content FROM attachments WHERE report=? ORDER BY position")?
            .query_map([id], |r| {
                Ok(base64::engine::general_purpose::STANDARD.encode(r.get::<_, Vec<u8>>(0)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        if !files.is_empty() {
            out["files_base64"] = files.into();
        }
    }
    Ok(serde_json::to_string_pretty(&out)?)
}

pub(super) fn erase(id: Option<&str>) -> Result<()> {
    if id.is_some() && !exists() {
        return Ok(());
    }
    let mut db = open()?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if id.is_none() {
        prefs(&tx)?.save(&tx)?;
    }
    tx.execute(
        "DELETE FROM reports WHERE (?1 IS NULL OR id=?1) AND (attempted=0 OR target!=?2)",
        params![id, CHANNEL],
    )?;
    tx.execute(
        "DELETE FROM attachments WHERE ?1 IS NULL OR report=?1",
        [id],
    )?;
    tx.execute("DELETE FROM notes WHERE ?1 IS NULL OR report=?1", [id])?;
    tx.execute("DELETE FROM replies WHERE ?1 IS NULL OR report=?1", [id])?;
    tx.execute("UPDATE reports SET status='deleting',body=NULL,reply='',fixed_in=NULL,fix_pr=NULL,failure='',failures=0,retry=0 WHERE (?1 IS NULL OR id=?1) AND status!='deleting'", [id])?;
    tx.commit()?;
    Ok(())
}
