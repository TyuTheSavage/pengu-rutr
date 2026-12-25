use std::fs::{DirEntry, File};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use pengvin_core::diagnostics::{Envelope, Note, Payload, REPLY_PAGE, SCHEMA};
use pengvin_link::Access;
use pengvin_link::diagnostics::{Action, Client, Reply, Request, Session};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use sha2::{Digest, Sha256};

use super::{
    cli, home, now,
    storage::{self, CHANNEL},
};

fn running() -> bool {
    let lock = pengvin_core::paths::state_home().join("run.lock");
    match File::open(lock) {
        Ok(file) => file.try_lock_shared().is_err(),
        Err(error) => error.kind() != std::io::ErrorKind::NotFound,
    }
}

fn idle(entry: &DirEntry, seconds: u64) -> bool {
    entry
        .metadata()
        .and_then(|m| m.modified())
        .and_then(|t| t.elapsed().map_err(std::io::Error::other))
        .is_ok_and(|age| age.as_secs() > seconds)
}

pub(super) fn prune() {
    let cutoff = now().saturating_sub(14 * 86_400);
    let mut kept = 0u64;
    for entry in super::evidence() {
        kept = kept.saturating_add(entry.bytes);
        if entry.created < cutoff || kept > 256 << 20 {
            let _ = super::erase_evidence(&entry.path);
        }
    }
    if !running() {
        for file in std::fs::read_dir(home().join("evidence"))
            .into_iter()
            .flatten()
            .flatten()
        {
            let name = file.file_name();
            let name = name.as_encoded_bytes();
            if (name.starts_with(b".tmp") || name.ends_with(b".partial")) && idle(&file, 600) {
                let _ = std::fs::remove_file(file.path());
            }
        }
    }
    for file in std::fs::read_dir(home().join("review"))
        .into_iter()
        .flatten()
        .flatten()
    {
        if idle(&file, 86_400) {
            let _ = std::fs::remove_file(file.path());
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delivery {
    Due,
    Sync,
    Status,
    Retry(String),
}

impl Delivery {
    fn jobs(&self, db: &Connection) -> Result<Vec<Job>> {
        let filter = match self {
            Self::Due => "retry<=?2",
            Self::Sync => "1",
            Self::Status => "kind='bug' AND status NOT IN ('queued','deleting')",
            Self::Retry(_) => "id=?2",
        };
        let sql = format!(
            "SELECT id,secret,kind,status FROM reports WHERE {READY} AND {filter}
             ORDER BY status='deleting' DESC,kind='bug' DESC,created"
        );
        let mut statement = db.prepare(&sql)?;
        let args: &[&dyn rusqlite::ToSql] = match self {
            Self::Due => &[&CHANNEL, &now()],
            Self::Retry(id) => &[&CHANNEL, id],
            _ => &[&CHANNEL],
        };
        let jobs = statement.query_map(args, |r| {
            Ok(Job {
                id: r.get(0)?,
                secret: r.get(1)?,
                kind: r.get(2)?,
                status: r.get(3)?,
            })
        })?;
        Ok(jobs.collect::<rusqlite::Result<_>>()?)
    }
}

pub(super) fn drain(delivery: Delivery) -> Result<()> {
    if delivery != Delivery::Due {
        Access::check()?;
    }
    if running() {
        ensure!(
            matches!(delivery, Delivery::Due | Delivery::Sync),
            "Delivery pauses while the title is running."
        );
        return Ok(());
    }
    if !home().is_dir() {
        return Ok(());
    }
    prune();
    if !storage::exists() {
        return Ok(());
    }
    let guard = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(home().join("sender.lock"))?;
    if guard.try_lock().is_err() {
        ensure!(
            delivery == Delivery::Due,
            "Another delivery is in progress."
        );
        return Ok(());
    }
    super::lost::settle();
    let mut db = storage::open()?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if running() {
        return Ok(());
    }
    storage::recover(&tx)?;
    if Access::current() == Access::Blocked {
        tx.commit()?;
        return Ok(());
    }
    if let Delivery::Retry(id) = &delivery {
        let prefs = storage::prefs(&tx)?;
        let (kind, deleting): (String, bool) = tx.query_row(
            "SELECT kind,status='deleting' FROM reports WHERE id=?1 AND target=?2 AND status NOT IN ('local','unconfirmed','recording','sent')
             AND (status IN ('failed','queued','deleting') OR EXISTS (SELECT 1 FROM notes WHERE report=?1 AND sent=0))",
            params![id, CHANNEL], |r| Ok((r.get(0)?, r.get(1)?)),
        ).optional()?.context("This report is no longer waiting to send.")?;
        ensure!(
            deleting || prefs.allows(&kind),
            "Sharing is off for this report."
        );
        tx.execute(
            "UPDATE reports SET status='queued' WHERE id=? AND status='failed'",
            [id],
        )?;
    }
    let jobs = delivery.jobs(&tx)?;
    tx.commit()?;
    if jobs.is_empty() {
        return Ok(());
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let result = rt.block_on(async {
        let mut session = Session::default();
        let result = deliver(&mut db, jobs, delivery == Delivery::Status, &mut session).await;
        session.close().await;
        result
    });
    rt.shutdown_background();
    result
}

const READY: &str =
    "target=?1 AND status NOT IN ('recording','local','unconfirmed','failed','sent')";

fn pending(db: &Connection) -> Result<bool> {
    Ok(db.query_row(
        &format!("SELECT EXISTS(SELECT 1 FROM reports WHERE ({READY} AND retry<=?2) OR (target=?1 AND status='recording'))"),
        params![CHANNEL, now()],
        |r| r.get(0),
    )?)
}

#[cfg(feature = "launcher")]
pub fn retry_in() -> Option<Duration> {
    if !storage::exists() || running() || Access::current() == Access::Blocked {
        return None;
    }
    let db = storage::open().ok()?;
    let consent = storage::prefs(&db).ok()?.effective();
    let sql = format!("SELECT min(retry) FROM reports WHERE {READY}
        AND (status='deleting' OR kind='bug' OR (kind='performance' AND ?2) OR (kind='stability' AND ?3))");
    let retry = db
        .query_row(
            &sql,
            params![CHANNEL, consent.performance, consent.stability],
            |r| r.get::<_, Option<u64>>(0),
        )
        .ok()??;
    Some(Duration::from_secs(
        retry.saturating_sub(now()).clamp(30, 21600),
    ))
}

struct Job {
    id: String,
    secret: String,
    kind: String,
    status: String,
}

enum Outcome {
    Done,
    Held,
}

impl Job {
    fn current(&self, db: &Connection) -> Result<bool> {
        if Access::current() == Access::Blocked {
            return Ok(false);
        }
        let status = db
            .query_row(
                "SELECT status FROM reports WHERE id=?1 AND target=?2",
                params![self.id, CHANNEL],
                |r| r.get::<_, String>(0),
            )
            .optional()?;
        if status.as_ref() != Some(&self.status) {
            return Ok(false);
        }
        if self.status == "deleting" {
            return Ok(true);
        }
        let prefs = storage::prefs(db)?;
        Ok(prefs.allows(&self.kind))
    }

    async fn paused(&self, db: &Connection) -> Result<()> {
        let mut guard = tokio::time::interval(Duration::from_millis(100));
        loop {
            guard.tick().await;
            if running() || !self.current(db)? {
                return Ok(());
            }
        }
    }

    fn load(&self, db: &Connection) -> Result<Option<Envelope>> {
        let compressed: Option<Vec<u8>> = db.query_row(
            "SELECT body FROM reports WHERE id=?1 AND status='queued'",
            [&self.id],
            |r| r.get(0),
        )?;
        Ok(compressed
            .and_then(|bytes| storage::decode(&bytes).ok())
            .filter(|body| {
                body.schema == SCHEMA
                    && matches!(
                        (&body.payload, self.kind.as_str()),
                        (Payload::Performance(_), "performance")
                            | (Payload::Stability(_), "stability")
                            | (Payload::Bug(_), "bug")
                    )
            }))
    }

    async fn send(
        &self,
        db: &Connection,
        client: &Client,
        action: Action,
        body: &[u8],
    ) -> Result<Reply> {
        ensure!(!running() && self.current(db)?, "Delivery paused");
        client
            .send(
                Request {
                    report: self.id.clone(),
                    secret: self.secret.clone(),
                    action,
                },
                body,
            )
            .await
    }

    fn defer(&self, db: &Connection, reason: &str) -> Result<()> {
        db.execute(
            "UPDATE reports SET retry=?2+min(21600,30 << min(10,failures)),failures=failures+1,failure=?4 WHERE id=?1 AND status=?3",
            params![self.id, now(), self.status, reason],
        )?;
        Ok(())
    }

    fn fail(&self, db: &Connection, reason: &str) -> Result<()> {
        db.execute(
            "UPDATE reports SET status='failed',failure=?2 WHERE id=?1 AND status='queued'",
            params![self.id, reason],
        )?;
        Ok(())
    }

    async fn store(
        &self,
        db: &Connection,
        client: &Client,
        action: Action,
        body: &[u8],
    ) -> Result<bool> {
        let file = matches!(action, Action::File(_));
        match self.send(db, client, action, body).await? {
            Reply::Accepted => return Ok(true),
            Reply::Gone => {
                db.execute(
                    "DELETE FROM reports WHERE id=?1 AND status='queued'",
                    [&self.id],
                )?;
            }
            Reply::Refused => self.fail(db, if file { "file_refused" } else { "refused" })?,
            Reply::Retry => {
                self.defer(db, "busy")?;
            }
            _ => anyhow::bail!("Report delivery deferred"),
        }
        Ok(false)
    }

    async fn upload(&self, db: &Connection, client: &Client, body: &Envelope) -> Result<Outcome> {
        if !self
            .store(db, client, Action::Put, &storage::encode(body)?)
            .await?
        {
            return Ok(Outcome::Done);
        }
        let files = match &body.payload {
            Payload::Bug(bug) => bug.files.as_slice(),
            _ => &[][..],
        };
        for (i, file) in files.iter().enumerate() {
            let content = db
                .query_row(
                    "SELECT content FROM attachments WHERE report=?1 AND position=?2",
                    params![self.id, i],
                    |r| r.get::<_, Vec<u8>>(0),
                )
                .optional()?
                .filter(|content| {
                    file.bytes == content.len() as u64
                        && file.sha256 == format!("{:x}", Sha256::digest(content))
                });
            let Some(content) = content else {
                self.fail(db, "file_changed")?;
                return Ok(Outcome::Done);
            };
            if !self
                .store(db, client, Action::File(u8::try_from(i)?), &content)
                .await?
            {
                return Ok(Outcome::Done);
            }
        }
        let tx = db.unchecked_transaction()?;
        let status = if self.kind == "bug" {
            "received"
        } else {
            "sent"
        };
        let settled = tx.execute(
            "UPDATE reports SET status=?2,failures=0,retry=?3+3600,failure='',attempted_at=?3 WHERE id=?1 AND status='queued'",
            params![self.id, status, now()],
        )?;
        if settled == 1 {
            tx.execute("DELETE FROM attachments WHERE report=?", [&self.id])?;
        }
        tx.commit()?;
        Ok(Outcome::Done)
    }

    async fn send_notes(&self, db: &Connection, client: &Client) -> Result<bool> {
        let notes = db
            .prepare("SELECT nonce,text FROM notes WHERE report=? AND sent=0 ORDER BY rowid")?
            .query_map([&self.id], |r| {
                Ok((r.get::<_, String>(0)?, Note { text: r.get(1)? }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut held = false;
        for (nonce, note) in notes {
            let action = Action::Note(nonce.clone());
            match self
                .send(db, client, action, &serde_json::to_vec(&note)?)
                .await?
            {
                Reply::Accepted => {
                    db.execute("UPDATE notes SET sent=1 WHERE nonce=?", [nonce])?;
                }
                Reply::Refused => held = true,
                _ => {
                    held = true;
                    break;
                }
            }
        }
        Ok(held)
    }

    async fn track(&self, db: &Connection, client: &Client, status_only: bool) -> Result<Outcome> {
        let held = !status_only && self.send_notes(db, client).await?;
        let mut cursor: i64 = db.query_row(
            "SELECT coalesce(max(sequence),0) FROM replies WHERE report=?",
            [&self.id],
            |r| r.get(0),
        )?;
        loop {
            let tracking = match self.send(db, client, Action::Updates(cursor), &[]).await? {
                Reply::Tracking(tracking) => tracking,
                Reply::Missing | Reply::Gone => {
                    db.execute(
                        "UPDATE reports SET status='local',failure='' WHERE id=?1 AND status=?2",
                        params![self.id, self.status],
                    )?;
                    return Ok(Outcome::Done);
                }
                _ => anyhow::bail!("Report status unavailable"),
            };
            let tx = db.unchecked_transaction()?;
            if !self.current(&tx)? {
                return Ok(Outcome::Done);
            }
            for reply in &tracking.replies {
                ensure!(reply.sequence == cursor + 1, "Unexpected response order");
                tx.execute(
                    "INSERT INTO replies(report,sequence,created,text) VALUES(?,?,?,?)",
                    params![self.id, reply.sequence, reply.created, reply.text],
                )?;
                cursor = reply.sequence;
            }
            if let Some(last) = tracking.replies.last() {
                tx.execute(
                    "UPDATE reports SET reply=?2 WHERE id=?1",
                    params![self.id, last.text],
                )?;
            }
            let more = tracking.replies.len() == REPLY_PAGE;
            if !more {
                let status = serde_json::to_value(tracking.status)?;
                tx.execute(
                    "UPDATE reports SET status=?2,fix_pr=?3,fixed_in=?4 WHERE id=?1",
                    params![self.id, status.as_str(), tracking.fix_pr, tracking.fixed_in],
                )?;
                if held {
                    tx.execute("UPDATE reports SET failure='note',failures=failures+1,retry=?2+min(21600,30 << min(10,failures)) WHERE id=?1", params![self.id, now()])?;
                } else {
                    tx.execute("UPDATE reports SET failure='',failures=0,retry=?2+3600 WHERE id=?1 AND NOT EXISTS (SELECT 1 FROM notes WHERE report=?1 AND sent=0)", params![self.id, now()])?;
                }
            }
            tx.commit()?;
            if !more {
                return Ok(if held { Outcome::Held } else { Outcome::Done });
            }
        }
    }

    async fn execute(
        &self,
        db: &Connection,
        client: &Client,
        body: Option<&Envelope>,
        status_only: bool,
    ) -> Result<Outcome> {
        match (self.status.as_str(), body) {
            ("deleting", _) => {
                ensure!(
                    matches!(
                        self.send(db, client, Action::Erase, &[]).await?,
                        Reply::Accepted | Reply::Gone
                    ),
                    "Deletion pending"
                );
                db.execute(
                    "DELETE FROM reports WHERE id=? AND status='deleting'",
                    [&self.id],
                )?;
                Ok(Outcome::Done)
            }
            ("queued", Some(body)) => self.upload(db, client, body).await,
            ("queued", None) => Ok(Outcome::Done),
            _ => self.track(db, client, status_only).await,
        }
    }
}

async fn deliver(
    db: &mut Connection,
    jobs: Vec<Job>,
    status_only: bool,
    session: &mut Session,
) -> Result<()> {
    let mut waiting = false;
    let mut connection = None;
    let mut misses = 0;
    for job in &jobs {
        if running() || misses >= 3 {
            break;
        }
        if !job.current(db)? {
            continue;
        }
        let client = if let Some(client) = &connection {
            client
        } else {
            let connected = tokio::select! {
                result = session.connect(cli::development()) => result,
                paused = job.paused(db) => {
                    paused?;
                    session.close().await;
                    continue;
                }
            };
            match connected {
                Ok(client) => connection.insert(client),
                Err(error) => {
                    tracing::debug!(%error, "Cannot reach diagnostics");
                    if !status_only {
                        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
                        for pending in &jobs {
                            if pending.current(&tx)? {
                                pending.defer(&tx, "unreachable")?;
                            }
                        }
                        tx.commit()?;
                    }
                    anyhow::bail!("Couldn’t reach the diagnostics server.");
                }
            }
        };
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if !job.current(&tx)? || running() {
            continue;
        }
        let body = if job.status == "queued" {
            let Some(body) = job.load(&tx)? else {
                tx.execute(
                    "UPDATE reports SET status=CASE WHEN attempted=1 THEN 'unconfirmed' ELSE 'local' END,failure='unreadable' WHERE id=?1 AND status='queued'",
                    [&job.id],
                )?;
                tx.commit()?;
                continue;
            };
            tx.execute(
                "UPDATE reports SET attempted=1,attempted_at=?2 WHERE id=?1",
                params![job.id, now()],
            )?;
            Some(body)
        } else {
            None
        };
        tx.commit()?;
        let result = tokio::select! {
            result = job.execute(db, client, body.as_ref(), status_only) => result,
            paused = job.paused(db) => { paused?; continue; }
        };
        match result {
            Ok(outcome) => {
                misses = 0;
                waiting |= matches!(outcome, Outcome::Held);
            }
            Err(error) => {
                tracing::debug!(%error, "Report delivery deferred");
                if running() {
                    break;
                }
                if job.current(db)? {
                    if !status_only {
                        job.defer(db, "interrupted")?;
                    }
                    misses += 1;
                    waiting = true;
                }
            }
        }
    }
    ensure!(!waiting, "Some reports are still waiting for delivery");
    Ok(())
}

pub fn deliver_after_exit() {
    if home().is_dir() {
        prune();
    }
    use std::process::{Command, Stdio};
    if storage::exists()
        && Access::current() != Access::Blocked
        && let Ok(db) = storage::open()
        && pending(&db).unwrap_or(false)
        && let Ok(exe) = std::env::current_exe()
    {
        let _ = Command::new(exe)
            .args(["diagnostics", "deliver"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
}
