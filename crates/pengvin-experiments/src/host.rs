use crate::{
    model::{
        self, Capabilities, Execution, Experiment, Lease, Listing, Offer, Outcome, Progress, Record,
    },
    storage,
    wire::{self, Request, Response},
};
use anyhow::{Context, Result, ensure};
use iroh::{Endpoint, endpoint::presets};
use pengvin_link::diagnostics;
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

const TTL: i64 = 90;
const RECOVERY: i64 = 86400;
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS cohort(id TEXT PRIMARY KEY,architecture TEXT);
CREATE TABLE IF NOT EXISTS experiments(id INTEGER PRIMARY KEY, spec TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'open', priority INTEGER NOT NULL DEFAULT 0, position INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS experiment_inputs(experiment INTEGER PRIMARY KEY REFERENCES experiments ON DELETE CASCADE, inputs TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS participants(id TEXT PRIMARY KEY, capabilities TEXT NOT NULL, seen INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS runtime(
 participant TEXT REFERENCES participants ON DELETE CASCADE,
 experiment INTEGER REFERENCES experiments,
 updated INTEGER NOT NULL,
 elapsed INTEGER NOT NULL,
 PRIMARY KEY(participant,experiment)
);
CREATE TABLE IF NOT EXISTS reservations(id TEXT PRIMARY KEY, experiment INTEGER NOT NULL REFERENCES experiments, participant TEXT NOT NULL REFERENCES participants, gpu TEXT NOT NULL, expires INTEGER NOT NULL, offer TEXT NOT NULL, capabilities TEXT NOT NULL, progress TEXT);
CREATE INDEX IF NOT EXISTS reservations_expiry ON reservations(expires);
CREATE INDEX IF NOT EXISTS reservations_participant ON reservations(participant);
CREATE TABLE IF NOT EXISTS interruptions(
 participant TEXT NOT NULL, experiment INTEGER NOT NULL REFERENCES experiments ON DELETE CASCADE,
 attempts INTEGER NOT NULL, PRIMARY KEY(participant,experiment)
);
CREATE TABLE IF NOT EXISTS executions(id TEXT PRIMARY KEY, experiment INTEGER NOT NULL REFERENCES experiments, participant TEXT NOT NULL REFERENCES participants, gpu TEXT NOT NULL, outcome TEXT NOT NULL, submitted INTEGER NOT NULL, result BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS execution_failures(id TEXT PRIMARY KEY REFERENCES executions ON DELETE CASCADE, kind TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sample_versions(id TEXT PRIMARY KEY,revision TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempt_versions(
 participant TEXT NOT NULL, experiment INTEGER NOT NULL REFERENCES experiments ON DELETE CASCADE,
 revision TEXT NOT NULL, PRIMARY KEY(participant,experiment)
);
CREATE TRIGGER IF NOT EXISTS release_version AFTER DELETE ON reservations
 WHEN NOT EXISTS(SELECT 1 FROM executions WHERE id=old.id) BEGIN
 DELETE FROM sample_versions WHERE id=old.id;
END;
CREATE INDEX IF NOT EXISTS executions_peer ON executions(participant,experiment,outcome);
CREATE INDEX IF NOT EXISTS executions_sample ON executions(experiment, outcome, gpu, participant);
CREATE TABLE IF NOT EXISTS studio_version(singleton INTEGER PRIMARY KEY, identity TEXT NOT NULL, revision INTEGER NOT NULL);
INSERT OR IGNORE INTO studio_version VALUES(1,lower(hex(randomblob(12))),0);
CREATE TABLE IF NOT EXISTS studio_changes(experiment INTEGER PRIMARY KEY, revision INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS studio_revision ON studio_changes(revision);
CREATE TABLE IF NOT EXISTS evidence_previews(id TEXT PRIMARY KEY REFERENCES executions(id) ON DELETE CASCADE,preview TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS studio_experiments_insert AFTER insert ON experiments BEGIN
 UPDATE studio_version SET revision=revision+1 WHERE singleton=1;
 INSERT OR REPLACE INTO studio_changes SELECT new.id,revision FROM studio_version WHERE singleton=1;
END;
CREATE TRIGGER IF NOT EXISTS studio_experiments_update AFTER update ON experiments BEGIN
 UPDATE studio_version SET revision=revision+1 WHERE singleton=1;
 INSERT OR REPLACE INTO studio_changes SELECT new.id,revision FROM studio_version WHERE singleton=1;
END;
CREATE TRIGGER IF NOT EXISTS studio_executions_insert AFTER insert ON executions BEGIN
 UPDATE studio_version SET revision=revision+1 WHERE singleton=1;
 INSERT OR REPLACE INTO studio_changes SELECT new.experiment,revision FROM studio_version WHERE singleton=1;
END;
CREATE TRIGGER IF NOT EXISTS studio_reservations_insert AFTER insert ON reservations BEGIN
 UPDATE studio_version SET revision=revision+1 WHERE singleton=1;
 INSERT OR REPLACE INTO studio_changes SELECT new.experiment,revision FROM studio_version WHERE singleton=1;
END;
CREATE TRIGGER IF NOT EXISTS studio_reservations_delete AFTER delete ON reservations BEGIN
 UPDATE studio_version SET revision=revision+1 WHERE singleton=1;
 INSERT OR REPLACE INTO studio_changes SELECT old.experiment,revision FROM studio_version WHERE singleton=1;
END;
CREATE TRIGGER IF NOT EXISTS studio_reservations_update AFTER update ON reservations BEGIN
 UPDATE studio_version SET revision=revision+1 WHERE singleton=1;
 INSERT OR REPLACE INTO studio_changes SELECT new.experiment,revision FROM studio_version WHERE singleton=1;
END;

";

type Previews = (Vec<serde_json::Value>, Vec<(String, String)>);

pub struct Host {
    db: Connection,
    pub blobs: PathBuf,
}
#[derive(Serialize)]
pub struct QueueRow {
    revision: String,
    pub min_protocol: u16,
    position: i64,
    pub id: i64,
    pub title: String,
    pub state: String,
    pub priority: i64,
    pub target: u32,
    pub done: u32,
    pub running: u32,
    pub filter: model::Target,
    pub settings: model::Settings,
    pub passes: usize,
    pub order: Vec<usize>,
    pub configs: Vec<model::Config>,
    pub names: Vec<Option<String>>,
    pub builds: Vec<usize>,
    pub variants: usize,
    pub per_gpu: Option<u32>,
}
#[derive(Serialize)]
pub struct Machine {
    pub id: String,
    pub capabilities: Capabilities,
    pub experiment: Option<i64>,
    pub progress: Option<Progress>,
    pub compatible: Vec<i64>,
    pub seen: i64,
    pub online: bool,
}

impl Host {
    pub fn open(path: &Path) -> Result<Self> {
        storage::folder(path)?;
        let mut db = Connection::open(path.join("host.sqlite"))?;
        db.busy_timeout(Duration::from_secs(3))?;
        db.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON; PRAGMA temp_store=MEMORY;",
        )?;
        db.execute_batch(SCHEMA)?;
        Self::index_samples(&mut db)?;
        if db.table_exists(None, "trusted")? {
            Self::migrate_results(&mut db)?;
        }
        Ok(Self {
            db,
            blobs: path.join("blobs"),
        })
    }
    pub fn inputs(&self, id: i64) -> Result<Vec<serde_json::Value>> {
        self.db
            .query_row(
                "SELECT inputs FROM experiment_inputs WHERE experiment=?1",
                [id],
                |row| row.get::<_, String>(0),
            )
            .optional()?
            .map(|v| serde_json::from_str(&v))
            .transpose()
            .map(|v| v.unwrap_or_default())
            .map_err(Into::into)
    }
    pub fn create(&self, exp: &Experiment, inputs: &[serde_json::Value]) -> Result<i64> {
        exp.validate()?;
        if exp.save.is_some() {
            crate::save::Save::stage(&self.blobs)?;
        }
        ensure!(
            exp.plan
                .builds()
                .iter()
                .flat_map(|b| &b.deltas)
                .all(|d| self
                    .blobs
                    .join(&d.payload)
                    .metadata()
                    .is_ok_and(|m| m.is_file() && m.len() == d.bytes as u64)),
            "missing source delta"
        );
        let tx = rusqlite::Transaction::new_unchecked(
            &self.db,
            rusqlite::TransactionBehavior::Immediate,
        )?;
        let id = tx.query_row("SELECT coalesce(max(id),0)+1 FROM experiments", [], |r| {
            r.get(0)
        })?;
        let mut signed = exp.clone();
        signed.sign(id)?;
        tx.execute("INSERT INTO experiments(id,spec,position) VALUES (?1,?2,(SELECT COALESCE(MAX(position),0)+1 FROM experiments))", params![id,serde_json::to_string(&signed)?])?;
        if !inputs.is_empty() {
            tx.execute(
                "INSERT INTO experiment_inputs VALUES(?1,?2)",
                params![id, serde_json::to_string(inputs)?],
            )?;
        }
        tx.commit()?;
        Ok(id)
    }
    pub fn experiment(&self, id: i64) -> Result<Experiment> {
        Self::spec(&self.db, id)
    }
    fn spec(db: &Connection, id: i64) -> Result<Experiment> {
        storage::experiment(&db.query_row(
            "SELECT spec FROM experiments WHERE id=?1",
            [id],
            |r| r.get::<_, String>(0),
        )?)
    }
    pub fn priority(&self, id: i64, value: i64) -> Result<()> {
        ensure!(
            self.db.execute(
                "UPDATE experiments SET priority=?2 WHERE id=?1 AND state='open'",
                params![id, value]
            )? == 1,
            "Experiment is not open."
        );
        Ok(())
    }
    pub fn move_before(&mut self, id: i64, before: i64) -> Result<()> {
        ensure!(id != before, "choose a different experiment");
        let tx = self
            .db
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let position: i64 = tx.query_row(
            "SELECT position FROM experiments WHERE id=?1 AND state='open'",
            [before],
            |r| r.get(0),
        )?;
        tx.execute(
            "UPDATE experiments SET position=position+1 WHERE position>=?1",
            [position],
        )?;
        ensure!(
            tx.execute(
                "UPDATE experiments SET position=?2 WHERE id=?1 AND state='open'",
                params![id, position]
            )? == 1,
            "Experiment is not open."
        );
        tx.commit()?;
        Ok(())
    }
    pub fn close(&mut self, id: i64) -> Result<()> {
        let tx = self
            .db
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        ensure!(
            tx.execute(
                "UPDATE experiments SET state='closed' WHERE id=?1 AND state='open'",
                [id]
            )? == 1,
            "Experiment is not open."
        );
        tx.execute(
            "UPDATE reservations SET expires=0 WHERE experiment=?1",
            [id],
        )?;
        tx.commit()?;
        Ok(())
    }
    fn read_experiments(
        db: &Connection,
        protocol: u16,
    ) -> Result<Vec<(i64, Experiment, String, i64)>> {
        let mut query = db.prepare("SELECT id,spec,state,priority FROM experiments WHERE state='open' AND json_extract(spec,'$.min_protocol')<=?1 ORDER BY priority DESC,position,id")?;
        let mut rows = query.query([protocol])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push((
                row.get(0)?,
                storage::experiment(&row.get::<_, String>(1)?)?,
                row.get(2)?,
                row.get(3)?,
            ));
        }
        Ok(out)
    }
    fn counts(db: &Connection, id: i64, revision: &str, at: i64) -> Result<(u32, u32)> {
        Ok(db
            .prepare_cached(
                "SELECT
            (SELECT COUNT(DISTINCT participant) FROM executions JOIN sample_versions USING(id)
             WHERE experiment=?1 AND outcome='completed' AND revision=?2),
            (SELECT COUNT(*) FROM reservations JOIN sample_versions USING(id)
             WHERE experiment=?1 AND expires>?3 AND revision=?2)",
            )?
            .query_row(params![id, revision, at], |r| Ok((r.get(0)?, r.get(1)?)))?)
    }
    pub fn queue(&self) -> Result<Vec<QueueRow>> {
        self.queue_since(None, storage::now() as i64)
    }
    fn queue_since(&self, since: Option<(i64, i64)>, at: i64) -> Result<Vec<QueueRow>> {
        let all = "SELECT id,spec,state,priority,position FROM experiments ORDER BY priority DESC,position,id";
        let delta = "SELECT id,spec,state,priority,position FROM experiments WHERE id IN (SELECT experiment FROM studio_changes WHERE revision>?1 UNION SELECT experiment FROM reservations WHERE expires>?2 AND expires<=?3)";
        let mut q = self.db.prepare(if since.is_some() { delta } else { all })?;
        let mut rows = match since {
            Some((revision, time)) => q.query(params![revision, time, at])?,
            None => q.query([])?,
        };
        let mut queue = vec![];
        while let Some(r) = rows.next()? {
            let id = r.get(0)?;
            let e = storage::experiment(&r.get::<_, String>(1)?)?;
            let mut state: String = r.get(2)?;
            if state == "open" && !e.current() {
                state = if e.seal.is_none() {
                    "unsigned"
                } else {
                    "expired"
                }
                .into();
            }
            let priority = r.get(3)?;
            let revision = e.revision();
            let (done, running) = Self::counts(&self.db, id, &revision, at)?;
            queue.push(QueueRow {
                revision,
                min_protocol: e.min_protocol,
                position: r.get(4)?,
                id,
                names: e.plan.names(),
                configs: e.configs(),
                builds: e.plan.build_indices(),
                order: e.plan.order.clone(),
                title: e.title,
                filter: e.target,
                settings: e.settings,
                passes: e.plan.order.len(),
                variants: e.plan.builds().len(),
                per_gpu: e.sample.max_per_gpu,
                state,
                priority,
                target: e.sample.machines,
                done,
                running,
            });
        }
        Ok(queue)
    }
    fn listing(
        db: &Connection,
        id: i64,
        mut experiment: Experiment,
        now: i64,
    ) -> Result<Option<Listing>> {
        if !experiment.current() {
            return Ok(None);
        }
        let revision = experiment.revision();
        let (done, running) = Self::counts(db, id, &revision, now)?;
        if done + running >= experiment.sample.machines {
            return Ok(None);
        }
        let full_gpus = if let Some(max) = experiment.sample.max_per_gpu {
            let mut query = db.prepare_cached(
                "SELECT gpu FROM (
                SELECT gpu FROM executions JOIN sample_versions USING(id)
                WHERE experiment=?1 AND outcome='completed' AND revision=?4
                UNION ALL SELECT gpu FROM reservations JOIN sample_versions USING(id)
                WHERE experiment=?1 AND expires>?2 AND revision=?4
            ) GROUP BY gpu HAVING COUNT(*)>=?3",
            )?;
            query
                .query_map(params![id, now, max, revision], |row| row.get(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        experiment.target.machines.clear();
        Ok(Some(Listing {
            id,
            experiment,
            full_gpus,
        }))
    }
    fn catalog(db: &Connection, offset: u32, now: i64, protocol: u16) -> Result<Response> {
        let mut query = db.prepare("SELECT id,spec FROM experiments WHERE state='open' AND json_extract(spec,'$.min_protocol')<=?2 ORDER BY priority DESC,position,id LIMIT 129 OFFSET ?1")?;
        let mut rows = query.query(params![offset, protocol])?;
        let mut listings = Vec::new();
        for _ in 0..128 {
            let Some(row) = rows.next()? else {
                return Ok(Response::Catalog {
                    listings,
                    more: false,
                });
            };
            let experiment = storage::experiment(&row.get::<_, String>(1)?)?;
            if experiment.min_protocol <= protocol
                && let Some(listing) = Self::listing(db, row.get(0)?, experiment, now)?
            {
                listings.push(listing);
            }
        }
        Ok(Response::Catalog {
            listings,
            more: rows.next()?.is_some(),
        })
    }
    fn automatic_blocked(db: &Connection, peer: &str, now: i64) -> Result<bool> {
        let failures: u32 = db.query_row(
            "SELECT COUNT(DISTINCT e.experiment)
             FROM executions e
             LEFT JOIN execution_failures ef ON ef.id = e.id
             LEFT JOIN sample_versions v ON v.id = e.id
             WHERE e.participant = ?1
               AND e.submitted > ?2
               AND e.outcome = 'failed'
               AND coalesce(ef.kind, '') != 'Download'
               AND NOT EXISTS (
                   SELECT 1 FROM executions e2
                   JOIN execution_failures ef2 ON ef2.id = e2.id
                   JOIN sample_versions v2 ON v2.id = e2.id
                   WHERE e2.experiment = e.experiment
                     AND v2.revision = v.revision
                     AND e2.submitted > ?2
                     AND ef.kind NOT IN ('Gpu', 'Unknown')
                     AND e2.participant != e.participant
                     AND e2.outcome = 'failed'
                     AND ef2.kind = ef.kind
               )
               AND e.rowid > coalesce((
                   SELECT MAX(rowid) FROM executions
                   WHERE participant = ?1 AND outcome IN ('completed', 'supplemental')
               ), 0)",
            params![peer, now - 3600],
            |row| row.get(0),
        )?;
        Ok(failures >= model::SESSION_FAILURE_LIMIT)
    }
    fn offers(
        db: &Connection,
        peer: &str,
        c: &Capabilities,
        now: i64,
        requested: Option<i64>,
        renewing: Option<&str>,
    ) -> Result<Vec<Offer>> {
        if c.until.is_some() && renewing.is_none() && Self::automatic_blocked(db, peer, now)? {
            return Ok(Vec::new());
        }
        let mut eligible = Vec::new();
        let schedule: std::collections::HashMap<_, _> =
            c.schedule.iter().map(|e| (e.id, e)).collect();
        let mut waiting = std::collections::HashSet::new();
        if c.until.is_some() && requested.is_none() {
            let mut q=db.prepare("SELECT capabilities FROM participants p WHERE id<>?1 AND seen>?2 AND NOT EXISTS(SELECT 1 FROM reservations WHERE participant=p.id AND expires>?3)")?;
            let mut rows = q.query(params![peer, now - 30, now])?;
            while let Some(row) = rows.next()? {
                let other: Capabilities = serde_json::from_str(&row.get::<_, String>(0)?)?;
                if let Some(until) = other.until {
                    waiting.extend(
                        other
                            .schedule
                            .iter()
                            .filter(|e| {
                                e.cold == 0 && e.seconds <= until.saturating_sub(now as u64)
                            })
                            .map(|e| e.id),
                    );
                }
            }
        }
        for (id, exp, _, priority) in Self::read_experiments(db, c.protocol)? {
            if requested.is_some_and(|wanted| wanted != id)
                || !exp.target.matches(&c.hardware)
                || !exp.target.allows(peer)
            {
                continue;
            }
            if !exp.target.distribution.is_empty() {
                let Some(arch) = c.hardware.architecture else {
                    continue;
                };
                let n: u32 = db.query_row(
                    "SELECT (SELECT COUNT(*) FROM executions JOIN cohort USING(id) JOIN sample_versions USING(id)
                     WHERE experiment=?1 AND outcome='completed' AND architecture=?2 AND revision=?4)
                     + (SELECT COUNT(*) FROM reservations JOIN sample_versions USING(id)
                     WHERE experiment=?1 AND expires>?3 AND json_extract(capabilities,'$.hardware.architecture')=?2 AND revision=?4)",
                    params![id, serde_json::to_value(arch)?.as_str(), now, exp.revision()],
                    |r| r.get(0),
                )?;
                if n >= exp.target.distribution[&arch] {
                    continue;
                }
            }
            let mut rank = (false, 0, 0, 0);
            if let Some(until) = c.until {
                let Some(e) = schedule.get(&id) else { continue };
                if e.seconds > until.saturating_sub(now as u64) {
                    continue;
                }
                rank = (
                    e.cold > 0 && waiting.contains(&id),
                    e.cold,
                    e.builds,
                    e.seconds,
                );
            }
            let Some(offer) = Self::listing(db, id, exp, now)?.and_then(|l| c.offer(l)) else {
                continue;
            };
            let used: bool = db.query_row(
                "SELECT count(*) FILTER(WHERE e.outcome IN ('completed','supplemental'))>0
                     OR count(*) FILTER(WHERE e.outcome='failed' AND coalesce(ef.kind, '') != 'Download')
                      + coalesce((SELECT attempts FROM interruptions JOIN attempt_versions USING(participant,experiment)
                                  WHERE experiment=?1 AND participant=?2 AND revision=?6),0)
                      + (SELECT count(*) FROM reservations JOIN sample_versions USING(id)
                          WHERE experiment=?1 AND participant=?2 AND revision=?6
                          AND expires BETWEEN 1 AND ?4 AND id IS NOT ?5) >= ?3
                 FROM executions e
                 JOIN sample_versions sv ON sv.id = e.id
                 LEFT JOIN execution_failures ef ON ef.id = e.id
                 WHERE e.experiment=?1 AND e.participant=?2 AND sv.revision=?6",
                params![id, peer, model::FAILURE_LIMIT, now, renewing, offer.experiment.revision()],
                |r| r.get(0),
            )?;
            if !used {
                eligible.push((std::cmp::Reverse(priority), rank, offer));
            }
        }
        eligible.sort_by_key(|(priority, rank, _)| (*priority, *rank));
        Ok(eligible.into_iter().map(|(_, _, offer)| offer).collect())
    }
    fn seen(db: &Connection, peer: &str, caps: &Capabilities, now: i64) -> Result<()> {
        caps.validate()?;
        db.execute("INSERT INTO participants VALUES(?1,?2,?3) ON CONFLICT(id) DO UPDATE SET capabilities=excluded.capabilities,seen=excluded.seen", params![peer,serde_json::to_string(caps)?,now])?;
        Ok(())
    }
    fn reservation(
        db: &Connection,
        peer: &str,
        id: &str,
    ) -> Result<Option<(Offer, Capabilities, i64)>> {
        let row=db.query_row("SELECT offer,capabilities,expires FROM reservations WHERE id=?1 AND participant=?2",params![id,peer],|r|Ok((r.get::<_,String>(0)?,r.get::<_,String>(1)?,r.get(2)?))).optional()?;
        row.map(|(o, c, t)| Ok((serde_json::from_str(&o)?, serde_json::from_str(&c)?, t)))
            .transpose()
    }
    fn retire(db: &Connection, before: i64, retry: Option<(&str, i64)>) -> Result<()> {
        let (peer, experiment) = retry.unzip();
        let mut removed = db.prepare_cached(
            "DELETE FROM reservations WHERE expires<=?1 AND (?2 IS NULL OR (participant=?2 AND experiment=?3))
             RETURNING participant,experiment,expires",
        )?;
        let mut rows = removed.query(params![before, peer, experiment])?;
        while let Some(row) = rows.next()? {
            if row.get::<_, i64>(2)? > 0 {
                db.execute(
                    "INSERT INTO interruptions VALUES(?1,?2,1) ON CONFLICT(participant,experiment)
                     DO UPDATE SET attempts=attempts+1",
                    params![row.get::<_, String>(0)?, row.get::<_, i64>(1)?],
                )?;
            }
        }
        Ok(())
    }
    fn purge(&mut self) -> Result<()> {
        let tx = self.db.transaction()?;
        let cutoff = storage::now() as i64 - RECOVERY;
        Self::retire(&tx, cutoff, None)?;
        tx.execute("DELETE FROM runtime WHERE updated<?1 AND NOT EXISTS(SELECT 1 FROM reservations WHERE participant=runtime.participant AND experiment=runtime.experiment)",[cutoff])?;
        tx.execute("DELETE FROM attempt_versions WHERE NOT EXISTS(SELECT 1 FROM runtime r WHERE r.participant=attempt_versions.participant AND r.experiment=attempt_versions.experiment) AND NOT EXISTS(SELECT 1 FROM interruptions i WHERE i.participant=attempt_versions.participant AND i.experiment=attempt_versions.experiment)", [])?;
        tx.execute("DELETE FROM participants WHERE abs(seen)<?1 AND NOT EXISTS(SELECT 1 FROM executions WHERE participant=participants.id) AND NOT EXISTS(SELECT 1 FROM reservations WHERE participant=participants.id)",[cutoff])?;
        tx.commit()?;
        Ok(())
    }
    fn fits(
        db: &Connection,
        id: i64,
        exp: &Experiment,
        gpu: &str,
        arch: Option<&str>,
    ) -> Result<bool> {
        let (done, same_gpu, same_arch): (u32, u32, u32) = db.query_row(
            "SELECT count(*),count(*) FILTER(WHERE gpu=?2),count(*) FILTER(WHERE architecture=?3)
             FROM executions JOIN cohort USING(id) JOIN sample_versions USING(id)
             WHERE experiment=?1 AND outcome='completed' AND revision=?4",
            params![id, gpu, arch, exp.revision()],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        let max_arch = if exp.target.distribution.is_empty() {
            None
        } else {
            let Some(arch) = arch else { return Ok(false) };
            let arch: model::Architecture = serde_json::from_value(arch.into())?;
            Some(*exp.target.distribution.get(&arch).unwrap_or(&0))
        };
        Ok(done < exp.sample.machines
            && exp.sample.max_per_gpu.is_none_or(|max| same_gpu < max)
            && max_arch.is_none_or(|max| same_arch < max))
    }
    fn account(db: &Connection, peer: &str, id: i64, now: i64) -> Result<()> {
        db.execute("UPDATE runtime SET elapsed=elapsed+max(0,min(?3-updated,?4)),updated=?3 WHERE participant=?1 AND experiment=?2",params![peer,id,now,TTL])?;
        Ok(())
    }
    fn touch(db: &Connection, peer: &str, now: i64) -> Result<()> {
        db.execute(
            "UPDATE participants SET seen=?2 WHERE id=?1",
            params![peer, now],
        )?;
        Ok(())
    }
    fn reset_studio(db: &Connection) -> Result<()> {
        db.execute(
            "UPDATE studio_version SET identity=lower(hex(randomblob(12)))",
            [],
        )?;
        Ok(())
    }
    fn index_samples(db: &mut Connection) -> Result<()> {
        let upgrade = db.pragma_query_value(None, "user_version", |r| r.get::<_, i64>(0))? < 3;
        let missing = "SELECT id,result FROM executions LEFT JOIN sample_versions USING(id) WHERE revision IS NULL";
        let slots = "SELECT id,offer FROM reservations LEFT JOIN sample_versions USING(id) WHERE revision IS NULL";
        if !upgrade && !db.prepare(missing)?.exists([])? && !db.prepare(slots)?.exists([])? {
            return Ok(());
        }
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut revisions = Vec::new();
        let mut excluded = Vec::new();
        {
            let mut q = tx.prepare(missing)?;
            let mut rows = q.query([])?;
            while let Some(row) = rows.next()? {
                let record = storage::record(row.get_ref(1)?.as_blob()?)?;
                let exp = &record.lease.offer.experiment;
                let key: String = row.get(0)?;
                if record.execution.quality_issue(exp).is_some() {
                    excluded.push(key.clone());
                }
                revisions.push((key, exp.revision()));
            }
            let mut q = tx.prepare(slots)?;
            let mut rows = q.query([])?;
            while let Some(row) = rows.next()? {
                let offer: Offer = serde_json::from_str(row.get_ref(1)?.as_str()?)?;
                revisions.push((row.get(0)?, offer.experiment.revision()));
            }
        }
        for (key, revision) in revisions {
            tx.execute("INSERT INTO sample_versions VALUES(?1,?2)", params![key, revision])?;
        }
        tx.execute(
            "INSERT OR REPLACE INTO attempt_versions
             SELECT participant,experiment,revision FROM reservations JOIN sample_versions USING(id)
             ORDER BY expires", [],
        )?;
        if upgrade {
            let mut q = tx.prepare(
                "SELECT participant,experiment,spec FROM interruptions JOIN experiments ON experiment=id
                 UNION SELECT participant,experiment,spec FROM runtime JOIN experiments ON experiment=id",
            )?;
            let mut rows = q.query([])?;
            while let Some(row) = rows.next()? {
                let exp = storage::experiment(row.get_ref(2)?.as_str()?)?;
                tx.execute(
                    "INSERT OR IGNORE INTO attempt_versions VALUES(?1,?2,?3)",
                    params![row.get_ref(0)?.as_str()?, row.get::<_, i64>(1)?, exp.revision()],
                )?;
            }
        }
        for key in excluded {
            tx.execute("UPDATE executions SET outcome='supplemental' WHERE id=?1 AND outcome IN ('completed','pending')", [&key])?;
            tx.execute("DELETE FROM evidence_previews WHERE id=?1", [&key])?;
        }
        let mut reopen = Vec::new();
        {
            let mut q = tx.prepare("SELECT id,spec FROM experiments WHERE state='completed'")?;
            let mut rows = q.query([])?;
            while let Some(row) = rows.next()? {
                let id = row.get(0)?;
                let exp = storage::experiment(row.get_ref(1)?.as_str()?)?;
                if Self::counts(&tx, id, &exp.revision(), storage::now() as i64)?.0 < exp.sample.machines {
                    reopen.push(id);
                }
            }
        }
        for id in reopen {
            tx.execute("UPDATE experiments SET state='open' WHERE id=?1", [id])?;
        }
        Self::reset_studio(&tx)?;
        if upgrade {
            tx.pragma_update(None, "user_version", 3)?;
        }
        tx.commit()?;
        Ok(())
    }
    fn migrate_results(db: &mut Connection) -> Result<()> {
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let now = storage::now() as i64;
        let mut q = tx.prepare(
            "SELECT e.id,e.experiment,e.gpu,c.architecture,x.spec,x.state,v.revision
             FROM executions e JOIN cohort c USING(id) JOIN sample_versions v USING(id)
             JOIN experiments x ON x.id=e.experiment
             WHERE outcome='pending' ORDER BY submitted,e.rowid",
        )?;
        let mut rows = q.query([])?;
        while let Some(r) = rows.next()? {
            let key: String = r.get(0)?;
            let id: i64 = r.get(1)?;
            let gpu: String = r.get(2)?;
            let arch: Option<String> = r.get(3)?;
            let exp = storage::experiment(&r.get::<_, String>(4)?)?;
            let fits = r.get::<_, String>(5)? == "open"
                && r.get_ref(6)?.as_str()? == exp.revision()
                && Self::fits(&tx, id, &exp, &gpu, arch.as_deref())?;
            let outcome = if fits { "completed" } else { "supplemental" };
            tx.execute(
                "UPDATE executions SET outcome=?2 WHERE id=?1",
                params![key, outcome],
            )?;
            if fits {
                Self::finish_sample(&tx, id, &exp, now)?;
            }
        }
        drop(rows);
        drop(q);
        tx.execute("DROP TABLE IF EXISTS trusted", [])?;
        Self::reset_studio(&tx)?;
        tx.commit()?;
        Ok(())
    }
    fn admission(&self, peer: &str, lease: &str) -> Result<(Option<Response>, bool)> {
        ensure!(model::hex(lease, 32), "invalid reservation");
        let (duplicate, active): (bool, Option<bool>) = self.db.query_row(
            "SELECT EXISTS(SELECT 1 FROM executions WHERE id=?1 AND participant=?2),
                    (SELECT coalesce(json_array_length(offer,'$.experiment.settings.shots'),0)>0
                       FROM reservations JOIN runtime USING(participant,experiment)
                       WHERE id=?1 AND participant=?2 AND expires>?3)",
            params![lease, peer, storage::now() as i64 - RECOVERY],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok(if duplicate {
            (Some(Response::Accepted), false)
        } else if let Some(images) = active {
            (None, images)
        } else {
            (Some(Response::Expired), false)
        })
    }
    fn uploading(&self, peer: &str, lease: &str) -> Result<()> {
        let now = storage::now() as i64;
        let changed = self.db.execute(
            "UPDATE reservations SET expires=?3+?4,
             progress=json_set(json_remove(coalesce(progress,'{}'),'$.shaders','$.frames'),
                 '$.stage','uploading','$.pass',0,'$.total',0,
                 '$.stage_started',CASE WHEN json_extract(progress,'$.stage')='uploading'
                   THEN json_extract(progress,'$.stage_started') ELSE coalesce(json_extract(progress,'$.elapsed'),0) END,
                 '$.elapsed',coalesce(json_extract(progress,'$.elapsed'),0)+max(0,?3+?4-expires))
             WHERE id=?1 AND participant=?2 AND expires>?3",
            params![lease, peer, now, TTL],
        )?;
        if changed != 0 {
            Self::touch(&self.db, peer, now)?;
        }
        Ok(())
    }
    pub fn machines(&self) -> Result<Vec<Machine>> {
        self.roster(false)
    }
    fn roster(&self, history: bool) -> Result<Vec<Machine>> {
        let at = storage::now() as i64;
        let mut q = self.db.prepare("SELECT p.id,p.capabilities,r.experiment,r.progress,coalesce(r.expires-?4,abs(p.seen)),p.seen>?2 FROM participants p
            LEFT JOIN reservations r ON r.id=(SELECT id FROM reservations WHERE participant=p.id AND (expires>?1 OR (?3 AND expires>0 AND p.seen<=?2)) ORDER BY expires DESC LIMIT 1)
            AND (r.expires>?1 OR NOT EXISTS(SELECT 1 FROM executions e WHERE e.participant=p.id AND e.experiment=r.experiment AND e.submitted>=r.expires-?4))
            WHERE p.seen>?2 OR ?3 ORDER BY p.seen>?2 DESC,p.rowid")?;
        let mut rows = q.query(params![at, at.saturating_sub(TTL), history, TTL])?;
        let mut items = Vec::new();
        while let Some(r) = rows.next()? {
            let id: String = r.get(0)?;
            let capabilities = serde_json::from_str(&r.get::<_, String>(1)?)?;
            let online = r.get(5)?;
            let compatible = if online {
                Self::offers(&self.db, &id, &capabilities, at, None, None)?
                    .iter()
                    .map(|o| o.id)
                    .collect()
            } else {
                vec![]
            };
            items.push(Machine {
                seen: r.get(4)?,
                online,
                id,
                capabilities,
                experiment: r.get(2)?,
                progress: r
                    .get::<_, Option<String>>(3)?
                    .map(|p| serde_json::from_str(&p))
                    .transpose()?,
                compatible,
            });
        }
        Ok(items)
    }
    pub fn run_detail(&self, lease: &str) -> Result<serde_json::Value> {
        let (peer, bytes, status): (String, Vec<u8>, String) = self.db.query_row(
            "SELECT participant,result,outcome FROM executions WHERE id=?1",
            [lease],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        let record = storage::record(&bytes)?;
        let mut row = record.study_detail()?;
        row["supplemental"] = (status == "supplemental").into();
        row["participant"] = peer.into();
        Ok(row)
    }
    pub fn version(&self) -> Result<i64> {
        Ok(self
            .db
            .query_row("PRAGMA data_version", [], |row| row.get(0))?)
    }
    pub fn studio(
        &self,
        cursor: &mut Option<(String, i64, i64, i64)>,
    ) -> Result<serde_json::Value> {
        let tx = self.db.unchecked_transaction()?;
        let (identity,rev,latest):(String,i64,i64)=tx.query_row("SELECT identity,revision,(SELECT coalesce(max(rowid),0) FROM executions) FROM studio_version WHERE singleton=1",[],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?)))?;
        let now = storage::now() as i64;
        let previous = cursor.clone().filter(|(key, r, last, at)| {
            *key == identity && *r <= rev && *last <= latest && *at <= now
        });
        let queue = self.queue_since(previous.as_ref().map(|(_, r, _, at)| (*r, *at)), now)?;
        let (results, missing) = self.run_previews(previous.as_ref().map_or(0, |v| v.2))?;
        let machines = self.roster(true)?;
        tx.commit()?;
        if !missing.is_empty() {
            let tx = self.db.unchecked_transaction()?;
            {
                let mut insert =
                    tx.prepare("INSERT OR REPLACE INTO evidence_previews VALUES(?1,?2)")?;
                for row in missing {
                    insert.execute(row)?;
                }
            }
            tx.commit()?;
        }
        *cursor = Some((identity, rev, latest, now));
        Ok(
            serde_json::json!({"queue":queue,"machines":machines,"results":results,"reset":previous.is_none()}),
        )
    }
    fn run_previews(&self, since: i64) -> Result<Previews> {
        let mut previews = Vec::new();
        let mut missing = Vec::new();
        {
            let mut q = self.db.prepare("SELECT e.id,e.experiment,e.participant,e.outcome,e.submitted,p.preview,CASE WHEN p.id IS NULL THEN e.result END FROM executions e LEFT JOIN evidence_previews p ON p.id=e.id AND json_type(p.preview,'$.revision')='text' AND (e.outcome!='failed' OR json_type(p.preview,'$.stopped') IS NOT NULL) WHERE e.rowid>?1 ORDER BY e.rowid DESC")?;
            let mut rows = q.query([since])?;
            while let Some(r) = rows.next()? {
                let id: String = r.get(0)?;
                let mut row: serde_json::Value = if let Some(preview) =
                    r.get::<_, Option<String>>(5)?
                {
                    serde_json::from_str(&preview)?
                } else {
                    let record = storage::record(&r.get::<_, Vec<u8>>(6)?)?;
                    let mode = record.lease.offer.experiment.settings.mode();
                    let metrics = record
                        .execution
                        .metrics(&record.lease.offer.experiment, model::Passes::Study);
                    let outputs = record.execution.measurements.iter().map(|m| {
                        let requested = record.lease.offer.experiment.config(m.variant).resolution;
                        serde_json::json!({"variant":m.variant,"requested":requested,"output":m.settings.output})
                    }).collect::<Vec<_>>();
                    let preview = serde_json::json!({
                        "revision": record.lease.offer.experiment.revision(),
                        "outputs": outputs, "cache": record.lease.offer.experiment.settings.cache,
                        "output_mismatch": record.execution.output_mismatch(&record.lease.offer.experiment),
                        "quality_issue": record.execution.quality_issue(&record.lease.offer.experiment),
                        "gpu": record.hardware.gpu, "cpu": record.hardware.cpu, "driver": record.hardware.driver,
                        "scenario":record.lease.offer.experiment.settings.scenario,"metrics":metrics,
                        "measured_ms": record.execution.measured_ms(),"mode": mode, "failure": record.execution.failure_message(),
                        "stopped": record.execution.stopped
                    });
                    missing.push((id.clone(), preview.to_string()));
                    preview
                };
                if let Some(object) = row.as_object_mut() {
                    object.remove("comparison");
                }
                row["lease"] = id.into();
                row["id"] = r.get::<_, i64>(1)?.into();
                row["participant"] = r.get::<_, String>(2)?.into();
                row["outcome"] = r.get::<_, String>(3)?.into();
                row["at"] = r.get::<_, i64>(4)?.into();
                previews.push(row);
            }
        }
        Ok((previews, missing))
    }
    pub fn export_results(
        &self,
        id: Option<i64>,
        participant: Option<&str>,
        detailed: bool,
        images: Option<&std::path::Path>,
    ) -> Result<()> {
        use std::io::Write;
        let mut output = std::io::BufWriter::new(std::io::stdout().lock());
        output.write_all(b"[")?;
        let mut first = true;
        let mut q = self.db.prepare("SELECT participant,result,outcome FROM executions WHERE (?1 IS NULL OR experiment=?1) AND (?2 IS NULL OR participant=?2) ORDER BY submitted DESC,id DESC")?;
        let mut rows = q.query(params![id, participant])?;
        while let Some(r) = rows.next()? {
            let record = storage::record(&r.get::<_, Vec<u8>>(1)?)?;
            let mut row = record.view(model::Passes::All);
            if let Some(dir) = images {
                ensure!(model::hex(&record.lease.id, 32), "invalid result id");
                row["images"] =
                    serde_json::to_value(record.execution.images(dir, &record.lease.id)?)?;
            }
            row["participant"] = serde_json::to_value(r.get::<_, String>(0)?)?;
            row["supplemental"] = (r.get::<_, String>(2)? == "supplemental").into();
            if detailed {
                if let Some(log) = &record.execution.build_log {
                    row["build_log"] = serde_json::to_value(log)?;
                }
                row["inputs"] = self.inputs(record.lease.offer.id)?.into();
                row["columns"] = crate::evidence::columns();
                row["instruments"] = record
                    .execution
                    .samples(&record.lease.offer.experiment.settings);
                row["observations"] = serde_json::to_value(record.execution.observations())?;
                row["timeline"] = serde_json::to_value(&record.execution.traces)?;
                row["measurements"] = serde_json::to_value(&record.execution.measurements)?;
            }
            if !first {
                output.write_all(b",\n")?;
            }
            first = false;
            serde_json::to_writer(&mut output, &row)?;
        }
        output.write_all(b"]\n")?;
        output.flush()?;
        Ok(())
    }
    fn request(&mut self, peer: &str, protocol: u16, req: Request) -> Result<Response> {
        let now = storage::now() as i64;
        let db = &self.db;
        match req {
            Request::Browse { offset } => Self::catalog(db, offset, now, protocol),
            Request::List(mut c) => {
                c.protocol = protocol;
                c.validate()?;
                db.execute(
                    "UPDATE participants SET capabilities=?2,seen=?3 WHERE id=?1",
                    params![peer, serde_json::to_string(&c)?, now],
                )?;
                Ok(Response::Available(
                    Self::offers(db, peer, &c, now, None, None)?
                        .into_iter()
                        .take(64)
                        .collect(),
                ))
            }
            Request::Offline => {
                db.execute(
                    "UPDATE participants SET seen=-?2 WHERE id=?1",
                    params![peer, now],
                )?;
                Ok(Response::Accepted)
            }
            Request::Reserve {
                id,
                mut capabilities,
            } => {
                capabilities.protocol = protocol;
                let tx = self
                    .db
                    .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
                capabilities.validate()?;
                let active: Option<(String, String)> = tx
                    .query_row(
                        "SELECT id,offer FROM reservations WHERE participant=?1 AND expires>?2",
                        params![peer, now],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()?;
                if let Some((key, body)) = active {
                    let offer: Offer = serde_json::from_str(&body)?;
                    return Ok(
                        if offer.id == id
                            && offer.experiment.current()
                            && offer.experiment.min_protocol <= protocol
                        {
                            Response::Reserved(Box::new(Lease { id: key, offer }))
                        } else {
                            Response::Unavailable
                        },
                    );
                }
                let Some(offer) = Self::offers(&tx, peer, &capabilities, now, Some(id), None)?
                    .into_iter()
                    .find(|e| e.id == id)
                else {
                    return Ok(Response::Unavailable);
                };
                let full: bool = tx.query_row(
                    "SELECT NOT EXISTS(SELECT 1 FROM participants WHERE id=?1)
                     AND (SELECT count(*) FROM participants WHERE abs(seen)>?2)>=1024",
                    params![peer, now - 86400],
                    |r| r.get(0),
                )?;
                if full {
                    return Ok(Response::Unavailable);
                }
                Self::seen(&tx, peer, &capabilities, now)?;
                Self::retire(&tx, now, Some((peer, id)))?;
                let revision = offer.experiment.revision();
                let changed = tx.execute(
                    "INSERT INTO attempt_versions VALUES(?1,?2,?3) ON CONFLICT(participant,experiment)
                     DO UPDATE SET revision=excluded.revision WHERE revision<>excluded.revision",
                    params![peer, id, revision],
                )?;
                if changed != 0 {
                    tx.execute("DELETE FROM interruptions WHERE participant=?1 AND experiment=?2", params![peer,id])?;
                }
                tx.execute(
                    "INSERT INTO runtime VALUES(?1,?2,?3,0) ON CONFLICT(participant,experiment)
                     DO UPDATE SET updated=excluded.updated,elapsed=CASE WHEN ?4 THEN 0 ELSE elapsed END",
                    params![peer, id, now, changed != 0],
                )?;
                let key: String =
                    tx.query_row("SELECT lower(hex(randomblob(16)))", [], |r| r.get(0))?;
                tx.execute(
                    "INSERT INTO reservations VALUES(?1,?2,?3,?4,?5,?6,?7,NULL)",
                    params![
                        key,
                        id,
                        peer,
                        capabilities.gpu_key(),
                        now + TTL,
                        serde_json::to_string(&offer)?,
                        serde_json::to_string(&capabilities)?
                    ],
                )?;
                tx.execute(
                    "INSERT INTO sample_versions VALUES(?1,?2)",
                    params![key, revision],
                )?;
                tx.commit()?;
                Ok(Response::Reserved(Box::new(Lease { id: key, offer })))
            }
            Request::Fetch {
                lease,
                experiment,
                payload,
            } => {
                ensure!(model::hex(&payload, 64), "invalid delta ID");
                let size = match lease {
                    Some(id) => Self::reservation(db, peer, &id)?
                        .filter(|(o, _, expires)| {
                            o.id == experiment
                                && o.experiment.min_protocol <= protocol
                                && *expires > now
                        })
                        .and_then(|(o, _, _)| {
                            if o.experiment.save.as_ref() == Some(&payload) {
                                Some(crate::save::BYTES)
                            } else {
                                o.deltas
                                    .iter()
                                    .find(|d| d.payload == payload)
                                    .map(|d| d.bytes)
                            }
                        }),
                    None => {
                        let spec: Option<String> = db
                            .query_row(
                                "SELECT spec FROM experiments WHERE id=?1 AND state='open' AND json_extract(spec,'$.min_protocol')<=?2",
                                params![experiment, protocol],
                                |r| r.get(0),
                            )
                            .optional()?;
                        let Some(spec) = spec else {
                            return Ok(Response::Unavailable);
                        };
                        let exp = storage::experiment(&spec)?;
                        if !exp.current() || exp.min_protocol > protocol {
                            return Ok(Response::Unavailable);
                        }
                        exp.plan
                            .builds()
                            .into_iter()
                            .flat_map(|b| &b.deltas)
                            .find(|d| d.payload == payload)
                            .map(|d| d.bytes)
                    }
                };
                let Some(size) = size else {
                    return Ok(Response::Unavailable);
                };
                let blob = self.blobs.join(payload);
                ensure!(
                    blob.metadata()?.len() == size as u64,
                    "invalid stored payload"
                );
                Ok(Response::Delta(std::fs::read(blob)?))
            }
            Request::Progress { lease, progress } => {
                let tx = self
                    .db
                    .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
                let Some((offer, mut caps, expires)) = Self::reservation(&tx, peer, &lease)? else {
                    return Ok(Response::Expired);
                };
                if offer.experiment.min_protocol > protocol || expires <= now - RECOVERY {
                    return Ok(Response::Expired);
                }
                let window = progress.stage_started.unwrap_or(0)..=progress.elapsed;
                ensure!(
                    progress.pass <= progress.total
                        && progress.total <= offer.experiment.plan.order.len()
                        && progress.elapsed <= 345600
                        && progress.stage_started.is_none_or(|t| t <= progress.elapsed)
                        && progress.frames.is_none_or(|f| {
                            progress.stage == model::Stage::Benchmarking
                                && f.done <= 100_000_000
                                && window.contains(&f.advanced)
                                && f.pace.is_none_or(|pace| {
                                    (1..=offer.experiment.settings.timeout).contains(&pace.expected)
                                        && pace.route.is_none_or(|r| {
                                            r.permille <= 1000 && window.contains(&r.advanced)
                                        })
                                })
                        })
                        && progress.shaders.is_none_or(|s| progress.stage
                            == model::Stage::PreparingShaders
                            && s.done <= s.total
                            && (1..=100_000_000).contains(&s.total)
                            && s.counts.is_none_or(|c| {
                                [c.compiled, c.cached, c.failed]
                                    .into_iter()
                                    .all(|n| n <= 100_000_000)
                            })
                            && window.contains(&s.advanced)),
                    "invalid progress"
                );
                if expires <= now {
                    caps.until = None;
                    let busy:bool=tx.query_row("SELECT EXISTS(SELECT 1 FROM reservations WHERE participant=?1 AND expires>?2)",params![peer,now],|r|r.get(0))?;
                    if busy {
                        return Ok(Response::Expired);
                    }
                    if !Self::offers(&tx, peer, &caps, now, Some(offer.id), Some(&lease))?
                        .iter().any(|o| o.experiment.revision() == offer.experiment.revision())
                    {
                        return Ok(Response::Expired);
                    }
                }
                Self::account(&tx, peer, offer.id, now)?;
                let within_budget:bool=tx.query_row("SELECT elapsed<=345600 FROM runtime WHERE participant=?1 AND experiment=?2",params![peer,offer.id],|r|r.get(0)).optional()?.unwrap_or(false);
                if !within_budget {
                    tx.execute(
                        "UPDATE reservations SET expires=?2 WHERE id=?1",
                        params![lease, now],
                    )?;
                    Self::retire(&tx, now, Some((peer, offer.id)))?;
                    tx.commit()?;
                    return Ok(Response::Expired);
                }
                tx.execute(
                    "UPDATE reservations SET expires=?2,progress=?3 WHERE id=?1",
                    params![lease, now + TTL, serde_json::to_string(&progress)?],
                )?;
                Self::touch(&tx, peer, now)?;
                tx.commit()?;
                Ok(Response::Accepted)
            }
            Request::Release { lease } => {
                let tx = db.unchecked_transaction()?;
                let id:Option<i64>=tx.query_row("DELETE FROM reservations WHERE id=?1 AND participant=?2 RETURNING experiment",params![lease,peer],|r|r.get(0)).optional()?;
                if let Some(id) = id {
                    Self::account(&tx, peer, id, now)?;
                }
                tx.commit()?;
                Ok(Response::Accepted)
            }
            Request::Submit { .. } => anyhow::bail!("missing upload body"),
        }
    }
    fn submit(
        &mut self,
        peer: &str,
        protocol: u16,
        lease: &str,
        execution: Execution,
        now: i64,
    ) -> Result<Response> {
        let tx = self
            .db
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let duplicate: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM executions WHERE id=?1 AND participant=?2)",
            params![lease, peer],
            |r| r.get(0),
        )?;
        if duplicate {
            return Ok(Response::Accepted);
        }
        let Some((offer, caps, expires)) = Self::reservation(&tx, peer, lease)? else {
            return Ok(Response::Expired);
        };
        if protocol < offer.experiment.min_protocol
            || expires <= now - RECOVERY
            || execution.outcome == Outcome::Cancelled
        {
            return Ok(Response::Expired);
        }
        execution.validate(&offer.experiment)?;
        if let Some(log) = &execution.build_log {
            ensure!(
                protocol >= model::BUILD_DETAILS && log.shared() == *log,
                "invalid build details"
            );
        }
        if execution.outcome == Outcome::Completed {
            Self::account(&tx, peer, offer.id, now)?;
            let elapsed: i64 = tx.query_row(
                "SELECT elapsed FROM runtime WHERE participant=?1 AND experiment=?2",
                params![peer, offer.id],
                |r| r.get(0),
            )?;
            let measured = execution.measured_ms();
            let prepared = execution.preparations.iter().map(|p| p.millis).sum::<u64>();
            if elapsed
                < minimum_seconds(&offer.experiment).max(((measured + prepared) / 1000) as i64)
            {
                return Ok(Response::Expired);
            }
        }
        let id = offer.id;
        let gpu = caps.gpu_key();
        let architecture = serde_json::to_value(caps.hardware.architecture)?;
        let current = Self::spec(&tx, id)?;
        let outcome = match execution.outcome {
            Outcome::Completed
                if current.revision() != offer.experiment.revision()
                    || execution.issue(&offer.experiment).is_some()
                    || !Self::fits(&tx, id, &current, &gpu, architecture.as_str())? =>
            {
                "supplemental"
            }
            Outcome::Completed => "completed",
            Outcome::Failed => "failed",
            Outcome::Cancelled => unreachable!(),
        };
        let record = Record {
            lease: Lease {
                id: lease.to_owned(),
                offer,
            },
            hardware: caps.hardware,
            execution,
            at: now as u64,
        };
        tx.execute(
            "INSERT INTO executions VALUES(?1,?2,?3,?4,?5,?6,?7)",
            params![
                lease,
                id,
                peer,
                gpu,
                outcome,
                now,
                zstd::bulk::compress(&serde_json::to_vec(&record)?, 3)?
            ],
        )?;
        if outcome == "failed" {
            let kind = if record.execution.transient_download() {
                "Download".into()
            } else if record.execution.gpu_failed() {
                "Gpu".into()
            } else {
                record
                    .execution
                    .failure
                    .map(|f| format!("{f:?}"))
                    .unwrap_or_else(|| "Unknown".into())
            };
            tx.execute(
                "INSERT INTO execution_failures VALUES(?1,?2)",
                params![lease, kind],
            )?;
        }
        tx.execute(
            "INSERT INTO cohort VALUES(?1,?2)",
            params![lease, architecture.as_str()],
        )?;
        tx.execute(
            "DELETE FROM reservations WHERE participant=?1 AND experiment=?2",
            params![peer, id],
        )?;
        tx.execute(
            "DELETE FROM runtime WHERE participant=?1 AND experiment=?2",
            params![peer, id],
        )?;
        if outcome == "completed" {
            Self::finish_sample(&tx, id, &current, now)?;
        }
        tx.commit()?;
        Ok(Response::Accepted)
    }
    fn finish_sample(db: &Connection, id: i64, exp: &Experiment, now: i64) -> Result<()> {
        let done = Self::counts(db, id, &exp.revision(), now)?.0;
        if done >= exp.sample.machines {
            db.execute(
                "UPDATE experiments SET state='completed' WHERE id=?1 AND state='open'",
                [id],
            )?;
        }
        Ok(())
    }
}

fn minimum_seconds(exp: &Experiment) -> i64 {
    use model::Scenario::*;
    let per = match exp.settings.scenario {
        RushHour => i64::from(pengvin_core::measurement::rush_hour::RUN_SECONDS),
        Downtown => 320,
        ShaderReplay if exp.settings.timed() => 320,
        Spin => 60,
        Stability => 1200,
        Streaming => 289,
        Aiming => 90,
        Citysweep => 60,
        Tour => (model::wait_ms(&exp.settings.points) / 1000) as i64,
        Visual => ((model::wait_ms(&exp.settings.shots) / 1000) as i64).max(10),
        Startup => 10,
        Device | Compilation | ShaderReplay => 0,
    };
    per * exp.plan.order.len() as i64 * exp.settings.traces_per_pass() as i64
}

#[derive(Clone)]
struct Server {
    host: Arc<Mutex<Host>>,
    sessions: Arc<tokio::sync::Semaphore>,
    uploads: Arc<tokio::sync::Semaphore>,
}
impl Server {
    async fn access<T: Send + 'static>(
        &self,
        op: impl FnOnce(&mut Host) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let host = self.host.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = host
                .lock()
                .map_err(|error| anyhow::anyhow!("database unavailable: {error}"))?;
            op(&mut guard)
        })
        .await?
    }
    async fn handle(
        &self,
        connection: iroh::endpoint::Connection,
        admission: tokio::sync::OwnedSemaphorePermit,
    ) -> Result<()> {
        use tokio::time::timeout;
        let protocol = wire::negotiated(connection.alpn())?;
        let peer = connection.remote_id().to_string();
        let _session = self.sessions.try_acquire()?;
        drop(admission);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let (mut send, mut recv) = tokio::time::timeout_at(deadline, connection.accept_bi())
            .await.context("No request stream opened within 5 s")?
            .context("Opening the request stream")?;
        let msg = tokio::time::timeout_at(deadline, wire::header(&mut recv))
            .await.context("Request header incomplete 5 s after connecting")?
            .context("Reading the request header")?;
        let action = match &msg {
            Request::Submit { .. } => "upload",
            Request::Fetch { .. } => "download",
            Request::Reserve { .. } => "reservation",
            Request::Progress { .. } => "progress",
            Request::Release { .. } => "release",
            Request::List(_) | Request::Browse { .. } => "listing",
            Request::Offline => "disconnect",
        };
        let result = if let Request::Submit { lease } = msg {
            let (owner, id) = (peer.clone(), lease.clone());
            let (reply, images) = self.access(move |h| h.admission(&owner, &id)).await?;
            if let Some(reply) = reply {
                send.write_all(&[0]).await?;
                Ok(reply)
            } else {
                let Ok(_upload) = self.uploads.try_acquire_many(if images { 3 } else { 1 }) else {
                    send.write_all(&[0]).await?;
                    return timeout(
                        wire::TIMEOUT,
                        wire::response(&mut send, &Response::Unavailable),
                    )
                    .await?;
                };
                send.write_all(&[1]).await?;
                let execution = timeout(
                    wire::upload_budget(images),
                    wire::evidence(&mut recv, images, || {
                        let (owner, id) = (peer.clone(), lease.clone());
                        self.access(move |h| h.uploading(&owner, &id))
                    }),
                )
                .await
                .context("result upload deadline")??;
                self.access(move |h| {
                    h.submit(&peer, protocol, &lease, execution, storage::now() as i64)
                })
                .await
            }
        } else {
            self.access(move |h| h.request(&peer, protocol, msg)).await
        };
        let reply = result.unwrap_or_else(|error| {
            eprintln!("Experiment {action} failed: {error:#}");
            Response::Unavailable
        });
        let budget = if matches!(reply, Response::Delta(_)) { wire::DOWNLOAD_BUDGET } else { wire::TIMEOUT };
        timeout(budget, wire::response(&mut send, &reply))
            .await
            .with_context(|| match &reply {
                Response::Delta(bytes) => format!(
                    "Download of {} bytes not acknowledged within {} s", bytes.len(), budget.as_secs()
                ),
                _ => format!("No acknowledgement for {action} within {} s", budget.as_secs()),
            })?
            .with_context(|| format!("Sending the {action} response"))
    }
}

pub async fn serve(
    path: PathBuf,
    key: iroh::SecretKey,
    receiver: Option<iroh::EndpointId>,
    port: u16,
) -> Result<()> {
    let host = Arc::new(Mutex::new(Host::open(&path)?));
    let _lock = storage::lock(&path.join("host.lock"))?.context("another host is running")?;
    let mut protocols = wire::protocols();
    if receiver.is_some() {
        protocols.push(diagnostics::DIRECTORY.to_vec());
    }
    let endpoint = Endpoint::builder(presets::N0)
        .secret_key(key)
        .alpns(protocols)
        .clear_ip_transports()
        .bind_addr((std::net::Ipv4Addr::UNSPECIFIED, port))?
        .bind_addr_with_opts((std::net::Ipv6Addr::UNSPECIFIED, port), iroh::endpoint::BindOpts::default().set_is_required(false))?
        .bind()
        .await?;
    let _ = tokio::time::timeout(wire::TIMEOUT, endpoint.online()).await;
    std::fs::write(path.join("host-id"), endpoint.id().to_string())?;
    println!("{}", endpoint.id());
    let slots = |n| Arc::new(tokio::sync::Semaphore::new(n));
    let server = Server {
        host,
        sessions: slots(64),
        uploads: slots(4),
    };
    let handshakes = slots(64);
    let mut purge = tokio::time::interval(Duration::from_secs(900));
    purge.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            _=tokio::signal::ctrl_c()=>break,
            _=purge.tick()=> { if let Err(error)=server.access(Host::purge).await {eprintln!("could not expire inactive participants: {error}");} },
            incoming=endpoint.accept()=>{
                let Some(incoming)=incoming else {break};
                let Ok(slot)=handshakes.clone().try_acquire_owned() else {continue};
                let server=server.clone();
                tokio::spawn(async move {
                    let Ok(Ok(connection))=tokio::time::timeout(Duration::from_secs(4),async{incoming.await}).await else {return};
                    if connection.alpn() == diagnostics::DIRECTORY && let Some(id) = receiver {
                        let _ = tokio::time::timeout(Duration::from_secs(4), diagnostics::announce(&connection, id)).await;
                        return;
                    }
                    if let Err(error) = server.handle(connection,slot).await {
                        eprintln!("Experiment connection ended: {error:#}");
                    }
                });
            }
        }
    }
    endpoint.close().await;
    Ok(())
}
