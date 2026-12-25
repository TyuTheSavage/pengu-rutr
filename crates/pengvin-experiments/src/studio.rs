use crate::{host::Host, storage, studio_authorized};
use anyhow::Result;
use serde_json::Value;
use std::{sync::mpsc, time::Duration};

pub enum Action {
    Refresh,
    Detail(String),
    Close(i64),
    Priority(i64, i64),
    Move(i64, i64),
}

pub enum Change {
    Dashboard(Value),
    Detail(String, Value),
    Error(String),
}

pub struct Subscription(mpsc::Sender<Action>);
impl Subscription {
    pub fn send(&self, action: Action) -> bool {
        self.0.send(action).is_ok()
    }
    pub fn open(notify: impl Fn(Change) + Send + 'static) -> Result<Option<Self>> {
        let path = storage::root().join("host");
        if !path.join("host-id").is_file() {
            return Ok(None);
        }
        studio_authorized(&path)?;
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("experiments-studio".into())
            .spawn(move || {
                let mut host = match Host::open(&path) {
                    Ok(host) => host,
                    Err(error) => {
                        notify(Change::Error(error.to_string()));
                        return;
                    }
                };
                let mut cursor = None;
                let mut revision = None;
                let mut deadline = std::time::Instant::now();
                loop {
                    let action = match rx.recv_timeout(Duration::from_secs(1)) {
                        Ok(action) => Some(action),
                        Err(mpsc::RecvTimeoutError::Timeout) => None,
                        Err(_) => break,
                    };
                    let result = (|| -> Result<()> {
                        let version = host.version()?;
                        match action {
                            None if revision == Some(version)
                                && std::time::Instant::now() < deadline =>
                            {
                                return Ok(());
                            }
                            Some(Action::Detail(key)) => {
                                let row = host.run_detail(&key)?;
                                notify(Change::Detail(key, row));
                                return Ok(());
                            }
                            Some(Action::Close(id)) => host.close(id)?,
                            Some(Action::Priority(id, level)) => host.priority(id, level)?,
                            Some(Action::Move(id, before)) => host.move_before(id, before)?,
                            _ => (),
                        }
                        let data = host.studio(&mut cursor)?;
                        revision = Some(version);
                        deadline = std::time::Instant::now() + Duration::from_secs(15);
                        notify(Change::Dashboard(data));
                        Ok(())
                    })();
                    if let Err(error) = result {
                        notify(Change::Error(error.to_string()));
                    }
                }
            })?;
        Ok(Some(Self(tx)))
    }
}
