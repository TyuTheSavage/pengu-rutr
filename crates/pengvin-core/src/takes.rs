use std::sync::Mutex;

#[derive(Clone, Copy)]
pub struct Take {
    pub name: &'static str,
    pub start: fn(u32) -> Result<(), String>,
    pub busy: fn() -> bool,
}

static TAKES: Mutex<Vec<Take>> = Mutex::new(Vec::new());

fn known() -> std::sync::MutexGuard<'static, Vec<Take>> {
    TAKES.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn offer(take: Take) {
    let mut takes = known();
    takes.retain(|old| old.name != take.name);
    takes.push(take);
}

fn named(name: &str) -> Option<Take> {
    known().iter().copied().find(|take| take.name == name)
}

pub fn start(name: &str, amount: u32) -> Result<(), String> {
    let take = named(name).ok_or_else(|| {
        let offered: Vec<&str> = known().iter().map(|take| take.name).collect();
        format!("nothing here takes `{name}`; there is {}", offered.join(", "))
    })?;
    (take.start)(amount)
}

pub fn busy(name: &str) -> bool {
    named(name).is_some_and(|take| (take.busy)())
}
