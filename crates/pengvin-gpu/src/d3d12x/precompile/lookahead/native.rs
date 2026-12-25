use super::*;
use crate::d3d12x::object_store::catalog::Catalog;

type Key = [u8; 32];

struct Dependent {
    variant: Key,
    inputs: smallvec::SmallVec<[Key; 3]>,
    waiting: smallvec::SmallVec<[Arc<AtomicBool>; 3]>,
    checked: Option<u64>,
}

#[derive(Default)]
pub(super) struct Native {
    pub(super) flights: Arc<warm::Flights>,
    deferred: Mutex<Vec<Dependent>>,
    pub(super) built: AtomicUsize,
    pub(super) shared: AtomicUsize,
    pub(super) joined: AtomicUsize,
}

impl Native {
    pub(super) fn defer(&self, variant: Key, scan: &mut warm::Inspection) {
        self.joined.fetch_add(scan.waiting.len(), Ordering::Relaxed);
        let path = Dependent {
            variant,
            inputs: std::mem::take(&mut scan.inputs),
            waiting: std::mem::take(&mut scan.waiting),
            checked: None,
        };
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(path);
    }

    pub(super) fn flush(&self, vk: &backend::VkBackend, catalog: &Catalog) -> usize {
        let mut pending = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() {
            return 0;
        }
        let saves = vk.object_store.stats().saves;
        let mut paths: Vec<_> = pending
            .extract_if(.., |path| {
                path.checked != Some(saves)
                    && path.waiting.iter().all(|done| done.load(Ordering::Acquire))
            })
            .collect();
        drop(pending);
        let total = paths.len();
        paths.retain_mut(|path| {
            if path.inputs.iter().all(|input| vk.object_is_stored(input)) {
                catalog.job(&path.variant, &path.inputs, 0, Outcome::Ready);
                return false;
            }
            path.checked = Some(saves);
            true
        });
        let ready = total - paths.len();
        if !paths.is_empty() {
            self.deferred
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(paths);
        }
        ready
    }

    pub(super) fn build(
        &self,
        vk: &backend::VkBackend,
        catalog: &Catalog,
        key: Key,
        mut scan: warm::Inspection,
    ) -> Option<Built> {
        let mut unique = smallvec::SmallVec::<[_; 3]>::new();
        for stage in std::mem::take(&mut scan.work) {
            match self.flights.start(stage.content) {
                Ok(owner) => unique.push((stage, owner)),
                Err(ready) => scan.waiting.push(ready),
            }
        }
        if unique.is_empty() {
            self.defer(key, &mut scan);
            return None;
        }
        if !catalog.pending(&key) {
            return None;
        }
        let start = Instant::now();
        let mut outcome = Outcome::Ready;
        let mut built = Built::Cached;
        for (stage, owner) in unique {
            let (result, refusal) = pipeline::precompile_object(vk, stage);
            if result == Built::Failed {
                if outcome == Outcome::Ready {
                    outcome = Outcome::of(result, refusal.as_ref());
                }
                continue;
            }
            if result == Built::Compiled {
                built = Built::Compiled;
                self.built.fetch_add(1, Ordering::Relaxed);
            }
            owner.publish();
        }
        let cost = start.elapsed().as_micros() as u64;
        if outcome != Outcome::Ready {
            catalog.job(&key, &scan.inputs, cost, outcome);
            return Some(Built::Failed);
        }
        if scan.waiting.is_empty() && scan.inputs.iter().all(|input| vk.object_is_stored(input)) {
            catalog.job(&key, &scan.inputs, cost, Outcome::Ready);
        } else {
            catalog.job(&key, &[], cost, Outcome::Retry);
            if !scan.waiting.is_empty() {
                self.defer(key, &mut scan);
            }
        }
        Some(built)
    }
}
