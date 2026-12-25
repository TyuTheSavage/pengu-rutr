use super::*;
use super::first_use::Request;

#[derive(Default)]
struct Observation {
    key: [u8; 32],
    past: History,
    runs: u64,
    recent: bool,
    compute: bool,
}

pub(super) struct Branch {
    pub id: Request,
    pub anchors: Vec<Request>,
}

#[derive(Default)]
pub(super) struct Memory(HashMap<Request, Observation>);

impl Memory {
    pub fn read(history: &HashMap<[u8; 32], History>, runs: &[Vec<first_use::Visit>]) -> Self {
        let (mut uses, _, _) = first_use::uses();
        first_use::to_host(&mut uses);
        let mut memory = Self::default();
        for u in uses {
            let Some(&past) = history.get(&u.key) else { continue };
            let Some(id) = u.request() else { continue };
            let entry = memory.0.entry(id).or_default();
            if past.used >= entry.past.used {
                entry.key = u.key;
            }
            entry.compute = u.kind != first_use::GRAPHICS;
            entry.past.merge(past);
            entry.runs = entry.runs.saturating_add(past.runs);
        }
        for visit in runs.iter().flatten() {
            if let Some(entry) = memory.0.get_mut(&visit.id) {
                entry.recent = true;
            }
        }
        memory
    }

    pub fn key(&self, id: &Request) -> [u8; 32] {
        self.0.get(id).map_or([0; 32], |entry| entry.key)
    }

    pub fn branches(self, path: &HashSet<Request>, bundle: &HashMap<Request, usize>) -> Vec<Branch> {
        let mut options = Vec::new();
        for (id, entry) in self.0 {
            let h = entry.past;
            let expensive = h.waits >= 1_000_000;
            let corroborated = bundle.contains_key(&id) && (entry.runs >= 2 || expensive);
            if path.contains(&id) || !(entry.recent || corroborated) || h.waits < 250_000 {
                continue;
            }
            let ahead = if h.phase >= 3 { WAVE } else { LEAD };
            if h.position > path.len().max(FIRST_PASS).saturating_add(ahead) {
                continue;
            }
            options.push((Reverse((expensive && entry.compute, expensive && entry.recent, h.waits, h.used)), id));
        }
        options.sort_unstable();
        let mut landmarks: Vec<_> = path.iter().filter_map(|id| Some((*bundle.get(id)?, *id))).collect();
        landmarks.sort_unstable();
        options.into_iter().take(WAVE).map(|(_, id)| {
            let mut anchors = Vec::new();
            if let Some(&at) = bundle.get(&id) {
                let next = landmarks.partition_point(|&(pos, _)| pos < at);
                let near = &landmarks[next.saturating_sub(2)..(next + 2).min(landmarks.len())];
                for &(pos, anchor) in near {
                    if pos.abs_diff(at) <= WAVE {
                        anchors.push(anchor);
                    }
                }
            }
            Branch { id, anchors }
        }).collect()
    }
}
