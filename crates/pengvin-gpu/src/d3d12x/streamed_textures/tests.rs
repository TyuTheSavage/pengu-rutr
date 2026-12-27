use super::*;
use std::sync::mpsc;
use std::time::Duration;

#[derive(Debug, PartialEq, Eq)]
struct Tex(u64);

type Model = Streamed<Tex, u64>;

fn tex(n: u64) -> Option<Arc<Tex>> {
    Some(Arc::new(Tex(n)))
}

fn range(kind: Kind, first: u32, size: u64, n: u64) -> Range {
    Range {
        kind,
        texinfo: 0x1000 + n as usize * 0x40,
        class: 0,
        desc: [0; 14],
        first,
        size,
        levels: 4,
        slices: 1,
        shifted: false,
    }
}

fn write(into: &Destination) {
    if let Destination::Buffer(h) = into {
        // SAFETY: the hold's bytes, which this request alone writes.
        unsafe { std::ptr::write_bytes(h.at(), 0x5A, h.len()) };
    }
}

fn land(m: &Model, into: Destination, ok: bool) {
    write(&into);
    if let Some(l) = m.landed(into, ok) {
        assert!(l.bytes().iter().all(|&b| b == 0x5A));
        let (from, to) = l.new;
        let name = l.texture.0;
        m.detiled(l, (from..to).map(|level| (level, 0)), Some(name));
    }
}

fn names(ops: &[Op<Tex, u64>]) -> Vec<String> {
    ops.iter()
        .map(|op| match op {
            Op::Upload { into, upload } => format!("U{}:{upload}", into.0),
            Op::Copy { from, into, range } => {
                let pieces: Vec<_> = range.levels.clone()
                    .flat_map(|level| (0..range.slices).map(move |slice| (level, slice)))
                    .collect();
                format!("C{}>{}{pieces:?}", from.0, into.0)
            }
            Op::Shows { first, texture, .. } => format!("S{}@{first}", texture.0),
        })
        .collect()
}

#[test]
fn a_read_completes_its_change_when_its_bytes_land() {
    let m = Model::default();
    let h = m.hand_out(&range(Kind::Whole, 0, 3 << 12, 2), tex(1));
    let at = m.read_into(h, 0, 3 << 12) as usize;
    m.issued(h);
    assert!(m.reads_pending(h));
    let pieces: Vec<Destination> = (0..3)
        .map(|i| m.destination(at + (i << 12), 1 << 12))
        .collect();
    assert!(pieces.iter().all(|d| matches!(d, Destination::Buffer(_))));
    let mut pieces = pieces.into_iter();
    for d in pieces.by_ref().take(2) {
        land(&m, d, true);
        assert!(m.reads_pending(h), "a byte still to land");
    }
    land(&m, pieces.next().expect("the third piece"), true);
    assert!(!m.reads_pending(h));
    assert_eq!(m.buffered(), 0);
    assert_eq!(names(&m.take()), ["U1:1", "S1@0"]);
    assert_eq!(m.shown(h), Some((0, Arc::new(Tex(1)))));
    m.release(h);
    assert_eq!(m.premises(), [0; 7]);
}

#[test]
fn changes_complete_in_the_order_opened_and_keep_their_levels_by_a_card_copy() {
    let m = Model::default();
    let h = m.hand_out(&range(Kind::InPlace, 2, 1 << 16, 6), tex(1));
    let first = m.read_into(h, 0x4000, 0x1000) as usize;
    m.issued(h);
    m.set_levels(h, 1, tex(2));
    let grown = m.read_into(h, 0, 0x4000) as usize;
    m.issued(h);
    land(&m, m.destination(grown, 0x4000), true);
    assert!(m.reads_pending(h));
    assert_eq!(m.shown(h), None);
    land(&m, m.destination(first, 0x1000), true);
    assert!(!m.reads_pending(h));
    assert_eq!(
        names(&m.take()),
        ["U2:2", "U1:1", "S1@2", "C1>2[(2, 0), (3, 0)]", "S2@1"]
    );
    assert_eq!(m.shown(h), Some((1, Arc::new(Tex(2)))));
    m.set_levels(h, 3, tex(3));
    m.issued(h);
    assert_eq!(names(&m.take()), ["C2>3[(3, 0)]", "S3@3"]);
    m.set_levels(h, 3, tex(4));
    m.issued(h);
    assert!(m.take().is_empty());
    assert_eq!(m.shown(h), Some((3, Arc::new(Tex(3)))));
    assert_eq!(m.premises(), [0; 7]);
}

fn within<R: Send + 'static>(limit: Duration, f: impl FnOnce() -> R + Send + 'static) -> R {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(limit)
        .expect("finished in time (no deadlock)")
}

#[test]
fn eight_storage_workers_land_every_read_and_leave_consistent_state() {
    within(Duration::from_secs(30), || {
        let m = Model::default();
        let (done, finished) = mpsc::channel::<()>();
        let mut expected = Vec::new();
        std::thread::scope(|scope| {
            let workers: [_; 8] = std::array::from_fn(|_| {
                let (tx, rx) = mpsc::sync_channel(8);
                let (m, done) = (&m, done.clone());
                scope.spawn(move || {
                    for dst in rx {
                        land(m, dst, true);
                        done.send(()).unwrap();
                    }
                });
                tx
            });
            drop(done);
            for batch in 0..6 {
                let mut handles = Vec::new();
                let mut outstanding = 0;
                for n in batch * 16..(batch + 1) * 16 {
                    let grow = n % 3 == 1;
                    let (kind, first) = if grow { (Kind::InPlace, 2) } else { (Kind::Whole, 0) };
                    let h = m.hand_out(&range(kind, first, 65536, n), tex(2 * n));
                    for pass in 0..=u64::from(grow) {
                        let name = 2 * n + pass;
                        if pass != 0 {
                            m.set_levels(h, 1, tex(name));
                        }
                        let at = m.read_into(h, 32768 * pass, 32768) as usize;
                        for (i, worker) in workers.iter().enumerate() {
                            worker.send(m.destination(at + 4096 * i, 4096)).unwrap();
                            outstanding += 1;
                        }
                        m.issued(h);
                        expected.push((h, first - pass as u32, name));
                    }
                    handles.push((h, if grow { (1, 2 * n + 1) } else { (0, 2 * n) }));
                }
                for _ in 0..outstanding {
                    finished.recv().unwrap();
                }
                for (h, (first, name)) in handles {
                    assert!(!m.reads_pending(h));
                    assert_eq!(m.shown(h), Some((first, tex(name).unwrap())));
                    m.release(h).unwrap();
                }
            }
        });
        let mut shows = Vec::new();
        let mut uploaded = BTreeSet::new();
        for op in m.take() {
            match op {
                Op::Upload { into, upload } => {
                    assert_eq!(into.0, upload);
                    assert!(uploaded.insert(upload));
                }
                Op::Shows { handle, first, texture, queued: _ } => {
                    assert!(uploaded.remove(&texture.0));
                    shows.push((handle, first, texture.0));
                }
                Op::Copy { from, into, .. } => assert_eq!(into.0, from.0 + 1),
            }
        }
        shows.sort_by_key(|e| e.0);
        expected.sort_by_key(|e| e.0);
        assert_eq!(shows, expected);
        assert!(uploaded.is_empty());
        assert_eq!(m.read_bytes(), 0);
        assert_eq!(m.premises(), [0; 7]);
    });
}
