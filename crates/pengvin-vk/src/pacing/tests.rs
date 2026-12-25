use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::*;

const MS: u64 = 1_000_000;
const THIRTY: u64 = 33_333_334;

/// A clock that moves only when slept on.
struct Hand(Arc<AtomicU64>);

impl Clock for Hand {
    fn now(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    fn sleep_until(&self, t: u64) {
        self.0.fetch_max(t, Ordering::Relaxed);
    }

    fn qpc(&self) -> u64 {
        self.0.load(Ordering::Relaxed) / 100
    }
}

fn policy_at(start: u64) -> (Policy, Arc<AtomicU64>) {
    let now = Arc::new(AtomicU64::new(start));
    let policy = Policy::with(Box::new(Hand(now.clone())));
    policy.set_asked(Some(THIRTY));
    (policy, now)
}

#[test]
fn a_flip_wait_ends_once_its_token_s_present_is_handed_over_and_then_once_the_card_is_done_with_it() {
    let (policy, _) = policy_at(1_000 * MS);
    let token = policy.origin(0, POLL, || 5);
    let reached = |done: bool| move |_: (u64, u64), _: Option<u64>| done;
    assert_eq!(policy.flip(9, INFINITE, 0, reached(false)), S_OK, "an unknown token: at once");
    assert_eq!(policy.flip(token, 0, 0, reached(true)), TIMEOUT, "a poll before its present was handed over");
    policy.present_done(token, true, Some((1, 2)));
    assert_eq!(policy.flip(token, INFINITE, 0, reached(false)), TIMEOUT, "handed over, the card not done in time");
    assert_eq!(policy.flip(token, INFINITE, 0, reached(true)), S_OK, "handed over and the card done");
    let dropped = policy.origin(0, POLL, || 6);
    policy.present_done(dropped, false, Some((1, 3)));
    assert_eq!(policy.flip(dropped, INFINITE, 0, reached(false)), S_OK, "a present dropped: at once");
}

#[test]
fn a_flip_wait_waits_until_every_present_authorised_before_it_is_settled_on_the_screen() {
    let (policy, _) = policy_at(1_000 * MS);
    let token = policy.origin(0, POLL, || 5);
    policy.present_done(token, true, Some((1, 2)));
    let no_point = policy.origin(0, POLL, || 6);
    policy.present_done(no_point, true, None);
    policy.authorize(0);
    let (told, ended) = std::sync::mpsc::channel();
    let short = [("zero timeout", 0, 0), ("poll flag", INFINITE, POLL), ("short timeout", 1, 0)];
    let reached = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            for (_, ms, flags) in short {
                let res = policy.flip(token, ms, flags, |_, _| {
                    reached.store(true, Ordering::Relaxed);
                    true
                });
                told.send(res).unwrap();
            }
        });
        for (case, _, _) in short {
            assert_eq!(ended.recv_timeout(std::time::Duration::from_millis(200)), Ok(TIMEOUT), "{case}");
        }
        assert!(!reached.load(Ordering::Relaxed), "unsettled timeout does not query the card");
        for (wait_token, ms) in [(no_point, INFINITE), (token, 1_000)] {
            let (policy, told) = (&policy, &told);
            s.spawn(move || told.send(policy.flip(wait_token, ms, 0, |_, _| true)).unwrap());
        }
        assert!(ended.recv_timeout(std::time::Duration::from_millis(5)).is_err(), "a present authorised is not settled yet");
        policy.settled();
        for _ in 0..2 {
            assert_eq!(ended.recv_timeout(std::time::Duration::from_millis(200)), Ok(S_OK), "settled: it ends, not at its cap");
        }
    });
}
