use std::sync::{OnceLock, mpsc};
use std::time::Instant;

pub(super) fn schedule(at: Instant) {
    static WAKE: OnceLock<Option<mpsc::SyncSender<Instant>>> = OnceLock::new();
    let sender = WAKE.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(1);
        pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Present, "camera-refresh", 0, move || {
            crate::topology::pin_background_worker();
            run(rx)
        })
        .inspect_err(|why| tracing::warn!(%why, "Frame Warp: refreshing only on title frames"))
        .ok()?;
        Some(tx)
    });
    if let Some(sender) = sender {
        let _ = sender.try_send(at);
    }
}

fn run(rx: mpsc::Receiver<Instant>) {
    let mut next = None::<Instant>;
    loop {
        let Some(deadline) = next else {
            let Ok(at) = rx.recv() else { return };
            next = Some(at);
            continue;
        };
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(at) => next = Some(at),
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if pengvin_win32::psm::ending() {
                    return;
                }
                next = super::initialized().and_then(|backend| {
                    backend.presenter.try_lock().ok()?.current.as_mut()?.refresh_camera()
                });
            }
        }
    }
}
