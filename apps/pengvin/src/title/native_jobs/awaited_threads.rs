pub(super) fn install(base: usize) {
    const START: usize = 0x0221_5ea0;
    const HEAD: [u8; 42] = [
        0x56, 0x48, 0x83, 0xec, 0x20, 0x65, 0x48, 0x8b, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00, 0x48,
        0x89, 0xce, 0x48, 0x8b, 0x41, 0x10, 0x48, 0x8b, 0x0a, 0x48, 0x89, 0x81, 0x10, 0x04, 0x00,
        0x00, 0xe8, 0x1c, 0xe4, 0x18, 0x02, 0x48, 0x8b, 0x4e, 0x08, 0xff, 0x16,
    ];
    const SUBMITS: usize = 0x0248_1e90;
    const STARTS_RECORDING: usize = 0x023c_efb0;
    const RUNS_SHORT_BURSTS: usize = 0x02a8_b060;
    let start = base + START;
    if unsafe { (start as *const [u8; HEAD.len()]).read() } != HEAD {
        tracing::warn!("keeping the usual slice for the threads the frame waits on");
        return;
    }
    pengvin_hle::modules::set_awaited(pengvin_hle::modules::Awaited {
        start,
        entries: [SUBMITS, STARTS_RECORDING, RUNS_SHORT_BURSTS]
            .map(|entry| base + entry)
            .to_vec(),
    });
}
