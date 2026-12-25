use std::collections::BTreeSet;

#[path = "support/cli.rs"]
mod cli;

fn main() {
    let ([game], _) = cli::paths("translation_keys GAME_DIR");
    let mut keys = BTreeSet::new();
    let mut requests = 0usize;
    let jobs = pengvin_gpu::d3d12x::precompile::translation_requests(game.as_ref(), false, |_, key, _| {
        requests += 1;
        keys.insert(key);
    });
    let jobs = cli::or_exit(jobs, 1);
    for key in &keys {
        println!("{}", cli::hex(key));
    }
    eprintln!("{jobs} jobs, {requests} stage requests, {} distinct keys", keys.len());
}
