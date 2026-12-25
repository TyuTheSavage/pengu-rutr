#[path = "support/cli.rs"]
mod cli;

fn main() {
    let ([game, out], _) = cli::paths("export_shipped GAME_DIR OUT_DIR");
    let (graphics, compute, other) = cli::or_exit(pengvin_gpu::d3d12x::precompile::export_corpus(game.as_ref(), out.as_ref()), 1);
    println!("{graphics} graphics, {compute} compute exported; {other} left out (hull/domain/geometry stages or broken entries)");
}
