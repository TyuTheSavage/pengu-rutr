//! Turns SPIR-V of our own into the module NVK reads: `lift IN.spv OUT.pvir`.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    for pair in args.chunks_exact(2) {
        let bytes = std::fs::read(&pair[0]).unwrap();
        let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
        match pengvin_shader::lift(&words) {
            Ok(module) => {
                let bytes: Vec<u8> = module.words.iter().flat_map(|word| word.to_le_bytes()).collect();
                std::fs::write(&pair[1], bytes).unwrap();
                println!("{} {} words {:?}", pair[1], module.words.len(), module.specialized);
            }
            Err(why) => {
                eprintln!("{}: {why}", pair[0]);
                std::process::exit(1);
            }
        }
    }
}
