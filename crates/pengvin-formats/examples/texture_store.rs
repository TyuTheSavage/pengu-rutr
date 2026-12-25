//! Writes textures of a store as PNG files: `texture_store STORE FOLDER [NAME...]`; with no name,
//! the phone's backgrounds.

use std::fs::File;
use std::path::Path;
use std::process::ExitCode;

use pengvin_formats::ttpf::{Store, name_hash};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [store, folder, names @ ..] = args.as_slice() else {
        eprintln!("texture_store STORE FOLDER [NAME...]");
        return ExitCode::FAILURE;
    };
    let opened = File::open(store)
        .map_err(|why| why.to_string())
        .and_then(|file| Store::open(file).map_err(|why| why.to_string()));
    let store = match opened {
        Ok(store) => store,
        Err(why) => {
            eprintln!("{store}: {why}");
            return ExitCode::FAILURE;
        }
    };
    let names = if names.is_empty() {
        let backgrounds = (1..=99).map(|n| format!("phone_home_background_{n:02}"));
        backgrounds
            .filter(|name| store.size(name_hash(name)).is_some())
            .collect()
    } else {
        names.to_vec()
    };
    let _ = std::fs::create_dir_all(folder);
    let mut wrong = 0;
    for name in &names {
        let written = store
            .picture(name_hash(name))
            .map_err(|why| why.to_string())
            .and_then(|p| {
                let file = Path::new(folder).join(name).with_extension("png");
                let rgba = image::ExtendedColorType::Rgba8;
                image::save_buffer(file, &p.rgba, p.width, p.height, rgba)
                    .map(|()| format!("{} by {}", p.width, p.height))
                    .map_err(|why| why.to_string())
            });
        wrong += usize::from(written.is_err());
        println!("{name}: {}", written.unwrap_or_else(|why| why));
    }
    println!(
        "{} of {} written to {folder}",
        names.len() - wrong,
        names.len()
    );
    ExitCode::from(u8::from(wrong > 0 || names.is_empty()))
}
