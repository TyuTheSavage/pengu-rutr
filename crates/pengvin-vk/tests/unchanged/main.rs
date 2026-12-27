mod asm;
mod programs;

use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;

use pengvin_shader::recode::recode;
use pengvin_shader::spirv::table_views;
use pengvin_shader::{HostGfx, ResourceType, ShaderOptions, Target, translate_gfx10_to_spirv};
use pengvin_vk::vk::host::{nvidia_target, nvk_target, radv_target};
use sha2::{Digest, Sha256};

use programs::Program;

fn targets() -> Vec<(&'static str, Target)> {
    let radv = |gfx| Target { card_formats: true, ..radv_target(gfx) };
    let translated = |gfx| Target { recode: false, card_formats: false, ..radv_target(gfx) };
    let indexed = |target| Target { texel_windows: true, ..target };
    let targets = [
        ("amd-rdna1", radv(HostGfx::Gfx10_1)),
        ("amd-rdna2", radv(HostGfx::Gfx10_3)),
        ("amd-rdna2-translated", translated(HostGfx::Gfx10_3)),
        ("amd-rdna3", radv(HostGfx::Gfx11)),
        ("amd-rdna3-translated", translated(HostGfx::Gfx11)),
        ("amd-rdna4", radv(HostGfx::Gfx12)),
        ("amd-rdna4-translated", translated(HostGfx::Gfx12)),
        ("nvk-rtx30-rtx40", indexed(nvk_target(3))),
        ("nvk-rtx50", indexed(nvk_target(7))),
        ("nvidia", Target { partial_hw_f32_flush: true, ..indexed(nvidia_target()) }),
    ];
    targets.map(|(card, target)| (card, Target { fast_shaders: false, automatic_shaders: true, ..target })).into()
}

fn output(program: &Program, target: Target) -> String {
    let constants: Vec<_> = program.used.iter().copied().filter(|used| used.kind == ResourceType::Cbv).collect();
    let options = ShaderOptions {
        target,
        table_cbvs: constants.into(),
        table_views: if target.nvk_ir { table_views(&program.used) } else { Vec::new() },
        ..program.options.clone()
    };
    let own = target.recodes().then(|| recode(&program.code, &options).ok()).flatten();
    match own.map_or_else(|| translate_gfx10_to_spirv(&program.code, &options), Ok) {
        Ok(module) => {
            let hash = Sha256::digest(module.as_bytes());
            format!("{:016x} {:6} words", u64::from_be_bytes(hash[..8].try_into().unwrap()), module.words.len())
        }
        Err(_) => "refused".into(),
    }
}

fn entries(list: &str) -> BTreeMap<&str, &str> {
    list.lines().filter_map(|line| line.split_once(": ")).collect()
}

#[test]
fn every_card_gets_the_shaders_its_list_holds() {
    let lists = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/unchanged");
    let made = Path::new(env!("CARGO_TARGET_TMPDIR")).join("unchanged");
    let _ = std::fs::remove_dir_all(&made);
    let programs = programs::all();
    let mut changes = String::new();
    let translated = |target| programs.iter().map(|program| format!("{}: {}\n", program.name, output(program, target))).collect::<String>();
    let made_lists: Vec<(&str, String)> = std::thread::scope(|scope| {
        let running: Vec<_> = targets().into_iter().map(|(card, target)| (card, scope.spawn(move || translated(target)))).collect();
        running.into_iter().map(|(card, list)| (card, list.join().unwrap())).collect()
    });
    for (card, list) in made_lists {
        let file = format!("{card}.txt");
        let held = std::fs::read_to_string(lists.join(&file)).unwrap_or_default();
        if held == list {
            continue;
        }
        let (before, after) = (entries(&held), entries(&list));
        writeln!(changes, "{card}:").unwrap();
        for name in programs.iter().map(|p| p.name.as_str()) {
            if before.get(name) != after.get(name) {
                writeln!(changes, "  {name}: {} -> {}", before.get(name).unwrap_or(&"new"), after[name]).unwrap();
            }
        }
        std::fs::create_dir_all(&made).unwrap();
        std::fs::write(made.join(file), list).unwrap();
    }
    assert!(
        changes.is_empty(),
        "these cards get other shaders than before:\n{changes}\nIf that is what the change is for, take the new lists:\ncp {}/*.txt {}/",
        made.display(),
        lists.display()
    );
}
