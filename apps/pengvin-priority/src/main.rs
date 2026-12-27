mod bpf;
mod btf;
mod caller;
mod elf;
mod memory;
mod power;
mod scheduler;
mod serve;
mod setup;
mod signed;

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut asked = std::env::args().skip(1);
    let done = match asked.next().as_deref() {
        Some("serve") => serve::serve(),
        Some("closed") => power::settle(),
        Some("install") => setup::user(asked.next()).and_then(|user| setup::install(user, &PathBuf::from(asked.next().unwrap_or_default()))),
        Some("settle") => setup::settle(),
        Some("remove") => setup::user(asked.next()).and_then(setup::remove),
        Some("version") => {
            println!("release {} {}", signed::RELEASE, env!("PRIORITY_SOURCES"));
            Ok(())
        }
        _ => Err("PengVIn runs this".into()),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("{why}");
            ExitCode::FAILURE
        }
    }
}
