mod bpf;
mod btf;
mod elf;
mod memory;
mod scheduler;
mod serve;
mod setup;

use std::process::ExitCode;

fn main() -> ExitCode {
    let mut asked = std::env::args().skip(1);
    let done = match asked.next().as_deref() {
        Some("serve") => serve::serve(),
        Some("install") => setup::user(asked.next()).and_then(setup::install),
        Some("remove") => setup::user(asked.next()).and_then(setup::remove),
        Some("version") => {
            println!("{}", env!("PRIORITY_VERSION"));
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
