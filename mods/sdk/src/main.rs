//! `pengvin-mod`: create, port, build and check C++ mods for PengVIn's native mod host.
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use pengvin_mod_sdk::{Api, Kind};

/// Build C++ mods for PengVIn's native mod host. A project is a folder named after the mod:
/// every .cpp under its src/ is compiled into build/<name>.so.
#[derive(Parser)]
#[command(name = "pengvin-mod")]
enum Cli {
    /// Create a project from a template.
    New {
        project: PathBuf,
        #[arg(long, value_enum, default_value_t = Kind::Script)]
        kind: Kind,
    },
    /// Copy an existing C++ mod's sources into a new project that starts its entry function,
    /// with a list of what to review. The original is only read.
    Port {
        original: PathBuf,
        project: PathBuf,
        #[arg(long, value_enum, default_value_t = Kind::Script)]
        kind: Kind,
        /// The global void() function to start (default ScriptMain, or OnTick for a tick).
        #[arg(long)]
        entry: Option<String>,
        /// Milliseconds between calls of a tick's entry (default 0, every frame).
        #[arg(long)]
        interval: Option<u32>,
    },
    /// List the lines of C and C++ sources that need porting. Reads only.
    Audit { folder: PathBuf },
    /// Compile a project into build/<name>.so and check it.
    Build {
        project: PathBuf,
        /// The C++ compiler, GCC or Clang.
        #[arg(long, default_value = "c++")]
        cxx: String,
        /// More compiler and linker flags, after --.
        #[arg(last = true)]
        flags: Vec<OsString>,
    },
    /// Tell whether the host would start a library, without loading it.
    Check { library: PathBuf },
}

fn run(cli: Cli) -> anyhow::Result<()> {
    match cli {
        Cli::New { project, kind } => {
            pengvin_mod_sdk::new(&project, kind)?;
            println!(
                "Created {}. Edit src/main.cpp, then build it.",
                project.display()
            );
        }
        Cli::Port {
            original,
            project,
            kind,
            entry,
            interval,
        } => {
            let port =
                pengvin_mod_sdk::port(&original, &project, kind, entry.as_deref(), interval)?;
            for hint in &port.hints {
                println!("{hint}");
            }
            println!(
                "Copied {} files to {}/src/original and {} to reference/; {} lines to review. \
                 Read PORTING.txt, then build it.",
                port.copied.len(),
                project.display(),
                port.reference.len(),
                port.hints.len()
            );
        }
        Cli::Audit { folder } => {
            let hints = pengvin_mod_sdk::audit(&folder)?;
            for hint in &hints {
                println!("{hint}");
            }
            println!(
                "{} lines to review. A text scan: comments count too.",
                hints.len()
            );
        }
        Cli::Build {
            project,
            cxx,
            flags,
        } => {
            let built = pengvin_mod_sdk::build(&project, &cxx, &flags)?;
            eprint!("{}", built.diagnostics);
            println!("{}", built.library.display());
        }
        Cli::Check { library } => {
            let how = match pengvin_mod_sdk::check(&library)? {
                Api::Native => "pengvin_mod_entry".to_owned(),
                Api::Legacy(entry) => format!("{entry} through its compatibility shim"),
            };
            println!("{}: the host would call {how}", library.display());
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("pengvin-mod: {why:#}");
            ExitCode::FAILURE
        }
    }
}
