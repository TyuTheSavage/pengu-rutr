#![allow(dead_code)]

use std::ffi::OsString;
use std::fmt::Display;
use std::process::ExitCode;

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn named_target(name: &std::ffi::OsStr) -> Option<pengvin_shader::Target> {
    name.to_str().and_then(pengvin_gpu::d3d12x::precompile::named_target)
}

pub fn or_exit<T, E: Display>(result: Result<T, E>, code: i32) -> T {
    result.unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(code)
    })
}

pub fn exit_code<E: Display>(result: Result<(), E>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("{why}");
            ExitCode::FAILURE
        }
    }
}

pub fn usage(message: &str) -> ! {
    eprintln!("usage: {message}");
    std::process::exit(2)
}

pub fn paths<const N: usize>(message: &str) -> ([OsString; N], impl Iterator<Item = OsString>) {
    let mut args = std::env::args_os().skip(1);
    (std::array::from_fn(|_| args.next().unwrap_or_else(|| usage(message))), args)
}

pub fn corpus(message: &str) -> (OsString, Option<pengvin_shader::Target>) {
    let ([game], mut args) = paths(message);
    let target = match (args.next(), args.next(), args.next()) {
        (None, None, None) => None,
        (Some(flag), Some(name), None) if flag == "--target" => {
            Some(named_target(&name).unwrap_or_else(|| usage(message)))
        }
        _ => usage(message),
    };
    (game, target)
}
