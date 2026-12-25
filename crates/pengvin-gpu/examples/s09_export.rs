//! Export the shipped S09 translation for an offline raw-descriptor replay.
#[path = "support/export.rs"]
mod export;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let program = export::Program {
        example: "s09_export",
        label: "S09",
        index: 132,
        bytes: 21_376,
        sha256: "31d4b86d8689c7830aeb8f623c8c1b80088c81fec9075fcd728fde329f33c063",
    };
    export::export(program, export::host_target).map(drop)
}
