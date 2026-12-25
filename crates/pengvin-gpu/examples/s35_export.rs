//! Export the shipped S35 translation for an offline raw-descriptor replay.
#[path = "support/export.rs"]
mod export;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let program = export::Program {
        example: "s35_export",
        label: "S35",
        index: 470,
        bytes: 18_240,
        sha256: "def348b3b52b37542342643e637d3b29325a2053097cd3965ea92bf014e9b195",
    };
    export::export(program, export::host_target).map(drop)
}
