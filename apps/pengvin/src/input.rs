use std::path::Path;

use anyhow::Result;
use pengvin_linux::input::pad::{self, Found};

pub fn run() -> Result<()> {
    let pads = pad::scan(Path::new("/dev"), Path::new("/sys"));
    let held: Vec<_> = pad::steam_clients(Path::new("/dev"), Path::new("/sys"))
        .into_iter()
        .filter(|client| {
            !pads
                .iter()
                .any(|found| found.hidraw.as_ref() == Some(&client.node))
        })
        .collect();
    if pads.is_empty() && held.is_empty() {
        println!("no pads: none of /sys/class/input's event nodes is a gamepad or a Sony pad");
        return Ok(());
    }
    for found in &pads {
        describe(found);
    }
    for client in &held {
        println!("Steam Controller (2026)");
        println!(
            "  event:   none (another program has it open, or no controller is on this receiver slot)"
        );
        println!("  hidraw:  {}", client.node.display());
        println!("  bus:     {}", bus_name(client.bus));
    }
    Ok(())
}

fn describe(found: &Found) {
    println!("{}", found.name);
    println!("  event:   {}", found.event.display());
    match found.kind {
        pad::Kind::SteamController2015 => println!("  kind:    Steam Controller (2015)"),
        pad::Kind::SteamController2026 => println!("  kind:    Steam Controller (2026)"),
        pad::Kind::Ultimate2 => println!("  kind:    8BitDo Ultimate 2"),
        kind => println!("  kind:    {kind:?}"),
    }
    println!("  bus:     {}", bus_name(found.bus));
    println!(
        "  rumble:  {}",
        if found.rumble {
            "yes"
        } else if found.has_hid_rumble() {
            "yes (hidraw)"
        } else {
            "no"
        }
    );
    if found.idle_joystick() {
        println!("  left out: the joystick of a device that is also a keyboard, not a pad");
    }
    match &found.hidraw {
        Some(node) => println!("  hidraw:  {}", node.display()),
        None if matches!(
            found.kind,
            pad::Kind::SteamController2015 | pad::Kind::SteamController2026
        ) => {}
        None if found.kind == pad::Kind::Ultimate2 => {
            println!("  hidraw:  none (no hidraw rumble)");
        }
        None => println!("  hidraw:  none (no output reports: triggers and light bar)"),
    }
    if let Some(problem) = pad::access_problem(found) {
        println!("  problem: {problem}");
    }
}

fn bus_name(bus: u16) -> &'static str {
    match bus {
        0x0003 => "USB",
        0x0005 => "Bluetooth",
        _ => "not HID",
    }
}
