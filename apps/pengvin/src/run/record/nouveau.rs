use super::{KernelReport, Xid, normalize_pci, parse_timestamp};

fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let value = text.split_whitespace().find_map(|word| word.strip_prefix(key))?;
    (!value.is_empty()).then_some(value)
}

fn hex(text: &str) -> Option<u64> {
    u64::from_str_radix(text.trim_start_matches("0x"), 16).ok()
}

fn exception(said: &str) -> Option<(u32, String)> {
    let (number, rest) = said.strip_prefix("gsp: Xid:")?.split_once(' ')?;
    Some((number.parse().ok()?, rest.trim().to_owned()))
}

fn stopped(said: &str) -> Option<(u32, u32)> {
    let (owner, rest) = said.split_once("]: ")?;
    let (_, pid) = owner.rsplit_once('[')?;
    let channel = rest.strip_suffix(" killed!")?.rsplit_once("channel ")?.1;
    Some((pid.parse().ok()?, channel.parse().ok()?))
}

fn describe(number: u32, said: &str) -> Option<String> {
    let address = field(said, "fault_addr:").and_then(hex).filter(|&address| address != 0);
    match (number, address) {
        (31, Some(address)) => Some(format!("memory fault at {address:#x}")),
        (109, _) => Some("work on the card didn't end in time".to_owned()),
        _ => None,
    }
}

pub(super) fn read(text: &str, title_pid: Option<u32>, gpu_pcis: &[String], report: &mut KernelReport) {
    let mut faults: Vec<Xid> = Vec::new();
    let mut exceptions: Vec<(String, u32, String)> = Vec::new();
    for line in text.lines() {
        let Some((before, rest)) = line.split_once("nouveau ") else { continue };
        let Some((card, said)) = rest.split_once(": ") else { continue };
        let (card, said) = (normalize_pci(card), said.trim());
        if let Some((number, what)) = exception(said) {
            if !exceptions.iter().any(|(at, known, _)| *at == card && *known == number) {
                exceptions.push((card, number, what));
            }
        } else if let Some(rc) = said.strip_prefix("gsp: rc ") {
            let Some(number) = field(rc, "type:").and_then(|kind| kind.parse().ok()) else { continue };
            let raised = exceptions.iter().position(|(at, known, _)| *at == card && *known == number);
            let error = raised.map(|at| exceptions.remove(at).2).or_else(|| describe(number, rc));
            faults.push(Xid {
                number,
                pci: Some(card),
                pid: None,
                channel: field(rc, "chid:").and_then(|id| id.parse::<u32>().ok()).map(|id| format!("{id:#x}")),
                error,
                info: None,
                timestamp: parse_timestamp(before),
            });
        } else if let Some((pid, channel)) = stopped(said) {
            let channel = format!("{channel:#x}");
            let named = |xid: &&mut Xid| xid.pid.is_none() && xid.pci.as_ref() == Some(&card) && xid.channel.as_ref() == Some(&channel);
            match faults.iter_mut().rev().find(named) {
                Some(fault) => fault.pid = Some(pid),
                None => report.reset |= title_pid == Some(pid) && (gpu_pcis.is_empty() || gpu_pcis.contains(&card)),
            }
        }
    }
    report.xids.extend(faults.into_iter().filter(|xid| xid.applies_to(title_pid, gpu_pcis)));
}
