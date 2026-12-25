//! The binary KeyValues subset used by Steam shortcuts. Keep keys and strings as bytes so
//! editing our entry never rewrites another application's encoding or unknown fields.
use anyhow::{Result, bail, ensure};

pub type Map = Vec<(Vec<u8>, Value)>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Map(Map),
    String(Vec<u8>),
    Scalar(u8, Vec<u8>),
}

pub fn get<'a>(map: &'a Map, key: &str) -> Option<&'a Value> {
    map.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key.as_bytes()))
        .map(|(_, v)| v)
}

pub fn set(map: &mut Map, key: &str, value: Value) {
    if let Some((_, old)) = map
        .iter_mut()
        .find(|(k, _)| k.eq_ignore_ascii_case(key.as_bytes()))
    {
        *old = value;
    } else {
        map.push((key.as_bytes().to_vec(), value));
    }
}

pub fn string(value: &str) -> Value {
    Value::String(value.as_bytes().to_vec())
}

pub fn int(value: u32) -> Value {
    Value::Scalar(2, value.to_le_bytes().to_vec())
}

pub fn parse(mut bytes: &[u8]) -> Result<Map> {
    if bytes.is_empty() {
        return Ok(vec![(b"shortcuts".to_vec(), Value::Map(vec![]))]);
    }
    let map = read_map(&mut bytes, 0)?;
    ensure!(bytes.is_empty(), "Trailing data in Steam shortcuts");
    Ok(map)
}

fn take<'a>(bytes: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    ensure!(bytes.len() >= count, "Truncated Steam shortcuts");
    let (head, rest) = bytes.split_at(count);
    *bytes = rest;
    Ok(head)
}

fn text(bytes: &mut &[u8]) -> Result<Vec<u8>> {
    let len = bytes
        .iter()
        .position(|b| *b == 0)
        .ok_or_else(|| anyhow::anyhow!("Unterminated Steam shortcut field"))?;
    let value = take(bytes, len)?.to_vec();
    take(bytes, 1)?;
    Ok(value)
}

fn read_map(bytes: &mut &[u8], depth: usize) -> Result<Map> {
    ensure!(depth < 32, "Steam shortcuts nesting is too deep");
    let mut map = vec![];
    loop {
        let kind = take(bytes, 1)?[0];
        if kind == 8 {
            return Ok(map);
        }
        let key = text(bytes)?;
        let value = match kind {
            0 => Value::Map(read_map(bytes, depth + 1)?),
            1 => Value::String(text(bytes)?),
            2 | 3 | 4 | 6 => Value::Scalar(kind, take(bytes, 4)?.to_vec()),
            7 | 10 => Value::Scalar(kind, take(bytes, 8)?.to_vec()),
            _ => bail!("Unsupported Steam shortcut field type {kind}; shortcuts were not changed"),
        };
        ensure!(
            !map.iter()
                .any(|(k, _): &(Vec<u8>, Value)| k.eq_ignore_ascii_case(&key)),
            "Duplicate Steam shortcut field"
        );
        map.push((key, value));
    }
}

pub fn encode(map: &Map) -> Vec<u8> {
    let mut bytes = vec![];
    write_map(map, &mut bytes);
    bytes
}

fn write_map(map: &Map, bytes: &mut Vec<u8>) {
    for (key, value) in map {
        bytes.push(match value {
            Value::Map(_) => 0,
            Value::String(_) => 1,
            Value::Scalar(kind, _) => *kind,
        });
        bytes.extend(key);
        bytes.push(0);
        match value {
            Value::Map(map) => write_map(map, bytes),
            Value::String(value) => {
                bytes.extend(value);
                bytes.push(0);
            }
            Value::Scalar(_, value) => bytes.extend(value),
        }
    }
    bytes.push(8);
}
