use std::path::{Path, PathBuf};

use toml_edit::{DocumentMut, Item, TableLike, Value};

use super::{layer_of, rewrite};
use crate::run::failure::Failure;

type Leaf = (Vec<String>, Value);

pub fn file(config: &Path) -> PathBuf {
    let stem = config.file_stem().unwrap_or_default().to_string_lossy();
    config.with_file_name(format!("{stem}.newer.toml"))
}

pub fn fit(
    config: &Path,
    mut refusal: impl FnMut(&str) -> Result<Option<usize>, String>,
) -> Result<Vec<String>, Failure> {
    let failed =
        |why: &dyn std::fmt::Display| Failure::Config(format!("{}: {why}", config.display()));
    let text = match std::fs::read_to_string(config) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(failed(&error)),
    };
    if layer_of(&text).is_err() || refusal(&text).map_err(|why| failed(&why))?.is_none() {
        return Ok(Vec::new());
    }
    let mut taken = Vec::new();
    rewrite(config, |text| {
        let (mut now, mut kept) = (text.to_owned(), Vec::new());
        while let Some(at) = refusal(&now)? {
            let path =
                refused_at(&now, at).ok_or("the refused setting is not one key of the file")?;
            let mut document: DocumentMut = now.parse().map_err(|error| format!("{error}"))?;
            let item = remove(document.as_table_mut(), &path)
                .ok_or("the refused setting could not be taken out")?;
            leaves(&path, &item, &mut kept);
            taken.push(path.join("."));
            now = document.to_string();
        }
        keep(&file(config), kept)?;
        Ok(now)
    })?;
    Ok(taken)
}

pub fn bring_back(config: &Path) -> Result<Vec<String>, Failure> {
    let aside = file(config);
    let Ok(kept) = std::fs::read_to_string(&aside) else {
        return Ok(Vec::new());
    };
    if !config.is_file() {
        let _ = std::fs::remove_file(&aside);
        return Ok(Vec::new());
    }
    let mut back = Vec::new();
    rewrite(config, |text| {
        let Ok(kept) = kept.parse::<DocumentMut>() else {
            return Ok(text.to_owned());
        };
        if layer_of(text).is_err() {
            return Ok(text.to_owned());
        }
        let mut document: DocumentMut = text.parse().map_err(|error| format!("{error}"))?;
        let mut waiting = Vec::new();
        leaves(&[], kept.as_item(), &mut waiting);
        let mut left = Vec::new();
        for (path, value) in waiting {
            if taken_by(&document, &path) {
                continue;
            }
            put(document.as_table_mut(), &path, value.clone());
            if layer_of(&document.to_string()).is_ok() {
                back.push(path.join("."));
            } else {
                remove(document.as_table_mut(), &path);
                left.push((path, value));
            }
        }
        let mut still = DocumentMut::new();
        for (path, value) in left {
            put(still.as_table_mut(), &path, value);
        }
        store(&aside, &still)?;
        Ok(if back.is_empty() {
            text.to_owned()
        } else {
            document.to_string()
        })
    })?;
    Ok(back)
}

fn refused_at(text: &str, at: usize) -> Option<Vec<String>> {
    fn within(table: &dyn TableLike, at: usize) -> Option<Vec<String>> {
        for (name, item) in table.iter() {
            if table
                .key(name)
                .and_then(toml_edit::Key::span)
                .is_some_and(|span| span.contains(&at))
            {
                return Some(vec![name.to_owned()]);
            }
            if let Some(mut path) = item.as_table_like().and_then(|nested| within(nested, at)) {
                path.insert(0, name.to_owned());
                return Some(path);
            }
            if !item.is_table() && item.span().is_some_and(|span| span.contains(&at)) {
                return Some(vec![name.to_owned()]);
            }
        }
        None
    }
    within(toml_edit::Document::parse(text).ok()?.as_table(), at)
}

fn remove(table: &mut dyn TableLike, path: &[String]) -> Option<Item> {
    let (leaf, tables) = path.split_last()?;
    let parent = tables.iter().try_fold(table, |table, name| {
        table.get_mut(name)?.as_table_like_mut()
    })?;
    parent.remove(leaf)
}

fn leaves(path: &[String], item: &Item, out: &mut Vec<Leaf>) {
    let mut value = match item {
        Item::None => return,
        Item::Table(table) => {
            for (name, nested) in table.iter() {
                leaves(&[path, &[name.to_owned()]].concat(), nested, out);
            }
            return;
        }
        Item::Value(value) => value.clone(),
        Item::ArrayOfTables(tables) => Value::Array(tables.clone().into_array()),
    };
    value.decor_mut().clear();
    out.push((path.to_vec(), value));
}

fn put(mut table: &mut dyn TableLike, path: &[String], value: Value) {
    let Some((leaf, tables)) = path.split_last() else {
        return;
    };
    for name in tables {
        if !table.get(name).is_some_and(Item::is_table_like) {
            let mut implicit = toml_edit::Table::new();
            implicit.set_implicit(true);
            table.insert(name, Item::Table(implicit));
        }
        table = table
            .get_mut(name)
            .and_then(Item::as_table_like_mut)
            .expect("a table was just put here");
    }
    table.insert(leaf, Item::Value(value));
}

fn taken_by(document: &DocumentMut, path: &[String]) -> bool {
    if let ["profile", name, _, ..] = path
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
        && !document
            .get("profile")
            .and_then(|profiles| profiles.get(name))
            .is_some_and(Item::is_table_like)
    {
        return true;
    }
    let mut table: &dyn TableLike = document.as_table();
    for name in path {
        match table.get(name) {
            None => return false,
            Some(item) => match item.as_table_like() {
                Some(nested) => table = nested,
                None => return true,
            },
        }
    }
    true
}

fn keep(aside: &Path, kept: Vec<Leaf>) -> Result<(), String> {
    if kept.is_empty() {
        return Ok(());
    }
    let mut document = std::fs::read_to_string(aside)
        .ok()
        .and_then(|text| text.parse::<DocumentMut>().ok())
        .unwrap_or_default();
    for (path, value) in kept {
        put(document.as_table_mut(), &path, value);
    }
    store(aside, &document)
}

fn store(aside: &Path, document: &DocumentMut) -> Result<(), String> {
    if document.is_empty() {
        return match std::fs::remove_file(aside) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.to_string()),
            _ => Ok(()),
        };
    }
    let folder = aside.parent().unwrap_or(Path::new("."));
    let mut temporary =
        tempfile::NamedTempFile::new_in(folder).map_err(|error| error.to_string())?;
    std::io::Write::write_all(&mut temporary, document.to_string().as_bytes())
        .map_err(|error| error.to_string())?;
    temporary
        .persist(aside)
        .map_err(|error| error.to_string())?;
    Ok(())
}
