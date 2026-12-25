use std::collections::BTreeSet;
use std::ops::Range;
use std::path::{Path, PathBuf};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{Attribute, Meta, Token, punctuated::Punctuated};

pub struct File {
    pub path: PathBuf,
    pub text: String,
}

pub fn rust(root: &Path) -> Vec<File> {
    let mut excluded = BTreeSet::new();
    let mut files = Vec::new();
    for entry in walkdir::WalkDir::new(root).sort_by_file_name() {
        let path = entry.unwrap().into_path();
        if path.extension().is_none_or(|x| x != "rs") {
            continue;
        }
        let mut text = std::fs::read_to_string(&path).unwrap();
        if text.contains("test") && text.contains('#') {
            let source =
                syn::parse_file(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            if source.attrs.iter().any(test_only) {
                excluded.insert(path);
                continue;
            }
            let parent = path.parent().unwrap();
            let mut dir = parent.to_owned();
            if !matches!(
                path.file_name().unwrap().to_str(),
                Some("lib.rs" | "main.rs" | "mod.rs")
            ) {
                dir.push(path.file_stem().unwrap());
            }
            let mut tests = Tests {
                dir,
                parent,
                excluded: &mut excluded,
                cuts: Vec::new(),
                first: None,
                gated: false,
            };
            tests.visit_file(&source);
            tests.cuts.sort_by_key(|r| r.start);
            for mut range in tests.cuts.into_iter().rev() {
                let rest = text[range.end..].trim_start();
                if let Some(after) = rest.strip_prefix(',') {
                    range.end = text.len() - after.len();
                }
                let padding = text[range.clone()]
                    .bytes()
                    .map(|b| if b == b'\n' { '\n' } else { ' ' })
                    .collect::<String>();
                text.replace_range(range, &padding);
            }
        }
        files.push(File { path, text });
    }
    files.retain(|file| !file.path.ancestors().any(|p| excluded.contains(p)));
    files
}

pub fn manifest(text: &str) -> String {
    let mut value = text.parse::<toml::Table>().unwrap();
    value.retain(|name, _| matches!(name, "dependencies" | "features" | "target"));
    if let Some(targets) = value.get_mut("target").and_then(toml::Value::as_table_mut) {
        for target in targets.iter_mut().filter_map(|(_, t)| t.as_table_mut()) {
            target.retain(|name, _| name == "dependencies");
        }
    }
    value.to_string()
}

fn test_only(attr: &Attribute) -> bool {
    if attr.path().is_ident("test") {
        return true;
    }
    if !attr.path().is_ident("cfg") {
        return false;
    }
    match attr.parse_args::<Meta>() {
        Ok(Meta::Path(path)) => path.is_ident("test"),
        Ok(Meta::List(list)) if list.path.is_ident("all") => list
            .parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            .is_ok_and(|parts| parts.iter().any(|part| part.path().is_ident("test"))),
        _ => false,
    }
}

struct Tests<'a> {
    dir: PathBuf,
    parent: &'a Path,
    excluded: &'a mut BTreeSet<PathBuf>,
    cuts: Vec<Range<usize>>,
    first: Option<usize>,
    gated: bool,
}

macro_rules! nodes {
    ($($visit:ident: $node:ident),*) => {$(
        fn $visit(&mut self, node: &'ast syn::$node) {
            let parent = (self.first.take(), std::mem::take(&mut self.gated));
            let start = self.cuts.len();
            visit::$visit(self, node);
            if self.gated {
                let span = node.span().byte_range();
                if Some(span.start) == self.first {
                    self.cuts.truncate(start);
                    self.cuts.push(span);
                }
            }
            (self.first, self.gated) = parent;
        }
    )*};
}

impl<'ast> Visit<'ast> for Tests<'_> {
    nodes!(visit_item: Item, visit_impl_item: ImplItem, visit_trait_item: TraitItem,
        visit_stmt: Stmt, visit_field: Field, visit_arm: Arm, visit_variant: Variant,
        visit_field_value: FieldValue, visit_expr: Expr, visit_fn_arg: FnArg, visit_generic_param: GenericParam);

    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        self.first
            .get_or_insert_with(|| attr.span().byte_range().start);
        self.gated |= test_only(attr);
    }

    fn visit_item_mod(&mut self, module: &'ast syn::ItemMod) {
        let name = module.ident.to_string();
        if module.attrs.iter().any(test_only) {
            self.first = Some(module.span().byte_range().start);
            self.gated = true;
            if module.content.is_none() {
                if let Some(syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Str(path),
                    ..
                })) = module
                    .attrs
                    .iter()
                    .filter_map(|a| a.meta.require_name_value().ok())
                    .find(|a| a.path.is_ident("path"))
                    .map(|a| &a.value)
                {
                    self.excluded.insert(self.parent.join(path.value()));
                } else {
                    self.excluded.insert(self.dir.join(format!("{name}.rs")));
                    self.excluded.insert(self.dir.join(name));
                }
            }
            return;
        }
        self.dir.push(name);
        if let Some((_, items)) = &module.content {
            for item in items {
                self.visit_item(item);
            }
        }
        self.dir.pop();
    }
}

pub fn code(text: &str) -> String {
    text.parse::<proc_macro2::TokenStream>()
        .unwrap()
        .to_string()
}
