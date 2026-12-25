//! Prints the browser cards built from the real catalogs (grouping review tool, not shipped).
//! usage: cargo run --example dump_cards -- <category> [M|F]
use cac_core::{BaseTable, Catalog, Gender};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
    let mut c = Catalog::from_tsv(&std::fs::read_to_string(format!("{root}/catalog-kerosene.tsv")).unwrap()).unwrap();
    c.merge(Catalog::from_tsv(&std::fs::read_to_string(format!("{root}/catalog-menyoo.tsv")).unwrap()).unwrap());
    c.set_bases(BaseTable::from_tsv(&std::fs::read_to_string(format!("{root}/catalog-basemesh.tsv")).unwrap()).unwrap());
    let want = a.get(2).map(|s| s.as_str()).unwrap_or("M");
    for m in cac_ui::models::build(&c) {
        if a.get(1).is_some_and(|k| k != "all" && *k != m.category) { continue; }
        let g = match m.gender { Gender::Male => "M", Gender::Female => "F", Gender::Any => "U" };
        if g != "U" && g != want { continue; }
        println!("{}\t{}\t{}\t{}\t{}\t{}", g, m.category, m.base.as_deref().unwrap_or("-"), m.items.len(), m.name, m.variants.iter().take(6).cloned().collect::<Vec<_>>().join(" | "));
    }
}
