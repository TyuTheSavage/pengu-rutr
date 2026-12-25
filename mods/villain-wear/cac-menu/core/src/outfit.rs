//! What a character wears: a list of pieces, each the title's `(component, variant)` pair. The pair
//! is the title's own look-database pair (as the Vicky mod reads at COMMIT and saves in
//! vicky-outfit.txt); its second half is `DEFAULT_PACK` 0x44E21C90 in every saved piece seen so
//! far, which matches Kerosene's `pack` field. Treated as `(item, pack)` here; not proven for all items.

use std::collections::HashSet;

use crate::catalog::Catalog;

/// The variant half of a piece when nothing else is chosen.
pub const DEFAULT_PACK: u32 = 0x44E2_1C90;

/// Most pieces one saved look may hold (the title's own list is about 45 long); the file parsers refuse more.
pub const MAX_PIECES: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    pub item: u32,
    pub pack: u32,
}

impl Piece {
    pub fn new(item: u32) -> Piece {
        Piece { item, pack: DEFAULT_PACK }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outfit {
    pieces: Vec<Piece>,
}

impl Outfit {
    pub fn new() -> Outfit {
        Outfit::default()
    }

    pub fn from_pieces(pieces: impl IntoIterator<Item = Piece>) -> Outfit {
        let mut o = Outfit::new();
        let mut seen = HashSet::new();
        for p in pieces {
            if seen.insert(p) {
                o.pieces.push(p);
            }
        }
        o
    }

    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Puts a piece on. Pieces of the same catalog category are taken off first (the title adds a
    /// piece next to what is there, so hair, hats and colours would otherwise pile up). An item the
    /// catalog does not know only replaces the same item. Returns the pieces that were replaced.
    pub fn put_on(&mut self, catalog: &Catalog, piece: Piece) -> Vec<Piece> {
        // categories sharing one place (tails and suits with a tail) replace one another (`catalog::shared_place`)
        let category = catalog.get(piece.item).map(|i| crate::catalog::shared_place(&i.category)).filter(|c| !c.is_empty());
        let mut removed = Vec::new();
        self.pieces.retain(|p| {
            let same = p.item == piece.item
                || category.is_some_and(|c| catalog.get(p.item).is_some_and(|i| crate::catalog::shared_place(&i.category) == c));
            if same {
                removed.push(*p);
            }
            !same
        });
        self.pieces.push(piece);
        removed
    }

    /// Takes a piece off by item; true when something was removed.
    pub fn take_off(&mut self, item: u32) -> bool {
        let before = self.pieces.len();
        self.pieces.retain(|p| p.item != item);
        self.pieces.len() != before
    }
}
