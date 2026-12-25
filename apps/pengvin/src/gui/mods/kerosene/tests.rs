
use super::*;

#[test]
fn only_the_setting_changes_and_every_other_byte_stays() {
    let cases: [(&str, &[u8], &[u8]); 9] = [
        (
            "BOM, CRLF, comments and unknown keys",
            b"\xEF\xBB\xBF# Kerosene\r\naccent=3\r\nlanguage=es-MX\r\n; note\r\nfoo = bar\r\n",
            b"\xEF\xBB\xBF# Kerosene\r\naccent=3\r\nlanguage=de-DE\r\n; note\r\nfoo = bar\r\n",
        ),
        ("on the BOM line", b"\xEF\xBB\xBFlanguage=es-MX\r\nx=1\r\n", b"\xEF\xBB\xBFlanguage=de-DE\r\nx=1\r\n"),
        ("its own spacing", b"  language = es-MX  \nx=1\n", b"  language = de-DE\nx=1\n"),
        ("every line Kerosene could read", b"language=a\nx=1\nlanguage=b", b"language=de-DE\nx=1\nlanguage=de-DE"),
        ("a comment is not the setting", b"# language=es-MX\naccent=1\n", b"# language=es-MX\naccent=1\nlanguage=de-DE\n"),
        ("added after a last line without one", b"accent=1\r\nx=2", b"accent=1\r\nx=2\r\nlanguage=de-DE\r\n"),
        ("a new file", b"", b"language=de-DE\n"),
        ("bytes that are not UTF-8", b"name=\xE9t\xE9\nlanguage=es-MX\n", b"name=\xE9t\xE9\nlanguage=de-DE\n"),
        ("a section header is not a key", b"[language]\n", b"[language]\nlanguage=de-DE\n"),
    ];
    for (case, file, want) in cases {
        let got = with_value(file, "language", "de-DE");
        assert_eq!(got, want, "{case}: {:?}", String::from_utf8_lossy(&got));
    }
}

/// A Linux x86-64 shared object as far as the page reads one: `pengvin_mod_entry` and the
/// launcher's metadata section.
pub(in super::super) fn library(name: &str, author: &str) -> Vec<u8> {
    library_at(name, author, "1")
}

/// [`library`], carrying `version`.
pub(in super::super) fn library_at(name: &str, author: &str, version: &str) -> Vec<u8> {
    let meta = format!(r#"{{"name":"{name}","author":"{author}","version":"{version}"}}"#);
    let dynstr = b"\0pengvin_mod_entry\0";
    let mut dynsym = vec![0u8; 48];
    dynsym[24..28].copy_from_slice(&1u32.to_le_bytes());
    dynsym[28] = 0x12; // STB_GLOBAL, STT_FUNC
    dynsym[30..32].copy_from_slice(&1u16.to_le_bytes()); // in .text
    dynsym[40..48].copy_from_slice(&1u64.to_le_bytes());
    let shstrtab = b"\0.text\0.dynstr\0.dynsym\0.pengvin.mod\0.shstrtab\0";
    // (name, type, flags, contents, link, info, entry size)
    let sections: [(u32, u32, u64, &[u8], u32, u32, u64); 5] = [
        (1, 1, 6, &[0xC3; 16], 0, 0, 0),
        (7, 3, 2, dynstr, 0, 0, 0),
        (15, 11, 2, &dynsym, 2, 1, 24),
        (23, 1, 0, meta.as_bytes(), 0, 0, 0),
        (36, 3, 0, shstrtab, 0, 0, 0),
    ];
    let mut elf = vec![0u8; 64];
    let mut headers = vec![0u8; 64];
    for (name, kind, flags, contents, link, info, entry) in sections {
        while elf.len() % 8 != 0 {
            elf.push(0);
        }
        let mut header = Vec::with_capacity(64);
        header.extend(name.to_le_bytes());
        header.extend(kind.to_le_bytes());
        header.extend(flags.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        header.extend((elf.len() as u64).to_le_bytes());
        header.extend((contents.len() as u64).to_le_bytes());
        header.extend(link.to_le_bytes());
        header.extend(info.to_le_bytes());
        header.extend(8u64.to_le_bytes());
        header.extend(entry.to_le_bytes());
        headers.extend(header);
        elf.extend_from_slice(contents);
    }
    while elf.len() % 8 != 0 {
        elf.push(0);
    }
    let table = elf.len() as u64;
    elf.extend(headers);
    let mut put = |at: usize, bytes: &[u8]| elf[at..at + bytes.len()].copy_from_slice(bytes);
    put(0, b"\x7fELF\x02\x01\x01");
    put(16, &3u16.to_le_bytes()); // ET_DYN
    put(18, &62u16.to_le_bytes()); // EM_X86_64
    put(20, &1u32.to_le_bytes());
    put(40, &table.to_le_bytes());
    put(52, &64u16.to_le_bytes());
    put(58, &64u16.to_le_bytes());
    put(60, &6u16.to_le_bytes());
    put(62, &5u16.to_le_bytes());
    elf
}
