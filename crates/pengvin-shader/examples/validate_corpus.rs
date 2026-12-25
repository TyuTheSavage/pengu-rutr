//!   cargo run --release -p pengvin-shader --example validate_corpus -- [DUMP_DIR] [--limit N] [--no-val] [--threads N] [--host gfx10.3|gfx11|gfx12] [--emit DIR]

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use pengvin_shader::harness::corpus;
use pengvin_shader::{HostGfx, ShaderOptions, translate_gfx10_to_spirv};

fn run_spirv_val(bytes: &[u8]) -> Result<(), String> {
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn spirv-val: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(bytes);
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for spirv-val: {e}"))?;
    if output.status.success() {
        Ok(())
    } else {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(err)
    }
}

fn hash_bytes(stage: &str, bytes: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    stage.hash(&mut h);
    bytes.hash(&mut h);
    h.finish()
}

type Tally = Mutex<BTreeMap<String, (usize, String)>>;

fn note(tally: &Tally, msg: String, job: &corpus::Stage) {
    tally
        .lock()
        .unwrap()
        .entry(msg)
        .and_modify(|(c, _)| *c += 1)
        .or_insert((1, format!("{}/{}", job.pso, job.label)));
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> &str {
    p.downcast_ref::<&str>()
        .copied()
        .or_else(|| p.downcast_ref::<String>().map(|s| s.as_str()))
        .unwrap_or("unknown")
}

fn print_errors(title: &str, tally: &Tally) {
    let errors = tally.lock().unwrap();
    if !errors.is_empty() {
        println!("\n=== {title} ({} distinct) ===", errors.len());
        let mut sorted: Vec<_> = errors.iter().collect();
        sorted.sort_by_key(|r| std::cmp::Reverse(r.1.0));
        for (msg, (cnt, ex)) in sorted.iter().take(40) {
            println!("  {cnt:>6}x  [{ex}]  {msg}");
        }
    }
}

fn main() {
    let mut dump_dir = PathBuf::from("pso-dump");
    let mut limit: Option<usize> = None;
    let mut no_val = false;
    let mut emit: Option<PathBuf> = None;
    let mut host_gfx = HostGfx::Gfx12;
    let mut num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--limit" => limit = args.next().and_then(|s| s.parse().ok()),
            "--no-val" => no_val = true,
            "--emit" => emit = args.next().map(PathBuf::from),
            "--host" => {
                host_gfx = match args.next().as_deref() {
                    Some("gfx10.3") => HostGfx::Gfx10_3,
                    Some("gfx11") => HostGfx::Gfx11,
                    Some("gfx12") => HostGfx::Gfx12,
                    other => panic!("--host takes gfx10.3, gfx11 or gfx12, not {other:?}"),
                };
            }
            "--threads" => {
                if let Some(n) = args.next().and_then(|s| s.parse().ok()) {
                    num_threads = n;
                }
            }
            p if !p.starts_with('-') => dump_dir = PathBuf::from(p),
            _ => {}
        }
    }

    let t0 = Instant::now();
    let mut dirs = corpus::psos(&dump_dir).expect("read dump_dir");
    if let Some(n) = limit {
        dirs.truncate(n);
    }
    let total_psos = dirs.len();
    println!(
        "Scanning {} PSO directories from {} using {} threads (spirv-val={}, host={:?})...",
        total_psos,
        dump_dir.display(),
        num_threads,
        !no_val,
        host_gfx
    );

    let stages_total = AtomicUsize::new(0);
    let translate_ok = AtomicUsize::new(0);
    let translate_err = AtomicUsize::new(0);
    let val_ok = AtomicUsize::new(0);
    let val_err = AtomicUsize::new(0);

    let stage_counts: Mutex<BTreeMap<&'static str, (usize, usize, usize)>> =
        Mutex::new(BTreeMap::new());
    let translate_errors: Tally = Mutex::new(BTreeMap::new());
    let val_errors: Tally = Mutex::new(BTreeMap::new());
    let validated_hashes: Mutex<HashMap<u64, Result<(), String>>> = Mutex::new(HashMap::new());
    let shapes: Mutex<BTreeMap<(&'static str, &'static str), (usize, String)>> =
        Mutex::new(BTreeMap::new());

    corpus::each_parallel(&dirs, num_threads, |dir| {
        for mut job in corpus::stages_reporting(dir, &mut |why| eprintln!("{why}")) {
            job.options.target.gfx = host_gfx;
            stages_total.fetch_add(1, Ordering::Relaxed);
            if let Ok(shape) =
                pengvin_shader::spirv::control_flow_shape(&job.code, job.options.wave64)
            {
                shapes
                    .lock()
                    .unwrap()
                    .entry((job.label, shape.plan))
                    .or_insert_with(|| (0, job.pso.clone()))
                    .0 += 1;
            }

            let translate = |options: &ShaderOptions, panicked: &str| {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    translate_gfx10_to_spirv(&job.code, options)
                })) {
                    Ok(Ok(compiled)) => Some(compiled),
                    Ok(Err(e)) => {
                        note(&translate_errors, normalize_err(&e.to_string()), &job);
                        None
                    }
                    Err(p) => {
                        note(&translate_errors, format!("{panicked}: {}", panic_text(&*p)), &job);
                        None
                    }
                }
            };
            let prod = translate(&job.options, "PANIC");
            if let (Some(out), Some(compiled)) = (&emit, &prod) {
                let id = pengvin_shader::spirv::program_id(&job.code);
                let _ = std::fs::write(out.join(format!("{id:08x}.spv")), compiled.as_bytes());
            }
            let mut val_opts = job.options.clone();
            val_opts.strip_custom_ext_for_validation = true;
            let Some(val_compiled) = prod
                .filter(|c| c.words.len() >= 5 && c.words[0] == 0x0723_0203)
                .and_then(|_| translate(&val_opts, "PANIC(val)"))
            else {
                translate_err.fetch_add(1, Ordering::Relaxed);
                stage_counts.lock().unwrap().entry(job.label).or_default().0 += 1;
                continue;
            };

            translate_ok.fetch_add(1, Ordering::Relaxed);

            let is_valid = no_val || {
                let spv_bytes = val_compiled.as_bytes();
                let h = hash_bytes(job.label, &spv_bytes);
                let cached = validated_hashes.lock().unwrap().get(&h).cloned();
                let r = cached.unwrap_or_else(|| {
                    let r = run_spirv_val(&spv_bytes);
                    validated_hashes.lock().unwrap().insert(h, r.clone());
                    r
                });
                match r {
                    Ok(()) => true,
                    Err(e) => {
                        note(&val_errors, normalize_val_err(&e), &job);
                        false
                    }
                }
            };

            if is_valid {
                val_ok.fetch_add(1, Ordering::Relaxed);
            } else {
                val_err.fetch_add(1, Ordering::Relaxed);
            }

            let mut sc = stage_counts.lock().unwrap();
            let entry = sc.entry(job.label).or_default();
            entry.0 += 1;
            entry.1 += 1;
            entry.2 += usize::from(is_valid);
        }
    });

    let elapsed = t0.elapsed().as_secs_f64();
    let tot = stages_total.load(Ordering::Relaxed);
    let tok = translate_ok.load(Ordering::Relaxed);
    let terr = translate_err.load(Ordering::Relaxed);
    let vok = val_ok.load(Ordering::Relaxed);
    let verr = val_err.load(Ordering::Relaxed);
    let unique_validated = validated_hashes.lock().unwrap().len();

    println!("\n=== CORPUS VALIDATION SUMMARY ({elapsed:.2}s) ===");
    println!("PSO directories scanned : {total_psos}");
    println!("Total shader stages     : {tot}");
    println!(
        "Translation             : {tok}/{tot} OK ({:.2}%), {terr} errors",
        100.0 * tok as f64 / tot.max(1) as f64
    );
    if !no_val {
        println!(
            "spirv-val (vulkan1.3)   : {vok}/{tot} OK ({:.2}%), {verr} errors ({unique_validated} unique binaries validated)",
            100.0 * vok as f64 / tot.max(1) as f64
        );
    }
    println!("\nPer stage:");
    for (st, (n, t, v)) in stage_counts.lock().unwrap().iter() {
        println!(
            "  {st:<5}: total={n:<6} translate={t:<6} ({:.2}%)  spirv-val={v:<6} ({:.2}%)",
            100.0 * *t as f64 / (*n).max(1) as f64,
            100.0 * *v as f64 / (*n).max(1) as f64
        );
    }

    println!("\nControl flow:");
    for ((st, plan), (n, ex)) in shapes.lock().unwrap().iter() {
        println!("  {st:<5} {plan:<28} {n:<6} [{ex}]");
    }

    print_errors("TRANSLATION ERRORS", &translate_errors);
    print_errors("SPIRV-VAL ERRORS", &val_errors);

    if terr > 0 || verr > 0 {
        std::process::exit(1);
    }
}

fn normalize_err(s: &str) -> String {
    if let Some(idx) = s.find(" at 0x")
        && let Some(colon) = s[idx..].find(": ")
    {
        return format!("{}{}", &s[..idx], &s[idx + colon..]);
    }
    s.to_string()
}

fn normalize_val_err(s: &str) -> String {
    let first_line = s.lines().next().unwrap_or(s);
    let mut out = String::with_capacity(first_line.len());
    let bytes = first_line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            out.push_str("%ID");
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
        } else if bytes[i] == b'[' {
            out.push('[');
            i += 1;
            while i < bytes.len() && bytes[i] != b']' {
                i += 1;
            }
        } else if bytes[i].is_ascii_digit() {
            out.push('#');
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}
