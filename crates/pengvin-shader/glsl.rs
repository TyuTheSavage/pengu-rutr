use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

pub type Job<'a> = Box<dyn FnOnce() + Send + 'a>;

pub fn run(jobs: Vec<Job<'_>>) {
    let server = unsafe { jobserver::Client::from_env() };
    let jobs = Mutex::new(jobs.into_iter());
    let next = || jobs.lock().unwrap().next();
    std::thread::scope(|scope| {
        while let Some(job) = next() {
            let token = server
                .as_ref()
                .and_then(|server| server.try_acquire().ok().flatten());
            let Some(token) = token else {
                job();
                continue;
            };
            scope.spawn(move || {
                job();
                while let Some(job) = next() {
                    job();
                }
                drop(token);
            });
        }
    });
}

fn inputs(path: &Path, key: &mut String) {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    key.push_str(&text);
    for line in text.lines() {
        if let Some(name) = line
            .trim_start()
            .strip_prefix("#include")
            .and_then(|rest| rest.split('"').nth(1))
        {
            inputs(&path.parent().unwrap().join(name), key);
        }
    }
}

pub fn compile(name: &str, source: &str, args: &[&str], defines: &[&str]) -> Vec<u8> {
    let dir = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let raw = dir.join(format!("{name}.raw.spv"));
    let kept = dir.join(format!("{name}.key"));
    let mut key = format!("{args:?} {defines:?}\n");
    inputs(Path::new(source), &mut key);
    if std::fs::read_to_string(&kept).is_ok_and(|kept| kept == key)
        && let Ok(module) = std::fs::read(&raw)
    {
        return module;
    }
    let _ = std::fs::remove_file(&kept);
    let status = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3"])
        .args(args)
        .args(defines)
        .args([source, "-o"])
        .arg(&raw)
        .status()
        .expect("install glslangValidator (glslang-tools on Debian and Ubuntu, glslang on Arch and Fedora)");
    assert!(status.success(), "could not compile {source} ({name})");
    std::fs::write(kept, key).unwrap();
    std::fs::read(raw).unwrap()
}
