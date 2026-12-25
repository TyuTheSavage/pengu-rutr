use std::io;
use std::thread::JoinHandle;

/// Own TEB with its own `StackBase`/`StackLimit`: a thread on the parent's GS base would make MSVC's `__chkstk`
/// in a PE image probe the parent's stack limit down into its guard page.
pub(crate) fn spawn<F, T>(
    class: pengvin_linux::thread::Class,
    name: impl Into<String>,
    f: F,
) -> io::Result<JoinHandle<Result<T, u32>>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    pengvin_win32::thread::spawn_with_teb(class, &name.into(), 0, f)
}
