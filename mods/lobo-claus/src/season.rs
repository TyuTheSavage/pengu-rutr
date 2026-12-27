//! He is a Christmas guest: from the first day of 2027 on, by the date where the player lives, he does not come any more.

/// The first day without him: year, month and day.
const OVER: (i32, i32, i32) = (2027, 1, 1);

/// The date on the player's clock. Nothing where it cannot be told.
fn today() -> Option<(i32, i32, i32)> {
    // SAFETY: `time` takes no place to write to, and `localtime_r` writes to the one that is given.
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut day: libc::tm = std::mem::zeroed();
        (!libc::localtime_r(&raw const now, &raw mut day).is_null()).then_some((
            day.tm_year + 1900,
            day.tm_mon + 1,
            day.tm_mday,
        ))
    }
}

pub fn is_over() -> bool {
    today().is_none_or(|today| today >= OVER)
}
