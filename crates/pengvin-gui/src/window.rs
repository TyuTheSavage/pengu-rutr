use slint::winit_030::WinitWindowAccessor;
use slint::{ComponentHandle, Weak};

pub fn minimize<T: ComponentHandle>(ui: Weak<T>) -> impl Fn() {
    move || {
        if let Some(ui) = ui.upgrade() {
            ui.window()
                .with_winit_window(|window| window.set_minimized(true));
        }
    }
}
