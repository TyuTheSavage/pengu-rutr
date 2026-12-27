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

pub fn fit_monitor<T: ComponentHandle>(ui: &T) {
    let overflows = ui.window().with_winit_window(|window| {
        let size = window.inner_size();
        let monitors: Vec<_> = window
            .current_monitor()
            .map_or_else(|| window.available_monitors().collect(), |monitor| vec![monitor])
            .into_iter()
            .map(|monitor| monitor.size())
            .filter(|monitor| monitor.width > 0 && monitor.height > 0)
            .collect();
        !monitors.is_empty()
            && monitors
                .iter()
                .all(|monitor| size.width > monitor.width || size.height + monitor.height / 16 > monitor.height)
    });
    if overflows == Some(true) {
        ui.window().set_maximized(true);
    }
}
