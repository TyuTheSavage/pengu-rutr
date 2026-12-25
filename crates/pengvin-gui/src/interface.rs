use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use i_slint_core::InternalToken;
use i_slint_core::window::WindowInner;
use slint::{ComponentHandle, PlatformError};
use slint_interpreter::CompilationResult;
pub use slint_interpreter::{ComponentInstance, Value};

const INTERFACE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/interface"));
const FONTS: &[&[u8]] = include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

thread_local! {
    static COMPILED: CompilationResult = {
        let unit = i_slint_compiler::llr::serialize::from_bytes(INTERFACE).expect("the interface this build wrote");
        CompilationResult::from_compilation_unit(unit, [], InternalToken)
    };
}

#[derive(Default)]
pub struct Compiler;

impl Compiler {
    pub fn set_include_paths(&mut self, _: Vec<PathBuf>) {}
    pub fn set_library_paths(&mut self, _: std::collections::HashMap<String, PathBuf>) {}
    pub fn set_style(&mut self, _: String) {}
}

pub struct LiveReloadingComponent(ComponentInstance);

impl LiveReloadingComponent {
    pub fn new(
        _: impl FnOnce() -> Compiler,
        _: PathBuf,
        name: Option<String>,
    ) -> Result<Rc<RefCell<Self>>, PlatformError> {
        let name = name.expect("a window's name");
        let definition = COMPILED
            .with(|compiled| compiled.component(&name))
            .expect("a window of the interface");
        let instance = definition.create()?;
        let window = WindowInner::from_pub(instance.window()).window_adapter();
        for font in FONTS {
            window
                .renderer()
                .register_font_from_memory(font)
                .map_err(|why| PlatformError::Other(why.to_string()))?;
        }
        Ok(Rc::new(RefCell::new(Self(instance))))
    }

    pub fn instance(&self) -> &ComponentInstance {
        &self.0
    }

    pub fn get_property(&self, name: &str) -> Value {
        self.0
            .get_property(name)
            .unwrap_or_else(|why| panic!("{name}: {why}"))
    }

    pub fn set_property(&self, name: &str, value: Value) {
        self.0
            .set_property(name, value)
            .unwrap_or_else(|why| panic!("{name}: {why}"));
    }

    pub fn invoke(&self, name: &str, arguments: &[Value]) -> Value {
        self.0
            .invoke(name, arguments)
            .unwrap_or_else(|why| panic!("{name}: {why}"))
    }

    pub fn set_callback(&self, name: &str, callback: Rc<dyn Fn(&[Value]) -> Value>) {
        self.0
            .set_callback(name, move |arguments| callback(arguments))
            .unwrap_or_else(|why| panic!("{name}: {why}"));
    }

    pub fn get_global_property(&self, global: &str, name: &str) -> Value {
        self.0
            .get_global_property(global, name)
            .unwrap_or_else(|why| panic!("{global}.{name}: {why}"))
    }

    pub fn set_global_property(&self, global: &str, name: &str, value: Value) {
        self.0
            .set_global_property(global, name, value)
            .unwrap_or_else(|why| panic!("{global}.{name}: {why}"));
    }

    pub fn invoke_global(&self, global: &str, name: &str, arguments: &[Value]) -> Value {
        self.0
            .invoke_global(global, name, arguments)
            .unwrap_or_else(|why| panic!("{global}.{name}: {why}"))
    }

    pub fn set_global_callback(
        &self,
        global: &str,
        name: &str,
        callback: Rc<dyn Fn(&[Value]) -> Value>,
    ) {
        self.0
            .set_global_callback(global, name, move |arguments| callback(arguments))
            .unwrap_or_else(|why| panic!("{global}.{name}: {why}"));
    }
}
