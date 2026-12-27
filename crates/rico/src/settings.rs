use std::fmt;

use pengvin_core::config::Installed;
use pengvin_core::paths::Place;
use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Debug, Clone)]
pub struct Settings {
    pub keyboard_mouse: bool,
    pub style: Style,
    pub key_binds: KeyBinds,
    pub mouse_tune: Option<Place>,
    pub mouse_invert_y: bool,
    pub rico: Rico,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Style {
    Rdr2,
    Gta,
}

pengvin_core::choices!(Style {
    Style::Rdr2 => "RDR2",
    Style::Gta => "GTA",
});

#[derive(Debug, Clone, PartialEq)]
pub enum KeyBinds {
    BuiltIn,
    File(Place),
    Keys(DeepBinds),
}

const BUILT_IN: &str = "built-in";

pengvin_core::choices!(open KeyBinds {
    KeyBinds::BuiltIn => "Built-in",
});

impl Serialize for KeyBinds {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::BuiltIn => serializer.serialize_str(BUILT_IN),
            Self::File(file) => file.serialize(serializer),
            Self::Keys(keys) => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("keys", &keys.spec)?;
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for KeyBinds {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Binds;

        impl<'de> Visitor<'de> for Binds {
            type Value = KeyBinds;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"built-in\", a key binds file, or { keys = \"Space=INPUT_JUMP;F=INPUT_ENTER\" }")
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<KeyBinds, E> {
                Ok(if text == BUILT_IN { KeyBinds::BuiltIn } else { KeyBinds::File(Place::new(text)) })
            }

            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<KeyBinds, M::Error> {
                let mut keys = None;
                while let Some(name) = map.next_key::<String>()? {
                    match name.as_str() {
                        "keys" => keys = Some(map.next_value::<String>()?),
                        other => return Err(de::Error::unknown_field(other, &["keys"])),
                    }
                }
                let spec = keys.ok_or_else(|| de::Error::missing_field("keys"))?;
                DeepBinds::parse(&spec).map(KeyBinds::Keys).map_err(de::Error::custom)
            }
        }

        deserializer.deserialize_any(Binds)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeepBinds {
    spec: String,
    pub(crate) keys: Vec<(u32, Vec<u32>)>,
    pub(crate) moves: [u32; 4],
    pub(crate) partial: u32,
}

impl DeepBinds {
    pub fn actions(&self) -> String {
        let mut text = String::new();
        for (key, actions) in self.spec.split(';').filter_map(|entry| entry.split_once('=')) {
            for action in actions.split(',').map(str::trim).filter(|name| !name.is_empty()) {
                if !action.starts_with("INPUT_")
                    && !action.starts_with("0x")
                    && crate::keyboard_events::movement(action).is_none()
                    && action != crate::keyboard_events::PARTIAL_PRESS.0
                {
                    text.push_str("INPUT_");
                }
                text.push_str(action);
                text.push_str(" = ");
                text.push_str(key.trim());
                text.push('\n');
            }
        }
        text
    }

    pub fn parse(spec: &str) -> Result<Self, String> {
        let (keys, moves, partial) = crate::keyboard_events::parse_deep_binds(spec)?;
        Ok(Self {
            spec: spec.to_owned(),
            keys,
            moves,
            partial,
        })
    }
}

pengvin_core::bounded!(
    pub struct SteerRamp(f32) = 0.0,
    ms if ms.is_finite() && ms >= 0.0,
    "milliseconds from 0"
);

pengvin_core::section! {
    pub struct Rico / RicoLayer {
        #[help = "Logs the input actions each screen reads. Pause lists them, Scroll Lock watches them, Insert watches the camera for 3 s."]
        pub listen: bool = false,
        #[help = "In play, the arrow keys press the d-pad instead of acting as keys. Menus are unchanged."]
        pub arrows_dpad: bool = true,
        #[help = "Milliseconds keyboard steering takes from 28% to full lock; 0 is off. With a ramp, steering stays near its first steps."]
        pub steer_ramp_ms: SteerRamp = SteerRamp::default(),
        #[help = "In menus, moving the mouse steps the selection like d-pad presses. Always on when Keyboard and Mouse is off."]
        pub menu_mouse_step: bool = false,
    }
}

static SETTINGS: Installed<Settings> = Installed::new();

pub fn install(settings: Settings) {
    SETTINGS.install(settings);
}

pub fn settings() -> &'static Settings {
    SETTINGS.get()
}
