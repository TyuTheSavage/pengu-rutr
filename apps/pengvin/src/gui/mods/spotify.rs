//! Embedded Spotify Radio setup and controls, shared by its offer and installed package.
pub(super) const ID: &str = "spotify-radio";
pub(super) const README: &str = "\
Keep Spotify running in the background. Spotify Radio temporarily redirects its PipeWire audio into a private capture stream and plays it through the title's radio.

With Spotify selected and the radio wheel open:

| Action | Keyboard | Xbox | PlayStation |
| --- | --- | --- | --- |
| Previous track | J | X | Square |
| Next track | L | B | Circle |
";
