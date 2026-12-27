use ed25519_dalek::{Signature, VerifyingKey};

pub const RELEASE: u32 = 3;

static KEY: &[u8; 32] = include_bytes!("signer.pub");

pub fn release(program: &[u8]) -> Option<u32> {
    let (signed, signature) = program.split_last_chunk()?;
    VerifyingKey::from_bytes(KEY).ok()?.verify_strict(signed, &Signature::from_bytes(signature)).ok()?;
    signed.last_chunk().map(|release| u32::from_le_bytes(*release))
}
