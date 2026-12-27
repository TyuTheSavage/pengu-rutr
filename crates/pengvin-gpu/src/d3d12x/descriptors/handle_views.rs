
pub(crate) mod card;
pub(crate) mod native;
#[cfg(test)]
mod card_tests;
pub(crate) mod seam;

use crate::d3d12x::streamed_textures::handles::{HANDLE, is_handle, parts};
use crate::d3d12x::textures::ImageViewKey;
use crate::d3d12x::views;
use crate::resource::ResourceDesc;

pub(crate) const TITLE_SPACE: u64 = 1 << 37;

const _: () = assert!(HANDLE >= TITLE_SPACE && HANDLE.is_power_of_two());

const BUFFER: u32 = 1;

#[derive(Clone, Copy, Debug)]
pub(crate) struct HandleView {
    pub handle: u64,
    pub key: ImageViewKey,
    #[cfg(test)]
    pub levels: u32,
    pub desc: ResourceDesc,
}

impl HandleView {
    fn extent(&self) -> [u32; 3] {
        [self.desc.width.min(u64::from(u32::MAX)) as u32, self.desc.height, self.desc.depth_or_array_size.into()]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    Shape,
    Buffer,
    Storage,
    Samples,
    Levels,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Decoded {
    Address,
    Handle(HandleView),
    Refused(Refused),
}

pub(crate) fn decode(resource: &[u32; 14], view: &[u32; 16], uav: bool) -> Decoded {
    if !is_handle(u64::from(view[10]) | u64::from(view[11]) << 32) {
        return Decoded::Address;
    }
    let (address, desc, words) = views::placed_parts(resource, view);
    match parts(address) {
        Some((_, generation)) if generation != 0 => {}
        _ => return Decoded::Refused(Refused::Shape),
    }
    if desc.dimension == BUFFER {
        return Decoded::Refused(Refused::Buffer);
    }
    if uav {
        return Decoded::Refused(Refused::Storage);
    }
    if desc.sample_count != 1 {
        return Decoded::Refused(Refused::Samples);
    }
    let levels = views::total_mips(&desc);
    match views::build_image_view_key(&desc, Some(&words), false) {
        Some(key) if key.base_mip < levels => Decoded::Handle(HandleView {
            handle: address,
            key,
            #[cfg(test)]
            levels,
            desc,
        }),
        _ => Decoded::Refused(Refused::Levels),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(format: u32, width: u32, height: u32, layers: u16, levels: u16) -> [u32; 14] {
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0x1_0000,
            width: u64::from(width),
            height,
            depth_or_array_size: layers,
            mip_levels: levels,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let mut words = [0u32; 14];
        // SAFETY: 56 bytes of a plain description into 56 bytes.
        unsafe {
            words
                .as_mut_ptr()
                .cast::<ResourceDesc>()
                .write_unaligned(desc)
        };
        words
    }

    fn record(words: &[u32], address: u64) -> [u32; 16] {
        let mut out = [0u32; 16];
        out[..words.len()].copy_from_slice(words);
        out[10] = address as u32;
        out[11] = (address >> 32) as u32;
        out[15] = 3;
        out
    }

    fn view_2d(first: u32, count: u32, clamp: f32, address: u64) -> [u32; 16] {
        record(
            &[71, 4, 0x1688, 0, first, count, 0, clamp.to_bits()],
            address,
        )
    }

    fn handle(index: u32, generation: u16) -> u64 {
        HANDLE | u64::from(generation) << 24 | u64::from(index)
    }

    fn handle_view(decoded: Decoded) -> HandleView {
        match decoded {
            Decoded::Handle(v) => v,
            other => panic!("not a view of a handle: {other:?}"),
        }
    }

    #[test]
    fn a_resident_view_names_the_handle_and_its_levels_from_the_first_resident() {
        let tex = texture(71, 2048, 2048, 1, 12);
        let h = handle(7, 3);
        let v = handle_view(decode(&tex, &view_2d(4, u32::MAX, 0.0, h), false));
        assert_eq!((v.handle, v.levels, v.shows()), (h, 12, (4, 12)));
        assert_eq!(
            (v.key.dxgi_format, v.key.view_type, v.key.min_lod),
            (71, 1, 0)
        );
        assert_eq!((v.key.base_layer, v.key.layer_count), (0, 1));
        let v = handle_view(decode(&tex, &view_2d(11, u32::MAX, 0.0, h), false));
        assert_eq!(v.shows(), (11, 12));
    }

    impl HandleView {
        fn shows(&self) -> (u32, u32) {
            (
                self.key.base_mip,
                self.key.base_mip.saturating_add(self.key.mip_count),
            )
        }
    }
}
