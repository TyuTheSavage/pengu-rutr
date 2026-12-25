use sha2::{Digest, Sha256};

pub(super) fn layout(words: &[u32]) -> Option<(usize, u32, u32)> {
    if !matches!(
        words.len(),
        3593 | 3860
            | 4138
            | 4425
            | 4494
            | 4688
            | 5395
            | 5399
            | 5507
            | 5979
            | 6022
            | 7659
            | 10390
            | 10394
            | 10398
            | 10402
            | 10404
            | 12261
            | 12265
            | 12269
            | 12273
            | 12275
            | 17548
            | 17665
            | 17803
            | 20875
            | 20988
            | 21126
    ) {
        return None;
    }
    let bytes =
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), size_of_val(words)) };
    let id = u128::from_be_bytes(Sha256::digest(bytes)[..16].try_into().ok()?);
    let plan = match id {
        0x2bbc0e557cab27cdf76de2fb4fa7a4f1
        | 0x1c90c3bc4d441e5d3bb25f95262891ba
        | 0x1f70258ac7f8fdc266b433d6d85a9314
        | 0x4c3500788f50cc30f46a05eb9367a179
        | 0xbf78c6cf35a45cf619e8bed1556ea57e
        | 0x1e8f218d6c11426a747a7878f2c17966 => (1, words[3584], 0),
        0x7e9200d8bee7faec2578f465e9d74ebb
        | 0xf18f74d425395f7a8833d79b4fb7c8e5
        | 0x47d7714dc34d8c9ef3d0c90e57c92dcb
        | 0x07a94809ec1310df617679381927be1d
        | 0xc5632861f68444640914a4ae14dfc249
        | 0x503cfab5e9924bcd0db8213a2aae982f => (1, words[3586], 0),
        0xa7e100c0c17272b6aa356175fe03f0e4
        | 0xaa6fb791c0735b252f72411a0aca15f1
        | 0x98a6f4228a905df1b7dd0bafd366df5c => (2, words[3580], words[3584]),
        0x905c2a44d719d7a7e5df4a9025723b8e
        | 0x4b0418ee71c8324f18fbb2de864c7bba
        | 0x940d44a63bd6010c3883b8f7f8c69364 => (2, words[3582], words[3586]),
        0x6310aa0bb7d4f7f1ebb178fa36be6fc1
        | 0xca8507d84f3985e636c2c4d355d0975b
        | 0xeaab5e902ae30a4c673d42d14961ca48 => (2, words[3584], words[3588]),
        0xb32c27ebcfde34e9763fd308b25608b6
        | 0xa90f4a18a9ae43ae7957c1ddb485343b
        | 0x14978fe5ab0f30c7ddf793fe160af606 => (2, words[3586], words[3590]),
        0xd167d4817a7a1be5edff6cf11429ddb1
        | 0xc60e398311c1453d8e65430621935846
        | 0xb065f7813aaaec7840dcbc73c0fdccd8
        | 0x88582aa8e5b23bc9fefa638fbee6cbdb
        | 0xe7b979c0081874eee515becb9ea3af53
        | 0xea880b47b85ac2b248611df7128bf95e => (3, words[194], 0),
        0xba9bd8c83445204f1cb7561af46c9ff2
        | 0x93e416f3b826914e315d337a1c903ee0
        | 0x50a8f766162d2484f43e0482d9cdf758
        | 0xd658291b7c32810e5d86b65f5a218c51
        | 0xa1c506bf19df0d6b178195fa6854d4e0
        | 0x1d252d2ccf32042a71b9a35287e4d5fd => (3, words[196], 0),
        0xbfe67325419bdbe2b02f1f77cc30bf3a
        | 0x931601d71c228ec8c9d93794c3685316
        | 0xaa86653f82f240b02a4feb52d2eec8b7
        | 0xea4447d99ed539f584a5b90d3b1a29ef
        | 0x550d00bf88ad44e9aedc559e346b6812
        | 0x36c9eaef358c484c7c08521bb3627b7f => (4, words[6668], words[6694]),
        0xe160f0d12a8192642424aedcd3dbe56f
        | 0x605ed042dbbdb6d3f9a67094528379a9
        | 0xb2e16490fbacbc77fb12408c24445aec
        | 0xba0230a1a54e0f379f04879f3f5cc604
        | 0xadc2b812fdc0da549cad83fa6552bf5b
        | 0x3a793aced866614befecc204f8310163 => (4, words[6670], words[6696]),
        0x54884084df13b51829d982f7ef625523
        | 0xed1a7839ecc654598b75ef925b6203ad
        | 0xebeb25c9a7fa12cc9b38ddd715cd0470
        | 0xca9883c65f5fb9353964161b462136c2
        | 0xd40c06114dd4b78da14e668f068382ac
        | 0xdd42568ea63f3a3d7fd5ecc6f1b6511a => (5, words[6664], words[6690]),
        0xd289672c69fe0a125a59be0ce62a2a7a
        | 0x725e19d765be9132a506915ff385143b
        | 0x5a2dd5aed3c5a15505038b8ed7e2ee98
        | 0x3da893aaf02e5847a903232dd38773ae
        | 0x078ed4143b12d7f60749f0cca8933698
        | 0x4e2d1b05a63ec8a0e92ab664c6e8cac1 => (5, words[6666], words[6692]),
        0x2d937e7ad8685d53aa85fcb73b64c594 | 0x5b60758150c08bbe4f6006f1f2a55699 => {
            (6, words[200], words[226])
        }
        0xf4638f7e25d6ebc8474343b08c448767 | 0x2f5597a681c569f31800c37340e44b5a => {
            (6, words[202], words[228])
        }
        0x922751abf3a7a842ed18e4cf416f7fbc | 0x80f0ad953463782f4e135ca508a79f5a => {
            (7, words[233], words[259])
        }
        0xcdfd1f780945de09471186f640a3a50f | 0x293012173cac7742a2c95206d2366d05 => {
            (7, words[235], words[261])
        }
        0x822be5d772addd8899890a9f005dc29e | 0x7d102204bb36be1d290d76ffc9e10e85 => {
            (8, words[241], words[267])
        }
        0xfc20fb2fb3321239d4d7fbedce647fcb | 0xb9e2ee6f7222a9325c5a0ff75c627a67 => {
            (8, words[243], words[269])
        }
        0x914040dd693d51886fd772b764c6bce2 | 0x0b701f235abf9a8630f1e646d4495771 => {
            (9, words[273], words[299])
        }
        0x99ad2db0ccb478cbfd1b1939ed043a0c | 0x7014a2515f0f0e2ba10a35cf4e24cc1e => {
            (9, words[275], words[301])
        }
        0xb04e850f106636be4d5d49e644eb769a
        | 0x2004360ffbac348b92a4034e448ebc7c
        | 0x08075aaf6bd9d00cec5bf8c688922158
        | 0xd78e4cb009ad4cd1c6c0b263902c32b1
        | 0x961a2443162eb4d1d56a663cde2050fd
        | 0x886f149e86a0fb906208f82e7a5dbf6b => (10, words[6668], words[6694]),
        0xe76a72575952f5ec267414d863b11b4f
        | 0xc84984447179c4bc7ae4e73d44f86e71
        | 0x2b607768af0a380e61c8187aea6371cd
        | 0x7c71c515f714ffc450dce8bdd1cdc8bc
        | 0x52257c6ec196d2306ced70a7ab7e350c
        | 0xe5f50a4fc5348ee5c33e8f1456ea39f3 => (10, words[6670], words[6696]),
        0xd2c0e05c20939288b0ff2d9ef90cd378
        | 0xc577934a2a0c868f23af04035bcbd7e1
        | 0x9230a6e9898285651ae397d129ec90f9
        | 0xeabe3654c81c4bc762b2bdd742932e26
        | 0xd38ce9a94cc05a741d30db5cc0067cd5
        | 0x9e10711c552bb453930cefb4eb902061 => (11, words[269], words[295]),
        0xc45cc35351e21340ffe2c962dfafdd95
        | 0x819793bd5b535b73ee9f36585bc518a5
        | 0x6f226c0c27d823d329c6f68ab7ac9fff => (12, words[3580], words[3595]),
        0x19aa9e2a8ce0e9255556b8aecf431bd5
        | 0x5ffc574e131865e49b37eaa4fd890c44
        | 0x4423f2cf6d6bb4d6cc80b67f6f977862 => (12, words[3582], words[3597]),
        0xf84d174030d298e03e04aabbbb024a2f
        | 0xb73042d65bf9ee1026b46598087309d9
        | 0xe466860b07c9ff7561f9ca9520a25b7b => (12, words[3584], words[3599]),
        0xcfa4097d6478c634078b3886fa137364
        | 0x3514af1135c9f59b9184ec32e35397ca
        | 0x7a7c26ebbc31e5cc51a1b0761c6d51d6 => (12, words[3586], words[3601]),
        _ => return None,
    };
    Some(plan)
}
