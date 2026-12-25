pub const EDGE_NAMES: [&str; 16] = [
    "constant", "gradient", "emissive", "emissive-gradient",
    "world", "normal", "split-layers", "projection-edge",
    "upper-only", "lower-only", "same-index", "same-view",
    "sentinels", "gates", "one-bone", "four-bones",
];

pub fn edge(data: &mut [u8], source: Push, skin: bool) -> [Push; 16] {
    assert_eq!(data.len(), 16 * STRIDE);
    assert_eq!(source[8], BASE + (15*STRIDE) as u32);
    let original = data[15*STRIDE..].to_vec();
    let weights = [
        [1,2,123,129], [1,2,123,129], [1,2,123,129], [1,2,123,129],
        [0,255,0,0], [127,128,0,0], [128,127,0,0], [1,126,128,0],
        [128,1,126,0], [125,3,127,0], [31,64,32,128], [31,64,32,128],
        [1,127,127,0], [0,127,128,0], [255,0,0,0], [125,2,1,127],
    ];
    let result = std::array::from_fn(|i| {
        let mut p=source;
        let b=&mut data[i*STRIDE..(i+1)*STRIDE];
        b.copy_from_slice(&original);
        let delta=((15-i)*STRIDE) as u32;
        for slot in [8,9,10,11,15,16] {p[slot]-=delta;}
        for off in (0..3*4096).step_by(32) {
            let at=u32::from_le_bytes(b[off..off+4].try_into().unwrap());
            assert!((source[8]..source[8]+STRIDE as u32).contains(&at));
            w(b,off,at-delta);
        }
        assert_eq!(p[11]-p[8],VERTEX as u32);
        if skin {
            let blend: [u8;4] = weights[i];
            let wide=matches!(i,4|6|8|9|12|13|14|15);
            let remap=matches!(i,5|8|10|11|12|13);
            assert_eq!(blend.iter().map(|&v| v as f32 / 255.).sum::<f32>(),1.0);
            assert_eq!(blend.iter().map(|&v| v as f32 * (1./255.)).sum::<f32>(),1.0);
            w(b,VERTEX+24,(128<<7)|6);
            w(b,VERTEX+32,(132<<7)|if wide {0} else {5});
            w(b,VERTEX+128,u32::from_le_bytes(blend));
            let index=if wide {0x00010000} else {0x01000100};
            words(b,VERTEX+132,&[index,index]);
            if remap {
                w(b,POSE+84,15);
                w(b,POSE+116,0x300);
                words(b,MATERIAL+0x300,&[0,1]);
            }
            floats(b,BONE+144+12,&[0.25]);
            floats(b,BONE+144+28,&[-0.125]);
        }
        let projection=match i {4=>0.,5=>1.,6=>0.5,7=>f32::from_bits(0x3effffff),_=>0.3125};
        floats(b,STYLE+56,&[if i<4 {0.}else{0.25},projection,0.375,0.5,0.125]);
        if i>=4 {
            for g in 0..6 {
                floats(b,STYLE+100+4*g,&[if i==13 {1.5}else{1.}]);
                floats(b,STYLE+128+4*g,&[if i==13 {0.625}else{0.}]);
                w(b,STYLE+156+4*g,u32::from((g&1)==1));
            }
        }
        if i==13 {w(b,PARTS+1024,3);}
        floats(b,PLATE+4,&[1.5]);
        if i<4 {w(b,STYLE+936,0);floats(b,STYLE+100,&[1.]);}
        for k in 0..17usize {
            let mat=LOOKUP+228*k;
            let flags=match i {
                0=>0x08000000,1=>0x18000000,2=>0x28000000,3=>0x38000000,
                4=>0x18000480,5=>0x18000440,6=>0x70000580,7=>0x18000510,
                8=>0x10000540,9=>0x38000080,10|11=>0x18000480,12=>0x58000510,
                13=>0x38002580,_=>0x18000400,
            };
            w(b,PAINT+100*k+48,flags);
            w(b,mat+8,0x00fd8080);
            w(b,mat+84,0x38003800);
            w(b,mat+20,((k%4) as u32)<<8 | (k*13) as u32);
            if i>=4 {
                w(b,mat+12,0x34003a00);
                w(b,mat+88,0x34003800);
                w(b,mat+164,if k%2==0 {0x3c003800}else{0x3c00b800});
                w(b,mat+72,0x9ccfbd57);
                if i==13 && k%3==0 {w(b,mat+16,0);}
                w(b,mat+44,((k%4) as u32)<<24 | 0x3800);
            } else {
                w(b,mat+72,0xd0000000);
            }
            for stop in 0..3 {
                let at=mat+stop*76;
                w(b,at+4,[0x00141ce0,0x00d01040,0x0010f014][stop]);
                if i>=4 {
                    w(b,at+24,[0xfa03792a,0xac7702f0,0x8014e542][stop]);
                    w(b,at+32,[0x00409a37,0,0x00217c51][stop]);
                    w(b,at+60,[0x0806342c,0x01703301,0x00154a28][stop]);
                    w(b,at+64,[0x2c170a32,0x4a3a0f24,0x3b1c3821][stop]);
                    w(b,at+68,[0x41403a64,0x00293c67,0x003d1a78][stop]);
                }
            }
            assert!(mat+228<=LOOKUP+4096);
        }
        if i>=4 {
            descriptor(b,MODEL+128,p[8],0x27000,4096);
            floats(b,0x27000,&[0.125,-0.125,0.0625]);
            floats(b,STYLE+212,&[if i==7 {-0.75}else{0.625}]);
            for k in 0..4 {
                let tag=match i {
                    8=>1+k,9=>(1+k)<<8,12=>0,6|7|13=>(1+k)|((1+(k+1)%4)<<8),_=>0x101*(1+k),
                };
                w(b,DETAIL+16*k+12,tag as u32);
                let layer=DECAL+(4+k)*64;
                let uv=(1+k%3) as u32;
                w(b,layer,uv | (((uv%3)+1)<<8));
                if i==7 {words(b,layer+4,&[0,0x3c00,0x3c000000]);}
                words(b,layer+16,&[0xffff,0x5555,0xaaaa5555,0x3333ffff]);
                let ids=match i {10=>[3,3,3],11=>[3,7,11],_=>[1+(k as u32)%3,3,1+((k+1)as u32)%3]};
                words(b,layer+36,&ids);
                floats(b,layer+48,&[0.8125,1.25,0.75]);
                for slot in ids {assert!(slot<512 && slot!=8);}
            }
        }
        p
    });
    for (a,c) in [(0,1),(2,3),(10,11),(14,15)] {
        let first=&data[a*STRIDE..(a+1)*STRIDE];
        let second=&data[c*STRIDE..(c+1)*STRIDE];
        for off in SAMPLERS..STRIDE {
            if first[off]==second[off] {continue;}
            match a {
                0|2=>assert!(off>=PAINT && off<PAINT+1700 && (off-PAINT)%100==51 && first[off]^second[off]==0x10),
                10=>assert!(off>=DECAL+256 && off<DECAL+512 && matches!((off-DECAL)%64,40|44)),
                14=>assert!(skin && (VERTEX+128..VERTEX+132).contains(&off)),
                _=>unreachable!(),
            }
        }
    }
    for (a,c) in [(0,2),(1,3)] {
        let first=&data[a*STRIDE..(a+1)*STRIDE];
        let second=&data[c*STRIDE..(c+1)*STRIDE];
        for off in SAMPLERS..STRIDE {
            if first[off]!=second[off] {
                assert!(off>=PAINT && off<PAINT+1700 && (off-PAINT)%100==51 && first[off]^second[off]==0x20);
            }
        }
    }
    result
}

pub fn change_bias(data:&mut [u8], value:f32) {
    for k in [10,11] {floats(data,k*STRIDE+STYLE+212,&[value]);}
}
