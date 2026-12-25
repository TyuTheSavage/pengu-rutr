fn textures(
    runner: &Runner,
    side: usize,
) -> Result<(Vec<NativeImage>, [[u32; 8]; 5], [[u32; 4]; 2])> {
    let ctx = runner.context();
    let mut textures = Vec::new();
    let mut table = [[0; 8]; 5];
    for (i, slot) in table.iter_mut().enumerate() {
        let layers = if i == 4 { 4 } else { 1 };
        let mips = if i == 3 { 5 } else { 1 };
        let desc = NativeImageDesc::tex2d_array(28, side as u32, side as u32, layers, mips);
        let mut bytes = Vec::new();
        for mip in 0..mips {
            for layer in 0..layers {
                for y in 0..(side >> mip) {
                    for x in 0..(side >> mip) {
                        let a = if (x + y + i + layer as usize) % 3 == 0 {
                            255
                        } else if x % 4 == 0 {
                            0
                        } else {
                            87
                        };
                        let rgba = [
                            (19 * x + 7 * y + 13 * i + 31) as u8,
                            (101 + 7 * x + 5 * y + 41 * i) as u8,
                            (131 + 5 * y + layer as usize * 5 + 13 * i + 11 * mip as usize) as u8,
                            a,
                        ];
                        bytes.extend(rgba);
                    }
                }
            }
        }
        let image = runner.texture(desc, &bytes)?;
        let t = ctx.sampled_image_tsharp(image.default_view, SAMPLED);
        *slot = t;
        assert_ne!(t, [0; 8]);
        textures.push(image);
    }
    assert_ne!(
        HostGfx::Gfx12.host_tsharp(table[3]),
        table[3],
        "mipped descriptor must exercise GFX12 packing"
    );
    let linear = SamplerDesc::default();
    let nearest = SamplerDesc {
        mag_filter: 0,
        min_filter: 0,
        mipmap_mode: 0,
        address_u: 2,
        address_v: 2,
        address_w: 2,
        ..linear
    };
    let samplers = [
        ctx.sampler_ssharp(&linear)?.1,
        ctx.sampler_ssharp(&nearest)?.1,
    ];
    assert_ne!(samplers[0], samplers[1]);
    Ok((textures, table, samplers))
}
struct Input {
    _textures: Vec<NativeImage>,
    memory: Vec<u8>,
    sets: Vec<Vec<Push>>,
}
impl Input {
    fn new(r: Option<&Runner>) -> Result<Self> {
        let mut images = Vec::new();
        let mut memory = Vec::new();
        let mut sets = Vec::new();
        for (tex, views) in [(16, &[0][..]), (256, &[64, 128, 256][..])] {
            let (held, table, samplers) = match r {
                Some(r) => textures(r, tex)?,
                None => (vec![], [[0; 8]; 5], [[0; 4]; 2]),
            };
            images.extend(held);
            for &size in views {
                let origin = BASE + memory.len() as u32;
                let (mut bytes, mut pushes) = scene::build(origin, &table, &samplers);
                scene::check(origin, &bytes, &pushes);
                if size != 0 {
                    scene::dense(&mut bytes, &mut pushes, size)
                }
                memory.extend(bytes);
                sets.push(pushes);
            }
        }
        if let Some(r) = r {
            r.place(&[(BASE as u64, memory.clone())])?;
        }
        Ok(Self {
            _textures: images,
            memory,
            sets,
        })
    }
    fn restore(&self) {
        let mapped =
            unsafe { std::slice::from_raw_parts_mut(BASE as usize as *mut u8, self.memory.len()) };
        let same = mapped == self.memory;
        mapped.copy_from_slice(&self.memory);
        assert!(same, "read-only input modified during render");
    }
}
#[derive(Clone, Copy)]
struct Tile {
    x: usize,
    y: usize,
    size: usize,
    id: usize,
    push: Push,
}
fn exact(label: &str, width: usize, a: &Frame, b: &Frame) -> Result<()> {
    assert_eq!((a.len(), b.len()), (7, 7));
    for k in 0..7 {
        assert_eq!(a[k].len(), width * width * 4);
        assert_eq!(a[k].len(), b[k].len());
        if a[k] != b[k] {
            let i = a[k].iter().zip(&b[k]).position(|(x, y)| x != y).unwrap() / 4;
            let at = 4 * i..4 * i + 4;
            return Err(format!(
                "{label} plane={k} x={} y={} a={:02x?} b={:02x?}",
                i % width,
                i / width,
                &a[k][at.clone()],
                &b[k][at]
            )
            .into());
        }
    }
    Ok(())
}
fn stencil(z:&[u8],st:&[u8])->Result<()> {
 assert_eq!(z.len(),st.len()*4);
 for (i,(d,&v)) in z.chunks_exact(4).zip(st).enumerate(){let want=if d==[0;4] {90}else{0};if v!=want{return Err(format!("stencil pixel {i}: {v:02x} != {want:02x}").into())}}
 Ok(())
}
fn smoke(r: &Runner, canvas: &Canvas, pipes: &Pipes, input: &Input) -> Result<()> {
    for id in 0..pipes.len() {
        let mut report = compare::Report::new(false);
        let mut control = None;
        let push = &input.sets[0];
        for (case, mask) in (0..CASES.len())
            .map(|c| (c, 0))
            .chain(MASKS.map(|m| (15, m)))
        {
            let mut words = push[case];
            words[HIDDEN] = mask;
            let call = [Tile {
                x: 0,
                y: 0,
                size: SIDE,
                id,
                push: words,
            }];
            let draw = |arm| r.render(pipes, canvas, &call, &[arm], 0, true).map(|o| o.1);
            let a = draw(0)?;
            report.oracle(case, mask, &a)?;
            let b = draw(1)?;
            exact("materials",SIDE,&a,&b)?;report.compare(case, "NT/NN", &a, &b, false);
            if case == 15 && mask == 0 {
                control = Some(b)
            }
            if mask == 1 {
                let wrong = control.take().unwrap();
                assert!(a[6] != wrong[6] && a[0] != wrong[0]);
                assert!(exact("negative mask", SIDE, &a, &wrong).is_err());
                let mut bit = a.clone();
                bit[5][3] ^= 1;
                assert!(exact("negative rt5", SIDE, &a, &bit).is_err());
                for i in 0..7 {let mut bad=a.clone();bad[i][0]^=1;assert!(exact("flipped",SIDE,&a,&bad).is_err());}
                let mut bytes:Vec<u8>=a[6].chunks_exact(4).map(|d|if d==[0;4]{90}else{0}).collect();assert!(bytes.contains(&90)&&bytes.contains(&0));stencil(&a[6],&bytes)?;bytes[17]^=1;assert!(stencil(&a[6],&bytes).is_err());
                println!("negative shader={id} ignored_mask=detected rt0-5+depth+stencil_bit=detected");
            }
        }
        assert!(report.finish(id == 1));
        for mask in 0..16u32 {
            let mut words=push[15];words[HIDDEN]=mask;
            let tile=[Tile{x:0,y:0,size:SIDE,id,push:words}];
            let draw=|arm|r.render(pipes,canvas,&tile,&[arm],0,true).map(|a|a.1);
            let a=draw(0)?;compare::coverage(&a[6],mask)?;
            let b=draw(1)?;exact("all masks",SIDE,&a,&b)?;
        }
        println!("all masks id={id} matched");
    }
    Ok(())
}
