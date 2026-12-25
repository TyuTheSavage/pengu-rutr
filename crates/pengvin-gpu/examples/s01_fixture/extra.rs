fn edge_cases(r:&Runner, canvas:&Canvas, pipes:&Pipes, input:&Input, skinned:bool)->Result<()> {
    let mut cases=input.memory[..16*scene::STRIDE].to_vec();
    let pushes=scene::edge(&mut cases,input.sets[0][15],skinned);
    let dest=unsafe {std::slice::from_raw_parts_mut(BASE as usize as *mut u8,cases.len())};
    assert_eq!(dest.len(),cases.len());
    assert!(dest==&input.memory[..cases.len()]);
    dest.copy_from_slice(&cases);
    let mut run=||->Result<()> {
        let width=4*SIDE;
        let tile_plane=|f:&Frame, plane:usize,k:usize| -> Vec<u8> {
            let x=(k%4)*SIDE;
            let y=(k/4)*SIDE;
            (y..y+SIDE).flat_map(|row|f[plane][4*(row*width+x)..4*(row*width+x+SIDE)].iter().copied()).collect()
        };
        for id in 0..pipes.len() {
            let mut anchor=None;
            for round in 0..=18usize {
                if round==18 {scene::change_bias(dest,3.875);}
                let indices:[usize;16]=std::array::from_fn(|k| match round {16=>k^1,17 if k<4=>k^2,_=>k});
                let calls:Vec<_>=indices.iter().enumerate().map(|(k,&i)| {
                    let mut push=pushes[i];
                    push[HIDDEN]=if round==0||round>=16 {0} else {1+((round-1+k)%15) as u32};
                    Tile{x:(k%4)*SIDE,y:(k/4)*SIDE,size:SIDE,id,push}
                }).collect();
                let draw=|arm|r.render(pipes,canvas,&calls,&[arm],0,true).map(|o|o.1);
                let a=draw(0)?;
                let b=draw(1)?;
                let name=format!("edge skinned={skinned} id={id} round={round}");
                for (k,t) in calls.iter().enumerate() {
                    let m=t.push[HIDDEN];
                    compare::coverage(&tile_plane(&a,6,k),m).map_err(|e|format!("{name} {} mask={m:x}: {e}",scene::EDGE_NAMES[indices[k]]))?;
                }
                if let Err(e)=exact(&name,width,&a,&b) {
                    for k in 0..16 {
                        let extract=|frame:&Frame| (0..7).map(|p|tile_plane(frame,p,k)).collect::<Frame>();
                        let aa=extract(&a);let bb=extract(&b);
                        let info=format!("{name} case={} mask={:x}",scene::EDGE_NAMES[indices[k]],calls[k].push[HIDDEN]);
                        if aa!=bb {exact(&info,SIDE,&aa,&bb)?;}
                    }
                    return Err(e);
                }
                if round==0 {anchor=Some(a);} else if round>=16 {
                    let base=anchor.as_ref().unwrap();
                    let (why,slots)=match round {
                        16=>("gradient-alias-weights",&[0,2,10,14][..]),
                        17=>("emissive",&[0,1][..]),
                        _=>("mip-bias",&[10,11][..]),
                    };
                    for &k in slots {
                        let changed:[usize;6]=std::array::from_fn(|p|tile_plane(base,p,k).chunks_exact(4).zip(tile_plane(&a,p,k).chunks_exact(4)).filter(|(x,y)|x!=y).count());
                        println!("{name} probe={why} control={} delta={changed:?}",scene::EDGE_NAMES[k]);
                        if round==16&&(k==10||k==14&&!skinned)||round==18&&id==0 {assert_eq!(changed,[0;6],"equivalent control differs");}
                        if id==1 && (round==16&&k==0||round==17&&k==0||round==18&&k==10) {assert_ne!(changed,[0;6],"inert probe: {why}");}
                    }
                    if round==18 {scene::change_bias(dest,0.625);}
                }
            }
            println!("edge parity skinned={skinned} id={id} cases=16 masks=16 calls=304 exact");
        }
        Ok(())
    };
    let result=run();
    if result.is_ok() {assert!(dest==cases);}
    dest.copy_from_slice(&input.memory[..cases.len()]);
    result
}
