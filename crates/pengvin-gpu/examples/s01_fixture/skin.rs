use super::scene::{Push,STRIDE};
pub fn patch(data:&mut [u8],pushes:&[Push]) {
    assert_eq!(data.len(),pushes.len()*STRIDE);
    let mut modes=[0;4];
    for (k,(b,p)) in data.chunks_exact_mut(STRIDE).zip(pushes).enumerate(){
        let stream=(p[11]-p[8]) as usize;
        assert!(matches!(stream,0x10000|0x28000));
        let mode=(k/2)%4;
        let weights:[[u8;4];4]=[[255,0,0,0],[85,170,0,0],[85,85,85,0],[63,64,64,64]];
        let blend=weights[mode];
        assert_eq!(blend.iter().map(|&w| w as f32 / 255.).sum::<f32>(),1.0);
        modes[mode]+=1;
        for (slot,word) in [(24,128u32<<7|6),(32,132<<7|5),(128,u32::from_le_bytes(blend)),(132,0x01000100)]{
            let at=stream+slot;
            b[at..at+4].copy_from_slice(&word.to_le_bytes());
        }
    }
    assert_eq!(modes,[4;4]);
}
