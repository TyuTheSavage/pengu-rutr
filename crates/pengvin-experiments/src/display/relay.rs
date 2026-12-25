use anyhow::{Context, Result, ensure};
use rustix::net::{
    RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, ReturnFlags, SendAncillaryBuffer,
    SendAncillaryMessage, SendFlags, recvmsg, sendmsg,
};
use std::{
    io::{IoSlice, IoSliceMut},
    mem::MaybeUninit,
    os::fd::{AsFd, OwnedFd},
    path::PathBuf,
    sync::Mutex,
};
use tokio::{
    io::Interest,
    net::{UnixListener, UnixStream},
    task::JoinSet,
};

fn permitted(name: &[u8]) -> bool {
    matches!(
        name,
        b"wl_compositor"
            | b"wl_subcompositor"
            | b"wl_shm"
            | b"wl_output"
            | b"wl_seat"
            | b"xdg_wm_base"
            | b"zxdg_output_manager_v1"
            | b"zxdg_decoration_manager_v1"
            | b"zwp_linux_dmabuf_v1"
            | b"zwp_linux_explicit_synchronization_v1"
            | b"wp_linux_drm_syncobj_manager_v1"
            | b"wp_presentation"
            | b"wp_tearing_control_manager_v1"
            | b"wp_viewporter"
            | b"wp_content_type_manager_v1"
            | b"wp_fractional_scale_manager_v1"
            | b"wp_cursor_shape_manager_v1"
            | b"zwp_relative_pointer_manager_v1"
            | b"zwp_pointer_constraints_v1"
            | b"zwp_idle_inhibit_manager_v1"
            | b"wp_color_manager_v1"
            | b"wl_drm"
    )
}

#[derive(Default)]
struct Registries(Mutex<Vec<u32>>);

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

impl Registries {
    fn allow(&self, request: bool, message: &[u8]) -> Result<bool> {
        let object = word(message, 0);
        let op = word(message, 4) as u16;
        let mut ids = self.0.lock().unwrap();
        if request && object == 1 && op == 1 {
            ensure!(
                message.len() == 12 && ids.len() < 128,
                "invalid Wayland registry"
            );
            ids.push(word(message, 8));
        } else if ids.contains(&object) && op == 0 {
            ensure!(message.len() >= 20, "invalid Wayland interface");
            let len = word(message, 12) as usize;
            let name = message
                .get(16..16 + len)
                .and_then(|name| name.strip_suffix(&[0]))
                .context("invalid Wayland name")?;
            let allowed = permitted(name);
            ensure!(!request || allowed, "Wayland interface unavailable");
            return Ok(allowed);
        }
        Ok(true)
    }
}

const FD_LIMIT: usize = 64;
async fn forward(
    from: &UnixStream,
    to: &UnixStream,
    registries: &Registries,
    request: bool,
) -> Result<()> {
    let mut input = vec![0; 128 * 1024];
    let mut output = Vec::with_capacity(input.len());
    let mut fds: Vec<OwnedFd> = Vec::new();
    let mut used = 0;
    loop {
        let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(FD_LIMIT))];
        let mut ancillary = RecvAncillaryBuffer::new(&mut space);
        let msg = from
            .async_io(Interest::READABLE, || {
                Ok(recvmsg(
                    from,
                    &mut [IoSliceMut::new(&mut input[used..])],
                    &mut ancillary,
                    RecvFlags::CMSG_CLOEXEC,
                )?)
            })
            .await?;
        if msg.bytes == 0 {
            return Ok(());
        }
        ensure!(
            !msg.flags.contains(ReturnFlags::CTRUNC),
            "truncated Wayland descriptors"
        );
        for item in ancillary.drain() {
            if let RecvAncillaryMessage::ScmRights(rights) = item {
                fds.extend(rights);
            }
        }
        ensure!(fds.len() <= FD_LIMIT, "too many Wayland descriptors");
        used += msg.bytes;
        output.clear();
        let mut start = 0;
        while used - start >= 8 {
            let len = (word(&input, start + 4) >> 16) as usize;
            ensure!(len >= 8 && len.is_multiple_of(4), "invalid Wayland frame");
            if used - start < len {
                break;
            }
            let message = &input[start..start + len];
            if registries.allow(request, message)? {
                output.extend_from_slice(message)
            }
            start += len;
        }
        input.copy_within(start..used, 0);
        used -= start;
        let mut bytes = &output[..];
        while !bytes.is_empty() {
            let written = to
                .async_io(Interest::WRITABLE, || {
                    let rights = fds.iter().map(AsFd::as_fd).collect::<Vec<_>>();
                    let mut space =
                        [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(FD_LIMIT))];
                    let mut ancillary = SendAncillaryBuffer::new(&mut space);
                    if !rights.is_empty()
                        && !ancillary.push(SendAncillaryMessage::ScmRights(&rights))
                    {
                        return Err(std::io::ErrorKind::InvalidData.into());
                    }
                    Ok(sendmsg(
                        to,
                        &[IoSlice::new(bytes)],
                        &mut ancillary,
                        SendFlags::NOSIGNAL,
                    )?)
                })
                .await?;
            ensure!(written != 0, "Wayland socket closed");
            fds.clear();
            bytes = &bytes[written..];
        }
    }
}

pub async fn serve(listener: UnixListener, upstream: PathBuf) {
    let mut clients = JoinSet::new();
    loop {
        tokio::select! {
            _=clients.join_next(),if !clients.is_empty()=>(),
            result=listener.accept(),if clients.len()<8=>{
                let Ok((client,_))=result else {break};
                let upstream=upstream.clone();
                clients.spawn(async move {
                    let server=UnixStream::connect(upstream).await?;
                    let registries=Registries::default();
                    tokio::select!{
                        r=forward(&client,&server,&registries,true)=>r,
                        r=forward(&server,&client,&registries,false)=>r,
                    }
                });
            }
        }
    }
}
