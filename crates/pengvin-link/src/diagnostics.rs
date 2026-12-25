use std::net::{Ipv4Addr, SocketAddr};
use std::time::Duration;

use crate::anonymous;
use anyhow::{Context, Result, ensure};
use iroh::endpoint::{Builder, Connection, RecvStream, SendStream, presets};
use iroh::{Endpoint, EndpointAddr, EndpointId, RelayMode};
use pengvin_core::diagnostics::Tracking;
use serde::{Deserialize, Serialize};
use tokio::time::timeout;

pub const DIRECTORY: &[u8] = b"pengvin-diagnostics/receiver/1";
pub const PROTOCOL: &[u8] = b"pengvin-diagnostics/1";
const HEADER: usize = 512;
const REPLY: usize = 64 << 10;
const CONNECT: Duration = Duration::from_secs(12);

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub report: String,
    pub secret: String,
    pub action: Action,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    Put,
    File(u8),
    Note(String),
    Track,
    Updates(i64),
    Erase,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reply {
    Accepted,
    Tracking(Tracking),
    Missing,
    Gone,
    Refused,
    Retry,
}

pub fn loopback(port: u16) -> SocketAddr {
    (Ipv4Addr::LOCALHOST, port).into()
}

pub fn local(port: u16) -> Result<Builder> {
    Ok(Endpoint::builder(presets::Minimal)
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(loopback(port))?)
}

pub async fn announce(connection: &Connection, receiver: EndpointId) -> Result<()> {
    let mut send = connection.open_uni().await?;
    send.write_all(receiver.as_bytes()).await?;
    send.finish()?;
    send.stopped().await?;
    Ok(())
}

async fn discover(endpoint: &Endpoint) -> Result<EndpointId> {
    let directory = endpoint.connect(crate::official()?, DIRECTORY).await?;
    let bytes = directory.accept_uni().await?.read_to_end(32).await?;
    let id = EndpointId::from_bytes(&bytes.try_into().ok().context("invalid receiver")?)?;
    ensure!(!crate::hosts().any(|host| host == id), "invalid receiver");
    Ok(id)
}

#[derive(Default)]
pub struct Session {
    directory: Option<Endpoint>,
    receiver: Option<Endpoint>,
}

impl Session {
    pub async fn connect(&mut self, development: Option<(EndpointId, u16)>) -> Result<Client> {
        crate::Access::check()?;
        timeout(CONNECT, async {
            let (endpoint, address) = match development {
                Some((id, port)) => (
                    local(0)?.bind().await?,
                    EndpointAddr::new(id).with_ip_addr(loopback(port)),
                ),
                None => {
                    let id = discover(self.directory.insert(anonymous().await?)).await?;
                    (anonymous().await?, EndpointAddr::new(id))
                }
            };
            let receiver = self.receiver.insert(endpoint);
            let connection = receiver.connect(address, PROTOCOL).await?;
            Ok(Client { connection })
        })
        .await?
    }

    pub async fn close(&mut self) {
        if let Some(endpoint) = self.receiver.take() {
            endpoint.close().await;
        }
        if let Some(endpoint) = self.directory.take() {
            endpoint.close().await;
        }
    }
}

pub struct Client {
    connection: Connection,
}

impl Client {
    pub async fn send(&self, request: Request, body: &[u8]) -> Result<Reply> {
        crate::Access::check()?;
        let limit = Duration::from_secs(60 + body.len() as u64 / (64 << 10));
        timeout(limit, async {
            let (mut tx, mut rx) = self.connection.open_bi().await?;
            let header = serde_json::to_vec(&request)?;
            ensure!(header.len() <= HEADER, "report header too large");
            tx.write_all(&(header.len() as u16).to_be_bytes()).await?;
            tx.write_all(&header).await?;
            if tx.write_all(body).await.is_ok() {
                let _ = tx.finish();
            }
            Ok(serde_json::from_slice(&rx.read_to_end(REPLY).await?)?)
        })
        .await?
    }
}

pub async fn read(stream: &mut RecvStream) -> Result<Request> {
    let mut prefix = [0; 2];
    stream.read_exact(&mut prefix).await?;
    let len = usize::from(u16::from_be_bytes(prefix));
    ensure!(len <= HEADER, "report header too large");
    let mut bytes = [0; HEADER];
    stream.read_exact(&mut bytes[..len]).await?;
    Ok(serde_json::from_slice(&bytes[..len])?)
}

pub async fn respond(mut stream: SendStream, reply: Reply) -> Result<()> {
    let body = serde_json::to_vec(&reply)?;
    ensure!(body.len() <= REPLY, "reply too large");
    stream.write_all(&body).await?;
    stream.finish()?;
    Ok(())
}
