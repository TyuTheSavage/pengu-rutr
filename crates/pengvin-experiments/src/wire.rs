use crate::model::{self, Capabilities, Execution, Lease, Listing, Offer, Progress};
use anyhow::{Context, Result, ensure};
use iroh::{
    Endpoint, EndpointId,
    endpoint::{RecvStream, SendStream, presets},
};
use serde::{Deserialize, Serialize};
use std::{io::Read, time::Duration};

fn alpn(protocol: u16) -> Vec<u8> {
    format!("pengvin-experiments/{protocol}").into_bytes()
}

fn versions() -> impl Iterator<Item = u16> {
    model::PROTOCOLS.rev()
}

const PACE: &[u8] = b"pengvin-experiments/2+pace";
const RUN_DETAILS: &[u8] = b"pengvin-experiments/1+run-details";
const SHADER_COUNTS: &[u8] = b"pengvin-experiments/1+shader-counts";
const EXTENSIONS: [&[u8]; 2] = [RUN_DETAILS, SHADER_COUNTS];

pub fn protocols() -> Vec<Vec<u8>> {
    versions()
        .filter(|&version| version > 2)
        .map(alpn)
        .chain([PACE.to_vec(), alpn(2)])
        .chain(EXTENSIONS.into_iter().map(<[u8]>::to_vec))
        .chain(std::iter::once(alpn(1)))
        .collect()
}

pub fn negotiated(selected: &[u8]) -> Result<u16> {
    if selected == PACE {
        return Ok(2);
    }
    if EXTENSIONS.contains(&selected) {
        return Ok(1);
    }
    versions()
        .find(|&v| selected == alpn(v))
        .ok_or_else(|| anyhow::anyhow!("unsupported protocol"))
}

fn run_details(protocol: u16, selected: &[u8]) -> bool {
    protocol >= 2 || selected == RUN_DETAILS
}

const HEADER_LIMIT: usize = 256 << 10;
pub const TIMEOUT: Duration = Duration::from_secs(12);
pub const DOWNLOAD_BUDGET: Duration = Duration::from_secs(90);
const LIMIT: usize = 8 << 20;
const IMAGE_BYTES: usize = 4 * pengvin_core::measurement::scene::PIXELS;
const BASE_LIMIT: usize = 32 << 20;
pub const RECORD_LIMIT: usize = BASE_LIMIT + IMAGE_BYTES;

fn limits(images: bool) -> (usize, usize) {
    let extra = if images { IMAGE_BYTES } else { 0 };
    ((24 << 20) + extra, BASE_LIMIT - (1 << 20) + extra)
}

#[derive(Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "data",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum Request {
    Browse {
        offset: u32,
    },
    List(Capabilities),
    Reserve {
        id: i64,
        capabilities: Capabilities,
    },
    Fetch {
        lease: Option<String>,
        experiment: i64,
        payload: String,
    },
    Progress {
        lease: String,
        progress: Progress,
    },
    Submit {
        lease: String,
    },
    Release {
        lease: String,
    },
    Offline,
}

impl Request {
    fn negotiate(&mut self, selected: &[u8]) -> Result<u16> {
        let protocol = negotiated(selected)?;
        match self {
            Self::Progress { progress, .. } if !run_details(protocol, selected) => {
                progress.frames = None;
                if selected != SHADER_COUNTS
                    && let Some(shaders) = &mut progress.shaders
                {
                    shaders.counts = None;
                }
            }
            Self::Progress { progress, .. } if protocol < model::VERIFIED && selected != PACE => {
                if let Some(frames) = &mut progress.frames {
                    frames.pace = None;
                }
            }
            Self::List(c)
            | Self::Reserve {
                capabilities: c, ..
            } => {
                c.protocol = protocol;
                c.validate()?;
            }
            _ => (),
        }
        Ok(protocol)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "data",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum Response {
    Catalog {
        listings: Vec<Listing>,
        more: bool,
    },
    Available(Vec<Offer>),
    Reserved(Box<Lease>),
    #[serde(skip)]
    Delta(Vec<u8>),
    Accepted,
    Expired,
    Unavailable,
}

pub async fn header(recv: &mut RecvStream) -> Result<Request> {
    let mut prefix = [0; 4];
    recv.read_exact(&mut prefix).await?;
    let len = u32::from_be_bytes(prefix) as usize;
    ensure!(len <= HEADER_LIMIT, "request header too large");
    let mut data = vec![0; len];
    recv.read_exact(&mut data).await?;
    Ok(serde_json::from_slice(&data)?)
}

pub fn upload_budget(images: bool) -> Duration {
    Duration::from_secs(if images { 360 } else { 120 })
}

pub async fn evidence<F: Future<Output = Result<()>> + Send>(
    recv: &mut RecvStream,
    images: bool,
    mut progress: impl FnMut() -> F,
) -> Result<Execution> {
    let (wire, raw) = limits(images);
    let mut packed = Vec::new();
    let mut last = None;
    while let Some(bytes) = tokio::time::timeout(Duration::from_secs(20), recv.read_chunk(65536))
        .await
        .with_context(|| format!("Upload stalled for 20 s after {} bytes", packed.len()))?
        .with_context(|| format!("Upload interrupted after {} bytes", packed.len()))?
    {
        ensure!(bytes.len() <= wire - packed.len(), "result too large");
        packed.extend_from_slice(&bytes);
        let now = tokio::time::Instant::now();
        if last.is_none_or(|at| now.duration_since(at) >= Duration::from_secs(15)) {
            progress().await?;
            last = Some(now);
        }
    }
    tokio::task::spawn_blocking(move || {
        let mut decoder = zstd::stream::Decoder::with_buffer(packed.as_slice())?;
        decoder.window_log_max(raw.next_power_of_two().ilog2())?;
        let mut data = Vec::new();
        decoder.take(raw as u64 + 1).read_to_end(&mut data)?;
        ensure!(data.len() <= raw, "result too large");
        Ok(serde_json::from_slice(&data)?)
    })
    .await?
}
pub async fn send<T: Serialize>(stream: &mut SendStream, value: &T) -> Result<()> {
    let bytes = serde_json::to_vec(value)?;
    ensure!(bytes.len() <= LIMIT, "message too large");
    stream.write_all(&bytes).await?;
    stream.finish()?;
    Ok(())
}

pub async fn response(stream: &mut SendStream, value: &Response) -> Result<()> {
    if let Response::Delta(bytes) = value {
        ensure!(bytes.len() <= crate::model::DELTA_LIMIT, "delta too large");
        stream.write_all(&[0]).await?;
        stream.write_all(bytes).await?;
        stream.finish()?;
    } else {
        send(stream, value).await?;
    }
    let _ = stream.stopped().await;
    Ok(())
}

#[derive(Debug)]
struct InterruptedDownload(usize);

impl std::fmt::Display for InterruptedDownload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Download interrupted after {} bytes", self.0)
    }
}

pub fn download_interrupted(error: &anyhow::Error) -> bool {
    if error.is::<InterruptedDownload>() || error.is::<tokio::time::error::Elapsed>() {
        return true;
    }
    use iroh::endpoint::{ReadError, ReadToEndError};
    matches!(
        error.downcast_ref::<ReadToEndError>(),
        Some(ReadToEndError::Read(
            ReadError::ConnectionLost(_) | ReadError::Reset(_)
        ))
    )
}

pub fn download_reason(error: &anyhow::Error) -> Option<String> {
    use iroh::endpoint::{ConnectionError, ReadError, ReadToEndError};
    if let Some(interrupted) = error.downcast_ref::<InterruptedDownload>() {
        let why = if error.is::<tokio::time::error::Elapsed>() {
            "no data for 20 seconds".to_string()
        } else {
            error.root_cause().to_string()
        };
        return crate::evidence::route_reason(&format!("{interrupted}: {why}"));
    }
    if error.is::<tokio::time::error::Elapsed>() {
        return Some("The download reached its 90-second limit".into());
    }
    Some(match error.downcast_ref::<ReadToEndError>()? {
        ReadToEndError::Read(ReadError::ConnectionLost(ConnectionError::ApplicationClosed(
            close,
        ))) => {
            format!(
                "The host closed the connection during download (code {})",
                close.error_code
            )
        }
        ReadToEndError::Read(_) => "The connection dropped during download".into(),
        ReadToEndError::TooLong => "The download exceeded its size limit".into(),
    })
}

async fn received(stream: &mut RecvStream, delta: bool) -> Result<Response> {
    let bytes = if delta {
        let mut data = Vec::new();
        while let Some(bytes) = tokio::time::timeout(Duration::from_secs(20), stream.read_chunk(65536))
            .await.context(InterruptedDownload(data.len()))?
            .context(InterruptedDownload(data.len()))?
        {
            ensure!(data.len() + bytes.len() <= model::DELTA_LIMIT + 1, "Download exceeds the source size limit");
            data.extend_from_slice(&bytes);
        }
        data
    } else {
        stream.read_to_end(LIMIT).await?
    };
    if delta && bytes.first() == Some(&0) {
        Ok(Response::Delta(bytes[1..].to_vec()))
    } else {
        Ok(serde_json::from_slice(&bytes)?)
    }
}

struct Submission {
    images: bool,
    packed: Vec<u8>,
    summary: Option<Vec<u8>>,
    legacy: Option<(model::Stage, Vec<u8>)>,
}

impl Submission {
    fn new(mut execution: Execution) -> Result<Self> {
        if let Some(log) = &mut execution.build_log {
            *log = log.shared();
        }
        let images = execution.traces.iter().any(|t| !t.pictures.is_empty());
        let (wire, raw) = limits(images);
        let pack = |execution: &Execution| -> Result<Vec<u8>> {
            let data = serde_json::to_vec(execution)?;
            ensure!(data.len() <= raw, "result too large");
            let packed = zstd::bulk::compress(&data, 1)?;
            ensure!(packed.len() <= wire, "result too large");
            Ok(packed)
        };
        let packed = match pack(&execution) {
            Ok(bytes) => bytes,
            Err(_) if execution.outcome == model::Outcome::Failed => {
                execution.traces.clear();
                pack(&execution)?
            }
            Err(error) => return Err(error),
        };
        let summary = if execution
            .stopped
            .as_mut()
            .and_then(|s| s.diagnosis.take())
            .is_some()
        {
            Some(pack(&execution)?)
        } else {
            None
        };
        let legacy = if let Some(stop) = &mut execution.stopped
            && (execution.build_log.is_some() || stop.reason.is_some())
        {
            execution.build_log = None;
            stop.reason = None;
            Some((stop.stage, pack(&execution)?))
        } else {
            None
        };
        Ok(Self {
            images,
            packed,
            summary,
            legacy,
        })
    }

    fn bytes(&self, protocol: u16, selected: &[u8]) -> &[u8] {
        if let Some((stage, legacy)) = &self.legacy
            && ((stage.is_build() && protocol < model::BUILD_DETAILS)
                || (*stage == model::Stage::PreparingShaders && protocol < model::SHADER_DETAILS)
                || !run_details(protocol, selected)
                || (*stage == model::Stage::Downloading
                    && protocol < model::VERIFIED
                    && selected != PACE))
        {
            return legacy;
        }
        if protocol < model::DIAGNOSIS
            && let Some(summary) = &self.summary
        {
            return summary;
        }
        &self.packed
    }
}

#[derive(Clone)]
pub struct Client {
    endpoint: Endpoint,
    host: EndpointId,
}
impl Client {
    pub async fn browse(host: EndpointId) -> Result<Self> {
        pengvin_link::Access::experiments()?;
        Ok(Self {
            endpoint: pengvin_link::anonymous().await?,
            host,
        })
    }
    pub async fn new(host: EndpointId) -> Result<Self> {
        pengvin_link::Access::experiments()?;
        let key = crate::storage::key(
            &crate::storage::root()
                .join("participants")
                .join(host.to_string()),
        )?;
        Ok(Self {
            endpoint: Endpoint::builder(presets::N0)
                .secret_key(key)
                .bind()
                .await?,
            host,
        })
    }
    pub async fn close(self) {
        self.endpoint.close().await;
    }
    pub fn id(&self) -> String {
        self.host.to_string()
    }
    pub async fn ask(&self, req: Request) -> Result<Response> {
        Ok(self.ask_versioned(req).await?.1)
    }
    pub async fn ask_versioned(&self, req: Request) -> Result<(u16, Response)> {
        self.exchange(req, None, std::future::pending::<()>()).await
    }
    pub async fn reserve(
        &self,
        id: i64,
        capabilities: Capabilities,
        cancel: &mut tokio::sync::watch::Receiver<bool>,
    ) -> Result<Box<Lease>> {
        let request = Request::Reserve { id, capabilities };
        let (_, response) = self
            .exchange(request, None, cancel.wait_for(|v| *v))
            .await?;
        let Response::Reserved(lease) = response else {
            anyhow::bail!("experiment is no longer available");
        };
        if *cancel.borrow() {
            self.release(lease.id).await?;
            anyhow::bail!("experiment interrupted");
        }
        Ok(lease)
    }
    pub async fn release(&self, lease: String) -> Result<Response> {
        self.ask(Request::Release { lease }).await
    }
    pub async fn submit(&self, lease: String, execution: Execution) -> Result<Response> {
        Ok(self
            .exchange(
                Request::Submit { lease },
                Some(Submission::new(execution)?),
                std::future::pending::<()>(),
            )
            .await?
            .1)
    }
    async fn exchange(
        &self,
        mut req: Request,
        body: Option<Submission>,
        cancel: impl Future,
    ) -> Result<(u16, Response)> {
        pengvin_link::Access::experiments()?;
        tokio::time::timeout(
            if let Some(body) = &body {
                upload_budget(body.images) + TIMEOUT * 2
            } else if matches!(req, Request::Fetch { .. }) {
                DOWNLOAD_BUDGET
            } else {
                TIMEOUT
            },
            async {
                let connect = async {
                    let mut choices = protocols().into_iter();
                    let preferred = choices.next().unwrap();
                    let opts = iroh::endpoint::ConnectOptions::new()
                        .with_additional_alpns(choices.collect());
                    Ok::<_, anyhow::Error>(
                        self.endpoint
                            .connect_with_opts(self.host, &preferred, opts)
                            .await?
                            .await?,
                    )
                };
                let connection = tokio::select! {
                    biased;
                    _ = cancel => anyhow::bail!("experiment interrupted"),
                    result = connect => result?,
                };
                let protocol = req.negotiate(connection.alpn())?;
                let (mut tx, mut rx) = connection.open_bi().await?;
                let data = serde_json::to_vec(&req)?;
                ensure!(data.len() <= HEADER_LIMIT, "request header too large");
                tx.write_all(&(data.len() as u32).to_be_bytes()).await?;
                tx.write_all(&data).await?;
                if let Some(body) = body {
                    let mut ready = [0];
                    rx.read_exact(&mut ready).await?;
                    if ready == [1] {
                        tx.write_all(body.bytes(protocol, connection.alpn()))
                            .await?;
                    } else {
                        return Ok((protocol, received(&mut rx, false).await?));
                    }
                }
                tx.finish()?;
                Ok((
                    protocol,
                    received(&mut rx, matches!(req, Request::Fetch { .. })).await?,
                ))
            },
        )
        .await?
    }
}
