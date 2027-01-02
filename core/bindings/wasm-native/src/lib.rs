//! Core compiled to WebAssembly for a page: the commands of the program and the `.n4a` storage.
//!
//! The sources of the `nirs4all` crate are mounted here. `bridge` calls the Methods module of
//! the page in place of the native library.

// Host builds use the aggregate directly. Only wasm32 needs the source
// projection wired to the browser's Methods bridge below.
#[cfg(not(target_arch = "wasm32"))]
use nirs4all::methods::contracts as methods_contracts;
#[cfg(not(target_arch = "wasm32"))]
pub use nirs4all::{
    n4a, n4a_file, n4a_onnx_linear, n4a_onnx_neural, n4a_owner, n4a_owner_portable, n4a_physical,
};

#[cfg(target_arch = "wasm32")]
#[allow(dead_code, unused_imports)]
#[path = "../../rust/nirs4all/src/clock.rs"]
mod clock;
#[cfg(target_arch = "wasm32")]
#[allow(dead_code, unused_imports)] // The browser needs only part of it.
#[path = "../../rust/nirs4all/src/methods/contracts/mod.rs"]
mod methods_contracts;
use sha2::{Digest, Sha256};
use wasm_bindgen::prelude::*;

// The shared contract also re-exports recipe types for the native crate's
// public API; this projection consumes only its validators.
#[cfg(target_arch = "wasm32")]
#[allow(dead_code, unused_imports)]
#[path = "../../rust/nirs4all/src/native_pipeline_contract.rs"]
mod native_pipeline_contract;
mod public_generation;

#[cfg(target_arch = "wasm32")]
use public_generation::generation;

// Preserve the original binding's refusal of unpaired UTF-16 surrogates.
fn owner_text(value: &js_sys::JsString, name: &str) -> Result<String, JsError> {
    let text = value
        .as_string()
        .ok_or_else(|| JsError::new(&format!("argument `{name}` must be a string")))?;
    if text.contains('\u{fffd}') && !value.is_valid_utf16() {
        return Err(JsError::new(&format!(
            "argument `{name}` is not valid UTF-16"
        )));
    }
    Ok(text)
}

#[wasm_bindgen]
pub fn n4m_host_controller_specs_json(manifest_json: &js_sys::JsString) -> Result<String, JsError> {
    let manifest = owner_text(manifest_json, "manifest_json")?;
    let specs = methods_contracts::n4m_host_controller_specs(&manifest)
        .map_err(|error| JsError::new(&error.to_string()))?;
    Ok(serde_json::to_string(&specs)?)
}

/// Synchronous artifact hashing for native DAG controller callbacks.
#[wasm_bindgen]
pub fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(target_arch = "wasm32")]
#[allow(dead_code)]
#[path = "../../rust/nirs4all/src/archive_codec.rs"]
mod archive_codec;

// Sans-IO budget, scanner, hasher and writer plan shared by every host. It must be
// mounted before `n4a`, which re-exports its public items.
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/n4a.rs"]
pub mod n4a;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/n4a_onnx.rs"]
mod n4a_onnx;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/n4a_onnx_linear.rs"]
pub mod n4a_onnx_linear;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/n4a_onnx_neural.rs"]
pub mod n4a_onnx_neural;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/n4a_physical.rs"]
pub mod n4a_physical;
mod onnx;
// Compile the shared report-only inspector; no host/JS exports or native loader.
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/n4a_owner.rs"]
pub mod n4a_owner;
// Record, admission and seal checks of the `.n4a` actions. `bridge` executes them.
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/n4a_owner_portable.rs"]
pub mod n4a_owner_portable;

/// A refusal reaches JavaScript as an `Error` with the owner's message.
pub(crate) fn refusal(error: impl std::fmt::Display) -> JsValue {
    JsError::new(&error.to_string()).into()
}

/// The optional working-memory budget of one operation. `None` declares no Core
/// ceiling: only the allocator and real host limits remain.
fn memory(working_bytes: Option<u64>) -> n4a::N4aMemoryBudget {
    n4a::N4aMemoryBudget::new(working_bytes)
}

/// Core's admission of `bytes` against a budget. Hosts call this BEFORE a
/// wasm-bindgen argument copy or any other allocation Core cannot make fallible.
#[wasm_bindgen]
pub fn n4a_admit(memory_budget: Option<u64>, bytes: u64) -> Result<(), JsValue> {
    memory(memory_budget).admit(bytes).map_err(refusal)
}

/// Streaming buffer size Core derives from a budget: a buffer size, never a
/// content limit.
#[wasm_bindgen]
pub fn n4a_chunk_bytes(memory_budget: Option<u64>) -> u64 {
    memory(memory_budget).chunk_bytes()
}

/// `usize` is the real addressing limit of in-memory routes on wasm32.
fn addressable(value: u64) -> Result<usize, JsValue> {
    usize::try_from(value).map_err(|_| {
        refusal(n4a::N4aError::Memory(
            "value is not addressable on this host".into(),
        ))
    })
}

/// Bounds-checked sub-slice for chunked reads of in-memory bytes.
fn window(bytes: &[u8], offset: u64, length: u64) -> Result<&[u8], JsValue> {
    let start = addressable(offset)?;
    let end = start
        .checked_add(addressable(length)?)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| refusal("n4a read window lies outside the stored bytes"))?;
    Ok(&bytes[start..end])
}

fn receipt_to_json(receipt: &n4a::N4aReceipt) -> Result<String, JsValue> {
    serde_json::to_string(&serde_json::json!({
        "container_sha256": receipt.container_sha256,
        "manifest_sha256": receipt.manifest_sha256,
        "byte_length": receipt.byte_length,
        "members": receipt.members,
    }))
    .map_err(refusal)
}

/// Validated generic `.n4a` storage held in WASM memory. The container is opened
/// once, owns the caller's allocation without a Rust-side copy and is immutable
/// afterwards. Readers return exact bytes. Owner semantics stay report-only and
/// no Methods or DAG-ML runtime is involved. The working-memory budget is the
/// optional caller declaration; Core adds no content cap of its own.
#[wasm_bindgen]
pub struct N4aContainerHandle {
    container: n4a::OwnedN4a,
}

#[wasm_bindgen]
impl N4aContainerHandle {
    /// Consumes the transferred bytes. Any physical, manifest, memory or
    /// integrity failure is a refusal and no handle exists. Hosts admit the
    /// byte length with `n4a_admit` before the wasm-bindgen copy.
    #[wasm_bindgen(constructor)]
    pub fn new(
        archive_bytes: Box<[u8]>,
        memory_budget: Option<u64>,
    ) -> Result<N4aContainerHandle, JsValue> {
        n4a::open_owned_n4a_bytes(archive_bytes, memory(memory_budget))
            .map(|container| Self { container })
            .map_err(refusal)
    }

    /// Core's container view as JSON text (storage status, receipt, manifest,
    /// semantic report). Reading is not executability.
    pub fn view_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&n4a_owner_portable::n4a_container_view(&self.container))
            .map_err(refusal)
    }

    /// Admission of `bytes` against the budget this handle was opened with.
    pub fn admit(&self, bytes: u64) -> Result<(), JsValue> {
        self.container.memory_budget().admit(bytes).map_err(refusal)
    }

    /// Streaming buffer size derived from this handle's budget.
    pub fn chunk_bytes(&self) -> u64 {
        self.container.memory_budget().chunk_bytes()
    }

    /// The exact stored `manifest.json` bytes.
    pub fn manifest_bytes(&self) -> Result<Vec<u8>, JsValue> {
        let bytes = self.container.manifest_bytes();
        self.admit(bytes.len() as u64)?;
        Ok(bytes.to_vec())
    }

    /// Byte length of one inventoried member, or `undefined`.
    pub fn member_length(&self, path: &str) -> Option<u64> {
        self.container
            .member(path)
            .map(|member| member.bytes.len() as u64)
    }

    /// The exact bytes of one inventoried member, or `undefined`.
    pub fn member(&self, path: &str) -> Result<Option<Vec<u8>>, JsValue> {
        let Some(member) = self.container.member(path) else {
            return Ok(None);
        };
        self.admit(member.bytes.len() as u64)?;
        Ok(Some(member.bytes.to_vec()))
    }

    /// `length` bytes of a member from `offset`, or `undefined` for an unknown
    /// member. The bytes were validated when the container was opened.
    pub fn member_chunk(
        &self,
        path: &str,
        offset: u64,
        length: u64,
    ) -> Result<Option<Vec<u8>>, JsValue> {
        let Some(member) = self.container.member(path) else {
            return Ok(None);
        };
        let slice = window(member.bytes, offset, length)?;
        self.admit(length)?;
        Ok(Some(slice.to_vec()))
    }

    /// JSON array of the member paths an embedded artifact owns (empty for a
    /// reference artifact), or `undefined` for an unknown artifact id.
    pub fn artifact_member_paths_json(&self, artifact_id: &str) -> Result<Option<String>, JsValue> {
        match self.container.artifact_members(artifact_id) {
            None => Ok(None),
            Some(members) => {
                let paths: Vec<&str> = members.iter().map(|member| member.path).collect();
                serde_json::to_string(&paths).map(Some).map_err(refusal)
            }
        }
    }

    pub fn archive_length(&self) -> u64 {
        self.container.archive_bytes().len() as u64
    }

    /// `length` bytes of the original archive from `offset`.
    pub fn archive_chunk(&self, offset: u64, length: u64) -> Result<Vec<u8>, JsValue> {
        let slice = window(self.container.archive_bytes(), offset, length)?;
        self.admit(length)?;
        Ok(slice.to_vec())
    }

    /// An independent copy of the original archive bytes.
    pub fn archive_bytes(&self) -> Result<Vec<u8>, JsValue> {
        let bytes = self.container.archive_bytes();
        self.admit(bytes.len() as u64)?;
        Ok(bytes.to_vec())
    }
}

/// Incremental hash of bytes a host actually read from a retained source. It is
/// compared with the validated receipt by `N4aSourceHandle::verify_*`, or turned
/// into a member digest by `N4aStreamWriter::add_member`. One use only.
#[wasm_bindgen]
pub struct N4aStreamVerifier {
    hasher: Option<n4a::N4aMemberHasher>,
}

#[wasm_bindgen]
impl N4aStreamVerifier {
    #[wasm_bindgen(constructor)]
    pub fn new() -> N4aStreamVerifier {
        Self {
            hasher: Some(n4a::N4aMemberHasher::new()),
        }
    }

    pub fn update(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        self.hasher
            .as_mut()
            .ok_or_else(|| refusal("n4a stream verifier was already used"))?
            .update(bytes);
        Ok(())
    }
}

impl Default for N4aStreamVerifier {
    fn default() -> Self {
        Self::new()
    }
}

impl N4aStreamVerifier {
    fn digest(&mut self) -> Result<n4a::N4aMemberDigest, JsValue> {
        self.hasher
            .take()
            .map(n4a::N4aMemberHasher::finish)
            .ok_or_else(|| refusal("n4a stream verifier was already used"))
    }
}

/// Drives Core's one sans-IO scanner over a host-owned random-access source. The
/// host reads exactly the requested ranges and feeds them back; all physical
/// parsing, CRC, SHA and manifest checks stay in Core.
#[wasm_bindgen]
pub struct N4aSourceScan {
    scanner: Option<n4a::N4aScanner>,
}

#[wasm_bindgen]
impl N4aSourceScan {
    /// `archive_len` is the exact source size. A budget too small for the
    /// scanner's buffer is refused here.
    #[wasm_bindgen(constructor)]
    pub fn new(archive_len: u64, memory_budget: Option<u64>) -> Result<N4aSourceScan, JsValue> {
        n4a::N4aScanner::new(archive_len, memory(memory_budget))
            .map(|scanner| Self {
                scanner: Some(scanner),
            })
            .map_err(refusal)
    }

    /// Offset of the pending read, or `undefined` when the scan is ready to finish.
    pub fn next_offset(&self) -> Result<Option<u64>, JsValue> {
        Ok(self.scanner()?.next_read().map(|request| request.offset))
    }

    /// Length of the pending read, or `undefined` when the scan is ready to finish.
    pub fn next_length(&self) -> Result<Option<u64>, JsValue> {
        Ok(self.scanner()?.next_read().map(|request| request.length))
    }

    /// The bytes of exactly the pending read. A short or long read is refused.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        self.scanner
            .as_mut()
            .ok_or_else(|| refusal("n4a source scan is already finished"))?
            .feed(bytes)
            .map_err(refusal)
    }

    /// Complete validation. The handle keeps metadata only, never member bytes.
    pub fn finish(&mut self) -> Result<N4aSourceHandle, JsValue> {
        let scanner = self
            .scanner
            .take()
            .ok_or_else(|| refusal("n4a source scan is already finished"))?;
        let scanned = scanner.finish().map_err(refusal)?;
        Ok(N4aSourceHandle {
            metadata: scanned.metadata,
            manifest: scanned.manifest_bytes,
        })
    }
}

impl N4aSourceScan {
    fn scanner(&self) -> Result<&n4a::N4aScanner, JsValue> {
        self.scanner
            .as_ref()
            .ok_or_else(|| refusal("n4a source scan is already finished"))
    }
}

/// Validated metadata of an externally held archive. Member and archive bytes
/// stay with the host's source; every later read is verified by the host feeding
/// the bytes it actually read into an `N4aStreamVerifier`. Semantics are not
/// evaluated because no member bytes were read here.
#[wasm_bindgen]
pub struct N4aSourceHandle {
    metadata: n4a::N4aMetadata,
    manifest: Box<[u8]>,
}

#[wasm_bindgen]
impl N4aSourceHandle {
    /// Core's metadata view: `semantics` and `training_view` are `not_evaluated`.
    pub fn view_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&n4a_owner_portable::n4a_metadata_view(&self.metadata))
            .map_err(refusal)
    }

    pub fn admit(&self, bytes: u64) -> Result<(), JsValue> {
        self.metadata.memory_budget().admit(bytes).map_err(refusal)
    }

    pub fn chunk_bytes(&self) -> u64 {
        self.metadata.memory_budget().chunk_bytes()
    }

    pub fn manifest_bytes(&self) -> Result<Vec<u8>, JsValue> {
        self.admit(self.manifest.len() as u64)?;
        Ok(self.manifest.to_vec())
    }

    /// `[data_offset, byte_length]` of a member in the source, or `undefined`.
    pub fn member_range(&self, path: &str) -> Option<Vec<u64>> {
        self.metadata
            .member_location(path)
            .map(|location| vec![location.data_offset, location.byte_length])
    }

    pub fn artifact_member_paths_json(&self, artifact_id: &str) -> Result<Option<String>, JsValue> {
        match self.metadata.artifact_member_paths(artifact_id) {
            None => Ok(None),
            Some(paths) => serde_json::to_string(paths).map(Some).map_err(refusal),
        }
    }

    pub fn archive_length(&self) -> u64 {
        self.metadata.receipt().byte_length
    }

    /// Compare the bytes actually read for `path` with the validated receipt.
    pub fn verify_member(
        &self,
        path: &str,
        verifier: &mut N4aStreamVerifier,
    ) -> Result<(), JsValue> {
        let digest = verifier.digest()?;
        self.metadata.verify_member(path, &digest).map_err(refusal)
    }

    /// Compare the bytes actually read for the whole archive with the receipt.
    pub fn verify_archive(&self, verifier: &mut N4aStreamVerifier) -> Result<(), JsValue> {
        let digest = verifier.digest()?;
        self.metadata.verify_archive(&digest).map_err(refusal)
    }
}

/// Transfers member byte arrays into WASM memory one call at a time so no
/// `js-sys` dependency is needed. Each array is moved, not cloned. The builder
/// is consumed by `finish` / `finish_update`; the owner writer enforces every
/// duplicate-path, closure and memory rule. Hosts admit each array with
/// `n4a_admit` before `add_member`.
#[wasm_bindgen]
pub struct N4aWriter {
    members: Vec<(String, Box<[u8]>)>,
}

#[wasm_bindgen]
impl N4aWriter {
    #[wasm_bindgen(constructor)]
    pub fn new() -> N4aWriter {
        Self {
            members: Vec::new(),
        }
    }

    pub fn add_member(&mut self, path: String, bytes: Box<[u8]>) {
        self.members.push((path, bytes));
    }

    /// Write a new container from exactly the added members.
    pub fn finish(
        self,
        manifest: &[u8],
        memory_budget: Option<u64>,
    ) -> Result<N4aWritten, JsValue> {
        let budget = memory(memory_budget);
        let manifest = n4a::parse_n4a_manifest(manifest, budget).map_err(refusal)?;
        let request = n4a::N4aWriteRequest {
            manifest,
            members: self.inputs(),
        };
        n4a::write_n4a_bytes(request, budget)
            .map_err(refusal)
            .and_then(N4aWritten::from_owner)
    }

    /// Write a new container: every member the manifest declares takes the
    /// added bytes, otherwise the base's. The base handle is never changed.
    pub fn finish_update(
        self,
        base: &N4aContainerHandle,
        manifest: &[u8],
        memory_budget: Option<u64>,
    ) -> Result<N4aWritten, JsValue> {
        let budget = memory(memory_budget);
        let manifest = n4a::parse_n4a_manifest(manifest, budget).map_err(refusal)?;
        n4a::write_n4a_update(&base.container, manifest, self.inputs(), budget)
            .map_err(refusal)
            .and_then(N4aWritten::from_owner)
    }
}

impl Default for N4aWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl N4aWriter {
    fn inputs(&self) -> Vec<n4a::N4aMemberInput<'_>> {
        self.members
            .iter()
            .map(|(path, bytes)| n4a::N4aMemberInput { path, bytes })
            .collect()
    }
}

/// A written container: the receipt as JSON text and the archive bytes,
/// which `into_bytes` hands over without cloning.
#[wasm_bindgen]
pub struct N4aWritten {
    bytes: Vec<u8>,
    receipt_json: String,
}

impl N4aWritten {
    fn from_owner((receipt, bytes): (n4a::N4aReceipt, Vec<u8>)) -> Result<N4aWritten, JsValue> {
        Ok(Self {
            receipt_json: receipt_to_json(&receipt)?,
            bytes,
        })
    }
}

#[wasm_bindgen]
impl N4aWritten {
    pub fn receipt_json(&self) -> String {
        self.receipt_json.clone()
    }

    /// Consumes this object; read `receipt_json` first.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Two-pass streaming writer driven over Core's sans-IO `N4aWritePlan`. Pass 1:
/// the host hashes every new member through an `N4aStreamVerifier` and registers
/// it with `add_member`. `build*` completes the physical set (members the
/// manifest declares and the host did not supply come from the base inventory,
/// without hashing) and fixes the exact archive size. Pass 2: the host loops
/// `next_step`, appending every frame to its sink and streaming every member's
/// payload through `update_member`; a source that changed between the passes is
/// refused by Core, and the sink must then be discarded.
#[wasm_bindgen]
pub struct N4aStreamWriter {
    manifest: Option<n4a::N4aManifest>,
    budget: n4a::N4aMemoryBudget,
    planned: Vec<n4a::N4aPlannedMember>,
    plan: Option<n4a::N4aWritePlan>,
    step: Option<n4a::N4aWriteStep>,
}

#[wasm_bindgen]
impl N4aStreamWriter {
    /// `manifest` is the exact manifest JSON; it is parsed by Core.
    #[wasm_bindgen(constructor)]
    pub fn new(manifest: &[u8], memory_budget: Option<u64>) -> Result<N4aStreamWriter, JsValue> {
        let budget = memory(memory_budget);
        Ok(Self {
            manifest: Some(n4a::parse_n4a_manifest(manifest, budget).map_err(refusal)?),
            budget,
            planned: Vec::new(),
            plan: None,
            step: None,
        })
    }

    /// Register one new member by the digest of the bytes the host just read.
    pub fn add_member(
        &mut self,
        path: String,
        verifier: &mut N4aStreamVerifier,
    ) -> Result<(), JsValue> {
        let digest = verifier.digest()?;
        self.planned.push(n4a::N4aPlannedMember { path, digest });
        Ok(())
    }

    /// Plan from the added members alone.
    pub fn build(&mut self) -> Result<(), JsValue> {
        self.plan_with(|_| None)
    }

    /// Plan an update of a bytes-held base. Its retained digests come from the
    /// base's validated inventory; the base is never changed.
    pub fn build_from_bytes_base(&mut self, base: &N4aContainerHandle) -> Result<(), JsValue> {
        self.plan_with(|path| base.container.member_digest(path))
    }

    /// Plan an update of an externally held base (same rules).
    pub fn build_from_source_base(&mut self, base: &N4aSourceHandle) -> Result<(), JsValue> {
        self.plan_with(|path| base.metadata.member_digest(path))
    }

    /// Exact final archive size, known before any byte is written.
    pub fn byte_length(&self) -> Result<u64, JsValue> {
        Ok(self.plan_ref()?.byte_length())
    }

    /// Advance the plan: 0 = complete, 1 = a frame to append (`frame`),
    /// 2 = a member payload to stream (`member_path`, `member_length`).
    pub fn next_step(&mut self) -> Result<u8, JsValue> {
        let plan = self
            .plan
            .as_mut()
            .ok_or_else(|| refusal("n4a stream writer has no plan yet"))?;
        self.step = plan.next_step().map_err(refusal)?;
        Ok(match &self.step {
            None => 0,
            Some(n4a::N4aWriteStep::Frame(_)) => 1,
            Some(n4a::N4aWriteStep::Member { .. }) => 2,
        })
    }

    /// The frame bytes of the current step, to append to the sink unchanged.
    pub fn frame(&mut self) -> Result<Vec<u8>, JsValue> {
        match self.step.take() {
            Some(n4a::N4aWriteStep::Frame(bytes)) => Ok(bytes),
            other => {
                self.step = other;
                Err(refusal("the current n4a write step is not a frame"))
            }
        }
    }

    pub fn member_path(&self) -> Result<String, JsValue> {
        match &self.step {
            Some(n4a::N4aWriteStep::Member { path, .. }) => Ok(path.clone()),
            _ => Err(refusal("the current n4a write step is not a member")),
        }
    }

    pub fn member_length(&self) -> Result<u64, JsValue> {
        match &self.step {
            Some(n4a::N4aWriteStep::Member { byte_length, .. }) => Ok(*byte_length),
            _ => Err(refusal("the current n4a write step is not a member")),
        }
    }

    /// Account one payload chunk of the current member. Core compares the member's
    /// digest at the following `next_step`.
    pub fn update_member(&mut self, chunk: &[u8]) -> Result<(), JsValue> {
        self.plan
            .as_mut()
            .ok_or_else(|| refusal("n4a stream writer has no plan yet"))?
            .update_member(chunk)
            .map_err(refusal)
    }

    /// Complete the write; the container SHA-256 comes from the bytes written.
    /// Returns the receipt as JSON text.
    pub fn finish(&mut self) -> Result<String, JsValue> {
        let plan = self
            .plan
            .take()
            .ok_or_else(|| refusal("n4a stream writer has no plan yet"))?;
        receipt_to_json(&plan.finish().map_err(refusal)?)
    }
}

impl N4aStreamWriter {
    fn plan_ref(&self) -> Result<&n4a::N4aWritePlan, JsValue> {
        self.plan
            .as_ref()
            .ok_or_else(|| refusal("n4a stream writer has no plan yet"))
    }

    fn plan_with(
        &mut self,
        retained: impl Fn(&str) -> Option<n4a::N4aMemberDigest>,
    ) -> Result<(), JsValue> {
        let manifest = self
            .manifest
            .take()
            .ok_or_else(|| refusal("n4a stream writer was already planned"))?;
        let mut planned = std::mem::take(&mut self.planned);
        let supplied: std::collections::BTreeSet<String> =
            planned.iter().map(|member| member.path.clone()).collect();
        // A declared member the host did not supply comes from the base. A path
        // neither side holds stays missing and Core's plan refuses the mismatch.
        for member in &manifest.members {
            if !supplied.contains(&member.path) {
                if let Some(digest) = retained(&member.path) {
                    planned.push(n4a::N4aPlannedMember {
                        path: member.path.clone(),
                        digest,
                    });
                }
            }
        }
        self.plan = Some(n4a::N4aWritePlan::new(manifest, planned, self.budget).map_err(refusal)?);
        Ok(())
    }
}

// Mount exactly the product controllers and scheduler used by the CPU host.
// The browser supplies the Methods role calls in a separate Emscripten heap.
#[cfg(target_arch = "wasm32")]
extern crate self as n4m;
#[cfg(target_arch = "wasm32")]
#[allow(dead_code, unused_imports)]
mod bridge;
#[cfg(target_arch = "wasm32")]
pub(crate) use bridge::*;
/// `ask` has a folder of sources, which it finds only without a path of its own.
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src"]
mod with_folder {
    #[allow(dead_code, unused_imports)] // The browser needs only part of it.
    pub(crate) mod ask;
}
#[cfg(target_arch = "wasm32")]
pub(crate) use with_folder::ask;
#[cfg(target_arch = "wasm32")]
#[allow(dead_code, unused_imports)] // The comparison of preprocessings has no command.
#[path = "../../rust/nirs4all/src/charts.rs"]
mod charts;
#[cfg(target_arch = "wasm32")]
mod commands;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/conformal_rows.rs"]
mod conformal_rows;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/dataset_read.rs"]
mod dataset_read;
#[cfg(target_arch = "wasm32")]
mod datasets;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/diagnostics.rs"]
mod diagnostics;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/given_results.rs"]
mod given_results;
#[cfg(target_arch = "wasm32")]
#[allow(dead_code)] // The browser needs only part of it.
#[path = "../../rust/nirs4all/src/model_contents.rs"]
mod model_contents;
#[cfg(target_arch = "wasm32")]
#[allow(dead_code)] // The browser needs only part of it.
#[path = "../../rust/nirs4all/src/open_model.rs"]
mod open_model;
#[cfg(target_arch = "wasm32")]
#[allow(dead_code)] // The browser needs only part of it.
#[path = "../../rust/nirs4all/src/open_results.rs"]
mod open_results;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/pipeline_definition.rs"]
mod pipeline_definition;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/pipeline_robustness.rs"]
mod pipeline_robustness;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/pipeline_uncertainty.rs"]
mod pipeline_uncertainty;
#[cfg(target_arch = "wasm32")]
mod procedure_page;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/request.rs"]
mod request;
#[cfg(target_arch = "wasm32")]
mod results;
#[cfg(target_arch = "wasm32")]
#[allow(dead_code)]
#[path = "../../rust/nirs4all/src/archive_command/robustness_page.rs"]
mod robustness_page;
#[cfg(target_arch = "wasm32")]
#[allow(dead_code)] // The browser needs only part of it.
#[path = "../../rust/nirs4all/src/run_folder.rs"]
mod run_folder;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/run_models.rs"]
mod run_models;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/run_options.rs"]
mod run_options;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/run_output.rs"]
mod run_output;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/run_store.rs"]
mod run_store;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/run_watch.rs"]
mod run_watch;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/runs.rs"]
mod runs;
#[cfg(target_arch = "wasm32")]
#[allow(dead_code)] // The browser needs only part of it.
#[path = "../../rust/nirs4all/src/trained.rs"]
mod trained;
#[cfg(target_arch = "wasm32")]
#[path = "../../rust/nirs4all/src/written_recipe.rs"]
mod written_recipe;

/// A page has no path to write: the page takes the bytes of the file with [`conformal::written`].
#[cfg(target_arch = "wasm32")]
pub(crate) mod conformal {
    pub(crate) use super::conformal_rows::CALIBRATION_MEMBER;
    use super::conformal_rows::{
        calibrate_container, ConformalOptions, ConformalRows, PredictionCalibration,
    };
    use super::n4a::{write_n4a_update, N4aMemberInput, N4aMemoryBudget, OwnedN4a};
    use js_sys::Uint8Array;
    use std::cell::RefCell;
    use std::path::Path;
    use wasm_bindgen::JsValue;

    thread_local! {
        static WRITTEN: RefCell<JsValue> = const { RefCell::new(JsValue::UNDEFINED) };
    }

    /// Calibrate the model of a file, and keep a copy of the file that holds both.
    pub(crate) fn write_calibrated(
        file: &OwnedN4a,
        rows: &ConformalRows,
        options: &ConformalOptions,
        _: &Path,
        budget: N4aMemoryBudget,
    ) -> Result<PredictionCalibration, String> {
        let (calibration, manifest, bytes) = calibrate_container(file, rows, options)?;
        let member = N4aMemberInput {
            path: CALIBRATION_MEMBER,
            bytes: &bytes,
        };
        let made = write_n4a_update(file, manifest, vec![member], budget);
        let (_, made) = made.map_err(|error| error.to_string())?;
        WRITTEN.set(Uint8Array::from(&made[..]).into());
        Ok(calibration)
    }

    /// The bytes of the last file, or `undefined`.
    pub(crate) fn written() -> JsValue {
        WRITTEN.replace(JsValue::UNDEFINED)
    }
}
