//! Core-owned Archive V2 to DAG-ML Methods replay composition.
//!
//! Archive parsing and integrity remain Core-owned. DAG-ML remains the sole
//! owner of package semantics, scheduling, N4MM hydration and conformal
//! intervals.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
#[cfg(feature = "methods-dynamic")]
use std::fs::{File, OpenOptions};
#[cfg(feature = "methods-dynamic")]
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use crate::methods::{
    execute_loaded_methods_portable_refit_replay_v3, execute_loaded_methods_predictor_replay,
    inspect_methods_native_predictor_descriptor_v1, is_browser_role_package,
    MethodsPortablePredictorReplayInput, MethodsPortableRefitReplayInputV3, MethodsRuntime,
    MethodsRuntimeIdentity, MethodsRuntimeLinkage,
};
use dag_ml_core::training::PredictionSource;
use dag_ml_core::{
    build_conformal_presentation_v1, build_conformal_presentation_v2,
    deserialize_external_contract, numeric_predict_feature_content_fingerprint,
    ConformalPresentationV1, ConformalPresentationV2, ExternalDataPlanEnvelope,
    NativePredictorDescriptorV1, NumericMatrix, NumericView, ObservationId, Phase,
    PortablePredictorPackage, PortableRefitReplayOutcomeV3, PredictionKind, PredictionPartition,
    RunId, RuntimeControllerRegistry, SampleId, SampleRelation, SampleRelationSet,
    TrainingReplayOutcome, TrainingReplayRequest, EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V1,
    TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
#[cfg(feature = "methods-dynamic")]
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use crate::n4a_native_package::{
    load_native_predictor_package as load_archive_v2, load_native_refit_package as load_archive_v3,
    LoadedNativePackage,
};

#[path = "matrix_replay.rs"]
mod matrix_replay;
pub use matrix_replay::*;

/// Bind a host's X-only request to the archive's single output. Both the
/// workflow CLI and a retained experiment use the same runtime selection.
pub(crate) fn matrix_request(
    archive: &LoadedNativePackage,
    sample_ids: Vec<String>,
    x: Vec<Vec<f64>>,
    library: &Path,
    expected_hash: Option<&str>,
    run_id: &str,
    diagnostics: BTreeMap<String, serde_json::Value>,
) -> Result<MethodsArchiveMatrixPredictRequest, Box<dyn std::error::Error>> {
    let [binding] = archive.predictor_package()?.output_bindings.as_slice() else {
        return Err("workflow matrix prediction requires exactly one output binding".into());
    };
    let library = std::fs::canonicalize(library)?;
    let hash = match expected_hash {
        Some(hash) => hash.to_owned(),
        None => read_methods_library_identity(&library)?.sha256,
    };
    Ok(MethodsArchiveMatrixPredictRequest {
        sample_ids,
        x,
        expected_target_names: binding.target_names.clone(),
        methods_library_path: library,
        methods_library_sha256: hash,
        request_id: format!("predict:{run_id}"),
        outcome_id: format!("outcome:{run_id}"),
        run_id: RunId::new(run_id)?,
        warnings: Vec::new(),
        diagnostics,
    })
}

pub(crate) fn replay_matrix(
    archive: &LoadedNativePackage,
    request: MethodsArchiveMatrixPredictRequest,
) -> Result<TrainingReplayOutcome, Box<dyn std::error::Error>> {
    if archive
        .predictor_package()?
        .execution_bundle
        .native_hpo_resume_state
        .is_some()
    {
        Ok(predict_tuning_archive_v2_matrix(archive, request)?)
    } else {
        Ok(predict_methods_archive_v2_matrix(archive, request)?)
    }
}

/// Strict host-language contract for one closed Archive V2 matrix prediction.
///
/// Bindings transport this JSON shape only; Core constructs the typed run id,
/// validates the complete matrix/package identity and attests libn4m before
/// delegating to the typed product surface.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MethodsArchiveMatrixPredictJsonRequest {
    pub sample_ids: Vec<String>,
    pub x: Vec<Vec<f64>>,
    pub expected_target_names: Vec<String>,
    pub methods_library_path: PathBuf,
    pub methods_library_sha256: String,
    pub request_id: String,
    pub outcome_id: String,
    pub run_id: String,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub diagnostics: BTreeMap<String, serde_json::Value>,
}

#[cfg(feature = "methods-dynamic")]
const MAX_ATTESTED_METHODS_LIBRARY_BYTES: u64 = 64 * 1024 * 1024;
#[cfg(test)]
const CORE_METHODS_ABI_MAJOR: u64 = 2;
// This is the upstream binding's admitted ABI, not a guessed libn4m version.
// Its dynamic-library negotiation still runs against the attested snapshot.
#[cfg(test)]
const CORE_METHODS_ABI_MINOR: u64 = crate::methods_contracts::METHODS_RUNTIME_ABI_MINOR as u64;

struct AttestedMethodsLibrary {
    source_canonical_path: PathBuf,
    sha256: String,
    /// Attested bytes of a dynamic library, copied into its private snapshot.
    /// A linked build never reads or copies its image.
    #[cfg(feature = "methods-dynamic")]
    bytes: Vec<u8>,
}

/// Retain the actual owner runtime error across process-identity retries. Older
/// transports render its Display text; native actions retain its source chain.
#[derive(Clone, Debug)]
struct SharedMethodsAbiError(Arc<dyn std::error::Error + Send + Sync>);
impl fmt::Display for SharedMethodsAbiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}
impl std::error::Error for SharedMethodsAbiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref())
    }
}
#[cfg(test)]
impl From<&str> for SharedMethodsAbiError {
    fn from(value: &str) -> Self {
        Self(Arc::new(replay_error(value)))
    }
}

/// The one process-wide Methods runtime container, shared by both runtime
/// features. A `methods-dynamic` build fills it with a private byte-attested
/// snapshot of the selected file; a `methods-linked` build fills it with the
/// image the system loader mapped, which is never copied or reopened.
struct ConfiguredMethodsLibrary {
    source_canonical_path: PathBuf,
    sha256: String,
    /// File whose symbols execute: the private snapshot (dynamic) or the
    /// mapped image itself (linked).
    snapshot_path: PathBuf,
    abi_error: Option<SharedMethodsAbiError>,
    /// Owns the private snapshot; always `None` in a linked build.
    _snapshot_directory: Option<TempDir>,
}

static CONFIGURED_METHODS_LIBRARY: OnceLock<Mutex<Option<ConfiguredMethodsLibrary>>> =
    OnceLock::new();

/// Typed current-cohort input for a target-bound Archive V3 full-refit replay.
///
/// `supplemental_controllers` is deliberately invocation-local and owns only
/// the non-Methods controllers declared by the persisted V3 plan. Core never
/// interprets, hydrates, or caches model artifacts itself: DAG-ML owns all
/// package validation, scheduler execution, and Methods N4MM lifecycle.
pub struct MethodsArchiveRefitRequestV3 {
    pub request: TrainingReplayRequest,
    pub data_envelopes: BTreeMap<String, ExternalDataPlanEnvelope>,
    pub methods_inputs: BTreeMap<String, NumericView>,
    pub methods_library_path: PathBuf,
    pub supplemental_controllers: RuntimeControllerRegistry,
    pub outcome_id: String,
    pub run_id: RunId,
    pub warnings: Vec<String>,
    pub diagnostics: BTreeMap<String, serde_json::Value>,
}

/// JSON inputs accepted by host-language bindings for callback-free replay.
///
/// The JSON documents remain DAG-ML contracts. Core only performs the strict
/// host-boundary conversion needed to call the typed aggregate entry point.
/// Archive parsing still happens first, and neither callbacks nor serialized
/// Python model handles are part of this surface.
pub struct MethodsArchiveReplayJsonRequest {
    pub request_json: String,
    pub data_envelopes_json: String,
    pub methods_inputs_json: String,
    pub methods_library_path: PathBuf,
    pub outcome_id: String,
    pub run_id: String,
    pub warnings_json: String,
    pub diagnostics_json: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MethodsDatasetJson {
    sample_ids: Vec<String>,
    x: Vec<Vec<f64>>,
    #[serde(default)]
    y: Option<Vec<Vec<f64>>>,
    target_names: Vec<String>,
}

fn parse_contract<T>(json: &str, label: &str) -> Result<T, NativeMethodsReplayError>
where
    T: DeserializeOwned + Serialize,
{
    deserialize_external_contract(json, label, |detail| {
        dag_ml_core::DagMlError::CampaignValidation(detail)
    })
    .map_err(|error| replay_error(format!("DAG-ML rejected {label}: {error}")))
}

fn methods_dataset_from_json(
    input: MethodsDatasetJson,
    label: &str,
) -> Result<NumericView, NativeMethodsReplayError> {
    if input.y.is_some() {
        return Err(replay_error(format!(
            "{label} is a PREDICT input and must not contain target values"
        )));
    }
    let sample_ids = input
        .sample_ids
        .into_iter()
        .map(SampleId::new)
        .collect::<dag_ml_core::Result<Vec<_>>>()
        .map_err(|error| replay_error(format!("DAG-ML rejected {label}: {error}")))?;
    let dataset = NumericView {
        y_validity_masks: None,
        sample_ids,
        x: matrix_from_rows(input.x, &format!("{label}.x"))?,
        y: None,
        target_names: input.target_names,
    };
    dataset
        .validate(label, false)
        .map_err(|error| replay_error(format!("DAG-ML rejected {label}: {error}")))?;
    Ok(dataset)
}

#[cfg(feature = "methods-dynamic")]
fn hash_reader(
    mut reader: impl Read,
    label: &str,
) -> Result<(String, Vec<u8>), NativeMethodsReplayError> {
    let mut bytes = Vec::new();
    reader
        .by_ref()
        .take(MAX_ATTESTED_METHODS_LIBRARY_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| replay_error(format!("cannot read {label}: {error}")))?;
    if bytes.len() as u64 > MAX_ATTESTED_METHODS_LIBRARY_BYTES {
        return Err(replay_error(format!(
            "{label} exceeds the {MAX_ATTESTED_METHODS_LIBRARY_BYTES} byte limit"
        )));
    }
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    Ok((sha256, bytes))
}

fn attest_methods_library(
    path: &Path,
    expected_sha256: &str,
) -> Result<AttestedMethodsLibrary, NativeMethodsReplayError> {
    let attested = read_methods_library_identity(path)?;
    if attested.sha256 != expected_sha256 {
        return Err(replay_error(format!(
            "libn4m SHA-256 identity mismatch: expected {expected_sha256}, got {}",
            attested.sha256
        )));
    }
    Ok(attested)
}

fn canonical_path_matches_request(canonical: &Path, requested: &Path) -> bool {
    if canonical == requested {
        return true;
    }

    #[cfg(windows)]
    {
        differs_only_by_windows_verbatim_prefix(canonical, requested)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(windows)]
fn differs_only_by_windows_verbatim_prefix(canonical: &Path, requested: &Path) -> bool {
    use std::os::windows::ffi::OsStrExt;

    let canonical = canonical.as_os_str().encode_wide().collect::<Vec<_>>();
    let requested = requested.as_os_str().encode_wide().collect::<Vec<_>>();
    windows_verbatim_prefix_matches(&canonical, &requested)
}

#[cfg(any(windows, test))]
fn windows_verbatim_prefix_matches(canonical: &[u16], requested: &[u16]) -> bool {
    const VERBATIM: &[u16] = &[b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];
    const VERBATIM_UNC: &[u16] = &[
        b'\\' as u16,
        b'\\' as u16,
        b'?' as u16,
        b'\\' as u16,
        b'U' as u16,
        b'N' as u16,
        b'C' as u16,
        b'\\' as u16,
    ];
    const UNC: &[u16] = &[b'\\' as u16, b'\\' as u16];

    if let Some(rest) = canonical.strip_prefix(VERBATIM_UNC) {
        return requested
            .strip_prefix(UNC)
            .is_some_and(|requested_rest| requested_rest == rest);
    }
    let Some(rest) = canonical.strip_prefix(VERBATIM) else {
        return false;
    };
    let drive_absolute = rest.len() >= 3
        && ((b'A' as u16..=b'Z' as u16).contains(&rest[0])
            || (b'a' as u16..=b'z' as u16).contains(&rest[0]))
        && rest[1] == b':' as u16
        && rest[2] == b'\\' as u16;
    drive_absolute && rest == requested
}

fn read_methods_library_identity(
    path: &Path,
) -> Result<AttestedMethodsLibrary, NativeMethodsReplayError> {
    if !path.is_absolute() {
        return Err(replay_error("libn4m path must be absolute"));
    }
    let link_metadata = std::fs::symlink_metadata(path)
        .map_err(|error| replay_error(format!("cannot inspect libn4m identity: {error}")))?;
    if link_metadata.file_type().is_symlink() || !link_metadata.is_file() {
        return Err(replay_error(
            "libn4m identity must name a regular non-symlink file",
        ));
    }
    #[cfg(feature = "methods-dynamic")]
    if link_metadata.len() > MAX_ATTESTED_METHODS_LIBRARY_BYTES {
        return Err(replay_error(format!(
            "attested libn4m exceeds the {MAX_ATTESTED_METHODS_LIBRARY_BYTES} byte limit"
        )));
    }
    let source_canonical_path = std::fs::canonicalize(path)
        .map_err(|error| replay_error(format!("cannot canonicalize libn4m identity: {error}")))?;
    if !canonical_path_matches_request(&source_canonical_path, path) {
        return Err(replay_error(
            "libn4m path must be canonical and contain no symlink components",
        ));
    }
    // Linked: the owner compares the file with the mapped image and refuses any
    // other file, including a byte-identical copy; nothing is opened or hashed here.
    #[cfg(feature = "methods-linked")]
    {
        linked_methods_library_identity(source_canonical_path)
    }
    #[cfg(feature = "methods-dynamic")]
    {
        let file = File::open(path)
            .map_err(|error| replay_error(format!("cannot open attested libn4m: {error}")))?;
        let opened_metadata = file
            .metadata()
            .map_err(|error| replay_error(format!("cannot inspect opened libn4m: {error}")))?;
        if !opened_metadata.is_file() || opened_metadata.len() != link_metadata.len() {
            return Err(replay_error(
                "libn4m identity changed while opening the attested file",
            ));
        }
        let (actual, bytes) = hash_reader(file, "attested libn4m")?;
        Ok(AttestedMethodsLibrary {
            source_canonical_path,
            sha256: actual,
            bytes,
        })
    }
}

/// Attest a caller path against the libn4m image the loader mapped before
/// `main`. DAG-ML's linked runtime owns the comparison (device and inode of the
/// mapped file) and the one-time SHA-256 of that image.
#[cfg(feature = "methods-linked")]
fn linked_methods_library_identity(
    source_canonical_path: PathBuf,
) -> Result<AttestedMethodsLibrary, NativeMethodsReplayError> {
    let identity = MethodsRuntime::configure(&source_canonical_path)
        .and_then(|runtime| runtime.identity())
        .map_err(|error| {
            replay_error(format!(
                "libn4m `{}` is not usable by this methods-linked build: {error}",
                source_canonical_path.display()
            ))
        })?;
    Ok(AttestedMethodsLibrary {
        source_canonical_path: identity.library_path,
        sha256: identity.library_sha256,
    })
}

fn ensure_same_configured_methods_library(
    configured: &ConfiguredMethodsLibrary,
    attested: &AttestedMethodsLibrary,
) -> Result<PathBuf, NativeMethodsReplayError> {
    let snapshot_path = std::fs::canonicalize(&configured.snapshot_path).map_err(|error| {
        replay_error(format!(
            "cannot canonicalize configured libn4m snapshot `{}`: {error}",
            configured.snapshot_path.display()
        ))
    })?;
    let path_matches = configured.source_canonical_path == attested.source_canonical_path
        || snapshot_path == attested.source_canonical_path;
    if !path_matches || configured.sha256 != attested.sha256 {
        return Err(replay_error(format!(
            "libn4m process identity is already fixed to `{}` at SHA-256 {}; requested `{}` at SHA-256 {}",
            configured.source_canonical_path.display(),
            configured.sha256,
            attested.source_canonical_path.display(),
            attested.sha256
        )));
    }
    if let Some(error) = &configured.abi_error {
        return Err(replay_error(format!(
            "the configured libn4m process identity failed Methods ABI verification: {error}"
        )));
    }
    Ok(snapshot_path)
}

#[cfg(feature = "methods-dynamic")]
fn write_attested_methods_snapshot(
    attested: &AttestedMethodsLibrary,
) -> Result<(TempDir, PathBuf), NativeMethodsReplayError> {
    let directory = tempfile::Builder::new()
        .prefix("nirs4all-core-libn4m-")
        .tempdir()
        .map_err(|error| replay_error(format!("cannot create private libn4m snapshot: {error}")))?;
    let file_name = attested
        .source_canonical_path
        .file_name()
        .ok_or_else(|| replay_error("attested libn4m path has no file name"))?;
    let snapshot_path = directory.path().join(file_name);
    let mut snapshot = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&snapshot_path)
        .map_err(|error| replay_error(format!("cannot create private libn4m snapshot: {error}")))?;
    snapshot
        .write_all(&attested.bytes)
        .and_then(|()| snapshot.sync_all())
        .map_err(|error| {
            replay_error(format!("cannot persist private libn4m snapshot: {error}"))
        })?;
    drop(snapshot);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&snapshot_path, std::fs::Permissions::from_mode(0o400)).map_err(
            |error| replay_error(format!("cannot protect private libn4m snapshot: {error}")),
        )?;
    }
    #[cfg(not(unix))]
    {
        let mut permissions = std::fs::metadata(&snapshot_path)
            .map_err(|error| replay_error(format!("cannot inspect libn4m snapshot: {error}")))?
            .permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&snapshot_path, permissions).map_err(|error| {
            replay_error(format!("cannot protect private libn4m snapshot: {error}"))
        })?;
    }

    let (snapshot_sha256, _) = hash_reader(
        File::open(&snapshot_path)
            .map_err(|error| replay_error(format!("cannot reopen libn4m snapshot: {error}")))?,
        "private libn4m snapshot",
    )?;
    if snapshot_sha256 != attested.sha256 {
        return Err(replay_error(
            "private libn4m snapshot does not match the attested source bytes",
        ));
    }
    let snapshot_path = std::fs::canonicalize(&snapshot_path).map_err(|error| {
        replay_error(format!(
            "cannot canonicalize private libn4m snapshot: {error}"
        ))
    })?;
    Ok((directory, snapshot_path))
}

/// Process that wrote the private snapshot and owns its removal at exit.
#[cfg(all(feature = "methods-dynamic", unix))]
static SNAPSHOT_OWNER_PROCESS: OnceLock<u32> = OnceLock::new();

/// Remove the private snapshot when this process exits.
///
/// The snapshot must exist for the whole process: the owner runtime
/// re-resolves and re-reads it by path before native calls and to report its
/// identity, so it cannot be unlinked once loaded. Its directory is held by a
/// process-wide static, which Rust never drops, so without this every dynamic
/// process would leave one snapshot behind. On Unix an exiting process may
/// unlink a file it still maps. A forked child inherits this handler but not
/// ownership: it never removes its parent's snapshot. Windows cannot delete a
/// loaded DLL; there the snapshot stays (a supervising parent, as in
/// `nirs4all-core-archive`, removes its private temporary root).
#[cfg(all(feature = "methods-dynamic", unix))]
fn remove_private_snapshot_at_exit() {
    extern "C" {
        fn atexit(callback: extern "C" fn()) -> std::os::raw::c_int;
    }
    extern "C" fn remove() {
        if SNAPSHOT_OWNER_PROCESS.get() != Some(&std::process::id()) {
            return;
        }
        let Some(lock) = CONFIGURED_METHODS_LIBRARY.get() else {
            return;
        };
        // Never wait at exit: a thread still holding the lock keeps the snapshot.
        let mut configured = match lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        let Some(configured) = configured.as_mut() else {
            return;
        };
        if let Some(directory) = configured._snapshot_directory.take() {
            // Only the exact snapshot file, then its now-empty private directory.
            if std::fs::remove_file(&configured.snapshot_path).is_ok() {
                let _ = std::fs::remove_dir(directory.path());
            }
            // The directory is removed above or deliberately kept; never recurse.
            let _ = directory.keep();
        }
    }
    if SNAPSHOT_OWNER_PROCESS.set(std::process::id()).is_ok() {
        // SAFETY: `remove` is a plain `extern "C"` function with no arguments
        // that never unwinds; registration failure only keeps the snapshot.
        unsafe {
            atexit(remove);
        }
    }
}

fn configure_attested_methods_library(
    path: &Path,
    expected_sha256: &str,
) -> Result<PathBuf, NativeMethodsReplayError> {
    if expected_sha256.len() != 64
        || !expected_sha256
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(replay_error(
            "libn4m SHA-256 identity must be 64 lowercase hexadecimal characters",
        ));
    }
    let attested = attest_methods_library(path, expected_sha256)?;
    configure_methods_library_identity(attested)
}

fn configure_methods_library_identity(
    attested: AttestedMethodsLibrary,
) -> Result<PathBuf, NativeMethodsReplayError> {
    configure_methods_library_identity_typed(attested).map_err(replay_error)
}

fn configure_methods_library_identity_typed(
    attested: AttestedMethodsLibrary,
) -> dag_ml_core::artifact_facets::FacetResult<PathBuf> {
    use dag_ml_core::artifact_facets::FacetRefusal;
    let unavailable = |source: NativeMethodsReplayError| FacetRefusal::RuntimeUnavailable {
        source: Box::new(source),
    };
    let lock = CONFIGURED_METHODS_LIBRARY.get_or_init(|| Mutex::new(None));
    let mut configured = lock
        .lock()
        .map_err(|_| unavailable(replay_error("libn4m process identity lock is poisoned")))?;
    if let Some(existing) = configured.as_ref() {
        // Check source identity before replaying a cached ABI failure.
        if let Some(error) = &existing.abi_error {
            if existing.source_canonical_path == attested.source_canonical_path
                && existing.sha256 == attested.sha256
            {
                return Err(FacetRefusal::RuntimeUnavailable {
                    source: Box::new(error.clone()),
                });
            }
        }
        return ensure_same_configured_methods_library(existing, &attested).map_err(unavailable);
    }
    // Linked: the mapped image is the runtime. There is no snapshot, no copy and
    // no `dlopen`, so a second image never enters the process.
    #[cfg(feature = "methods-linked")]
    let (snapshot_directory, snapshot_path) = (None, attested.source_canonical_path.clone());
    #[cfg(feature = "methods-dynamic")]
    let (snapshot_directory, snapshot_path) = {
        let (directory, path) = write_attested_methods_snapshot(&attested).map_err(unavailable)?;
        #[cfg(unix)]
        remove_private_snapshot_at_exit();
        (Some(directory), path)
    };
    let abi_error = MethodsRuntime::configure(&snapshot_path)
        .err()
        .map(|source| SharedMethodsAbiError(Arc::new(source)));
    #[cfg(feature = "methods-dynamic")]
    if abi_error.is_none() {
        let _ = n4m::configure_library(&snapshot_path);
    }
    *configured = Some(ConfiguredMethodsLibrary {
        source_canonical_path: attested.source_canonical_path,
        sha256: attested.sha256,
        snapshot_path: snapshot_path.clone(),
        abi_error: abi_error.clone(),
        _snapshot_directory: snapshot_directory,
    });
    if let Some(source) = abi_error {
        return Err(FacetRefusal::RuntimeUnavailable {
            source: Box::new(source),
        });
    }
    Ok(snapshot_path)
}

/// Resolve a training/replay source path through the same process-global,
/// byte-attested snapshot authority used by the explicit SHA-256 preflight.
/// Historical callers need not supply a new field: the first call records the
/// exact source digest, and a later pinned preflight must match it exactly.
pub fn configure_methods_runtime_for_source(
    path: &Path,
) -> Result<MethodsRuntime, NativeMethodsReplayError> {
    let canonical = std::fs::canonicalize(path)
        .map_err(|error| replay_error(format!("cannot canonicalize libn4m source: {error}")))?;
    let attested = read_methods_library_identity(&canonical)?;
    let snapshot_path = configure_methods_library_identity(attested)?;
    MethodsRuntime::configure(&snapshot_path).map_err(|error| {
        replay_error(format!(
            "cannot open the process-attested Methods runtime: {error}"
        ))
    })
}

/// Configure the existing process-attested snapshot against an explicit digest.
/// Native owner actions call this only after static admission has succeeded.
/// Keeping the original error typed lets that action distinguish an unavailable
/// runtime from an owner or operation refusal without changing older routes.
pub(crate) fn configure_attested_methods_runtime(
    path: &Path,
    expected_sha256: &str,
) -> dag_ml_core::artifact_facets::FacetResult<MethodsRuntime> {
    use dag_ml_core::artifact_facets::FacetRefusal;
    if expected_sha256.len() != 64
        || !expected_sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(FacetRefusal::InvalidPayload {
            detail: "libn4m SHA-256 must be 64 lowercase hexadecimal characters".into(),
        });
    }
    let attested = attest_methods_library(path, expected_sha256).map_err(|source| {
        FacetRefusal::RuntimeUnavailable {
            source: Box::new(source),
        }
    })?;
    let snapshot_path = configure_methods_library_identity_typed(attested)?;
    MethodsRuntime::configure(&snapshot_path).map_err(|source| FacetRefusal::RuntimeUnavailable {
        source: Box::new(source),
    })
}

/// Attest and configure the exact libn4m identity used by Archive V2 replay.
///
/// This closed preflight hashes a canonical, non-symlink source file, loads a
/// private snapshot of those already-attested bytes, and creates then drops a
/// native context to verify the upstream n4m ABI contract. The first successful
/// call fixes both source path and SHA-256 for the process. No runtime path,
/// native handle, archive input, callback or numerical result is returned.
///
/// A `methods-linked` build never loads or copies a file: the path must name
/// the single libn4m image the system loader mapped (a byte-identical copy is
/// refused) and the digest is the owner's one-time digest of that image.
pub fn preflight_methods_archive_v2_library(
    methods_library_path: impl AsRef<Path>,
    methods_library_sha256: &str,
) -> Result<(), NativeMethodsReplayError> {
    configure_attested_methods_library(methods_library_path.as_ref(), methods_library_sha256)
        .map(|_| ())
}

/// How the Methods runtime of this build reaches libn4m: one of the exclusive
/// `methods-dynamic` (default) and `methods-linked` Core features.
pub const METHODS_RUNTIME_LINKAGE: MethodsRuntimeLinkage = MethodsRuntime::LINKAGE;

/// Attested identity of the libn4m image executing this process's Methods calls.
///
/// `runtime` is the DAG-ML owner identity read through the public C ABI of the
/// executing image: linkage, file, SHA-256, ABI, version, git revision and build
/// information. Its `library_path` is the private snapshot in a dynamic build
/// and the mapped image in a linked build; `source_library_path` is the file the
/// caller attested.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct MethodsRuntimeAttestation {
    pub source_library_path: PathBuf,
    #[serde(flatten)]
    pub runtime: MethodsRuntimeIdentity,
}

/// Report the libn4m image this process executes, in either runtime mode.
///
/// A linked build reads the attested mapped image and needs no prior call. A
/// dynamic build reports the library fixed by the first successful
/// [`preflight_methods_archive_v2_library`] (or any Core entry that took a
/// library path) and refuses before that, because no file has been selected.
pub fn methods_runtime_attestation() -> Result<MethodsRuntimeAttestation, NativeMethodsReplayError>
{
    #[cfg(feature = "methods-linked")]
    let (source_library_path, runtime) = {
        let runtime = MethodsRuntime::linked().map_err(replay_error)?;
        (runtime.library_path().to_path_buf(), runtime)
    };
    #[cfg(feature = "methods-dynamic")]
    let (source_library_path, runtime) = {
        let lock = CONFIGURED_METHODS_LIBRARY.get_or_init(|| Mutex::new(None));
        let configured = lock
            .lock()
            .map_err(|_| replay_error("libn4m process identity lock is poisoned"))?;
        let configured = configured.as_ref().ok_or_else(|| {
            replay_error(
                "no libn4m is configured in this process; attest one first with \
                 preflight_methods_archive_v2_library",
            )
        })?;
        if let Some(error) = &configured.abi_error {
            return Err(replay_error(format!(
                "the configured libn4m process identity failed Methods ABI verification: {error}"
            )));
        }
        let runtime = MethodsRuntime::configure(&configured.snapshot_path).map_err(replay_error)?;
        (configured.source_canonical_path.clone(), runtime)
    };
    Ok(MethodsRuntimeAttestation {
        source_library_path,
        runtime: runtime.identity().map_err(replay_error)?,
    })
}

/// Derive and attest every native predictor carried by an Archive V2.
///
/// Core binds the inventoried archive member to DAG-ML's artifact reference,
/// then delegates complete N4MM inspection and controller policy to DAG-ML and
/// Methods. Historical V2 packages without an embedded descriptor remain
/// readable: their descriptor is derived from the native bytes here. A newer
/// embedded descriptor is accepted only when it exactly matches that result.
pub fn inspect_methods_archive_v2_predictors(
    archive: &LoadedNativePackage,
    methods_library_path: impl AsRef<Path>,
    methods_library_sha256: &str,
) -> Result<Vec<NativePredictorDescriptorV1>, NativeMethodsReplayError> {
    let package = load_v2_predictor_package(archive)?;
    configure_attested_methods_library(methods_library_path.as_ref(), methods_library_sha256)?;
    inspect_package_native_predictors(archive, &package)
}

fn inspect_package_native_predictors(
    archive: &LoadedNativePackage,
    package: &PortablePredictorPackage,
) -> Result<Vec<NativePredictorDescriptorV1>, NativeMethodsReplayError> {
    require_configured_archive_methods_abi(archive, "Archive V2")?;
    let mut descriptors = Vec::new();
    for record in &package.execution_bundle.refit_artifacts {
        let artifact = &record.artifact;
        if artifact.kind != "n4m_model" {
            continue;
        }
        let bytes = archive
            .state_member(artifact.id.as_str())
            .map_err(replay_error)?;
        if artifact.backend != Some(dag_ml_core::ArtifactBackend::Raw)
            || package
                .execution_bundle
                .raw_artifact_payloads
                .get(&artifact.id)
                .map(|bytes| &**bytes)
                != Some(bytes)
        {
            return Err(replay_error(
                "native predictor differs from owner-validated physical state",
            ));
        }
        let derived =
            inspect_methods_native_predictor_descriptor_v1(artifact, bytes).map_err(|error| {
                replay_error(format!(
                    "DAG-ML/Methods refused Archive V2 predictor `{}`: {error}",
                    artifact.id
                ))
            })?;
        if artifact
            .native_predictor_descriptor
            .as_ref()
            .is_some_and(|embedded| embedded != &derived)
        {
            return Err(replay_error(format!(
                "Archive V2 predictor `{}` does not match its native descriptor",
                artifact.id
            )));
        }
        if derived.format_version >= 2
            && artifact
                .native_predictor_descriptor
                .as_ref()
                .is_none_or(|embedded| derived.format_version == 2 && embedded.pipeline.is_none())
        {
            return Err(replay_error(format!(
                "Core Archive V2 modern N4MM `{}` requires its content-bound embedded descriptor",
                artifact.id
            )));
        }
        descriptors.push(derived);
    }

    if descriptors.is_empty() {
        return Err(replay_error(
            "Archive V2 N4MM declarations do not exactly cover DAG-ML refit predictors",
        ));
    }
    Ok(descriptors)
}

fn validate_methods_archive_matrix_outcome(
    outcome: &TrainingReplayOutcome,
    sample_ids: &[SampleId],
    target_names: &[String],
    output_binding_id: &str,
) -> Result<(), NativeMethodsReplayError> {
    outcome.validate().map_err(|error| {
        replay_error(format!(
            "DAG-ML returned an invalid replay outcome: {error}"
        ))
    })?;
    let [output] = outcome.outputs.as_slice() else {
        return Err(replay_error(
            "Archive V2 matrix prediction returned an ambiguous output set",
        ));
    };
    if output.binding.binding_id != output_binding_id || output.binding.target_names != target_names
    {
        return Err(replay_error(
            "Archive V2 matrix prediction output binding or target order changed",
        ));
    }
    let [prediction] = output.predictions.as_slice() else {
        return Err(replay_error(
            "Archive V2 matrix prediction requires exactly one terminal prediction block",
        ));
    };
    if prediction.partition != PredictionPartition::Final
        || prediction.sample_ids != sample_ids
        || prediction.target_names != target_names
    {
        return Err(replay_error(
            "Archive V2 matrix prediction changed terminal partition, sample order or target order",
        ));
    }
    if prediction.values.len() != sample_ids.len()
        || prediction
            .values
            .iter()
            .any(|row| row.len() != target_names.len())
        || prediction
            .values
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
    {
        return Err(replay_error(
            "Archive V2 matrix prediction returned an invalid or non-finite result matrix",
        ));
    }
    Ok(())
}

fn parse_json_request(
    input: MethodsArchiveReplayJsonRequest,
) -> Result<MethodsArchivePredictRequest, NativeMethodsReplayError> {
    let request = TrainingReplayRequest::from_json(&input.request_json)
        .map_err(|error| replay_error(format!("DAG-ML rejected replay request: {error}")))?;
    let data_envelopes = parse_contract::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        &input.data_envelopes_json,
        "Methods replay data envelope map",
    )?;
    for (key, envelope) in &data_envelopes {
        envelope.validate().map_err(|error| {
            replay_error(format!(
                "DAG-ML rejected Methods replay data envelope `{key}`: {error}"
            ))
        })?;
    }
    let raw_inputs = parse_contract::<BTreeMap<String, MethodsDatasetJson>>(
        &input.methods_inputs_json,
        "Methods replay input map",
    )?;
    let methods_inputs = raw_inputs
        .into_iter()
        .map(|(key, dataset)| {
            let label = format!("Methods replay input `{key}`");
            Ok((key, methods_dataset_from_json(dataset, &label)?))
        })
        .collect::<Result<BTreeMap<_, _>, NativeMethodsReplayError>>()?;
    let warnings = parse_contract::<Vec<String>>(&input.warnings_json, "Methods replay warnings")?;
    let diagnostics = parse_contract::<BTreeMap<String, serde_json::Value>>(
        &input.diagnostics_json,
        "Methods replay diagnostics",
    )?;
    let run_id = RunId::new(&input.run_id)
        .map_err(|error| replay_error(format!("DAG-ML rejected replay run_id: {error}")))?;
    Ok(MethodsArchivePredictRequest {
        request,
        data_envelopes,
        methods_inputs,
        methods_library_path: input.methods_library_path,
        outcome_id: input.outcome_id,
        run_id,
        warnings,
        diagnostics,
    })
}

/// Replay a Core-validated Archive V2 through the registered Methods runtime.
///
/// The archive is opened before this function is called, so malformed ZIPs,
/// inventory drift and untrusted members are refused by Core before DAG-ML sees
/// package bytes. No Python callback, model handle or estimator is accepted.
pub fn replay_methods_archive_v2(
    archive: &LoadedNativePackage,
    input: MethodsArchivePredictRequest,
) -> Result<TrainingReplayOutcome, NativeMethodsReplayError> {
    let package = load_v2_predictor_package(archive)?;
    validate_methods_replay_inputs(&input.request, &input.data_envelopes, &input.methods_inputs)?;
    configure_methods_runtime_for_source(&input.methods_library_path)?;
    require_configured_archive_methods_abi(archive, "Archive V2")?;
    replay_methods_predictor_package(&package, input)
}

/// Execute one closed, X-only Archive V2 Methods prediction.
///
/// This is the product-host surface for Studio and other Rust orchestrators.
/// It derives every DAG-ML replay contract through upstream constructors,
/// attests the exact native Methods library, then configures the process-global
/// runtime only after package, binding, target, identity and matrix validation.
/// It never fits, refits, calls Python or selects a fallback implementation.
pub fn predict_methods_archive_v2_matrix(
    archive: &LoadedNativePackage,
    input: MethodsArchiveMatrixPredictRequest,
) -> Result<TrainingReplayOutcome, NativeMethodsReplayError> {
    let package = load_v2_predictor_package(archive)?;
    let expected_library_sha256 = input.methods_library_sha256.clone();
    let MethodsArchiveMatrixPredictComposition {
        input,
        sample_ids,
        target_names,
        output_binding_id,
    } = compose_methods_archive_matrix_predict(&package, input)?;
    let snapshot_path =
        configure_attested_methods_library(&input.methods_library_path, &expected_library_sha256)?;
    // The role-pipeline controller checks the models of JavaScript `run` itself.
    if !is_browser_role_package(&package) {
        inspect_package_native_predictors(archive, &package)?;
    }
    require_configured_archive_methods_abi(archive, "Archive V2")?;
    let mut input = input;
    input.methods_library_path = snapshot_path;
    let outcome = replay_methods_predictor_package(&package, input)?;
    validate_methods_archive_matrix_outcome(
        &outcome,
        &sample_ids,
        &target_names,
        &output_binding_id,
    )?;
    Ok(outcome)
}

/// Replay the bounded native HPO RolePipeline model, including its exact archive closure.
/// RolePipeline artifacts are hydrated and inspected by the native DAG controller;
/// they are distinct from the legacy N4MM matrix-profile artifacts.
pub fn predict_tuning_archive_v2_matrix(
    archive: &LoadedNativePackage,
    input: MethodsArchiveMatrixPredictRequest,
) -> Result<TrainingReplayOutcome, NativeMethodsReplayError> {
    let package = load_v2_predictor_package(archive)?;
    if package.execution_bundle.native_hpo_resume_state.is_none()
        || package.template.graph.nodes.len() != 1
        || package.template.graph.nodes[0].params.get("native_profile")
            != Some(&serde_json::json!("n4m.pls_role_pipeline.v1"))
        || package.execution_bundle.refit_artifacts.is_empty()
        || package
            .execution_bundle
            .refit_artifacts
            .iter()
            .any(|record| {
                record.artifact.kind != "methods_role_pipeline"
                    || record.artifact.controller_id.as_str()
                        != "controller:methods.native.regression"
                    || record.artifact.backend != Some(dag_ml_core::ArtifactBackend::Raw)
            })
    {
        return Err(replay_error(
            "tuning prediction requires the official native PLS RolePipeline HPO profile",
        ));
    }
    let expected_library_sha256 = input.methods_library_sha256.clone();
    let MethodsArchiveMatrixPredictComposition {
        input,
        sample_ids,
        target_names,
        output_binding_id,
    } = compose_methods_archive_matrix_predict(&package, input)?;
    let snapshot_path =
        configure_attested_methods_library(&input.methods_library_path, &expected_library_sha256)?;
    require_configured_archive_methods_abi(archive, "Archive V2")?;
    let mut input = input;
    input.methods_library_path = snapshot_path;
    let outcome = replay_methods_predictor_package(&package, input)?;
    validate_methods_archive_matrix_outcome(
        &outcome,
        &sample_ids,
        &target_names,
        &output_binding_id,
    )?;
    Ok(outcome)
}

/// Replay RolePipeline calibration through the scalar presentation supported
/// by DAG-ML, retaining its native interval block and validated replay closure.
pub(crate) fn predict_tuning_archive_v2_calibrated(
    archive: &LoadedNativePackage,
    input: MethodsArchiveMatrixPredictRequest,
) -> Result<serde_json::Value, NativeMethodsReplayError> {
    let package = load_v2_predictor_package(archive)?;
    let composition = compose_methods_archive_matrix_predict(&package, input.clone())?;
    let request_json = serde_json::to_string(&composition.input.request).map_err(replay_error)?;
    let outcome = replay_matrix(archive, input).map_err(replay_error)?;
    let result = crate::conformal_json::calibrated_prediction_json(
        &serde_json::to_string(&package).map_err(replay_error)?,
        &request_json,
        &serde_json::to_string(&outcome).map_err(replay_error)?,
    )
    .map_err(replay_error)?;
    serde_json::from_str(&result).map_err(replay_error)
}

/// Execute the closed X-only product surface and return DAG-ML's Archive-bound
/// multi-target conformal presentation. Core supplies the archive digest and
/// descriptors inspected from the inventoried N4MM bytes; it does not
/// calculate or reshape intervals.
pub fn predict_methods_archive_v2_matrix_conformal_presentation_v2(
    archive: &LoadedNativePackage,
    input: MethodsArchiveMatrixPredictRequest,
) -> Result<ConformalPresentationV2, NativeMethodsReplayError> {
    let package = load_v2_predictor_package(archive)?;
    let expected_library_sha256 = input.methods_library_sha256.clone();
    let MethodsArchiveMatrixPredictComposition {
        input,
        sample_ids,
        target_names,
        output_binding_id,
    } = compose_methods_archive_matrix_predict(&package, input)?;
    let request = input.request.clone();
    let snapshot_path =
        configure_attested_methods_library(&input.methods_library_path, &expected_library_sha256)?;
    let native_predictors = inspect_package_native_predictors(archive, &package)?;
    require_configured_archive_methods_abi(archive, "Archive V2")?;
    let mut input = input;
    input.methods_library_path = snapshot_path;
    let outcome = replay_methods_predictor_package(&package, input)?;
    validate_methods_archive_matrix_outcome(
        &outcome,
        &sample_ids,
        &target_names,
        &output_binding_id,
    )?;
    build_conformal_presentation_v2(
        archive.reference().archive_sha256(),
        &package,
        &request,
        &outcome,
        &native_predictors,
    )
    .map_err(|error| {
        replay_error(format!(
            "DAG-ML could not build Core Archive V2 conformal presentation V2: {error}"
        ))
    })
}

/// Execute the closed Archive V2 matrix surface from a strict JSON binding.
///
/// The returned JSON is DAG-ML's validated replay outcome. Host bindings do
/// not compose replay envelopes, choose controllers or post-process values.
pub fn predict_methods_archive_v2_matrix_json(
    archive: &LoadedNativePackage,
    input_json: &str,
) -> Result<String, NativeMethodsReplayError> {
    let input = parse_contract::<MethodsArchiveMatrixPredictJsonRequest>(
        input_json,
        "Archive V2 matrix prediction request",
    )?;
    let run_id = RunId::new(&input.run_id).map_err(|error| {
        replay_error(format!("DAG-ML rejected matrix prediction run_id: {error}"))
    })?;
    let outcome = predict_methods_archive_v2_matrix(
        archive,
        MethodsArchiveMatrixPredictRequest {
            sample_ids: input.sample_ids,
            x: input.x,
            expected_target_names: input.expected_target_names,
            methods_library_path: input.methods_library_path,
            methods_library_sha256: input.methods_library_sha256,
            request_id: input.request_id,
            outcome_id: input.outcome_id,
            run_id,
            warnings: input.warnings,
            diagnostics: input.diagnostics,
        },
    )?;
    serde_json::to_string(&outcome).map_err(|error| {
        replay_error(format!(
            "cannot serialize Archive V2 matrix prediction outcome: {error}"
        ))
    })
}

pub fn predict_tuning_archive_v2_matrix_json(
    archive: &LoadedNativePackage,
    input_json: &str,
) -> Result<String, NativeMethodsReplayError> {
    let input = parse_contract::<MethodsArchiveMatrixPredictJsonRequest>(
        input_json,
        "Archive V2 matrix prediction request",
    )?;
    let run_id = RunId::new(&input.run_id).map_err(|error| {
        replay_error(format!("DAG-ML rejected matrix prediction run_id: {error}"))
    })?;
    let outcome = predict_tuning_archive_v2_matrix(
        archive,
        MethodsArchiveMatrixPredictRequest {
            sample_ids: input.sample_ids,
            x: input.x,
            expected_target_names: input.expected_target_names,
            methods_library_path: input.methods_library_path,
            methods_library_sha256: input.methods_library_sha256,
            request_id: input.request_id,
            outcome_id: input.outcome_id,
            run_id,
            warnings: input.warnings,
            diagnostics: input.diagnostics,
        },
    )?;
    serde_json::to_string(&outcome).map_err(|error| {
        replay_error(format!(
            "cannot serialize Archive V2 matrix prediction outcome: {error}"
        ))
    })
}

/// Open one Archive V2 and return its native predictor descriptors as JSON.
///
/// The native Methods library is content-attested before any descriptor is
/// derived. The returned JSON is serialized from DAG-ML's typed contract; no
/// host-supplied descriptor or capability metadata is accepted.
pub fn inspect_methods_archive_v2_predictors_json(
    archive_path: &Path,
    methods_library_path: &Path,
    methods_library_sha256: &str,
) -> Result<String, NativeMethodsReplayError> {
    let archive = load_archive_v2(archive_path)
        .map_err(|error| replay_error(format!("Core Archive V2 validation refused: {error}")))?;
    let descriptors = inspect_methods_archive_v2_predictors(
        &archive,
        methods_library_path,
        methods_library_sha256,
    )?;
    serde_json::to_string(&descriptors).map_err(|error| {
        replay_error(format!(
            "cannot serialize Archive V2 native predictor descriptors: {error}"
        ))
    })
}

/// Replay an integrity-checked Archive V2 and project its already-calculated
/// split-conformal intervals through DAG-ML's closed presentation contract.
///
/// Core keeps the validated package, signed request and resulting replay
/// together only for this call. DAG-ML validates their complete provenance,
/// binding, sample-order and interval closure before returning the projection;
/// Core neither calculates an interval nor selects a target.
pub fn replay_methods_archive_v2_conformal_presentation_v1(
    archive: &LoadedNativePackage,
    input: MethodsArchivePredictRequest,
) -> Result<ConformalPresentationV1, NativeMethodsReplayError> {
    let package = load_v2_predictor_package(archive)?;
    let request = input.request.clone();
    let replay = replay_methods_predictor_package(&package, input)?;
    build_conformal_presentation_v1(&package, &request, &replay).map_err(|error| {
        replay_error(format!(
            "DAG-ML could not build Core Archive V2 conformal presentation: {error}"
        ))
    })
}

/// Replay an integrity-checked Archive V2 and project the complete persisted
/// multi-target conformal result. V1 remains unchanged for scalar consumers.
pub fn replay_methods_archive_v2_conformal_presentation_v2(
    archive: &LoadedNativePackage,
    input: MethodsArchivePredictRequest,
) -> Result<ConformalPresentationV2, NativeMethodsReplayError> {
    let package = load_v2_predictor_package(archive)?;
    let request = input.request.clone();
    let replay = replay_methods_predictor_package(&package, input)?;
    let native_predictors = inspect_package_native_predictors(archive, &package)?;
    build_conformal_presentation_v2(
        archive.reference().archive_sha256(),
        &package,
        &request,
        &replay,
        &native_predictors,
    )
    .map_err(|error| {
        replay_error(format!(
            "DAG-ML could not build Core Archive V2 conformal presentation V2: {error}"
        ))
    })
}

/// Parse persisted presentation JSON only in the presence of its exact
/// integrity-checked archive and byte-attested Methods library.
pub fn load_methods_archive_v2_conformal_presentation_v2(
    archive: &LoadedNativePackage,
    presentation_json: &str,
    methods_library_path: impl AsRef<Path>,
    methods_library_sha256: &str,
) -> Result<ConformalPresentationV2, NativeMethodsReplayError> {
    let package = load_v2_predictor_package(archive)?;
    configure_attested_methods_library(methods_library_path.as_ref(), methods_library_sha256)?;
    let native_predictors = inspect_package_native_predictors(archive, &package)?;
    let presentation = ConformalPresentationV2::from_json_for_package(
        presentation_json,
        &package,
        &native_predictors,
    )
    .map_err(|error| {
        replay_error(format!(
            "DAG-ML rejected Core Archive V2 conformal presentation V2: {error}"
        ))
    })?;
    require_conformal_archive_identity(
        &presentation.archive_sha256,
        archive.reference().archive_sha256(),
    )?;
    Ok(presentation)
}

fn require_conformal_archive_identity(
    presentation_archive_sha256: &str,
    loaded_archive_sha256: &str,
) -> Result<(), NativeMethodsReplayError> {
    if presentation_archive_sha256 != loaded_archive_sha256 {
        return Err(replay_error(
            "conformal presentation V2 archive SHA-256 does not match validated Archive V2 bytes",
        ));
    }
    Ok(())
}

fn load_v2_predictor_package(
    archive: &LoadedNativePackage,
) -> Result<PortablePredictorPackage, NativeMethodsReplayError> {
    archive
        .require_operation("predict-external")
        .map_err(replay_error)?;
    archive.predictor_package().cloned().map_err(replay_error)
}

/// Refuse a payload before native import when its manifest requires a newer
/// Methods ABI than the byte-attested library actually provides.
///
/// The absent-field fallback is intentionally limited to the historical V2/V3
/// profile: PLS N4MM existed at ABI 2.0 and usable N4MOPT at ABI 2.2. New writers emit
/// `abi_min_minor` from the actual payload capability (for example, 3 for an
/// imported-linear N4MM) rather than from the host runtime version.
fn require_configured_archive_methods_abi(
    archive: &LoadedNativePackage,
    archive_label: &str,
) -> Result<(), NativeMethodsReplayError> {
    let (major, minor, _) = n4m::runtime_abi_version().map_err(replay_error)?;
    require_native_methods_abi_for_runtime(
        archive.methods_requirements(),
        archive_label,
        major,
        minor,
    )
}

fn require_native_methods_abi_for_runtime(
    requirements: &[crate::methods::NativeRuntimeRequirement],
    label: &str,
    major: u32,
    minor: u32,
) -> Result<(), NativeMethodsReplayError> {
    for required in requirements {
        if required.abi_major != major || minor < required.abi_min_minor {
            return Err(replay_error(format!("{label} artifact `{}` requires Methods ABI {}.{}; runtime provides {major}.{minor}",
                required.artifact_id, required.abi_major, required.abi_min_minor)));
        }
    }
    Ok(())
}

#[cfg(test)]
fn require_archive_methods_abi(
    manifest: &serde_json::Value,
    archive_label: &str,
) -> Result<(), NativeMethodsReplayError> {
    require_archive_methods_abi_for_runtime(
        manifest,
        archive_label,
        CORE_METHODS_ABI_MAJOR,
        CORE_METHODS_ABI_MINOR,
    )
}

#[cfg(test)]
fn require_archive_methods_abi_for_runtime(
    manifest: &serde_json::Value,
    archive_label: &str,
    runtime_major: u64,
    runtime_minor: u64,
) -> Result<(), NativeMethodsReplayError> {
    let methods = manifest
        .get("payloads")
        .and_then(|value| value.get("methods"))
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| replay_error(format!("{archive_label} Methods manifest is absent")))?;
    for kind in ["n4mm", "n4mopt", "n4me"] {
        let value = match methods.get(kind) {
            None if kind == "n4me" => continue,
            value => value,
        };
        let references = value
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| replay_error(format!("{archive_label} {kind} references are absent")))?;
        for reference in references {
            let required_major = reference
                .get("abi_major")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    replay_error(format!("{archive_label} {kind} ABI major is absent"))
                })?;
            let historical_minimum = match kind {
                "n4mopt" => 2,
                "n4me" => 13,
                _ => 0,
            };
            let required_minor = reference
                .get("abi_min_minor")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(historical_minimum);
            if required_major != runtime_major || runtime_minor < required_minor {
                return Err(replay_error(format!(
                    "{archive_label} {kind} payload requires Methods ABI {required_major}.{required_minor} or newer within the same major; Core provides ABI {runtime_major}.{runtime_minor}"
                )));
            }
        }
    }
    if let Some(references) = methods.get("role_pipelines") {
        for reference in references
            .as_array()
            .ok_or_else(|| replay_error("RolePipeline references must be an array"))?
        {
            let minimum = match reference
                .get("semantic_profile")
                .and_then(serde_json::Value::as_str)
            {
                Some("dagml_methods_role_pipeline_raw_sha256") => 14,
                Some("dagml_methods_role_classifier_pipeline_raw_sha256") => 17,
                _ => {
                    return Err(replay_error(
                        "unsupported Methods RolePipeline semantic profile",
                    ))
                }
            };
            if runtime_major != 2 || runtime_minor < minimum {
                return Err(replay_error(format!(
                    "{archive_label} RolePipeline payload requires Methods ABI 2.{minimum}; Core provides ABI {runtime_major}.{runtime_minor}"
                )));
            }
        }
    }
    Ok(())
}

/// Replay a Core-validated Archive V3 target-bound refit package.
///
/// V3 remains a DAG-ML package family: Core provides only integrity-checked
/// bytes and the caller's attested current cohort. The public DAG-ML entry
/// point validates the complete package then registers a fresh Methods runtime
/// for this invocation, so no process-local N4MM handle can survive the call.
pub fn replay_methods_archive_v3(
    archive: &LoadedNativePackage,
    input: MethodsArchiveRefitRequestV3,
) -> Result<PortableRefitReplayOutcomeV3, NativeMethodsReplayError> {
    archive
        .require_operation("predict-external")
        .map_err(replay_error)?;
    let package = archive.refit_package().map_err(replay_error)?;
    validate_methods_replay_inputs(&input.request, &input.data_envelopes, &input.methods_inputs)?;
    let runtime = configure_methods_runtime_for_source(&input.methods_library_path)?;
    require_configured_archive_methods_abi(archive, "Archive V3")?;
    execute_loaded_methods_portable_refit_replay_v3(MethodsPortableRefitReplayInputV3 {
        package,
        request: &input.request,
        data_envelopes: &input.data_envelopes,
        methods_inputs: &input.methods_inputs,
        runtime,
        supplemental_controllers: input.supplemental_controllers,
        outcome_id: input.outcome_id,
        run_id: input.run_id,
        warnings: input.warnings,
        diagnostics: input.diagnostics,
    })
    .map_err(|error| NativeMethodsReplayError(format!("DAG-ML Methods V3 replay failed: {error}")))
}

/// Open, validate, and replay an Archive V2 from strict host JSON contracts.
///
/// Archive validation is deliberately completed before any request parsing or
/// Methods runtime configuration. The returned JSON is the exact serialized
/// DAG-ML replay outcome.
pub fn replay_methods_archive_v2_json(
    archive_path: &Path,
    input: MethodsArchiveReplayJsonRequest,
) -> Result<String, NativeMethodsReplayError> {
    let archive = load_archive_v2(archive_path)
        .map_err(|error| replay_error(format!("Core Archive V2 validation refused: {error}")))?;
    replay_methods_archive_v2_loaded_json(&archive, input)
}

pub fn replay_methods_archive_v2_loaded_json(
    archive: &LoadedNativePackage,
    input: MethodsArchiveReplayJsonRequest,
) -> Result<String, NativeMethodsReplayError> {
    let input = parse_json_request(input)?;
    let outcome = replay_methods_archive_v2(archive, input)?;
    serde_json::to_string(&outcome).map_err(|error| {
        replay_error(format!(
            "cannot serialize DAG-ML V2 replay outcome: {error}"
        ))
    })
}

/// Open, validate and replay an Archive V2, returning DAG-ML's exact closed
/// conformal-presentation JSON for binding and Studio transport.
pub fn replay_methods_archive_v2_conformal_presentation_v1_json(
    archive_path: &Path,
    input: MethodsArchiveReplayJsonRequest,
) -> Result<String, NativeMethodsReplayError> {
    let archive = load_archive_v2(archive_path)
        .map_err(|error| replay_error(format!("Core Archive V2 validation refused: {error}")))?;
    replay_methods_archive_v2_conformal_presentation_v1_loaded_json(&archive, input)
}

pub fn replay_methods_archive_v2_conformal_presentation_v1_loaded_json(
    archive: &LoadedNativePackage,
    input: MethodsArchiveReplayJsonRequest,
) -> Result<String, NativeMethodsReplayError> {
    let input = parse_json_request(input)?;
    let presentation = replay_methods_archive_v2_conformal_presentation_v1(archive, input)?;
    serde_json::to_string(&presentation).map_err(|error| {
        replay_error(format!(
            "cannot serialize DAG-ML V2 conformal presentation: {error}"
        ))
    })
}

/// Open, validate and replay an Archive V2, returning DAG-ML's exact
/// content-bound multi-target conformal-presentation V2 JSON.
pub fn replay_methods_archive_v2_conformal_presentation_v2_json(
    archive_path: &Path,
    input: MethodsArchiveReplayJsonRequest,
) -> Result<String, NativeMethodsReplayError> {
    let archive = load_archive_v2(archive_path)
        .map_err(|error| replay_error(format!("Core Archive V2 validation refused: {error}")))?;
    replay_methods_archive_v2_conformal_presentation_v2_loaded_json(&archive, input)
}

pub fn replay_methods_archive_v2_conformal_presentation_v2_loaded_json(
    archive: &LoadedNativePackage,
    input: MethodsArchiveReplayJsonRequest,
) -> Result<String, NativeMethodsReplayError> {
    let input = parse_json_request(input)?;
    let presentation = replay_methods_archive_v2_conformal_presentation_v2(archive, input)?;
    serde_json::to_string(&presentation).map_err(|error| {
        replay_error(format!(
            "cannot serialize DAG-ML V2 conformal presentation V2: {error}"
        ))
    })
}

/// Open, validate, and replay an Archive V3 from strict host JSON contracts.
///
/// Python bindings intentionally get an empty supplemental controller registry:
/// the portable path is Methods-only and cannot hydrate a Python callback or a
/// joblib sidecar.
pub fn replay_methods_archive_v3_json(
    archive_path: &Path,
    input: MethodsArchiveReplayJsonRequest,
) -> Result<String, NativeMethodsReplayError> {
    let archive = load_archive_v3(archive_path)
        .map_err(|error| replay_error(format!("Core Archive V3 validation refused: {error}")))?;
    replay_methods_archive_v3_loaded_json(&archive, input)
}

pub fn replay_methods_archive_v3_loaded_json(
    archive: &LoadedNativePackage,
    input: MethodsArchiveReplayJsonRequest,
) -> Result<String, NativeMethodsReplayError> {
    let input = parse_json_request(input)?;
    let outcome = replay_methods_archive_v3(
        archive,
        MethodsArchiveRefitRequestV3 {
            request: input.request,
            data_envelopes: input.data_envelopes,
            methods_inputs: input.methods_inputs,
            methods_library_path: input.methods_library_path,
            supplemental_controllers: RuntimeControllerRegistry::new(),
            outcome_id: input.outcome_id,
            run_id: input.run_id,
            warnings: input.warnings,
            diagnostics: input.diagnostics,
        },
    )?;
    serde_json::to_string(&outcome).map_err(|error| {
        replay_error(format!(
            "cannot serialize DAG-ML V3 replay outcome: {error}"
        ))
    })
}

#[cfg(test)]
mod json_tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn selected_owner_abi_requirements_refuse_before_native_import() {
        let requirements = vec![crate::methods::NativeRuntimeRequirement {
            artifact_id: dag_ml_core::ArtifactId::new("artifact:typed-abi").unwrap(),
            artifact_kind: "n4m_model".into(),
            abi_major: 2,
            abi_min_minor: 20,
        }];
        require_native_methods_abi_for_runtime(&requirements, "selected package", 2, 20).unwrap();
        assert!(
            require_native_methods_abi_for_runtime(&requirements, "selected package", 2, 19)
                .unwrap_err()
                .to_string()
                .contains("artifact:typed-abi")
        );
        assert!(
            require_native_methods_abi_for_runtime(&requirements, "selected package", 3, 20)
                .is_err()
        );
    }

    #[test]
    fn predict_contract_refuses_targets_and_refit_without_a_native_library() {
        let mut request = TrainingReplayRequest {
            schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
            request_id: "replay:target-free".into(),
            source_outcome_fingerprint: "a".repeat(64),
            phase: Phase::Predict,
            data_envelope_keys: vec!["model.x".into()],
            output_binding_ids: vec!["output:y".into()],
            request_fingerprint: String::new(),
        };
        request.request_fingerprint = request.compute_fingerprint().unwrap();
        let mut dataset = NumericView {
            y_validity_masks: None,
            sample_ids: vec![SampleId::new("sample:1").unwrap()],
            x: NumericMatrix {
                values: vec![2.0],
                rows: 1,
                cols: 1,
            },
            y: None,
            target_names: vec!["target".into()],
        };
        let mut inputs = BTreeMap::from([("model.x".into(), dataset.clone())]);
        validate_methods_replay_inputs(&request, &BTreeMap::new(), &inputs).unwrap();
        dataset.y = Some(NumericMatrix {
            values: vec![3.0],
            rows: 1,
            cols: 1,
        });
        inputs.insert("model.x".into(), dataset);
        assert!(
            validate_methods_replay_inputs(&request, &BTreeMap::new(), &inputs)
                .unwrap_err()
                .to_string()
                .contains("target values")
        );
        request.phase = Phase::Refit;
        request.request_fingerprint = request.compute_fingerprint().unwrap();
        assert!(
            validate_methods_replay_inputs(&request, &BTreeMap::new(), &BTreeMap::new()).is_err()
        );
        let json = MethodsDatasetJson {
            sample_ids: vec!["sample:1".into()],
            x: vec![vec![2.0]],
            y: Some(vec![vec![3.0]]),
            target_names: vec!["target".into()],
        };
        assert!(methods_dataset_from_json(json, "current cohort")
            .unwrap_err()
            .to_string()
            .contains("target values"));
    }

    #[test]
    fn windows_verbatim_path_compatibility_is_prefix_only() {
        let utf16 = |value: &str| value.encode_utf16().collect::<Vec<_>>();
        assert!(windows_verbatim_prefix_matches(
            &utf16(r"\\?\D:\runtime\n4m.dll"),
            &utf16(r"D:\runtime\n4m.dll")
        ));
        assert!(windows_verbatim_prefix_matches(
            &utf16(r"\\?\UNC\server\share\n4m.dll"),
            &utf16(r"\\server\share\n4m.dll")
        ));
        assert!(!windows_verbatim_prefix_matches(
            &utf16(r"\\?\D:\runtime\n4m.dll"),
            &utf16(r"d:\runtime\n4m.dll")
        ));
        assert!(!windows_verbatim_prefix_matches(
            &utf16(r"\\?\D:\runtime\n4m.dll"),
            &utf16(r"D:\alias\..\runtime\n4m.dll")
        ));
        assert!(!windows_verbatim_prefix_matches(
            &utf16(r"\\?\GLOBALROOT\Device\n4m.dll"),
            &utf16(r"GLOBALROOT\Device\n4m.dll")
        ));
    }

    #[test]
    fn methods_identity_rejects_a_parent_directory_alias() {
        let directory = tempfile::tempdir().expect("private test directory");
        let nested = directory.path().join("nested");
        std::fs::create_dir(&nested).expect("nested fixture directory");
        let library = directory.path().join("libn4m.fixture");
        std::fs::write(&library, b"fixture").expect("Methods fixture");
        let aliased = nested.join("..").join("libn4m.fixture");

        let error = match read_methods_library_identity(&aliased) {
            Ok(_) => panic!("a non-canonical parent-directory alias must remain refused"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("canonical"));
    }

    #[cfg(windows)]
    #[test]
    fn methods_identity_accepts_an_ordinary_absolute_windows_path() {
        let directory = tempfile::tempdir().expect("private test directory");
        let library = directory.path().join("n4m.dll");
        std::fs::write(&library, b"fixture").expect("Methods fixture");
        let std_canonical = std::fs::canonicalize(&library).expect("Windows canonical path");
        // TEMP can use a DOS 8.3 alias. Derive the requested spelling from the
        // canonical long path so this fixture changes only the verbatim prefix.
        use std::ffi::OsString;
        use std::os::windows::ffi::{OsStrExt, OsStringExt};
        let canonical_units = std_canonical.as_os_str().encode_wide().collect::<Vec<_>>();
        let unc_prefix = r"\\?\UNC\".encode_utf16().collect::<Vec<_>>();
        let ordinary_units = if canonical_units.starts_with(&unc_prefix) {
            let mut units = r"\\".encode_utf16().collect::<Vec<_>>();
            units.extend_from_slice(&canonical_units[unc_prefix.len()..]);
            units
        } else {
            let disk_prefix = r"\\?\".encode_utf16().collect::<Vec<_>>();
            assert!(canonical_units.starts_with(&disk_prefix));
            canonical_units[disk_prefix.len()..].to_vec()
        };
        let ordinary = PathBuf::from(OsString::from_wide(&ordinary_units));
        assert_ne!(std_canonical, ordinary);
        if library != ordinary {
            assert!(
                read_methods_library_identity(&library).is_err(),
                "a DOS alias is more than a verbatim-prefix change and stays refused"
            );
        }
        let identity = read_methods_library_identity(&ordinary)
            .expect("an ordinary absolute Windows path is a canonical product input");
        assert_eq!(identity.source_canonical_path, std_canonical);
    }

    #[test]
    #[ignore = "requires NIRS4ALL_CORE_LIVE_ARCHIVE_V2 and NIRS4ALL_CORE_LIVE_METHODS_LIBRARY"]
    fn live_historical_archive_derives_native_predictor_descriptor() {
        let archive_path = std::env::var("NIRS4ALL_CORE_LIVE_ARCHIVE_V2")
            .expect("NIRS4ALL_CORE_LIVE_ARCHIVE_V2 must name the historical witness");
        let library_path = std::env::var("NIRS4ALL_CORE_LIVE_METHODS_LIBRARY")
            .expect("NIRS4ALL_CORE_LIVE_METHODS_LIBRARY must name libn4m");
        let library_path = PathBuf::from(library_path)
            .canonicalize()
            .expect("live Methods library path is canonicalizable");
        let library_sha256 = format!(
            "{:x}",
            Sha256::digest(std::fs::read(&library_path).expect("live Methods library is readable"))
        );
        let archive = load_archive_v2(Path::new(&archive_path)).expect("live Archive V2 is valid");
        let descriptors =
            inspect_methods_archive_v2_predictors(&archive, &library_path, &library_sha256)
                .expect("historical Archive V2 derives a descriptor from native bytes");
        assert_eq!(descriptors.len(), 1);
        let descriptor = &descriptors[0];
        assert_eq!(
            descriptor.descriptor_type,
            "dagml.native_predictor_descriptor.v1"
        );
        assert_eq!(descriptor.schema_version, 1);
        assert_eq!(
            descriptor.owner_controller.as_str(),
            "controller:methods.pls"
        );
        assert_eq!(descriptor.storage_algorithm, 0);
        assert_eq!(descriptor.dimensions.n_features, 2);
        assert_eq!(descriptor.dimensions.n_targets, 2);
        descriptor
            .validate()
            .expect("derived descriptor stays valid");
    }

    #[test]
    fn matrix_product_contract_requires_one_external_requirement() {
        assert!(require_exactly_one_matrix_data_requirement(1).is_ok());
        for count in [0, 2, usize::MAX] {
            let error = require_exactly_one_matrix_data_requirement(count)
                .expect_err("a single X matrix cannot bind an ambiguous requirement set");
            assert!(error.to_string().contains("exactly one"));
            assert!(error.to_string().contains(&count.to_string()));
        }
    }

    #[test]
    fn conformal_presentation_v2_archive_identity_is_exact() {
        let digest = "a".repeat(64);
        require_conformal_archive_identity(&digest, &digest)
            .expect("the exact validated archive identity is accepted");
        let error = require_conformal_archive_identity(&digest, &"b".repeat(64))
            .expect_err("a presentation from another archive must be refused");
        assert!(error
            .to_string()
            .contains("does not match validated Archive V2 bytes"));
    }

    #[test]
    fn archive_methods_abi_minimum_is_checked_before_native_import() {
        let mut manifest = serde_json::json!({
            "payloads": {"methods": {
                "n4mm": [{"abi_major": 2}],
                "n4mopt": []
            }}
        });
        require_archive_methods_abi(&manifest, "Archive V2")
            .expect("an absent minor is the documented historical PLS ABI 2.0 profile");
        manifest["payloads"]["methods"]["n4mm"][0]["abi_min_minor"] = serde_json::Value::from(5);
        require_archive_methods_abi(&manifest, "Archive V2")
            .expect("the upstream runtime preserves the historical Methods ABI 2.5 profile");
        let future_minor = CORE_METHODS_ABI_MINOR + 1;
        manifest["payloads"]["methods"]["n4mm"][0]["abi_min_minor"] =
            serde_json::Value::from(future_minor);
        let error = require_archive_methods_abi(&manifest, "Archive V2")
            .expect_err("a future Methods minor must be refused before import");
        assert!(error
            .to_string()
            .contains(&format!("requires Methods ABI 2.{future_minor}")));

        manifest["payloads"]["methods"]["n4mm"] = serde_json::json!([]);
        manifest["payloads"]["methods"]["n4mopt"] = serde_json::json!([{"abi_major": 2}]);
        let error = require_archive_methods_abi_for_runtime(&manifest, "Archive V2", 2, 1)
            .expect_err("historical N4MOPT requires the first usable optimizer ABI 2.2");
        assert!(error.to_string().contains("requires Methods ABI 2.2"));
        require_archive_methods_abi_for_runtime(&manifest, "Archive V2", 2, 2)
            .expect("Methods ABI 2.2 accepts a historical N4MOPT reference");
    }

    #[test]
    fn native_estimator_and_role_pipeline_require_their_real_abi_floor() {
        let mut manifest = serde_json::json!({
            "payloads": {"methods": {
                "n4mm": [], "n4mopt": [],
                "n4me": [{"abi_major": 2, "abi_min_minor": 13}]
            }}
        });
        assert!(require_archive_methods_abi_for_runtime(&manifest, "Archive V3", 2, 12).is_err());
        require_archive_methods_abi_for_runtime(&manifest, "Archive V3", 2, 13).unwrap();
        manifest["payloads"]["methods"]["role_pipelines"] = serde_json::json!([
            {"semantic_profile": "dagml_methods_role_pipeline_raw_sha256"}
        ]);
        assert!(require_archive_methods_abi_for_runtime(&manifest, "Archive V3", 2, 13).is_err());
        require_archive_methods_abi_for_runtime(&manifest, "Archive V3", 2, 14).unwrap();
        require_archive_methods_abi(&manifest, "Archive V3").unwrap();
        assert!(require_archive_methods_abi_for_runtime(&manifest, "Archive V3", 3, 99).is_err());
        manifest["payloads"]["methods"]["role_pipelines"][0]["semantic_profile"] =
            serde_json::json!("dagml_methods_role_classifier_pipeline_raw_sha256");
        assert!(require_archive_methods_abi_for_runtime(&manifest, "Archive V2", 2, 16).is_err());
        require_archive_methods_abi_for_runtime(&manifest, "Archive V2", 2, 17).unwrap();
    }

    fn attested_fixture(source_canonical_path: PathBuf, sha256: String) -> AttestedMethodsLibrary {
        AttestedMethodsLibrary {
            source_canonical_path,
            sha256,
            #[cfg(feature = "methods-dynamic")]
            bytes: Vec::new(),
        }
    }

    #[test]
    fn configured_methods_identity_binds_path_and_sha() {
        let directory = tempfile::tempdir().expect("private test directory");
        let source = directory.path().join("libn4m-source.so");
        let snapshot = directory.path().join("libn4m-snapshot.so");
        std::fs::write(&snapshot, b"private snapshot").expect("snapshot fixture");
        let configured = ConfiguredMethodsLibrary {
            source_canonical_path: source.clone(),
            sha256: "a".repeat(64),
            snapshot_path: snapshot.clone(),
            abi_error: None,
            _snapshot_directory: Some(tempfile::tempdir().expect("retained snapshot directory")),
        };
        let matching = attested_fixture(source.clone(), "a".repeat(64));
        assert_eq!(
            ensure_same_configured_methods_library(&configured, &matching)
                .expect("same process identity remains usable"),
            snapshot.canonicalize().expect("canonical snapshot fixture")
        );

        let changed_sha = attested_fixture(source.clone(), "b".repeat(64));
        assert!(
            ensure_same_configured_methods_library(&configured, &changed_sha)
                .unwrap_err()
                .to_string()
                .contains("process identity is already fixed")
        );

        let changed_path =
            attested_fixture(directory.path().join("other-libn4m.so"), "a".repeat(64));
        assert!(
            ensure_same_configured_methods_library(&configured, &changed_path)
                .unwrap_err()
                .to_string()
                .contains("process identity is already fixed")
        );

        let failed_abi = ConfiguredMethodsLibrary {
            source_canonical_path: source,
            sha256: "a".repeat(64),
            snapshot_path: snapshot,
            abi_error: Some("incompatible ABI".into()),
            _snapshot_directory: Some(tempfile::tempdir().expect("failed ABI snapshot directory")),
        };
        assert!(
            ensure_same_configured_methods_library(&failed_abi, &matching)
                .unwrap_err()
                .to_string()
                == "the configured libn4m process identity failed Methods ABI verification: incompatible ABI"
        );
    }

    #[cfg(unix)]
    #[test]
    fn configured_methods_identity_normalizes_two_aliases_of_the_snapshot() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("private test directory");
        let canonical_directory = directory.path().join("canonical");
        let alias_directory = directory.path().join("alias");
        std::fs::create_dir(&canonical_directory).expect("canonical fixture directory");
        symlink(&canonical_directory, &alias_directory).expect("directory alias");

        let aliased_snapshot = alias_directory.join("libn4m-snapshot.so");
        std::fs::write(&aliased_snapshot, b"private snapshot").expect("snapshot fixture");
        let canonical_snapshot =
            std::fs::canonicalize(&aliased_snapshot).expect("canonical snapshot");
        let configured = ConfiguredMethodsLibrary {
            source_canonical_path: directory.path().join("different-source.so"),
            sha256: "a".repeat(64),
            snapshot_path: aliased_snapshot,
            abi_error: None,
            _snapshot_directory: Some(tempfile::tempdir().expect("retained snapshot directory")),
        };
        let matching = attested_fixture(canonical_snapshot.clone(), "a".repeat(64));

        assert_eq!(
            ensure_same_configured_methods_library(&configured, &matching)
                .expect("filesystem aliases of the same snapshot remain usable"),
            canonical_snapshot
        );
    }

    fn matrix_predict_request(
        methods_library_path: PathBuf,
        methods_library_sha256: String,
    ) -> MethodsArchiveMatrixPredictRequest {
        MethodsArchiveMatrixPredictRequest {
            sample_ids: vec!["predict.0".into(), "predict.1".into()],
            x: vec![vec![1.5, 0.5], vec![3.5, 1.5]],
            expected_target_names: vec!["protein".into(), "moisture".into()],
            methods_library_path,
            methods_library_sha256,
            request_id: "replay:nirs4all.rt-pred-001".into(),
            outcome_id: "outcome:nirs4all.rt-pred-001".into(),
            run_id: RunId::new("run:nirs4all.rt-pred-001").unwrap(),
            warnings: Vec::new(),
            diagnostics: BTreeMap::from([(
                "contract".into(),
                serde_json::Value::String("RT-PRED-001".into()),
            )]),
        }
    }

    fn invalid_json_input() -> MethodsArchiveReplayJsonRequest {
        MethodsArchiveReplayJsonRequest {
            request_json: "not-json".to_owned(),
            data_envelopes_json: "not-json".to_owned(),
            methods_inputs_json: "not-json".to_owned(),
            methods_library_path: PathBuf::from("/must-not-open-libn4m"),
            outcome_id: "outcome:must-not-run".to_owned(),
            run_id: "not a run id".to_owned(),
            warnings_json: "not-json".to_owned(),
            diagnostics_json: "not-json".to_owned(),
        }
    }

    #[test]
    fn json_replay_validates_archive_before_host_contracts() {
        let missing = std::env::temp_dir().join(format!(
            "nirs4all-core-missing-archive-{}-{}.n4a",
            std::process::id(),
            std::thread::current().name().unwrap_or("json-test")
        ));
        let v2 = replay_methods_archive_v2_json(&missing, invalid_json_input())
            .expect_err("missing V2 archive must be rejected first");
        assert!(v2
            .to_string()
            .starts_with("Core Archive V2 validation refused:"));
        let conformal = replay_methods_archive_v2_conformal_presentation_v1_json(
            &missing,
            invalid_json_input(),
        )
        .expect_err("missing conformal V2 archive must be rejected first");
        assert!(conformal
            .to_string()
            .starts_with("Core Archive V2 validation refused:"));
        let v3 = replay_methods_archive_v3_json(&missing, invalid_json_input())
            .expect_err("missing V3 archive must be rejected first");
        assert!(v3
            .to_string()
            .starts_with("Core Archive V3 validation refused:"));
    }

    #[test]
    fn methods_input_refuses_unknown_fields() {
        let error = parse_contract::<BTreeMap<String, MethodsDatasetJson>>(
            r#"{"input:predict":{"sample_ids":["sample:1"],"x":[[1.0]],"target_names":["y"],"artifact_handle":"python:model"}}"#,
            "Methods replay input map",
        )
        .expect_err("host artifact handles are not part of the portable input contract");
        assert!(error
            .to_string()
            .contains("unknown field `artifact_handle`"));
    }

    #[test]
    fn matrix_json_input_refuses_injectable_controller_fields() {
        let error = parse_contract::<MethodsArchiveMatrixPredictJsonRequest>(
            r#"{
                "sample_ids":["predict.0"],
                "x":[[1.0]],
                "expected_target_names":["protein"],
                "methods_library_path":"/tmp/libn4m.so",
                "methods_library_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
                "request_id":"request:closed",
                "outcome_id":"outcome:closed",
                "run_id":"run:closed",
                "controller_callback":"python:callable"
            }"#,
            "Archive V2 matrix prediction input",
        )
        .expect_err("controller callbacks are not part of the closed matrix contract");
        assert!(error
            .to_string()
            .contains("unknown field `controller_callback`"));
    }

    #[test]
    fn methods_input_refuses_ragged_matrix() {
        let raw = parse_contract::<BTreeMap<String, MethodsDatasetJson>>(
            r#"{"input:predict":{"sample_ids":["sample:1","sample:2"],"x":[[1.0],[2.0,3.0]],"target_names":["y"]}}"#,
            "Methods replay input map",
        )
        .expect("shape-valid JSON");
        let error = methods_dataset_from_json(
            raw.into_values().next().expect("one dataset"),
            "Methods replay input `input:predict`",
        )
        .expect_err("ragged matrices must fail before Methods runtime configuration");
        assert!(error.to_string().contains("non-empty rectangular matrix"));
    }

    #[test]
    #[ignore = "requires N4A_RT_PRED_ARCHIVE_V2, N4A_RT_PRED_METHODS_LIBRARY and N4A_RT_PRED_METHODS_SHA256"]
    fn real_multitarget_archive_matrix_product_contract() {
        let archive_path = PathBuf::from(
            std::env::var("N4A_RT_PRED_ARCHIVE_V2")
                .expect("N4A_RT_PRED_ARCHIVE_V2 must name the real multi-target witness"),
        );
        let methods_library_source = PathBuf::from(
            std::env::var("N4A_RT_PRED_METHODS_LIBRARY")
                .expect("N4A_RT_PRED_METHODS_LIBRARY must name the real libn4m"),
        );
        let methods_library_sha256 = std::env::var("N4A_RT_PRED_METHODS_SHA256")
            .expect("N4A_RT_PRED_METHODS_SHA256 must attest the real libn4m");
        let methods_library_directory =
            tempfile::tempdir().expect("private mutable libn4m source directory");
        let methods_library_path = methods_library_directory.path().join(
            methods_library_source
                .file_name()
                .expect("real libn4m has a file name"),
        );
        std::fs::copy(&methods_library_source, &methods_library_path)
            .expect("copy real libn4m into the mutable source directory");
        let archive = load_archive_v2(&archive_path).expect("real Archive V2 witness validates");

        let mut wrong_targets =
            matrix_predict_request(methods_library_path.clone(), methods_library_sha256.clone());
        wrong_targets.expected_target_names.swap(0, 1);
        assert!(predict_methods_archive_v2_matrix(&archive, wrong_targets)
            .unwrap_err()
            .to_string()
            .contains("target order mismatch"));

        let mut duplicate_samples =
            matrix_predict_request(methods_library_path.clone(), methods_library_sha256.clone());
        duplicate_samples.sample_ids[1] = duplicate_samples.sample_ids[0].clone();
        assert!(
            predict_methods_archive_v2_matrix(&archive, duplicate_samples)
                .unwrap_err()
                .to_string()
                .contains("sample ids must be unique")
        );

        let mut ragged =
            matrix_predict_request(methods_library_path.clone(), methods_library_sha256.clone());
        ragged.x[1].pop();
        assert!(predict_methods_archive_v2_matrix(&archive, ragged)
            .unwrap_err()
            .to_string()
            .contains("non-empty rectangular matrix"));

        let mut non_finite =
            matrix_predict_request(methods_library_path.clone(), methods_library_sha256.clone());
        non_finite.x[0][0] = f64::NAN;
        assert!(predict_methods_archive_v2_matrix(&archive, non_finite)
            .unwrap_err()
            .to_string()
            .contains("non-finite"));

        let wrong_identity = matrix_predict_request(methods_library_path.clone(), "0".repeat(64));
        assert!(predict_methods_archive_v2_matrix(&archive, wrong_identity)
            .unwrap_err()
            .to_string()
            .contains("libn4m SHA-256 identity mismatch"));

        preflight_methods_archive_v2_library(&methods_library_path, &methods_library_sha256)
            .expect("closed preflight attests the source snapshot and ABI");
        preflight_methods_archive_v2_library(&methods_library_path, &methods_library_sha256)
            .expect("same process identity can be preflighted repeatedly");

        let outcome = predict_methods_archive_v2_matrix(
            &archive,
            matrix_predict_request(methods_library_path.clone(), methods_library_sha256.clone()),
        )
        .expect("real multi-target Archive V2 predicts without fallback");
        let output = outcome.outputs.first().expect("one output binding");
        let prediction = output.predictions.first().expect("one terminal prediction");
        assert_eq!(
            prediction.sample_ids,
            vec![
                SampleId::new("predict.0").unwrap(),
                SampleId::new("predict.1").unwrap(),
            ]
        );
        assert_eq!(prediction.target_names, ["protein", "moisture"]);
        let expected = [
            [1.636_363_636_363_636_5, 13.272_727_272_727_273],
            [2.499_999_999_999_999_6, 15.0],
        ];
        for (actual_row, expected_row) in prediction.values.iter().zip(expected) {
            for (actual, expected) in actual_row.iter().zip(expected_row) {
                assert!((actual - expected).abs() <= 1.0e-9);
            }
        }

        let replacement = b"replacement must never reach the configured native runtime";
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let mut permissions = std::fs::metadata(&methods_library_path)
                .expect("inspect mutable source copy permissions")
                .permissions();
            permissions.set_mode(permissions.mode() | 0o200);
            std::fs::set_permissions(&methods_library_path, permissions)
                .expect("make only the private source copy writable");
        }
        #[cfg(not(unix))]
        // Clearing Windows' read-only flag on this private test copy cannot
        // change Unix mode bits; the Unix branch above changes owner-write only.
        #[allow(clippy::permissions_set_readonly_false)]
        {
            let mut permissions = std::fs::metadata(&methods_library_path)
                .expect("inspect mutable source copy permissions")
                .permissions();
            permissions.set_readonly(false);
            std::fs::set_permissions(&methods_library_path, permissions)
                .expect("make only the private source copy writable");
        }
        std::fs::write(&methods_library_path, replacement)
            .expect("replace only the mutable source copy");
        let replacement_sha256 = format!("{:x}", Sha256::digest(replacement));
        let error = predict_methods_archive_v2_matrix(
            &archive,
            matrix_predict_request(methods_library_path, replacement_sha256),
        )
        .expect_err("one process cannot change libn4m identity after its first replay");
        assert!(error
            .to_string()
            .contains("process identity is already fixed"));
    }
}

/// Runtime-mode contract: one libn4m image per process, selected exclusively at
/// build time by `methods-dynamic` or `methods-linked`.
#[cfg(test)]
mod runtime_mode_tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn compiled_linkage_follows_the_selected_feature() {
        #[cfg(feature = "methods-linked")]
        assert_eq!(METHODS_RUNTIME_LINKAGE, MethodsRuntimeLinkage::Linked);
        #[cfg(feature = "methods-dynamic")]
        assert_eq!(METHODS_RUNTIME_LINKAGE, MethodsRuntimeLinkage::Dynamic);
    }

    /// Distinct libn4m files mapped into this process, read from the kernel.
    #[cfg(all(feature = "methods-linked", target_os = "linux"))]
    fn mapped_libn4m_files() -> Vec<String> {
        let maps = std::fs::read_to_string("/proc/self/maps").expect("process map");
        let mut files: Vec<String> = maps
            .lines()
            .filter_map(|line| line.split_once('/').map(|(_, path)| format!("/{path}")))
            .filter(|path| {
                Path::new(path)
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("libn4m.so"))
            })
            .collect();
        files.sort();
        files.dedup();
        files
    }

    #[cfg(all(feature = "methods-linked", target_os = "linux"))]
    #[test]
    fn linked_runtime_attests_the_mapped_image_and_refuses_every_other_file() {
        let attestation = methods_runtime_attestation().expect("the loader mapped libn4m");
        let image = attestation.source_library_path.clone();
        assert_eq!(attestation.runtime.linkage, MethodsRuntimeLinkage::Linked);
        assert_eq!(attestation.runtime.library_path, image);
        assert_eq!(mapped_libn4m_files(), [image.to_string_lossy()]);
        let sha256 = format!("{:x}", Sha256::digest(std::fs::read(&image).unwrap()));
        assert_eq!(attestation.runtime.library_sha256, sha256);

        // The mapped file, its digest and the shared process container agree.
        preflight_methods_archive_v2_library(&image, &sha256).expect("the mapped image");
        let runtime = configure_methods_runtime_for_source(&image).expect("the mapped image");
        assert_eq!(runtime.library_path(), image);
        let error = preflight_methods_archive_v2_library(&image, &"0".repeat(64)).unwrap_err();
        assert!(error.to_string().contains("SHA-256 identity mismatch"));

        // A byte-identical copy is a second image: refused, and never opened.
        let directory = tempfile::tempdir().expect("private directory");
        let copy = std::fs::canonicalize(directory.path())
            .unwrap()
            .join(image.file_name().unwrap());
        let alias = copy.with_file_name("linked-image-alias.so");
        std::fs::hard_link(&image, &alias).expect("hard link to the mapped image");
        preflight_methods_archive_v2_library(&alias, &sha256).expect("alias of the mapped image");
        let aliased =
            configure_methods_runtime_for_source(&alias).expect("alias of the mapped image");
        assert_eq!(aliased.library_path(), image);
        std::fs::copy(&image, &copy).expect("byte-identical copy");
        for refusal in [
            preflight_methods_archive_v2_library(&copy, &sha256)
                .unwrap_err()
                .to_string(),
            configure_methods_runtime_for_source(&copy)
                .expect_err("copy refused")
                .to_string(),
            configure_attested_methods_runtime(&copy, &sha256)
                .expect_err("copy refused")
                .to_string(),
        ] {
            assert!(
                refusal.contains("is not usable by this methods-linked build")
                    && refusal.contains("never loads a second library"),
                "{refusal}"
            );
        }
        assert_eq!(mapped_libn4m_files(), [image.to_string_lossy()]);
        assert_eq!(methods_runtime_attestation().unwrap(), attestation);
    }

    #[cfg(feature = "methods-linked")]
    #[test]
    fn linked_build_refuses_the_raw_path_opening_portable_routes_by_name() {
        let dataset = crate::PortableDataset {
            x: vec![0.0],
            y: vec![0.0],
            rows: 1,
            cols: 1,
        };
        let library = std::path::Path::new("/never/opened/libn4m.so");
        for error in [
            crate::run_portable_pipeline_with_exported_model("[]", &dataset, library)
                .map(|_| ())
                .unwrap_err(),
            crate::predict_exported_portable_model_with_library("[]", &[], &[0.0], 1, 1, library)
                .map(|_| ())
                .unwrap_err(),
            crate::validate_exported_portable_model_with_library("[]", &[], 1, library)
                .unwrap_err(),
        ] {
            assert!(
                error.contains("is unavailable in a methods-linked build")
                    && error.contains("never opens, copies or configures a library file"),
                "{error}"
            );
        }
    }

    #[cfg(feature = "methods-dynamic")]
    #[test]
    fn dynamic_runtime_reports_its_attested_source_and_private_snapshot() {
        let Ok(path) = std::env::var("NIRS4ALL_METHODS_LIB") else {
            return;
        };
        let source = std::fs::canonicalize(path).expect("libn4m");
        let sha256 = format!("{:x}", Sha256::digest(std::fs::read(&source).unwrap()));
        preflight_methods_archive_v2_library(&source, &sha256).expect("preflight");
        let attestation = methods_runtime_attestation().expect("configured runtime");
        assert_eq!(attestation.runtime.linkage, MethodsRuntimeLinkage::Dynamic);
        assert_eq!(attestation.source_library_path, source);
        assert_ne!(attestation.runtime.library_path, source, "private snapshot");
        assert_eq!(attestation.runtime.library_sha256, sha256);
        assert!(!attestation.runtime.version.is_empty());
    }

    #[cfg(all(feature = "methods-dynamic", unix))]
    const SNAPSHOT_EXIT_CHILD: &str = "NIRS4ALL_CORE_SNAPSHOT_EXIT_CHILD";

    /// Child side of `dynamic_snapshot_is_removed_when_its_process_exits`; a
    /// no-op unless the parent started this process with a mode.
    #[cfg(all(feature = "methods-dynamic", unix))]
    #[test]
    fn snapshot_exit_child() {
        let Some(mode) = std::env::var_os(SNAPSHOT_EXIT_CHILD) else {
            return;
        };
        let source = std::fs::canonicalize(std::env::var_os("NIRS4ALL_METHODS_LIB").unwrap())
            .expect("libn4m source");
        let sha256 = format!("{:x}", Sha256::digest(std::fs::read(&source).unwrap()));
        if mode == "refuse" {
            // The copy is written, then refused by the loader or the ABI check.
            let error = preflight_methods_archive_v2_library(&source, &sha256).unwrap_err();
            println!("refused: {error}");
            return;
        }
        preflight_methods_archive_v2_library(&source, &sha256).expect("preflight");
        let attestation = methods_runtime_attestation().expect("configured runtime");
        let snapshot = attestation.runtime.library_path.clone();
        assert_ne!(snapshot, source);
        assert!(snapshot.starts_with(std::env::temp_dir().canonicalize().unwrap()));
        assert_eq!(attestation.runtime.library_sha256, sha256);
        assert!(!attestation.runtime.version.is_empty());
        #[cfg(target_os = "linux")]
        assert!(std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .lines()
            .any(|line| line.ends_with(&*snapshot.to_string_lossy())));
        // A second entry reuses the same snapshot: the process identity is fixed.
        let runtime = configure_methods_runtime_for_source(&source).expect("same runtime");
        assert_eq!(runtime.library_path(), snapshot);
        println!(
            "loaded: {} {}",
            snapshot.display(),
            attestation.runtime.version
        );
    }

    /// Each dynamic process removes its private snapshot when it exits, after a
    /// real load and after a refused load; the attested source is never touched.
    #[cfg(all(feature = "methods-dynamic", unix))]
    #[test]
    fn dynamic_snapshot_is_removed_when_its_process_exits() {
        let Ok(library) = std::env::var("NIRS4ALL_METHODS_LIB") else {
            return;
        };
        if std::env::var_os(SNAPSHOT_EXIT_CHILD).is_some() {
            return;
        }
        let library = std::fs::canonicalize(library).expect("libn4m");
        let source_bytes = std::fs::read(&library).unwrap();
        let not_a_library = tempfile::tempdir().expect("private source directory");
        let refused_source = std::fs::canonicalize(not_a_library.path())
            .unwrap()
            .join("libn4m.so");
        std::fs::write(&refused_source, b"not a shared library").unwrap();
        let child = |mode: &str, source: &Path| {
            let root = tempfile::tempdir().expect("private temporary root");
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "native_methods_replay::runtime_mode_tests::snapshot_exit_child",
                ])
                .args(["--nocapture", "--test-threads=1"])
                .env(SNAPSHOT_EXIT_CHILD, mode)
                .env("NIRS4ALL_METHODS_LIB", source)
                .env("TMPDIR", root.path())
                .output()
                .expect("child process");
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            assert!(
                output.status.success(),
                "{mode}: {stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let residues = std::fs::read_dir(root.path()).unwrap().count();
            (stdout, residues)
        };
        for _ in 0..3 {
            let (stdout, residues) = child("load", &library);
            assert!(stdout.contains("loaded: "), "{stdout}");
            assert_eq!(residues, 0, "a loaded snapshot outlived its process");
        }
        let (stdout, residues) = child("refuse", &refused_source);
        assert!(stdout.contains("refused: "), "{stdout}");
        assert_eq!(residues, 0, "a refused snapshot outlived its process");
        assert_eq!(std::fs::read(&library).unwrap(), source_bytes);
        assert_eq!(
            std::fs::read(&refused_source).unwrap(),
            b"not a shared library"
        );
    }
}
