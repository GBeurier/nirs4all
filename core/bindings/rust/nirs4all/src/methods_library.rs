//! The library of Methods of this process: its file, its SHA-256 and its private copy.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
#[cfg(feature = "methods-dynamic")]
use std::fs::{File, OpenOptions};
#[cfg(feature = "methods-dynamic")]
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use crate::methods::{MethodsRuntime, MethodsRuntimeIdentity, MethodsRuntimeLinkage};
use dag_ml_core::{
    numeric_predict_feature_content_fingerprint, ExternalDataPlanEnvelope, NumericMatrix,
    NumericView, ObservationId, Phase, PortablePredictorPackage, PredictionKind, SampleId,
    SampleRelation, SampleRelationSet, Shared, TrainingReplayRequest,
    EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V1, TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
};
use serde::Serialize;
#[cfg(feature = "methods-dynamic")]
use sha2::{Digest, Sha256};
use tempfile::TempDir;

#[path = "matrix_cohort.rs"]
mod matrix_cohort;
pub use matrix_cohort::*;

#[cfg(feature = "methods-dynamic")]
const MAX_ATTESTED_METHODS_LIBRARY_BYTES: u64 = 64 * 1024 * 1024;
pub(crate) struct AttestedMethodsLibrary {
    source_canonical_path: PathBuf,
    pub(crate) sha256: String,
    /// Attested bytes of a dynamic library, copied into its private snapshot.
    /// A linked build never reads or copies its image.
    #[cfg(feature = "methods-dynamic")]
    bytes: Vec<u8>,
}

/// The first error of the library, given again at each later call.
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
        Self(Arc::new(methods_error(value)))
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

/// The path, the length and the time of change of a file.
#[cfg(feature = "methods-dynamic")]
type FileStamp = (PathBuf, u64, std::time::SystemTime);

/// The file that this process hashed, and its SHA-256.
#[cfg(feature = "methods-dynamic")]
static HASHED_METHODS_LIBRARY: Mutex<Option<(FileStamp, String)>> = Mutex::new(None);

/// The library that this process already runs, when its file is the one that was hashed.
#[cfg(feature = "methods-dynamic")]
fn running_methods_library(file: &FileStamp) -> Option<AttestedMethodsLibrary> {
    let hashed = HASHED_METHODS_LIBRARY.lock().ok()?;
    let (_, sha256) = hashed.as_ref().filter(|(known, _)| known == file)?;
    let configured = CONFIGURED_METHODS_LIBRARY.get()?.lock().ok()?;
    let running = configured.as_ref()?;
    let same = running.source_canonical_path == file.0 && running.sha256 == *sha256;
    same.then(|| AttestedMethodsLibrary {
        source_canonical_path: file.0.clone(),
        sha256: sha256.clone(),
        bytes: Vec::new(), // The snapshot has them.
    })
}

#[cfg(feature = "methods-dynamic")]
fn read_library(mut reader: impl Read, label: &str) -> Result<Vec<u8>, MethodsError> {
    let mut bytes = Vec::new();
    reader
        .by_ref()
        .take(MAX_ATTESTED_METHODS_LIBRARY_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| methods_error(format!("cannot read {label}: {error}")))?;
    if bytes.len() as u64 > MAX_ATTESTED_METHODS_LIBRARY_BYTES {
        return Err(methods_error(format!(
            "{label} exceeds the {MAX_ATTESTED_METHODS_LIBRARY_BYTES} byte limit"
        )));
    }
    Ok(bytes)
}

fn attest_methods_library(
    path: &Path,
    expected_sha256: &str,
) -> Result<AttestedMethodsLibrary, MethodsError> {
    let attested = read_methods_library_identity(path)?;
    if attested.sha256 != expected_sha256 {
        return Err(methods_error(format!(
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

pub(crate) fn read_methods_library_identity(
    path: &Path,
) -> Result<AttestedMethodsLibrary, MethodsError> {
    if !path.is_absolute() {
        return Err(methods_error("libn4m path must be absolute"));
    }
    let link_metadata = std::fs::symlink_metadata(path)
        .map_err(|error| methods_error(format!("cannot inspect libn4m identity: {error}")))?;
    if link_metadata.file_type().is_symlink() || !link_metadata.is_file() {
        return Err(methods_error(
            "libn4m identity must name a regular non-symlink file",
        ));
    }
    #[cfg(feature = "methods-dynamic")]
    if link_metadata.len() > MAX_ATTESTED_METHODS_LIBRARY_BYTES {
        return Err(methods_error(format!(
            "attested libn4m exceeds the {MAX_ATTESTED_METHODS_LIBRARY_BYTES} byte limit"
        )));
    }
    let source_canonical_path = std::fs::canonicalize(path)
        .map_err(|error| methods_error(format!("cannot canonicalize libn4m identity: {error}")))?;
    if !canonical_path_matches_request(&source_canonical_path, path) {
        return Err(methods_error(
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
        let changed = link_metadata.modified();
        let changed = changed.unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        let read = (source_canonical_path.clone(), link_metadata.len(), changed);
        if let Some(running) = running_methods_library(&read) {
            return Ok(running);
        }
        let file = File::open(path)
            .map_err(|error| methods_error(format!("cannot open attested libn4m: {error}")))?;
        let opened_metadata = file
            .metadata()
            .map_err(|error| methods_error(format!("cannot inspect opened libn4m: {error}")))?;
        if !opened_metadata.is_file() || opened_metadata.len() != link_metadata.len() {
            return Err(methods_error(
                "libn4m identity changed while opening the attested file",
            ));
        }
        let bytes = read_library(file, "attested libn4m")?;
        let actual = format!("{:x}", Sha256::digest(&bytes));
        if let Ok(mut hashed) = HASHED_METHODS_LIBRARY.lock() {
            *hashed = Some((read, actual.clone()));
        }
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
) -> Result<AttestedMethodsLibrary, MethodsError> {
    let identity = MethodsRuntime::configure(&source_canonical_path)
        .and_then(|runtime| runtime.identity())
        .map_err(|error| {
            methods_error(format!(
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
) -> Result<PathBuf, MethodsError> {
    let snapshot_path = std::fs::canonicalize(&configured.snapshot_path).map_err(|error| {
        methods_error(format!(
            "cannot canonicalize configured libn4m snapshot `{}`: {error}",
            configured.snapshot_path.display()
        ))
    })?;
    let path_matches = configured.source_canonical_path == attested.source_canonical_path
        || snapshot_path == attested.source_canonical_path;
    if !path_matches || configured.sha256 != attested.sha256 {
        return Err(methods_error(format!(
            "libn4m process identity is already fixed to `{}` at SHA-256 {}; requested `{}` at SHA-256 {}",
            configured.source_canonical_path.display(),
            configured.sha256,
            attested.source_canonical_path.display(),
            attested.sha256
        )));
    }
    if let Some(error) = &configured.abi_error {
        return Err(methods_error(format!(
            "the configured libn4m process identity failed Methods ABI verification: {error}"
        )));
    }
    Ok(snapshot_path)
}

#[cfg(feature = "methods-dynamic")]
fn write_attested_methods_snapshot(
    attested: &AttestedMethodsLibrary,
) -> Result<(TempDir, PathBuf), MethodsError> {
    let directory = tempfile::Builder::new()
        .prefix("nirs4all-core-libn4m-")
        .tempdir()
        .map_err(|error| {
            methods_error(format!("cannot create private libn4m snapshot: {error}"))
        })?;
    let file_name = attested
        .source_canonical_path
        .file_name()
        .ok_or_else(|| methods_error("attested libn4m path has no file name"))?;
    let snapshot_path = directory.path().join(file_name);
    let mut snapshot = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&snapshot_path)
        .map_err(|error| {
            methods_error(format!("cannot create private libn4m snapshot: {error}"))
        })?;
    snapshot
        .write_all(&attested.bytes)
        .and_then(|()| snapshot.sync_all())
        .map_err(|error| {
            methods_error(format!("cannot persist private libn4m snapshot: {error}"))
        })?;
    drop(snapshot);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&snapshot_path, std::fs::Permissions::from_mode(0o400)).map_err(
            |error| methods_error(format!("cannot protect private libn4m snapshot: {error}")),
        )?;
    }
    #[cfg(not(unix))]
    {
        let mut permissions = std::fs::metadata(&snapshot_path)
            .map_err(|error| methods_error(format!("cannot inspect libn4m snapshot: {error}")))?
            .permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&snapshot_path, permissions).map_err(|error| {
            methods_error(format!("cannot protect private libn4m snapshot: {error}"))
        })?;
    }

    let written = read_library(
        File::open(&snapshot_path)
            .map_err(|error| methods_error(format!("cannot reopen libn4m snapshot: {error}")))?,
        "private libn4m snapshot",
    )?;
    if written != attested.bytes {
        return Err(methods_error(
            "private libn4m snapshot does not match the attested source bytes",
        ));
    }
    let snapshot_path = std::fs::canonicalize(&snapshot_path).map_err(|error| {
        methods_error(format!(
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

pub(crate) fn configure_attested_methods_library(
    path: &Path,
    expected_sha256: &str,
) -> Result<PathBuf, MethodsError> {
    if expected_sha256.len() != 64
        || !expected_sha256
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(methods_error(
            "libn4m SHA-256 identity must be 64 lowercase hexadecimal characters",
        ));
    }
    let attested = attest_methods_library(path, expected_sha256)?;
    configure_methods_library_identity(attested)
}

fn configure_methods_library_identity(
    attested: AttestedMethodsLibrary,
) -> Result<PathBuf, MethodsError> {
    configure_methods_library_identity_typed(attested).map_err(methods_error)
}

fn configure_methods_library_identity_typed(
    attested: AttestedMethodsLibrary,
) -> dag_ml_core::artifact_facets::FacetResult<PathBuf> {
    use dag_ml_core::artifact_facets::FacetRefusal;
    let unavailable = |source: MethodsError| FacetRefusal::RuntimeUnavailable {
        source: Box::new(source),
    };
    let lock = CONFIGURED_METHODS_LIBRARY.get_or_init(|| Mutex::new(None));
    let mut configured = lock
        .lock()
        .map_err(|_| unavailable(methods_error("libn4m process identity lock is poisoned")))?;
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
/// The first call records the digest of the file, and a later call must give the same one.
pub fn configure_methods_runtime_for_source(path: &Path) -> Result<MethodsRuntime, MethodsError> {
    let canonical = std::fs::canonicalize(path)
        .map_err(|error| methods_error(format!("cannot canonicalize libn4m source: {error}")))?;
    let attested = read_methods_library_identity(&canonical)?;
    let snapshot_path = configure_methods_library_identity(attested)?;
    MethodsRuntime::configure(&snapshot_path).map_err(|error| {
        methods_error(format!(
            "cannot open the process-attested Methods runtime: {error}"
        ))
    })
}

/// The source selected by the host for operations that also prepare a recipe.
pub(crate) fn configured_source() -> Option<PathBuf> {
    let library = CONFIGURED_METHODS_LIBRARY.get()?.lock().ok()?;
    Some(library.as_ref()?.source_canonical_path.clone())
}

type Finder = dyn Fn() -> Result<Option<PathBuf>, String> + Send + Sync;
static FINDER: OnceLock<Box<Finder>> = OnceLock::new();

/// How the host finds the library. Core asks at the first method outside a run: a question about
/// stored results can need none, and finding the library can load a large package. The first
/// finder of a process stays.
pub fn find_methods_library_with(
    finder: impl Fn() -> Result<Option<PathBuf>, String> + Send + Sync + 'static,
) {
    let _ = FINDER.set(Box::new(finder));
}

/// A question about a method comes before a run or after it. It selects the library of
/// `N4M_LIBRARY_PATH` as the run does, or the one that the host finds, because one process has one
/// image of the library.
pub(crate) fn select_methods_library() -> Result<(), String> {
    if configured_source().is_some() {
        return Ok(());
    }
    let path = match (std::env::var_os("N4M_LIBRARY_PATH"), FINDER.get()) {
        (Some(path), _) => Some(path.into()),
        (None, Some(find)) => find()?,
        (None, None) => None,
    };
    match path {
        Some(path) => configure_methods_runtime_for_source(&path)
            .map(|_| ())
            .map_err(|error| error.to_string()),
        None => Ok(()),
    }
}

/// Configure the existing process-attested snapshot against an explicit digest.
/// Native owner actions call this only after static admission has succeeded.
/// Keeping the original error typed lets that action distinguish an unavailable
/// runtime from an owner or operation refusal.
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
/// call that took a library path and refuses before that, because no file has been selected.
pub fn methods_runtime_attestation() -> Result<MethodsRuntimeAttestation, MethodsError> {
    #[cfg(feature = "methods-linked")]
    let (source_library_path, runtime) = {
        let runtime = MethodsRuntime::linked().map_err(methods_error)?;
        (runtime.library_path().to_path_buf(), runtime)
    };
    #[cfg(feature = "methods-dynamic")]
    let (source_library_path, runtime) = {
        let lock = CONFIGURED_METHODS_LIBRARY.get_or_init(|| Mutex::new(None));
        let configured = lock
            .lock()
            .map_err(|_| methods_error("libn4m process identity lock is poisoned"))?;
        let configured = configured.as_ref().ok_or_else(|| {
            methods_error(
                "no libn4m is configured in this process: set N4M_LIBRARY_PATH or give its path",
            )
        })?;
        if let Some(error) = &configured.abi_error {
            return Err(methods_error(format!(
                "the configured libn4m process identity failed Methods ABI verification: {error}"
            )));
        }
        let runtime =
            MethodsRuntime::configure(&configured.snapshot_path).map_err(methods_error)?;
        (configured.source_canonical_path.clone(), runtime)
    };
    Ok(MethodsRuntimeAttestation {
        source_library_path,
        runtime: runtime.identity().map_err(methods_error)?,
    })
}

#[cfg(test)]
mod json_tests {
    use super::*;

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
    fn matrix_product_contract_requires_one_external_requirement() {
        assert!(require_exactly_one_matrix_data_requirement(1).is_ok());
        for count in [0, 2, usize::MAX] {
            let error = require_exactly_one_matrix_data_requirement(count)
                .expect_err("a single X matrix cannot bind an ambiguous requirement set");
            assert!(error.to_string().contains("needs one data requirement"));
            assert!(error.to_string().contains(&count.to_string()));
        }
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
        configure_attested_methods_runtime(&image, &sha256).expect("the mapped image");
        let runtime = configure_methods_runtime_for_source(&image).expect("the mapped image");
        assert_eq!(runtime.library_path(), image);
        let error = configure_attested_methods_runtime(&image, &"0".repeat(64)).unwrap_err();
        assert!(error.to_string().contains("SHA-256 identity mismatch"));

        // A byte-identical copy is a second image: refused, and never opened.
        let directory = tempfile::tempdir().expect("private directory");
        let copy = std::fs::canonicalize(directory.path())
            .unwrap()
            .join(image.file_name().unwrap());
        let alias = copy.with_file_name("linked-image-alias.so");
        std::fs::hard_link(&image, &alias).expect("hard link to the mapped image");
        configure_attested_methods_runtime(&alias, &sha256).expect("alias of the mapped image");
        let aliased =
            configure_methods_runtime_for_source(&alias).expect("alias of the mapped image");
        assert_eq!(aliased.library_path(), image);
        std::fs::copy(&image, &copy).expect("byte-identical copy");
        for refusal in [
            configure_attested_methods_runtime(&copy, &sha256)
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

    #[cfg(feature = "methods-dynamic")]
    #[test]
    fn dynamic_runtime_reports_its_attested_source_and_private_snapshot() {
        let Ok(path) = std::env::var("NIRS4ALL_METHODS_LIB") else {
            return;
        };
        let source = std::fs::canonicalize(path).expect("libn4m");
        let sha256 = format!("{:x}", Sha256::digest(std::fs::read(&source).unwrap()));
        configure_methods_runtime_for_source(&source).expect("runtime");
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
            let error = configure_methods_runtime_for_source(&source).unwrap_err();
            println!("refused: {error}");
            return;
        }
        configure_methods_runtime_for_source(&source).expect("runtime");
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
                    "methods_library::runtime_mode_tests::snapshot_exit_child",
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
