//! Opt-in sealed memfd lease for one dense NIR signal, PREDICT only.
//!
//! A publisher writes a finite little-endian `f64` row-major matrix straight
//! into an anonymous memory file, seals it, and hands the descriptor number to
//! consumers in the same trusted process group. Consumers must request the same
//! sample identities in the same order.
//!
//! The descriptor number is untrusted until checked: it is duplicated first,
//! then its seals, file identity, length and DMD manifest are verified. The DMD
//! fingerprint covers identities, shape and values. It does not cover the
//! wavelengths, which consumers must still compare with their model axis.

use std::ffi::{c_int, c_void};
use std::fs::{File, Metadata};
use std::io::Error;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::MetadataExt;
use std::ptr::{self, NonNull};

use dag_ml_data_crate::{
    NdTensorDType, NdTensorManifest, NdTensorView, ObservationId, RepresentationId,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const PROFILE: &str = "sealed_memfd_v1";
const AXIS_UNIT: &str = "nm";
const REPRESENTATION: &str = "signal_1d";
const CONTAINER: &str = "dense";
/// Leases never occupy the standard streams.
const FIRST_FD: c_int = 3;
const REQUIRED_SEALS: c_int =
    libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    profile: String,
    fd: c_int,
    device: String,
    inode: String,
    tensor: NdTensorManifest,
    axis_unit: String,
    wavelengths: Vec<f64>,
}

impl Descriptor {
    fn parse(json: &str) -> Result<Self, String> {
        let invalid = |error| format!("invalid sealed signal descriptor: {error}");
        let descriptor: Self = serde_json::from_str(json).map_err(invalid)?;
        // The DMD manifest type tolerates unknown fields; this profile does not.
        let raw: Value = serde_json::from_str(json).map_err(invalid)?;
        if raw["tensor"] != serde_json::to_value(&descriptor.tensor).map_err(invalid)? {
            return Err("sealed signal tensor manifest has unexpected fields".to_string());
        }
        if descriptor.profile != PROFILE {
            return Err(format!("sealed signal profile must be `{PROFILE}`"));
        }
        if descriptor.axis_unit != AXIS_UNIT {
            return Err(format!("sealed signal axis unit must be `{AXIS_UNIT}`"));
        }
        if descriptor.fd < FIRST_FD {
            return Err(format!(
                "sealed signal descriptor number must be at least {FIRST_FD}"
            ));
        }
        Ok(descriptor)
    }
}

/// One owned mapping of a whole memory file, unmapped on drop.
#[derive(Debug)]
struct Mapping(NonNull<[u8]>);

impl Mapping {
    /// Maps the file from offset zero. `bytes` must equal the file length, and
    /// the length must not shrink while the mapping lives.
    fn new(file: &File, bytes: usize, protection: c_int, flags: c_int) -> Result<Self, String> {
        // SAFETY: a null hint without MAP_FIXED cannot replace existing memory,
        // and `file` keeps the descriptor open for the duration of the call.
        let address = unsafe {
            libc::mmap(
                ptr::null_mut(),
                bytes,
                protection,
                flags,
                file.as_raw_fd(),
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(os_error("cannot map the sealed signal"));
        }
        let Some(address) = NonNull::new(address.cast::<u8>()) else {
            // SAFETY: a successful mapping at zero cannot back a Rust slice.
            unsafe { libc::munmap(address, bytes) };
            return Err("sealed signal was mapped at address zero".to_string());
        };
        Ok(Self(NonNull::slice_from_raw_parts(address, bytes)))
    }

    /// Maps a payload already accepted by [`sealed_metadata`].
    ///
    /// MAP_PRIVATE still reads the shared pages in place. Linux before 6.7
    /// refuses even read-only MAP_SHARED mappings of a write-sealed file.
    fn read_only(file: &File, bytes: usize) -> Result<Self, String> {
        Self::new(file, bytes, libc::PROT_READ, libc::MAP_PRIVATE)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the region is readable, initialized by the kernel and lives as
        // long as `self`. The seals exclude any later write or truncation.
        unsafe { self.0.as_ref() }
    }

    fn values(&self) -> &[f64] {
        let bytes = self.bytes();
        // SAFETY: mappings are page aligned, the element count is rounded down
        // to the mapped length, and every bit pattern is a valid f64. The module
        // is little-endian only, so stored and native byte orders agree.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / size_of::<f64>()) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this value exclusively owns the region returned by mmap, and
        // every slice borrowed from it has ended.
        unsafe { libc::munmap(self.0.as_ptr().cast::<c_void>(), self.0.len()) };
    }
}

/// A verified read-only lease, independent of the publisher's descriptor.
#[derive(Debug)]
pub struct VerifiedSignal {
    file: File,
    payload: Mapping,
    manifest: NdTensorManifest,
    wavelengths: Vec<f64>,
}

impl VerifiedSignal {
    /// Duplicates and verifies a published lease for exactly these samples.
    ///
    /// Reads the payload to check finiteness and recompute its DMD manifest,
    /// without copying it. Refuses any descriptor, seal, file identity, length,
    /// sample order or content mismatch.
    pub fn open(descriptor_json: &str, sample_ids: &[String]) -> Result<Self, String> {
        let descriptor = Descriptor::parse(descriptor_json)?;
        check_wavelengths(&descriptor.wavelengths)?;
        let observation_ids = observation_ids(sample_ids)?;
        if descriptor.tensor.observation_ids != observation_ids {
            return Err("sealed signal sample identities or order do not match".to_string());
        }
        let columns = descriptor.wavelengths.len();
        let bytes = payload_bytes(observation_ids.len(), columns)?;

        let file = duplicate(descriptor.fd)?;
        let metadata = sealed_metadata(&file, bytes)?;
        if metadata.dev().to_string() != descriptor.device
            || metadata.ino().to_string() != descriptor.inode
        {
            return Err("sealed signal descriptor refers to another file".to_string());
        }
        let payload = Mapping::read_only(&file, bytes)?;
        let manifest = payload_manifest(
            &payload,
            &descriptor.tensor.tensor_id,
            &observation_ids,
            columns,
        )?;
        if manifest != descriptor.tensor {
            return Err("sealed signal content does not match its DMD manifest".to_string());
        }
        Ok(Self {
            file,
            payload,
            manifest,
            wavelengths: descriptor.wavelengths,
        })
    }

    /// Row-major values, one row per sample and one column per wavelength.
    pub fn values(&self) -> &[f64] {
        self.payload.values()
    }

    /// The verified sealed file, for hosts that need their own mapping.
    ///
    /// Map it privately and read-only: Linux before 6.7 refuses shared mappings
    /// of a write-sealed file.
    pub fn file(&self) -> &File {
        &self.file
    }

    /// The DMD manifest recomputed from the sealed payload.
    pub fn manifest(&self) -> &NdTensorManifest {
        &self.manifest
    }

    /// Declared wavelengths in nanometres, not covered by the DMD fingerprint.
    pub fn wavelengths(&self) -> &[f64] {
        &self.wavelengths
    }
}

/// Publishes one sealed signal and returns its owner and JSON descriptor.
///
/// `fill` receives the zeroed payload in place and must write every value as a
/// row-major little-endian `f64`. The file is close-on-exec, so the host must
/// explicitly pass it to a child under the same number. Keep the returned file
/// open until every consumer has opened the lease.
pub fn publish(
    source_id: &str,
    sample_ids: &[String],
    wavelengths: &[f64],
    fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
) -> Result<(File, String), String> {
    check_wavelengths(wavelengths)?;
    let observation_ids = observation_ids(sample_ids)?;
    let bytes = payload_bytes(observation_ids.len(), wavelengths.len())?;

    let file = create_memfd(bytes)?;
    fill_payload(&file, bytes, fill)?;
    add_seals(&file, REQUIRED_SEALS)?;

    let metadata = sealed_metadata(&file, bytes)?;
    let payload = Mapping::read_only(&file, bytes)?;
    let tensor = payload_manifest(&payload, source_id, &observation_ids, wavelengths.len())?;
    let descriptor = Descriptor {
        profile: PROFILE.to_string(),
        fd: file.as_raw_fd(),
        device: metadata.dev().to_string(),
        inode: metadata.ino().to_string(),
        tensor,
        axis_unit: AXIS_UNIT.to_string(),
        wavelengths: wavelengths.to_vec(),
    };
    let json = serde_json::to_string(&descriptor)
        .map_err(|error| format!("cannot encode the sealed signal descriptor: {error}"))?;
    Ok((file, json))
}

fn os_error(action: &str) -> String {
    format!("{action}: {}", Error::last_os_error())
}

fn check_wavelengths(wavelengths: &[f64]) -> Result<(), String> {
    if wavelengths.is_empty() {
        return Err("sealed signal has no wavelengths".to_string());
    }
    if !wavelengths.iter().all(|value| value.is_finite()) {
        return Err("sealed signal wavelengths must be finite".to_string());
    }
    let mut sorted = wavelengths.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("sealed signal wavelengths must be unique".to_string());
    }
    Ok(())
}

/// Types the identities. DMD refuses duplicates when it builds the manifest.
fn observation_ids(sample_ids: &[String]) -> Result<Vec<ObservationId>, String> {
    if sample_ids.is_empty() {
        return Err("sealed signal has no samples".to_string());
    }
    sample_ids
        .iter()
        .map(|id| ObservationId::new(id.as_str()).map_err(|error| error.to_string()))
        .collect()
}

fn payload_bytes(rows: usize, columns: usize) -> Result<usize, String> {
    rows.checked_mul(columns)
        .and_then(|elements| elements.checked_mul(size_of::<f64>()))
        .filter(|bytes| *bytes <= isize::MAX as usize)
        .ok_or_else(|| "sealed signal size overflows the address space".to_string())
}

/// Duplicates any descriptor number; the kernel refuses closed or invalid ones.
fn duplicate(fd: c_int) -> Result<File, String> {
    // SAFETY: F_DUPFD_CLOEXEC takes integers only and touches no memory.
    let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, FIRST_FD) };
    if copy < 0 {
        return Err(os_error("cannot duplicate the sealed signal descriptor"));
    }
    // SAFETY: the kernel just returned this new descriptor, owned by nobody else.
    Ok(unsafe { File::from_raw_fd(copy) })
}

fn create_memfd(bytes: usize) -> Result<File, String> {
    // SAFETY: the name is a static NUL-terminated string.
    let fd = unsafe {
        libc::memfd_create(
            c"nirs4all-signal".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    if fd < 0 {
        return Err(os_error("cannot create the sealed signal"));
    }
    // SAFETY: the kernel just returned this new descriptor, owned by nobody else.
    let mut file = unsafe { File::from_raw_fd(fd) };
    if fd < FIRST_FD {
        file = duplicate(fd)?;
    }
    file.set_len(bytes as u64)
        .map_err(|error| format!("cannot size the sealed signal: {error}"))?;
    Ok(file)
}

/// Lets the caller write in place, then unmaps so that the file can be sealed.
fn fill_payload(
    file: &File,
    bytes: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
) -> Result<(), String> {
    let mapping = Mapping::new(
        file,
        bytes,
        libc::PROT_READ | libc::PROT_WRITE,
        libc::MAP_SHARED,
    )?;
    // SAFETY: the region is writable, zero-initialized and outlives the call.
    // The file is new and unpublished, so this is the only reference to it.
    fill(unsafe { &mut *mapping.0.as_ptr() })
}

fn add_seals(file: &File, seals: c_int) -> Result<(), String> {
    // SAFETY: F_ADD_SEALS takes integers only and touches no memory.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } < 0 {
        return Err(os_error("cannot seal the signal"));
    }
    Ok(())
}

/// Checks the seals before the length, which is only stable once sealed.
fn sealed_metadata(file: &File, bytes: usize) -> Result<Metadata, String> {
    // SAFETY: F_GET_SEALS takes no argument and touches no memory.
    let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
    if seals < 0 {
        return Err(os_error("cannot read the signal seals"));
    }
    if seals & REQUIRED_SEALS != REQUIRED_SEALS {
        return Err("signal seals are incomplete".to_string());
    }
    let metadata = file
        .metadata()
        .map_err(|error| format!("cannot inspect the sealed signal: {error}"))?;
    if !metadata.is_file() {
        return Err("sealed signal is not a regular file".to_string());
    }
    if metadata.len() != bytes as u64 {
        return Err(format!(
            "sealed signal has {} bytes, expected {bytes}",
            metadata.len()
        ));
    }
    Ok(metadata)
}

fn payload_manifest(
    payload: &Mapping,
    source_id: &str,
    observation_ids: &[ObservationId],
    columns: usize,
) -> Result<NdTensorManifest, String> {
    if !payload.values().iter().all(|value| value.is_finite()) {
        return Err("sealed signal values must be finite".to_string());
    }
    let representation_id =
        RepresentationId::new(REPRESENTATION).map_err(|error| error.to_string())?;
    NdTensorView {
        tensor_id: source_id,
        representation_id: &representation_id,
        container: CONTAINER,
        dtype: NdTensorDType::F64,
        shape: &[observation_ids.len(), columns],
        observation_ids,
        sample_ids: None,
        data: payload.bytes(),
        row_presence: None,
    }
    .manifest()
    .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::FileExt;

    use serde_json::json;

    use super::*;

    const VALUES: [f64; 6] = [0.1, -0.0, f64::MIN_POSITIVE / 2.0, 1.0 / 3.0, -4.5, 1e300];
    const WAVELENGTHS: [f64; 3] = [1100.1, 1102.0, 1104.3];

    fn ids(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn write_values(target: &mut [u8], values: &[f64]) {
        assert_eq!(target.len(), size_of_val(values));
        for (slot, value) in target.chunks_exact_mut(8).zip(values) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
    }

    fn publish_with(
        names: &[&str],
        wavelengths: &[f64],
        values: &[f64],
    ) -> Result<(File, String), String> {
        publish("nir", &ids(names), wavelengths, |target| {
            write_values(target, values);
            Ok(())
        })
    }

    fn lease() -> (File, String) {
        publish_with(&["s2", "s1"], &WAVELENGTHS, &VALUES).unwrap()
    }

    fn refusal(json: &str) -> String {
        VerifiedSignal::open(json, &ids(&["s2", "s1"])).unwrap_err()
    }

    #[test]
    fn verified_lease_keeps_exact_bits_after_the_original_closes() {
        let (file, json) = lease();
        assert!(file.as_raw_fd() >= FIRST_FD);
        let signal = VerifiedSignal::open(&json, &ids(&["s2", "s1"])).unwrap();
        drop(file);

        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(signal.values()), bits(&VALUES));
        assert_eq!(bits(signal.wavelengths()), bits(&WAVELENGTHS));

        let manifest = signal.manifest();
        assert_eq!(manifest.tensor_id, "nir");
        assert_eq!(manifest.representation_id.as_str(), REPRESENTATION);
        assert_eq!(manifest.container, CONTAINER);
        assert_eq!(manifest.dtype, NdTensorDType::F64);
        assert_eq!(manifest.shape, [2, 3]);

        let mut stored = [0_u8; 48];
        signal.file().read_exact_at(&mut stored, 0).unwrap();
        assert_eq!(stored.as_slice(), signal.payload.bytes());
    }

    #[test]
    fn sealed_payload_cannot_be_written_or_resized() {
        let (file, json) = lease();
        let signal = VerifiedSignal::open(&json, &ids(&["s2", "s1"])).unwrap();
        for file in [&file, signal.file()] {
            assert!(file.write_at(&[1], 0).is_err());
            assert!(file.set_len(0).is_err());
            assert!(file.set_len(4096).is_err());
            let writable = libc::PROT_READ | libc::PROT_WRITE;
            assert!(Mapping::new(file, 48, writable, libc::MAP_SHARED).is_err());
        }
        assert_eq!(signal.values(), VALUES);
    }

    #[test]
    fn sample_identities_and_order_must_match() {
        let (_file, json) = lease();
        for names in [
            &["s1", "s2"][..],
            &["s2"],
            &["s2", "s3"],
            &["s2", "s1", "s3"],
            &[],
        ] {
            assert!(VerifiedSignal::open(&json, &ids(names)).is_err());
        }
    }

    #[test]
    fn tampered_descriptors_are_refused() {
        let (_file, json) = lease();
        let (other, _other_json) = lease();
        let original: Value = serde_json::from_str(&json).unwrap();
        let inode = original["inode"].as_str().unwrap();
        for (pointer, value) in [
            ("/profile", json!("sealed_memfd_v2")),
            ("/axis_unit", json!("cm-1")),
            ("/fd", json!(-1)),
            ("/fd", json!(0)),
            ("/fd", json!(3.5)),
            ("/fd", json!(other.as_raw_fd())),
            ("/device", json!("x")),
            ("/inode", json!(format!("0{inode}"))),
            ("/wavelengths", json!([1100.0, 1102.0])),
            ("/wavelengths", json!([1100.0, 1100.0, 1104.0])),
            ("/wavelengths", json!([1100.0, null, 1104.0])),
            ("/tensor/tensor_id", json!("other")),
            ("/tensor/representation_id", json!("tabular_numeric")),
            ("/tensor/dtype", json!("f32")),
            ("/tensor/shape", json!([3, 2])),
            ("/tensor/data_bytes", json!(47)),
            ("/tensor/tensor_fingerprint", json!("0".repeat(64))),
        ] {
            let mut tampered = original.clone();
            *tampered.pointer_mut(pointer).unwrap() = value;
            assert!(!refusal(&tampered.to_string()).is_empty(), "{pointer}");
        }

        for pointer in ["", "/tensor"] {
            let mut extended = original.clone();
            extended.pointer_mut(pointer).unwrap()["extra"] = json!(true);
            refusal(&extended.to_string());
        }
        for field in original.as_object().unwrap().keys() {
            let mut incomplete = original.clone();
            incomplete.as_object_mut().unwrap().remove(field);
            refusal(&incomplete.to_string());
        }
        refusal("not json");
    }

    #[test]
    fn every_seal_is_required() {
        let (_file, json) = lease();
        for missing in [
            libc::F_SEAL_WRITE,
            libc::F_SEAL_SHRINK,
            libc::F_SEAL_GROW,
            libc::F_SEAL_SEAL,
        ] {
            let file = create_memfd(48).unwrap();
            fill_payload(&file, 48, |target| {
                write_values(target, &VALUES);
                Ok(())
            })
            .unwrap();
            add_seals(&file, REQUIRED_SEALS & !missing).unwrap();
            let metadata = file.metadata().unwrap();
            let mut descriptor: Value = serde_json::from_str(&json).unwrap();
            descriptor["fd"] = json!(file.as_raw_fd());
            descriptor["device"] = json!(metadata.dev().to_string());
            descriptor["inode"] = json!(metadata.ino().to_string());
            assert_eq!(
                refusal(&descriptor.to_string()),
                "signal seals are incomplete"
            );
        }
    }

    #[test]
    fn invalid_inputs_are_refused() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = publish_with(&["s1"], &[1100.0], &[value]).unwrap_err();
            assert_eq!(error, "sealed signal values must be finite");
            assert!(publish_with(&["s1"], &[value], &[1.0]).is_err());
        }
        assert!(publish_with(&["s1", "s1"], &[1100.0], &[1.0, 2.0]).is_err());
        assert!(publish_with(&[""], &[1100.0], &[1.0]).is_err());
        assert!(publish_with(&[], &[1100.0], &[]).is_err());
        assert!(publish_with(&["s1"], &[], &[]).is_err());
        assert!(publish_with(&["s1"], &[0.0, -0.0], &[1.0, 2.0]).is_err());
        assert!(publish("", &ids(&["s1"]), &[1100.0], |_| Ok(())).is_err());
        let error = publish("nir", &ids(&["s1"]), &[1100.0], |_| Err("stop".to_string()));
        assert_eq!(error.unwrap_err(), "stop");
    }

    #[test]
    fn payload_size_is_checked() {
        assert_eq!(payload_bytes(2, 3), Ok(48));
        assert!(payload_bytes(usize::MAX, 2).is_err());
        assert!(payload_bytes(isize::MAX as usize / 8 + 1, 1).is_err());
    }
}
