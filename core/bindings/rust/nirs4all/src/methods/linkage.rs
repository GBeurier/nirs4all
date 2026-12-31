//! Attestation of the libn4m image bound at link time.
//!
//! A `methods-linked` build lets the system loader map libn4m before
//! `main`. DAG-ML then never opens, copies or configures a library file. It
//! reads the process memory map, requires exactly one mapped libn4m image and
//! accepts a caller path only when it names that same file (device and inode).
//! A second image, even a byte-identical copy, would interpose its exported
//! symbols on the first one, so any second mapping is refused.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Mapped libn4m file attested once per process.
#[derive(Clone, Debug)]
pub(crate) struct LinkedMethodsImage {
    pub(crate) path: PathBuf,
    pub(crate) sha256: String,
    device: u64,
    inode: u64,
}

static ATTESTED: OnceLock<Result<LinkedMethodsImage, String>> = OnceLock::new();

/// Attest the linked image and verify that it is still the only libn4m mapped
/// in this process. The digest is computed once; the memory map is re-read on
/// every call so a later `dlopen` of another libn4m is refused.
pub(crate) fn linked_methods_image() -> Result<LinkedMethodsImage, String> {
    let image = ATTESTED.get_or_init(attest).clone()?;
    let current = single_mapped_image()?;
    if (current.device, current.inode) != (image.device, image.inode) {
        return Err(format!(
            "the mapped libn4m image changed from `{}` to `{}`",
            image.path.display(),
            current.path.display()
        ));
    }
    Ok(image)
}

/// Accept a caller path only when it resolves to the attested mapped file.
pub(crate) fn require_same_file(
    image: &LinkedMethodsImage,
    canonical: &Path,
) -> Result<(), String> {
    let (device, inode) = file_identity(canonical)?;
    if (device, inode) == (image.device, image.inode) {
        Ok(())
    } else {
        Err(format!(
            "libn4m `{}` is not the image linked into this process (`{}`); \
             a linked Methods build never loads a second library",
            canonical.display(),
            image.path.display()
        ))
    }
}

fn attest() -> Result<LinkedMethodsImage, String> {
    // Negotiate the ABI first: this references libn4m symbols, so the image is
    // mapped and compatible before its file is identified.
    n4m::build_identity().map_err(|error| format!("linked libn4m is unusable: {error}"))?;
    let mapped = single_mapped_image()?;
    let bytes = std::fs::read(&mapped.path).map_err(|error| {
        format!(
            "cannot read mapped libn4m `{}`: {error}",
            mapped.path.display()
        )
    })?;
    use sha2::{Digest, Sha256};
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    // The file must not have been replaced while it was read.
    if file_identity(&mapped.path)? != (mapped.device, mapped.inode) {
        return Err(format!(
            "mapped libn4m `{}` was replaced during attestation",
            mapped.path.display()
        ));
    }
    Ok(LinkedMethodsImage { sha256, ..mapped })
}

#[cfg(target_os = "linux")]
fn single_mapped_image() -> Result<LinkedMethodsImage, String> {
    let maps = std::fs::read_to_string("/proc/self/maps")
        .map_err(|error| format!("cannot read /proc/self/maps: {error}"))?;
    let (path, inode) = single_methods_mapping(&maps)?;
    let (device, file_inode) = file_identity(&path)?;
    if file_inode != inode {
        return Err(format!(
            "mapped libn4m `{}` was replaced after loading",
            path.display()
        ));
    }
    Ok(LinkedMethodsImage {
        path,
        sha256: String::new(),
        device,
        inode,
    })
}

/// Select the only libn4m file mapped in a `/proc/self/maps` text.
#[cfg(target_os = "linux")]
fn single_methods_mapping(maps: &str) -> Result<(PathBuf, u64), String> {
    let mut images: Vec<(PathBuf, u64)> = Vec::new();
    for line in maps.lines() {
        let Some((inode, path)) = parse_maps_line(line) else {
            continue;
        };
        let Some(name) = Path::new(path).file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let deleted = name.ends_with(" (deleted)");
        let name = name.trim_end_matches(" (deleted)");
        if name != "libn4m.so" && !name.starts_with("libn4m.so.") {
            continue;
        }
        if deleted {
            return Err(format!(
                "mapped libn4m `{path}` was deleted or replaced after loading"
            ));
        }
        let entry = (PathBuf::from(path), inode);
        if !images.contains(&entry) {
            images.push(entry);
        }
    }
    match images.len() {
        0 => Err(
            "no libn4m image is mapped in this process; a linked Methods build requires \
             the system loader to map libn4m"
                .to_string(),
        ),
        1 => Ok(images.remove(0)),
        count => Err(format!(
            "{count} distinct libn4m images are mapped ({}); one process must map exactly \
             one Methods image",
            images
                .iter()
                .map(|(path, _)| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// Return the inode and path of a file-backed `/proc/self/maps` line.
#[cfg(target_os = "linux")]
fn parse_maps_line(line: &str) -> Option<(u64, &str)> {
    // address perms offset dev inode pathname; the pathname may contain spaces.
    let mut rest = line;
    let mut inode = "";
    for index in 0..5 {
        rest = rest.trim_start();
        let end = rest.find(' ')?;
        if index == 4 {
            inode = &rest[..end];
        }
        rest = &rest[end..];
    }
    let path = rest.trim_start();
    if !path.starts_with('/') {
        return None;
    }
    Some((inode.parse().ok()?, path))
}

#[cfg(not(target_os = "linux"))]
fn single_mapped_image() -> Result<LinkedMethodsImage, String> {
    Err(
        "linked Methods image attestation reads /proc/self/maps and is implemented \
         only on Linux"
            .to_string(),
    )
}

#[cfg(unix)]
fn file_identity(path: &Path) -> Result<(u64, u64), String> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(path)
        .map_err(|error| format!("cannot inspect libn4m `{}`: {error}", path.display()))?;
    Ok((metadata.dev(), metadata.ino()))
}

#[cfg(not(unix))]
fn file_identity(path: &Path) -> Result<(u64, u64), String> {
    Err(format!(
        "cannot compare `{}` with the linked libn4m on this platform",
        path.display()
    ))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::{parse_maps_line, single_methods_mapping};

    #[test]
    fn maps_lines_yield_inode_and_path_including_spaces() {
        assert_eq!(
            parse_maps_line(
                "7f00-7f10 r-xp 00001000 08:30 1234567                    /opt/m b/libn4m.so.2.25.0"
            ),
            Some((1234567, "/opt/m b/libn4m.so.2.25.0"))
        );
        assert_eq!(parse_maps_line("7f00-7f10 rw-p 00000000 00:00 0 "), None);
        assert_eq!(
            parse_maps_line("7ffc-7ffd rw-p 00000000 00:00 0                          [stack]"),
            None
        );
    }

    #[test]
    fn maps_scan_requires_exactly_one_methods_image() {
        let linked = "7f00-7f10 r-xp 00001000 08:30 11 /opt/a/libn4m.so.2.25.0\n\
                      7f10-7f20 r--p 00011000 08:30 11 /opt/a/libn4m.so.2.25.0\n\
                      7f20-7f30 r-xp 00001000 08:30 12 /usr/lib/libn4m_fit_witness.so\n";
        assert_eq!(
            single_methods_mapping(linked),
            Ok(("/opt/a/libn4m.so.2.25.0".into(), 11))
        );
        // A byte-identical copy opened later is a second inode and is refused.
        let second = format!("{linked}7f40-7f50 r-xp 00001000 08:30 13 /tmp/b/libn4m.so.2\n");
        assert!(single_methods_mapping(&second)
            .unwrap_err()
            .starts_with("2 distinct libn4m images are mapped"));
        assert!(
            single_methods_mapping("7f00-7f10 r-xp 0 08:30 11 /opt/a/libdag.so\n")
                .unwrap_err()
                .starts_with("no libn4m image is mapped")
        );
        assert!(single_methods_mapping(
            "7f00-7f10 r-xp 0 08:30 11 /opt/a/libn4m.so.2.25.0 (deleted)\n"
        )
        .unwrap_err()
        .contains("deleted or replaced"));
    }
}
