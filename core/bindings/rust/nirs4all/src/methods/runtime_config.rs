use crate::methods::contracts::*;
use dag_ml_core::{HpoError, HpoResult};
use serde::Serialize;
#[cfg(feature = "methods-dynamic")]
use sha2::{Digest, Sha256};
/// How the Methods runtime reaches libn4m, fixed at build time by exactly one
/// of the `methods-dynamic` and `methods-linked` features.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MethodsRuntimeLinkage {
    /// One explicitly selected libn4m file is opened at run time.
    Dynamic,
    /// The system loader maps libn4m at process start; nothing is opened later.
    Linked,
}

impl MethodsRuntimeLinkage {
    /// Stable lowercase name, equal to the `methods-*` feature suffix.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dynamic => "dynamic",
            Self::Linked => "linked",
        }
    }
}

impl std::fmt::Display for MethodsRuntimeLinkage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Identity of the libn4m image executing this process's Methods calls.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct MethodsRuntimeIdentity {
    pub linkage: MethodsRuntimeLinkage,
    /// Canonical configured file (dynamic) or attested mapped file (linked).
    pub library_path: std::path::PathBuf,
    /// SHA-256 of `library_path`. For a linked build it is computed once, when
    /// the mapped image is first attested.
    pub library_sha256: String,
    pub abi_version: (u32, u32, u32),
    pub version: String,
    pub git_revision: String,
    pub build_info: String,
}

/// Process-scoped binding to the exact Methods shared library used by native
/// controllers. The official `n4m` binding refuses a second, different
/// library, so a caller must configure this before constructing any Methods
/// controller. Relative paths, PATH lookup, and a sibling/worktree fallback
/// are deliberately not supported.
///
/// With `methods-linked`, the system loader has already mapped libn4m.
/// Nothing is opened or configured: [`MethodsRuntime::linked`] attests the
/// mapped file, and [`MethodsRuntime::configure`] accepts only a path naming
/// that same file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MethodsRuntime {
    library_path: std::path::PathBuf,
    abi_major: u32,
    abi_minor: u32,
}

impl MethodsRuntime {
    /// Linkage this build was compiled with.
    pub const LINKAGE: MethodsRuntimeLinkage = if cfg!(feature = "methods-linked") {
        MethodsRuntimeLinkage::Linked
    } else {
        MethodsRuntimeLinkage::Dynamic
    };

    pub fn configure(library_path: impl AsRef<std::path::Path>) -> HpoResult<Self> {
        let library_path = library_path.as_ref();
        if !library_path.is_absolute() {
            return Err(HpoError::RuntimeConfiguration {
                reason: "libn4m path must be absolute".to_string(),
            });
        }
        let canonical = std::fs::canonicalize(library_path).map_err(|error| {
            HpoError::RuntimeConfiguration {
                reason: format!(
                    "cannot resolve libn4m path `{}`: {error}",
                    library_path.display()
                ),
            }
        })?;
        let metadata =
            std::fs::metadata(&canonical).map_err(|error| HpoError::RuntimeConfiguration {
                reason: format!(
                    "cannot inspect libn4m path `{}`: {error}",
                    canonical.display()
                ),
            })?;
        if !metadata.is_file() {
            return Err(HpoError::RuntimeConfiguration {
                reason: format!(
                    "libn4m path `{}` is not a regular file",
                    canonical.display()
                ),
            });
        }
        #[cfg(feature = "methods-linked")]
        let canonical = {
            let image = crate::methods::linkage::linked_methods_image()
                .map_err(|reason| HpoError::RuntimeConfiguration { reason })?;
            crate::methods::linkage::require_same_file(&image, &canonical)
                .map_err(|reason| HpoError::RuntimeConfiguration { reason })?;
            image.path
        };
        #[cfg(not(feature = "methods-linked"))]
        n4m::configure_library(&canonical).map_err(|error| HpoError::RuntimeConfiguration {
            reason: format!("cannot load libn4m `{}`: {error}", canonical.display()),
        })?;
        Self::negotiated(canonical)
    }

    /// Attest the libn4m image mapped by the system loader in a
    /// `methods-linked` build. A dynamic build has no implicit image
    /// and refuses; it must use [`MethodsRuntime::configure`].
    pub fn linked() -> HpoResult<Self> {
        #[cfg(feature = "methods-linked")]
        {
            let image = crate::methods::linkage::linked_methods_image()
                .map_err(|reason| HpoError::RuntimeConfiguration { reason })?;
            Self::negotiated(image.path)
        }
        #[cfg(not(feature = "methods-linked"))]
        Err(HpoError::RuntimeConfiguration {
            reason: "this build uses the dynamic Methods runtime; configure an explicit \
                     absolute libn4m path"
                .to_string(),
        })
    }

    fn negotiated(canonical: std::path::PathBuf) -> HpoResult<Self> {
        // The binding owns library negotiation; artifact compatibility must use
        // the actual selected library, rather than the compilation floor.
        n4m::Context::new().map_err(|error| HpoError::RuntimeConfiguration {
            reason: format!(
                "libn4m `{}` does not satisfy Methods ABI {}.{}: {error}",
                canonical.display(),
                METHODS_ABI_MAJOR,
                METHODS_RUNTIME_ABI_MINOR
            ),
        })?;
        let (abi_major, abi_minor, _) =
            n4m::runtime_abi_version().map_err(|error| HpoError::RuntimeConfiguration {
                reason: format!("cannot query negotiated libn4m ABI: {error}"),
            })?;
        Ok(Self {
            library_path: canonical,
            abi_major,
            abi_minor,
        })
    }

    /// Re-establish that this runtime's library is the process image before a
    /// native call. Dynamic builds repeat the idempotent one-shot
    /// configuration; linked builds re-verify the attested mapping and never
    /// open a file.
    pub fn ensure_process_binding(&self) -> HpoResult<()> {
        #[cfg(feature = "methods-linked")]
        {
            let image = crate::methods::linkage::linked_methods_image()
                .map_err(|reason| HpoError::RuntimeConfiguration { reason })?;
            crate::methods::linkage::require_same_file(&image, &self.library_path)
                .map_err(|reason| HpoError::RuntimeConfiguration { reason })
        }
        #[cfg(not(feature = "methods-linked"))]
        n4m::configure_library(&self.library_path).map_err(|error| HpoError::RuntimeConfiguration {
            reason: format!(
                "cannot load libn4m `{}`: {error}",
                self.library_path.display()
            ),
        })
    }

    /// Linkage, file, digest, version, revision and build information of the
    /// executing libn4m image, read through its public C ABI.
    pub fn identity(&self) -> HpoResult<MethodsRuntimeIdentity> {
        self.ensure_process_binding()?;
        let build = n4m::build_identity().map_err(|error| HpoError::RuntimeConfiguration {
            reason: format!("cannot read libn4m build identity: {error}"),
        })?;
        #[cfg(feature = "methods-linked")]
        let library_sha256 = crate::methods::linkage::linked_methods_image()
            .map_err(|reason| HpoError::RuntimeConfiguration { reason })?
            .sha256;
        #[cfg(not(feature = "methods-linked"))]
        let library_sha256 = {
            let bytes = std::fs::read(&self.library_path).map_err(|error| {
                HpoError::RuntimeConfiguration {
                    reason: format!(
                        "cannot read libn4m `{}`: {error}",
                        self.library_path.display()
                    ),
                }
            })?;
            format!("{:x}", Sha256::digest(&bytes))
        };
        Ok(MethodsRuntimeIdentity {
            linkage: Self::LINKAGE,
            library_path: self.library_path.clone(),
            library_sha256,
            abi_version: build.abi_version,
            version: build.version,
            git_revision: build.git_revision,
            build_info: build.build_info,
        })
    }

    /// Canonical configured file (dynamic) or attested mapped file (linked).
    pub fn library_path(&self) -> &std::path::Path {
        &self.library_path
    }

    /// Actual ABI reported by the explicitly selected native Methods library.
    pub fn abi_version(&self) -> (u32, u32) {
        (self.abi_major, self.abi_minor)
    }

    pub(crate) fn ensure_n4me_compatible(
        &self,
        artifact: &dag_ml_core::runtime::ArtifactRef,
    ) -> dag_ml_core::Result<()> {
        if artifact.abi_major != Some(METHODS_ABI_MAJOR)
            || artifact.abi_min_minor != Some(METHODS_N4ME_MIN_ABI_MINOR)
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
                "native Methods estimator artifact `{}` must declare ABI {}.{}",
                artifact.id, METHODS_ABI_MAJOR, METHODS_N4ME_MIN_ABI_MINOR
            )));
        }
        validate_methods_abi_compatibility(
            self.abi_major,
            self.abi_minor,
            METHODS_ABI_MAJOR,
            METHODS_N4ME_MIN_ABI_MINOR,
        )
    }

    pub(crate) fn ensure_n4mm_compatible(
        &self,
        artifact: &dag_ml_core::runtime::ArtifactRef,
    ) -> dag_ml_core::Result<()> {
        let (required_major, required_min_minor) = methods_n4mm_abi_requirement(artifact)?;
        validate_methods_abi_compatibility(
            self.abi_major,
            self.abi_minor,
            required_major,
            required_min_minor,
        )
    }
}
