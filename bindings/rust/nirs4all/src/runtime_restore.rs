//! Host-initiated restoration of an explicitly approved set of managed
//! installations. The catalog query is inert and completes before provisioning.
use crate::native_workspace::{self, resolution::resolution_digest};
use crate::runtime_provider::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    workspace_id: String,
    expected_revision: i64,
    run_id: String,
    approvals: Vec<Approval>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Approval {
    lock_sha256: String,
    resolution_sha256: String,
    source: Source,
}

#[derive(Deserialize)]
#[serde(tag = "runtime", rename_all = "snake_case", deny_unknown_fields)]
enum Source {
    Python {
        python: PathBuf,
        uv: PathBuf,
        wheelhouse: PathBuf,
    },
    #[cfg(target_os = "linux")]
    R { bundle: PathBuf },
}

impl Source {
    fn runtime(&self) -> &'static str {
        match self {
            Self::Python { .. } => "python",
            #[cfg(target_os = "linux")]
            Self::R { .. } => "r",
        }
    }

    fn restore(&self, cache: &Path, spec: &str, digest: &str) -> Result<Value> {
        match self {
            Self::Python {
                python,
                uv,
                wheelhouse,
            } => crate::python_provider::prepare(spec, cache, python, uv, wheelhouse, Some(digest)),
            #[cfg(target_os = "linux")]
            Self::R { bundle } => crate::r_provider::prepare(spec, cache, bundle, Some(digest)),
        }
    }
}

pub fn restore(workspace: &Path, cache: &Path, input: &str) -> Result<Value> {
    let request: Request = serde_json::from_str(input)?;
    if request.schema != "nirs4all.runtime-restore.v1" {
        return Err("unsupported_runtime_restore".into());
    }
    let snapshot = native_workspace::execute(
        workspace,
        &json!({
            "schema":native_workspace::SCHEMA, "read_only":true,
            "expected_revision":request.expected_revision,
            "operation":{"name":"plan_installations", "run_id":request.run_id}
        })
        .to_string(),
        None,
    )?;
    if snapshot["workspace_id"] != request.workspace_id {
        return Err("workspace_identity_mismatch".into());
    }
    if cache.canonicalize()?.starts_with(workspace.canonicalize()?) {
        return Err("inside_workspace".into());
    }

    // Validate all approvals before starting even the first provider. Order
    // and local paths are never derived from an executable project field.
    let targets = snapshot["result"]["targets"]
        .as_array()
        .ok_or("missing_runtime_plan")?;
    let mut pending = BTreeMap::new();
    for approval in &request.approvals {
        if pending
            .insert(approval.lock_sha256.as_str(), approval)
            .is_some()
        {
            return Err("duplicate_runtime_approval".into());
        }
    }
    if pending.len() != targets.len() {
        return Err("runtime_installation_coverage".into());
    }
    let mut jobs = Vec::new();
    for target in targets {
        if target["status"] != "approval_required" {
            return Err("unavailable_runtime_resolution".into());
        }
        let hash = target["lock_sha256"]
            .as_str()
            .ok_or("missing_runtime_lock")?;
        let approval = pending.remove(hash).ok_or("missing_runtime_approval")?;
        let resolution = &target["resolution"];
        let spec = &resolution["spec"];
        if target["runtime"] != approval.source.runtime()
            || resolution["sha256"] != approval.resolution_sha256
            || resolution_digest(spec)? != approval.resolution_sha256
        {
            return Err("runtime_approval_mismatch".into());
        }
        jobs.push((approval, spec));
    }

    // Each cache key commits independently. A later failure leaves earlier
    // verified generations available for retry, with no change to the project.
    let mut prepared = Vec::new();
    for (approval, spec) in jobs {
        prepared.push(
            approval
                .source
                .restore(cache, &spec.to_string(), &approval.lock_sha256)?,
        );
    }
    Ok(
        json!({"schema":request.schema, "workspace_id":request.workspace_id,
              "revision":request.expected_revision, "run_id":request.run_id,
              "prepared":prepared}),
    )
}
