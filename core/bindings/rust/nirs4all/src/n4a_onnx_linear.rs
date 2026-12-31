//! ONNX ML linear regression over a closed Core V1 archive.
//!
//! DAG-ML admits the raw graph. Core binds the graph to named axes and a
//! predict-only entrypoint. Inspection never loads a runtime. Only a host
//! with a caller-selected ONNX Runtime can turn a plan into predictions.

use crate::archive_codec::sha256;
use crate::n4a::*;
use crate::n4a_physical::try_copy;
use dag_ml_core::onnx_linear::{self, LinearGraph};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeSet;

pub const PROFILE: &str = "onnx-linear-regression@1";
const SCHEMA: &str = "nirs4all.onnx-linear.v1";
const OWNER: &str = "nirs4all-core";
const ROOT: &str = "model/descriptor.json";
const GRAPH: &str = "model/graph.onnx";
const PREDICT: &str = "predict";

type Result<T> = std::result::Result<T, N4aError>;

fn refusal(detail: impl std::fmt::Display) -> N4aError {
    N4aError::Manifest(format!("{PROFILE}: {detail}"))
}

fn invalid_request(detail: impl std::fmt::Display) -> N4aError {
    N4aError::Request(format!("{PROFILE}: {detail}"))
}

/// Host declarations, kept separate from facts derived from the ONNX graph.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Axes {
    pub feature_names: Vec<String>,
    pub target_names: Vec<String>,
    pub input_representation: String,
    pub output_representation: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    schema: String,
    graph_sha256: String,
    axes: Axes,
}

/// Verified archive identity and structural capabilities, independent of ORT.
#[derive(Debug, Serialize)]
pub struct Info {
    pub profile: &'static str,
    pub container_sha256: String,
    pub model_fingerprint: String,
    pub graph_sha256: String,
    #[serde(flatten)]
    pub axes: Axes,
    #[serde(flatten)]
    pub graph: LinearGraph,
}

/// Names refer to the physical row and column order of one dense matrix.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub sample_ids: Vec<String>,
    pub feature_names: Vec<String>,
    pub input_representation: String,
    pub shape: [usize; 2],
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.trim() == name && !name.chars().any(char::is_control)
}

fn labels(names: &[String], count: usize, axis: &str) -> std::result::Result<(), String> {
    let mut seen = BTreeSet::new();
    if count == 0
        || names.len() != count
        || names
            .iter()
            .any(|name| !valid_name(name) || !seen.insert(name))
    {
        return Err(format!(
            "expected {count} unique, nonempty {axis} labels in physical order"
        ));
    }
    Ok(())
}

fn inspect_graph(bytes: &[u8], axes: &Axes) -> Result<LinearGraph> {
    let graph = onnx_linear::inspect(bytes).map_err(refusal)?;
    labels(&axes.feature_names, graph.feature_count, "feature").map_err(refusal)?;
    labels(&axes.target_names, graph.target_count, "target").map_err(refusal)?;
    if !valid_name(&axes.input_representation) {
        return Err(refusal("invalid input representation"));
    }
    if !valid_name(&axes.output_representation) {
        return Err(refusal("invalid output representation"));
    }
    Ok(graph)
}

// Both directions use exactly this closure. The root digest also commits to
// the raw graph digest, axis order and both representation declarations.
fn manifest(fingerprint: &str, members: Vec<N4aMember>) -> N4aManifest {
    N4aManifest {
        schema: N4A_SCHEMA.into(),
        schema_version: 1,
        minimum_reader_version: 1,
        physical_profile: N4A_PHYSICAL_PROFILE.into(),
        container_id: format!("onnx-linear:{fingerprint}"),
        required_features: vec![],
        members,
        artifacts: vec![N4aArtifact {
            id: "model".into(),
            kind: ArtifactKind::Model,
            owner: OWNER.into(),
            content_type: ContentType {
                id: SCHEMA.into(),
                version: 1,
            },
            identity: OwnerIdentity {
                owner: OWNER.into(),
                schema: SCHEMA.into(),
                schema_version: 1,
                fingerprint_profile: "sha256".into(),
                fingerprint: fingerprint.into(),
            },
            storage: N4aStorage::Embedded {
                root_member: ROOT.into(),
                member_paths: vec![ROOT.into(), GRAPH.into()],
            },
            requirements: None,
        }],
        links: vec![],
        entrypoints: vec![N4aEntrypoint {
            id: PREDICT.into(),
            owner: OWNER.into(),
            operation: PREDICT.into(),
            root_artifact: "model".into(),
            input_artifacts: vec![],
            required_features: vec![PROFILE.into()],
            requirements: None,
        }],
    }
}

/// Pack an existing admitted model. The bytes are never edited or converted.
pub fn write(model: &[u8], axes: Axes) -> Result<Vec<u8>> {
    inspect_graph(model, &axes)?;
    let root = serde_json::to_vec(&Descriptor {
        schema: SCHEMA.into(),
        graph_sha256: sha256(model),
        axes,
    })
    .map_err(refusal)?;
    let members = [ROOT, GRAPH]
        .map(|path| N4aMember {
            path: path.into(),
            byte_length: 0,
            sha256: "0".repeat(64),
        })
        .to_vec();
    let request = N4aWriteRequest {
        manifest: manifest(&sha256(&root), members),
        members: vec![
            N4aMemberInput {
                path: ROOT,
                bytes: &root,
            },
            N4aMemberInput {
                path: GRAPH,
                bytes: model,
            },
        ],
    };
    write_n4a_bytes(request, N4aMemoryBudget::host_allocator()).map(|(_, bytes)| bytes)
}

fn admit(container: &impl N4aMemberBytes) -> Result<(Info, Cow<'_, [u8]>)> {
    let metadata = container.metadata();
    let stored = metadata.manifest();
    let [root, graph] = stored.members.as_slice() else {
        return Err(refusal(
            "a descriptor and one embedded ONNX graph are required",
        ));
    };
    if root.path != ROOT
        || graph.path != GRAPH
        || &manifest(&root.sha256, stored.members.clone()) != stored
    {
        return Err(refusal(
            "archive does not declare the closed linear prediction profile",
        ));
    }
    let descriptor: Descriptor =
        serde_json::from_slice(&container.member_bytes(ROOT)?).map_err(refusal)?;
    if descriptor.schema != SCHEMA || descriptor.graph_sha256 != graph.sha256 {
        return Err(refusal("descriptor schema or graph identity mismatch"));
    }
    let model = container.member_bytes(GRAPH)?;
    let facts = inspect_graph(&model, &descriptor.axes)?;
    let admission = OwnerAdmission {
        binding: metadata.operation_binding(PREDICT).map_err(refusal)?,
        status: OwnerAdmissionStatus::Verified,
        supported_features: vec![PROFILE.into()],
    };
    metadata
        .require_operation(PREDICT, Some(&admission))
        .map_err(refusal)?;
    Ok((
        Info {
            profile: PROFILE,
            container_sha256: metadata.receipt().container_sha256.clone(),
            model_fingerprint: root.sha256.clone(),
            graph_sha256: descriptor.graph_sha256,
            axes: descriptor.axes,
            graph: facts,
        },
        model,
    ))
}

/// Inspect the prediction contract without importing an execution provider.
pub fn inspect(archive: &[u8]) -> Result<Info> {
    let container = open_n4a_bytes(archive, N4aMemoryBudget::host_allocator())?;
    admit(&container).map(|(info, _)| info)
}

/// A snapshot of exactly the bytes admitted for a particular request.
pub struct Plan {
    info: Info,
    model: Vec<u8>,
    sample_ids: Vec<String>,
}

fn check_matrix(
    shape: [usize; 2],
    rows: usize,
    columns: usize,
    mut values: impl ExactSizeIterator<Item = f32>,
) -> Result<()> {
    if shape != [rows, columns] || rows.checked_mul(columns) != Some(values.len()) {
        return Err(invalid_request(format!(
            "expected matrix shape [{rows}, {columns}]"
        )));
    }
    if !values.all(f32::is_finite) {
        return Err(invalid_request("matrix values must be finite float32"));
    }
    Ok(())
}

/// Admit dense row-major input and capture the model for one host call.
pub fn prepare(
    archive: &[u8],
    request: Request,
    values: impl ExactSizeIterator<Item = f32>,
) -> Result<Plan> {
    let container = open_n4a_bytes(archive, N4aMemoryBudget::host_allocator())?;
    let (info, graph) = admit(&container)?;
    if request.feature_names != info.axes.feature_names {
        return Err(invalid_request(
            "invalid_feature_order: feature order differs from the model",
        ));
    }
    if request.input_representation != info.axes.input_representation {
        return Err(invalid_request(
            "input_representation_mismatch: input representation differs from the model",
        ));
    }
    labels(&request.sample_ids, request.shape[0], "sample").map_err(invalid_request)?;
    check_matrix(
        request.shape,
        request.sample_ids.len(),
        info.graph.feature_count,
        values,
    )?;
    Ok(Plan {
        info,
        model: try_copy(&graph)?,
        sample_ids: request.sample_ids,
    })
}

/// Labels and identities for a host-reported runtime output. This does not
/// attest the runtime, authenticate the publisher or prove execution.
#[derive(Serialize)]
pub struct Receipt<'a> {
    pub shape: [usize; 2],
    pub output_representation: &'a str,
    pub sample_ids: &'a [String],
    pub target_names: &'a [String],
    pub container_sha256: &'a str,
    pub graph_sha256: &'a str,
    pub model_fingerprint: &'a str,
}

impl Plan {
    pub fn info(&self) -> &Info {
        &self.info
    }

    pub fn model(&self) -> &[u8] {
        &self.model
    }

    /// Check the full output before attaching caller and target identities.
    pub fn seal(
        &self,
        name: &str,
        shape: [usize; 2],
        values: impl ExactSizeIterator<Item = f32>,
    ) -> Result<Receipt<'_>> {
        if name != self.info.graph.output_name {
            return Err(invalid_request(
                "runtime output name differs from the graph",
            ));
        }
        check_matrix(
            shape,
            self.sample_ids.len(),
            self.info.graph.target_count,
            values,
        )?;
        Ok(Receipt {
            shape,
            output_representation: &self.info.axes.output_representation,
            sample_ids: &self.sample_ids,
            target_names: &self.info.axes.target_names,
            container_sha256: &self.info.container_sha256,
            graph_sha256: &self.info.graph_sha256,
            model_fingerprint: &self.info.model_fingerprint,
        })
    }
}
