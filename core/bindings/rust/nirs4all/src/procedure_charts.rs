//! Model-free Methods procedures on raw input: DAG-ML procedure-only charts in
//! native Rust, for the `methods-dynamic` and `methods-linked` runtimes.
//!
//! Every binding calls it with the command `procedure-charts-run` (DAG-ML `docs/contracts/initial-full-refit-v1.md`,
//! "Model-free procedures on raw input"). A recipe whose steps are all DAG-ML
//! `chart` steps declaring terminal Methods procedures on their raw Data input
//! `x` fits nothing. DAG-ML compiles, admits and schedules it, builds the
//! fit-free package and the results-only procedure record, and validates both.
//! The chart host here joins each task view to the caller's raw rows by sample
//! ID and runs every requested procedure once through the public n4m typed
//! procedure call ([`n4m::roles::run_procedure`]); Methods computes every
//! number and returns its entries in native order and kind. This module wires
//! those owners together, keeps the owners' exact record and package texts, and
//! stores the results-only record with its recipe in a Core `.n4a` under the
//! content types DAG-ML declares
//! ([`dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES`]). It parses no result
//! number, computes no scientific digest and has no other procedure route.
//!
//! Every run binds its effective input: the digest
//! ([`EFFECTIVE_INPUT_PROFILE`]) of the dimensions, the training sample IDs in
//! declared order and the IEEE-754 bytes of their rows, plus every role operand
//! (targets, row-paired int64 values, reference populations) exactly as the
//! chart sent it to Methods. The archive stores it, and a cold reproduction
//! refuses other rows before it runs, so an exact output reproduction is never
//! taken for an exact input reproduction.
//!
//! A chart procedure may also bind Methods input roles
//! ([`run_procedure_charts_with_roles`]): the target `y` of its own rows and
//! the row-paired signed int64 `labels`, `groups` and `fold_ids` operands, each from a
//! `sample_metadata` port whose rows DAG-ML requires to equal the procedure
//! rows in order. The host joins the caller's targets and int64 values by
//! sample ID and passes them to the same typed call; DAG-ML binds the role
//! inputs' declared identities in the record and refuses PREDICT replay of the
//! row-paired values. Those identities come from the caller's role envelopes,
//! which Core does not recompute from the values; the run's effective input
//! ([`ProcedureChartRun::effective_input`]) digests the values themselves, so
//! two runs are the same input only when their effective inputs are equal.
//!
//! The controller signs the Methods runtime this process executes (see
//! [`crate::methods_runtime_attestation`]):
//! `n4m-abi-<abi>+methods-<version>+rev.<git revision>+lib-sha256.<file digest>`,
//! the Python and R host form. A `methods-dynamic` build first gives its library
//! to [`crate::methods::MethodsRuntime`]; a `methods-linked` build reports the
//! image the system loader mapped.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex};

use dag_ml_core as dag;
use n4m::roles;
#[cfg(not(target_arch = "wasm32"))]
use n4m::roles::{MethodKind, ResultEntryKind};
use n4m::{Context, MatrixRef};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::n4a::{
    open_n4a_bytes, write_n4a_bytes, ArtifactKind, ContentType, N4aArtifact, N4aLink, N4aManifest,
    N4aMember, N4aMemberInput, N4aStorage, N4aWriteRequest, OwnerIdentity,
};
use crate::n4a_physical::N4aMemoryBudget;

#[path = "numerical_procedure.rs"]
pub mod numerical_procedure;
pub use numerical_procedure::{run_numerical_procedure, NumericalProcedure};

#[cfg(target_arch = "wasm32")]
pub(crate) fn procedure_outputs(result: &roles::MethodResult) -> Result<Vec<dag::ProcedureOutput>> {
    crate::bridge::procedure_outputs(result).map_err(owner)
}
#[cfg(target_arch = "wasm32")]
pub(crate) fn procedure_chart_runtime() -> Result<ProcedureChartRuntime> {
    crate::bridge::procedure_chart_runtime().map_err(owner)
}
/// Default identity of the Rust chart controller. A recipe names the controller
/// in its chart steps' `metadata.controller_id`; the host takes that name.
pub const METHODS_PROCEDURE_CHART_CONTROLLER_ID: &str = "controller:methods.rust.diagnostic-chart";
const PROCEDURE_REPRESENTATION: &str = dag::TERMINAL_PROCEDURE_REPRESENTATION;
const RAW_PROFILE: &str = "sha256.raw.v1";
const INPUT_PORT: &str = "x";

/// Digest profile of a chart's effective input. The preimage is the ASCII
/// profile and a NUL byte, the little-endian `u64` row and column counts, each
/// sample ID in row order as a little-endian `u64` byte length and its UTF-8
/// bytes, then every binary64 bit pattern (NaN payloads and signed zeros kept)
/// row-major in little-endian order. When present, the feature axis follows as
/// one little-endian binary64 coordinate per column. Then, for each terminal
/// procedure of the call in task order and each of its routed role operands in
/// role-name order, the operand: the role name as a little-endian `u64` byte
/// length and its UTF-8 bytes, a one-byte kind (`f` for a binary64 matrix,
/// `i` for an int64 vector), the little-endian `u64` row and column counts, the
/// row sample IDs (length-prefixed as above) and the values row-major in
/// little-endian order. Recorded draws precede each procedure’s other roles as the NUL-terminated tag `draws`, the record
/// count and each record's length (little-endian u64) and binary64 values.
/// An X-only call has no role section. The SHA-256 is
/// lowercase.
pub const EFFECTIVE_INPUT_PROFILE: &str = "n4a.procedure-chart.effective-input.v1";
const EFFECTIVE_INPUT_SCHEMA: &str = "nirs4all.procedure-chart.effective-input";
const EFFECTIVE_INPUT_OWNER: &str = "nirs4all-core";
const EFFECTIVE_INPUT_ARTIFACT: &str = "effective_input";

/// Refusal of a procedure-chart operation. `Input` is a caller contract
/// violation detected before any owner ran; `Owner` carries the refusal of
/// DAG-ML, Methods or the Core container in the owner's own words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProcedureChartError {
    Input(String),
    Owner(String),
}

impl fmt::Display for ProcedureChartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(message) | Self::Owner(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ProcedureChartError {}

type Result<T> = std::result::Result<T, ProcedureChartError>;

fn input<T>(message: impl Into<String>) -> Result<T> {
    Err(ProcedureChartError::Input(message.into()))
}

fn owner(error: impl fmt::Display) -> ProcedureChartError {
    ProcedureChartError::Owner(error.to_string())
}

fn host(message: impl Into<String>) -> dag::DagMlError {
    dag::DagMlError::RuntimeValidation(message.into())
}

/// Dense raw rows by sample ID: row-major binary64 `x` of
/// `sample_ids.len() x cols` values. Any binary64 (non-finite included)
/// reaches Methods unchanged.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcedureChartSource {
    #[serde(default)]
    pub sample_ids: Vec<String>,
    pub x: Vec<f64>,
    pub cols: usize,
    /// Optional finite feature coordinates, in the column order of `x`.
    pub axis: Option<Vec<f64>>,
}

impl ProcedureChartSource {
    fn validate(&self) -> Result<()> {
        let unique = self.sample_ids.iter().collect::<BTreeSet<_>>();
        if self.sample_ids.is_empty()
            || unique.len() != self.sample_ids.len()
            || self.sample_ids.iter().any(String::is_empty)
        {
            return input("source.sample_ids must be unique nonempty sample IDs");
        }
        if self.cols == 0 || Some(self.x.len()) != self.sample_ids.len().checked_mul(self.cols) {
            return input(
                "source.x must be a row-major binary64 matrix of sample_ids.len() x cols values",
            );
        }
        if self.axis.as_ref().is_some_and(|axis| {
            axis.len() != self.cols || axis.iter().any(|coordinate| !coordinate.is_finite())
        }) {
            return input("source.axis needs one finite binary64 coordinate per column");
        }
        Ok(())
    }

    /// The [`EFFECTIVE_INPUT_PROFILE`] digest of the rows of `sample_ids`, in
    /// that order, joined to this source by sample ID.
    pub fn effective_input_fingerprint(&self, sample_ids: &[String]) -> Result<String> {
        self.validate()?;
        let rows = self
            .sample_ids
            .iter()
            .enumerate()
            .map(|(row, id)| (id.as_str(), row))
            .collect::<HashMap<_, _>>();
        let mut x = Vec::with_capacity(sample_ids.len().saturating_mul(self.cols));
        for id in sample_ids {
            let row = *rows.get(id.as_str()).ok_or_else(|| {
                ProcedureChartError::Input(format!("The source has no row for sample ID `{id}`."))
            })?;
            x.extend_from_slice(&self.x[row * self.cols..(row + 1) * self.cols]);
        }
        Ok(effective_input_digest(
            sample_ids,
            &x,
            self.cols,
            self.axis.as_deref(),
            &[],
        ))
    }
}

/// The input roles this host routes: the target and the row-paired operands.
const PAIRED_ROLES: [&str; 3] = ["labels", "groups", "fold_ids"];

fn unique_ids(ids: &[String], what: &str) -> Result<HashMap<String, usize>> {
    let rows = ids
        .iter()
        .enumerate()
        .map(|(row, id)| (id.clone(), row))
        .collect::<HashMap<_, _>>();
    if ids.is_empty() || rows.len() != ids.len() || ids.iter().any(String::is_empty) {
        return input(format!(
            "{what}.sample_ids must be unique nonempty sample IDs"
        ));
    }
    Ok(rows)
}

/// Supervised targets by sample ID: row-major binary64 `y` of
/// `sample_ids.len() x cols` values, the Methods `Y` of a procedure that binds
/// the `y` role.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcedureChartTargets {
    pub sample_ids: Vec<String>,
    pub y: Vec<f64>,
    pub cols: usize,
}

/// One host-owned row-paired source: one exact signed int64 value per sample
/// ID, the Methods `labels` or `groups` operand of the procedure rows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcedureChartPairedSource {
    pub sample_ids: Vec<String>,
    pub values: Vec<i64>,
}

/// The role inputs of a chart run: DAG-ML's role-input envelopes by
/// requirement key (`<node>.<port>`, JSON object of `{envelope, sample_ids}`),
/// the targets of the procedure rows and the row-paired sources by chart
/// input port.
#[derive(Clone, Copy, Debug)]
pub struct ProcedureChartRoleInputs<'a> {
    pub procedure_references_json: &'a str,
    pub targets: Option<&'a ProcedureChartTargets>,
    pub paired: &'a BTreeMap<String, ProcedureChartPairedSource>,
}

/// Binary64 target domains by chart input port and the Methods operators
/// whose domain operand uses independent rows.
#[derive(Clone, Copy, Debug)]
pub struct ProcedureChartReferenceInputs<'a> {
    pub sources: &'a BTreeMap<String, ProcedureChartSource>,
    pub operators: &'a BTreeSet<String>,
}

/// Routed role sources joined by sample ID.
#[derive(Default)]
struct RoleSources {
    targets: Option<(HashMap<String, usize>, ProcedureChartTargets)>,
    paired: BTreeMap<String, (HashMap<String, usize>, Vec<i64>)>,
    references: BTreeMap<String, (HashMap<String, usize>, ProcedureChartSource)>,
    reference_operators: BTreeSet<String>,
}

impl RoleSources {
    fn new(
        roles: &ProcedureChartRoleInputs<'_>,
        reference_inputs: Option<ProcedureChartReferenceInputs<'_>>,
        source_width: usize,
    ) -> Result<Self> {
        let targets = match roles.targets {
            Some(targets) => {
                let rows = unique_ids(&targets.sample_ids, "targets")?;
                if targets.cols == 0
                    || Some(targets.y.len()) != targets.sample_ids.len().checked_mul(targets.cols)
                {
                    return input(
                        "targets.y must be a row-major binary64 matrix of sample_ids.len() x cols values",
                    );
                }
                Some((rows, targets.clone()))
            }
            None => None,
        };
        let mut paired = BTreeMap::new();
        for (port, source) in roles.paired {
            let rows = unique_ids(&source.sample_ids, &format!("paired.{port}"))?;
            if port == INPUT_PORT || source.values.len() != source.sample_ids.len() {
                return input(format!(
                    "paired.{port} must be a role port with one int64 value per sample ID"
                ));
            }
            paired.insert(port.clone(), (rows, source.values.clone()));
        }
        let mut sources = Self {
            targets,
            paired,
            ..Self::default()
        };
        if let Some(references) = reference_inputs {
            for (port, source) in references.sources {
                source.validate()?;
                if port == INPUT_PORT
                    || sources.paired.contains_key(port)
                    || source.cols != source_width
                {
                    return input(format!("Reference source `{port}` must use a separate port at the procedure feature width"));
                }
                let rows = unique_ids(&source.sample_ids, &format!("references.{port}"))?;
                sources
                    .references
                    .insert(port.clone(), (rows, source.clone()));
            }
            for operator in references.operators {
                crate::methods_contracts::n4m_terminal_procedure_method_id(operator)
                    .map_err(owner)?;
            }
            sources.reference_operators = references.operators.clone();
        }
        Ok(sources)
    }
}

fn effective_input_digest<S: AsRef<str>>(
    sample_ids: &[S],
    x: &[f64],
    cols: usize,
    axis: Option<&[f64]>,
    role_section: &[u8],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(EFFECTIVE_INPUT_PROFILE.as_bytes());
    hasher.update([0]);
    hasher.update((sample_ids.len() as u64).to_le_bytes());
    hasher.update((cols as u64).to_le_bytes());
    hash_ids(&mut hasher, sample_ids);
    for value in x.iter().chain(axis.into_iter().flatten()) {
        hasher.update(value.to_bits().to_le_bytes());
    }
    hasher.update(role_section);
    format!("{:x}", hasher.finalize())
}

fn hash_ids<S: AsRef<str>>(hasher: &mut impl Digest, sample_ids: &[S]) {
    for id in sample_ids {
        let id = id.as_ref().as_bytes();
        hasher.update((id.len() as u64).to_le_bytes());
        hasher.update(id);
    }
}

/// One routed role operand: role name, value kind, row IDs, columns and
/// little-endian values.
type RoutedOperand<'a> = (&'a str, u8, &'a [dag::SampleId], usize, Vec<u8>);

/// Appends the [`EFFECTIVE_INPUT_PROFILE`] preimage of the routed role
/// operands of one procedure, in role-name order. The axis role reads the
/// source axis, which the digest already covers.
fn role_section(
    section: &mut Vec<u8>,
    operands: &MethodRoles<'_>,
    rows: &[dag::SampleId],
    role_rows: &BTreeMap<String, Vec<dag::SampleId>>,
) {
    if let Some(records) = &operands.draws {
        section.extend_from_slice(b"draws\0");
        section.extend_from_slice(&(records.len() as u64).to_le_bytes());
        for record in records {
            section.extend_from_slice(&(record.len() as u64).to_le_bytes());
            for number in record {
                section.extend_from_slice(&number.to_le_bytes());
            }
        }
    }
    let mut operand = |role: &str, kind: u8, ids: &[dag::SampleId], cols: usize, bytes: Vec<u8>| {
        section.extend_from_slice(&(role.len() as u64).to_le_bytes());
        section.extend_from_slice(role.as_bytes());
        section.push(kind);
        section.extend_from_slice(&(ids.len() as u64).to_le_bytes());
        section.extend_from_slice(&(cols as u64).to_le_bytes());
        for id in ids {
            section.extend_from_slice(&(id.as_str().len() as u64).to_le_bytes());
            section.extend_from_slice(id.as_str().as_bytes());
        }
        section.extend_from_slice(&bytes);
    };
    let f64s = |values: &[f64]| {
        values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect()
    };
    let i64s = |values: &[i64]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut routed: Vec<RoutedOperand<'_>> = Vec::new();
    if let Some((y, cols)) = &operands.y {
        routed.push(("y", b'f', rows, *cols, f64s(y)));
    }
    if let Some((values, reference_rows)) = &operands.target_domain {
        let (role, ids) = role_rows
            .iter()
            .find(|(role, _)| {
                role.as_str() == "target_domain" || role.as_str() == "paired_target_domain"
            })
            .map(|(role, ids)| (role.as_str(), ids.as_slice()))
            .unwrap_or(("target_domain", &[]));
        let cols = values.len().checked_div(*reference_rows).unwrap_or(0);
        routed.push((role, b'f', ids, cols, f64s(values)));
    }
    for (role, values) in [
        ("fold_ids", &operands.fold_ids),
        ("groups", &operands.groups),
        ("labels", &operands.labels),
    ] {
        if let Some(values) = values {
            routed.push((role, b'i', rows, 1, i64s(values)));
        }
    }
    routed.sort_by(|a, b| a.0.cmp(b.0));
    for (role, kind, ids, cols, bytes) in routed {
        operand(role, kind, ids, cols, bytes);
    }
}

/// The executing Methods runtime, as the chart controller signs it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProcedureChartRuntime {
    pub linkage: String,
    pub library_path: String,
    pub source_library_path: String,
    pub library_sha256: String,
    pub abi: String,
    pub version: String,
    pub revision: String,
    pub controller_version: String,
}

/// The Methods runtime this process executes, in the signed chart form.
#[cfg(not(target_arch = "wasm32"))]
pub fn procedure_chart_runtime() -> Result<ProcedureChartRuntime> {
    let attested = crate::methods_runtime_attestation().map_err(owner)?;
    let identity = attested.runtime;
    let (major, minor, patch) = identity.abi_version;
    let abi = format!("{major}.{minor}.{patch}");
    let controller_version = format!(
        "n4m-abi-{abi}+methods-{}+rev.{}+lib-sha256.{}",
        identity.version, identity.git_revision, identity.library_sha256
    );
    Ok(ProcedureChartRuntime {
        linkage: identity.linkage.to_string(),
        library_path: identity.library_path.display().to_string(),
        source_library_path: attested.source_library_path.display().to_string(),
        library_sha256: identity.library_sha256,
        abi,
        version: identity.version,
        revision: identity.git_revision,
        controller_version,
    })
}

/// DAG-ML's admission of the X-only generic procedures of the executing
/// Methods manifest (`n4m:<method_id>` references).
pub fn admitted_procedures() -> Result<Vec<String>> {
    let manifest = roles::manifest_json().map_err(owner)?;
    crate::methods_contracts::n4m_terminal_procedure_refs(&manifest).map_err(owner)
}

/// Run one admitted Methods generic procedure directly (no DAG-ML) on row-major
/// rows and return its typed entries in native order and kind. Only `X` is
/// sent; parameters reach Methods typed by its manifest.
pub fn run_n4m_procedure(
    admitted: &[String],
    operator: &str,
    params: &BTreeMap<String, Value>,
    x: &[f64],
    rows: usize,
    cols: usize,
) -> Result<Vec<dag::ProcedureOutput>> {
    if !admitted.iter().any(|reference| reference == operator) {
        return input(format!(
            "`{operator}` is not an admitted X-only Methods generic procedure"
        ));
    }
    run_typed_procedure(operator, params, x, rows, cols, &MethodRoles::default())
}

/// Role operands of one typed procedure call: the targets (`rows x cols`
/// row-major) and the exact int64 row-paired operands, each of the procedure
/// rows in order.
#[derive(Default)]
pub(crate) struct MethodRoles<'a> {
    draws: Option<Vec<Vec<f64>>>,
    axis: Option<&'a [f64]>,
    pub(crate) y: Option<(Vec<f64>, usize)>,
    target_domain: Option<(Vec<f64>, usize)>,
    labels: Option<Vec<i64>>,
    pub(crate) groups: Option<Vec<i64>>,
    fold_ids: Option<Vec<i64>>,
}

pub(crate) fn run_typed_procedure(
    operator: &str,
    params: &BTreeMap<String, Value>,
    x: &[f64],
    rows: usize,
    cols: usize,
    operands: &MethodRoles<'_>,
) -> Result<Vec<dag::ProcedureOutput>> {
    let method_id =
        crate::methods_contracts::n4m_terminal_procedure_method_id(operator).map_err(owner)?;
    let ctx = crate::n4m_roles::context().map_err(owner)?;
    #[cfg(not(target_arch = "wasm32"))]
    let params = {
        let info = roles::method_info(method_id).map_err(owner)?;
        if info.kind != MethodKind::Procedure {
            return input(format!("`{method_id}` is not a Methods procedure"));
        }
        if operands.draws.is_some()
            && info.input(roles::FitInput::Draws) == roles::InputRequirement::None
        {
            return input("procedure does not accept recorded draws");
        }
        let values = params
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect::<serde_json::Map<_, _>>();
        crate::n4m_roles::n4m_params(&ctx, &info, &values).map_err(owner)?
    };
    #[cfg(target_arch = "wasm32")]
    let params =
        roles::procedure_params(method_id, params, operands.draws.is_some()).map_err(owner)?;
    let matrix = MatrixRef::row_major(x, rows, cols).map_err(owner)?;
    let draws = operands
        .draws
        .as_ref()
        .map(|records| records.iter().map(Vec::as_slice).collect::<Vec<_>>());
    let inputs = crate::methods::NativeInputs {
        draws: draws.as_deref(),
        axis: operands.axis,
        y: operands
            .y
            .as_ref()
            .map(|(y, w)| MatrixRef::row_major(y, rows, *w))
            .transpose()
            .map_err(owner)?,
        target: operands
            .target_domain
            .as_ref()
            .map(|(v, n)| MatrixRef::row_major(v, *n, cols))
            .transpose()
            .map_err(owner)?,
        labels: operands.labels.as_deref(),
        groups: operands.groups.as_deref(),
        folds: operands.fold_ids.as_deref(),
        ..Default::default()
    }
    .bind(matrix);
    let result = roles::run_procedure(&ctx, method_id, Some(&params), &inputs).map_err(owner)?;
    procedure_outputs(&result)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn procedure_outputs(result: &roles::MethodResult) -> Result<Vec<dag::ProcedureOutput>> {
    result
        .entries()
        .map_err(owner)?
        .into_iter()
        .map(|entry| {
            let name = entry.name;
            Ok(match entry.kind {
                ResultEntryKind::DoubleMatrix => {
                    let matrix = result.double_matrix(&name).map_err(owner)?;
                    let values = if matrix.cols == 0 {
                        vec![Vec::new(); matrix.rows]
                    } else {
                        matrix
                            .data
                            .chunks(matrix.cols)
                            .map(|row| row.iter().copied().map(dag::ProcedureF64).collect())
                            .collect()
                    };
                    dag::ProcedureOutput::DoubleMatrix {
                        name,
                        rows: matrix.rows as u64,
                        cols: matrix.cols as u64,
                        values,
                    }
                }
                ResultEntryKind::Scalar => dag::ProcedureOutput::Scalar {
                    value: dag::ProcedureF64(result.scalar(&name).map_err(owner)?),
                    name,
                },
                ResultEntryKind::IntVector => dag::ProcedureOutput::IntVector {
                    values: result.int_vector(&name).map_err(owner)?,
                    name,
                },
                ResultEntryKind::Int64Vector => dag::ProcedureOutput::Int64Vector {
                    values: result
                        .int64_vector(&name)
                        .map_err(owner)?
                        .into_iter()
                        .map(dag::ProcedureI64)
                        .collect(),
                    name,
                },
                ResultEntryKind::StringVector => dag::ProcedureOutput::StringVector {
                    values: result.string_vector(&name).map_err(owner)?,
                    name,
                },
            })
        })
        .collect()
}

/// One controller invocation: phase, node, ordered rows, the
/// [`EFFECTIVE_INPUT_PROFILE`] digest of the rows and role operands sent to
/// Methods, and the procedures.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProcedureChartCall {
    pub phase: String,
    pub node_id: String,
    pub sample_ids: Vec<String>,
    pub input_fingerprint: String,
    pub procedures: Vec<String>,
}

/// The chart host: one raw source, the signed runtime and the admitted
/// procedures. NodeTask in, NodeResult out, REFIT and PREDICT of a chart node.
struct ChartController {
    id: dag::ControllerId,
    runtime: ProcedureChartRuntime,
    admitted: Vec<String>,
    source_id: String,
    rows: HashMap<String, usize>,
    source: ProcedureChartSource,
    calls: Arc<Mutex<Vec<ProcedureChartCall>>>,
    next_handle: Mutex<u64>,
    /// Role admission (operator -> role -> usage) and the chart input ports,
    /// set only for a recipe that binds roles; an X-only chart keeps its
    /// manifest unchanged.
    admitted_roles: BTreeMap<String, BTreeMap<String, dag::ProcedureRoleUsage>>,
    input_ports: Option<Vec<dag::PortSpec>>,
    roles: RoleSources,
}

impl ChartController {
    fn new(
        controller_id: &str,
        source_id: &str,
        source: &ProcedureChartSource,
        signed_version: Option<&str>,
    ) -> Result<Self> {
        source.validate()?;
        let id = dag::ControllerId::new(controller_id).map_err(owner)?;
        let runtime = procedure_chart_runtime()?;
        if let Some(signed) = signed_version {
            if signed != runtime.controller_version {
                return Err(ProcedureChartError::Owner(format!(
                    "Loaded Methods runtime differs from the signed controller version: {} != {signed}",
                    runtime.controller_version
                )));
            }
        }
        let rows = source
            .sample_ids
            .iter()
            .enumerate()
            .map(|(row, id)| (id.clone(), row))
            .collect();
        let admitted_roles = if source.axis.is_some() {
            let manifest = roles::manifest_json().map_err(owner)?;
            crate::methods_contracts::n4m_terminal_procedure_role_refs(&manifest)
                .map_err(owner)?
                .into_iter()
                .filter(|(_, usage)| {
                    usage.len() == 1 && usage.contains_key(dag::PROCEDURE_AXIS_ROLE)
                })
                .collect()
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            id,
            runtime,
            admitted: admitted_procedures()?,
            source_id: source_id.to_owned(),
            rows,
            source: source.clone(),
            calls: Arc::new(Mutex::new(Vec::new())),
            next_handle: Mutex::new(1),
            admitted_roles,
            input_ports: None,
            roles: RoleSources::default(),
        })
    }

    /// Route the target and row-paired roles: the chart input ports come from
    /// the compiled recipe; the admitted roles are DAG-ML's role derivation of
    /// the executing Methods manifest, limited to the roles this host routes.
    fn with_roles(
        mut self,
        input_ports: Vec<dag::PortSpec>,
        roles: RoleSources,
        paired_domains: &BTreeSet<String>,
    ) -> Result<Self> {
        let manifest = roles::manifest_json().map_err(owner)?;
        self.admitted_roles = crate::methods_contracts::n4m_terminal_procedure_role_refs(&manifest)
            .map_err(owner)?
            .into_iter()
            .map(|(operator, mut usage)| {
                if paired_domains.contains(&operator) {
                    if let Some(level) = usage.remove("target_domain") {
                        usage.insert("paired_target_domain".into(), level);
                    }
                }
                (operator, usage)
            })
            .filter(|(operator, usage)| {
                usage.iter().all(|(role, level)| {
                    *level == dag::ProcedureRoleUsage::Optional
                        || role == "y"
                        || role == dag::PROCEDURE_AXIS_ROLE && self.source.axis.is_some()
                        || PAIRED_ROLES.contains(&role.as_str())
                        || role == "paired_target_domain" && !roles.references.is_empty()
                        || role == "target_domain"
                            && !roles.references.is_empty()
                            && roles.reference_operators.contains(operator)
                })
            })
            .collect();
        self.input_ports = Some(input_ports);
        self.roles = roles;
        Ok(self)
    }

    /// The signed chart manifest: the X-only procedures DAG-ML admits from the
    /// executing Methods manifest.
    fn manifest(&self) -> Result<dag::ControllerManifest> {
        let manifest: dag::ControllerManifest = serde_json::from_value(json!({
            "controller_id": self.id, "controller_version": self.runtime.controller_version,
            "operator_kind": "chart", "priority": 0, "supported_phases": ["REFIT", "PREDICT"],
            "input_ports": [{"cardinality": "one", "description": "", "kind": "data", "name": INPUT_PORT,
                "representation": "tabular_numeric"}],
            "output_ports": [
                {"cardinality": "one", "description": "", "kind": "data", "name": "x_out",
                    "representation": "tabular_numeric"},
                {"name": "procedures", "kind": "metric", "representation": PROCEDURE_REPRESENTATION,
                    "cardinality": "many", "unit_level": null, "alignment_key": null, "target_level": null,
                    "description": ""}],
            "data_requirements": null, "capabilities": ["deterministic"], "fit_scope": "stateless",
            "rng_policy": "ignores_seed", "artifact_policy": "host_only",
            "terminal_procedures": self.admitted,
        }))
        .map_err(owner)?;
        let mut manifest = manifest;
        if let Some(ports) = &self.input_ports {
            manifest.input_ports = ports.clone();
        }
        manifest.terminal_procedure_roles = self.admitted_roles.clone();
        manifest.validate().map_err(owner)?;
        Ok(manifest)
    }

    /// The shared invocation log, read after DAG-ML releases the controller.
    fn call_log(&self) -> Arc<Mutex<Vec<ProcedureChartCall>>> {
        Arc::clone(&self.calls)
    }

    fn check_task(&self, task: &dag::NodeTask) -> dag::Result<Vec<dag::SampleId>> {
        let node = &task.node_plan;
        if node.kind != dag::NodeKind::Chart || node.controller_id != self.id {
            return Err(host("Foreign procedure chart node"));
        }
        if node.controller_version != self.runtime.controller_version {
            return Err(host(format!(
                "Loaded Methods runtime differs from the signed controller version: {} != {}",
                self.runtime.controller_version, node.controller_version
            )));
        }
        if !matches!(task.phase, dag::Phase::Refit | dag::Phase::Predict) {
            return Err(host("A procedure chart runs in REFIT and PREDICT only"));
        }
        let raw_only = task
            .input_handles
            .values()
            .all(|handle| handle.kind == dag::HandleKind::DataView)
            && task.artifact_inputs.is_empty()
            && task.prediction_inputs.is_empty()
            && task.terminal_data_outputs.is_empty()
            && task.data_view_receipts.is_empty()
            && task.required_loss_attestations.is_empty()
            && task.residual_targets.is_none();
        if !raw_only {
            return Err(host("A procedure chart reads its raw input only"));
        }
        // One view for `x` and one per requested role port, nothing else.
        let mut views = BTreeSet::from([format!("data:{INPUT_PORT}")]);
        for request in &task.terminal_procedures {
            for port in request.role_inputs.values() {
                if port != INPUT_PORT {
                    views.insert(format!("data:{port}"));
                }
            }
        }
        if task.data_views.keys().cloned().collect::<BTreeSet<_>>() != views {
            return Err(host(
                "One raw input view and one view per requested role port required",
            ));
        }
        let view = &task.data_views[&format!("data:{INPUT_PORT}")];
        if view.source_ids.as_deref() != Some(std::slice::from_ref(&self.source_id))
            || view
                .columns
                .as_ref()
                .is_some_and(|columns| !columns.is_empty())
        {
            return Err(host("Raw source view mismatch"));
        }
        let ids = view.sample_ids.clone().unwrap_or_default();
        if ids.is_empty() || ids.iter().collect::<BTreeSet<_>>().len() != ids.len() {
            return Err(host("Raw input view needs unique nonempty sample IDs"));
        }
        for request in &task.terminal_procedures {
            if request.input_port != INPUT_PORT {
                return Err(host("Undeclared procedure, port or input"));
            }
            if request.role_inputs.is_empty() {
                if !self.admitted.contains(&request.operator) {
                    return Err(host("Undeclared procedure, port or input"));
                }
                continue;
            }
            let Some(admitted) = self.admitted_roles.get(&request.operator) else {
                return Err(host("Procedure not admitted with input roles"));
            };
            if let Some(role) = request
                .role_inputs
                .keys()
                .find(|role| !admitted.contains_key(*role))
            {
                return Err(host(format!("Procedure role {role} is not admitted")));
            }
        }
        Ok(ids)
    }

    /// The role operands of one request, joined by sample ID in the order of
    /// the procedure rows, and the rows each role used.
    fn role_operands(
        &self,
        task: &dag::NodeTask,
        request: &dag::TerminalProcedureRequest,
        ids: &[dag::SampleId],
    ) -> dag::Result<(MethodRoles<'_>, BTreeMap<String, Vec<dag::SampleId>>)> {
        let mut operands = MethodRoles::default();
        let mut used = BTreeMap::new();
        for (role, port) in &request.role_inputs {
            if role == dag::PROCEDURE_AXIS_ROLE {
                let axis = self.source.axis.as_deref().filter(|_| port == INPUT_PORT);
                operands.axis = Some(axis.ok_or_else(|| {
                    host("The axis role reads the feature coordinates of input x")
                })?);
                continue;
            } else if role == "y" {
                // The targets of exactly the procedure rows, in their order.
                let Some((rows, targets)) =
                    self.roles.targets.as_ref().filter(|_| port == INPUT_PORT)
                else {
                    return Err(host("The target role reads the targets of input x"));
                };
                let mut y = Vec::with_capacity(ids.len() * targets.cols);
                for id in ids {
                    let row = *rows
                        .get(id.as_str())
                        .ok_or_else(|| host("No target for a procedure row"))?;
                    y.extend_from_slice(&targets.y[row * targets.cols..(row + 1) * targets.cols]);
                }
                operands.y = Some((y, targets.cols));
            } else if role == "target_domain" || role == "paired_target_domain" {
                let Some((rows, source)) = self.roles.references.get(port) else {
                    return Err(host("The reference role port has no host binary64 source"));
                };
                let view = &task.data_views[&format!("data:{port}")];
                if view.source_ids.as_deref() != Some(std::slice::from_ref(port))
                    || view
                        .columns
                        .as_ref()
                        .is_some_and(|columns| !columns.is_empty())
                {
                    return Err(host("Reference role view mismatch"));
                }
                let reference_ids = view.sample_ids.as_deref().unwrap_or_default();
                if role == "paired_target_domain" {
                    if reference_ids != ids {
                        return Err(host(
                            "Paired target-domain rows must equal the procedure rows in order",
                        ));
                    }
                } else {
                    let procedure_ids = ids.iter().collect::<BTreeSet<_>>();
                    if reference_ids.is_empty()
                        || reference_ids.iter().collect::<BTreeSet<_>>().len()
                            != reference_ids.len()
                        || reference_ids.iter().any(|id| procedure_ids.contains(id))
                    {
                        return Err(host(
                            "Reference rows must be unique and separate from the procedure rows",
                        ));
                    }
                }
                let mut values = Vec::with_capacity(reference_ids.len() * source.cols);
                for id in reference_ids {
                    let row = *rows
                        .get(id.as_str())
                        .ok_or_else(|| host("Unknown reference row"))?;
                    values.extend_from_slice(&source.x[row * source.cols..(row + 1) * source.cols]);
                }
                operands.target_domain = Some((values, reference_ids.len()));
                used.insert(role.clone(), reference_ids.to_vec());
                continue;
            } else if PAIRED_ROLES.contains(&role.as_str()) {
                // One exact int64 value per procedure row, joined by sample ID.
                let Some((rows, values)) =
                    self.roles.paired.get(port).filter(|_| port != INPUT_PORT)
                else {
                    return Err(host("The row-paired role port has no host int64 source"));
                };
                let view = &task.data_views[&format!("data:{port}")];
                if view.source_ids.as_deref() != Some(std::slice::from_ref(port))
                    || view
                        .columns
                        .as_ref()
                        .is_some_and(|columns| !columns.is_empty())
                {
                    return Err(host("Row-paired role view mismatch"));
                }
                if view.sample_ids.as_deref() != Some(ids) {
                    return Err(host("Row-paired role rows differ from the procedure rows"));
                }
                let paired = ids
                    .iter()
                    .map(|id| {
                        rows.get(id.as_str())
                            .map(|row| values[*row])
                            .ok_or_else(|| host("No row-paired value for a procedure row"))
                    })
                    .collect::<dag::Result<Vec<_>>>()?;
                match role.as_str() {
                    "labels" => operands.labels = Some(paired),
                    "groups" => operands.groups = Some(paired),
                    "fold_ids" => operands.fold_ids = Some(paired),
                    _ => {
                        return Err(host(format!(
                            "Procedure role {role} is not routed by this host"
                        )))
                    }
                }
            } else {
                return Err(host(format!(
                    "Procedure role {role} is not routed by this host"
                )));
            }
            used.insert(role.clone(), ids.to_vec());
        }
        Ok((operands, used))
    }

    fn lineage_id(parts: &[&str]) -> dag::Result<dag::LineageId> {
        let id = parts.join(":");
        if id.len() <= 128 {
            return dag::LineageId::new(id);
        }
        let digest = Sha256::digest(serde_json::to_vec(parts)?);
        dag::LineageId::new(format!("{}:{digest:x}", parts[0]))
    }
}

impl dag::RuntimeController for ChartController {
    fn controller_id(&self) -> &dag::ControllerId {
        &self.id
    }

    fn invoke(&self, task: &dag::NodeTask) -> dag::Result<dag::NodeResult> {
        let ids = self.check_task(task)?;
        let width = self.source.cols;
        let mut x = Vec::with_capacity(ids.len() * width);
        for id in &ids {
            let row = *self
                .rows
                .get(id.as_str())
                .ok_or_else(|| host("Unknown raw sample ID"))?;
            x.extend_from_slice(&self.source.x[row * width..(row + 1) * width]);
        }
        let mut roles_preimage = Vec::new();
        let procedure_results = task
            .terminal_procedures
            .iter()
            .map(|request| {
                let (mut operands, role_sample_ids) = self.role_operands(task, request, &ids)?;
                let mut params = request.params.clone();
                if let Some(carrier) =
                    params.remove(crate::methods::METHODS_ESTIMATOR_FIT_INPUTS_PARAM)
                {
                    #[derive(Deserialize)]
                    #[serde(deny_unknown_fields)]
                    struct Invocation {
                        draws: crate::methods::RecordedDraws,
                    }
                    let Invocation { draws } = serde_json::from_value(carrier)?;
                    if draws.node_id != task.node_plan.node_id.as_str()
                        || draws.phase != task.phase.as_str()
                        || draws.fold_id.is_some()
                        || draws.candidate != params
                        || draws.records.is_empty()
                        || !draws
                            .sample_ids
                            .iter()
                            .map(String::as_str)
                            .eq(ids.iter().map(dag::SampleId::as_str))
                    {
                        return Err(host(
                            "recorded draws differ from chart node, parameters or ordered scope",
                        ));
                    }
                    operands.draws = Some(draws.records);
                }
                role_section(&mut roles_preimage, &operands, &ids, &role_sample_ids);
                let outputs = if request.role_inputs.is_empty() && operands.draws.is_none() {
                    run_n4m_procedure(
                        &self.admitted,
                        &request.operator,
                        &params,
                        &x,
                        ids.len(),
                        width,
                    )
                } else {
                    run_typed_procedure(&request.operator, &params, &x, ids.len(), width, &operands)
                }
                .map_err(|error| host(error.to_string()))?;
                Ok(dag::TerminalProcedureResult {
                    port_name: request.port_name.clone(),
                    sample_ids: ids.clone(),
                    outputs,
                    role_sample_ids,
                })
            })
            .collect::<dag::Result<Vec<_>>>()?;
        let node = &task.node_plan;
        let handle = {
            let mut next = self
                .next_handle
                .lock()
                .map_err(|_| host("chart controller lock poisoned"))?;
            let handle = *next;
            *next += 1;
            handle
        };
        self.calls
            .lock()
            .map_err(|_| host("chart controller lock poisoned"))?
            .push(ProcedureChartCall {
                phase: serde_json::to_value(task.phase)?
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                node_id: node.node_id.to_string(),
                sample_ids: ids.iter().map(|id| id.as_str().to_owned()).collect(),
                input_fingerprint: effective_input_digest(
                    &ids.iter().map(dag::SampleId::as_str).collect::<Vec<_>>(),
                    &x,
                    width,
                    self.source.axis.as_deref(),
                    &roles_preimage,
                ),
                procedures: task
                    .terminal_procedures
                    .iter()
                    .map(|request| request.operator.clone())
                    .collect(),
            });
        let phase = serde_json::to_value(task.phase)?;
        let variant = task.variant_id.as_ref().map_or("base", |id| id.as_str());
        let record_id = Self::lineage_id(&[
            "lineage:methods-procedure-chart",
            task.run_id.as_str(),
            node.node_id.as_str(),
            phase.as_str().unwrap_or_default(),
            variant,
        ])?;
        Ok(dag::NodeResult {
            schema_version: None,
            node_id: node.node_id.clone(),
            outputs: BTreeMap::from([(
                "x_out".to_owned(),
                dag::HandleRef {
                    handle,
                    kind: dag::HandleKind::Data,
                    owner_controller: self.id.clone(),
                },
            )]),
            predictions: Vec::new(),
            classification_probabilities: Vec::new(),
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations: Vec::new(),
            shape_deltas: Vec::new(),
            artifacts: Vec::new(),
            artifact_handles: BTreeMap::new(),
            consumed_data_views: BTreeMap::new(),
            fit_influence_diagnostics: Vec::new(),
            regression_targets: Vec::new(),
            procedure_results,
            operator_elapsed_ns: None,
            rows_without_prediction: Default::default(),
            lineage: dag::LineageRecord {
                target_domain: None,
                record_id,
                run_id: task.run_id.clone(),
                node_id: node.node_id.clone(),
                phase: task.phase,
                controller_id: self.id.clone(),
                controller_version: self.runtime.controller_version.clone(),
                variant_id: task.variant_id.clone(),
                fold_id: task.fold_id.clone(),
                branch_path: task.branch_path.clone(),
                input_lineage: Vec::new(),
                artifact_refs: Vec::new(),
                params_fingerprint: node.params_fingerprint.clone(),
                data_model_shape_fingerprint: None,
                aggregation_policy_fingerprint: None,
                seed: task.seed,
                unsafe_flags: BTreeSet::new(),
                metrics: BTreeMap::new(),
                loss_attestations: Vec::new(),
                early_stopping_records: Vec::new(),
                fit_observation: None,
            },
        })
    }
}

/// Every step is a chart naming one controller; every data binding of the
/// procedure input `x` reads the one raw source (a binding of another input
/// port is a role port). Returns `(source_id, controller_id)`.
fn chart_recipe(dsl_json: &str) -> Result<(String, String)> {
    let dsl: Value = serde_json::from_str(dsl_json)
        .map_err(|error| ProcedureChartError::Input(format!("dsl is not JSON: {error}")))?;
    let steps = match dsl.get("steps").and_then(Value::as_array) {
        Some(steps) if dsl.get("id").is_some_and(Value::is_string) && !steps.is_empty() => steps,
        _ => return input("dsl must be a DAG-ML pipeline DSL object with steps."),
    };
    if !steps
        .iter()
        .all(|step| step.get("kind") == Some(&json!("chart")))
    {
        return input(
            "A procedure-chart recipe holds chart steps only; models and fitted transforms use the fitted workflows.",
        );
    }
    let sources = dsl
        .get("data_bindings")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|binding| {
            binding
                .get("input_name")
                .and_then(Value::as_str)
                .is_none_or(|name| name == INPUT_PORT)
        })
        .filter_map(|binding| binding.get("source_ids").and_then(Value::as_array))
        .flatten()
        .filter_map(Value::as_str)
        .collect::<BTreeSet<_>>();
    let [source] = sources.into_iter().collect::<Vec<_>>()[..] else {
        return input("The chart data bindings must read exactly one raw source.");
    };
    let controllers = steps
        .iter()
        .map(|step| {
            step.pointer("/metadata/controller_id")
                .and_then(Value::as_str)
        })
        .collect::<BTreeSet<_>>();
    let [Some(controller)] = controllers.into_iter().collect::<Vec<_>>()[..] else {
        return input(
            "Every chart step names the same Methods chart controller in metadata.controller_id.",
        );
    };
    Ok((source.to_owned(), controller.to_owned()))
}

fn registry(manifests: &[dag::ControllerManifest]) -> Result<dag::ControllerRegistry> {
    let mut registry = dag::ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest.clone()).map_err(owner)?;
    }
    Ok(registry)
}

fn runtime_registry(controller: ChartController) -> Result<dag::RuntimeControllerRegistry> {
    let mut controllers = dag::RuntimeControllerRegistry::new();
    controllers.register(Box::new(controller)).map_err(owner)?;
    Ok(controllers)
}

fn envelope(text: &str, label: &str) -> Result<dag::ExternalDataPlanEnvelope> {
    let envelope: dag::ExternalDataPlanEnvelope =
        dag::deserialize_external_contract(text, label, dag::DagMlError::CampaignValidation)
            .map_err(owner)?;
    envelope.validate().map_err(owner)?;
    Ok(envelope)
}

fn data_provider_id() -> Result<dag::ControllerId> {
    dag::ControllerId::new("controller:data.provider").map_err(owner)
}

/// A procedure-only chart recipe: the exact DSL and REFIT training envelope
/// texts, the ordered training sample IDs and the package ID.
#[derive(Clone, Copy, Debug)]
pub struct ProcedureChartRecipe<'a> {
    pub dsl_json: &'a str,
    pub training_envelope_json: &'a str,
    pub training_sample_ids: &'a [String],
    pub package_id: &'a str,
}

/// One REFIT run: the exact DAG-ML record and package texts (both validated),
/// the recipe texts, the signed controller manifests, the
/// [`EFFECTIVE_INPUT_PROFILE`] digest of the training rows and role operands
/// every chart sent to Methods, the executing Methods runtime and the
/// controller invocations.
#[derive(Clone, Debug)]
pub struct ProcedureChartRun {
    pub record_json: String,
    pub package_json: String,
    pub record: dag::InitialRefitProcedureRecord,
    pub dsl_json: String,
    pub controller_manifests_json: String,
    pub training_envelope_json: String,
    pub training_sample_ids_json: String,
    pub effective_input: String,
    pub runtime: ProcedureChartRuntime,
    pub calls: Vec<ProcedureChartCall>,
}

/// Run a procedure-only chart recipe once (DAG-ML initial full refit, no
/// splitter) on raw rows.
pub fn run_procedure_charts(
    recipe: ProcedureChartRecipe<'_>,
    source: &ProcedureChartSource,
) -> Result<ProcedureChartRun> {
    run_charts(recipe, source, None, None)
}

/// Run a procedure-only chart recipe whose procedures bind the target `y`
/// and the row-paired `labels`, `groups` and `fold_ids` roles. `roles.procedure_references_json`
/// supplies each row-paired port's DAG-ML role input by requirement key: its
/// attested envelope (the identity of the exact int64 values) and its rows,
/// which must be exactly the training rows in order. The host passes the
/// values joined by sample ID; DAG-ML refuses misaligned rows before dispatch.
pub fn run_procedure_charts_with_roles(
    recipe: ProcedureChartRecipe<'_>,
    source: &ProcedureChartSource,
    roles: ProcedureChartRoleInputs<'_>,
) -> Result<ProcedureChartRun> {
    run_charts(recipe, source, Some(roles), None)
}

/// Run a chart with a declared independent or identity-paired target domain.
pub fn run_procedure_charts_with_references(
    recipe: ProcedureChartRecipe<'_>,
    source: &ProcedureChartSource,
    roles: ProcedureChartRoleInputs<'_>,
    references: ProcedureChartReferenceInputs<'_>,
) -> Result<ProcedureChartRun> {
    run_charts(recipe, source, Some(roles), Some(references))
}

fn run_charts(
    recipe: ProcedureChartRecipe<'_>,
    source: &ProcedureChartSource,
    roles: Option<ProcedureChartRoleInputs<'_>>,
    reference_inputs: Option<ProcedureChartReferenceInputs<'_>>,
) -> Result<ProcedureChartRun> {
    let (source_id, controller_id) = chart_recipe(recipe.dsl_json)?;
    let ids = recipe.training_sample_ids;
    if ids.is_empty() {
        return input("recipe.training_sample_ids must list the sample IDs of the run.");
    }
    if recipe.package_id.is_empty() {
        return input("recipe.package_id is required.");
    }
    let rows_input = source.effective_input_fingerprint(ids)?;
    let spec = dag::parse_pipeline_dsl_json(recipe.dsl_json.as_bytes()).map_err(owner)?;
    let mut controller = ChartController::new(&controller_id, &source_id, source, None)?;
    let mut references = BTreeMap::new();
    if let Some(roles) = &roles {
        let graph = dag::compile_pipeline_dsl(&spec).map_err(owner)?;
        let [node] = &graph.nodes[..] else {
            return input("A procedure-chart recipe with role inputs holds one chart step.");
        };
        let catalog =
            crate::methods::N4mManifest::from_json(&roles::manifest_json().map_err(owner)?)
                .map_err(owner)?;
        let mut paired_domains = BTreeSet::new();
        let mut independent = BTreeSet::new();
        for spec in dag::terminal_procedure::terminal_procedure_specs(node)
            .map_err(owner)?
            .values()
        {
            let paired = spec.role_inputs.contains_key("paired_target_domain");
            if paired || spec.role_inputs.contains_key("target_domain") {
                let id = crate::methods_contracts::n4m_terminal_procedure_method_id(&spec.operator)
                    .map_err(owner)?;
                if let Some(method) = catalog.methods.iter().find(|m| m.method_id == id) {
                    method
                        .check_domain_mode(&spec.params, paired)
                        .map_err(owner)?;
                }
                if paired {
                    paired_domains.insert(spec.operator.clone());
                } else {
                    independent.insert(spec.operator.clone());
                }
            }
        }
        if !paired_domains.is_disjoint(&independent) {
            return input("one chart cannot assign conflicting domain roles to an operator");
        }
        controller = controller.with_roles(
            node.ports.inputs.clone(),
            RoleSources::new(roles, reference_inputs, source.cols)?,
            &paired_domains,
        )?;
        references = dag::deserialize_external_contract::<
            BTreeMap<String, dag::ProcedureReferenceInput>,
            _,
        >(
            roles.procedure_references_json,
            "procedure chart role inputs",
            dag::DagMlError::CampaignValidation,
        )
        .map_err(owner)?;
    }
    let manifests = vec![controller.manifest()?];
    let manifests_json = serde_json::to_string(&manifests).map_err(owner)?;
    let training_envelope = envelope(
        recipe.training_envelope_json,
        "procedure chart training envelope",
    )?;
    let sample_ids = ids
        .iter()
        .map(|id| dag::SampleId::new(id.as_str()))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(owner)?;
    let plan = dag::build_explicit_phase_plan(
        &spec,
        &training_envelope,
        &registry(&manifests)?,
        dag::Phase::Refit,
        Some(&sample_ids),
    )
    .map_err(owner)?;
    let provider = if roles.is_some() {
        dag::ExplicitPhaseDataProvider::with_procedure_role_inputs(
            data_provider_id()?,
            training_envelope.clone(),
            Some(sample_ids.clone()),
            references.clone(),
            &dag::procedure_paired_keys(&plan).map_err(owner)?,
        )
    } else {
        dag::ExplicitPhaseDataProvider::new(
            data_provider_id()?,
            training_envelope.clone(),
            Some(sample_ids.clone()),
        )
    }
    .map_err(owner)?;
    let runtime = controller.runtime.clone();
    let calls = controller.call_log();
    let root_seed = plan.campaign.root_seed.unwrap_or(0);
    let controllers = runtime_registry(controller)?;
    let run_id = dag::RunId::new(format!("run:{}:REFIT:in-process", spec.id)).map_err(owner)?;
    let execution = dag::execute_initial_full_refit_with_procedure_references(
        dag::InitialFullRefitExecutionInput {
            package_id: recipe.package_id.to_owned(),
            run_id,
            plan: &plan,
            training_envelope: &training_envelope,
            training_sample_ids: &sample_ids,
            controllers: &controllers,
            data_provider: &provider,
            root_seed: Some(root_seed),
            resource_limits: None,
            scheduler: dag::InitialRefitScheduler::Sequential,
        },
        &references,
    )
    .map_err(owner)?;
    let record = execution.procedure_record.ok_or_else(|| {
        ProcedureChartError::Owner(
            "DAG-ML returned no procedure record: the recipe binds no procedure".into(),
        )
    })?;
    let record_json = serde_json::to_string(&record).map_err(owner)?;
    let package_json = serde_json::to_string(&execution.package).map_err(owner)?;
    dag::validate_initial_refit_procedure_record_json(&record_json, Some(&package_json), None)
        .map_err(owner)?;
    let calls = logged(&calls)?;
    if calls.is_empty()
        || calls
            .iter()
            .any(|call| call.phase != "REFIT" || call.sample_ids != ids)
    {
        return Err(ProcedureChartError::Owner(
            "A REFIT chart read other rows than the declared training sample IDs in order.".into(),
        ));
    }
    // X-only charts digest the training rows alone. A role recipe holds one
    // chart step, whose call digest also binds every role operand it sent.
    let effective_input = if roles.is_none() {
        if calls
            .iter()
            .any(|call| call.input_fingerprint != rows_input)
        {
            return Err(ProcedureChartError::Owner(
                "A REFIT chart read other rows than the declared training sample IDs in order."
                    .into(),
            ));
        }
        rows_input
    } else {
        match &calls[..] {
            [call] => call.input_fingerprint.clone(),
            _ => {
                return Err(ProcedureChartError::Owner(
                    "A procedure-chart recipe with role inputs runs one chart call.".into(),
                ))
            }
        }
    };
    Ok(ProcedureChartRun {
        record_json,
        package_json,
        record,
        dsl_json: recipe.dsl_json.to_owned(),
        controller_manifests_json: manifests_json,
        training_envelope_json: recipe.training_envelope_json.to_owned(),
        training_sample_ids_json: serde_json::to_string(ids).map_err(owner)?,
        effective_input,
        runtime,
        calls,
    })
}

fn logged(calls: &Mutex<Vec<ProcedureChartCall>>) -> Result<Vec<ProcedureChartCall>> {
    calls
        .lock()
        .map(|calls| calls.clone())
        .map_err(|_| ProcedureChartError::Owner("chart controller lock poisoned".into()))
}

/// The outcome of a self-referenced PREDICT replay.
#[derive(Clone, Debug)]
pub struct ProcedureChartReplay {
    pub outcome: dag::InitialRefitReplayOutcome,
    pub calls: Vec<ProcedureChartCall>,
}

/// Self-referenced PREDICT replay of a fit-free procedure-only package on a new
/// cohort: no hydration, the procedures re-estimate everything from the cohort
/// rows. `cohort_json` is DAG-ML's predict-cohort construction request.
pub fn replay_procedure_charts(
    package_json: &str,
    cohort_json: &str,
    source: &ProcedureChartSource,
    run_id: Option<&str>,
) -> Result<ProcedureChartReplay> {
    let package = dag::InitialFullRefitPackage::from_json(package_json).map_err(owner)?;
    let raw: Value = serde_json::from_str(package_json).map_err(owner)?;
    let manifests = raw
        .pointer("/effective_plan/controller_manifests")
        .and_then(Value::as_object)
        .map(|manifests| manifests.values().collect::<Vec<_>>())
        .unwrap_or_default();
    let outputs = raw
        .get("procedure_outputs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let [manifest] = manifests[..] else {
        return input("Only a procedure-only chart package replays here.");
    };
    if manifest.get("operator_kind") != Some(&json!("chart")) || outputs.is_empty() {
        return input("Only a procedure-only chart package replays here.");
    }
    let sources = raw
        .pointer("/effective_plan/node_plans")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|nodes| nodes.values())
        .filter_map(|node| node.get("data_bindings").and_then(Value::as_array))
        .flatten()
        .filter_map(|binding| binding.get("source_ids").and_then(Value::as_array))
        .flatten()
        .filter_map(Value::as_str)
        .collect::<BTreeSet<_>>();
    let [source_id] = sources.into_iter().collect::<Vec<_>>()[..] else {
        return input("The chart data bindings must read exactly one raw source.");
    };
    let controller_id = manifest
        .get("controller_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let controller = ChartController::new(
        &controller_id,
        source_id,
        source,
        manifest.get("controller_version").and_then(Value::as_str),
    )?;
    let request: dag::PredictCohortConstructionRequest = dag::deserialize_external_contract(
        cohort_json,
        "procedure chart predict cohort",
        dag::DagMlError::CampaignValidation,
    )
    .map_err(owner)?;
    let predict_envelope = package
        .predict_envelope(request.derive().map_err(owner)?)
        .map_err(owner)?;
    let provider =
        dag::ExplicitPhaseDataProvider::new(data_provider_id()?, predict_envelope.clone(), None)
            .map_err(owner)?;
    let output_ids = outputs
        .iter()
        .filter_map(|output| output.get("output_id").and_then(Value::as_str))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let calls = controller.call_log();
    let controllers = runtime_registry(controller)?;
    let store = dag::InMemoryArtifactStore::new();
    let run_id = run_id.map_or_else(
        || format!("run:{}:PREDICT", package.package_id),
        str::to_owned,
    );
    let replay = dag::execute_initial_full_refit_prediction(dag::InitialRefitReplayInput {
        package: &package,
        envelope: &predict_envelope,
        output_ids: &output_ids,
        run_id: dag::RunId::new(run_id).map_err(owner)?,
        controllers: &controllers,
        data_provider: &provider,
        artifact_store: &store,
    })
    .map_err(owner)?;
    Ok(ProcedureChartReplay {
        outcome: replay.outcome,
        calls: logged(&calls)?,
    })
}

/// DAG-ML validation of a stored record alone, against its package, or against
/// the record of a cold re-fit.
pub fn validate_procedure_chart_record(
    record_json: &str,
    package_json: Option<&str>,
    reproduction_json: Option<&str>,
) -> Result<()> {
    dag::validate_initial_refit_procedure_record_json(record_json, package_json, reproduction_json)
        .map(|_| ())
        .map_err(owner)
}

/// A raw input referenced by a results-only archive: `id` and the input's
/// `sha256.raw.v1` owner identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcedureChartInput {
    pub id: String,
    pub identity: OwnerIdentity,
}

/// The archive member texts, in the DAG-ML member order of
/// `PROCEDURE_RESULTS_CONTENT_TYPES` (record, dsl, controller manifests,
/// training envelope, training sample IDs), with Core's artifact IDs and paths.
const MEMBERS: [(&str, &str, &str); 5] = [
    ("record", "result", "dagml/procedure_record.json"),
    ("dsl", "dsl", "recipe/dsl.json"),
    (
        "controller_manifests",
        "controllers",
        "recipe/controller_manifests.json",
    ),
    (
        "training_envelope",
        "envelope",
        "recipe/training_envelope.json",
    ),
    (
        "training_sample_ids",
        "training_sample_ids",
        "recipe/training_sample_ids.json",
    ),
];

fn content_type(member: &str) -> Result<&'static dag::ProcedureResultsContentType> {
    dag::PROCEDURE_RESULTS_CONTENT_TYPES
        .iter()
        .find(|declared| declared.member == member)
        .ok_or_else(|| {
            ProcedureChartError::Owner(format!(
                "DAG-ML declares no results-only content type for member `{member}`"
            ))
        })
}

fn facet_kind(kind: dag::ArtifactFacetKind) -> Result<ArtifactKind> {
    match kind {
        dag::ArtifactFacetKind::Result => Ok(ArtifactKind::Result),
        dag::ArtifactFacetKind::Recipe => Ok(ArtifactKind::Recipe),
        other => Err(ProcedureChartError::Owner(format!(
            "DAG-ML declares an unsupported results-only facet kind {other:?}"
        ))),
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_input_id(value: &str) -> bool {
    let mut chars = value.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

impl ProcedureChartRun {
    fn member_text(&self, member: &str) -> &str {
        match member {
            "record" => &self.record_json,
            "dsl" => &self.dsl_json,
            "controller_manifests" => &self.controller_manifests_json,
            "training_envelope" => &self.training_envelope_json,
            _ => &self.training_sample_ids_json,
        }
    }
}

/// Seal a results-only `.n4a`: the exact record and the recipe that reproduces
/// it (DSL, signed controller manifests, training envelope, training sample
/// IDs), a reference to every raw input by its owner identity and the
/// effective-input digest of the run ([`EFFECTIVE_INPUT_PROFILE`]). No package,
/// state, artifact or input value is stored. The inputs must cover every
/// `data_content_fingerprint` the record binds. Returns the archive bytes.
pub fn seal_procedure_chart_results(
    run: &ProcedureChartRun,
    inputs: &[ProcedureChartInput],
    budget: N4aMemoryBudget,
) -> Result<Vec<u8>> {
    let envelope_type = content_type("training_envelope")?;
    let envelope_version = serde_json::from_str::<Value>(&run.training_envelope_json)
        .map_err(owner)?
        .get("schema_version")
        .map_or(Some(1), Value::as_u64);
    if envelope_version != Some(u64::from(envelope_type.version)) {
        return input(format!(
            "The training envelope declares schema_version {envelope_version:?}; a results-only archive stores the {} version {} REFIT training envelope.",
            envelope_type.id, envelope_type.version
        ));
    }
    let record = dag::validate_initial_refit_procedure_record_json(&run.record_json, None, None)
        .map_err(owner)?;
    if !record.procedure_references.is_empty()
        || record
            .procedure_results
            .iter()
            .any(|result| !result.role_inputs.is_empty())
    {
        return input(
            "A chart with procedure role inputs has no results-only archive yet: DAG-ML declares no results-only content type for its role inputs (role envelopes, targets, row-paired values).",
        );
    }
    if inputs.is_empty()
        || inputs.iter().any(|input| {
            !is_input_id(&input.id)
                || input.identity.fingerprint_profile != RAW_PROFILE
                || !is_sha256(&input.identity.fingerprint)
        })
    {
        return input("inputs must be [{ id, identity }] with a sha256.raw.v1 owner identity.");
    }
    let declared = inputs
        .iter()
        .map(|input| input.identity.fingerprint.as_str())
        .collect::<BTreeSet<_>>();
    let bound = serde_json::to_value(&record.input_data_identities).map_err(owner)?;
    let bound = bound
        .as_array()
        .into_iter()
        .flatten()
        .map(|identity| {
            identity
                .get("data_content_fingerprint")
                .and_then(Value::as_str)
        })
        .collect::<Vec<_>>();
    if bound.is_empty()
        || !bound
            .iter()
            .all(|fp| fp.is_some_and(|fp| declared.contains(fp)))
    {
        return input("The inputs must reference every raw input content the record binds.");
    }
    if !is_sha256(&run.effective_input) {
        return input("run.effective_input must be its effective-input digest.");
    }
    let mut members = Vec::new();
    let mut artifacts = Vec::new();
    let mut links = Vec::new();
    for (member, artifact_id, path) in MEMBERS {
        let declared = content_type(member)?;
        let bytes = run.member_text(member).as_bytes();
        if bytes.is_empty() {
            return input(format!("run.{member} must be exact JSON text."));
        }
        let kind = facet_kind(declared.kind)?;
        members.push(N4aMember {
            path: path.to_owned(),
            byte_length: bytes.len() as u64,
            sha256: sha256_hex(bytes),
        });
        if kind == ArtifactKind::Recipe {
            links.push(N4aLink {
                id: format!("link:{artifact_id}"),
                owner: "dag-ml".into(),
                relation: "recipe_of".into(),
                source_artifact: artifact_id.into(),
                target_artifact: MEMBERS[0].1.into(),
            });
        }
        artifacts.push(N4aArtifact {
            id: artifact_id.into(),
            kind: kind.clone(),
            owner: "dag-ml".into(),
            content_type: ContentType {
                id: declared.id.into(),
                version: declared.version,
            },
            identity: OwnerIdentity {
                owner: "dag-ml".into(),
                schema: declared.id.into(),
                schema_version: declared.version,
                fingerprint_profile: declared.fingerprint_profile.into(),
                fingerprint: if kind == ArtifactKind::Result {
                    record.record_fingerprint.clone()
                } else {
                    sha256_hex(bytes)
                },
            },
            storage: N4aStorage::Embedded {
                root_member: path.into(),
                member_paths: vec![path.into()],
            },
            requirements: None,
        });
    }
    for item in inputs {
        artifacts.push(N4aArtifact {
            id: format!("input.{}", item.id),
            kind: ArtifactKind::Dataset,
            owner: item.identity.owner.clone(),
            content_type: ContentType {
                id: item.identity.schema.clone(),
                version: item.identity.schema_version,
            },
            identity: item.identity.clone(),
            storage: N4aStorage::Reference {
                root_sha256: Some(item.identity.fingerprint.clone()),
            },
            requirements: None,
        });
        links.push(N4aLink {
            id: format!("link:input.{}", item.id),
            owner: "dag-ml".into(),
            relation: "dataset_of".into(),
            source_artifact: format!("input.{}", item.id),
            target_artifact: MEMBERS[0].1.into(),
        });
    }
    artifacts.push(N4aArtifact {
        id: EFFECTIVE_INPUT_ARTIFACT.into(),
        kind: ArtifactKind::Dataset,
        owner: EFFECTIVE_INPUT_OWNER.into(),
        content_type: ContentType {
            id: EFFECTIVE_INPUT_SCHEMA.into(),
            version: 1,
        },
        identity: effective_input_identity(&run.effective_input),
        storage: N4aStorage::Reference { root_sha256: None },
        requirements: None,
    });
    links.push(N4aLink {
        id: format!("link:{EFFECTIVE_INPUT_ARTIFACT}"),
        owner: "dag-ml".into(),
        relation: "dataset_of".into(),
        source_artifact: EFFECTIVE_INPUT_ARTIFACT.into(),
        target_artifact: MEMBERS[0].1.into(),
    });
    let manifest = N4aManifest {
        schema: "nirs4all.n4a.container.v1".into(),
        schema_version: 1,
        minimum_reader_version: 1,
        container_id: format!("container:{}.procedure-results", record.package_id),
        required_features: Vec::new(),
        physical_profile: "zip-stored.v1".into(),
        members,
        artifacts,
        links,
        entrypoints: Vec::new(),
    };
    let member_inputs = MEMBERS
        .iter()
        .map(|(member, _, path)| N4aMemberInput {
            path,
            bytes: run.member_text(member).as_bytes(),
        })
        .collect();
    write_n4a_bytes(
        N4aWriteRequest {
            manifest,
            members: member_inputs,
        },
        budget,
    )
    .map(|(_, bytes)| bytes)
    .map_err(owner)
}

fn effective_input_identity(fingerprint: &str) -> OwnerIdentity {
    OwnerIdentity {
        owner: EFFECTIVE_INPUT_OWNER.into(),
        schema: EFFECTIVE_INPUT_SCHEMA.into(),
        schema_version: 1,
        fingerprint_profile: EFFECTIVE_INPUT_PROFILE.into(),
        fingerprint: fingerprint.into(),
    }
}

/// The texts, input references and effective-input digest of a results-only
/// `.n4a`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcedureChartArchive {
    pub record_json: String,
    pub dsl_json: String,
    pub controller_manifests_json: String,
    pub training_envelope_json: String,
    pub training_sample_ids_json: String,
    pub inputs: Vec<ProcedureChartInput>,
    pub effective_input: String,
}

/// Read a results-only `.n4a`. Each member is found by its DAG-ML content type,
/// never by path, and must carry the declared kind and identity; DAG-ML then
/// validates the record alone. Readable is not executable: only
/// [`reproduce_procedure_chart_results`] establishes the recipe.
pub fn open_procedure_chart_results(
    bytes: &[u8],
    budget: N4aMemoryBudget,
) -> Result<ProcedureChartArchive> {
    let container = open_n4a_bytes(bytes, budget).map_err(owner)?;
    let manifest: N4aManifest =
        serde_json::from_slice(container.manifest_bytes()).map_err(owner)?;
    let mut texts = BTreeMap::new();
    for (member, _, _) in MEMBERS {
        let declared = content_type(member)?;
        let found = manifest
            .artifacts
            .iter()
            .filter(|artifact| artifact.content_type.id == declared.id)
            .collect::<Vec<_>>();
        let [artifact] = found[..] else {
            return Err(ProcedureChartError::Owner(
                if found.is_empty() && member == "record" {
                    "This .n4a holds no DAG-ML procedure record.".into()
                } else {
                    format!(
                        "This .n4a must hold exactly one {} artifact; it holds {}.",
                        declared.id,
                        found.len()
                    )
                },
            ));
        };
        let id = &artifact.id;
        if artifact.owner != "dag-ml" || artifact.content_type.version != declared.version {
            return Err(ProcedureChartError::Owner(format!(
                "Artifact `{id}` declares {} version {} of owner {}; DAG-ML declares dag-ml version {}.",
                declared.id, artifact.content_type.version, artifact.owner, declared.version
            )));
        }
        if artifact.kind != facet_kind(declared.kind)? {
            return Err(ProcedureChartError::Owner(format!(
                "Artifact `{id}` ({}) is stored as {:?}; DAG-ML declares it a {:?}.",
                declared.id, artifact.kind, declared.kind
            )));
        }
        let identity = &artifact.identity;
        if identity.owner != "dag-ml"
            || identity.schema != declared.id
            || identity.schema_version != declared.version
            || identity.fingerprint_profile != declared.fingerprint_profile
        {
            return Err(ProcedureChartError::Owner(format!(
                "Artifact `{id}` does not carry the DAG-ML {} identity ({}).",
                declared.id, declared.fingerprint_profile
            )));
        }
        let root = match &artifact.storage {
            N4aStorage::Embedded {
                root_member,
                member_paths,
            } if member_paths.len() == 1 && member_paths[0] == *root_member => root_member,
            _ => {
                return Err(ProcedureChartError::Owner(format!(
                    "Artifact `{id}` ({}) must embed exactly its root member.",
                    declared.id
                )))
            }
        };
        let member_bytes = container
            .member(root)
            .ok_or_else(|| ProcedureChartError::Owner(format!("member `{root}` is absent")))?
            .bytes;
        if declared.fingerprint_profile == RAW_PROFILE
            && sha256_hex(member_bytes) != identity.fingerprint
        {
            return Err(ProcedureChartError::Owner(format!(
                "Artifact `{id}` bytes differ from its {RAW_PROFILE} identity."
            )));
        }
        let text = std::str::from_utf8(member_bytes).map_err(owner)?;
        texts.insert(member, (text.to_owned(), identity.fingerprint.clone()));
    }
    let (record_json, record_identity) = texts.remove("record").unwrap_or_default();
    let record = dag::validate_initial_refit_procedure_record_json(&record_json, None, None)
        .map_err(owner)?;
    if record.record_fingerprint != record_identity {
        return Err(ProcedureChartError::Owner(
            "The record artifact declares another record identity than its record_fingerprint."
                .into(),
        ));
    }
    let effective = manifest
        .artifacts
        .iter()
        .filter(|artifact| artifact.content_type.id == EFFECTIVE_INPUT_SCHEMA)
        .collect::<Vec<_>>();
    let effective_input = match effective[..] {
        [artifact]
            if artifact.id == EFFECTIVE_INPUT_ARTIFACT
                && artifact.kind == ArtifactKind::Dataset
                && artifact.owner == EFFECTIVE_INPUT_OWNER
                && artifact.content_type.version == 1
                && matches!(
                    artifact.storage,
                    N4aStorage::Reference { root_sha256: None }
                )
                && is_sha256(&artifact.identity.fingerprint)
                && artifact.identity
                    == effective_input_identity(&artifact.identity.fingerprint) =>
        {
            artifact.identity.fingerprint.clone()
        }
        _ => {
            return Err(ProcedureChartError::Owner(format!(
                "This .n4a must bind exactly one {EFFECTIVE_INPUT_PROFILE} effective input."
            )))
        }
    };
    let mut text = |member: &str| {
        texts
            .remove(member)
            .map(|(text, _)| text)
            .unwrap_or_default()
    };
    Ok(ProcedureChartArchive {
        record_json,
        dsl_json: text("dsl"),
        controller_manifests_json: text("controller_manifests"),
        training_envelope_json: text("training_envelope"),
        training_sample_ids_json: text("training_sample_ids"),
        inputs: manifest
            .artifacts
            .iter()
            .filter(|artifact| {
                artifact.kind == ArtifactKind::Dataset
                    && artifact.id.starts_with("input.")
                    && matches!(artifact.storage, N4aStorage::Reference { .. })
            })
            .map(|artifact| ProcedureChartInput {
                id: artifact
                    .id
                    .strip_prefix("input.")
                    .unwrap_or(&artifact.id)
                    .to_owned(),
                identity: artifact.identity.clone(),
            })
            .collect(),
        effective_input,
    })
}

/// Cold re-fit of a sealed results-only `.n4a` on its stored raw input: the
/// rows of the archived training sample IDs, joined by sample ID in any source
/// order, must have the archived effective-input digest; the archived recipe
/// then runs again with a fresh chart host, which must sign the same Methods
/// runtime, and DAG-ML validates the archived record against the fresh record
/// as a reproduction. Returns the archived texts and the fresh run.
pub fn reproduce_procedure_chart_results(
    bytes: &[u8],
    source: &ProcedureChartSource,
    budget: N4aMemoryBudget,
) -> Result<(ProcedureChartArchive, ProcedureChartRun)> {
    let archived = open_procedure_chart_results(bytes, budget)?;
    let record =
        dag::InitialRefitProcedureRecord::from_json(&archived.record_json).map_err(owner)?;
    let ids: Vec<String> =
        serde_json::from_str(&archived.training_sample_ids_json).map_err(owner)?;
    let supplied = source.effective_input_fingerprint(&ids)?;
    if supplied != archived.effective_input {
        return input(format!(
            "The supplied rows are not the archived effective input ({EFFECTIVE_INPUT_PROFILE} {supplied} != {}).",
            archived.effective_input
        ));
    }
    let run = run_procedure_charts(
        ProcedureChartRecipe {
            dsl_json: &archived.dsl_json,
            training_envelope_json: &archived.training_envelope_json,
            training_sample_ids: &ids,
            package_id: &format!("{}.reproduction", record.package_id),
        },
        source,
    )?;
    let fresh: Value = serde_json::from_str(&run.controller_manifests_json).map_err(owner)?;
    let stored: Value = serde_json::from_str(&archived.controller_manifests_json).map_err(owner)?;
    if fresh != stored {
        return Err(ProcedureChartError::Owner(format!(
            "This process signs another Methods runtime or admits other procedures ({}); its re-fit is another recipe, not a reproduction.",
            run.runtime.controller_version
        )));
    }
    validate_procedure_chart_record(&archived.record_json, None, Some(&run.record_json))?;
    Ok((archived, run))
}

#[path = "procedure_operation.rs"]
mod operation;
pub use operation::{run_procedure, ProcedureOperation};
