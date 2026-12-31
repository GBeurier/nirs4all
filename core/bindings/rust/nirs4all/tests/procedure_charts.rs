//! Real Methods procedure charts through DAG-ML in the Rust host.
//!
//! Runs in either Methods runtime build. `methods-dynamic` needs
//! `N4M_LIBRARY_PATH` (an exact, regular libn4m file); `methods-linked` uses
//! the image the system loader mapped. Without the library a dynamic build
//! skips these tests, unless `NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1` (set by
//! CI) makes them fail, as for the other Methods-backed Core tests. The cases are real SDK qualification
//! scopes (`tests/fixtures/procedure_charts_v1/cases.json`, provenance there);
//! their expected outputs are the archived Python DAG-ML chart results.

use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core as dag;
use nirs4all::n4a::OwnerIdentity;
use nirs4all::n4a_physical::N4aMemoryBudget;
use nirs4all::procedure_charts::{
    admitted_procedures, open_procedure_chart_results, procedure_chart_runtime,
    replay_procedure_charts, reproduce_procedure_chart_results, run_n4m_procedure,
    run_procedure_charts, run_procedure_charts_with_references, run_procedure_charts_with_roles,
    seal_procedure_chart_results, validate_procedure_chart_record, ProcedureChartError,
    ProcedureChartInput, ProcedureChartPairedSource, ProcedureChartRecipe,
    ProcedureChartReferenceInputs, ProcedureChartRoleInputs, ProcedureChartRun,
    ProcedureChartSource, EFFECTIVE_INPUT_PROFILE, METHODS_PROCEDURE_CHART_CONTROLLER_ID,
};
use serde_json::{json, Value};

const BUDGET: N4aMemoryBudget = N4aMemoryBudget::host_allocator();

/// Selects the Methods runtime; false when a dynamic build has no library
/// and the strict gate is off.
#[must_use]
fn select_runtime() -> bool {
    #[cfg(feature = "methods-dynamic")]
    {
        use sha2::{Digest, Sha256};
        let Some(library) = std::env::var_os("N4M_LIBRARY_PATH") else {
            if std::env::var("NIRS4ALL_CORE_REQUIRE_METHODS_PARITY").as_deref() == Ok("1") {
                panic!("strict Methods procedure charts require N4M_LIBRARY_PATH");
            }
            eprintln!("skipping Methods procedure charts: N4M_LIBRARY_PATH is not set");
            return false;
        };
        let library = std::path::PathBuf::from(library);
        let sha = format!("{:x}", Sha256::digest(std::fs::read(&library).unwrap()));
        nirs4all::preflight_methods_archive_v2_library(&library, &sha).unwrap();
    }
    let runtime = procedure_chart_runtime().unwrap();
    assert_eq!(
        runtime.linkage,
        nirs4all::METHODS_RUNTIME_LINKAGE.to_string()
    );
    assert!(runtime.controller_version.starts_with(&format!(
        "n4m-abi-{}+methods-{}+rev.{}+lib-sha256.{}",
        runtime.abi, runtime.version, runtime.revision, runtime.library_sha256
    )));
    true
}

struct Case {
    value: Value,
    source: ProcedureChartSource,
    dsl: String,
}

impl Case {
    fn id(&self) -> &str {
        self.value["id"].as_str().unwrap()
    }
    fn envelope(&self) -> &str {
        self.value["envelope_text"].as_str().unwrap()
    }
    fn operator(&self) -> String {
        format!("n4m:{}", self.value["method"].as_str().unwrap())
    }
    fn params(&self) -> BTreeMap<String, Value> {
        serde_json::from_value(self.value["params"].clone()).unwrap()
    }
    fn expected(&self) -> Vec<dag::ProcedureOutput> {
        serde_json::from_value(self.value["expected_outputs"].clone()).unwrap()
    }
    fn run(
        &self,
        dsl: &str,
        source: &ProcedureChartSource,
    ) -> Result<ProcedureChartRun, ProcedureChartError> {
        run_procedure_charts(
            ProcedureChartRecipe {
                dsl_json: dsl,
                training_envelope_json: self.envelope(),
                training_sample_ids: &self.source.sample_ids,
                package_id: &format!("package:core-rust-test.{}", self.id().replace('/', ".")),
            },
            source,
        )
    }
    fn input(&self) -> ProcedureChartInput {
        ProcedureChartInput {
            id: "dataset".into(),
            identity: serde_json::from_value::<OwnerIdentity>(
                self.value["dataset_identity"].clone(),
            )
            .unwrap(),
        }
    }
}

fn cases() -> Vec<Case> {
    let doc: Value =
        serde_json::from_str(include_str!("fixtures/procedure_charts_v1/cases.json")).unwrap();
    let current: Value =
        serde_json::from_str(include_str!("fixtures/procedure_charts_v1/methods110.json")).unwrap();
    doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| {
            let hex = value["x_f64le_hex"].as_str().unwrap();
            let bytes = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect::<Vec<_>>();
            let x = bytes
                .chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            let text = value["dsl_text"].as_str().unwrap();
            let dsl: Value = serde_json::from_str(text).unwrap();
            let reference = dsl["steps"][0]["metadata"]["controller_id"].to_string();
            let mut value = value.clone();
            if let Some(fields) = current["cases"][value["id"].as_str().unwrap()].as_object() {
                for (key, field) in fields {
                    value[key] = field.clone();
                }
            }
            Case {
                source: ProcedureChartSource {
                    sample_ids: serde_json::from_value(value["sample_ids"].clone()).unwrap(),
                    x,
                    cols: value["x_shape"][1].as_u64().unwrap() as usize,
                    axis: None,
                },
                dsl: text.replace(
                    &reference,
                    &json!(METHODS_PROCEDURE_CHART_CONTROLLER_ID).to_string(),
                ),
                value,
            }
        })
        .collect()
}

fn rows_in_order(source: &ProcedureChartSource, ids: &[dag::SampleId]) -> Vec<f64> {
    ids.iter()
        .flat_map(|id| {
            let row = source
                .sample_ids
                .iter()
                .position(|s| s == id.as_str())
                .unwrap();
            source.x[row * source.cols..(row + 1) * source.cols].to_vec()
        })
        .collect()
}

#[test]
fn host_transport_preserves_recipe_bytes_and_typed_procedure_outputs() {
    use std::{ffi::OsString, fs};

    use nirs4all::archive_command::execute_archive_command;
    use sha2::{Digest, Sha256};

    if !select_runtime() {
        return;
    }
    let runtime = procedure_chart_runtime().unwrap();
    let case = cases().into_iter().next().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let file = |name| directory.path().join(name);
    let request = json!({
        "sample_ids": case.source.sample_ids,
        "cols": case.source.cols,
        "package_id": "package:chart-transport-test",
    });
    let matrix: Vec<u8> = case.source.x.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::write(file("input.json"), serde_json::to_vec(&request).unwrap()).unwrap();
    fs::write(file("recipe.json"), &case.dsl).unwrap();
    fs::write(file("envelope.json"), case.envelope()).unwrap();
    fs::write(file("matrix.f64le"), &matrix).unwrap();
    let mut args = vec![OsString::from("procedure-charts-run")];
    for (flag, name) in [
        ("--input", "input.json"),
        ("--recipe", "recipe.json"),
        ("--matrix", "matrix.f64le"),
        ("--training-envelope", "envelope.json"),
        ("--output", "result.json"),
    ] {
        args.extend([flag.into(), file(name).into_os_string()]);
    }
    args.extend([
        "--methods-library".into(),
        runtime.source_library_path.into(),
        "--methods-library-sha256".into(),
        runtime.library_sha256.clone().into(),
    ]);
    execute_archive_command(args.clone()).unwrap();
    let report: Value = serde_json::from_slice(&fs::read(file("result.json")).unwrap()).unwrap();
    assert_eq!(
        report["recipe_sha256"],
        format!("{:x}", Sha256::digest(&case.dsl))
    );
    assert_eq!(
        report["matrix_sha256"],
        format!("{:x}", Sha256::digest(&matrix))
    );
    assert_eq!(report["runtime"]["library_sha256"], runtime.library_sha256);
    assert_eq!(report["calls"][0]["sample_ids"], request["sample_ids"]);
    assert_eq!(
        report["effective_input"],
        case.source
            .effective_input_fingerprint(&case.source.sample_ids)
            .unwrap(),
    );
    let record: Value = serde_json::from_str(report["record_json"].as_str().unwrap()).unwrap();
    assert_eq!(
        record["procedure_results"][0]["outputs"],
        serde_json::to_value(case.expected()).unwrap(),
    );
    fs::write(file("matrix.f64le"), &matrix[..matrix.len() - 1]).unwrap();
    assert!(execute_archive_command(args)
        .unwrap_err()
        .to_string()
        .contains("row-major binary64"));
}

#[test]
fn typed_charts_match_archived_outputs_seal_replay_and_refit_cold() {
    if !select_runtime() {
        return;
    }
    let admitted = admitted_procedures().unwrap();
    for case in cases() {
        let id = case.id().to_owned();
        let run = case.run(&case.dsl, &case.source).unwrap();
        let [result] = &run.record.procedure_results[..] else {
            panic!("{id}: one result")
        };
        // Native kind, order, name, shape, signed ints, -0.0 and NaN, as archived.
        assert_eq!(result.outputs, case.expected(), "{id}: outputs");
        assert_eq!(
            result.result_fingerprint, case.value["expected_result_fingerprint"],
            "{id}"
        );
        assert_eq!(
            run.record
                .input_data_identities
                .iter()
                .map(|i| i.identity_fingerprint.clone())
                .collect::<Vec<_>>(),
            serde_json::from_value::<Vec<String>>(
                case.value["expected_input_data_identity_fingerprints"].clone()
            )
            .unwrap(),
            "{id}: input identities"
        );
        assert_eq!(
            result
                .sample_ids
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>(),
            case.source
                .sample_ids
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );
        // Fit-free: one REFIT call, no model output, artifact or training identity.
        let package: Value = serde_json::from_str(&run.package_json).unwrap();
        for key in ["outputs", "artifacts", "data_identities"] {
            assert!(
                package[key].as_array().is_none_or(Vec::is_empty),
                "{id}: {key}"
            );
        }
        assert_eq!(run.calls.len(), 1);
        assert_eq!(run.calls[0].phase, "REFIT");
        // The effective input is what the chart sent to Methods, in training order.
        assert_eq!(run.calls[0].input_fingerprint, run.effective_input);
        assert_eq!(
            case.source
                .effective_input_fingerprint(&case.source.sample_ids)
                .unwrap(),
            run.effective_input
        );
        // The direct Methods call (no DAG-ML) gives the same typed entries.
        let direct = run_n4m_procedure(
            &admitted,
            &case.operator(),
            &case.params(),
            &case.source.x,
            case.source.sample_ids.len(),
            case.source.cols,
        )
        .unwrap();
        assert_eq!(direct, result.outputs, "{id}: direct");
        // Results-only archive: record and recipe only, then a cold re-fit.
        let bytes = seal_procedure_chart_results(&run, &[case.input()], BUDGET).unwrap();
        let opened = open_procedure_chart_results(&bytes, BUDGET).unwrap();
        assert_eq!(opened.record_json, run.record_json);
        assert_eq!(opened.dsl_json, case.dsl);
        assert_eq!(opened.inputs, vec![case.input()]);
        assert_eq!(opened.effective_input, run.effective_input);
        let (_, fresh) = reproduce_procedure_chart_results(&bytes, &case.source, BUDGET).unwrap();
        assert_eq!(fresh.record.procedure_results[0].outputs, result.outputs);
        assert_eq!(
            fresh.record.procedure_results[0].result_fingerprint,
            result.result_fingerprint
        );
        assert_eq!(fresh.effective_input, run.effective_input);
        // The same rows in another source order are the same effective input.
        let mut reordered = case.source.clone();
        reordered.sample_ids.reverse();
        reordered.x = case
            .source
            .x
            .chunks(case.source.cols)
            .rev()
            .flatten()
            .copied()
            .collect();
        let (_, fresh) = reproduce_procedure_chart_results(&bytes, &reordered, BUDGET).unwrap();
        assert_eq!(
            fresh.effective_input, run.effective_input,
            "{id}: reordered"
        );
        assert_eq!(
            fresh.record.procedure_results[0].result_fingerprint,
            result.result_fingerprint
        );
        // Self-referenced PREDICT: the cohort's own procedure, in cohort order.
        let envelope: Value = serde_json::from_str(case.envelope()).unwrap();
        let cohort = json!({"role": "inference", "relations": envelope["coordinator_relations"],
            "target_names": ["y"], "data_content_fingerprint": envelope["data_content_fingerprint"],
            "target_content_fingerprint": null});
        let replay =
            replay_procedure_charts(&run.package_json, &cohort.to_string(), &case.source, None)
                .unwrap();
        let [replayed] = &replay.outcome.procedure_results[..] else {
            panic!("{id}: replay")
        };
        assert_eq!(replayed.phase, dag::Phase::Predict);
        assert_eq!(replay.calls.len(), 1);
        assert_eq!(replay.calls[0].phase, "PREDICT");
        let rows = rows_in_order(&case.source, &replayed.sample_ids);
        let direct = run_n4m_procedure(
            &admitted,
            &case.operator(),
            &case.params(),
            &rows,
            replayed.sample_ids.len(),
            case.source.cols,
        )
        .unwrap();
        assert_eq!(replayed.outputs, direct, "{id}: PREDICT replay");
    }
}

#[test]
fn unsupported_inputs_tampered_archives_and_other_data_are_refused() {
    if !select_runtime() {
        return;
    }
    let cases = cases();
    let case = cases
        .iter()
        .find(|case| case.id().contains("model_selection"))
        .unwrap();
    let owner_refusal =
        |result: Result<ProcedureChartRun, ProcedureChartError>, needle: &str| match result {
            Err(ProcedureChartError::Owner(message)) => {
                assert!(message.contains(needle), "{message}")
            }
            other => panic!(
                "expected an owner refusal containing `{needle}`, got {:?}",
                other.map(|r| r.record_json)
            ),
        };
    // A training row is missing from the host rows.
    let mut short = case.source.clone();
    short.sample_ids.pop();
    short.x.truncate(short.x.len() - short.cols);
    assert!(matches!(
        case.run(&case.dsl, &short),
        Err(ProcedureChartError::Input(message)) if message.contains("no row for sample ID")
    ));
    // A parameter Methods does not declare is refused natively, never dropped.
    let mut dsl: Value = serde_json::from_str(&case.dsl).unwrap();
    dsl["steps"][0]["terminal_procedures"][0]["params"]["not_a_parameter"] = json!(1);
    owner_refusal(
        case.run(&dsl.to_string(), &case.source),
        "unknown parameter 'not_a_parameter'",
    );
    // Only chart recipes run here.
    let mut model = serde_json::from_str::<Value>(&case.dsl).unwrap();
    model["steps"][0]["kind"] = json!("model");
    assert!(matches!(
        case.run(&model.to_string(), &case.source),
        Err(ProcedureChartError::Input(_))
    ));
    // A procedure outside the admitted X-only set is refused before Methods runs.
    let admitted = admitted_procedures().unwrap();
    assert!(matches!(
        run_n4m_procedure(
            &admitted,
            "n4m:utilities.not_a_method",
            &BTreeMap::new(),
            &case.source.x,
            case.source.sample_ids.len(),
            case.source.cols
        ),
        Err(ProcedureChartError::Input(_))
    ));
    let run = case.run(&case.dsl, &case.source).unwrap();
    // The archive must reference the raw input content the record binds.
    let mut other = case.input();
    other.identity.fingerprint = "0".repeat(64);
    assert!(matches!(
        seal_procedure_chart_results(&run, &[other], BUDGET),
        Err(ProcedureChartError::Input(_))
    ));
    let bytes = seal_procedure_chart_results(&run, &[case.input()], BUDGET).unwrap();
    // One changed record byte is refused by the container.
    let at = bytes
        .windows(18)
        .position(|w| w == b"record_fingerprint")
        .unwrap();
    let mut tampered = bytes.clone();
    tampered[at] ^= 0x01;
    assert!(open_procedure_chart_results(&tampered, BUDGET).is_err());
    // A cold re-fit on other rows is another result, not a reproduction.
    let mut changed = case.source.clone();
    changed.x[0] += 1.0;
    assert!(matches!(
        reproduce_procedure_chart_results(&bytes, &changed, BUDGET),
        Err(ProcedureChartError::Input(message)) if message.contains(EFFECTIVE_INPUT_PROFILE)
    ));
    // A package whose signed Methods runtime was altered is refused.
    let mut package: Value = serde_json::from_str(&run.package_json).unwrap();
    let manifests = package["effective_plan"]["controller_manifests"]
        .as_object_mut()
        .unwrap();
    let signed = manifests.values_mut().next().unwrap();
    signed["controller_version"] = json!("n4m-abi-0.0.0+methods-other");
    let envelope: Value = serde_json::from_str(case.envelope()).unwrap();
    let cohort = json!({"role": "inference", "relations": envelope["coordinator_relations"],
        "target_names": ["y"], "data_content_fingerprint": envelope["data_content_fingerprint"],
        "target_content_fingerprint": null});
    assert!(replay_procedure_charts(
        &package.to_string(),
        &cohort.to_string(),
        &case.source,
        None
    )
    .is_err());
}

/// Identical outputs on other rows are not a reproduction: every row of the
/// identical-row local-density scope shifted by 2 gives the same result, and a
/// cold re-fit of the archive on those rows is refused before it runs.
#[test]
fn output_invariant_input_change_is_not_a_reproduction() {
    if !select_runtime() {
        return;
    }
    let cases = cases();
    let case = cases
        .iter()
        .find(|case| case.id() == "diagnostics.local_density/local_density-identical-unavailable")
        .unwrap();
    let run = case.run(&case.dsl, &case.source).unwrap();
    let bytes = seal_procedure_chart_results(&run, &[case.input()], BUDGET).unwrap();
    let mut shifted = case.source.clone();
    for value in &mut shifted.x {
        *value += 2.0;
    }
    let other = case.run(&case.dsl, &shifted).unwrap();
    assert_eq!(
        other.record.procedure_results[0].result_fingerprint,
        run.record.procedure_results[0].result_fingerprint,
        "the scope is output-invariant under the shift"
    );
    assert_ne!(other.effective_input, run.effective_input);
    match reproduce_procedure_chart_results(&bytes, &shifted, BUDGET) {
        Err(ProcedureChartError::Input(message)) => {
            assert!(message.contains(&run.effective_input), "{message}")
        }
        other => panic!(
            "expected an effective-input refusal, got {:?}",
            other.map(|(_, run)| run.effective_input)
        ),
    }
    reproduce_procedure_chart_results(&bytes, &case.source, BUDGET).unwrap();
}

/// The archived `adjusted_rand_index-crossing` scope: two partitions with the
/// literal int64 extremes, bound as row-paired `labels`/`groups` role inputs.
/// Its expected result is the Python DAG-ML host's (same Methods library).
struct PairedCase {
    value: Value,
    source: ProcedureChartSource,
    paired: BTreeMap<String, ProcedureChartPairedSource>,
}

impl PairedCase {
    fn load() -> Self {
        let value: Value = serde_json::from_str(include_str!(
            "fixtures/procedure_charts_v1/paired_roles_ari.json"
        ))
        .unwrap();
        let hex = value["x_f64le_hex"].as_str().unwrap();
        let x = (0..hex.len())
            .step_by(16)
            .map(|i| {
                let bytes = (0..8)
                    .map(|k| u8::from_str_radix(&hex[i + 2 * k..i + 2 * k + 2], 16).unwrap())
                    .collect::<Vec<_>>();
                f64::from_le_bytes(bytes.try_into().unwrap())
            })
            .collect();
        let source = ProcedureChartSource {
            sample_ids: serde_json::from_value(value["sample_ids"].clone()).unwrap(),
            x,
            cols: value["x_shape"][1].as_u64().unwrap() as usize,
            axis: None,
        };
        let paired = value["paired"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(port, item)| {
                let values = item["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|text| text.as_str().unwrap().parse::<i64>().unwrap())
                    .collect();
                let sample_ids = serde_json::from_value(item["sample_ids"].clone()).unwrap();
                (
                    port.clone(),
                    ProcedureChartPairedSource { sample_ids, values },
                )
            })
            .collect();
        Self {
            value,
            source,
            paired,
        }
    }

    fn text(&self, key: &str) -> &str {
        self.value[key].as_str().unwrap()
    }

    fn run(
        &self,
        paired: &BTreeMap<String, ProcedureChartPairedSource>,
        references: &str,
    ) -> Result<ProcedureChartRun, ProcedureChartError> {
        run_procedure_charts_with_roles(
            ProcedureChartRecipe {
                dsl_json: self.text("dsl_text"),
                training_envelope_json: self.text("envelope_text"),
                training_sample_ids: &self.source.sample_ids,
                package_id: "package:core-rust-test.paired-roles",
            },
            &self.source,
            ProcedureChartRoleInputs {
                procedure_references_json: references,
                targets: None,
                paired,
            },
        )
    }
}

fn refusal(result: Result<ProcedureChartRun, ProcedureChartError>, needle: &str) {
    match result {
        Err(error) => assert!(error.to_string().contains(needle), "{error}"),
        Ok(_) => panic!("expected a refusal containing `{needle}`"),
    }
}

#[test]
fn row_paired_int64_roles_match_the_python_host_and_refuse_other_values() {
    if !select_runtime() {
        return;
    }
    let case = PairedCase::load();
    let references = case.text("procedure_references_text");
    let run = case.run(&case.paired, references).unwrap();
    let [result] = &run.record.procedure_results[..] else {
        panic!("one procedure result expected");
    };
    let expected: Vec<dag::ProcedureOutput> =
        serde_json::from_value(case.value["expected_outputs"].clone()).unwrap();
    assert_eq!(result.outputs, expected);
    assert_eq!(
        result.result_fingerprint,
        case.text("expected_result_fingerprint")
    );
    assert_eq!(
        serde_json::to_value(&run.record.input_data_identities).unwrap(),
        case.value["expected_input_data_identities"]
    );
    let ids = case
        .source
        .sample_ids
        .iter()
        .map(|id| dag::SampleId::new(id.as_str()).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        result.role_sample_ids,
        BTreeMap::from([
            ("groups".to_owned(), ids.clone()),
            ("labels".to_owned(), ids)
        ])
    );
    validate_procedure_chart_record(&run.record_json, Some(&run.package_json), None).unwrap();
    // Only a chart with roles declares the role ports and admission in its manifest.
    let manifests: Value = serde_json::from_str(&run.controller_manifests_json).unwrap();
    assert!(
        manifests[0]["terminal_procedure_roles"]["n4m:diagnostics.adjusted_rand_index"].is_object()
    );

    // A cold re-fit reproduces; relabeled partitions give bit-identical outputs
    // but are refused as a reproduction by the paired input identities.
    let cold = case.run(&case.paired, references).unwrap();
    // The effective input digests the role operands sent to Methods, not only
    // the rows: a cold run with the same values has the same digest.
    assert_eq!(cold.effective_input, run.effective_input);
    assert_eq!(run.calls[0].input_fingerprint, run.effective_input);
    assert_ne!(
        run.effective_input,
        case.source
            .effective_input_fingerprint(&case.source.sample_ids)
            .unwrap()
    );
    validate_procedure_chart_record(
        &run.record_json,
        Some(&run.package_json),
        Some(&cold.record_json),
    )
    .unwrap();
    let relabeled = case
        .paired
        .iter()
        .map(|(port, source)| {
            let map = &case.value["relabeled"][port];
            let values = source
                .values
                .iter()
                .map(|v| map[v.to_string()].as_i64().unwrap())
                .collect();
            (
                port.clone(),
                ProcedureChartPairedSource {
                    sample_ids: source.sample_ids.clone(),
                    values,
                },
            )
        })
        .collect();
    let changed = case
        .run(&relabeled, case.text("relabeled_procedure_references_text"))
        .unwrap();
    assert_eq!(
        changed.record.procedure_results[0].outputs, result.outputs,
        "the Rand index is invariant under relabeling"
    );
    assert_ne!(changed.effective_input, run.effective_input);
    // Other values under the original role envelopes: the declared identities
    // are the caller's, so only the effective input tells the runs apart.
    let undeclared = case.run(&relabeled, references).unwrap();
    assert_eq!(
        undeclared.record.procedure_results[0].outputs,
        result.outputs
    );
    assert_ne!(undeclared.effective_input, run.effective_input);
    let error = validate_procedure_chart_record(
        &run.record_json,
        Some(&run.package_json),
        Some(&changed.record_json),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("different training rows or data"),
        "{error}"
    );

    // A host source without a value for a row, and role inputs in another row order.
    let mut gap = case.paired.clone();
    let labels = gap.get_mut("x_labels").unwrap();
    labels.sample_ids.remove(1);
    labels.values.remove(1);
    refusal(
        case.run(&gap, references),
        "No row-paired value for a procedure row",
    );
    let mut reordered: Value = serde_json::from_str(references).unwrap();
    for item in reordered.as_object_mut().unwrap().values_mut() {
        item["sample_ids"].as_array_mut().unwrap().reverse();
    }
    refusal(
        case.run(&case.paired, &reordered.to_string()),
        "must hold exactly the REFIT procedure rows",
    );
    // No results-only archive until DAG-ML declares content types for role inputs.
    match seal_procedure_chart_results(
        &run,
        &[ProcedureChartInput {
            id: "dataset".into(),
            identity: OwnerIdentity {
                owner: "nirs4all-core".into(),
                schema: "dataset".into(),
                schema_version: 1,
                fingerprint_profile: "sha256.raw.v1".into(),
                fingerprint: "0".repeat(64),
            },
        }],
        BUDGET,
    ) {
        Err(ProcedureChartError::Input(message)) => {
            assert!(message.contains("role inputs"), "{message}")
        }
        other => panic!(
            "expected a sealing refusal, got {:?}",
            other.map(|b| b.len())
        ),
    }

    // An X-only chart keeps its manifest: no role admission, the one input port.
    let x_only = run_procedure_charts(
        ProcedureChartRecipe {
            dsl_json: case.text("x_only_dsl_text"),
            training_envelope_json: case.text("envelope_text"),
            training_sample_ids: &case.source.sample_ids,
            package_id: "package:core-rust-test.x-only",
        },
        &case.source,
    )
    .unwrap();
    let manifests: Value = serde_json::from_str(&x_only.controller_manifests_json).unwrap();
    assert!(manifests[0].get("terminal_procedure_roles").is_none());
    assert_eq!(manifests[0]["input_ports"].as_array().unwrap().len(), 1);
    assert!(x_only.record.procedure_references.is_empty());
}

#[test]
fn reference_populations_need_a_separate_port_at_the_feature_width() {
    if !select_runtime() {
        return;
    }
    let case = PairedCase::load();
    let references = case.text("procedure_references_text");
    let operators = BTreeSet::from(["n4m:diagnostics.adjusted_rand_index".to_owned()]);
    let run = |port: &str, cols: usize| {
        let rows = case.source.sample_ids.len();
        let reference = ProcedureChartSource {
            sample_ids: (0..rows).map(|row| format!("reference-{row}")).collect(),
            x: vec![0.5; rows * cols],
            cols,
            axis: None,
        };
        run_procedure_charts_with_references(
            ProcedureChartRecipe {
                dsl_json: case.text("dsl_text"),
                training_envelope_json: case.text("envelope_text"),
                training_sample_ids: &case.source.sample_ids,
                package_id: "package:core-rust-test.references",
            },
            &case.source,
            ProcedureChartRoleInputs {
                procedure_references_json: references,
                targets: None,
                paired: &case.paired,
            },
            ProcedureChartReferenceInputs {
                sources: &BTreeMap::from([(port.to_owned(), reference)]),
                operators: &operators,
            },
        )
    };
    let width = case.source.cols;
    refusal(run("x", width), "must use a separate port");
    refusal(run("x_labels", width), "must use a separate port");
    refusal(run("x_reference", width + 1), "must use a separate port");
}
