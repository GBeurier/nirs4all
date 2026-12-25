//! What this version does with a file of a later version: a real archive or
//! workspace, changed in one place, with every hash computed again. A row is
//! either refused with a message, or gives the numbers of the unchanged file.
use dag_ml_core::artifact_facets::FacetContentType;
use dag_ml_core::{
    parse_typed_json, stable_json_fingerprint, CampaignSpec, ControllerId, ControllerManifest,
    GraphSpec,
};
use nirs4all::n4a::*;
use nirs4all::n4a_owner_native::*;
use nirs4all::pipeline_workflow::{predict_pipeline, run_pipeline};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

#[path = "fixtures/n4a_native_actions_v1/support.rs"]
mod support;
use support::{action, digest, library, members, record, reseal, source};
#[path = "support/methods.rs"]
mod methods;

type Members = BTreeMap<String, Vec<u8>>;
/// The JSON documents of one model, by member path.
type Docs = BTreeMap<String, Value>;
const SAME: Result<(), &str> = Ok(());
const RIDGE: &str = "models.regularized.ridge";

fn visit(value: &mut Value, edit: &mut dyn FnMut(&mut Value)) {
    edit(value);
    match value {
        Value::Object(map) => map.values_mut().for_each(|v| visit(v, edit)),
        Value::Array(items) => items.iter_mut().for_each(|v| visit(v, edit)),
        _ => {}
    }
}
fn each(docs: &mut Docs, mut edit: impl FnMut(&mut Value)) {
    docs.values_mut().for_each(|doc| visit(doc, &mut edit));
}
fn replace(docs: &mut Docs, old: &str, new: &str) {
    for doc in docs.values_mut() {
        *doc = serde_json::from_str(&doc.to_string().replace(old, new)).unwrap();
    }
}
fn add(docs: &mut Docs, parent: &str, field: &str, value: Value) {
    each(docs, |v| {
        if let Some(object) = v.get_mut(parent).and_then(Value::as_object_mut) {
            object.insert(field.into(), value.clone());
        }
    });
}
fn set(docs: &mut Docs, key: &str, value: Value) {
    each(docs, |v| {
        if v.get(key).is_some() {
            v[key] = value.clone();
        }
    });
}
fn nodes(docs: &mut Docs, edit: impl Fn(&mut Value)) {
    each(docs, |v| {
        if v.get("operator").is_some() && v.get("ports").is_some() {
            edit(v)
        }
    });
}

fn tcv1(value: &Value, without: &[&str]) -> String {
    let mut value = value.clone();
    for key in without {
        value.as_object_mut().unwrap().remove(*key);
    }
    let typed = parse_typed_json(&value.to_string()).unwrap();
    typed.fingerprint().unwrap()
}
/// The field order of the owner type is part of these fingerprints. Content
/// that the type cannot hold is refused before its fingerprint is read.
fn typed<T: serde::Serialize + serde::de::DeserializeOwned>(value: &Value) -> String {
    serde_json::from_value::<T>(value.clone())
        .map_or("0".repeat(64), |v| stable_json_fingerprint(&v).unwrap())
}
/// Compute again every fingerprint that covers a changed place.
fn refingerprint(docs: &mut Docs) {
    let path = |docs: &Docs, name: &str| docs.keys().find(|p| p.ends_with(name)).unwrap().clone();
    let (model, result) = (path(docs, "model.json"), path(docs, "result.json"));
    let mut descriptors = Vec::new();
    each(docs, |v| {
        if let Some(old) = v.get("descriptor_fingerprint") {
            descriptors.push((old.clone(), tcv1(v, &["descriptor_fingerprint"])));
        }
    });
    let rename = |docs: &mut Docs, old: &Value, new: String| {
        replace(docs, old.as_str().unwrap(), &new);
    };
    for (old, new) in descriptors {
        rename(docs, &old, new);
    }
    for doc in [&model, &result] {
        let plan = docs[doc]["effective_plan"].clone();
        for node in plan["node_plans"].as_object().unwrap().values() {
            let new = stable_json_fingerprint(&node["params"]).unwrap();
            rename(docs, &node["params_fingerprint"], new);
        }
        let controllers = &plan["controller_manifests"];
        for (field, new) in [
            ("graph", typed::<GraphSpec>(&plan["graph_plan"]["graph"])),
            ("campaign", typed::<CampaignSpec>(&plan["campaign"])),
            (
                "controller",
                typed::<BTreeMap<ControllerId, ControllerManifest>>(controllers),
            ),
        ] {
            rename(docs, &plan[format!("{field}_fingerprint")], new);
        }
    }
    let package = docs[&model].clone();
    let trained = &package["training_outcome"];
    for (old, new) in [
        (
            &trained["effective_plan_fingerprint"],
            tcv1(&package["effective_plan"], &[]),
        ),
        (
            &trained["execution_bundle_fingerprint"],
            tcv1(&package["execution_bundle"], &[]),
        ),
        (
            &package["template"]["template_fingerprint"],
            tcv1(&package["template"], &["template_fingerprint"]),
        ),
    ] {
        rename(docs, old, new);
    }
    let outcome = docs[&result].clone();
    let new = tcv1(
        &outcome,
        &["outcome_fingerprint", "node_timings", "variant_records"],
    );
    rename(docs, &outcome["outcome_fingerprint"], new);
    let new = tcv1(&docs[&model], &["package_fingerprint"]);
    docs.get_mut(&model).unwrap()["package_fingerprint"] = json!(new);
}

/// The archive that a later version would write. An owner that refuses the
/// changed content while its identity is computed gives the reader's answer.
fn later(
    container: &OwnedN4a,
    edit: impl Fn(&mut Docs, &mut Members, &mut Value),
) -> Result<OwnedN4a, String> {
    let mut all = members(container);
    let mut manifest = json!(container.manifest());
    let mut docs: Docs = all
        .iter()
        .filter(|(path, _)| path.ends_with(".json"))
        .map(|(path, bytes)| (path.clone(), serde_json::from_slice(bytes).unwrap()))
        .collect();
    let before = docs.clone();
    edit(&mut docs, &mut all, &mut manifest);
    refingerprint(&mut docs);
    for (path, doc) in docs.iter().filter(|(path, doc)| *doc != &before[*path]) {
        let bytes = doc.to_string().into_bytes();
        let (old, new) = (digest(&all[path]), digest(&bytes));
        manifest = serde_json::from_str(&manifest.to_string().replace(&old, &new)).unwrap();
        all.insert(path.clone(), bytes);
    }
    for artifact in manifest["artifacts"].as_array_mut().unwrap() {
        let content: FacetContentType =
            serde_json::from_value(artifact["content_type"].clone()).unwrap();
        let root = artifact["storage"]["root_member"].as_str();
        let bytes = &all[root.unwrap_or("dagml/result.json")];
        let proof = nirs4all::methods::validate_methods_facet_bytes(&content, bytes)
            .map_err(|e| e.to_string())?;
        if let Some(proof) = proof {
            artifact["identity"]["fingerprint"] = json!(proof.identity().fingerprint);
        }
    }
    Ok(reseal(serde_json::from_value(manifest).unwrap(), all))
}
fn predict(container: &OwnedN4a) -> Result<Value, String> {
    let (library, sha) = (
        library(),
        std::env::var("N4M_EXPECTED_LIBRARY_SHA256").unwrap(),
    );
    let query = record("future", 5, false, false).to_string();
    let request = action(query.as_bytes(), "predict-external", &library, &sha);
    let prediction = predict_n4a_native(container, request).map_err(|e| e.to_string())?;
    Ok(json!(prediction.replay)["outputs"][0]["predictions"][0]["values"].clone())
}
fn check(
    name: &str,
    expected: Result<(), &str>,
    actual: Result<Value, String>,
    same: &Value,
    wrong: &mut Vec<String>,
) {
    let good = match (&expected, &actual) {
        (Ok(()), Ok(values)) => values == same,
        (Err(message), Err(refusal)) => refusal.contains(message),
        _ => false,
    };
    if !good {
        wrong.push(format!("{name}: expected {expected:?}, got {actual:?}"));
    }
}

/// N4ME ends with the FNV-1a hash of the bytes before it.
fn later_state(docs: &mut Docs, all: &mut Members, manifest: &mut Value) {
    let path = all.keys().find(|p| p.ends_with(".bin")).unwrap().clone();
    let mut bytes = all.remove(&path).unwrap();
    let old = digest(&bytes);
    bytes[4] = 2; // the format version
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
    let new = digest(&bytes);
    replace(docs, &old, &new);
    *manifest = serde_json::from_str(&manifest.to_string().replace(&old, &new)).unwrap();
    // The bundle repeats each state as a list of numbers.
    each(docs, |v| {
        let raw = v.get_mut("raw_artifact_payloads");
        for state in raw.and_then(Value::as_object_mut).into_iter().flatten() {
            if state.1.as_array().unwrap().len() == bytes.len() {
                *state.1 = json!(bytes);
            }
        }
    });
    all.insert(path.replace(&old, &new), bytes);
}
fn other_method(docs: &mut Docs) {
    each(docs, |v| {
        if v.get("method_id").is_some_and(|id| id == RIDGE) {
            v["method_id"] = json!("models.survival.later");
        }
        if v.get("operator")
            .is_some_and(|o| *o == format!("n4m:{RIDGE}"))
        {
            v["operator"] = json!("n4m:models.survival.later");
        }
    });
}

#[test]
fn an_archive_of_a_later_version_is_refused_or_keeps_its_numbers() {
    if !methods::available() {
        return;
    }
    type Edit = fn(&mut Docs, &mut Members, &mut Value);
    let cases: &[(&str, Edit, Result<(), &str>)] = &[
        ("nothing", |_, _, _| (), SAME),
        // Free maps. A later version must not put there what changes a number.
        (
            "campaign metadata",
            |d, _, _| {
                each(d, |v| {
                    if v.get("campaign").is_some() {
                        v["campaign"]["metadata"]["later"] = json!(1);
                    }
                })
            },
            SAME,
        ),
        (
            "node metadata",
            |d, _, _| nodes(d, |n| n["metadata"]["later"] = json!(1)),
            SAME,
        ),
        // The Methods build that trained the model. The state has its own version.
        (
            "later version of a known controller",
            |d, _, _| set(d, "controller_version", json!("n4m-abi-2.999.0")),
            SAME,
        ),
        // Content beside the selected action.
        (
            "another entry point",
            |_, _, m| {
                let mut entry = m["entrypoints"][0].clone();
                entry["id"] = json!("finetune");
                entry["operation"] = json!("finetune");
                m["entrypoints"].as_array_mut().unwrap().push(entry);
            },
            SAME,
        ),
        (
            "unknown controller",
            |d, _, _| replace(d, "controller:n4m.regressor", "controller:n4m.survival"),
            Err("cannot be owned by `controller:n4m.survival` in this version"),
        ),
        (
            "unknown method",
            |d, _, _| other_method(d),
            Err("does not match its inspected estimator descriptor"),
        ),
        (
            "later state",
            later_state,
            Err("unsupported N4ME format or writer ABI major version"),
        ),
        (
            "node field",
            |d, _, _| nodes(d, |n| n["later"] = json!(1)),
            Err("unknown owner fields, written by a later version"),
        ),
        (
            "node parameter",
            |d, _, _| {
                nodes(d, |n| n["params"]["later"] = json!(1));
                each(d, |v| {
                    if v.get("params_fingerprint").is_some() && v.get("params").is_some() {
                        v["params"]["later"] = json!(1);
                    }
                })
            },
            Err("pipeline graph differs from signed training recipe"),
        ),
        (
            "node kind",
            |d, _, _| replace(d, r#""kind":"transform""#, r#""kind":"inverse_transform""#),
            Err("unknown variant `inverse_transform`"),
        ),
        (
            "phase",
            |d, _, _| set(d, "supported_phases", json!(["REFIT", "FINETUNE"])),
            Err("a later version may have written it"),
        ),
        (
            "recipe step field",
            |d, _, _| {
                each(d, |v| {
                    if v.get("native_pipeline_recipe").is_some() {
                        v["native_pipeline_recipe"]["steps"][0]["later"] = json!(1);
                    }
                })
            },
            Err("unknown field `later`"),
        ),
        (
            "package field",
            |d, _, _| d.get_mut("dagml/model.json").unwrap()["later"] = json!(1),
            Err("a later version may have written it"),
        ),
        (
            "package version",
            |d, _, _| d.get_mut("dagml/model.json").unwrap()["schema_version"] = json!(3),
            Err("unsupported schema_version 3, expected 2"),
        ),
        (
            "content version",
            |_, _, m| {
                for artifact in m["artifacts"].as_array_mut().unwrap() {
                    if artifact["id"] == "model" {
                        artifact["content_type"]["version"] = json!(3);
                    }
                }
            },
            Err("is not the payload version that this version reads"),
        ),
        (
            "content type",
            |_, _, m| {
                for artifact in m["artifacts"].as_array_mut().unwrap() {
                    if artifact["id"] == "model" {
                        artifact["content_type"]["id"] = json!("dagml.adapted_package");
                        artifact["identity"]["schema"] = json!("dagml.adapted_package");
                    }
                }
            },
            Err("of a type that this version does not know"),
        ),
        (
            "feature of the archive",
            |_, _, m| m["required_features"] = json!(["later@1"]),
            Err("UnknownRequiredFeatures([\"later@1\"])"),
        ),
        (
            "feature of the entry point",
            |_, _, m| m["entrypoints"][0]["required_features"] = json!(["native-workflow@2"]),
            Err("UnknownRequiredFeatures([\"native-workflow@2\"])"),
        ),
    ];
    let archive = source(false, true, "later-files");
    let same = predict(&archive).unwrap();
    let mut wrong = Vec::new();
    for (name, edit, expected) in cases {
        let actual = later(&archive, edit).and_then(|changed| predict(&changed));
        check(name, *expected, actual, &same, &mut wrong);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");

    let manifest = json!(archive.manifest());
    let read = |manifest: &Value| {
        let bytes = manifest.to_string().into_bytes();
        parse_n4a_manifest(&bytes, N4aMemoryBudget::default()).map_err(|e| e.to_string())
    };
    read(&manifest).unwrap();
    for (pointer, value) in [
        ("/schema", json!("nirs4all.n4a.container.v2")),
        ("/schema_version", json!(2)),
        ("/minimum_reader_version", json!(2)),
        ("/physical_profile", json!("zip-stored.v2")),
        ("/artifacts/0/kind", json!("neural_weights")),
        ("/artifacts/0/storage/kind", json!("remote")),
    ] {
        let mut changed = manifest.clone();
        *changed.pointer_mut(pointer).unwrap() = value;
        let refusal = read(&changed).unwrap_err();
        assert!(refusal.contains("later"), "{pointer}: {refusal}");
    }
    for parent in [
        "",
        "/members/0",
        "/artifacts/0",
        "/links/0",
        "/entrypoints/0",
    ] {
        let mut changed = manifest.clone();
        changed.pointer_mut(parent).unwrap()["later"] = json!(1);
        let refusal = read(&changed).unwrap_err();
        assert!(refusal.contains("later version"), "{parent}: {refusal}");
    }
}

#[test]
fn a_saved_dsl_pipeline_of_a_later_version_is_refused_or_keeps_its_numbers() {
    if !methods::available() {
        return;
    }
    type Edit = fn(&mut Docs);
    let cases: &[(&str, Edit, Result<(), &str>)] = &[
        ("nothing", |_| (), SAME),
        // The graph and the fitted states give the numbers, not the recipe text.
        (
            "recipe step",
            |d| {
                each(d, |v| {
                    if let Some(steps) = v.get_mut("dsl").and_then(Value::as_array_mut) {
                        steps.insert(0, json!({"later_step": 1}));
                    }
                })
            },
            SAME,
        ),
        (
            "recipe field",
            |d| {
                add(d, "pipeline", "later", json!(1));
                add(d, "dsl_training_recipe", "later", json!(1));
            },
            Err("unknown field `later`"),
        ),
        (
            "recipe schema",
            |d| replace(d, "dag-ml.pipeline-dsl.v1", "dag-ml.pipeline-dsl.v2"),
            Err("recipe `dag-ml.pipeline-dsl.v2` comes from a later version"),
        ),
        (
            "target step",
            |d| {
                replace(d, r#""kind":"transform""#, r#""kind":"y_transform""#);
                replace(
                    d,
                    r#""operator_kind":"transform""#,
                    r#""operator_kind":"y_transform""#,
                );
                replace(d, "controller:n4m.transformer", "controller:n4m.target");
            },
            Err("is not supported by controller `controller:n4m.target`"),
        ),
        (
            "unknown method",
            other_method,
            Err("has no controller for exact native reference"),
        ),
        (
            "envelope",
            |d| {
                d.insert("schema".into(), json!("nirs4all.native-pipeline.v3"));
            },
            Err("or one of a later version"),
        ),
    ];
    let library = library();
    let mut data = record("train", 18, true, true);
    data["dataset"]["sources"][0]["feature_names"] =
        json!(["f0", "f1", "f2", "f3", "f4", "f5", "f6"]);
    let steps = json!([
        {"class": "n4m:preprocessing.scaling.standard_scale"},
        {"model": {"class": format!("n4m:{RIDGE}"), "params": {"alpha": {"_or_": [0.25, 4]}}}}
    ]);
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
    let request = json!({"dataset": data, "pipeline": recipe});
    let stored = run_pipeline(&request, "spectra", &library, "later-dsl").unwrap();
    let x = &record("query", 3, false, false)["dataset"]["sources"][0]["array"]["values"];
    let predict = |model: &Value| {
        let query = json!({"model": model, "sample_ids": ["a", "b", "c"], "x": x});
        predict_pipeline(&query, &library, "later-query")
            .map(|replay| replay["outputs"][0]["predictions"][0]["values"].clone())
    };
    let same = predict(&stored).unwrap();
    let mut wrong = Vec::new();
    for (name, edit, expected) in cases {
        let mut docs = Docs::from([
            ("model.json".into(), stored["package"].clone()),
            ("result.json".into(), stored["training_outcome"].clone()),
            ("config.json".into(), stored["config"].clone()),
            ("schema".into(), stored["schema"].clone()),
        ]);
        edit(&mut docs);
        refingerprint(&mut docs);
        let changed = json!({
            "schema": docs["schema"], "schema_version": 1, "config": docs["config.json"],
            "training_outcome": docs["result.json"], "package": docs["model.json"],
        });
        check(name, *expected, predict(&changed), &same, &mut wrong);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

fn workspace(root: &Path, operation: Value) -> Result<Value, String> {
    let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
    nirs4all::native_workspace::execute(root, &request.to_string(), None)
        .map(|receipt| receipt["result"].clone())
        .map_err(|e| e.to_string())
}
fn snapshot(version: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "tests/parity/fixtures/workspace_snapshot_{version}/project.n4w"
    ))
}
/// Write the project as a later version would: it knows its own entries.
fn pack(root: &Path, archive: &Path, identity: &Value, catalog: Value) {
    use std::io::Write;
    let options =
        zip::write::SimpleFileOptions::DEFAULT.compression_method(zip::CompressionMethod::Stored);
    let mut zip = zip::ZipWriter::new(std::fs::File::create(archive).unwrap());
    let mut index = identity.clone();
    index["catalog"] = catalog;
    index["revision"] = json!(3);
    index["later"] = json!("an optional field");
    index["files"] = json!({});
    let mut names = vec!["catalog.sqlite".to_string()];
    for object in std::fs::read_dir(root.join("objects")).unwrap() {
        let name = object.unwrap().file_name().into_string().unwrap();
        names.push(format!("objects/{name}"));
    }
    for name in names {
        let bytes = std::fs::read(root.join(&name)).unwrap();
        index["files"][&name] = json!(digest(&bytes));
        zip.start_file(&*name, options).unwrap();
        zip.write_all(&bytes).unwrap();
    }
    zip.start_file("workspace.json", options).unwrap();
    zip.write_all(index.to_string().as_bytes()).unwrap();
    zip.finish().unwrap();
}

#[test]
fn a_workspace_keeps_its_known_runs_and_names_those_of_a_later_version() {
    let fixture = snapshot("v2");
    let temp = tempfile::tempdir().unwrap();
    let index: Value = {
        let mut zip = zip::ZipArchive::new(std::fs::File::open(&fixture).unwrap()).unwrap();
        serde_json::from_reader(zip.by_name("workspace.json").unwrap()).unwrap()
    };
    let object = digest(b"later");
    for (kind, profile, code) in [
        ("run", "nirs4all.experiment.v3", "unsupported_run_profile"),
        ("resumed_run", "nirs4all.experiment.v2", "unsupported_entry"),
    ] {
        let root = temp.path().join(kind);
        workspace(&root, json!({"name": "unpack", "archive": fixture})).unwrap();
        let before = workspace(&root, json!({"name": "list"})).unwrap();
        std::fs::write(root.join("objects").join(&object), b"later").unwrap();
        let entry = json!({"run_id": "run:later", "profile": profile, "sha256": object});
        rusqlite::Connection::open(root.join("catalog.sqlite"))
            .unwrap()
            .execute(
                "INSERT INTO entries VALUES(3,'run:later',?1,?2)",
                [kind, &entry.to_string()],
            )
            .unwrap();

        let archive = temp.path().join(format!("{kind}.n4w"));
        let imported = temp.path().join(format!("{kind}-imported"));
        let mut catalog = index["catalog"].clone();
        match kind {
            "run" => catalog["runs"].as_array_mut().unwrap().push(entry),
            _ => catalog["resumed_runs"] = json!([entry]),
        }
        pack(&root, &archive, &index, catalog);
        workspace(&imported, json!({"name": "unpack", "archive": archive})).unwrap();
        assert!(imported.join("objects").join(&object).is_file());

        for root in [&root, &imported] {
            for verify in [false, true] {
                let list = json!({"name": "list", "verify_objects": verify});
                let view = workspace(root, list).unwrap();
                assert_eq!(view["runs"][0], before["runs"][0], "{kind}");
                assert_eq!(view["records"], before["records"], "{kind}");
                assert_eq!(view["unsupported"].as_array().unwrap().len(), 1);
                assert_eq!(view["unsupported"][0]["id"], "run:later");
                assert_eq!(view["unsupported"][0]["kind"], kind);
            }
            let query = |id: &str| workspace(root, json!({"name": "query", "run_id": id}));
            query("run:snapshot").unwrap();
            assert!(query("run:later").is_err());
            // A copy would lose the objects that this version cannot find.
            for (operation, target) in [("backup", "copy"), ("pack", "copy.n4w")] {
                let target = temp.path().join(target);
                let request = json!({"name": operation, "destination": target});
                let refusal = workspace(root, request).unwrap_err();
                assert!(refusal.starts_with(code), "{refusal}");
                assert!(refusal.contains("run:later") && refusal.contains("later version"));
                assert!(!target.exists());
            }
        }
    }

    let root = temp.path().join("run");
    rusqlite::Connection::open(root.join("catalog.sqlite"))
        .unwrap()
        .execute_batch("PRAGMA user_version=3")
        .unwrap();
    let refusal = workspace(&root, json!({"name": "list"})).unwrap_err();
    assert!(refusal.contains("unsupported_workspace_version: 3 comes from a later version"));
    let mut next = index.clone();
    next["schema"] = json!("nirs4all.native-snapshot.v2");
    let archive = temp.path().join("schema.n4w");
    pack(&root, &archive, &next, index["catalog"].clone());
    let request = json!({"name": "unpack", "archive": archive});
    let refusal = workspace(&temp.path().join("schema"), request).unwrap_err();
    assert!(refusal.starts_with("unsupported_snapshot_schema") && refusal.contains("later"));
}

/// Core 0.10 published `nirs4all.experiment.v1`, which holds the result twice.
#[test]
fn a_run_of_the_earlier_format_is_named_and_refused() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("project");
    workspace(&root, json!({"name": "unpack", "archive": snapshot("v1")})).unwrap();
    let view = workspace(&root, json!({"name": "list"})).unwrap();
    let named = json!([{"id": "run:snapshot", "kind": "run", "profile": "nirs4all.experiment.v1"}]);
    assert_eq!(view["unsupported"], named);
    let record = json!({"name": "read_record", "profile": "study.v1", "record_id": "one"});
    assert_eq!(workspace(&root, record).unwrap()["record_id"], "one");
    let copy = temp.path().join("copy");
    for operation in [
        json!({"name": "query", "run_id": "run:snapshot"}),
        json!({"name": "export_run", "run_id": "run:snapshot", "destination": copy}),
        json!({"name": "pack", "destination": copy}),
    ] {
        let refusal = workspace(&root, operation).unwrap_err();
        assert!(refusal.starts_with("unsupported_run_profile"), "{refusal}");
        assert!(refusal.contains("an earlier version"), "{refusal}");
    }
}

#[test]
fn an_experiment_keeps_an_index_field_of_a_later_version() {
    let temp = tempfile::tempdir().unwrap();
    let path = |name: &str| temp.path().join(name);
    let query = |root: &str| {
        workspace(
            &path(root),
            json!({"name": "query", "run_id": "run:snapshot"}),
        )
    };
    let archive = json!({"name": "unpack", "archive": snapshot("v2")});
    workspace(&path("first"), archive).unwrap();
    let export = json!({"name": "export_run", "run_id": "run:snapshot", "destination": path("e")});
    workspace(&path("first"), export).unwrap();
    let index = path("e").join("experiment.json");
    let mut value: Value = serde_json::from_slice(&std::fs::read(&index).unwrap()).unwrap();
    value["later"] = json!("an optional field");
    std::fs::write(&index, value.to_string()).unwrap();

    let create = json!({"name": "create", "project_id": "later"});
    workspace(&path("second"), create).unwrap();
    let import = json!({"name": "import_experiment", "artifact": path("e")});
    workspace(&path("second"), import).unwrap();
    let pack = json!({"name": "pack", "destination": path("second.n4w")});
    workspace(&path("second"), pack).unwrap();
    let unpack = json!({"name": "unpack", "archive": path("second.n4w")});
    workspace(&path("third"), unpack).unwrap();
    for root in ["second", "third"] {
        assert_eq!(query(root).unwrap(), query("first").unwrap());
        let kept = path("copy").join(root);
        std::fs::create_dir_all(path("copy")).unwrap();
        let export = json!({"name": "export_run", "run_id": "run:snapshot", "destination": kept});
        workspace(&path(root), export).unwrap();
        let kept = std::fs::read(kept.join("experiment.json")).unwrap();
        assert_eq!(kept, value.to_string().into_bytes());
    }
}
