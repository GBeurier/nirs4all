//! Keep DAG's validated training roots and their independent score and observation data.
//! No host controller or fitted-state decoder is involved.
use super::{
    copy_verified, identifier, insert, outside_workspace, parent_directory, publish, reference,
    requirement_nodes, Requirement, Result,
};
use crate::results::regular_file;
pub(super) use dag_ml_core::FACET_PREDICTOR_PACKAGE as PROFILE;
use dag_ml_core::{FoldId, NodeId, OofAverageBlock, PredictionPartition, PredictionUnitId};
use rusqlite::Connection;
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Import {
    #[serde(default, deserialize_with = "workspace_id")]
    pub(super) workspace_id: Option<String>,
    outcome: PathBuf,
    package: PathBuf,
    training_request: Option<PathBuf>,
    requirements: Vec<Requirement>,
    inventories: Option<Vec<super::installation::Inventory>>,
    binding: Option<super::installation::TrainingBinding>,
}

// Omission is unconditional. A supplied null must never disable the check.
fn workspace_id<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> std::result::Result<Option<String>, D::Error> {
    String::deserialize(input).map(Some)
}

/// Match complete DAG observation blocks. Unit identity includes its aggregation level.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Observations {
    pub(super) run_id: String,
    producer_node: Option<NodeId>,
    producer_port: Option<String>,
    partition: Option<PredictionPartition>,
    fold_id: Option<FoldId>,
    unit: Option<PredictionUnitId>,
    target_name: Option<String>,
}

impl Observations {
    pub(super) fn read(&self, root: &Path, entry: &Value) -> Result<Value> {
        if entry["profile"] != PROFILE {
            return Err("unsupported_observation_profile".into());
        }
        let member = entry["members"]
            .get("observations")
            .ok_or("observations_not_retained")?;
        let mut blocks: Vec<OofAverageBlock> =
            serde_json::from_slice(&super::read_object(root, member)?)?;
        blocks.retain(|block| {
            let p = &block.predictions;
            self.producer_node
                .as_ref()
                .is_none_or(|node| *node == p.producer_node)
                && self
                    .producer_port
                    .as_ref()
                    .is_none_or(|port| Some(port) == p.producer_port.as_ref())
                && self
                    .partition
                    .as_ref()
                    .is_none_or(|part| *part == p.partition)
                && self
                    .fold_id
                    .as_ref()
                    .is_none_or(|fold| Some(fold) == p.fold_id.as_ref())
                && self
                    .unit
                    .as_ref()
                    .is_none_or(|unit| p.unit_ids.contains(unit))
                && self
                    .target_name
                    .as_ref()
                    .is_none_or(|name| p.target_names.contains(name))
        });
        Ok(json!({
            "run_id":self.run_id, "outcome_fingerprint":entry["outcome_fingerprint"],
            "selected_variant_id":entry["selected_variant_id"],
            "selection_output_id":entry["selection_output_id"], "blocks":blocks
        }))
    }
}

pub(super) fn controllers<'a>(
    execution: &dag_ml_core::ExecutionPlan,
    nodes: impl IntoIterator<Item = &'a dag_ml_core::NodeId>,
) -> Value {
    // Keep host claims separate from DAG's controller identities. No path
    // or launch authority is derived from these immutable declarations.
    let mut controllers = json!({});
    for node in nodes {
        let plan = &execution.node_plans[node];
        controllers[node.as_str()] = json!({
            "controller_id":plan.controller_id, "controller_version":plan.controller_version,
        });
    }
    controllers
}

pub(super) fn import(
    db: &mut Connection,
    root: &Path,
    input: Import,
    expected: Option<i64>,
) -> Result<(i64, Value)> {
    let Import {
        workspace_id: _,
        outcome,
        package,
        training_request,
        mut requirements,
        inventories,
        binding,
    } = input;
    requirements.sort_by(|a, b| a.node.cmp(&b.node));
    let nodes = requirement_nodes(&requirements)?;
    let inventories = inventories
        .map(|items| super::installation::retain(&requirements, items))
        .transpose()?;
    regular_file(&outcome)?;
    regular_file(&package)?;
    let proofs = dag_ml_core::build_training_artifact_facets_from_bytes(
        &fs::read(outcome)?,
        &fs::read(package)?,
    )
    .map_err(|error| format!("invalid_training_pair: {error}"))?
    .context
    .owner_proofs;
    let result = proofs.get("result").ok_or("missing_training_outcome")?;
    let model = proofs.get("model").ok_or("missing_predictor_package")?;
    let score = proofs.get("score").ok_or("missing_score_set")?;
    let outcome = result
        .training_outcome()
        .ok_or("invalid_training_outcome")?;
    let package = model
        .predictor_package()
        .ok_or("invalid_predictor_package")?;
    let run_id = outcome.run_id.as_str();
    identifier(run_id)?;
    if nodes
        != package
            .predictor_node_ids
            .iter()
            .map(|n| n.as_str())
            .collect()
    {
        return Err("predictor_requirements_mismatch".into());
    }

    let binding = binding
        .map(|receipt| receipt.checked(outcome, &requirements))
        .transpose()?;
    let controllers = controllers(&package.effective_plan, &package.predictor_node_ids);
    let mut members = json!({});
    if let Some(path) = training_request {
        regular_file(&path)?;
        // Signed requests must be checked and retained in their original encoding.
        let text = fs::read_to_string(path)?;
        let request = dag_ml_core::TrainingRequest::from_json(&text)?;
        if request.request_fingerprint != outcome.training_request_fingerprint {
            return Err("training_request_mismatch".into());
        }
        let hash = super::digest(text.as_bytes());
        publish(root, text.as_bytes(), &hash)?;
        members["training_request"] =
            json!({"sha256":hash,"schema_version":request.schema_version});
    }
    for (name, proof) in [
        ("outcome", result),
        ("package", model),
        ("score_set", score),
    ] {
        let json = proof.complete_json()?;
        let hash = super::digest(&json);
        publish(root, &json, &hash)?;
        members[name] = json!({"sha256":hash, "content_type":proof.content_type()});
    }
    // Only the selected variant. Preserve DAG order, levels, ports, truth
    // masks and weighted averages without copying fitted state into the view.
    let blocks: Vec<_> = outcome
        .oof_averages
        .iter()
        .chain(&outcome.ensemble_averages)
        .collect();
    let bytes = serde_json::to_vec(&blocks)?;
    let hash = super::digest(&bytes);
    publish(root, &bytes, &hash)?;
    members["observations"] =
        json!({"sha256":hash,"content_type":"nirs4all.selected-observations.v1"});
    let mut entry = json!({
        "run_id": run_id, "profile": PROFILE, "sha256": members["package"]["sha256"],
        "members": members, "outcome_id": outcome.outcome_id,
        "package_id": package.package_id, "package_fingerprint": package.package_fingerprint,
        "outcome_fingerprint": outcome.outcome_fingerprint,
        "training_request_fingerprint": outcome.training_request_fingerprint,
        "selected_variant_id": outcome.selected_variant_id,
        "selection_output_id": outcome.selection_output_id,
        "predictor_node_ids": package.predictor_node_ids, "controllers": controllers,
        "requirements": requirements, "prediction": "unavailable_controller"
    });
    if let Some(items) = inventories {
        entry["inventories"] = items;
    }
    if let Some(receipt) = binding {
        entry["binding"] = receipt;
    }
    let revision = insert(db, root, run_id, "run", entry.clone(), expected)?;
    Ok((revision, entry))
}

/// Transfer one retained run without loading either DAG root or a controller.
pub(super) fn export(root: &Path, entry: &Value, destination: &Path) -> Result<()> {
    if entry["profile"] != PROFILE {
        return Err("unsupported_run_profile".into());
    }
    let members = &entry["members"];
    if reference(entry)? != reference(&members["package"])? {
        return Err("invalid_reference".into());
    }
    outside_workspace(root, destination)?;
    let parent = parent_directory(destination);
    let stage = tempfile::tempdir_in(parent)?;
    let optional = ["training_request", "observations"]
        .into_iter()
        .filter(|name| members.get(*name).is_some());
    for name in ["outcome", "package", "score_set"]
        .into_iter()
        .chain(optional)
    {
        let hash = reference(&members[name])?;
        let source = root.join("objects").join(hash);
        regular_file(&source)?;
        copy_verified(
            &source,
            &stage.path().join(format!("{name}.json")),
            hash,
            false,
        )?;
    }
    let receipt = fs::File::create(stage.path().join("receipt.json"))?;
    serde_json::to_writer(&receipt, entry)?;
    receipt.sync_all()?;
    drop(receipt);
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), destination)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_workspace::{bind_training, digest, execute, runtime_inventory, SCHEMA};

    #[test]
    fn checked_binding_precedes_publication_and_survives_export() {
        let pair = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/methods/artifact_facets/native_role");
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("project");
        let call = |op: Value| {
            execute(
                &root,
                &json!({"schema":SCHEMA,"operation":op}).to_string(),
                None,
            )
        };
        call(json!({"name":"create","project_id":"history"})).unwrap();
        let local = temp.path().join("inert");
        fs::write(&local, b"not executable").unwrap();
        let installation = json!({"runtime":"fixture","executable":local,
            "components":[{"id":"lib","path":local}]});
        let measured = runtime_inventory(&installation.to_string()).unwrap();
        let requirements = json!([{"node":"model:base", "runtime":"fixture",
                                   "lock_sha256":measured["lock_sha256"]}]);
        let binding = bind_training(
            &fs::read_to_string(pair.join("source_training_request.json")).unwrap(),
            &json!({"schema":"nirs4all.runtime-bind-training.v1",
                    "requirements":requirements,"installations":[installation]})
            .to_string(),
        )
        .unwrap();
        assert_eq!(binding["inventories"], json!([measured]));
        fs::remove_file(local).unwrap();
        let request = pair.join("source_training_request.json");
        let op = json!({"name":"import_training","binding":binding,"requirements":requirements,
            "training_request":request,
            "outcome":pair.join("training_outcome.json"),"package":pair.join("predictor_package.json")});
        let other = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "tests/fixtures/methods/examples/fixtures/training/training_request_refit.v1.json",
        );
        let mut unrelated = op.clone();
        unrelated["training_request"] = json!(other);
        assert_eq!(
            call(unrelated).unwrap_err().to_string(),
            "training_request_mismatch"
        );
        let mut changed: Value = serde_json::from_slice(&fs::read(&request).unwrap()).unwrap();
        changed["request_id"] = json!("changed");
        let altered = temp.path().join("altered.json");
        fs::write(&altered, changed.to_string()).unwrap();
        unrelated = op.clone();
        unrelated["training_request"] = json!(altered);
        assert!(call(unrelated)
            .unwrap_err()
            .to_string()
            .contains("fingerprint"));
        for (field, changed, reason) in [
            (
                "/requirements/0/lock_sha256",
                json!("a".repeat(64)),
                "predictor_requirements_mismatch",
            ),
            (
                "/binding/schema",
                json!("unknown"),
                "unsupported_training_bindings",
            ),
            (
                "/binding/training_request_fingerprint",
                json!("b".repeat(64)),
                "training_binding_mismatch",
            ),
            (
                "/binding/controllers/model:base/controller_version",
                json!("changed"),
                "training_binding_mismatch",
            ),
            (
                "/binding/predictor_node_ids",
                json!([]),
                "training_binding_mismatch",
            ),
            (
                "/binding/installation_indices/model:base",
                json!(1),
                "training_binding_mismatch",
            ),
            (
                "/binding/inventories/0/lock/executable",
                json!("/bin/program"),
                "runtime_inventory_mismatch",
            ),
        ] {
            let mut bad = op.clone();
            *bad.pointer_mut(field).unwrap() = changed;
            assert_eq!(call(bad).unwrap_err().to_string(), reason, "{field}");
        }
        let mut bad = op.clone();
        bad["binding"]["installations"] = json!([installation]);
        assert!(call(bad).is_err());
        assert_eq!(fs::read_dir(root.join("objects")).unwrap().count(), 0);
        let entry = call(op).unwrap()["result"].clone();
        assert_eq!(entry["binding"], binding);
        assert!(!entry.to_string().contains(temp.path().to_str().unwrap()));
        let target = temp.path().join("exported");
        call(json!({"name":"export_training","run_id":entry["run_id"],"destination":target}))
            .unwrap();
        let receipt: Value =
            serde_json::from_slice(&fs::read(target.join("receipt.json")).unwrap()).unwrap();
        assert_eq!(receipt, entry);
        assert_eq!(
            fs::read(target.join("training_request.json")).unwrap(),
            fs::read(request).unwrap()
        );
    }

    #[test]
    fn export_training_round_trips_one_run_with_its_path_free_inventory() {
        let pair = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/methods/multi_output_target_claims/explain");
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        let fresh = temp.path().join("fresh");
        let target = temp.path().join("transfer");
        let call = |root: &Path, op: Value| {
            execute(
                root,
                &json!({"schema":SCHEMA,"operation":op}).to_string(),
                None,
            )
            .unwrap()
        };
        for (root, id) in [(&source, "first"), (&fresh, "second")] {
            call(root, json!({"name":"create","project_id":id}));
        }
        let executable = temp.path().join("interpreter");
        fs::write(&executable, b"inert fixture").unwrap();
        let inventory = runtime_inventory(
            &json!({
                "runtime":"fixture","executable":executable,
                "components":[{"id":"fixture","path":pair}]
            })
            .to_string(),
        )
        .unwrap();
        let requirements = ["model:base", "model:second", "transform:snv"].map(
            |node| json!({"node":node,"runtime":"fixture","lock_sha256":inventory["lock_sha256"]}),
        );
        let import = |dir: &Path, metadata: &Value| {
            json!({
                "name":"import_training","outcome":dir.join("outcome.json"),"package":dir.join("package.json"),
                "requirements":metadata["requirements"],"inventories":metadata["inventories"]
            })
        };
        let metadata = json!({"requirements":requirements,"inventories":[inventory]});
        let original = call(&source, import(&pair, &metadata));
        fs::remove_file(executable).unwrap();
        let entry = &original["result"];
        let export = |destination: &Path, revision: i64| {
            execute(&source, &json!({
                "schema":SCHEMA,"read_only":true,"expected_revision":revision,
                "operation":{"name":"export_training","run_id":entry["run_id"],"destination":destination}
            }).to_string(), None)
        };
        assert_eq!(
            export(&target, 0).unwrap_err().to_string(),
            "revision_conflict"
        );
        assert!(!target.exists());
        assert_eq!(
            export(&source.join("inside"), 1).unwrap_err().to_string(),
            "inside_workspace"
        );
        assert_eq!(export(&target, 1).unwrap(), original);
        assert!(export(&target, 1).is_err());
        assert_eq!(fs::read_dir(&target).unwrap().count(), 5);
        let receipt: Value =
            serde_json::from_slice(&fs::read(target.join("receipt.json")).unwrap()).unwrap();
        assert_eq!(&receipt, entry);
        assert_eq!(receipt["inventories"], metadata["inventories"]);
        assert!(!receipt.to_string().contains(temp.path().to_str().unwrap()));
        for name in ["outcome.json", "package.json"] {
            assert_eq!(
                fs::read(target.join(name)).unwrap(),
                fs::read(pair.join(name)).unwrap()
            );
        }
        let transferred = call(&fresh, import(&target, &receipt));
        assert_eq!(transferred["result"], receipt);
        let scores = fs::read(target.join("score_set.json")).unwrap();
        assert_eq!(digest(&scores), receipt["members"]["score_set"]["sha256"]);
        let query = call(&fresh, json!({"name":"query","run_id":receipt["run_id"]}));
        assert_eq!(
            query["result"]["score_set"],
            serde_json::from_slice::<Value>(&scores).unwrap()
        );

        let blocks = fs::read(target.join("observations.json")).unwrap();
        assert_eq!(
            digest(&blocks),
            receipt["members"]["observations"]["sha256"]
        );
        for name in ["outcome", "package", "score_set", "observations"] {
            let hash = receipt["members"][name]["sha256"].as_str().unwrap();
            let object = source.join("objects").join(hash);
            fs::write(&object, b"damaged").unwrap();
            let refused = temp.path().join(name);
            assert_eq!(
                export(&refused, 1).unwrap_err().to_string(),
                "object_integrity"
            );
            assert!(!refused.exists());
            fs::copy(target.join(format!("{name}.json")), object).unwrap();
        }
    }

    #[test]
    fn retain_exact_dag_roots_and_query_scores_alone() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/methods");
        let pair = fixtures.join("multi_output_target_claims/explain");
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("project");
        let call = |op: Value| {
            execute(
                &root,
                &json!({"schema":SCHEMA,"operation":op}).to_string(),
                None,
            )
        };
        let project = call(json!({"name":"create","project_id":"history"})).unwrap();
        let requirement =
            |node| json!({"node":node,"runtime":"fixture","lock_sha256":"a".repeat(64)});
        let mut op = json!({
            "name":"import_training","outcome":pair.join("outcome.json"),"package":pair.join("package.json"),
            "requirements":[requirement("model:base"), requirement("model:second")]
        });
        let refused = |op| call(op).unwrap_err().to_string();
        assert_eq!(refused(op.clone()), "predictor_requirements_mismatch");
        op["requirements"]
            .as_array_mut()
            .unwrap()
            .push(requirement("transform:snv"));
        let mut bad = op.clone();
        bad["package"] = json!(fixtures.join("artifact_facets/native_role/predictor_package.json"));
        assert!(refused(bad).contains("invalid_training_pair"));
        let mut bad = op.clone();
        bad["requirements"][2] = requirement("model:base");
        assert_eq!(refused(bad), "invalid_requirement");

        let mut wrong = op.clone();
        wrong["workspace_id"] = json!("another-project");
        assert_eq!(refused(wrong.clone()), "workspace_identity_mismatch");
        wrong["workspace_id"] = Value::Null;
        assert!(call(wrong).is_err());
        assert_eq!(call(json!({"name":"identity"})).unwrap()["revision"], 0);
        op["workspace_id"] = project["workspace_id"].clone();
        let reply = call(op.clone()).unwrap();
        assert_eq!(reply["revision"], 1);
        let stale = json!({"schema":SCHEMA,"operation":op,"expected_revision":0});
        assert_eq!(
            execute(&root, &stale.to_string(), None)
                .unwrap_err()
                .to_string(),
            "revision_conflict"
        );
        op["requirements"].as_array_mut().unwrap().reverse();
        assert_eq!(call(op.clone()).unwrap(), reply);
        op["requirements"][0]["runtime"] = json!("changed");
        assert_eq!(refused(op), "identity_conflict");
        let entry = &reply["result"];
        let run = "run:probe.models-shared";
        assert_eq!(entry["run_id"], run);
        assert_eq!(
            call(json!({"name":"list"})).unwrap()["result"]["runs"],
            json!([entry])
        );
        assert_eq!(
            refused(json!({"name":"predict","artifact_id":run,"prediction_id":"p","dataset":{}})),
            "unavailable_controller"
        );
        let backup = temp.path().join("backup");
        call(json!({"name":"backup","destination":backup})).unwrap();
        let object = |name: &str| {
            root.join("objects")
                .join(entry["members"][name]["sha256"].as_str().unwrap())
        };
        for name in ["outcome", "package"] {
            let hash = entry["members"][name]["sha256"].as_str().unwrap();
            assert_eq!(
                fs::read(backup.join("objects").join(hash)).unwrap(),
                fs::read(pair.join(format!("{name}.json"))).unwrap()
            );
        }
        let target = temp.path().join("exported");
        let export = json!({"name":"export_run","run_id":run,"destination":target});
        call(export.clone()).unwrap();
        assert_eq!(
            fs::read(&target).unwrap(),
            fs::read(pair.join("package.json")).unwrap()
        );
        fs::remove_file(&target).unwrap();
        fs::write(object("package"), b"damaged").unwrap();
        assert_eq!(refused(export), "object_integrity");
        assert!(!target.exists());
        fs::remove_file(object("outcome")).unwrap();
        let outcome: Value =
            serde_json::from_slice(&fs::read(pair.join("outcome.json")).unwrap()).unwrap();
        let query = json!({"name":"query","run_id":run});
        let result = call(query.clone()).unwrap();
        for field in [
            "score_set",
            "selection_output_id",
            "selected_variant_id",
            "outcome_fingerprint",
        ] {
            assert_eq!(result["result"][field], outcome[field]);
        }
        let controller = &outcome["effective_plan"]["node_plans"]["model:base"];
        assert_eq!(
            entry["controllers"]["model:base"]["controller_id"],
            controller["controller_id"]
        );
        assert_eq!(
            entry["controllers"]["model:base"]["controller_version"],
            controller["controller_version"]
        );
        // Neither the damaged package nor the absent outcome can be read.
        let mut observations = json!({"name":"query_observations","run_id":run,
            "partition":"validation","producer_node":"model:base","fold_id":"avg",
            "unit":{"level":"sample","id":"sample:1"},"target_name":"protein"});
        let view = call(observations.clone()).unwrap();
        let data = &view["result"];
        assert_eq!(data["blocks"], json!([outcome["oof_averages"][0]]));
        assert_eq!(data["selected_variant_id"], outcome["selected_variant_id"]);
        assert_eq!(data["outcome_fingerprint"], outcome["outcome_fingerprint"]);
        observations["unit"]["level"] = json!("group");
        assert_eq!(
            call(observations.clone()).unwrap()["result"]["blocks"],
            json!([])
        );
        fs::write(object("observations"), b"damaged").unwrap();
        assert_eq!(refused(observations), "object_integrity");
        assert_eq!(call(query.clone()).unwrap(), result);
        fs::write(object("score_set"), b"damaged").unwrap();
        assert_eq!(refused(query), "object_integrity");
    }
}
