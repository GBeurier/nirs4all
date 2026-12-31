//! Explicit, read-only measurement of host-selected local components.
//! Paths never come from the catalog and no executable is invoked.
use super::{digest, identifier, is_digest, Requirement, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Installation {
    runtime: String,
    executable: PathBuf,
    /// Readable release of the runtime, such as `Python 3.12.4`.
    version: Option<String>,
    components: Vec<Component>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Component {
    id: String,
    path: PathBuf,
    /// Readable release that supplies the component, such as `numpy 2.4.6`.
    version: Option<String>,
}

fn local_root(path: &Path) -> Result<PathBuf> {
    if !path.is_absolute() {
        return Err("absolute_component_path_required".into());
    }
    Ok(path.canonicalize()?)
}

// Length-prefixed UTF-8 child names and fixed-width child digests make
// the sorted tree unambiguous. Distinguish files from empty directories.
fn measure(path: &Path) -> Result<sha2::digest::Output<Sha256>> {
    let kind = path.symlink_metadata()?.file_type();
    let mut hash = Sha256::new();
    if kind.is_file() {
        hash.update(b"file\0");
        std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    } else if kind.is_dir() {
        hash.update(b"directory\0");
        let mut children = BTreeMap::new();
        for entry in path.read_dir()? {
            let item = entry?;
            let name = item
                .file_name()
                .into_string()
                .map_err(|_| "non_utf8_component_name")?;
            children.insert(name, item.path());
        }
        for (name, child) in children {
            hash.update((name.len() as u64).to_be_bytes());
            hash.update(name.as_bytes());
            hash.update(measure(&child)?);
        }
    } else {
        return Err("unsupported_component_entry".into());
    }
    Ok(hash.finalize())
}

fn fingerprint(path: &Path) -> Result<String> {
    Ok(format!("{:x}", measure(path)?))
}

const SCHEMA: &str = "nirs4all.local-inventory.v1";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Inventory {
    lock: Lock,
    lock_sha256: String,
    /// Releases that the host declared, by component ID. The runtime name
    /// stands for the executable. The lock covers content only.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    versions: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolution: Option<super::resolution::Resolution>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Lock {
    schema: String,
    os: String,
    arch: String,
    runtime: String,
    executable: String,
    components: BTreeMap<String, String>,
}

fn lock_digest(lock: &Lock) -> Result<String> {
    let mut value = serde_json::to_value(lock)?;
    // The digest must be independent of serde_json feature unification.
    value.sort_all_objects();
    Ok(digest(&serde_json::to_vec(&value)?))
}

/// Keep exactly one path-free inventory per declared runtime and digest.
/// Inspection must work on a machine with a different OS and architecture.
pub(super) fn retain<'a>(
    requirements: impl IntoIterator<Item = &'a Requirement>,
    mut inventories: Vec<Inventory>,
) -> Result<Value> {
    let mut wanted: BTreeSet<_> = requirements
        .into_iter()
        .map(|r| (r.runtime.clone(), r.lock_sha256.clone()))
        .collect();
    if wanted.len() != inventories.len() {
        return Err("runtime_installation_coverage".into());
    }
    for inventory in &inventories {
        let lock = &inventory.lock;
        if let Some(resolution) = &inventory.resolution {
            resolution.validate(&lock.runtime, &inventory.lock_sha256)?;
        }
        inventory.validate_lock()?;
        if !wanted.remove(&(lock.runtime.clone(), inventory.lock_sha256.clone())) {
            return Err("runtime_inventory_mismatch".into());
        }
    }
    inventories.sort_by(|a, b| a.lock_sha256.cmp(&b.lock_sha256));
    Ok(serde_json::to_value(inventories)?)
}

impl Inventory {
    fn validate_lock(&self) -> Result<()> {
        let lock = &self.lock;
        identifier(&lock.os)?;
        identifier(&lock.arch)?;
        if lock.schema != SCHEMA
            || !is_digest(&lock.executable)
            || lock.components.is_empty()
            || lock
                .components
                .iter()
                .any(|(id, hash)| identifier(id).is_err() || !is_digest(hash))
            || self.lock_sha256 != lock_digest(lock)?
            || self.versions.iter().any(|(id, version)| {
                version.is_empty() || (*id != lock.runtime && !lock.components.contains_key(id))
            })
        {
            return Err("runtime_inventory_mismatch".into());
        }
        Ok(())
    }
}

impl Installation {
    pub(super) fn inventory(self) -> Result<Value> {
        Ok(serde_json::to_value(self.measure_inventory()?)?)
    }

    fn measure_inventory(self) -> Result<Inventory> {
        let versions = self
            .components
            .iter()
            .map(|component| (&component.id, &component.version))
            .chain([(&self.runtime, &self.version)])
            .filter_map(|(id, version)| Some((id.clone(), version.clone()?)))
            .collect();
        let lock = self.measure_lock()?;
        let lock_sha256 = lock_digest(&lock)?;
        Ok(Inventory {
            lock,
            lock_sha256,
            versions,
            resolution: None,
        })
    }

    fn measure_lock(self) -> Result<Lock> {
        identifier(&self.runtime)?;
        let executable = local_root(&self.executable)?;
        if !executable.is_file() || self.components.is_empty() {
            return Err("incomplete_runtime_installation".into());
        }
        let mut components = BTreeMap::new();
        for component in self.components {
            identifier(&component.id)?;
            if components
                .insert(component.id, fingerprint(&local_root(&component.path)?)?)
                .is_some()
            {
                return Err("duplicate_runtime_component".into());
            }
        }
        Ok(Lock {
            schema: SCHEMA.into(),
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            runtime: self.runtime,
            executable: fingerprint(&executable)?,
            components,
        })
    }
}

type Groups = BTreeMap<(String, String), Vec<String>>;

fn groups(entry: &Value) -> Result<Groups> {
    if entry["profile"] != super::training::PROFILE
        && !(entry["profile"] == super::experiment::PROFILE && entry.get("host_refit").is_some())
    {
        return Err("unsupported_runtime_profile".into());
    }
    let requirements: Vec<Requirement> = serde_json::from_value(entry["requirements"].clone())?;
    group_requirements(&requirements, &entry["controllers"])
}

fn group_requirements(requirements: &[Requirement], controllers: &Value) -> Result<Groups> {
    let mut wanted = BTreeMap::<_, Vec<_>>::new();
    let mut bindings = BTreeMap::new();
    for requirement in requirements {
        let controller = controllers[&requirement.node]["controller_id"]
            .as_str()
            .ok_or("missing_controller_binding")?;
        let key = (requirement.runtime.clone(), requirement.lock_sha256.clone());
        if bindings
            .insert(controller, key.clone())
            .is_some_and(|prior| prior != key)
        {
            return Err("conflicting_controller_installations".into());
        }
        wanted
            .entry(key)
            .or_default()
            .push(requirement.node.clone());
    }
    if wanted.is_empty() {
        return Err("runtime_installation_coverage".into());
    }
    Ok(wanted)
}

/// Group the immutable predictor requirements without touching any local
/// installation. A retained resolution alone cannot prove availability.
pub(super) fn plan(entry: &Value) -> Result<Value> {
    let inventories = entry["inventories"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|inv| {
            Ok((
                inv["lock_sha256"]
                    .as_str()
                    .ok_or("runtime_inventory_mismatch")?,
                inv,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut targets = Vec::new();
    for ((runtime, hash), nodes) in groups(entry)? {
        let inventory = inventories
            .get(hash.as_str())
            .copied()
            .unwrap_or(&Value::Null);
        let lock = &inventory["lock"];
        let resolution = &inventory["resolution"];
        let status = if !lock.is_null()
            && (lock["os"] != std::env::consts::OS || lock["arch"] != std::env::consts::ARCH)
        {
            "incompatible_target"
        } else if resolution.is_null() {
            "attachment_required"
        } else if (runtime == "python" && cfg!(unix))
            || (runtime == "r" && cfg!(target_os = "linux"))
        {
            "approval_required"
        } else {
            "unsupported_provider"
        };
        targets.push(json!({"nodes":nodes, "runtime":runtime,"lock_sha256":hash,
            "os":lock["os"],"arch":lock["arch"],"status":status,"resolution":resolution}));
    }
    Ok(
        json!({"run_id":entry["run_id"], "package_sha256":entry["sha256"],
              "controllers":entry["controllers"], "targets":targets}),
    )
}

type Indices = BTreeMap<String, usize>;

fn assign(mut wanted: Groups, inventories: &[Inventory]) -> Result<Indices> {
    if inventories.len() != wanted.len() {
        return Err("runtime_installation_coverage".into());
    }
    let mut installation_indices = BTreeMap::new();
    for (index, inventory) in inventories.iter().enumerate() {
        let nodes = wanted
            .remove(&(
                inventory.lock.runtime.clone(),
                inventory.lock_sha256.clone(),
            ))
            .ok_or("runtime_inventory_mismatch")?;
        for node in nodes {
            installation_indices.insert(node, index);
        }
    }
    Ok(installation_indices)
}

fn measure_all(wanted: &Groups, installations: Vec<Installation>) -> Result<Vec<Inventory>> {
    if installations.len() != wanted.len() {
        return Err("runtime_installation_coverage".into());
    }
    installations
        .into_iter()
        .map(Installation::measure_inventory)
        .collect()
}

/// Name each component whose content or declared release differs.
fn changes(trained: &Inventory, installed: &Inventory) -> Vec<Value> {
    let mut parts = BTreeMap::<&str, [Option<&str>; 2]>::new();
    for (side, lock) in [&trained.lock, &installed.lock].into_iter().enumerate() {
        for (id, hash) in &lock.components {
            parts.entry(id.as_str()).or_default()[side] = Some(hash.as_str());
        }
        parts.entry(lock.runtime.as_str()).or_default()[side] = Some(lock.executable.as_str());
    }
    let platform = |lock: &Lock| format!("{} {}", lock.os, lock.arch);
    let [old, new] = [platform(&trained.lock), platform(&installed.lock)];
    let mut found = Vec::new();
    if old != new {
        found.push(json!({"id":"platform","status":"changed","trained":old,"installed":new}));
    }
    for (id, content) in parts {
        let [old, new] = [trained, installed].map(|inventory| inventory.versions.get(id));
        let status = match content {
            [Some(a), Some(b)] if a == b && old == new => continue,
            [Some(_), Some(_)] => "changed",
            [Some(_), None] => "missing",
            _ => "added",
        };
        found.push(json!({"id":id,"status":status,"trained":old,"installed":new}));
    }
    found
}

/// Match the installations of the caller to the ones that trained the run.
/// With `report_changes`, an installation of the same runtime with other
/// content is listed instead of refused. The caller decides about it.
pub(super) fn verify(
    entry: &Value,
    installations: Vec<Installation>,
    report_changes: bool,
) -> Result<Value> {
    let wanted = groups(entry)?;
    let mut inventories = measure_all(&wanted, installations)?;
    let mut changed = Vec::new();
    if report_changes {
        let exact: BTreeSet<_> = inventories.iter().map(|i| i.lock_sha256.clone()).collect();
        let retained: Option<Vec<Inventory>> =
            serde_json::from_value(entry["inventories"].clone())?;
        let retained = retained.unwrap_or_default();
        for installed in &mut inventories {
            let runtime = &installed.lock.runtime;
            let same = wanted.contains_key(&(runtime.clone(), installed.lock_sha256.clone()));
            let mut candidates = retained.iter().filter(|i| {
                if same {
                    i.lock_sha256 == installed.lock_sha256
                } else {
                    i.lock.runtime == *runtime && !exact.contains(&i.lock_sha256)
                }
            });
            let trained = match (candidates.next(), candidates.next()) {
                (Some(trained), None) => trained,
                (None, _) if same => continue,
                _ => return Err("runtime_inventory_mismatch".into()),
            };
            changed.extend(changes(trained, installed));
            installed.lock_sha256 = trained.lock_sha256.clone();
        }
    }
    let mut receipt = json!({"run_id":entry["run_id"], "package_sha256":entry["sha256"],
        "requirements":entry["requirements"], "controllers":entry["controllers"],
        "installation_indices":assign(wanted, &inventories)?});
    if report_changes {
        receipt["changes"] = json!(changed);
    }
    Ok(receipt)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingBindings {
    schema: String,
    requirements: Vec<Requirement>,
    installations: Vec<Installation>,
}

const BINDING_SCHEMA: &str = "nirs4all.training-bindings.v1";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Controller {
    controller_id: String,
    controller_version: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TrainingBinding {
    schema: String,
    training_request_fingerprint: String,
    controllers: BTreeMap<String, Controller>,
    requirements: Vec<Requirement>,
    predictor_node_ids: Vec<String>,
    installation_indices: Indices,
    inventories: Vec<Inventory>,
}

impl TrainingBinding {
    /// Check host declarations against DAG identities. This neither authenticates
    /// the host nor demonstrates that any installation executed the training.
    pub(super) fn checked(
        mut self,
        outcome: &dag_ml_core::TrainingOutcome,
        predictors: &[Requirement],
    ) -> Result<Value> {
        if self.schema != BINDING_SCHEMA {
            return Err("unsupported_training_bindings".into());
        }
        let plan = &outcome.effective_plan;
        let controllers = super::training::controllers(plan, plan.node_plans.keys());
        if self.training_request_fingerprint != outcome.training_request_fingerprint
            || serde_json::to_value(&self.controllers)? != controllers
            || !self
                .predictor_node_ids
                .iter()
                .eq(predictors.iter().map(|r| &r.node))
        {
            return Err("training_binding_mismatch".into());
        }
        self.requirements.sort_by(|a, b| a.node.cmp(&b.node));
        let nodes = super::requirement_nodes(&self.requirements)?;
        if !nodes
            .iter()
            .copied()
            .eq(plan.node_plans.keys().map(|id| id.as_str()))
        {
            return Err("training_requirements_mismatch".into());
        }
        let bound = self
            .requirements
            .iter()
            .filter(|r| self.predictor_node_ids.binary_search(&r.node).is_ok());
        if !bound.eq(predictors) {
            return Err("predictor_requirements_mismatch".into());
        }
        for inventory in &self.inventories {
            // Pre-training measurements never contain provider instructions.
            if inventory.resolution.is_some() {
                return Err("training_binding_mismatch".into());
            }
            inventory.validate_lock()?;
        }
        let wanted = group_requirements(&self.requirements, &controllers)?;
        if self.installation_indices != assign(wanted, &self.inventories)? {
            return Err("training_binding_mismatch".into());
        }
        Ok(serde_json::to_value(self)?)
    }
}

/// Bind every training node, including nodes absent from the fitted predictor.
/// The caller supplies both the path-free requirements and the trusted local
/// candidates. Only DAG may interpret and validate the original request bytes.
pub fn bind_training(request: &str, input: &str) -> Result<Value> {
    let mut bindings: TrainingBindings = serde_json::from_str(input)?;
    if bindings.schema != "nirs4all.runtime-bind-training.v1" {
        return Err("unsupported_training_bindings".into());
    }
    let projection = dag_ml_core::TrainingRequest::from_json(request)?.project()?;
    bindings.requirements.sort_by(|a, b| a.node.cmp(&b.node));
    let nodes = super::requirement_nodes(&bindings.requirements)?;
    let planned = &projection.plan.node_plans;
    if !nodes
        .iter()
        .copied()
        .eq(planned.keys().map(|id| id.as_str()))
    {
        return Err("training_requirements_mismatch".into());
    }
    let controllers = super::training::controllers(&projection.plan, planned.keys());
    let groups = group_requirements(&bindings.requirements, &controllers)?;
    let inventories = measure_all(&groups, bindings.installations)?;
    let installation_indices = assign(groups, &inventories)?;
    Ok(json!({
        "schema":BINDING_SCHEMA,
        "training_request_fingerprint":projection.request_fingerprint,
        "controllers":controllers, "requirements":bindings.requirements,
        "predictor_node_ids":projection.predictor_node_ids,
        "installation_indices":installation_indices,
        "inventories":inventories,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_inventory_order_defines_training_indices() {
        let temp = tempfile::tempdir().unwrap();
        let executable = temp.path().join("interpreter");
        fs::write(&executable, b"must not execute").unwrap();
        let candidates = ["transform:snv", "model:base"].map(|node| {
            let file = temp.path().join(node.split_once(':').unwrap().1);
            fs::write(&file, node).unwrap();
            json!({"runtime":"fixture","executable":executable,"components":[{"id":"lib","path":file}]})
        });
        let inventories = candidates
            .each_ref()
            .map(|spec| super::super::runtime_inventory(&spec.to_string()).unwrap());
        let requirements = ["transform:snv", "model:base"].into_iter().zip(&inventories)
            .map(|(node, item)| json!({"node":node,"runtime":"fixture","lock_sha256":item["lock_sha256"]}))
            .collect::<Vec<_>>();
        let request = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "tests/fixtures/methods/examples/fixtures/training/training_request_refit.v1.json",
        );
        let request = fs::read_to_string(request).unwrap();
        let input = json!({"schema":"nirs4all.runtime-bind-training.v1",
            "requirements":requirements, "installations":candidates});
        let first = bind_training(&request, &input.to_string()).unwrap();
        assert_eq!(
            first["installation_indices"],
            json!({"model:base":1,"transform:snv":0})
        );
        assert_eq!(first["inventories"], json!(inventories));
        let mut reversed = input.clone();
        reversed["installations"].as_array_mut().unwrap().reverse();
        let second = bind_training(&request, &reversed.to_string()).unwrap();
        assert_eq!(
            second["installation_indices"],
            json!({"model:base":0,"transform:snv":1})
        );
        assert_eq!(
            second["inventories"],
            json!([inventories[1], inventories[0]])
        );
        assert_eq!(first["schema"], "nirs4all.training-bindings.v1");
        assert_eq!(
            first["requirements"],
            json!([requirements[1], requirements[0]])
        );
        assert_eq!(
            first["controllers"]["model:base"]["controller_id"],
            "controller:model.mock"
        );
        assert!(!first.to_string().contains(temp.path().to_str().unwrap()));
        let mut source: Value = serde_json::from_str(&request).unwrap();
        assert_eq!(
            first["training_request_fingerprint"],
            source["request_fingerprint"]
        );
        let mut reordered = first;
        reordered["installation_indices"] = second["installation_indices"].clone();
        reordered["inventories"] = second["inventories"].clone();
        assert_eq!(reordered, second);

        for (field, value, reason) in [
            ("schema", json!("unknown"), "unsupported_training_bindings"),
            (
                "requirements",
                json!([requirements[1]]),
                "training_requirements_mismatch",
            ),
            (
                "requirements",
                json!([requirements[0], requirements[0]]),
                "invalid_requirement",
            ),
            (
                "installations",
                json!([candidates[1]]),
                "runtime_installation_coverage",
            ),
            (
                "installations",
                json!([candidates[0], candidates[0]]),
                "runtime_inventory_mismatch",
            ),
        ] {
            let mut bad = input.clone();
            bad[field] = value;
            assert_eq!(
                bind_training(&request, &bad.to_string())
                    .unwrap_err()
                    .to_string(),
                reason
            );
        }
        source["request_id"] = json!("changed");
        assert!(bind_training(&source.to_string(), &input.to_string())
            .unwrap_err()
            .to_string()
            .contains("fingerprint"));
        fs::write(executable, b"changed").unwrap();
        assert_eq!(
            bind_training(&request, &input.to_string())
                .unwrap_err()
                .to_string(),
            "runtime_inventory_mismatch"
        );
    }

    #[test]
    fn verify_local_components_without_running_them() {
        let root = tempfile::tempdir().unwrap();
        let binary = root.path().join("interpreter");
        fs::write(&binary, b"inert fixture").unwrap();
        let library = root.path().join("library");
        fs::create_dir(&library).unwrap();
        fs::write(library.join("module"), b"one").unwrap();
        let spec = json!({"runtime":"example","executable":binary,
                          "components":[{"id":"lib","path":library}]});
        let installation = || serde_json::from_value::<Installation>(spec.clone()).unwrap();
        let inventory = installation().inventory().unwrap();
        assert!(!inventory
            .to_string()
            .contains(root.path().to_str().unwrap()));
        let mut entry = json!({"profile":super::super::training::PROFILE,
            "controllers":{"a":{"controller_id":"one"},"b":{"controller_id":"one"}},
            "requirements":[{"node":"a","runtime":"example","lock_sha256":inventory["lock_sha256"]},
                            {"node":"b","runtime":"example","lock_sha256":inventory["lock_sha256"]}]});
        assert!(verify(&entry, vec![installation()], false).is_ok());
        assert!(verify(&entry, vec![], false).is_err());
        fs::write(library.join("module"), b"two").unwrap();
        assert_eq!(
            verify(&entry, vec![installation()], false)
                .unwrap_err()
                .to_string(),
            "runtime_inventory_mismatch"
        );
        entry["requirements"][1]["lock_sha256"] = json!("a".repeat(64));
        assert_eq!(
            verify(&entry, vec![installation()], false)
                .unwrap_err()
                .to_string(),
            "conflicting_controller_installations"
        );
        let first = root.path().join("first");
        fs::create_dir(&first).unwrap();
        fs::write(first.join("module"), b"one").unwrap();
        let mut original = spec.clone();
        original["components"][0]["path"] = json!(first);
        entry["controllers"]["b"]["controller_id"] = json!("two");
        entry["requirements"][1]["lock_sha256"] =
            installation().inventory().unwrap()["lock_sha256"].clone();
        let verified = verify(
            &entry,
            vec![installation(), serde_json::from_value(original).unwrap()],
            false,
        )
        .unwrap();
        assert_eq!(verified["installation_indices"], json!({"a":1,"b":0}));
        assert!(verify(&entry, vec![installation(), installation()], false).is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&binary, library.join("redirect")).unwrap();
            assert!(installation().inventory().is_err());
        }
    }

    #[test]
    fn verify_names_what_changed_since_the_training() {
        let root = tempfile::tempdir().unwrap();
        let path = |name: &str, content: &str| {
            let path = root.path().join(name);
            fs::write(&path, content).unwrap();
            path
        };
        let measured = |engine: &str, extra: &str| -> Installation {
            serde_json::from_value(json!({"runtime":"example","version":"Example 3",
                "executable":path("interpreter", "inert fixture"),
                "components":[
                    {"id":"engine","path":path("engine", engine),"version":format!("engine {engine}")},
                    {"id":"same","path":path("same", "one"),"version":"same 1"},
                    {"id":extra,"path":path(extra, "own code")}]}))
            .unwrap()
        };
        let trained = measured("1", "before").inventory().unwrap();
        assert_eq!(trained["versions"]["example"], "Example 3");
        assert_eq!(trained["versions"]["engine"], "engine 1");
        let requirements =
            json!([{"node":"a","runtime":"example","lock_sha256":trained["lock_sha256"]}]);
        let entry = json!({"profile":super::super::training::PROFILE,"requirements":requirements,
            "controllers":{"a":{"controller_id":"one"}},"inventories":[trained]});
        let same = verify(&entry, vec![measured("1", "before")], true).unwrap();
        assert_eq!(same["changes"], json!([]));
        let mut release = measured("1", "before");
        release.components[1].version = Some("same 2".into());
        assert_eq!(
            verify(&entry, vec![release], true).unwrap()["changes"],
            json!([{"id":"same","status":"changed","trained":"same 1","installed":"same 2"}])
        );
        let updated = verify(&entry, vec![measured("2", "after")], true).unwrap();
        assert_eq!(updated["installation_indices"], json!({"a":0}));
        assert_eq!(
            updated["changes"],
            json!([
                {"id":"after","status":"added","trained":null,"installed":null},
                {"id":"before","status":"missing","trained":null,"installed":null},
                {"id":"engine","status":"changed","trained":"engine 1","installed":"engine 2"},
            ])
        );
        // Without the retained inventory, nothing can be named.
        let mut external = entry.clone();
        external.as_object_mut().unwrap().remove("inventories");
        for (entry, report) in [(&entry, false), (&external, true)] {
            assert_eq!(
                verify(entry, vec![measured("2", "after")], report)
                    .unwrap_err()
                    .to_string(),
                "runtime_inventory_mismatch"
            );
        }
    }
}
