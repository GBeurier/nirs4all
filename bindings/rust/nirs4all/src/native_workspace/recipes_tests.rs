use crate::native_workspace::{execute, Result, SCHEMA};
use serde_json::{json, Value};
use std::path::Path;

fn call(root: &Path, operation: Value) -> Result<Value> {
    let request = json!({"schema": SCHEMA, "operation": operation});
    execute(root, &request.to_string(), None)
}

fn refused(root: &Path, operation: Value, reason: &str) {
    let error = call(root, operation.clone()).unwrap_err().to_string();
    assert!(error.contains(reason), "{operation}: {error}");
}

fn create(root: &Path) -> Value {
    call(root, json!({"name": "create", "project_id": "test"})).unwrap()
}

fn save(name: &str, step: &str, category: &str, tags: &[&str]) -> Value {
    json!({"name": "save_recipe", "recipe_id": name, "pipeline": [{"class": step}],
        "category": category, "tags": tags, "description": format!("The step {step}")})
}

fn names(root: &Path, find: Value) -> Vec<String> {
    let mut operation = find;
    operation["name"] = json!("find_recipes");
    let found = call(root, operation).unwrap()["result"].take();
    let found = found.as_array().unwrap().iter();
    found
        .map(|r| r["recipe_id"].as_str().unwrap().into())
        .collect()
}

#[test]
fn a_recipe_is_found_by_its_category_its_tags_and_its_text() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("project");
    create(&root);
    call(&root, save("snv", "n4m:snv", "scatter", &["fast", "nirs"]))?;
    call(&root, save("msc", "n4m:msc", "scatter", &["Reference"]))?;
    let last = call(&root, save("pls.10", "n4m:pls", "model", &["nirs"]))?;
    assert_eq!(last["revision"], 3);

    assert_eq!(names(&root, json!({})), ["snv", "msc", "pls.10"]);
    assert_eq!(names(&root, json!({"category": "scatter"})), ["snv", "msc"]);
    assert_eq!(names(&root, json!({"tags": ["nirs"]})), ["snv", "pls.10"]);
    let either = json!({"tags": ["fast", "Reference"]});
    assert_eq!(names(&root, either), ["snv", "msc"]);
    assert_eq!(names(&root, json!({"text": "refer"})), ["msc"]);
    assert_eq!(names(&root, json!({"text": "STEP N4M:P"})), ["pls.10"]);
    let both = json!({"category": "scatter", "tags": ["nirs"]});
    assert_eq!(names(&root, both), ["snv"]);
    assert!(names(&root, json!({"text": "absent"})).is_empty());

    let read = call(&root, json!({"name": "read_recipe", "recipe_id": "snv"}))?;
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"class": "n4m:snv"}]});
    assert_eq!(read["result"]["pipeline"], recipe);
    // What a workspace gives, another one takes.
    let other = temp.path().join("other");
    create(&other);
    let mut again = read["result"].clone();
    again["name"] = json!("save_recipe");
    assert_eq!(call(&other, again)?["result"], read["result"]);
    Ok(())
}

#[test]
fn a_recipe_is_replaced_and_removed_and_its_name_is_free_again() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("project");
    let archive = temp.path().join("project.n4w");
    create(&root);
    let snv = save("mine", "n4m:snv", "scatter", &[]);
    let mut msc = save("mine", "n4m:msc", "scatter", &[]);
    assert_eq!(call(&root, snv.clone())?["revision"], 1);
    assert_eq!(call(&root, snv.clone())?["revision"], 1);
    refused(&root, msc.clone(), "another recipe `mine`");
    msc["replace"] = json!(true);
    assert_eq!(call(&root, msc)?["revision"], 2);
    let listed = call(&root, json!({"name": "list"}))?["result"].take();
    assert_eq!(listed["recipes"].as_array().unwrap().len(), 1);
    assert_eq!(
        listed["recipes"][0]["pipeline"]["dsl"][0]["class"],
        "n4m:msc"
    );

    let remove = json!({"name": "remove_recipe", "recipe_id": "mine"});
    assert_eq!(call(&root, remove.clone())?["revision"], 3);
    refused(&root, remove, "no recipe `mine`");
    refused(
        &root,
        json!({"name": "read_recipe", "recipe_id": "mine"}),
        "no recipe `mine`",
    );
    assert!(names(&root, json!({})).is_empty());
    // The state before a removal is gone, and a reader that asks for it is told.
    let past = json!({"schema": SCHEMA, "at_revision": 1, "operation": {"name": "list"}});
    let error = execute(&root, &past.to_string(), None).unwrap_err();
    assert_eq!(error.to_string(), "revision_conflict");
    assert_eq!(call(&root, snv)?["revision"], 4);

    call(&root, json!({"name": "pack", "destination": archive}))?;
    let restored = temp.path().join("restored");
    call(&restored, json!({"name": "unpack", "archive": archive}))?;
    assert_eq!(names(&restored, json!({})), ["mine"]);
    Ok(())
}

#[test]
fn a_text_that_is_no_recipe_is_refused() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("project");
    create(&root);
    let given =
        |pipeline: Value| json!({"name": "save_recipe", "recipe_id": "one", "pipeline": pipeline});
    refused(&root, given(json!("snv")), "list of steps");
    refused(
        &root,
        given(json!({"schema": "other", "dsl": []})),
        "list of steps",
    );
    let typo = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [], "refitt": true});
    refused(&root, given(typo), "refitt");
    refused(
        &root,
        json!({"name": "save_recipe", "recipe_id": "one"}),
        "from_run",
    );
    let absent = json!({"name": "save_recipe", "recipe_id": "one", "from_run": "run:1"});
    refused(&root, absent, "no run `run:1`");
    let written = json!({"id": "named", "pipeline": [{"class": "n4m:snv"}]});
    let saved = call(&root, given(written.clone())).unwrap()["result"].take();
    assert_eq!(saved["pipeline"]["dsl"], written);
}

#[test]
fn a_merge_copies_what_is_absent_and_names_what_it_leaves_out() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let (left, right) = (temp.path().join("left"), temp.path().join("right"));
    let source = json!({"name": "merge", "source": right});
    let record = |id: &str, references: Value| {
        json!({"name": "append_record", "profile": "note.v1", "record_id": id,
            "fingerprint": "x", "payload_json": "{}", "references": references})
    };
    create(&left);
    create(&right);
    call(&left, save("both", "n4m:snv", "scatter", &[]))?;
    call(&left, save("taken", "n4m:snv", "scatter", &[]))?;
    call(&left, record("one", json!([])))?;
    call(&right, save("taken", "n4m:msc", "scatter", &[]))?;
    call(&right, save("both", "n4m:snv", "scatter", &[]))?;
    call(&right, save("gone", "n4m:snv", "scatter", &[]))?;
    call(
        &right,
        json!({"name": "remove_recipe", "recipe_id": "gone"}),
    )?;
    call(&right, save("new", "n4m:pls", "model", &[]))?;
    let mut other = record("one", json!([]));
    other["payload_json"] = json!("{\"other\":1}");
    let cited = call(&right, other)?["result"]["sha256"].take();
    let cites = json!([{"kind": "record", "profile": "note.v1", "record_id": "one",
        "sha256": cited}]);
    call(&right, record("two", cites))?;
    call(&right, record("three", json!([])))?;
    let failed = json!({"name": "record_failed_run", "run_id": "run:1", "error": "no memory"});
    call(&right, failed)?;

    let merged = call(&left, source.clone())?;
    assert_eq!(merged["revision"], 6);
    let copied = json!({"recipe": 1, "record": 1, "failed_run": 1});
    assert_eq!(merged["result"]["copied"], copied);
    let left_out = merged["result"]["left_out"].as_array().unwrap();
    let ids: Vec<_> = left_out.iter().map(|entry| &entry["id"]).collect();
    assert_eq!(ids, ["taken", "one", "two"]);
    assert_eq!(names(&left, json!({})), ["both", "taken", "new"]);
    let read = json!({"name": "read_record", "profile": "note.v1", "record_id": "three"});
    assert_eq!(call(&left, read)?["result"]["record_id"], "three");
    call(&left, json!({"name": "verify_objects"}))?;
    // A second merge has nothing to copy.
    let again = call(&left, source)?;
    assert_eq!(
        (&again["revision"], &again["result"]["copied"]),
        (&json!(6), &json!({}))
    );
    refused(
        &left,
        json!({"name": "merge", "source": left}),
        "same workspace",
    );
    Ok(())
}
