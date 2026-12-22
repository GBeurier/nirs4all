//! Page entire native rows. Physical row numbers locate blocks within one
//! immutable result file, never samples or targets across runs.
use super::{digest, experiment, identifier, is_experiment, lookup, Result};
use dag_ml_results::{NativePredictionRow, NativeResultsView};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    run_ids: Vec<String>,
    #[serde(default)]
    filters: Filters,
    limit: usize,
    cursor: Option<Cursor>,
}

#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Filters {
    variant_id: Option<String>,
    model_name: Option<String>,
    partition: Option<String>,
    fold_id: Option<String>,
    refit_context: Option<String>,
    sample_id: Option<String>,
    target_name: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cursor {
    revision: i64,
    run_index: usize,
    row_index: usize,
    sha256: String,
}

#[derive(Serialize)]
struct Page<'a> {
    rows: Vec<Block<'a>>,
    next_cursor: Option<Cursor>,
}

#[derive(Serialize)]
struct Block<'a> {
    run_id: &'a str,
    row_index: usize,
    prediction: NativePredictionRow,
    #[serde(skip_serializing_if = "Option::is_none")]
    classification_axis: Option<Value>,
}

fn check_block(view: &NativeResultsView, row: &NativePredictionRow) -> Result<()> {
    // DAG already validates ID uniqueness, shape products and target width.
    // A one-dimensional block has a single target; preserve its original rank.
    let ids = row
        .sample_ids
        .as_ref()
        .filter(|v| !v.is_empty())
        .ok_or("prediction_sample_ids_required")?;
    if row.variant_id.is_empty() || row.model_name.is_empty() || row.partition.is_empty() {
        return Err("prediction_scope_required".into());
    }
    let mut names = BTreeSet::new();
    if row
        .target_names
        .iter()
        .any(|name| name.is_empty() || !names.insert(name))
    {
        return Err("ambiguous_prediction_targets".into());
    }
    let sample_count = ids.len() as i64;
    let prediction_shape_supported = row.y_pred_shape == [sample_count, row.target_width]
        || (row.target_width == 1 && row.y_pred_shape == [sample_count]);
    if !prediction_shape_supported
        || (!row.y_true.is_empty() && row.y_true_shape != row.y_pred_shape)
        || (!row.weights.is_empty() && row.weights.len() != ids.len())
        || (!row.y_proba.is_empty() && view.classification_axis(row).is_none())
    {
        return Err("unsupported_prediction_shape".into());
    }
    Ok(())
}

impl Filters {
    fn matches(&self, row: &NativePredictionRow) -> bool {
        self.variant_id
            .as_ref()
            .is_none_or(|v| v == &row.variant_id)
            && self
                .model_name
                .as_ref()
                .is_none_or(|v| v == &row.model_name)
            && self.partition.as_ref().is_none_or(|v| v == &row.partition)
            && self.fold_id.as_ref().is_none_or(|v| v == &row.fold_id)
            && self
                .refit_context
                .as_ref()
                .is_none_or(|v| v == &row.refit_context)
            && self
                .sample_id
                .as_ref()
                .is_none_or(|v| row.sample_ids.as_ref().is_some_and(|ids| ids.contains(v)))
            && self
                .target_name
                .as_ref()
                .is_none_or(|v| row.target_names.contains(v))
    }
}

impl Query {
    pub(super) fn page(
        self,
        db: Connection,
        root: &Path,
        workspace: &str,
        revision: i64,
    ) -> Result<Value> {
        if self.limit == 0 {
            return Err("invalid_prediction_limit".into());
        }
        if self.run_ids.is_empty() {
            return Err("prediction_runs_required".into());
        }
        let mut seen = BTreeSet::new();
        let mut entries = Vec::new();
        for id in &self.run_ids {
            identifier(id)?;
            if !seen.insert(id) {
                return Err("duplicate_prediction_run".into());
            }
            let entry = lookup(&db, id, "run")?;
            if !is_experiment(&entry)? {
                return Err(format!("unsupported_prediction_profile: {id}").into());
            }
            if entry["run_id"] != *id {
                return Err("run_identity_mismatch".into());
            }
            entries.push(entry);
        }
        drop(db);

        // Bind the continuation to the selection, including its order and
        // immutable references. A caller may change the page size.
        let checksum = |run: usize, row: usize| -> Result<String> {
            Ok(digest(&serde_json::to_vec(&(
                workspace,
                revision,
                &entries,
                &self.filters,
                run,
                row,
            ))?))
        };
        let (start_run, start_row) = match self.cursor {
            None => (0, 0),
            Some(c) => {
                if c.revision != revision {
                    return Err("stale_prediction_cursor".into());
                }
                if c.run_index >= entries.len() || c.sha256 != checksum(c.run_index, c.row_index)? {
                    return Err("invalid_prediction_cursor".into());
                }
                (c.run_index, c.row_index)
            }
        };
        let mut page = Page {
            rows: Vec::new(),
            next_cursor: None,
        };
        for (run_index, entry) in entries.iter().enumerate().skip(start_run) {
            let run_id = &self.run_ids[run_index];
            let mut view = experiment::native_results(root, entry)
                .map_err(|e| format!("run {run_id}: {e}"))?;
            // A short page must not hide an unsupported block later in this run.
            for (row_index, row) in view.predictions.iter().enumerate() {
                check_block(&view, row)
                    .map_err(|e| format!("run {run_id}, row {row_index}: {e}"))?;
            }
            let first = if run_index == start_run { start_row } else { 0 };
            let rows = std::mem::take(&mut view.predictions);
            for (row_index, prediction) in rows.into_iter().enumerate().skip(first) {
                if !self.filters.matches(&prediction) {
                    continue;
                }
                // Look ahead one matching block so an exhausted page has no cursor.
                if page.rows.len() == self.limit {
                    page.next_cursor = Some(Cursor {
                        revision,
                        run_index,
                        row_index,
                        sha256: checksum(run_index, row_index)?,
                    });
                    return Ok(serde_json::to_value(page)?);
                }
                page.rows.push(Block {
                    run_id,
                    row_index,
                    classification_axis: view.classification_axis(&prediction).cloned(),
                    prediction,
                });
            }
        }
        Ok(serde_json::to_value(page)?)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{execute, SCHEMA};
    use super::*;
    use dag_ml_results::{score_set_hash, write_native_results, SCORE_LINKS_SCHEMA};
    use serde_json::json;

    #[test]
    fn prediction_pages_require_owner_verified_probability_axes() -> Result<()> {
        let scratch = tempfile::tempdir()?;
        let root = scratch.path().join("workspace");
        let request = |operation: Value, read_only: bool| {
            execute(
                &root,
                &json!({"schema":SCHEMA,"read_only":read_only,"operation":operation}).to_string(),
                None,
            )
        };
        request(
            json!({"name":"create","project_id":"classification"}),
            false,
        )?;
        let key = json!({
            "producer_node":"m","producer_port":"oof","variant_id":"v",
            "partition":"validation","fold_id":"fold0","level":"sample"
        });
        let mut report = key.clone();
        report["row_count"] = json!(2);
        report["target_width"] = json!(1);
        report["target_names"] = json!(["y"]);
        report["metrics"] = json!({"accuracy":1.0});
        let scores = json!({"plan_id":"p","schema_version":2,"reports":[report]});
        for (run_id, ensemble, has_probabilities) in [
            ("soft", Some("mean_probability"), true),
            ("hard", Some("hard_vote"), false),
            ("unbound", None, true),
            ("old-points", None, false),
        ] {
            let axis = ensemble.map(|decision| {
                json!({
                    "schema_version":1,"variant_id":"v","producer_node":"m","producer_port":"oof",
                    "label_type":"int64","class_labels":[0,1],
                    "label_names":["9007199254740993","9007199254740997"],"ensemble":decision
                })
            });
            let mut manifest = json!({
                "schema_version":2,"engine":"dag-ml","score_links":SCORE_LINKS_SCHEMA,
                "run_id":run_id,"selected_variant_id":"v","score_set_hash":score_set_hash(&scores),
                "files":{"score_set":"score_set.json","predictions":"predictions.parquet"}
            });
            if let Some(axis) = &axis {
                manifest["classification_axes"] = json!([axis]);
            }
            let mut row = json!({
                "dataset":"d","config_name":"config","variant_id":"v","model_name":"classifier",
                "partition":"val","fold_id":"fold0","refit_context":"",
                "sample_indices":[11,7],"sample_ids":["s11","s7"],
                "y_true":[0,1],"y_true_shape":[2,1],"y_pred":[0,1],"y_pred_shape":[2,1],
                "y_proba":[],"y_proba_shape":[],"weights":[],"arrays_present":true,
                "val_score":1.0,"train_score":null,"test_score":null,"scores":{"val":{"accuracy":1.0}},
                "score_links":{"val":{"report":key,"purpose":"measurement"}},
                "metric":"accuracy","task_type":"classification","target_width":1,"target_names":["y"]
            });
            if has_probabilities {
                row["y_proba"] = json!([0.75, 0.25, 0.1, 0.9]);
                row["y_proba_shape"] = json!([2, 2]);
            }
            let native = scratch.path().join(format!("{run_id}-results"));
            std::fs::create_dir(&native)?;
            write_native_results(
                &native,
                manifest,
                scores.clone(),
                vec![serde_json::from_value(row.clone())?],
            )?;
            let artifact = scratch.path().join(run_id);
            crate::results::save_experiment_results(native, &artifact, None)?;
            request(
                json!({"name":"import_experiment","artifact":artifact}),
                false,
            )?;
            let page = request(
                json!({
                    "name":"query_predictions","run_ids":[run_id],"filters":{"sample_id":"s7"},"limit":1
                }),
                true,
            );
            if run_id == "unbound" {
                assert!(page
                    .unwrap_err()
                    .to_string()
                    .contains("unsupported_prediction_shape"));
                continue;
            }
            let page = page?;
            let block = &page["result"]["rows"][0];
            assert_eq!(block["prediction"]["sample_ids"], row["sample_ids"]);
            assert_eq!(block["prediction"]["y_proba"], row["y_proba"]);
            assert_eq!(block.get("classification_axis"), axis.as_ref());
        }
        Ok(())
    }
}
