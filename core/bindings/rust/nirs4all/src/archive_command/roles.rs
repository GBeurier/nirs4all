//! Transport for a single already scheduled training view or a cold V8 model.
//! Hosts retain the DAG task, feature names and their native learner state.
use super::*;
use crate::{methods::controllers::estimator::NativeInputs, N4mRolePipeline};
use n4m::{
    roles::{self, FitInput, InputRequirement},
    MatrixRef,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Column<T> {
    sample_ids: Vec<String>,
    values: Vec<T>,
}

impl<T> Column<T> {
    fn gather(self, ids: &[String]) -> Result<Vec<T>> {
        let n = self.sample_ids.len();
        if self.values.len() != n {
            return Err("Expected one operand value per sample ID".into());
        }
        let mut table: BTreeMap<_, _> = self.sample_ids.into_iter().zip(self.values).collect();
        if table.len() != n {
            return Err("Duplicate operand sample ID".into());
        }
        ids.iter()
            .map(|id| {
                table.remove(id).ok_or_else(|| {
                    format!("Operand must cover the fit rows (missing sample {id})").into()
                })
            })
            .collect()
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Labels {
    Ids(Vec<i64>),
    Names(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    recipe: Value,
    sample_ids: Vec<String>,
    feature_names: Option<Vec<String>>,
    x: Vec<Vec<Option<f64>>>,
    y: Option<Vec<Vec<f64>>>,
    labels: Option<Labels>,
    sample_weight: Option<Column<f64>>,
    groups: Option<Column<i64>>,
    fold_ids: Option<Column<i64>>,
    external_parameter: Option<Column<f64>>,
    #[serde(default)]
    columns: Columns,
    blocks: Option<Vec<i64>>,
    feature_groups: Option<Vec<i64>>,
    axis: Option<Vec<f64>>,
    target_domain: Option<Column<Vec<f64>>>,
    reference_ids: Option<Vec<String>>,
    #[serde(default)]
    excluded_ids: Vec<String>,
    #[serde(default)]
    allow_training_rows: bool,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Columns {
    blocks: Option<Vec<i64>>,
    feature_groups: Option<Vec<i64>>,
    axis: Option<Vec<f64>>,
}

fn matrix(rows: &[Vec<f64>]) -> Result<(Vec<f64>, usize)> {
    let cols = rows.first().ok_or("Expected nonempty matrix")?.len();
    if cols == 0 || rows.iter().any(|row| row.len() != cols) {
        return Err("Expected rectangular input".into());
    }
    Ok((rows.concat(), cols))
}
fn view(data: &(Vec<f64>, usize)) -> Result<MatrixRef<'_>> {
    Ok(MatrixRef::row_major(
        &data.0,
        data.0.len() / data.1,
        data.1,
    )?)
}

fn fit(r: Fit, select: bool) -> Result<Value> {
    let ids = &r.sample_ids;
    if ids.len() != r.x.len()
        || ids.iter().any(String::is_empty)
        || ids.iter().collect::<std::collections::BTreeSet<_>>().len() != ids.len()
    {
        return Err("Expected one unique sample ID per row".into());
    }
    let x = matrix(
        &r.x.into_iter()
            .map(|row| row.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
            .collect::<Vec<_>>(),
    )?;
    let y = r.y.as_deref().map(matrix).transpose()?;
    let weights = r.sample_weight.map(|c| c.gather(ids)).transpose()?;
    let external = r.external_parameter.map(|c| c.gather(ids)).transpose()?;
    let groups = r.groups.map(|c| c.gather(ids)).transpose()?;
    let folds = r.fold_ids.map(|c| c.gather(ids)).transpose()?;
    let domain_ids = if let Some(reference) = &r.reference_ids {
        if r.target_domain.is_none()
            || reference
                .iter()
                .any(|id| ids.contains(id) || r.excluded_ids.contains(id))
        {
            return Err("Missing target domain or independent reference overlaps the fit or evaluation rows".into());
        }
        reference
    } else {
        ids
    };
    let target = r
        .target_domain
        .map(|c| matrix(&c.gather(domain_ids)?))
        .transpose()?;
    // Column metadata is implicit in the host view. Only bind it to recipes
    // declaring that operand. Explicit row requests always reach Methods.
    let methods = r.recipe["pipeline"]
        .as_array()
        .ok_or("Expected role recipe")?
        .iter()
        .map(|s| {
            crate::resolve_n4m_role(
                s.as_str()
                    .or_else(|| s["class"].as_str())
                    .ok_or("Missing class")?,
            )
        })
        .collect::<std::result::Result<Vec<_>, String>>()?;
    let declares = |k| methods.iter().any(|m| m.input(k) != InputRequirement::None);
    if weights.is_some() && !declares(FitInput::SampleWeight) {
        return Err("Sample weights require a declaring Methods step".into());
    }
    let (labels, class_names) = match r.labels {
        Some(Labels::Ids(ids)) => (Some(ids), None),
        Some(Labels::Names(names)) => {
            let (ids, classes) = N4mRolePipeline::encode_labels(&names)?;
            (Some(ids), Some(classes))
        }
        None => (None, None),
    };
    let inputs = NativeInputs {
        y: y.as_ref().map(view).transpose()?,
        labels: labels.as_deref(),
        weights: weights.as_deref(),
        groups: groups.as_deref(),
        folds: folds.as_deref(),
        external: external.as_deref(),
        target: target.as_ref().map(view).transpose()?,
        axis: r.axis.as_deref().or_else(|| {
            r.columns
                .axis
                .as_deref()
                .filter(|_| declares(FitInput::Axis))
        }),
        blocks: r.blocks.as_deref().or_else(|| {
            r.columns
                .blocks
                .as_deref()
                .filter(|_| declares(FitInput::Blocks))
        }),
        feature_groups: r.feature_groups.as_deref().or_else(|| {
            r.columns
                .feature_groups
                .as_deref()
                .filter(|_| declares(FitInput::FeatureGroups))
        }),
        draws: None,
    }
    .bind(view(&x)?);
    if select {
        let [method] = methods.as_slice() else {
            return Err("Expected one selector".into());
        };
        if method.roles & roles::ROLE_SELECTOR == 0 {
            return Err("Expected a selector".into());
        }
        let ctx = crate::n4m_roles::context()?;
        let params = crate::n4m_roles::n4m_params(
            &ctx,
            method,
            r.recipe["pipeline"][0]["params"]
                .as_object()
                .ok_or("Expected selector parameters")?,
        )?;
        let mut estimator = roles::Estimator::new(&ctx, &method.method_id, Some(&params))?;
        estimator.fit(&ctx, &inputs)?;
        return Ok(json!({"selected_indices":estimator.selected_indices()?}));
    }
    let names = r
        .feature_names
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect::<Vec<_>>());
    let model = N4mRolePipeline::fit_prepared(&r.recipe, &inputs, names.as_deref(), class_names)?;
    Ok(serde_json::from_str(
        &model.to_json(r.allow_training_rows)?,
    )?)
}

pub(super) fn run(command: &str, text: &str) -> Result<Value> {
    if matches!(command, "role-fit" | "role-select") {
        return fit(serde_json::from_str(text)?, command == "role-select");
    }
    if command == "methods-manifest" {
        return Ok(serde_json::from_str(&roles::manifest_json()?)?);
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Apply {
        fitted: Value,
        x: Option<Vec<Vec<f64>>>,
        x_lease: Option<String>,
        sample_ids: Option<Vec<String>>,
        #[serde(default)]
        probabilities: bool,
        #[serde(default)]
        decision_scores: bool,
        feature_names: Option<Vec<String>>,
    }
    let r: Apply = serde_json::from_str(text)?;
    let model = N4mRolePipeline::from_json(&r.fitted.to_string())?;
    let pipeline = model.pipeline();
    let role = pipeline
        .steps()?
        .last()
        .ok_or("Missing terminal step")?
        .role;
    let mut result = json!({"recipe": model.recipe()});
    if role == roles::ROLE_CLASSIFIER {
        result["classes"] = json!(pipeline.classes()?);
    } else if role != roles::ROLE_REGRESSOR {
        return Err("Expected a role pipeline ending in a classifier or regressor".into());
    }
    let names = r
        .feature_names
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect::<Vec<_>>());
    let names = names.as_deref();
    let matrix_rows = |m: n4m::Matrix| json!(m.data.chunks(m.cols).collect::<Vec<_>>());
    if let Some(descriptor) = r.x_lease {
        if r.x.is_some() || r.probabilities || r.decision_scores || role != roles::ROLE_REGRESSOR {
            return Err("Expected only a sealed input for point regression".into());
        }
        let ids = r
            .sample_ids
            .ok_or("Sealed signal requires ordered sample IDs")?;
        return predict_sealed_signal(&model, &descriptor, &ids, names);
    }
    if r.sample_ids.is_some() {
        return Err("Sample IDs on role-apply require a sealed signal".into());
    }
    let Some(rows) = r.x else {
        if r.probabilities || r.decision_scores {
            return Err("Expected rows to score".into());
        }
        return Ok(result);
    };
    let x = matrix(&rows)?;
    let ctx = crate::n4m_roles::context()?;
    if r.probabilities {
        result["probabilities"] = matrix_rows(pipeline.predict_proba(&ctx, view(&x)?, names)?);
    }
    if r.decision_scores {
        result["decision_scores"] =
            matrix_rows(pipeline.decision_function(&ctx, view(&x)?, names)?);
    }
    result["values"] = match model.predict(&x.0, rows.len(), names)? {
        crate::RolePredictions::Values { data, cols, .. } => {
            json!(data.chunks(cols).collect::<Vec<_>>())
        }
        crate::RolePredictions::ClassIds(ids) => {
            json!(ids.iter().map(|id| [*id]).collect::<Vec<_>>())
        }
        crate::RolePredictions::Labels(labels) => {
            json!(labels.iter().map(|label| [label]).collect::<Vec<_>>())
        }
    };
    Ok(result)
}

#[cfg(all(target_os = "linux", target_endian = "little"))]
fn predict_sealed_signal(
    model: &N4mRolePipeline,
    descriptor: &str,
    ids: &[String],
    names: Option<&[&str]>,
) -> Result<Value> {
    let signal = crate::sealed_signal::VerifiedSignal::open(descriptor, ids)?;
    let names = names.ok_or("Sealed signal requires ordered feature names")?;
    if names.len() != signal.wavelengths().len() {
        return Err("Sealed signal wavelength count differs from the feature names".into());
    }
    // N4mRolePipeline borrows these exact values as a row-major MatrixRef
    // for the synchronous predict call. Numerical work buffers are separate.
    let crate::RolePredictions::Values { data, cols, .. } =
        model.predict(signal.values(), ids.len(), Some(names))?
    else {
        return Err("Expected sealed signal regression predictions".into());
    };
    Ok(json!({
        "values": data.chunks(cols).collect::<Vec<_>>(),
        "transport": {
            "profile": "sealed_memfd_v1",
            "payload_bytes": signal.manifest().data_bytes,
            "copied_bytes": 0,
            "tensor_fingerprint": signal.manifest().tensor_fingerprint
        }
    }))
}

#[cfg(not(all(target_os = "linux", target_endian = "little")))]
fn predict_sealed_signal(
    _: &N4mRolePipeline,
    _: &str,
    _: &[String],
    _: Option<&[&str]>,
) -> Result<Value> {
    Err("Sealed signal transport requires little-endian Linux".into())
}

#[test]
fn role_apply_returns_the_labels_of_a_python_classifier() {
    let Ok(path) = std::env::var("NIRS4ALL_METHODS_LIB") else {
        return;
    };
    crate::methods::configure_methods_runtime_for_source(Path::new(&path)).unwrap();
    let fixture: Value = serde_json::from_str(include_str!(
        "../../tests/parity/fixtures/n4m_roles_v8_python_trained.json"
    ))
    .unwrap();
    let classifier = &fixture["classification"];
    let input = json!({"fitted": classifier["envelope"], "x": fixture["x_test"]});
    let applied = run("role-apply", &input.to_string()).unwrap();
    let expected: Vec<_> = classifier["predict"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| [name])
        .collect();
    assert_eq!(applied["values"], json!(expected));
}

#[test]
fn role_fit_keeps_class_names_for_replay() {
    let Ok(path) = std::env::var("NIRS4ALL_METHODS_LIB") else {
        return;
    };
    crate::methods::configure_methods_runtime_for_source(Path::new(&path)).unwrap();
    let request = json!({
        "recipe": {"pipeline": [{"class":"n4m:models.classification.pls_lda","params":{"n_components":1}}]},
        "sample_ids": ["a","b","c","d","e","f"],
        "x": [[1,2], [2,1], [1,1], [8,7], [9,8], [8,9]],
        "labels": ["dry","dry","dry","wet","wet","wet"]
    });
    let fitted = run("role-fit", &request.to_string()).unwrap();
    let probe = json!({"fitted": fitted, "x": [[1,2],[8,9]]});
    let answer = run("role-apply", &probe.to_string()).unwrap();
    assert_eq!(answer["values"], json!([["dry"], ["wet"]]));
}
