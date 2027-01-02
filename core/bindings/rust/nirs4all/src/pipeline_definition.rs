//! A portable document retains its source. Displaying a host class does not admit it for execution.
use serde_json::Value;

pub const N4M_ROLE_PREFIX: &str = "n4m:";
/// Catalog method id of an `n4m:<id>` class name.
pub fn n4m_role_method_id(class_name: &str) -> Option<&str> {
    class_name.strip_prefix(N4M_ROLE_PREFIX)
}

// A Value alone cannot distinguish competing split parameters or dataset
// fields. Check the original JSON once at the native transport boundary.
pub(crate) fn check_json_keys(input: &str) -> Result<(), String> {
    crate::archive_codec::scan_json_structure_charged(input.as_bytes(), &mut |_| true).map_err(
        |error| {
            error
                .to_string()
                .replacen("manifest", "portable document", 1)
        },
    )
}

/// The source of a recipe, before a run resolves its operators.
pub fn decode_definition(input: &str) -> Result<Value, String> {
    match serde_json::from_str(input) {
        Ok(value) => {
            check_json_keys(input)?;
            Ok(value)
        }
        Err(_) => serde_yaml::from_str::<serde_yaml::Value>(input)
            .map_err(|e| e.to_string())
            .and_then(|mut v| {
                v.apply_merge().map_err(|e| e.to_string())?;
                serde_json::to_value(v).map_err(|e| e.to_string())
            }),
    }
}

pub(crate) fn read(
    input: &str,
    resolve: impl Fn(&str) -> Result<(), String>,
) -> Result<(Value, Value), String> {
    let source = decode_definition(input)?;
    let mut value = root(&source).clone();
    normalize_pipeline_root(&mut value)?;
    portable_seed(value.as_object().unwrap()).map_err(|e| e.to_string())?;
    let pipeline = &mut value["pipeline"];
    if !pipeline.is_array() {
        return Err(
            "pipeline definition key 'pipeline' or 'steps' must contain an array of steps".into(),
        );
    }
    crate::written_recipe::strip_comments_in_place(pipeline);
    for name in portable_class_names(&value) {
        if n4m_role_method_id(&name).is_some() {
            resolve(&name)?;
        }
    }
    Ok((source, value))
}

fn portable_seed(root: &serde_json::Map<String, Value>) -> Result<Option<u64>, String> {
    let seed = root.get("random_state").map(|seed| {
        let whole = seed.as_u64();
        whole.ok_or_else(|| "random_state: nonnegative integer required".to_string())
    });
    seed.transpose()
}

fn root(mut value: &Value) -> &Value {
    while let Some(dsl) = value.get("dsl") {
        value = dsl;
    }
    value
}

pub fn portable_class_names(value: &Value) -> Vec<String> {
    let root = root(value);
    let mut classes = Vec::new();
    collect_classes(
        root.get("pipeline")
            .or_else(|| root.get("steps"))
            .unwrap_or(root),
        &mut classes,
    );
    classes
}

fn normalize_pipeline_root(value: &mut Value) -> Result<(), String> {
    match value {
        Value::Array(items) => {
            let pipeline = Value::Array(std::mem::take(items));
            let mut root = serde_json::Map::new();
            root.insert("pipeline".to_string(), pipeline);
            *value = Value::Object(root);
            Ok(())
        }
        Value::Object(map) => {
            if !map.contains_key("pipeline") {
                let steps = map.remove("steps").ok_or_else(|| {
                    "invalid pipeline definition format: expected an array or an object with a 'pipeline' or 'steps' key"
                        .to_string()
                })?;
                map.insert("pipeline".to_string(), steps);
            }
            Ok(())
        }
        _ => Err(
            "pipeline definition must be an array or an object with a 'pipeline'/'steps' key"
                .to_string(),
        ),
    }
}

fn collect_classes(value: &Value, output: &mut Vec<String>) {
    match value {
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(token) if n4m_role_method_id(token).is_some() => {
                        output.push(token.clone())
                    }
                    _ => collect_classes(item, output),
                }
            }
        }
        Value::Object(map) => {
            if let Some(Value::String(class_name)) = map.get("class") {
                output.push(class_name.clone());
            }
            for item in map.values() {
                collect_classes(item, output);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn portable_source_keeps_comments_and_root_controls() {
        let steps = serde_json::json!([
            {"_comment": "Keep this position"},
            {"class": "n4m:preprocessing.scatter.snv", "params": {"with_std": false, "ddof": 3}},
            {"model": {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"scale": false, "n_components": 5}},
             "param": "n_components", "_range_": [1, 3, 1]}
        ]);
        let recipe = serde_json::json!({
            "steps": steps, "target": {"name": "response", "grain": "sample"},
            "selection": {"metric": "rmse"}, "provenance": {"source": "example.v1.2"}
        });
        for original in [&steps, &recipe] {
            let (source, view) = read(&original.to_string(), |_| Ok(())).unwrap();
            assert_eq!(&source, original);
            assert_eq!(
                view["pipeline"].as_array().unwrap(),
                &steps.as_array().unwrap()[1..]
            );
        }
    }

    #[test]
    fn portable_documents() {
        let read = |s: &str| read(s, |_| Ok(()));
        for seed in ["false", "-1", r#""7""#, "1.5"] {
            assert!(read(&format!(r#"{{"pipeline":[],"random_state":{seed}}}"#)).is_err());
        }
        let (source, view) =
            read(r#"{"dsl":{"random_state":7,"steps":[{"_comment":"x"},{"class":"n4m:models.regularized.ridge"}]}}"#)
                .unwrap();
        assert_eq!(source["dsl"]["steps"].as_array().unwrap().len(), 2);
        assert_eq!(view["pipeline"].as_array().unwrap().len(), 1);
        assert_eq!(view["random_state"], 7);
        assert_eq!(
            portable_class_names(&source),
            ["n4m:models.regularized.ridge"]
        );
        assert!(
            read(r#"{"pipeline":[{"params":{"test_size":0,"test_\u0073ize":0.25}}]}"#).is_err()
        );
        assert!(
            super::read(r#"{"pipeline":["n4m:not.a.method"]}"#, |name| Err(
                name.into()
            ))
            .is_err()
        );
        assert!(read("pipeline: [{params: {test_size: 0, test_size: 0.25}}]").is_err());
        let (_, inherited) = read("defaults: &defaults {test_size: 0.5}\npipeline: [{params: {<<: *defaults, test_size: 0.25}}]").unwrap();
        assert_eq!(
            inherited["pipeline"][0]["params"],
            serde_json::json!({"test_size":0.25})
        );
        assert!(read("pipeline: []\npipeline: [1]").is_err());
    }
}
