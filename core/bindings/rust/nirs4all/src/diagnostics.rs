//! Descriptive diagnostics. DAG-ML aligns and reduces the rows, Methods scores them.
use crate::n4m_roles::{recipe_step, scalars};
use n4m::{
    roles::{self, FitInputs},
    Context, MatrixRef,
};
use serde_json::{json, Value};

pub fn diagnostics(request: &Value) -> Result<Value, String> {
    let context = Context::new().map_err(|e| e.to_string())?;
    dag_ml_core::array_diagnostics(request, &|kind, truth, points| {
        let step = if kind == "regression" {
            json!({"class":"n4m:diagnostics.regression_metrics","params":{"conventions":"descriptive"}})
        } else {
            json!({"class":"n4m:diagnostics.classification_metrics","params":{"prediction_kind":kind}})
        };
        let (id, params) = recipe_step(&context, &step)?;
        let rows = truth.len();
        let x =
            MatrixRef::row_major(points, rows, points.len() / rows).map_err(|e| e.to_string())?;
        let y = MatrixRef::row_major(truth, rows, 1).map_err(|e| e.to_string())?;
        let result = roles::run_procedure(&context, &id, Some(&params), &FitInputs::new(x).y(y))
            .map_err(|e| e.to_string())?;
        Ok(scalars(&result)?.into_iter().collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn array_diagnostics() {
        let Ok(path) = std::env::var("NIRS4ALL_METHODS_LIB") else {
            return;
        };
        crate::methods::configure_methods_runtime_for_source(std::path::Path::new(&path)).unwrap();
        let scores = diagnostics(&json!({"task":"classification","truth":[0,0,0],
            "predicted":[0.1,0.2,0.7],"prediction_kind":"probabilities","class_labels":[0,1]}))
        .unwrap();
        assert_eq!(scores["accuracy"], 2. / 3.);
        assert_eq!(scores["roc_auc"]["float"], "nan");
        let tied = diagnostics(&json!({"task":"classification","truth":["a","b"],
            "predicted":[0.5,0.5],"prediction_kind":"probabilities"}))
        .unwrap();
        assert_eq!(tied["specificity"], 1.);
        assert_eq!(tied["roc_auc"], 0.5);
        let multi = diagnostics(
            &json!({"task":"classification","truth":[["a","b"],["b","b"],["a","b"]],
            "predicted":[["a","b"],["a","a"],["a","b"]]}),
        )
        .unwrap();
        assert_eq!(multi["balanced_accuracy"], (0.5 + 2. / 3.) / 2.);
        let regression = diagnostics(
            &json!({"task":"regression","truth":[[1,100],[2,200],[2,300],[3,400]],
            "predicted":[[3,110],[2,220],[2,330],[1,440]]}),
        )
        .unwrap();
        assert_eq!(regression["rmse"], 14.400170718815701);
        assert_eq!(regression["spearman_r"], 0.);
        let folds = diagnostics(&json!({"task":"regression","metric":"mae","folds":[{
            "truth":[[0,2],[4,6],[8,10],[12,14]],"predicted":[[1,4],[5,8],[9,12],[13,16]],
            "score":0.5,"sample_ids":[0,1,2,3]}]}))
        .unwrap();
        assert_eq!(folds["pooled"], 2.5_f64.sqrt());
        assert_eq!(folds["mean"], 0.5);
        let folds=diagnostics(&json!({"task":"multiclass_classification","metric":"roc_auc","folds":[
            {"truth":["a","b","b"],"probabilities":[[0.7,0.3],[0.2,0.8],[0.6,0.4]],"class_labels":["a","b"]},
            {"truth":["a","c","b"],"probabilities":[[0.1,0.9],[0.65,0.35],[0.75,0.25]],"class_labels":["c","a"]}]})).unwrap();
        assert_eq!(folds["pooled"], 0.8555555555555556);
    }
}
