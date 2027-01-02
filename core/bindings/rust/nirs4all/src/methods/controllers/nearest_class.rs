//! A regressor in a comparison with classifiers of two classes, as PLS-DA with a PLS
//! regression: it learns the numbers 0 and 1 and predicts the class of the nearest one.
use super::*;

/// The parameter that holds the two classes, which Core writes.
pub(crate) const NEAREST_CLASS: &str = "nearest_class";

#[derive(Clone, Copy)]
pub(super) struct NearestClass([f64; 2]);

impl NearestClass {
    pub(super) fn of(params: &BTreeMap<String, serde_json::Value>) -> Result<Option<Self>> {
        let Some(classes) = params.get(NEAREST_CLASS) else {
            return Ok(None);
        };
        let classes: [f64; 2] = serde::Deserialize::deserialize(classes).map_err(|_| {
            DagMlError::RuntimeValidation(format!(
                "a regressor chooses between two classes, and the training rows have {classes}"
            ))
        })?;
        Ok(Some(Self(classes)))
    }

    /// The rows with 0 and 1 for the classes.
    pub(super) fn numbers(self, rows: &NumericView) -> NumericView {
        let mut rows = rows.clone();
        for value in rows.y.iter_mut().flat_map(|y| y.values.to_mut()) {
            *value = f64::from(*value == self.0[1]);
        }
        rows
    }

    pub(super) fn class(self, number: f64) -> f64 {
        self.0[usize::from(number >= 0.5)]
    }
}
