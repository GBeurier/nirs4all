//! Test rows that one step or the model cannot compute, such as the logarithm of a
//! negative value. They take no part in any fit, so they do not make the run invalid: the
//! node lists them, and DAG-ML leaves them out of the test predictions and scores.

use super::*;

impl Scores {
    /// `compute` on the test rows. When it fails, each row alone says which ones it is
    /// for; without such a row the failure is the one of the step. A listed row then takes
    /// the features of the first training row, for a value that nothing reads, and the rows
    /// come back with them.
    pub(super) fn on_test_rows<T>(
        &mut self,
        task: &NodeTask,
        rows: &NumericView,
        fit: &NumericView,
        compute: impl Fn(&NumericView) -> Result<T>,
    ) -> Result<(T, Option<NumericView>)> {
        let error = match compute(rows) {
            Ok(value) => return Ok((value, None)),
            Err(error) => error,
        };
        let mut computable = rows.clone();
        let cols = rows.x.cols;
        for (row, id) in rows.sample_ids.iter().enumerate() {
            if let Err(reason) = compute(&pick_rows(rows, &[row])) {
                self.failed.insert(id.clone(), reason.to_string());
                let cells = &mut computable.x.values.to_mut()[row * cols..(row + 1) * cols];
                cells.copy_from_slice(&fit.x.values[..cols]);
            }
        }
        if self.failed.is_empty() || task.phase == Phase::Predict {
            return Err(error);
        }
        Ok((compute(&computable)?, Some(computable)))
    }
}
