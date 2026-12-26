//! Test rows that one step or the model cannot compute, such as the logarithm of a
//! negative value. They take no part in any fit, so they do not make the run invalid:
//! the caller runs again without them and reports them.

use super::*;
use crate::methods_contracts::FailedRows;

impl SharedState {
    /// `compute` on the test rows. When it fails, each row alone says which ones it is
    /// for; without such a row the failure is the one of the step.
    pub(super) fn on_test_rows<T>(
        &self,
        task: &NodeTask,
        rows: &NumericView,
        compute: impl Fn(&NumericView) -> Result<T>,
    ) -> Result<T> {
        let error = match compute(rows) {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        let reason = |row: usize| compute(&pick_rows(rows, &[row])).err();
        let failed = rows.sample_ids.iter().enumerate();
        let failed = failed.filter_map(|(row, id)| Some((id.to_string(), reason(row)?)));
        let node = &task.node_plan.node_id;
        let failed = failed
            .map(|(id, error)| (id, format!("`{node}`: {error}")))
            .collect::<FailedRows>();
        if failed.is_empty() {
            return Err(error);
        }
        let count = failed.len();
        let mut known = self.failed_rows.lock();
        let known = known.as_mut().map_err(|_| lock_poisoned("test rows"))?;
        known.extend(failed);
        // Not the failure of an operator: the search must not leave the variant out.
        Err(DagMlError::RuntimeValidation(format!(
            "`{node}` cannot compute {count} test rows"
        )))
    }
}

impl FeatureStore {
    pub(crate) fn failed_rows(&self) -> Result<FailedRows> {
        let rows = self.0.failed_rows.lock();
        Ok(rows.map_err(|_| lock_poisoned("test rows"))?.clone())
    }
}
