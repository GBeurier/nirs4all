//! The data handles of one run.
use super::*;

/// The live data handles of one run.
#[derive(Clone)]
pub struct FeatureStore(pub(super) Arc<SharedState>);

impl FeatureStore {
    /// Fitted steps that the next REFIT loads, by node. Those of a model are the steps on
    /// its target.
    pub(crate) fn keep(&self, states: crate::methods::KeptStates) {
        self.0.kept.set(states).expect("a new feature store");
    }

    /// Let the steps note what the charts of the recipe show.
    pub(crate) fn show(&self, shown: &Arc<ShownSteps>) {
        let shown = self.0.shown.set(Arc::clone(shown));
        assert!(shown.is_ok(), "a new feature store");
    }
}
