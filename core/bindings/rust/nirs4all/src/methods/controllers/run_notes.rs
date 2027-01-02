//! What a controller call says beside its result: the seed that an operator of a host
//! received, a branch without rows of its own, the columns that a model reads, a text of the host.
//!
//! A worker thread or an earlier process may have computed the result, so the call only
//! notes these facts, and the run records them when it takes the result.
use super::shown_rows::{Exclusion, ModelWidth};
use super::*;
use crate::methods::host::{FewerComponents, ReceivedSeed};

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum RunNote {
    Seed(ReceivedSeed),
    BorrowedFit {
        branch: String,
        fit: String,
    },
    Width(ModelWidth),
    Exclusion(Exclusion),
    Components {
        model: FewerComponents,
        place: String,
    },
    Host(String),
}

/// The numbers of components asked in the fits that found fewer.
#[derive(Default)]
pub(super) struct FewerFits {
    pub asked: BTreeSet<usize>,
    pub places: BTreeSet<String>,
}

thread_local! {
    static NOTES: RefCell<Vec<RunNote>> = const { RefCell::new(Vec::new()) };
}

impl RunNote {
    pub(super) fn add(self) {
        NOTES.with_borrow_mut(|notes| notes.push(self));
    }

    pub(super) fn take() -> Result<Option<serde_json::Value>> {
        let notes = NOTES.take();
        let notes = (!notes.is_empty()).then(|| serde_json::to_value(notes));
        Ok(notes.transpose()?)
    }
}

impl SharedState {
    pub(super) fn record_notes(&self, notes: serde_json::Value) -> Result<()> {
        for note in serde_json::from_value::<Vec<RunNote>>(notes)? {
            match note {
                RunNote::Seed(seed) => {
                    if let Some(session) = host_session() {
                        session.note_seed(seed);
                    }
                }
                RunNote::Components { model, place } => {
                    let found = self.components.lock();
                    let mut found = found.map_err(|_| lock_poisoned("components"))?;
                    let fits = found.entry((model.model, model.found)).or_default();
                    fits.asked.insert(model.asked);
                    fits.places.insert(place);
                }
                RunNote::Host(note) => {
                    let notes = self.host_notes.lock();
                    let mut notes = notes.map_err(|_| lock_poisoned("notes of the host"))?;
                    notes.insert(note);
                }
                RunNote::Width(width) => {
                    if let Some(shown) = self.shown.get() {
                        shown.notes().widths.push(width);
                    }
                }
                RunNote::Exclusion(exclusion) => {
                    if let Some(shown) = self.shown.get() {
                        shown.notes().exclusions.push(exclusion);
                    }
                }
                RunNote::BorrowedFit { branch, fit } => {
                    let fits = self.borrowed_fits.lock();
                    let mut fits = fits.map_err(|_| lock_poisoned("row branch"))?;
                    fits.entry(branch).or_default().insert(fit);
                }
            }
        }
        Ok(())
    }
}
