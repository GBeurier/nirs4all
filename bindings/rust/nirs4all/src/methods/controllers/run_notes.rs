//! What a controller call says beside its result: the seed that an operator of a host
//! received, a branch without rows of its own, a test row that a step cannot compute.
//!
//! A worker thread or an earlier process may have computed the result, so the call only
//! notes these facts, and the run records them when it takes the result.
use super::*;
use crate::methods::host::ReceivedSeed;
use crate::methods_contracts::FailedRows;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum RunNote {
    Seed(ReceivedSeed),
    BorrowedFit { branch: String, fit: String },
    FailedRows(FailedRows),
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
                RunNote::BorrowedFit { branch, fit } => {
                    let fits = self.borrowed_fits.lock();
                    let mut fits = fits.map_err(|_| lock_poisoned("row branch"))?;
                    fits.entry(branch).or_default().insert(fit);
                }
                RunNote::FailedRows(rows) => {
                    let known = self.failed_rows.lock();
                    known.map_err(|_| lock_poisoned("test rows"))?.extend(rows);
                }
            }
        }
        Ok(())
    }
}
