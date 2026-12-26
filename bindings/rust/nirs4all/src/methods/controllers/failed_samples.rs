//! The sample behind a row that Methods names. Its number is a position in the rows of one
//! fit or of one prediction, which the user does not know.

use super::*;

/// Methods writes this for each correction that divides by the slope of a spectrum.
const FLAT: &str = "a constant spectrum cannot be corrected";
const FLAT_ADVICE: &str = "a scaler by column before the correction makes such spectra, and an empty scan is one: correct the spectra first, or leave the sample out with `exclude`";

/// The error of a method on the rows of these samples.
pub(super) fn rows_error(operation: &str, error: n4m::Error, samples: &[SampleId]) -> DagMlError {
    #[cfg(not(target_arch = "wasm32"))]
    let error = n4m::Error {
        message: with_sample(&error.message, samples),
        ..error
    };
    #[cfg(target_arch = "wasm32")]
    let error = with_sample(&error, samples);
    operator_error(operation, error)
}

/// `row 592` as `row 592 (sample lot3-12)`.
fn with_sample(message: &str, samples: &[SampleId]) -> String {
    let mut text = message.to_owned();
    let row = message.match_indices("row ").find_map(|(at, word)| {
        let end = at + word.len();
        let digits = message[end..].bytes().take_while(u8::is_ascii_digit);
        let end = end + digits.count();
        let row = message[at + word.len()..end].parse::<usize>().ok()?;
        Some((end, samples.get(row)?))
    });
    if let Some((end, sample)) = row {
        text.insert_str(end, &format!(" (sample {sample})"));
    }
    if message.contains(FLAT) {
        text = format!("{text}; {FLAT_ADVICE}");
    }
    text
}
