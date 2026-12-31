//! `n4m::transfer` for the browser: the chains of `auto_transfer_preproc` that Methods ranks,
//! with the types of the crate `n4m`. The session is in the memory of Methods.
use super::{call, decode, roles::MethodResult, Context, Matrix, MatrixRef, Transport};
use serde::{Deserialize, Serialize};
use wasm_bindgen::JsValue;

pub type Measures = [f64; 9];
pub const MEASURE_NAMES: [&str; 9] = [
    "centroid_distance",
    "cka_similarity",
    "covariance_similarity",
    "grassmann_distance",
    "rv_coefficient",
    "procrustes_disparity",
    "spread_distance",
    "evr_source",
    "evr_target",
];

#[derive(Serialize, Deserialize)]
pub struct TransferChoiceOptions {
    pub n_components: i64,
    pub depth: i64,
    pub keep: i64,
    seed: u64,
    pub centroid_weight: f64,
    pub covariance_weight: f64,
    pub spread_weight: f64,
    pub evr_weight: f64,
}
impl TransferChoiceOptions {
    pub fn new() -> Transport<Self> {
        let context = Handles::context()?;
        decode(context.call("transferOptions", &[])?)
    }
}

pub struct RankedChain {
    pub steps: Vec<usize>,
    pub score: f64,
    pub measures: Measures,
}
pub struct TransferRanking {
    pub chains: Vec<RankedChain>,
    pub raw: Measures,
    pub left_out: Vec<(Vec<usize>, String)>,
}

/// The context of Methods and, once it is open, the session.
struct Handles(Vec<JsValue>);
impl Handles {
    fn context() -> Transport<Self> {
        Ok(Self(vec![call("transferContext", &[])?]))
    }
    fn call(&self, name: &str, args: &[JsValue]) -> Transport<JsValue> {
        call(name, &[&self.0, args].concat())
    }
}
impl Drop for Handles {
    fn drop(&mut self) {
        let _ = call("transferClose", &self.0);
    }
}

pub fn default_candidates(_: &Context) -> Transport<Vec<String>> {
    decode(Handles::context()?.call("transferCandidates", &[])?)
}

pub fn transfer_choice<E: std::fmt::Display>(
    _: &Context,
    source: MatrixRef,
    target: MatrixRef,
    candidates: &[Vec<usize>],
    options: &TransferChoiceOptions,
    mut apply: impl FnMut(&[usize]) -> Result<(Matrix, Matrix), E>,
) -> Transport<TransferRanking> {
    let text = |value: serde_json::Result<String>| value.map_err(|error| error.to_string());
    let candidates = text(serde_json::to_string(candidates))?;
    let options = text(serde_json::to_string(options))?;
    let mut session = Handles::context()?;
    let given = [
        source.into(),
        target.into(),
        candidates.into(),
        options.into(),
    ];
    let opened = session.call("transferOpen", &given)?;
    session.0.push(opened);
    let mut left_out = Vec::new();
    loop {
        let (round, chain): (i64, Vec<usize>) = decode(session.call("transferNext", &[])?)?;
        if chain.is_empty() {
            break;
        }
        let reason = match apply(&chain) {
            Err(reason) => {
                session.call("transferLeaveOut", &[])?;
                Some(reason.to_string())
            }
            Ok((source, target)) => {
                let view = |x: &Matrix| {
                    Ok::<_, String>(MatrixRef::row_major(&x.data, x.rows, x.cols)?.into())
                };
                let pair = [view(&source)?, view(&target)?];
                session.call("transferSubmit", &pair)?.as_string()
            }
        };
        if let (Some(reason), 1) = (reason, round) {
            left_out.push((chain, reason));
        }
    }
    let result = MethodResult(session.call("transferResult", &[])?);
    let measures = |name: &str| -> Transport<Vec<Measures>> {
        let rows = result.double_matrix(name)?;
        let rows = rows.data.chunks(rows.cols).map(Measures::try_from);
        rows.collect::<Result<_, _>>()
            .map_err(|_| "the transfer choice has nine measures".into())
    };
    let steps = result.int64_vector("chain_steps")?;
    let offsets = result.int64_vector("chain_offsets")?;
    let chains = offsets
        .windows(2)
        .zip(result.double_matrix("scores")?.data)
        .zip(measures("measures")?)
        .map(|((at, score), measures)| RankedChain {
            steps: steps[at[0] as usize..at[1] as usize]
                .iter()
                .map(|step| *step as usize)
                .collect(),
            score,
            measures,
        });
    Ok(TransferRanking {
        chains: chains.collect(),
        raw: measures("raw_measures")?[0],
        left_out,
    })
}
