//! `n4m::preflight` for the browser: the summary and the principal components that charts draw.
use super::{call, exception, matrix, Context, Matrix, MatrixRef, Transport};
use js_sys::{Array, Float64Array};
use wasm_bindgen::JsCast;

pub struct ResolvedPca {
    pub scores: Matrix,
    pub eigenvalues: Vec<f64>,
    pub full_moments: [f64; 2],
}

pub fn pca(_: &Context, x: MatrixRef, components: i32) -> Transport<ResolvedPca> {
    let found: Array = call("principalComponents", &[x.into(), components.into()])?.into();
    let list = |at: u32| found.get(at).unchecked_into::<Float64Array>().to_vec();
    let moments = list(2);
    Ok(ResolvedPca {
        scores: matrix(found.get(0))?,
        eigenvalues: list(1),
        full_moments: [moments[0], moments[1]],
    })
}

pub fn summary(_: &Context, values: &[f64], _: Option<&[u8]>) -> Transport<[f64; 8]> {
    let found = call("summary", &[Float64Array::from(values).into()])?;
    let found: Float64Array = found.dyn_into().map_err(exception)?;
    let found = found.to_vec();
    found
        .try_into()
        .map_err(|_| "Methods gives no summary".into())
}
