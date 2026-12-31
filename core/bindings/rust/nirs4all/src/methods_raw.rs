//! Legacy raw C-ABI table used by the portable-subset PLS routes.
//!
//! These routes open one libn4m file by path (`libloading`, that is `dlopen`)
//! and call its C symbols directly. They exist only in a `methods-dynamic`
//! build: a `methods-linked` build never opens a library, and refuses these
//! entries by name (see `linked_raw_abi_refusal` in the crate root).

use std::ffi::CStr;
use std::os::raw::{c_char, c_double, c_int, c_void};
use std::path::Path;
use std::ptr;

use libloading::{Library, Symbol};
use serde_json::Value;

use crate::{EmbeddedPipelineSpec, ExecutionPlan, PortablePreprocessing, SavitzkyGolayParams};
#[cfg(test)]
use std::cell::Cell;

pub(crate) fn transform_portable_preprocessing(
    plan: &ExecutionPlan,
    methods: &MethodsLibrary,
    input: &[f64],
    rows: usize,
    cols: usize,
) -> Result<Vec<f64>, String> {
    let mut transformed = input.to_vec();
    for (index, step) in plan.preprocessing.iter().enumerate() {
        transformed = match step {
            PortablePreprocessing::StandardNormalVariate => {
                let params = &plan.owner_admission.recipe[index]["params"];
                methods.snv_transform(
                    &transformed,
                    rows,
                    cols,
                    params["with_mean"]
                        .as_bool()
                        .ok_or("owner SNV with_mean missing")?,
                    params["with_std"]
                        .as_bool()
                        .ok_or("owner SNV with_std missing")?,
                    i32::try_from(params["ddof"].as_i64().ok_or("owner SNV ddof missing")?)
                        .map_err(|_| "SNV ddof outside i32")?,
                )?
            }
            PortablePreprocessing::SavitzkyGolay(params) => {
                methods.savgol_transform(&transformed, rows, cols, params)?
            }
        };
    }
    Ok(transformed)
}

type N4mStatus = c_int;
type N4mHandle = *mut c_void;

/// Owns one opaque C-ABI handle after its create/import call succeeds.
///
/// The guard is deliberately used around every fallible Rust allocation that
/// follows a native allocation, so an early return or unwind cannot leak it.
struct NativeHandleGuard {
    handle: N4mHandle,
    destroy: unsafe extern "C" fn(N4mHandle),
}

impl NativeHandleGuard {
    fn new(destroy: unsafe extern "C" fn(N4mHandle)) -> Self {
        Self {
            handle: ptr::null_mut(),
            destroy,
        }
    }
}

impl Drop for NativeHandleGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
        }
    }
}

const N4M_OK: N4mStatus = 0;
const N4M_DTYPE_F64: c_int = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct N4mMatrixView {
    data: *mut c_void,
    rows: i64,
    cols: i64,
    row_stride: i64,
    col_stride: i64,
    dtype: c_int,
    reserved0: i32,
}

pub(crate) struct MethodsLibrary {
    library: Library,
}

#[cfg(test)]
thread_local! {
    static HOST_SNV_TRANSFORMS: Cell<usize> = const { Cell::new(0) };
    static HOST_SAVGOL_TRANSFORMS: Cell<usize> = const { Cell::new(0) };
    static NATIVE_MODEL_IMPORTS: Cell<usize> = const { Cell::new(0) };
    static NATIVE_MODEL_PREDICTS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_portable_replay_call_counts() {
    HOST_SNV_TRANSFORMS.set(0);
    HOST_SAVGOL_TRANSFORMS.set(0);
    NATIVE_MODEL_IMPORTS.set(0);
    NATIVE_MODEL_PREDICTS.set(0);
}

#[cfg(test)]
pub(crate) fn portable_replay_call_counts() -> (usize, usize, usize, usize) {
    (
        HOST_SNV_TRANSFORMS.get(),
        HOST_SAVGOL_TRANSFORMS.get(),
        NATIVE_MODEL_IMPORTS.get(),
        NATIVE_MODEL_PREDICTS.get(),
    )
}

pub(crate) struct PlsFitInput<'a> {
    pub(crate) x_train: &'a [f64],
    pub(crate) y_train: &'a [f64],
    pub(crate) train_rows: usize,
    pub(crate) cols: usize,
    pub(crate) n_components: i32,
    pub(crate) x_test: &'a [f64],
    pub(crate) test_rows: usize,
    pub(crate) embedded_pipeline: Option<EmbeddedPipelineSpec>,
    pub(crate) model_params: &'a serde_json::Map<String, Value>,
}

impl MethodsLibrary {
    pub(crate) fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let library = unsafe { Library::new(path) }
            .map_err(|error| format!("could not load libn4m at {}: {error}", path.display()))?;
        Ok(Self { library })
    }

    pub(crate) fn snv_transform(
        &self,
        input: &[f64],
        rows: usize,
        cols: usize,
        with_mean: bool,
        with_std: bool,
        ddof: i32,
    ) -> Result<Vec<f64>, String> {
        #[cfg(test)]
        HOST_SNV_TRANSFORMS.set(HOST_SNV_TRANSFORMS.get() + 1);
        let create: Symbol<unsafe extern "C" fn(*mut N4mHandle, c_int, c_int, c_int) -> N4mStatus> =
            self.symbol(b"n4m_transform_snv_create")?;
        let transform: Symbol<
            unsafe extern "C" fn(N4mHandle, N4mMatrixView, N4mMatrixView) -> N4mStatus,
        > = self.symbol(b"n4m_transform_snv_transform")?;
        let destroy: Symbol<unsafe extern "C" fn(N4mHandle)> =
            self.symbol(b"n4m_transform_snv_destroy")?;

        let mut x = input.to_vec();
        let mut out = vec![0.0; input.len()];
        let x_view = matrix_view(&mut x, rows, cols)?;
        let out_view = matrix_view(&mut out, rows, cols)?;
        let mut handle = NativeHandleGuard::new(*destroy);
        unsafe {
            self.check(
                create(
                    &mut handle.handle,
                    i32::from(with_mean),
                    i32::from(with_std),
                    ddof,
                ),
                "n4m_transform_snv_create",
                None,
            )?;
        }
        let status = unsafe { transform(handle.handle, x_view, out_view) };
        self.check(status, "n4m_transform_snv_transform", None)?;
        Ok(out)
    }

    pub(crate) fn savgol_transform(
        &self,
        input: &[f64],
        rows: usize,
        cols: usize,
        params: &SavitzkyGolayParams,
    ) -> Result<Vec<f64>, String> {
        #[cfg(test)]
        HOST_SAVGOL_TRANSFORMS.set(HOST_SAVGOL_TRANSFORMS.get() + 1);
        let create: Symbol<
            unsafe extern "C" fn(
                *mut N4mHandle,
                i32,
                i32,
                i32,
                c_double,
                i32,
                c_double,
            ) -> N4mStatus,
        > = self.symbol(b"n4m_transform_savitzky_golay_create")?;
        let transform: Symbol<
            unsafe extern "C" fn(N4mHandle, N4mMatrixView, N4mMatrixView) -> N4mStatus,
        > = self.symbol(b"n4m_transform_savitzky_golay_transform")?;
        let destroy: Symbol<unsafe extern "C" fn(N4mHandle)> =
            self.symbol(b"n4m_transform_savitzky_golay_destroy")?;

        let mut x = input.to_vec();
        let mut out = vec![0.0; input.len()];
        let x_view = matrix_view(&mut x, rows, cols)?;
        let out_view = matrix_view(&mut out, rows, cols)?;
        let mut handle = NativeHandleGuard::new(*destroy);
        unsafe {
            self.check(
                create(
                    &mut handle.handle,
                    params.window_length,
                    params.polyorder,
                    params.deriv,
                    1.0,
                    params.mode,
                    params.cval,
                ),
                "n4m_transform_savitzky_golay_create",
                None,
            )?;
        }
        let status = unsafe { transform(handle.handle, x_view, out_view) };
        self.check(status, "n4m_transform_savitzky_golay_transform", None)?;
        Ok(out)
    }

    pub(crate) fn fit_predict_pls(
        &self,
        input: PlsFitInput<'_>,
        export_model: bool,
    ) -> Result<(Vec<f64>, Option<Vec<u8>>), String> {
        let context_create: Symbol<unsafe extern "C" fn(*mut N4mHandle) -> N4mStatus> =
            self.symbol(b"n4m_context_create")?;
        let context_destroy: Symbol<unsafe extern "C" fn(N4mHandle)> =
            self.symbol(b"n4m_context_destroy")?;
        let config_create: Symbol<unsafe extern "C" fn(*mut N4mHandle) -> N4mStatus> =
            self.symbol(b"n4m_config_create")?;
        let config_destroy: Symbol<unsafe extern "C" fn(N4mHandle)> =
            self.symbol(b"n4m_config_destroy")?;
        let set_algorithm: Symbol<unsafe extern "C" fn(N4mHandle, i32) -> N4mStatus> =
            self.symbol(b"n4m_config_set_algorithm")?;
        let set_solver: Symbol<unsafe extern "C" fn(N4mHandle, i32) -> N4mStatus> =
            self.symbol(b"n4m_config_set_solver")?;
        let set_deflation: Symbol<unsafe extern "C" fn(N4mHandle, i32) -> N4mStatus> =
            self.symbol(b"n4m_config_set_deflation")?;
        let set_n_components: Symbol<unsafe extern "C" fn(N4mHandle, i32) -> N4mStatus> =
            self.symbol(b"n4m_config_set_n_components")?;
        let set_center_x: Symbol<unsafe extern "C" fn(N4mHandle, i32) -> N4mStatus> =
            self.symbol(b"n4m_config_set_center_x")?;
        let set_scale_x: Symbol<unsafe extern "C" fn(N4mHandle, i32) -> N4mStatus> =
            self.symbol(b"n4m_config_set_scale_x")?;
        let set_center_y: Symbol<unsafe extern "C" fn(N4mHandle, i32) -> N4mStatus> =
            self.symbol(b"n4m_config_set_center_y")?;
        let set_scale_y: Symbol<unsafe extern "C" fn(N4mHandle, i32) -> N4mStatus> =
            self.symbol(b"n4m_config_set_scale_y")?;
        let model_fit: Symbol<
            unsafe extern "C" fn(
                N4mHandle,
                N4mHandle,
                *const N4mMatrixView,
                *const N4mMatrixView,
                *mut N4mHandle,
            ) -> N4mStatus,
        > = self.symbol(b"n4m_model_fit")?;
        let model_predict: Symbol<
            unsafe extern "C" fn(
                N4mHandle,
                N4mHandle,
                *const N4mMatrixView,
                *mut N4mMatrixView,
            ) -> N4mStatus,
        > = self.symbol(b"n4m_model_predict")?;
        let model_destroy: Symbol<unsafe extern "C" fn(N4mHandle)> =
            self.symbol(b"n4m_model_destroy")?;

        let mut x_train = input.x_train.to_vec();
        let mut y_train = input.y_train.to_vec();
        let x_view = matrix_view(&mut x_train, input.train_rows, input.cols)?;
        let y_view = matrix_view(&mut y_train, input.train_rows, 1)?;
        let mut x_test = input.x_test.to_vec();
        let mut predictions = vec![0.0; input.test_rows];
        let test_view = matrix_view(&mut x_test, input.test_rows, input.cols)?;
        let mut out_view = matrix_view(&mut predictions, input.test_rows, 1)?;
        let mut ctx = NativeHandleGuard::new(*context_destroy);
        let mut cfg = NativeHandleGuard::new(*config_destroy);
        let mut model = NativeHandleGuard::new(*model_destroy);
        unsafe {
            self.check(context_create(&mut ctx.handle), "n4m_context_create", None)?;
        }
        macro_rules! checked {
            ($status:expr, $name:literal) => {
                self.check(unsafe { $status }, $name, Some(ctx.handle))?;
            };
        }
        checked!(config_create(&mut cfg.handle), "n4m_config_create");
        checked!(set_algorithm(cfg.handle, 0), "n4m_config_set_algorithm");
        let solver = match input.model_params["solver"].as_str() {
            Some("nipals") => 0,
            Some("simpls") => 1,
            Some("orthogonal_scores") => 2,
            Some("kernel_algorithm") => 3,
            Some("wide_kernel") => 4,
            Some("svd") => 5,
            Some("power") => 6,
            Some("randomized_svd") => 7,
            _ => return Err("owner PLS solver is not representable by N4MM export".into()),
        };
        checked!(set_solver(cfg.handle, solver), "n4m_config_set_solver");
        checked!(set_deflation(cfg.handle, 0), "n4m_config_set_deflation");
        checked!(
            set_n_components(cfg.handle, input.n_components),
            "n4m_config_set_n_components"
        );
        checked!(
            set_center_x(
                cfg.handle,
                i32::from(
                    input.model_params["center_x"]
                        .as_bool()
                        .ok_or("owner center_x missing")?
                )
            ),
            "n4m_config_set_center_x"
        );
        checked!(
            set_scale_x(
                cfg.handle,
                i32::from(
                    input.model_params["scale_x"]
                        .as_bool()
                        .ok_or("owner scale_x missing")?
                )
            ),
            "n4m_config_set_scale_x"
        );
        checked!(
            set_center_y(
                cfg.handle,
                i32::from(
                    input.model_params["center_y"]
                        .as_bool()
                        .ok_or("owner center_y missing")?
                )
            ),
            "n4m_config_set_center_y"
        );
        checked!(
            set_scale_y(
                cfg.handle,
                i32::from(
                    input.model_params["scale_y"]
                        .as_bool()
                        .ok_or("owner scale_y missing")?
                )
            ),
            "n4m_config_set_scale_y"
        );

        let _pipeline = if let Some(spec) = input.embedded_pipeline {
            let pipeline_create: Symbol<unsafe extern "C" fn(*mut N4mHandle) -> N4mStatus> =
                self.symbol(b"n4m_pipeline_create")?;
            let pipeline_destroy: Symbol<unsafe extern "C" fn(N4mHandle)> =
                self.symbol(b"n4m_pipeline_destroy")?;
            let pipeline_add: Symbol<
                unsafe extern "C" fn(N4mHandle, c_int, *const c_double, c_int) -> N4mStatus,
            > = self.symbol(b"n4m_pipeline_add_operator")?;
            let config_set_pipeline: Symbol<
                unsafe extern "C" fn(N4mHandle, N4mHandle) -> N4mStatus,
            > = self.symbol(b"n4m_config_set_pipeline")?;
            let mut pipeline = NativeHandleGuard::new(*pipeline_destroy);
            checked!(pipeline_create(&mut pipeline.handle), "n4m_pipeline_create");
            checked!(
                pipeline_add(pipeline.handle, 4, ptr::null(), 0),
                "n4m_pipeline_add_operator(SNV)"
            );
            let savgol = [
                f64::from(spec.savgol_window),
                f64::from(spec.savgol_poly_degree),
            ];
            checked!(
                pipeline_add(pipeline.handle, 8, savgol.as_ptr(), savgol.len() as c_int,),
                "n4m_pipeline_add_operator(SavitzkyGolay)"
            );
            checked!(
                config_set_pipeline(cfg.handle, pipeline.handle),
                "n4m_config_set_pipeline"
            );
            Some(pipeline)
        } else {
            None
        };

        let fit_status =
            unsafe { model_fit(ctx.handle, cfg.handle, &x_view, &y_view, &mut model.handle) };
        self.check(fit_status, "n4m_model_fit", Some(ctx.handle))?;

        let predict_status =
            unsafe { model_predict(ctx.handle, model.handle, &test_view, &mut out_view) };
        let predict_check = self.check(predict_status, "n4m_model_predict", Some(ctx.handle));
        let export_result = if export_model && predict_check.is_ok() {
            (|| -> Result<Vec<u8>, String> {
                let export_size: Symbol<unsafe extern "C" fn(N4mHandle, *mut usize) -> N4mStatus> =
                    self.symbol(b"n4m_model_export_size")?;
                let export_to: Symbol<
                    unsafe extern "C" fn(N4mHandle, *mut c_void, usize, *mut usize) -> N4mStatus,
                > = self.symbol(b"n4m_model_export_to_buffer")?;
                let mut len = 0usize;
                unsafe {
                    self.check(
                        export_size(model.handle, &mut len),
                        "n4m_model_export_size",
                        None,
                    )?;
                }
                if len == 0 {
                    return Err("n4m_model_export_size returned an invalid N4MM length".to_string());
                }
                let mut bytes = vec![0u8; len];
                let mut written = 0usize;
                unsafe {
                    self.check(
                        export_to(
                            model.handle,
                            bytes.as_mut_ptr().cast(),
                            bytes.len(),
                            &mut written,
                        ),
                        "n4m_model_export_to_buffer",
                        None,
                    )?;
                }
                if written == 0 || written > bytes.len() {
                    return Err(
                        "n4m_model_export_to_buffer returned an invalid N4MM length".to_string()
                    );
                }
                bytes.truncate(written);
                Ok(bytes)
            })()
        } else {
            Ok(Vec::new())
        };
        predict_check?;
        let exported = export_result?;
        Ok((predictions, export_model.then_some(exported)))
    }

    pub(crate) fn import_predict_pls(
        &self,
        model_n4mm: &[u8],
        input: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, String> {
        if model_n4mm.is_empty() {
            return Err("N4MM model payload is empty".into());
        }
        let mut x = input.to_vec();
        let mut out = vec![0.0; rows];
        let x_view = matrix_view(&mut x, rows, cols)?;
        let mut out_view = matrix_view(&mut out, rows, 1)?;
        let context_create: Symbol<unsafe extern "C" fn(*mut N4mHandle) -> N4mStatus> =
            self.symbol(b"n4m_context_create")?;
        let context_destroy: Symbol<unsafe extern "C" fn(N4mHandle)> =
            self.symbol(b"n4m_context_destroy")?;
        let import: Symbol<
            unsafe extern "C" fn(N4mHandle, *const c_void, usize, *mut N4mHandle) -> N4mStatus,
        > = self.symbol(b"n4m_model_import_from_buffer")?;
        let predict: Symbol<
            unsafe extern "C" fn(
                N4mHandle,
                N4mHandle,
                *const N4mMatrixView,
                *mut N4mMatrixView,
            ) -> N4mStatus,
        > = self.symbol(b"n4m_model_predict")?;
        let model_destroy: Symbol<unsafe extern "C" fn(N4mHandle)> =
            self.symbol(b"n4m_model_destroy")?;
        let mut ctx = NativeHandleGuard::new(*context_destroy);
        unsafe {
            self.check(context_create(&mut ctx.handle), "n4m_context_create", None)?;
        }
        let mut model = NativeHandleGuard::new(*model_destroy);
        let import_result = unsafe {
            self.check(
                import(
                    ctx.handle,
                    model_n4mm.as_ptr().cast(),
                    model_n4mm.len(),
                    &mut model.handle,
                ),
                "n4m_model_import_from_buffer",
                Some(ctx.handle),
            )
        };
        import_result?;
        #[cfg(test)]
        NATIVE_MODEL_IMPORTS.set(NATIVE_MODEL_IMPORTS.get() + 1);
        let prediction = unsafe {
            self.check(
                predict(ctx.handle, model.handle, &x_view, &mut out_view),
                "n4m_model_predict",
                Some(ctx.handle),
            )
        };
        prediction?;
        #[cfg(test)]
        NATIVE_MODEL_PREDICTS.set(NATIVE_MODEL_PREDICTS.get() + 1);
        Ok(out)
    }

    fn symbol<T>(&self, name: &[u8]) -> Result<Symbol<'_, T>, String> {
        unsafe { self.library.get::<T>(name) }.map_err(|error| {
            format!(
                "could not load symbol {}: {error}",
                String::from_utf8_lossy(name)
            )
        })
    }

    fn check(
        &self,
        status: N4mStatus,
        function_name: &str,
        ctx: Option<N4mHandle>,
    ) -> Result<(), String> {
        if status == N4M_OK {
            return Ok(());
        }
        let status_to_string: Result<Symbol<unsafe extern "C" fn(N4mStatus) -> *const c_char>, _> =
            unsafe { self.library.get(b"n4m_status_to_string") };
        let status_text = status_to_string
            .ok()
            .and_then(|func| unsafe { c_string(func(status)) })
            .unwrap_or_else(|| format!("status {status}"));
        let context_error = ctx.filter(|handle| !handle.is_null()).and_then(|handle| {
            let last_error: Result<Symbol<unsafe extern "C" fn(N4mHandle) -> *const c_char>, _> =
                unsafe { self.library.get(b"n4m_context_last_error") };
            last_error
                .ok()
                .and_then(|func| unsafe { c_string(func(handle)) })
                .filter(|message| !message.is_empty())
        });
        match context_error {
            Some(message) => Err(format!("{function_name} failed: {status_text}: {message}")),
            None => Err(format!("{function_name} failed: {status_text}")),
        }
    }
}

fn matrix_view(data: &mut [f64], rows: usize, cols: usize) -> Result<N4mMatrixView, String> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("matrix dimensions {rows}x{cols} overflow usize"))?;
    if data.len() != expected {
        return Err(format!(
            "matrix length {} does not match {rows}x{cols}",
            data.len()
        ));
    }
    Ok(N4mMatrixView {
        data: data.as_mut_ptr().cast::<c_void>(),
        rows: i64::try_from(rows).map_err(|_| format!("row count {rows} is outside i64 range"))?,
        cols: i64::try_from(cols)
            .map_err(|_| format!("column count {cols} is outside i64 range"))?,
        row_stride: i64::try_from(cols)
            .map_err(|_| format!("column count {cols} is outside i64 range"))?,
        col_stride: 1,
        dtype: N4M_DTYPE_F64,
        reserved0: 0,
    })
}

unsafe fn c_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        None
    } else {
        Some(CStr::from_ptr(ptr).to_string_lossy().into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::matrix_view;

    #[test]
    fn matrix_view_rejects_invalid_input_before_any_native_handle_is_created() {
        let mut values = Vec::new();
        let error = matrix_view(&mut values, 1, 1).unwrap_err();
        assert!(error.contains("does not match"));
    }

    #[test]
    fn matrix_view_refuses_dimension_overflow_before_native_handle_creation() {
        let mut values = Vec::new();
        let error = matrix_view(&mut values, usize::MAX, 2).unwrap_err();
        assert!(error.contains("overflow"));
    }
}
