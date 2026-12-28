//! Typed spectra through an n4m role recipe.
//!
//! [`N4mRolePipeline::fit_spectra`] fits a recipe on [`Spectra`] (ordered
//! sample IDs, row-major values, one axis value per column and the axis
//! unit) and gives the axis to the steps whose manifest declares the `axis`
//! fit input. [`N4mRolePipeline::transform_spectra`] transforms held-out
//! spectra on the fitted axis and labels the output with an axis that Core
//! reads from Methods, never computes: for every transformer or selector,
//! in order,
//!
//! - the manifest declares `column_aligned` (ABI 2.24) and the fitted widths
//!   are equal: output column j keeps input axis position j, the rule of the
//!   Core WASM same-axis route; or
//! - the step's own fitted state publishes the fit-result entry `axis`, the
//!   coordinate of each output column, in the unit `axis_unit` when the
//!   method converts units and else in the unit of its fit axis; it must
//!   also publish the `fit_axis` that the held-out axis is verified against.
//!
//! A step that declares the `axis` fit input (it consumed the calibration
//! axis) is checked against the coordinates its fitted state keeps: the
//! fit-result entries `fit_axis` and `fit_axis_columns` must equal the
//! held-out axis at those columns. A state that does not publish `fit_axis`
//! (a Methods library older than this contract) is refused, in memory and
//! after restore alike. Core reads one step's state, only for the steps that
//! need it.
//!
//! Source-column proof: `fit_axis_columns` names the input columns whose
//! coordinates the state keeps, which can be fewer than the input width.
//! Under a resampler crop they are the kept source columns only; the state
//! proves those coordinates and none of the discarded columns, which the
//! step does not read. In memory, [`N4mRolePipeline::fit_spectra`] also
//! requires the whole held-out axis to equal the fit axis.
//!
//! Units: the unit of the axis that such a step consumed must be recorded.
//! A published `fit_axis_unit` must equal the held-out unit. Without one,
//! the unit is known only in memory, where `fit_spectra` recorded the fit
//! unit and requires it again; after a restore (an envelope persists neither
//! the axis nor the unit) or after an untyped fit, such a step is refused
//! rather than relabelled with the caller's unit. Methods currently records
//! `fit_axis_unit` for the unit conversion (with `axis_unit`), not for the
//! unit-agnostic resampler or splice correction. A column-aligned step that
//! does not take the axis fit input keeps its input axis and unit as the
//! caller declares them, with no fit-unit check after a restore; untyped
//! transforms are unchanged.
//!
//! Any other step is refused by name: its output columns have no axis that
//! Methods states (for example a discretizer, whose outputs are bin codes).
//! Sample filters are identity at transform time.
//!
//! Projections. [`N4mRolePipeline::component_scores`] returns the output of
//! a recipe whose last transformer projects the spectra onto components
//! (for example the LVSE / GCU spectral encoding role): the typed
//! `component_scores` result, one row per input sample ID and one column per
//! component in the output order of Methods, numbered from 1. That number is
//! the output order, not a spectral coordinate.
//!
//! Row inputs. [`RowInputs`] carries the named per-sample inputs of the
//! Methods fit-input contract that a typed fit or transform routes to the
//! steps declaring them: `external_parameter` (Methods ABI 2.28, the
//! measured d of EPO). Its sample IDs must be the spectra sample IDs in the
//! same order; any other alignment is refused, never reordered.

use super::{
    context, matrix, native, recipe_step, roles, Context, N4mRolePipeline, RoleTarget, Value,
};
use n4m::roles::{Estimator, FitInput, FitInputs, InputRequirement, MethodResult, RoleStepInfo};

/// `N4M_CAP_COLUMN_ALIGNED` (Methods ABI 2.24): output column j of the
/// fitted transformer or selector is input axis position j.
const CAP_COLUMN_ALIGNED: u64 = 1 << 11;
/// Fit-result entries of the Methods spectral coordinate contract.
const AXIS: &str = "axis";
const AXIS_UNIT: &str = "axis_unit";
const FIT_AXIS: &str = "fit_axis";
const FIT_AXIS_COLUMNS: &str = "fit_axis_columns";
const FIT_AXIS_UNIT: &str = "fit_axis_unit";

/// Spectra on a declared axis.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectra {
    /// One unique ID per row, in row order.
    pub sample_ids: Vec<String>,
    /// Row-major values, `sample_ids.len()` x `axis.len()`.
    pub values: Vec<f64>,
    /// One finite value per column.
    pub axis: Vec<f64>,
    pub axis_unit: String,
}

impl Spectra {
    pub fn rows(&self) -> usize {
        self.sample_ids.len()
    }

    pub fn cols(&self) -> usize {
        self.axis.len()
    }

    fn check(&self) -> Result<(), String> {
        let mut ids: Vec<&str> = self.sample_ids.iter().map(String::as_str).collect();
        ids.sort_unstable();
        if ids.is_empty() || ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("spectra need unique sample IDs, one per row".into());
        }
        if self.axis.is_empty() || !self.axis.iter().all(|value| value.is_finite()) {
            return Err("spectra need one finite axis value per column".into());
        }
        if self.axis_unit.is_empty() {
            return Err("spectra need an axis unit".into());
        }
        if Some(self.values.len()) != self.rows().checked_mul(self.cols()) {
            return Err(format!(
                "spectra values must be {} rows x {} columns",
                self.rows(),
                self.cols()
            ));
        }
        Ok(())
    }
}

/// One value per sample, keyed by sample ID.
#[derive(Debug, Clone, PartialEq)]
pub struct RowValues {
    pub sample_ids: Vec<String>,
    pub values: Vec<f64>,
}

/// One integer value per identified sample, used for groups and inner folds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerRowValues {
    pub sample_ids: Vec<String>,
    pub values: Vec<i64>,
}

/// A separate target matrix with its own sample identities.
pub enum TargetDomain<'a> {
    Paired(&'a Spectra),
    Independent(&'a Spectra),
}

/// One ordered Methods draw stream bound to the exact fit sample order.
pub struct OrderedDraws<'a> {
    pub sample_ids: &'a [String],
    pub records: &'a [&'a [f64]],
}

/// Named operands of a standalone identified fit. Column operands follow the
/// spectra axis. Methods handles required, conditional and unused operands.
#[derive(Default)]
pub struct SpectraFitInputs<'a> {
    pub sample_weight: Option<&'a RowValues>,
    pub groups: Option<&'a IntegerRowValues>,
    pub feature_groups: Option<&'a [i64]>,
    pub blocks: Option<&'a [i64]>,
    pub target_domain: Option<TargetDomain<'a>>,
    pub fold_ids: Option<&'a IntegerRowValues>,
    pub external_parameter: Option<&'a RowValues>,
    pub draws: Option<OrderedDraws<'a>>,
}

/// Named per-sample inputs of a typed fit or transform (see the module
/// documentation). Methods validates the values and refuses an input that
/// no step of the recipe declares.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RowInputs {
    /// The Methods `external_parameter` input (ABI 2.28): the measured value
    /// of each sample, the external d of EPO.
    pub external_parameter: Option<RowValues>,
}

impl RowInputs {
    /// The external parameter values in the row order of `spectra`.
    fn external_parameter_of<'a>(&'a self, spectra: &Spectra) -> Result<Option<&'a [f64]>, String> {
        self.external_parameter
            .as_ref()
            .map(|input| {
                aligned_rows(
                    spectra,
                    &input.sample_ids,
                    &input.values,
                    "external_parameter",
                )
            })
            .transpose()
    }
}

fn aligned_rows<'a, T>(
    spectra: &Spectra,
    ids: &[String],
    values: &'a [T],
    name: &str,
) -> Result<&'a [T], String> {
    if ids != spectra.sample_ids {
        return Err(format!(
            "{name} is not aligned to the spectra: sample IDs must match in order"
        ));
    }
    if values.len() != ids.len() {
        return Err(format!(
            "{name} has {} values for {} sample IDs",
            values.len(),
            ids.len()
        ));
    }
    Ok(values)
}

/// The typed `component_scores` result of a projection (see
/// [`N4mRolePipeline::component_scores`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentScores {
    /// The input sample IDs, in order.
    pub sample_ids: Vec<String>,
    /// Row-major scores, `sample_ids.len()` x `components.len()`.
    pub values: Vec<f64>,
    /// The output order of each column, from 1.
    pub components: Vec<i64>,
}

/// The typed `calibration-keep-mask` result of a fit (input partition
/// `fit`): see [`N4mRolePipeline::calibration_retention`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalibrationRetention {
    /// The fit sample IDs, in fit order.
    pub sample_ids: Vec<String>,
    /// One flag per fit sample ID: true when every sample filter kept it.
    pub values: Vec<bool>,
    /// The kept sample IDs, in fit order.
    pub retained_ids: Vec<String>,
}

/// The Methods fact that gives a step its output axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectralAxisBasis {
    /// The manifest declares `column_aligned`; the step keeps its input axis.
    ColumnAligned,
    /// The fitted state publishes the fit-result entry `axis`.
    OwnerFitResult,
}

/// Axis provenance of one transformer or selector of the recipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpectralAxisStep {
    /// Recipe step index.
    pub step: usize,
    pub method_id: String,
    pub basis: SpectralAxisBasis,
    /// The step took the axis fit input; its fitted state's `fit_axis`
    /// matched the held-out axis at `fit_axis_columns` (possibly a subset
    /// of the input columns, such as a crop) and the unit was verified,
    /// against `fit_axis_unit` or, in memory only, the `fit_spectra` unit.
    /// False for a column-aligned step that does not take the axis fit
    /// input: it keeps the input axis, whatever its provenance.
    pub fit_axis_verified: bool,
}

/// Transformed held-out spectra and the provenance of their axis.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformedSpectra {
    /// The input sample IDs, in order, on the output axis and unit. A unit
    /// that no step publishes is the input unit as declared by the caller
    /// (see the module documentation).
    pub spectra: Spectra,
    pub axis_steps: Vec<SpectralAxisStep>,
}

/// The coordinate entries that one fitted state publishes.
pub(crate) struct OwnerCoordinates {
    pub(crate) axis: Option<Vec<f64>>,
    pub(crate) axis_unit: Option<String>,
    fit_axis: Option<(Vec<f64>, Vec<i64>)>,
    fit_axis_unit: Option<String>,
}

impl OwnerCoordinates {
    pub(crate) fn read(result: Option<&MethodResult>, label: &str) -> Result<Self, String> {
        let mut coordinates = Self {
            axis: None,
            axis_unit: None,
            fit_axis: None,
            fit_axis_unit: None,
        };
        let Some(result) = result else {
            return Ok(coordinates);
        };
        let names: Vec<String> = result
            .entries()
            .map_err(native)?
            .into_iter()
            .map(|entry| entry.name)
            .collect();
        let has = |name: &str| names.iter().any(|entry| entry == name);
        let row = |name: &str| -> Result<Option<Vec<f64>>, String> {
            if !has(name) {
                return Ok(None);
            }
            let matrix = result.double_matrix(name).map_err(native)?;
            if matrix.rows != 1 || matrix.data.is_empty() {
                return Err(format!(
                    "{label}: the fit-result entry {name} is not one row"
                ));
            }
            Ok(Some(matrix.data))
        };
        let label_of = |name: &str| -> Result<Option<String>, String> {
            if !has(name) {
                return Ok(None);
            }
            match result.string_vector(name).map_err(native)?.as_slice() {
                [unit] if !unit.is_empty() => Ok(Some(unit.clone())),
                _ => Err(format!(
                    "{label}: the fit-result entry {name} is not one unit"
                )),
            }
        };
        coordinates.axis = row(AXIS)?;
        coordinates.axis_unit = label_of(AXIS_UNIT)?;
        coordinates.fit_axis_unit = label_of(FIT_AXIS_UNIT)?;
        if let Some(values) = row(FIT_AXIS)? {
            let columns = result.int64_vector(FIT_AXIS_COLUMNS).map_err(native)?;
            if columns.len() != values.len() {
                return Err(format!(
                    "{label}: {FIT_AXIS} has {} values for {} columns",
                    values.len(),
                    columns.len()
                ));
            }
            coordinates.fit_axis = Some((values, columns));
        }
        Ok(coordinates)
    }
}

impl N4mRolePipeline {
    /// Fit `recipe` on `spectra`. Their axis reaches the steps whose
    /// manifest declares the `axis` fit input; Methods routes and validates
    /// it. [`Self::transform_spectra`] then requires the same axis and unit.
    pub fn fit_spectra(
        recipe: &Value,
        spectra: &Spectra,
        y: &RoleTarget,
        feature_names: Option<&[&str]>,
    ) -> Result<Self, String> {
        Self::fit_spectra_with_rows(recipe, spectra, y, feature_names, &RowInputs::default())
    }

    /// [`Self::fit_spectra`] with named per-sample inputs, aligned by sample
    /// ID and routed to the steps that declare them (Methods validates them).
    pub fn fit_spectra_with_rows(
        recipe: &Value,
        spectra: &Spectra,
        y: &RoleTarget,
        feature_names: Option<&[&str]>,
        rows: &RowInputs,
    ) -> Result<Self, String> {
        Self::fit_spectra_with_inputs(
            recipe,
            spectra,
            Some(y),
            feature_names,
            &SpectraFitInputs {
                external_parameter: rows.external_parameter.as_ref(),
                ..Default::default()
            },
        )
    }

    /// Fit on a named cohort, using the native role pipeline for admission and fit.
    pub fn fit_spectra_with_inputs(
        recipe: &Value,
        spectra: &Spectra,
        y: Option<&RoleTarget>,
        feature_names: Option<&[&str]>,
        operands: &SpectraFitInputs<'_>,
    ) -> Result<Self, String> {
        spectra.check()?;
        let ctx = context()?;
        let mut uses_axis = false;
        for token in recipe
            .get("pipeline")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let (method_id, _) = recipe_step(&ctx, token)?;
            let info = roles::method_info(&method_id).map_err(native)?;
            uses_axis |= info.input(FitInput::Axis) != InputRequirement::None;
        }
        let mut inputs = FitInputs::new(matrix(&spectra.values, spectra.rows(), spectra.cols())?);
        if uses_axis {
            inputs = inputs.axis(&spectra.axis);
        }
        if let Some(values) = operands.external_parameter {
            inputs = inputs.external_parameter(aligned_rows(
                spectra,
                &values.sample_ids,
                &values.values,
                "external_parameter",
            )?);
        }
        if let Some(values) = operands.sample_weight {
            inputs = inputs.sample_weight(aligned_rows(
                spectra,
                &values.sample_ids,
                &values.values,
                "sample_weight",
            )?);
        }
        if let Some(values) = operands.groups {
            inputs = inputs.groups(aligned_rows(
                spectra,
                &values.sample_ids,
                &values.values,
                "groups",
            )?);
        }
        if let Some(values) = operands.fold_ids {
            inputs = inputs.fold_ids(aligned_rows(
                spectra,
                &values.sample_ids,
                &values.values,
                "fold_ids",
            )?);
        }
        if let Some(values) = operands.feature_groups {
            inputs = inputs.feature_groups(values);
        }
        if let Some(values) = operands.blocks {
            inputs = inputs.blocks(values);
        }
        if let Some(domain) = &operands.target_domain {
            let target = match domain {
                TargetDomain::Paired(target) => {
                    if target.sample_ids != spectra.sample_ids {
                        return Err("Paired target domain sample IDs must match the fit sample IDs in order".into());
                    }
                    target
                }
                TargetDomain::Independent(target) => target,
            };
            target.check()?;
            if target.axis_unit != spectra.axis_unit || target.axis != spectra.axis {
                return Err("Target domain must share the fit feature axis and unit".into());
            }
            inputs = inputs.x_target(matrix(&target.values, target.rows(), target.cols())?);
        }
        if let Some(draws) = &operands.draws {
            if draws.sample_ids != spectra.sample_ids
                || draws.records.is_empty()
                || draws.records.iter().any(|record| record.is_empty())
            {
                return Err(
                    "Ordered draws require nonempty records and the exact fit sample IDs".into(),
                );
            }
            inputs = inputs.draws(draws.records);
        }
        let mut fitted = match y {
            Some(y) => Self::fit_target(recipe, inputs, feature_names, y)?,
            None => Self::fit_prepared(recipe, &inputs, feature_names, None)?,
        };
        fitted.fit_axis = Some((spectra.axis.clone(), spectra.axis_unit.clone()));
        fitted.fit_sample_ids = Some(spectra.sample_ids.clone());
        Ok(fitted)
    }

    /// The calibration keep mask of a [`Self::fit_spectra`] fit, as the
    /// typed `calibration-keep-mask` result: the fit sample IDs in fit
    /// order, one flag per ID (true when every sample filter of the recipe
    /// kept the row) and the kept IDs in order. The flags are the Methods
    /// role-pipeline fit keep mask (ABI 2.27) of this very fit, mapped to the
    /// caller's IDs by row; they cover the fit rows only. Refused after an
    /// untyped fit or an envelope restore (no fit sample IDs; the mask is not
    /// in N4ME states).
    pub fn calibration_retention(&self) -> Result<CalibrationRetention, String> {
        let sample_ids = self.fit_sample_ids.as_ref().ok_or(
            "calibration retention maps the Methods fit keep mask to the sample IDs given to \
             fit_spectra; this pipeline was fitted untyped or restored from an envelope, so it \
             has no fit sample IDs",
        )?;
        let ctx = context()?;
        let values = self
            .pipeline
            .fit_keep_mask(&ctx, sample_ids.len())
            .map_err(native)?;
        if values.len() != sample_ids.len() {
            return Err(format!(
                "Methods returned {} keep-mask entries for {} fit rows",
                values.len(),
                sample_ids.len()
            ));
        }
        let retained_ids = sample_ids
            .iter()
            .zip(&values)
            .filter(|(_, &keep)| keep)
            .map(|(id, _)| id.clone())
            .collect();
        Ok(CalibrationRetention {
            sample_ids: sample_ids.clone(),
            values,
            retained_ids,
        })
    }

    /// The coordinate entries of one step's own fitted state, read back in
    /// memory from that state only.
    fn owner_coordinates(
        &self,
        ctx: &Context,
        step: &RoleStepInfo,
        label: &str,
    ) -> Result<OwnerCoordinates, String> {
        let state = step
            .state_index
            .ok_or_else(|| format!("{label}: no fitted state"))?;
        let bytes = self
            .pipeline
            .export_state(ctx, state, step.contains_training_rows)
            .map_err(native)?;
        let estimator = Estimator::from_n4me(ctx, &bytes).map_err(native)?;
        let result = estimator.fit_result().map_err(native)?;
        OwnerCoordinates::read(result.as_deref(), label)
    }

    /// Transform held-out `spectra` (the transformers and selectors, as
    /// [`n4m::roles::RolePipeline::transform`]) and label the rows with
    /// their sample IDs and the columns with the axis that Methods states.
    /// Refuses spectra on another axis or unit than the fit (as recorded in
    /// memory by [`Self::fit_spectra`] or as published by the fitted
    /// states), and any step without a Methods axis fact. After a restore,
    /// a step that consumed the calibration axis needs a published
    /// `fit_axis_unit`; column-aligned steps without the axis fit input
    /// keep the caller's unit.
    pub fn transform_spectra(
        &self,
        spectra: &Spectra,
        feature_names: Option<&[&str]>,
    ) -> Result<TransformedSpectra, String> {
        self.transform_spectra_with_rows(spectra, feature_names, &RowInputs::default())
    }

    /// [`Self::transform_spectra`] with the named per-sample inputs of the
    /// held-out rows (aligned by sample ID). The steps that declare one
    /// transform with it (EPO with the measured d of each row); without it
    /// they apply their calibration-only transform.
    pub fn transform_spectra_with_rows(
        &self,
        spectra: &Spectra,
        feature_names: Option<&[&str]>,
        rows: &RowInputs,
    ) -> Result<TransformedSpectra, String> {
        spectra.check()?;
        let external_parameter = rows.external_parameter_of(spectra)?;
        if let Some((axis, unit)) = &self.fit_axis {
            if *axis != spectra.axis || *unit != spectra.axis_unit {
                return Err("held-out spectra must be on the fitted axis and unit".into());
            }
        }
        let ctx = context()?;
        let steps = self.pipeline.steps().map_err(native)?;
        let (mut axis, mut unit) = (spectra.axis.clone(), spectra.axis_unit.clone());
        let mut axis_steps = Vec::new();
        // The terminal step's input is the transform output.
        for (index, step) in steps.iter().enumerate().take(steps.len().saturating_sub(1)) {
            if step.role == roles::ROLE_SAMPLE_FILTER {
                continue;
            }
            let label = format!("step {index} ({})", step.method_id);
            if step.n_features_in != axis.len() {
                return Err(format!(
                    "{label}: fitted on {} columns, the axis has {} values",
                    step.n_features_in,
                    axis.len()
                ));
            }
            let info = roles::method_info(&step.method_id).map_err(native)?;
            let declares_axis = info.input(FitInput::Axis) != InputRequirement::None;
            let aligned =
                info.capabilities & CAP_COLUMN_ALIGNED != 0 && step.n_features_out == axis.len();
            let owner = if declares_axis || !aligned {
                Some(self.owner_coordinates(&ctx, step, &label)?)
            } else {
                None
            };
            let mut fit_axis_verified = false;
            if declares_axis {
                let owner = owner.as_ref().expect("read for every axis-input step");
                match &owner.fit_axis {
                    Some((values, columns)) => {
                        let matches = values.iter().zip(columns).all(|(value, column)| {
                            usize::try_from(*column)
                                .ok()
                                .and_then(|column| axis.get(column))
                                == Some(value)
                        });
                        if !matches {
                            return Err(format!(
                                "{label}: the held-out axis differs from the {FIT_AXIS} that \
                                 the fitted state keeps"
                            ));
                        }
                        match &owner.fit_axis_unit {
                            Some(fit_unit) if *fit_unit != unit => {
                                return Err(format!(
                                    "{label}: the fitted state requires axis unit {fit_unit}, \
                                     the held-out axis is in {unit}"
                                ));
                            }
                            Some(_) => {}
                            // fit_spectra recorded the fit unit in memory and
                            // the held-out unit was checked against it above.
                            None if self.fit_axis.is_some() => {}
                            None => {
                                return Err(format!(
                                    "{label}: takes the axis fit input but its fitted state \
                                     records no {FIT_AXIS_UNIT}, so the unit of the held-out \
                                     axis cannot be verified after a restore"
                                ));
                            }
                        }
                        fit_axis_verified = true;
                    }
                    // Also after fit_spectra: Methods states the coordinates
                    // and the unit that its own output axis is relative to.
                    None => {
                        return Err(format!(
                            "{label}: takes the axis fit input but its fitted state publishes \
                             no {FIT_AXIS}, so the held-out axis cannot be verified"
                        ));
                    }
                }
            }
            let basis = if aligned {
                SpectralAxisBasis::ColumnAligned
            } else {
                let owner = owner.expect("read for every step that is not column-aligned");
                let Some(published) = owner.axis else {
                    return Err(format!(
                        "{label}: Methods neither declares column_aligned nor publishes the \
                         output axis, so the output columns have no axis"
                    ));
                };
                // An absent axis_unit means the unit of the fit axis, so the
                // fit axis must be the verified held-out axis.
                if !fit_axis_verified {
                    return Err(format!(
                        "{label}: publishes an output {AXIS} without a {FIT_AXIS} that the \
                         held-out axis was verified against"
                    ));
                }
                if published.len() != step.n_features_out {
                    return Err(format!(
                        "{label}: the published axis has {} values for {} output columns",
                        published.len(),
                        step.n_features_out
                    ));
                }
                axis = published;
                if let Some(target) = owner.axis_unit {
                    unit = target;
                }
                SpectralAxisBasis::OwnerFitResult
            };
            axis_steps.push(SpectralAxisStep {
                step: index,
                method_id: step.method_id.clone(),
                basis,
                fit_axis_verified,
            });
        }
        let out = self.transform_rows(&ctx, spectra, feature_names, external_parameter)?;
        if out.rows != spectra.rows() || out.cols != axis.len() {
            return Err(format!(
                "transform returned {} x {} values for {} rows on {} axis values",
                out.rows,
                out.cols,
                spectra.rows(),
                axis.len()
            ));
        }
        Ok(TransformedSpectra {
            spectra: Spectra {
                sample_ids: spectra.sample_ids.clone(),
                values: out.data,
                axis,
                axis_unit: unit,
            },
            axis_steps,
        })
    }

    fn transform_rows(
        &self,
        ctx: &Context,
        spectra: &Spectra,
        feature_names: Option<&[&str]>,
        external_parameter: Option<&[f64]>,
    ) -> Result<n4m::Matrix, String> {
        let x = matrix(&spectra.values, spectra.rows(), spectra.cols())?;
        match external_parameter {
            None => self.pipeline.transform(ctx, x, feature_names),
            Some(values) => self.pipeline.transform_with_inputs(
                ctx,
                &FitInputs::new(x).external_parameter(values),
                feature_names,
            ),
        }
        .map_err(native)
    }

    /// The `component_scores` of held-out `spectra`: the output of the
    /// transformers and selectors when the last of them projects onto
    /// components (its manifest does not declare `column_aligned`, as the
    /// LVSE / GCU spectral encoding role). One row per input sample ID, in
    /// order; the columns are numbered from 1 in the Methods output order.
    /// The spectra must be on the axis and unit recorded by
    /// [`Self::fit_spectra`] (refused after an untyped fit or a restore,
    /// where the input axis cannot be verified). Column-aligned outputs are
    /// spectra: use [`Self::transform_spectra`].
    pub fn component_scores(
        &self,
        spectra: &Spectra,
        feature_names: Option<&[&str]>,
        rows: &RowInputs,
    ) -> Result<ComponentScores, String> {
        spectra.check()?;
        let external_parameter = rows.external_parameter_of(spectra)?;
        let Some((axis, unit)) = &self.fit_axis else {
            return Err(
                "component scores need the axis and unit recorded by fit_spectra; this \
                        pipeline was fitted untyped or restored from an envelope"
                    .into(),
            );
        };
        if *axis != spectra.axis || *unit != spectra.axis_unit {
            return Err("held-out spectra must be on the fitted axis and unit".into());
        }
        let steps = self.pipeline.steps().map_err(native)?;
        let last = steps
            .iter()
            .take(steps.len().saturating_sub(1))
            .rev()
            .find(|step| step.role != roles::ROLE_SAMPLE_FILTER)
            .ok_or("the recipe has no transformer: it produces no component scores")?;
        let info = roles::method_info(&last.method_id).map_err(native)?;
        if info.capabilities & CAP_COLUMN_ALIGNED != 0 {
            return Err(format!(
                "{} is column-aligned: its output is spectra on the input axis, not component \
                 scores; use transform_spectra",
                last.method_id
            ));
        }
        let ctx = context()?;
        let out = self.transform_rows(&ctx, spectra, feature_names, external_parameter)?;
        if out.rows != spectra.rows() || out.cols != last.n_features_out {
            return Err(format!(
                "transform returned {} x {} values for {} rows and {} components",
                out.rows,
                out.cols,
                spectra.rows(),
                last.n_features_out
            ));
        }
        Ok(ComponentScores {
            sample_ids: spectra.sample_ids.clone(),
            values: out.data,
            components: (1..=out.cols as i64).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::configured;
    use super::*;
    use serde_json::json;

    const RIDGE: &str = "n4m:models.regularized.ridge";

    fn recipe(transform: Value) -> Value {
        json!({"pipeline": [transform, {"class": RIDGE, "params": {"alpha": 0.125}}]})
    }

    fn spectra(prefix: &str, values: &[&[f64]], axis: &[f64], unit: &str) -> Spectra {
        Spectra {
            sample_ids: (1..=values.len())
                .map(|i| format!("{prefix}-{i}"))
                .collect(),
            values: values.iter().flat_map(|row| row.iter().copied()).collect(),
            axis: axis.to_vec(),
            axis_unit: unit.into(),
        }
    }

    fn ordinal(rows: usize) -> RoleTarget {
        RoleTarget::Values {
            data: (0..rows).map(|row| row as f64).collect(),
            cols: 1,
        }
    }

    const NM: [f64; 3] = [1000.0, 1250.0, 2000.0];

    fn calibration(unit: &str) -> Spectra {
        spectra(
            "fit",
            &[&[1.0, 2.0, 3.0], &[2.0, 1.0, 5.0], &[0.5, 4.0, 1.0]],
            &NM,
            unit,
        )
    }

    fn held_out(axis: &[f64], unit: &str) -> Spectra {
        spectra(
            "evaluate",
            &[&[7.0, 8.0, 9.0], &[-1.0, 0.0, 4.5]],
            axis,
            unit,
        )
    }

    fn nm_to_wavenumber() -> Value {
        recipe(
            json!({"class": "n4m:preprocessing.resampling.axis_unit_conversion",
                      "params": {"source_unit": "nm", "target_unit": "cm-1",
                                 "spectral_density": false}}),
        )
    }

    fn restored(fitted: &N4mRolePipeline) -> N4mRolePipeline {
        N4mRolePipeline::from_json(&fitted.to_json(false).unwrap()).unwrap()
    }

    #[test]
    fn axis_unit_conversion_labels_held_out_spectra_with_the_owner_axis() {
        if !configured() {
            return;
        }
        let fitted = N4mRolePipeline::fit_spectra(
            &nm_to_wavenumber(),
            &calibration("nm"),
            &ordinal(3),
            None,
        )
        .unwrap();
        let out = fitted
            .transform_spectra(&held_out(&NM, "nm"), None)
            .unwrap();
        // 1e7 / nm, ascending: the columns come in reverse order, values unchanged.
        assert_eq!(out.spectra.axis, vec![5000.0, 8000.0, 10000.0]);
        assert_eq!(out.spectra.axis_unit, "cm-1");
        assert_eq!(out.spectra.sample_ids, vec!["evaluate-1", "evaluate-2"]);
        assert_eq!((out.spectra.rows(), out.spectra.cols()), (2, 3));
        assert_eq!(out.spectra.values, vec![9.0, 8.0, 7.0, 4.5, 0.0, -1.0]);
        assert_eq!(
            out.axis_steps,
            vec![SpectralAxisStep {
                step: 0,
                method_id: "preprocessing.resampling.axis_unit_conversion".into(),
                basis: SpectralAxisBasis::OwnerFitResult,
                fit_axis_verified: true,
            }]
        );
        // A restored envelope records no Core axis; the fitted state does.
        let cold = restored(&fitted)
            .transform_spectra(&held_out(&NM, "nm"), None)
            .unwrap();
        assert_eq!(cold, out);
    }

    #[test]
    fn column_aligned_transformer_keeps_the_input_axis() {
        if !configured() {
            return;
        }
        let snv = recipe(json!("n4m:preprocessing.scatter.snv"));
        let fitted =
            N4mRolePipeline::fit_spectra(&snv, &calibration("nm"), &ordinal(3), None).unwrap();
        let input = held_out(&NM, "nm");
        let out = fitted.transform_spectra(&input, None).unwrap();
        assert_eq!(out.spectra.axis, NM.to_vec());
        assert_eq!(out.spectra.axis_unit, "nm");
        assert_eq!(out.spectra.sample_ids, input.sample_ids);
        let x = matrix(&input.values, 2, 3).unwrap();
        let ctx = Context::new().unwrap();
        assert_eq!(
            out.spectra.values,
            fitted.pipeline().transform(&ctx, x, None).unwrap().data
        );
        assert_eq!(out.axis_steps[0].basis, SpectralAxisBasis::ColumnAligned);
        assert!(!out.axis_steps[0].fit_axis_verified);
        // No calibration axis consumed: a restore keeps the caller's axis.
        assert_eq!(
            restored(&fitted).transform_spectra(&input, None).unwrap(),
            out
        );
    }

    /// After a restore, a step that consumed the calibration axis without a
    /// recorded fit-axis unit is refused in the correct unit and in another.
    fn assert_restored_unit_unrecorded(cold: &N4mRolePipeline, method: &str) {
        for unit in ["nm", "cm-1"] {
            let error = cold
                .transform_spectra(&held_out(&NM, unit), None)
                .unwrap_err();
            assert!(
                error.contains(&format!("step 0 ({method})"))
                    && error.contains("records no fit_axis_unit"),
                "{error}"
            );
        }
    }

    /// The untyped transform of a restored pipeline is unchanged.
    fn assert_untyped_replay(cold: &N4mRolePipeline, input: &Spectra, values: &[f64]) {
        let x = matrix(&input.values, input.rows(), input.cols()).unwrap();
        let ctx = Context::new().unwrap();
        assert_eq!(
            cold.pipeline().transform(&ctx, x, None).unwrap().data,
            values
        );
    }

    #[test]
    fn resampler_output_is_the_owner_grid_in_the_fit_unit() {
        if !configured() {
            return;
        }
        let resampler = recipe(json!({"class": "n4m:preprocessing.resampling.resampler",
                                      "params": {"target_wavelengths": [1100.0, 1900.0]}}));
        let fitted =
            N4mRolePipeline::fit_spectra(&resampler, &calibration("nm"), &ordinal(3), None)
                .unwrap();
        let input = held_out(&NM, "nm");
        let out = fitted.transform_spectra(&input, None).unwrap();
        assert_eq!(out.spectra.axis, vec![1100.0, 1900.0]);
        assert_eq!(out.spectra.axis_unit, "nm");
        assert_eq!(out.spectra.sample_ids, input.sample_ids);
        let x = matrix(&input.values, 2, 3).unwrap();
        let ctx = Context::new().unwrap();
        assert_eq!(
            out.spectra.values,
            fitted.pipeline().transform(&ctx, x, None).unwrap().data
        );
        assert_eq!(out.axis_steps[0].basis, SpectralAxisBasis::OwnerFitResult);
        assert!(out.axis_steps[0].fit_axis_verified);
        let cold = restored(&fitted);
        assert_restored_unit_unrecorded(&cold, "preprocessing.resampling.resampler");
        assert_untyped_replay(&cold, &input, &out.spectra.values);
        // Crop: the state keeps the source columns 1 and 2 only; in memory
        // fit_spectra still requires the whole held-out axis.
        let cropped = recipe(json!({"class": "n4m:preprocessing.resampling.resampler",
                                    "params": {"target_wavelengths": [1300.0, 1900.0],
                                               "use_crop": true, "crop_min": 1100.0,
                                               "crop_max": 2100.0}}));
        let fitted =
            N4mRolePipeline::fit_spectra(&cropped, &calibration("nm"), &ordinal(3), None).unwrap();
        let out = fitted.transform_spectra(&input, None).unwrap();
        assert_eq!(out.spectra.axis, vec![1300.0, 1900.0]);
        assert!(out.axis_steps[0].fit_axis_verified);
        let error = fitted
            .transform_spectra(&held_out(&[990.0, 1250.0, 2000.0], "nm"), None)
            .unwrap_err();
        assert!(error.contains("fitted axis"), "{error}");
        assert_restored_unit_unrecorded(&restored(&fitted), "preprocessing.resampling.resampler");
    }

    #[test]
    fn splice_correction_keeps_its_verified_fit_axis() {
        if !configured() {
            return;
        }
        let splice = recipe(
            json!({"class": "n4m:preprocessing.signal_conversion.splice_correction",
                                   "params": {"splices": [1100.0]}}),
        );
        let fitted =
            N4mRolePipeline::fit_spectra(&splice, &calibration("nm"), &ordinal(3), None).unwrap();
        let input = held_out(&NM, "nm");
        let out = fitted.transform_spectra(&input, None).unwrap();
        assert_eq!(out.spectra.axis, NM.to_vec());
        assert_eq!(out.spectra.axis_unit, "nm");
        assert_eq!(
            out.axis_steps[0],
            SpectralAxisStep {
                step: 0,
                method_id: "preprocessing.signal_conversion.splice_correction".into(),
                basis: SpectralAxisBasis::ColumnAligned,
                fit_axis_verified: true,
            }
        );
        let cold = restored(&fitted);
        assert_restored_unit_unrecorded(&cold, "preprocessing.signal_conversion.splice_correction");
        assert_untyped_replay(&cold, &input, &out.spectra.values);
        let shifted = [1000.0, 1250.0, 2100.0];
        let error = cold
            .transform_spectra(&held_out(&shifted, "nm"), None)
            .unwrap_err();
        assert!(error.contains("differs from the fit_axis"), "{error}");
    }

    #[test]
    fn spectra_without_a_methods_axis_fact_are_refused() {
        if !configured() {
            return;
        }
        let fitted = N4mRolePipeline::fit_spectra(
            &nm_to_wavenumber(),
            &calibration("nm"),
            &ordinal(3),
            None,
        )
        .unwrap();
        // Another axis, or the same axis in another unit, than the fit.
        let shifted = [1000.0, 1250.0, 2100.0];
        for input in [held_out(&shifted, "nm"), held_out(&NM, "um")] {
            let error = fitted.transform_spectra(&input, None).unwrap_err();
            assert!(error.contains("fitted axis"), "{error}");
        }
        // After a restore, the fitted state's coordinates refuse them.
        let cold = restored(&fitted);
        let error = cold
            .transform_spectra(&held_out(&shifted, "nm"), None)
            .unwrap_err();
        assert!(error.contains("differs from the fit_axis"), "{error}");
        let error = cold
            .transform_spectra(&held_out(&NM, "um"), None)
            .unwrap_err();
        assert!(error.contains("requires axis unit nm"), "{error}");
        let error = cold
            .transform_spectra(
                &spectra("narrow", &[&[7.0, 8.0]], &[1000.0, 1250.0], "nm"),
                None,
            )
            .unwrap_err();
        assert!(error.contains("fitted on 3 columns"), "{error}");
        // The declared source unit must name the unit of the spectra.
        let fitted = N4mRolePipeline::fit_spectra(
            &nm_to_wavenumber(),
            &calibration("um"),
            &ordinal(3),
            None,
        )
        .unwrap();
        let error = fitted
            .transform_spectra(&held_out(&NM, "um"), None)
            .unwrap_err();
        assert!(error.contains("requires axis unit nm"), "{error}");
        // Bin codes are not spectra: no axis.
        let bins = recipe(
            json!({"class": "n4m:preprocessing.resampling.kbins_discretizer",
                                 "params": {"n_bins": 2}}),
        );
        let fitted =
            N4mRolePipeline::fit_spectra(&bins, &calibration("nm"), &ordinal(3), None).unwrap();
        let error = fitted
            .transform_spectra(&held_out(&NM, "nm"), None)
            .unwrap_err();
        assert!(
            error.contains("step 0 (preprocessing.resampling.kbins_discretizer)")
                && error.contains("neither declares column_aligned"),
            "{error}"
        );
        // Malformed spectra.
        let mut duplicate = held_out(&NM, "nm");
        duplicate.sample_ids[1] = duplicate.sample_ids[0].clone();
        assert!(fitted.transform_spectra(&duplicate, None).is_err());
    }

    // Calibration retention (Methods ABI 2.27): 30 calibration rows with
    // planted target outliers at rows 4 and 17, in `order`.
    fn retention_fit(order: &dyn Fn(usize) -> usize) -> (Spectra, RoleTarget) {
        let rows: Vec<usize> = (0..30).map(order).collect();
        let values: Vec<f64> = rows
            .iter()
            .flat_map(|&i| (0..3).map(move |j| ((i * 3 + j) as f64 * 0.37).sin() + j as f64))
            .collect();
        let y = rows
            .iter()
            .map(|&i| match i {
                4 => 80.0,
                17 => -90.0,
                _ => i as f64 / 10.0,
            })
            .collect();
        let spectra = Spectra {
            sample_ids: rows.iter().map(|i| format!("cal-{i}")).collect(),
            values,
            axis: NM.to_vec(),
            axis_unit: "nm".into(),
        };
        (spectra, RoleTarget::Values { data: y, cols: 1 })
    }

    #[test]
    fn calibration_retention_is_the_fit_keep_mask_by_fit_sample_id() {
        if !configured() {
            return;
        }
        let filter = json!({"class": "n4m:filters.y_outlier", "params": {}});
        let only = json!({"pipeline": [filter]});
        let (fit, y) = retention_fit(&|k| k);
        let retention = N4mRolePipeline::fit_spectra(&only, &fit, &y, None).unwrap();
        let result = retention.calibration_retention().unwrap();
        assert_eq!(result.sample_ids, fit.sample_ids);
        let expected: Vec<String> = fit
            .sample_ids
            .iter()
            .filter(|id| *id != "cal-4" && *id != "cal-17")
            .cloned()
            .collect();
        assert_eq!(result.retained_ids, expected);
        // The same filter in front of a model keeps the same rows.
        let with_model = N4mRolePipeline::fit_spectra(&recipe(filter), &fit, &y, None).unwrap();
        assert_eq!(with_model.calibration_retention().unwrap(), result);

        // Identity, not position: permuted rows keep the same IDs.
        let (reversed, y_reversed) = retention_fit(&|k| 29 - k);
        let again = N4mRolePipeline::fit_spectra(&only, &reversed, &y_reversed, None)
            .unwrap()
            .calibration_retention()
            .unwrap();
        let by_id = |r: &CalibrationRetention| {
            let mut pairs: Vec<(String, bool)> = r
                .sample_ids
                .iter()
                .cloned()
                .zip(r.values.iter().copied())
                .collect();
            pairs.sort();
            pairs
        };
        assert_eq!(by_id(&again), by_id(&result));
        assert_ne!(again.values, result.values);

        // A retention recipe has no envelope and no prediction.
        assert!(retention.is_retention_recipe().unwrap());
        assert!(retention
            .to_json(true)
            .unwrap_err()
            .contains("sample filters only"));
        assert!(retention.predict(&fit.values, fit.rows(), None).is_err());
        // No fit sample IDs after an untyped fit or an envelope restore.
        let untyped = N4mRolePipeline::fit_recipe(
            &recipe(json!({"class": "n4m:filters.y_outlier", "params": {}})),
            &fit.values,
            fit.rows(),
            fit.cols(),
            None,
            &y,
        )
        .unwrap();
        assert!(untyped
            .calibration_retention()
            .unwrap_err()
            .contains("fit sample IDs"));
        let restored = N4mRolePipeline::from_json(&with_model.to_json(true).unwrap()).unwrap();
        assert!(restored
            .calibration_retention()
            .unwrap_err()
            .contains("fit sample IDs"));
    }

    // Methods ABI 2.28: the measured d of each row (by sample ID) reaches EPO
    // at fit and at transform, and a projection gives component scores.
    fn by_id(ids: &[String], values: &[f64], cols: usize) -> Vec<(String, Vec<f64>)> {
        let mut rows: Vec<(String, Vec<f64>)> = ids
            .iter()
            .cloned()
            .zip(values.chunks(cols).map(<[f64]>::to_vec))
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    }

    fn measured(spectra: &Spectra) -> RowInputs {
        RowInputs {
            external_parameter: Some(RowValues {
                sample_ids: spectra.sample_ids.clone(),
                values: spectra
                    .sample_ids
                    .iter()
                    .map(|id| {
                        let k: f64 = id.rsplit('-').next().unwrap().parse().unwrap();
                        0.2 + 0.03 * k - 0.001 * k * k
                    })
                    .collect(),
            }),
        }
    }

    #[test]
    fn sample_weights_reach_the_owner_in_the_declared_order() {
        if !configured() {
            return;
        }
        let (fit, target) = retention_fit(&|k| k);
        let RoleTarget::Values { data, .. } = &target else {
            unreachable!()
        };
        let recipe = json!({"pipeline":[{"class":"n4m:models.regularized.weighted_pls",
                                         "params":{"n_components":1}}]});
        let weights = RowValues {
            sample_ids: fit.sample_ids.clone(),
            values: (0..fit.rows()).map(|row| 0.25 + row as f64).collect(),
        };
        let inputs = SpectraFitInputs {
            sample_weight: Some(&weights),
            ..Default::default()
        };
        let fitted =
            N4mRolePipeline::fit_spectra_with_inputs(&recipe, &fit, Some(&target), None, &inputs)
                .unwrap();
        let x = matrix(&fit.values, fit.rows(), fit.cols()).unwrap();
        let direct = N4mRolePipeline::fit_recipe_with_inputs(
            &recipe,
            &FitInputs::new(x)
                .y(matrix(data, fit.rows(), 1).unwrap())
                .sample_weight(&weights.values),
            None,
        )
        .unwrap();
        assert_eq!(
            fitted.predict(&fit.values, fit.rows(), None).unwrap(),
            direct.predict(&fit.values, fit.rows(), None).unwrap()
        );
        let mut wrong = weights;
        wrong.sample_ids.reverse();
        let inputs = SpectraFitInputs {
            sample_weight: Some(&wrong),
            ..Default::default()
        };
        assert!(N4mRolePipeline::fit_spectra_with_inputs(
            &recipe,
            &fit,
            Some(&target),
            None,
            &inputs
        )
        .err()
        .unwrap()
        .contains("not aligned"));
    }

    #[test]
    fn external_parameter_reaches_epo_by_sample_id_and_projections_give_component_scores() {
        if !configured() {
            return;
        }
        let epo = recipe(json!({"class": "n4m:preprocessing.orthogonalization.epo",
                                "params": {"scale": true}}));
        let (fit, y) = retention_fit(&|k| k);
        let (evaluate, _) = retention_fit(&|k| (k * 7) % 30);
        let evaluate = Spectra {
            sample_ids: evaluate
                .sample_ids
                .iter()
                .map(|id| id.replace("cal", "ev"))
                .collect(),
            ..evaluate
        };
        let fitted =
            N4mRolePipeline::fit_spectra_with_rows(&epo, &fit, &y, None, &measured(&fit)).unwrap();
        let out = fitted
            .transform_spectra_with_rows(&evaluate, None, &measured(&evaluate))
            .unwrap();
        assert_eq!(out.spectra.sample_ids, evaluate.sample_ids);
        assert_eq!(out.spectra.axis, evaluate.axis);

        // The same Methods pipeline called directly, with the same d.
        let ctx = Context::new().unwrap();
        let d = measured(&fit).external_parameter.unwrap().values;
        let d_new = measured(&evaluate).external_parameter.unwrap().values;
        let x = matrix(&fit.values, fit.rows(), fit.cols()).unwrap();
        let RoleTarget::Values { data, .. } = &y else {
            unreachable!()
        };
        let mut params = roles::Params::new(&ctx, "preprocessing.orthogonalization.epo").unwrap();
        params.set("scale", &roles::ParamValue::Bool(true)).unwrap();
        let mut ridge = roles::Params::new(&ctx, "models.regularized.ridge").unwrap();
        ridge
            .set("alpha", &roles::ParamValue::Double(0.125))
            .unwrap();
        let mut direct = roles::RolePipeline::new(
            &ctx,
            &[
                ("preprocessing.orthogonalization.epo", Some(&params)),
                ("models.regularized.ridge", Some(&ridge)),
            ],
        )
        .unwrap();
        direct
            .fit(
                &ctx,
                &FitInputs::new(x)
                    .y(matrix(data, fit.rows(), 1).unwrap())
                    .external_parameter(&d),
            )
            .unwrap();
        let expected = direct
            .transform_with_inputs(
                &ctx,
                &FitInputs::new(matrix(&evaluate.values, evaluate.rows(), 3).unwrap())
                    .external_parameter(&d_new),
                None,
            )
            .unwrap();
        assert_eq!(out.spectra.values, expected.data);
        // Check the owner transform without an evaluation operand as well.
        let calibration_only = fitted.transform_spectra(&evaluate, None).unwrap();
        assert_eq!(
            calibration_only.spectra.values,
            direct
                .transform(
                    &ctx,
                    matrix(&evaluate.values, evaluate.rows(), 3).unwrap(),
                    None
                )
                .unwrap()
                .data
        );
        let mut invalid = measured(&evaluate);
        invalid.external_parameter.as_mut().unwrap().values[0] = f64::NAN;
        assert!(fitted
            .transform_spectra_with_rows(&evaluate, None, &invalid)
            .unwrap_err()
            .contains("not finite"));

        // Held-out alignment: reversed rows (and their d) give the same values by ID.
        let reversed = Spectra {
            sample_ids: evaluate.sample_ids.iter().rev().cloned().collect(),
            values: evaluate.values.chunks(3).rev().flatten().copied().collect(),
            ..evaluate.clone()
        };
        let again = fitted
            .transform_spectra_with_rows(&reversed, None, &measured(&reversed))
            .unwrap();
        assert_eq!(
            by_id(&again.spectra.sample_ids, &again.spectra.values, 3),
            by_id(&out.spectra.sample_ids, &out.spectra.values, 3)
        );
        // A d keyed by other IDs, or in another order, is refused, never reordered.
        let mut misaligned = measured(&evaluate);
        misaligned
            .external_parameter
            .as_mut()
            .unwrap()
            .sample_ids
            .reverse();
        assert!(fitted
            .transform_spectra_with_rows(&evaluate, None, &misaligned)
            .unwrap_err()
            .contains("not aligned"));
        assert!(
            N4mRolePipeline::fit_spectra_with_rows(&epo, &fit, &y, None, &measured(&evaluate))
                .err()
                .unwrap()
                .contains("not aligned")
        );
        // A recipe without a step that takes it: Methods refuses the input.
        let snv = recipe(json!({"class": "n4m:preprocessing.scatter.snv", "params": {}}));
        assert!(
            N4mRolePipeline::fit_spectra_with_rows(&snv, &fit, &y, None, &measured(&fit))
                .err()
                .unwrap()
                .contains("not used by any step")
        );
        // EPO is column-aligned: its output is spectra, not component scores.
        assert!(fitted
            .component_scores(&evaluate, None, &measured(&evaluate))
            .unwrap_err()
            .contains("column-aligned"));

        use n4m::decomposition::{SpectralEncoder, SpectralEncodingKind, SpectralEncodingOptions};
        for (params, kind) in [
            (
                json!({"kind": "lvse", "width": 3, "rank": 2}),
                SpectralEncodingKind::Lvse,
            ),
            (
                json!({"kind": "gcu", "rank": 1, "max_iter": 100, "tol": 1e-8}),
                SpectralEncodingKind::Gcu,
            ),
        ] {
            let encoding = recipe(json!({
                "class": "n4m:preprocessing.feature_selection.spectral_encoding", "params": params}));
            let fitted = N4mRolePipeline::fit_spectra(&encoding, &fit, &y, None).unwrap();
            let scores = fitted
                .component_scores(&evaluate, None, &RowInputs::default())
                .unwrap();
            let mut options = SpectralEncodingOptions::new(kind);
            match kind {
                SpectralEncodingKind::Lvse => (options.width, options.rank) = (3, 2),
                SpectralEncodingKind::Gcu => {
                    (options.rank, options.iterations, options.tolerance) = (1, 100, 1e-8)
                }
            }
            let mut encoder = SpectralEncoder::new(options).unwrap();
            encoder
                .fit(matrix(&fit.values, fit.rows(), 3).unwrap())
                .unwrap();
            let standalone = encoder
                .transform(matrix(&evaluate.values, evaluate.rows(), 3).unwrap())
                .unwrap();
            assert_eq!(scores.values, standalone.data);
            assert_eq!(scores.sample_ids, evaluate.sample_ids);
            assert_eq!(
                scores.components,
                (1..=standalone.cols as i64).collect::<Vec<_>>()
            );
            // Not spectra: transform_spectra refuses the projection by name.
            assert!(fitted.transform_spectra(&evaluate, None).is_err());
            // After a restore the input axis cannot be verified.
            assert!(restored(&fitted)
                .component_scores(&evaluate, None, &RowInputs::default())
                .unwrap_err()
                .contains("recorded by fit_spectra"));
        }
    }
}
