//! The search space and the options of a DAG-ML study for the optimizer of Methods.
use dag_ml_core::*;
use n4m::{Category, Direction, Error, ErrorKind, OptimizerOptions, Pruner, Sampler, SearchSpace};

pub(crate) fn create_space(space: &HpoSearchSpace) -> HpoResult<SearchSpace> {
    let mut result =
        SearchSpace::new().map_err(|error| native_error("search_space_create", error))?;
    for parameter in &space.parameters {
        let call = match parameter {
            HpoParameter::Int {
                name,
                low,
                high,
                step,
                log,
            } => result.add_int(name, *low, *high, *step, *log),
            HpoParameter::Float {
                name,
                low,
                high,
                step,
                log,
            } => result.add_float(name, *low, *high, *step, *log),
            HpoParameter::Categorical { name, values } => {
                result.add_categorical(name, &values.iter().map(map_category).collect::<Vec<_>>())
            }
            HpoParameter::Ordinal { name, values } => result.add_ordinal(name, values),
            HpoParameter::SortedTuple {
                name,
                length,
                low,
                high,
                integer,
            } => result.add_sorted_tuple(name, *length, *low, *high, *integer),
        };
        call.map_err(|error| native_error("search_space_add", error))?;
    }
    Ok(result)
}
fn map_category(value: &HpoCategory) -> Category {
    match value {
        HpoCategory::String(value) => Category::Str(value.clone()),
        HpoCategory::Integer(value) => Category::Int(*value),
        HpoCategory::Float(value) => Category::Float(*value),
        HpoCategory::Boolean(value) => Category::Bool(*value),
    }
}
pub(crate) fn create_options(config: &HpoOptimizerConfig) -> OptimizerOptions {
    OptimizerOptions {
        sampler: match config.sampler {
            HpoSampler::Random => Sampler::Random,
            HpoSampler::Sobol => Sampler::Sobol,
            HpoSampler::Lhs => Sampler::Lhs,
            HpoSampler::Ternary => Sampler::Ternary,
            HpoSampler::Ga => Sampler::Ga,
            HpoSampler::Pso => Sampler::Pso,
            HpoSampler::Cmaes => Sampler::Cmaes,
            HpoSampler::Tpe => Sampler::Tpe,
            HpoSampler::GpEi => Sampler::GpEi,
        },
        pruner: match config.pruner {
            HpoPruner::None => Pruner::None,
            HpoPruner::Median => Pruner::Median,
            HpoPruner::Asha => Pruner::Asha,
            HpoPruner::Hyperband => Pruner::Hyperband,
            HpoPruner::Racing => Pruner::Racing,
        },
        direction: match config.direction {
            HpoDirection::Auto => Direction::Auto,
            HpoDirection::Minimize => Direction::Minimize,
            HpoDirection::Maximize => Direction::Maximize,
        },
        metric: match config.metric {
            HpoMetric::Rmse => n4m::Metric::Rmse,
            HpoMetric::Mse => n4m::Metric::Mse,
            HpoMetric::Mae => n4m::Metric::Mae,
            HpoMetric::R2 => n4m::Metric::R2,
            HpoMetric::Accuracy => n4m::Metric::Accuracy,
            HpoMetric::BalancedAccuracy => n4m::Metric::BalancedAccuracy,
            HpoMetric::F1 => n4m::Metric::F1,
            HpoMetric::Logloss => n4m::Metric::Logloss,
        },
        seed: config.seed,
        n_startup_trials: config.n_startup_trials,
        max_resource: config.max_resource,
        reduction_factor: config.reduction_factor,
        ..OptimizerOptions::default()
    }
}
fn native_error(operation: &str, error: Error) -> HpoError {
    HpoError::Native {
        operation: operation.to_string(),
        error: to_native_error(error),
    }
}
fn to_native_error(error: Error) -> HpoNativeError {
    HpoNativeError {
        status: error.status,
        kind: format!("{:?}", error.kind).to_lowercase(),
        retryable: matches!(
            error.kind,
            ErrorKind::OutOfMemory
                | ErrorKind::BackendUnavailable
                | ErrorKind::Cancelled
                | ErrorKind::Io
        ),
        message: error.message,
    }
}
