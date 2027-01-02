//! The rules of a recipe that change its dataset before the training: the rows that it holds out,
//! the groups and the folds that it reads, its task and its target. DAG-ML gives their order, and
//! each rule reads the dataset that the one before leaves.
use std::collections::BTreeMap;

use dag_ml_core::plan::RefitScope;
use dag_ml_core::{
    DslDatasetRule, DslListedFolds, FoldAssignment, RecipeTask, SampleId, TrainingTask,
    UnplacedRows, TARGET_UNITS_LEFT_OUT, TEST_SPLIT_UNUSED,
};
use nirs4all_io_core::dataset::{CheckedDataset, Dataset, ListedFold, Task};
use serde_json::{json, Value};

use super::dsl_cut_target::Cut;
use super::dsl_metadata_filter::{excluded_rows, REASON};
use super::dsl_operators::{sources_before_run, splitters_without_groups, Catalog};
use super::dsl_pipeline::{test_folds, Place, ReadRecipe, Start, Told};
use super::dsl_repetitions::{applied_step, one_row_per_sample};
use super::dsl_rows::{
    hold_out_fold, hold_out_split, listed_folds_of, read_validation, rows_of, unplaced_rows,
};
use super::dsl_transfer::{choose, Choice};
use crate::charts::Rows;
use crate::methods::configure_methods_runtime_for_source;
use crate::methods_contracts::N4mManifest;
use crate::n4a_owner_portable::io_package_provider::listed_folds;
use crate::runs::RunError;

/// What the rules leave for the training.
pub(super) struct RunRows {
    /// The dataset that the recipe trains on.
    pub data: CheckedDataset,
    /// The dataset before a step put the scans of each sample side by side, and their number.
    pub scans: Option<(CheckedDataset, usize)>,
    /// The folds by the names of their rows.
    pub folds: Option<Vec<FoldAssignment>>,
    /// The folds of a file, by the numbers of their rows.
    pub fold_file: Option<DslListedFolds>,
    pub refit_scope: Option<RefitScope>,
    /// The rows that teach nothing, and the test rows without a prediction.
    pub unplaced: UnplacedRows,
    /// The training rows that an `exclude` on the metadata removed, with the reason.
    pub excluded: BTreeMap<String, String>,
    /// The dataset with the groups that no fold reads.
    pub grouped: Option<CheckedDataset>,
    /// The steps that are done, so the training leaves them out.
    pub applied_steps: Vec<Value>,
    pub transfer: Option<Choice>,
    /// Nobody declared the task: the models decide it.
    pub undeclared: bool,
    pub task: RecipeTask,
    pub cut_points: Option<Vec<Vec<f64>>>,
    /// The names of the targets that were cut, when the user named them.
    pub cut_names: Vec<String>,
    /// The rows that the charts of the recipe show.
    pub drawn: Option<Rows>,
    /// The steps of the recipe.
    pub dsl: Value,
}

struct Rules<'a> {
    recipe: &'a mut ReadRecipe,
    manifest: &'a N4mManifest,
    start: &'a Start,
    at: Place<'a>,
    told: &'a mut Told,
    /// The metadata columns that give the groups.
    groups: Vec<String>,
    rows: RunRows,
}

/// Apply the rules of the recipe to `data`. They can also change the steps of the recipe.
pub(super) fn apply(
    recipe: &mut ReadRecipe,
    manifest: &N4mManifest,
    start: &Start,
    data: CheckedDataset,
    at: Place<'_>,
    told: &mut Told,
) -> Result<RunRows, RunError> {
    let order = recipe.needs.dataset_rules();
    // A dataset can name targets that it does not have.
    let target = data.target.as_ref();
    let measured = target.is_some_and(|target| !target.columns.is_empty());
    let rows = RunRows {
        scans: None,
        folds: listed_folds(&data)?,
        fold_file: None,
        refit_scope: recipe.input.refit_scope,
        unplaced: UnplacedRows::default(),
        excluded: BTreeMap::new(),
        grouped: None,
        applied_steps: Vec::new(),
        transfer: None,
        undeclared: measured && data.task.is_none(),
        task: RecipeTask {
            task: TrainingTask::Regression,
            nearest_class: false,
        },
        cut_points: None,
        cut_names: Vec::new(),
        drawn: None,
        dsl: Value::Null,
        data,
    };
    let mut rules = Rules {
        recipe,
        manifest,
        start,
        at,
        told,
        groups: Vec::new(),
        rows,
    };
    for rule in order {
        match rule {
            DslDatasetRule::ValidationRows => rules.validation_rows()?,
            DslDatasetRule::TestSplit => rules.test_split()?,
            DslDatasetRule::Transfer => rules.transfer()?,
            DslDatasetRule::Groups => rules.groups()?,
            DslDatasetRule::ListedFolds => rules.listed_folds()?,
            DslDatasetRule::SplitterGroups => rules.splitter_groups()?,
            DslDatasetRule::Task => rules.task()?,
            DslDatasetRule::Repetitions => rules.repetitions()?,
            DslDatasetRule::Excludes => rules.excludes()?,
            DslDatasetRule::CutTarget => rules.cut_target()?,
        }
    }
    Ok(rules.rows)
}

impl Rules<'_> {
    fn validation_rows(&mut self) -> Result<(), String> {
        let rows = &mut self.rows;
        rows.data = read_validation(
            &self.recipe.needs,
            &rows.data,
            &mut rows.folds,
            &mut rows.refit_scope,
            &mut self.told.warnings,
        )?;
        Ok(())
    }

    /// The first of two splitters holds out the test rows.
    fn test_split(&mut self) -> Result<(), RunError> {
        let rows = &mut self.rows;
        let step = self.recipe.needs.test_split.clone();
        rows.applied_steps.extend(step);
        if rows_of(&rows.data, &[]).has_test_rows() {
            self.told.warnings.push(TEST_SPLIT_UNUSED.into());
            return Ok(());
        }
        let first = self.recipe.input.pipeline.clone().without_fold_split();
        let first = json!(first.map_err(|e| e.to_string())?);
        let folds = test_folds(self.start, &rows.data, first, self.at)?;
        let (data, notices) = hold_out_split(&rows.data, &folds)?;
        rows.data = data;
        self.told.notices.extend(notices);
        Ok(())
    }

    /// The steps that the spectra choose replace `auto_transfer_preproc`.
    fn transfer(&mut self) -> Result<(), String> {
        let Some(step) = &self.recipe.needs.transfer else {
            return Ok(());
        };
        let pipeline = &self.recipe.input.pipeline;
        let read = |sources: &[String]| sources_before_run(pipeline, self.manifest, sources);
        let Place {
            source_id, library, ..
        } = self.at;
        let choice = choose(step, &self.rows.data, source_id, library, &read)?;
        let chosen = pipeline.clone().with_transfer_steps(&choice.steps);
        self.recipe.input.pipeline = chosen.map_err(|e| e.to_string())?;
        self.rows.transfer = Some(choice);
        Ok(())
    }

    /// The groups of `group_by`. Without it, the scans of one sample stay together.
    fn groups(&mut self) -> Result<(), String> {
        let pipeline = &mut self.recipe.input.pipeline;
        self.groups = pipeline.split_groups().map_err(|e| e.to_string())?;
        crate::generation::seed_draws(pipeline)?;
        let (data, warnings) = (&self.rows.data, &mut self.told.warnings);
        if !self.groups.is_empty() {
            let declared = data.with_split_groups(&self.groups, warnings);
            self.rows.data = declared.map_err(|reason| format!("`group_by`: {reason}"))?;
        } else if let Some(name) = data.scans.repetition.clone() {
            let (ungrouped, before) = (data.rows.groups.is_none(), warnings.len());
            let joined = data.with_samples_of_column(&name, warnings);
            let joined = joined.map_err(|reason| format!("`repetition`: {reason}"))?;
            if ungrouped && warnings.len() > before {
                self.groups = vec![name];
            }
            self.rows.data = joined;
        }
        let chosen = self.rows.transfer.iter();
        warnings.extend(chosen.flat_map(|choice| choice.warnings.clone()));
        self.recipe.needs = pipeline.host_needs().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// The folds of the file that `split` names, or those of the dataset.
    fn listed_folds(&mut self) -> Result<(), String> {
        let split = self.recipe.needs.split.clone();
        let listed = listed_folds_of(split.as_ref(), &self.rows.data)?;
        let (mut file, unknown) = listed.unzip();
        self.told.warnings.extend(unknown.flatten());
        let rows = rows_of(&self.rows.data, &self.groups);
        let listed = match &mut file {
            Some(folds) => {
                self.told.warnings.extend(folds.keep_known_rows(&rows)?);
                folds.named(&rows, None).map_err(|e| e.to_string())?
            }
            None => self.rows.folds.clone().unwrap_or_default(),
        };
        if let Some(warning) = rows.separated_groups(&listed) {
            self.leave_groups(warning)?;
        }
        if file.is_some() {
            self.rows.applied_steps.extend(split);
        }
        let compares = self.recipe.needs.compares || !self.recipe.input.pipeline.refit.refits();
        let tests = !compares && !rows_of(&self.rows.data, &[]).has_test_rows();
        if let ([fold], true, true) = (&listed[..], file.is_some(), tests) {
            let (data, notices) = hold_out_fold(&self.rows.data, fold)?;
            self.rows.data = data;
            self.told.notices.extend(notices);
            file = None;
        }
        self.rows.fold_file = file;
        Ok(())
    }

    /// No fold reads the groups. They stay metadata, and the operators of a host still know them.
    fn leave_groups(&mut self, warning: String) -> Result<(), String> {
        let left = self.rows.data.groups_as_metadata()?;
        self.rows.grouped = Some(std::mem::replace(&mut self.rows.data, left));
        self.told.warnings.push(warning);
        Ok(())
    }

    /// The groups that the splitter does not read, and those that a sample joins.
    fn splitter_groups(&mut self) -> Result<(), String> {
        let unread = splitters_without_groups(self.recipe.needs.split.as_ref(), self.manifest);
        let rows = rows_of(&self.rows.data, &self.groups);
        if let Some(warning) = unread.and_then(|names| rows.unread_groups(&names)) {
            self.leave_groups(warning)?;
        }
        let joined = rows_of(&self.rows.data, &self.groups).joined_groups();
        if let Some((rows, warning)) = joined {
            self.rows.data = self.rows.data.with_groups(&rows)?;
            self.told.warnings.push(warning);
        }
        Ok(())
    }

    /// The task that the models learn, when nobody declared it.
    fn task(&mut self) -> Result<(), RunError> {
        let rows = &mut self.rows;
        let cut = self.recipe.needs.target.as_ref();
        let cut = cut.and_then(|(step, by)| Cut::of(step, by, self.manifest));
        if rows.undeclared {
            let controllers = Catalog::controllers(&mut self.manifest.clone(), rows.task.task)?;
            (rows.data, rows.task) = super::dsl_task::decide(
                &rows.data,
                &self.recipe.input.pipeline,
                self.manifest,
                &controllers,
                cut.is_some(),
                &mut self.told.warnings,
                &mut self.told.notices,
            )?;
        }
        if rows.data.task == Some(Task::Classification) && cut.is_none() {
            let left = self.recipe.input.pipeline.without_target_units();
            if let Some(left) = left.map_err(|e| e.to_string())? {
                self.recipe.replace(left);
                self.told.warnings.push(TARGET_UNITS_LEFT_OUT.into());
            }
        }
        rows.dsl = json!(self.recipe.input.pipeline.dsl);
        Ok(())
    }

    /// One row for each sample, when the recipe has the step.
    fn repetitions(&mut self) -> Result<(), String> {
        let rows = &mut self.rows;
        if let Some(folds) = rows
            .folds
            .as_ref()
            .filter(|_| applied_step(&rows.dsl).is_some())
        {
            rows.data = with_folds(&rows.data, folds)?;
        }
        let made = one_row_per_sample(&rows.data, &rows.dsl, self.at.source_id, None)?;
        if let Some(made) = made {
            self.told.warnings.extend(made.warnings);
            rows.folds = listed_folds(&made.dataset)?;
            let scans = std::mem::replace(&mut rows.data, made.dataset);
            rows.scans = Some((scans, made.count));
        }
        if !self.recipe.input.pipeline.charts.is_empty() {
            rows.drawn = Some(match &rows.scans {
                Some((scans, _)) => Rows::new(scans, Some(&rows.data)),
                None => Rows::new(&rows.data, None),
            });
        }
        self.find_unplaced()
    }

    fn find_unplaced(&mut self) -> Result<(), String> {
        let rows = &mut self.rows;
        rows.unplaced = unplaced_rows(&rows.data, &self.recipe.input.pipeline, &rows.excluded)?;
        Ok(())
    }

    /// The `exclude` steps that read the metadata alone remove their rows before the folds.
    fn excludes(&mut self) -> Result<(), String> {
        let (rows, needs) = (&mut self.rows, &self.recipe.needs);
        let tuning = self.recipe.input.pipeline.tuning.as_ref();
        for (step, excluded) in excluded_rows(&needs.excludes, &rows.data, tuning)? {
            let reasons = excluded.iter().map(|id| (id.clone(), REASON.to_owned()));
            rows.excluded.extend(reasons);
            if let Some(drawn) = &mut rows.drawn {
                let excluded = Vec::from_iter(excluded);
                drawn.excluded.push((step.clone(), excluded));
            }
            rows.applied_steps.push(step);
        }
        self.find_unplaced()
    }

    /// Cut the target into classes, at points that the training rows give or that the step writes.
    fn cut_target(&mut self) -> Result<(), String> {
        let rows = &mut self.rows;
        let Some((step, by)) = &self.recipe.needs.target else {
            return Ok(());
        };
        let Some(cut) = Cut::of(step, by, self.manifest) else {
            return Ok(());
        };
        let runtime = configure_methods_runtime_for_source(self.at.library);
        let _runtime = runtime.map_err(|e| e.to_string())?;
        let once = rows.data.scans.aggregate.is_none();
        let (points, told) = cut.points(&rows.data, &rows.unplaced.training, once)?;
        let given = rows.data.target_names();
        let notices = &mut self.told.notices;
        rows.data = rows.data.cut_targets(&points, &given.names, notices)?;
        if !given.names.is_empty() && points.len() == given.width {
            rows.cut_names = rows.data.target_names().names;
        }
        rows.cut_points = Some(points);
        notices.extend(told);
        rows.applied_steps.push(step.clone());
        Ok(())
    }
}

/// The dataset with these folds, which a step on its repetitions then takes along.
fn with_folds(data: &CheckedDataset, folds: &[FoldAssignment]) -> Result<CheckedDataset, String> {
    let places = |ids: &[SampleId]| data.rows.places(ids.iter().map(SampleId::as_str)).into();
    let folds = folds.iter().map(|fold| ListedFold {
        id: fold.fold_id.as_str().into(),
        train: places(&fold.train_sample_ids),
        validation: places(&fold.validation_sample_ids),
        repetition: fold.repetition(),
    });
    data.changed(Dataset {
        listed_folds: folds.collect(),
        ..Dataset::clone(data)
    })
}
