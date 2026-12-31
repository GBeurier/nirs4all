//! Which rows rank, and whether their scores compare: the one rule of `best`, `top`, `compare`,
//! `summary` and `report`. DAG-ML has the rule for the common rows, which also chose the model
//! inside each run; here are the rows of the results that it reads.
use std::rc::Rc;

use super::results_compare::{cut, score};
use super::*;

/// A sample of a row, and which of its targets have a true value when some have none.
type Known<'a> = (&'a String, Option<&'a [bool]>);

/// The samples of a row that its score counts: those with a true value.
pub(super) fn known(row: &NativePredictionRow) -> impl Iterator<Item = Known<'_>> {
    let width = row.target_width.max(1) as usize;
    let ids = row.sample_ids.iter().flatten();
    let scored = ids.take(row.y_true.len() / width).enumerate();
    scored.filter_map(move |(at, id)| {
        let mask = row.y_true_mask.as_ref();
        let mask = mask.map(|mask| &mask[at * width..][..width]);
        let mask = mask.filter(|mask| mask.contains(&false));
        mask.is_none_or(|mask| mask.contains(&true))
            .then_some((id, mask))
    })
}

/// Whether a row has the names of its samples. A view that was read without arrays has none.
pub(super) fn has_samples(row: &NativePredictionRow) -> bool {
    row.arrays_present && row.sample_ids.as_ref().is_some_and(|ids| !ids.is_empty())
}

/// The refusal of what needs the arrays of rows that were read without them.
pub(super) fn needs_arrays(what: &str) -> String {
    format!("{what} needs the predictions: read the results with their arrays")
}

/// What to tell of these rows when an error ranks them and they are of several datasets, whose
/// targets have their own units.
pub(super) fn mixed_datasets<'a>(
    rows: impl Iterator<Item = &'a NativePredictionRow>,
    metric: &str,
) -> Option<String> {
    let known = describe_score_metric(metric)?;
    let datasets = rows.map(|row| &row.dataset).collect::<BTreeSet<_>>().len();
    (datasets > 1 && known.objective == Some(MetricObjective::Minimize)).then(|| {
        format!(
            "this ranking mixes {datasets} datasets, whose errors ({}) are not comparable: rank \
             inside each one, by `top` with `group_by` `dataset`",
            known.canonical_name
        )
    })
}

/// The rows of one ranking: their order can come from other scores than those that a reader sees.
#[derive(Default)]
pub(super) struct Compared<'a> {
    partition: String,
    /// For each row, the one that gave its score on the partition. A final model shows its test
    /// rows beside the validation score of its folds.
    scored: Vec<Option<Found<'a>>>,
    /// For each row, the samples that all compared recipes predict, when they are not its own.
    common: Vec<Option<Rc<BTreeSet<&'a String>>>>,
    /// For each row, whether its recipe leaves the comparison.
    pub(super) left_out: Vec<bool>,
    /// For each row, whether its validation score is that of rows which the dataset keeps for the
    /// validation. It ranks after the scores of folds, on other rows.
    pub(super) held: Vec<bool>,
    /// Whether the scores on common rows give the order.
    pub(super) on_common_rows: bool,
    warning: Option<String>,
    notice: Option<String>,
    /// Why the scores do not compare at all.
    pub(super) other_targets: Option<String>,
}

/// The rows of one variant of a run on one dataset, and its places in the ranking.
struct Recipe<'a> {
    found: Found<'a>,
    places: Vec<usize>,
    rows: Vec<&'a NativePredictionRow>,
}

impl<'a> Recipe<'a> {
    fn has_samples(&self) -> bool {
        self.rows.iter().all(|row| has_samples(row))
    }

    /// The fingerprints of its rows, which a view without arrays has in the place of the samples.
    fn fingerprints(&self) -> BTreeSet<Option<&'a String>> {
        let rows = self.rows.iter();
        rows.map(|row| row.scored_rows.as_ref()).collect()
    }
}

/// Whether recipes without their samples can count other rows. A model read from its archive has
/// no fingerprint: nobody knows the rows of two of them, and a run says it of its variants.
fn can_differ(recipes: &[Recipe<'_>]) -> bool {
    let predicted = recipes.iter().filter(|recipe| !recipe.rows.is_empty());
    let rows = predicted.map(Recipe::fingerprints).collect::<BTreeSet<_>>();
    let run = recipes[0].found.0;
    let one_run = recipes
        .iter()
        .all(|recipe| std::ptr::eq(recipe.found.0, run));
    let run = &run.manifest["run"];
    let missed = run[UNPREDICTED_ROWS].as_u64() > Some(0) || run[UNCOMPARED_ROWS] == true;
    rows.len() > 1 || rows.iter().flatten().any(Option::is_none) && (missed || !one_run)
}

impl<'a> Compared<'a> {
    /// The rows of a ranking by the scores of `partition`. Without `on_common_rows`, as for the
    /// single folds, which never have the same rows, only their targets are compared.
    pub(super) fn of(
        rows: &[Found<'a>],
        partition: &str,
        on_common_rows: bool,
    ) -> Result<Self, String> {
        let mut compared = Self {
            partition: partition.into(),
            common: vec![None; rows.len()],
            left_out: vec![false; rows.len()],
            held: rows
                .iter()
                .map(|(view, _)| partition == "val" && held_out(view))
                .collect(),
            ..Self::default()
        };
        // The rows with these scores in each run: the averages over the folds, or the final models.
        let mut runs = BTreeMap::new();
        let mut recipes = Vec::<Recipe<'a>>::new();
        let mut known_recipes = BTreeMap::new();
        for (place, (view, row)) in rows.iter().enumerate() {
            let scope = match row.source_fold() == REFIT && partition != "val" {
                true => RankScope::Refit,
                false => RankScope::Cv,
            };
            let run = std::ptr::from_ref(*view);
            let (by_output, by_recipe) = runs.entry(run).or_insert_with(|| {
                let own = candidates(view, scope, partition, row.aggregation.is_some());
                let mut by_recipe = BTreeMap::<_, Vec<_>>::new();
                for row in &own {
                    let recipe = by_recipe.entry((&row.dataset, &row.variant_id));
                    recipe.or_default().push(*row);
                }
                let by_output = own.into_iter().rev().map(|row| (output(row), row));
                (by_output.collect::<BTreeMap<_, _>>(), by_recipe)
            });
            let own = match row.partition == partition {
                true => Some(*row),
                false => by_output.get(&output(row)).copied(),
            };
            compared.scored.push(own.map(|own| (*view, own)));
            let name = (&row.dataset, &row.variant_id);
            let recipe = known_recipes.entry((run, name)).or_insert_with(|| {
                // The models of a recipe together: a model of one group predicts its group alone.
                let rows = by_recipe.get(&name).cloned().unwrap_or_default();
                let found = (*view, *row);
                let places = Vec::new();
                recipes.push(Recipe {
                    found,
                    places,
                    rows,
                });
                recipes.len() - 1
            });
            recipes[*recipe].places.push(place);
        }
        if on_common_rows {
            compared.keep_common_rows(recipes)?;
        }
        let kept = compared.scored.iter().zip(&compared.left_out);
        let kept = kept.filter_map(|(found, left_out)| found.filter(|_| !left_out));
        compared.other_targets = incomparable(&kept.collect::<Vec<_>>());
        let apart = compared.other_rows(rows);
        let notice = compared.other_targets.clone().or(apart);
        compared.notice = notice.or(compared.notice);
        Ok(compared)
    }

    fn keep_common_rows(&mut self, recipes: Vec<Recipe<'a>>) -> Result<(), String> {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for recipe in recipes {
            // Rows held out for the validation are no training rows of folds.
            let held = self.held[recipe.places[0]];
            let group = groups.entry((&recipe.found.1.dataset, held));
            group.or_default().push(recipe);
        }
        let (mut absent, mut told) = (BTreeSet::new(), BTreeSet::new());
        for recipes in groups.into_values().filter(|recipes| recipes.len() > 1) {
            if !recipes.iter().all(Recipe::has_samples) {
                if can_differ(&recipes) {
                    return Err(needs_arrays("nothing says that the recipes predict the same rows with the same true values, so their order"));
                }
                continue;
            }
            // Most variants of a run have the same samples, which are read once.
            let (mut read, mut sets) = (BTreeMap::new(), Vec::new());
            let own = recipes.iter().map(|recipe| {
                let rows = recipe.rows.iter();
                let samples = rows.map(|row| (&row.sample_ids, &row.y_true_mask, row.y_true.len()));
                *read.entry(samples.collect::<Vec<_>>()).or_insert_with(|| {
                    let rows = recipe.rows.iter().flat_map(|row| known(row));
                    let rows = rows.collect::<BTreeSet<_>>();
                    // Without any true value, a recipe has no score.
                    (!rows.is_empty()).then(|| {
                        sets.push(rows);
                        sets.len() - 1
                    })
                })
            });
            let own = own.collect::<Vec<_>>();
            let Some(common) = dag_ml_core::common_rows(&sets) else {
                continue;
            };
            let every = sets.iter().flatten().collect::<BTreeSet<_>>().len();
            let ids = Rc::new(
                common
                    .rows
                    .iter()
                    .map(|(id, _)| *id)
                    .collect::<BTreeSet<_>>(),
            );
            let mut cut = false;
            for (recipe, own) in recipes.iter().zip(own) {
                let Some(own) = own else { continue };
                let left_out = common.left_out.contains(&own);
                let other = !left_out && common.rows != sets[own];
                cut |= other;
                if left_out {
                    let reason = dag_ml_core::not_compared(every - sets[own].len(), "recipes");
                    absent.insert(format!("{} has {reason}", named(recipe.found)));
                }
                for place in &recipe.places {
                    self.left_out[*place] = left_out;
                    self.common[*place] = other.then(|| ids.clone());
                }
            }
            if cut {
                let mut notice = dag_ml_core::compared_on(ids.len());
                if common.rows.iter().any(|(_, mask)| mask.is_some()) {
                    notice += ". Rows without a value of a target do not count for this target, and the score that ranks is the mean of those of the targets";
                }
                told.insert(notice);
            }
        }
        let absent = Vec::from_iter(absent);
        self.warning = (!absent.is_empty()).then(|| format!("Not ranked: {}", absent.join("; ")));
        self.on_common_rows = !told.is_empty();
        self.notice = told.into_iter().reduce(|all, one| format!("{all}. {one}"));
        Ok(())
    }

    /// What to tell when recipes with folds and recipes without them are ranked by scores of
    /// different rows.
    fn other_rows(&self, rows: &[Found<'_>]) -> Option<String> {
        let list = |held: bool| {
            let rows = rows.iter().enumerate();
            let rows = rows.filter(|(at, _)| !self.left_out[*at] && self.held[*at] == held);
            let named = rows
                .map(|(_, found)| named(*found))
                .collect::<BTreeSet<_>>();
            Vec::from_iter(named).join(", ")
        };
        let (held, folds) = (list(true), list(false));
        (!held.is_empty() && !folds.is_empty()).then(|| {
            format!(
                "the scores of these recipes come from different rows and do not compare: {folds} \
                 were scored by cross-validation on the training rows, and {held} on the rows of the \
                 partition `val`. The recipes with folds rank first; to compare all of them, give \
                 every recipe a splitter"
            )
        })
    }

    /// Say in a ranked line what limits the ranking: first `mixed`, see [`mixed_datasets`].
    pub(super) fn tell(&self, line: &mut Value, mixed: Option<&String>) {
        for (name, text) in [
            ("rank_notice", mixed.or(self.notice.as_ref())),
            ("rank_warning", self.warning.as_ref()),
        ] {
            if let Some(text) = text {
                line[name] = json!(text);
            }
        }
    }

    /// The score that ranks `row`, which is at `place`.
    pub(super) fn score(
        &self,
        place: usize,
        row: &NativePredictionRow,
        metric: &str,
    ) -> Result<Option<f64>, String> {
        let (Some(common), Some((view, own))) = (&self.common[place], self.scored[place]) else {
            let shown = || row.scores.get(&self.partition)?.get(metric)?.as_f64();
            return Ok(shown());
        };
        let mut row = cut(own, common);
        row.aggregation = None;
        // A target without a known value in these rows has no score, and neither has their mean.
        let width = row.target_width.max(1) as usize;
        let known = |target| {
            let mask = row.y_true_mask.as_ref();
            mask.is_none_or(|mask| mask.iter().skip(target).step_by(width).any(|known| *known))
        };
        if row.y_true.is_empty() || !(0..width).all(known) {
            return Ok(None);
        }
        score(view, row, None, metric)
    }
}
