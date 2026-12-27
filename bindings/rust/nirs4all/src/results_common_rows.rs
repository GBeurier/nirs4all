//! Rank recipes that do not predict the same training rows. DAG-ML has the rule, which also chose
//! the model inside each run; here are the rows of the results that it reads.
use super::results_compare::{cut, score};
use super::*;

/// The rows of one ranking: their order can come from other scores than those that a reader sees.
#[derive(Default)]
pub(super) struct Compared {
    /// For each row, the samples that all compared recipes predict, when they are not its own.
    common: Vec<Option<BTreeSet<String>>>,
    /// For each row, whether its recipe leaves the comparison.
    pub(super) left_out: Vec<bool>,
    pub(super) warning: Option<String>,
    pub(super) notice: Option<String>,
}

type Found<'a> = (&'a NativeResultsView, &'a NativePredictionRow);

/// Whether a fold of the run left training rows without a prediction, in the chosen recipe or in
/// another one.
fn misses_rows(view: &NativeResultsView) -> bool {
    let run = &view.manifest["run"];
    unpredicted(view) > 0 || run[UNCOMPARED_ROWS] == true
}

/// The training rows that the recipe of `row` predicts in cross-validation: those of its models
/// together, because a model of one group predicts its group alone.
fn predicted(view: &NativeResultsView, row: &NativePredictionRow) -> Result<Rows, String> {
    let aggregated = row.aggregation.is_some();
    let rows = candidates(view, RankScope::Cv, aggregated).into_iter();
    let rows = rows.filter(|one| one.variant_id == row.variant_id);
    let mut ids = BTreeSet::new();
    for row in rows {
        if !row.arrays_present {
            return Err("the recipes do not predict the same training rows, so their order needs the predictions: read the results with their arrays".into());
        }
        ids.extend(row.sample_ids.iter().flatten().cloned());
    }
    Ok(ids)
}

type Rows = BTreeSet<String>;

impl Compared {
    pub(super) fn of(rows: &[Found<'_>]) -> Result<Self, String> {
        let mut compared = Self {
            common: vec![None; rows.len()],
            left_out: vec![false; rows.len()],
            ..Self::default()
        };
        let mut groups = BTreeMap::<_, Vec<usize>>::new();
        for (place, (view, row)) in rows.iter().enumerate() {
            // Rows held out for the validation are no training rows of folds.
            let group = groups.entry((&row.dataset, held_out(view)));
            group.or_default().push(place);
        }
        let (mut named, mut told) = (BTreeSet::new(), BTreeSet::new());
        for places in groups.into_values() {
            if !places.iter().any(|place| misses_rows(rows[*place].0)) {
                continue;
            }
            let mut recipes = Vec::<(Found<'_>, Vec<usize>)>::new();
            for place in places {
                let (view, row) = rows[place];
                let mut known = recipes.iter_mut();
                let known = known.find(|((other, first), _)| {
                    std::ptr::eq(*other, view) && first.variant_id == row.variant_id
                });
                match known {
                    Some((_, own)) => own.push(place),
                    None => recipes.push(((view, row), vec![place])),
                }
            }
            if recipes.len() < 2 {
                continue;
            }
            let predicted = recipes.iter().map(|((view, row), _)| predicted(view, row));
            let predicted = predicted.collect::<Result<Vec<_>, _>>()?;
            let Some(common) = dag_ml_core::common_rows(&predicted) else {
                continue;
            };
            let every = predicted.iter().flatten().collect::<BTreeSet<_>>().len();
            let mut cut = false;
            for (recipe, (((view, row), places), own)) in recipes.iter().zip(&predicted).enumerate()
            {
                let left_out = common.left_out.contains(&recipe);
                if left_out {
                    let missing = every - own.len();
                    let reason = dag_ml_core::not_compared(missing, "recipes");
                    let name = view.manifest["run"]["pipeline"].as_str();
                    let name = name.unwrap_or_default();
                    named.insert(format!("`{name}` ({}) has {reason}", row.model_name));
                } else {
                    cut |= common.rows != *own;
                }
                for place in places {
                    compared.left_out[*place] = left_out;
                    let other = !left_out && common.rows != *own;
                    compared.common[*place] = other.then(|| common.rows.clone());
                }
            }
            if cut {
                told.insert(dag_ml_core::compared_on(common.rows.len()));
            }
        }
        let named = Vec::from_iter(named);
        compared.warning = (!named.is_empty()).then(|| format!("Not ranked: {}", named.join("; ")));
        compared.notice = told.into_iter().reduce(|all, one| format!("{all}. {one}"));
        Ok(compared)
    }

    /// The validation score that ranks the row at `place`, which can be the one of a final model.
    pub(super) fn score(
        &self,
        place: usize,
        (view, row): Found<'_>,
        metric: &str,
    ) -> Result<Option<f64>, String> {
        let shown = || row.scores.get("val")?.get(metric)?.as_f64();
        let Some(common) = &self.common[place] else {
            return Ok(shown());
        };
        let own = candidates(view, RankScope::Cv, row.aggregation.is_some()).into_iter();
        let mut own = own.filter(|one| one.variant_id == row.variant_id && node(one) == node(row));
        let Some(own) = own.next() else {
            return Ok(shown());
        };
        // A row without its only target counts in no score.
        let hidden = own.y_true_mask.as_ref().filter(|_| own.target_width == 1);
        let seen = |at: usize| hidden.is_none_or(|observed| observed[at]);
        let ids = own.sample_ids.iter().flatten().enumerate();
        let kept = ids.filter(|(at, id)| common.contains(*id) && seen(*at));
        let kept = kept.map(|(_, id)| id).collect::<BTreeSet<_>>();
        if kept.is_empty() {
            return Ok(None);
        }
        let mut row = cut(own, &kept);
        row.aggregation = None;
        if row.target_width == 1 {
            row.y_true_mask = None;
        }
        score(view, row, None, metric)
    }
}
