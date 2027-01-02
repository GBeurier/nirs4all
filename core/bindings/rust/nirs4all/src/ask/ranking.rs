//! Which models compare, on which rows, and in which order: the one calculation that `top`,
//! `table`, `report`, `compare` and the charts share.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use dag_ml_core::{MetricObjective, Undefined};
use dag_ml_results::files::Part;
use dag_ml_results::store::{Basis, Partition, Predictor, RunStore, Score, Unit};
use serde_json::Value;

use super::index::evaluations;
use super::select::{group_of, Place, Selected};
use super::table::{unit_name, Field};
use super::{common, Reader, ScoreName, Wanted};
use crate::pipeline_workflow::dsl_cut_target::CUT_POINTS;

/// The order that a question asks for.
#[derive(Clone, Debug, Default)]
pub struct Order {
    /// The score that chose each model, when absent.
    pub by: Option<String>,
    /// The direction of the metric, when absent.
    pub descending: Option<bool>,
    /// One ranking for each value of these fields of a model.
    pub each: Vec<String>,
}

/// The rankings of a selection. Models of two datasets, or of the partitions `cv` and
/// `validation`, are never in the same one.
#[derive(Clone, Debug, Default)]
pub struct Ranking {
    pub groups: Vec<Group>,
    /// What a reader must know: the rows in common, the models left out, a test score that ranks.
    pub notes: Vec<String>,
    /// The group of each model, and its place among the ranked ones.
    places: HashMap<Place, (usize, Option<usize>)>,
}

/// One ranking.
#[derive(Clone, Debug)]
pub struct Group {
    /// The fields of [`Order::each`], with the value of this group.
    pub each: Vec<(String, Value)>,
    pub score: ScoreName,
    /// What one prediction is made for, when it is not the unit of the other scores.
    pub unit: Option<Unit>,
    pub descending: bool,
    /// Best first. Equal scores keep the order of the recipe.
    pub ranked: Vec<Ranked>,
    pub excluded: Vec<Excluded>,
    pub common: Option<CommonRows>,
}

/// The rows that all the ranked models predict, when some models have others.
#[derive(Clone, Debug, Default)]
pub struct CommonRows {
    /// The names of the rows for each target of the score.
    pub targets: Vec<(Option<u32>, BTreeSet<String>)>,
    /// See [`Group::unit`].
    pub unit: Option<Unit>,
    /// The models that predict these rows and no other one.
    whole: HashSet<Place>,
}

#[derive(Clone, Debug)]
pub struct Ranked {
    pub place: Place,
    /// On the rows in common. It gives the order.
    pub value: f64,
    /// The predictions that `value` counts.
    pub count: u32,
    /// On all the rows that the model predicts.
    pub own: Score,
}

#[derive(Clone, Debug)]
pub struct Excluded {
    pub place: Place,
    pub reason: String,
}

impl Ranking {
    /// The ranking of a model, and its line when it has a score there.
    pub fn find(&self, place: Place) -> Option<(&Group, Option<&Ranked>)> {
        let (group, line) = self.places.get(&place)?;
        let group = &self.groups[*group];
        Some((group, line.map(|line| &group.ranked[line])))
    }

    /// The position in [`Self::groups`] of the ranking of a model.
    pub fn group_position(&self, place: Place) -> Option<usize> {
        self.places.get(&place).map(|(group, _)| *group)
    }

    /// 1 for the best model of its ranking.
    pub fn rank(&self, place: Place) -> Option<usize> {
        Some(self.places.get(&place)?.1? + 1)
    }
}

/// Rank the models of the selection. The inputs and the parts of other models stay out, unless the
/// question named them.
pub fn rank(selected: &Selected, order: &Order) -> Result<Ranking, String> {
    let fields = order.each.iter().map(|name| Field::parse(selected, name));
    let fields = fields.collect::<Result<Vec<_>, _>>()?;
    let mut candidates = selected.models.clone();
    // Equal scores keep the order of the recipe, whatever the selection did before.
    candidates.sort_unstable();
    let count = candidates.len();
    candidates.retain(|place| !selected.stays_out(*place));
    let inputs = count - candidates.len();

    let mut groups: Vec<(ScoreName, Vec<Place>)> = Vec::new();
    let mut known = HashMap::new();
    for place in candidates {
        let score = match &order.by {
            Some(text) => selected.score_name(place, Some(text))?,
            None => selected.usual_score(place).clone(),
        };
        let dataset = selected.store(place).run.dataset.as_str();
        let key = (dataset, score.partition, group_of(selected, place, &fields));
        let at = *known.entry(key).or_insert_with(|| {
            groups.push((score.clone(), Vec::new()));
            groups.len() - 1
        });
        let (first, places) = &mut groups[at];
        if *first != score {
            return Err(format!(
                "the runs on `{dataset}` chose their models by different scores, `{first}` and \
                 `{score}`: name the one that ranks, with `by`"
            ));
        }
        places.push(place);
    }
    groups.sort_by_key(|(score, _)| score.partition);

    let groups = groups
        .into_iter()
        .map(|(score, places)| -> Result<Group, String> {
            let each = order.each.iter().cloned();
            let each = each.zip(fields.iter().map(|field| field.value(selected, places[0])));
            Ok(Group {
                each: each.collect(),
                ..ranked_group(selected, score, places, order)?
            })
        });
    let groups = groups.collect::<Result<Vec<_>, _>>()?;
    if order.by.is_some() && groups.iter().all(|group| group.ranked.is_empty()) {
        // A named score that no model has is a mistake, not an empty table.
        if let Some(group) = groups.iter().find(|group| !group.excluded.is_empty()) {
            let (score, reason) = (&group.score, &group.excluded[0].reason);
            return Err(format!("no model has the score `{score}`: {reason}"));
        }
    }
    let mut places = HashMap::new();
    for (at, group) in groups.iter().enumerate() {
        for (line, ranked) in group.ranked.iter().enumerate() {
            places.insert(ranked.place, (at, Some(line)));
        }
        for excluded in &group.excluded {
            places.insert(excluded.place, (at, None));
        }
    }
    Ok(Ranking {
        notes: notes(selected, order, &groups, inputs),
        groups,
        places,
    })
}

fn ranked_group(
    selected: &Selected,
    score: ScoreName,
    places: Vec<Place>,
    order: &Order,
) -> Result<Group, String> {
    let descending = match (order.descending, selected.objective(&score)) {
        (Some(descending), _) => descending,
        (None, Some(objective)) => objective == MetricObjective::Maximize,
        (None, None) => {
            return Err(format!(
                "`{score}` has no best value: give the direction, with \
                 `sort(\"{score}\", descending=...)`"
            ))
        }
    };
    if let Some(reason) = incomparable(selected, &places) {
        return Err(format!(
            "{reason}. Rank the models of each run, with `top(n, each=\"run\")`"
        ));
    }
    let unit = unit_of_choice(selected, &places, &score);
    let mut excluded = Vec::new();
    let mut scored = Vec::new();
    for place in places {
        let own = selected.score_by_unit(place, &score, unit);
        match &own.value {
            Ok(_) => scored.push((place, own)),
            Err(Undefined(reason)) => {
                let of_run = reason_of_run(selected, place, &score);
                let reason = of_run.unwrap_or_else(|| reason.clone());
                excluded.push(Excluded { place, reason });
            }
        }
    }
    let compared = scored.iter().map(|(place, _)| *place).collect::<Vec<_>>();
    let mut common = None;
    if let Some((rows, others)) = common_rows_by(selected, &compared, &score, unit)? {
        let left = others.iter().map(|one| one.place).collect::<HashSet<_>>();
        scored.retain(|(place, _)| !left.contains(place));
        excluded.extend(others);
        common = Some(rows);
    }
    let mut ranked = Vec::with_capacity(scored.len());
    let mut readers = common.as_ref().map(|rows| OnRows::new(selected, rows));
    for (place, own) in scored {
        let value = match &mut readers {
            Some(readers) => readers.score(place, &score),
            None => own.clone(),
        };
        match value.value {
            Ok(number) => ranked.push(Ranked {
                place,
                value: number,
                count: value.count,
                own,
            }),
            Err(Undefined(reason)) => excluded.push(Excluded {
                place,
                reason: format!("{reason}, on the rows in common"),
            }),
        }
    }
    drop(readers);
    // A stable sort, in both directions.
    ranked.sort_by(|left, right| match descending {
        true => right.value.total_cmp(&left.value),
        false => left.value.total_cmp(&right.value),
    });
    Ok(Group {
        each: Vec::new(),
        score,
        unit,
        descending,
        ranked,
        excluded,
        common,
    })
}

/// The unit in which the runs chose these models, when the question asks for their choice without
/// a unit and the run declares another one for its scores.
fn unit_of_choice(selected: &Selected, places: &[Place], score: &ScoreName) -> Option<Unit> {
    if selected.scoring.unit.is_some() || selected.scoring.joining.is_some() {
        return None;
    }
    let units = places.iter().filter_map(|place| {
        let store = selected.store(*place);
        let chose = store.selection.as_ref()?;
        (chose.score == score.to_string()).then_some((chose.unit, store.unit()))
    });
    let units = units.collect::<BTreeSet<_>>();
    let (chose, _) = *units.first()?;
    let same = units.iter().all(|(own, _)| *own == chose);
    let declared = units.iter().all(|(_, declared)| *declared == chose);
    (same && !declared).then_some(chose)
}

/// Why the run itself left a model out of its choice.
fn reason_of_run(selected: &Selected, place: Place, score: &ScoreName) -> Option<String> {
    let selection = selected.store(place).selection.as_ref()?;
    let mut excluded = selection
        .excluded
        .iter()
        .filter(|_| selection.score == score.to_string());
    let own = excluded.find(|one| one.model == place.model)?;
    Some(own.reason.clone())
}

fn notes(selected: &Selected, order: &Order, groups: &[Group], inputs: usize) -> Vec<String> {
    let mut notes = Vec::new();
    let partitions = groups.iter().filter(|group| !group.ranked.is_empty());
    let partitions = partitions
        .map(|group| group.score.partition)
        .collect::<BTreeSet<_>>();
    if partitions.contains(&Partition::Test) {
        notes.push(
            "ordered by the test score: this score is no longer an independent estimate".into(),
        );
    }
    if partitions.contains(&Partition::Train) {
        notes.push(
            "ordered by the training score: it says how the models repeat what they learned, not \
             how they predict other samples"
                .into(),
        );
    }
    if partitions.contains(&Partition::Cv) && partitions.contains(&Partition::Validation) {
        notes.push(
            "the scores of `cv` and of `validation` come from different rows and do not compare: \
             these are two rankings"
                .into(),
        );
    }
    let ranked = groups.iter().flat_map(|group| &group.ranked);
    let datasets = selected.datasets(&ranked.map(|ranked| ranked.place).collect::<Vec<_>>());
    if datasets.len() > 1 && !order.each.iter().any(|name| name == "dataset") {
        notes
            .push("each dataset has its own ranking: scores of two datasets do not compare".into());
    }
    for group in groups {
        let Some(first) = group.ranked.first() else {
            continue;
        };
        let (store, score) = (selected.store(first.place), &group.score);
        let shown = selected.scoring.unit(store);
        let text = match (&store.selection, group.unit) {
            (_, Some(unit)) => format!(
                "ordered by `{score}` by {}, as the run chose its models. Its other scores are by \
                 {}: `score_on(unit=\"{1}\")` orders by them",
                unit_name(unit),
                unit_name(shown),
            ),
            (Some(chose), None) if chose.score == score.to_string() && chose.unit != shown => {
                format!(
                    "the run chose its models by {}: this order, by {}, is another one",
                    unit_name(chose.unit),
                    unit_name(shown),
                )
            }
            _ => continue,
        };
        if !notes.contains(&text) {
            notes.push(text);
        }
    }
    for group in groups {
        let Some(common) = &group.common else {
            // Without the predictions, only their number says that the rows are others.
            let counts = group.ranked.iter().map(|one| one.count);
            let mut stores = group.ranked.iter().map(|one| selected.store(one.place));
            if counts.clone().min() != counts.max()
                && stores.any(|store| store.left_out(Part::Predictions))
            {
                notes.push(format!(
                    "the ranked models do not predict the same rows, and the file does not say \
                     which ones: each `{}` is on the rows of its model. Export it again with the \
                     part `predictions` to compare them on the rows that they share",
                    group.score
                ));
            }
            continue;
        };
        let counts = common.targets.iter().map(|(_, rows)| rows.len());
        let (least, most) = (counts.clone().min(), counts.max());
        let counts = match (least.unwrap_or_default(), most.unwrap_or_default()) {
            (least, most) if least == most => least.to_string(),
            (least, most) => format!("{least} to {most}"),
        };
        let store = group.ranked.first().map(|one| selected.store(one.place));
        let unit = group
            .unit
            .or(store.map(|store| selected.scoring.unit(store)));
        let unit = unit.unwrap_or(Unit::Scan);
        notes.push(format!(
            "the ranked models do not predict the same rows: their `{}` and their order come from \
             the {counts} {}s that all of them predict",
            group.score,
            unit_name(unit),
        ));
    }
    let mut reasons = BTreeMap::<&str, Vec<Place>>::new();
    for excluded in groups.iter().flat_map(|group| &group.excluded) {
        reasons
            .entry(&excluded.reason)
            .or_default()
            .push(excluded.place);
    }
    for (reason, places) in reasons {
        let shown = places.iter().take(3).map(|place| {
            let model = selected.model(*place);
            format!("`{}` ({})", model.name, model.id)
        });
        let mut shown = shown.collect::<Vec<_>>().join(", ");
        if places.len() > 3 {
            shown += &format!(" and {} others", places.len() - 3);
        }
        notes.push(format!("not ranked: {shown}: {reason}"));
    }
    if inputs > 0 {
        notes.push(format!(
            "{inputs} models that another model reads are not ranked: `filter(role=\"input\")` \
             ranks them"
        ));
    }
    notes
}

/// The rows that these models have in common for the score, and the models that leave because
/// they have too few of them. None when all of them predict the same rows.
pub fn common_rows(
    selected: &Selected,
    places: &[Place],
    score: &ScoreName,
) -> Result<Option<(CommonRows, Vec<Excluded>)>, String> {
    common_rows_by(selected, places, score, None)
}

/// [`common_rows`] with the unit of [`Group::unit`].
fn common_rows_by(
    selected: &Selected,
    places: &[Place],
    score: &ScoreName,
    unit: Option<Unit>,
) -> Result<Option<(CommonRows, Vec<Excluded>)>, String> {
    let mut classes = same_rows(selected, places, score);
    if classes.len() < 2 {
        return Ok(None);
    }
    let first = classes[0][0];
    let width = selected.target_names(first)?.len() as u32;
    let targets = match &selected.scoring.target {
        Some(name) => {
            let position = |place| Ok::<_, String>(selected.target(place)?.unwrap_or_default());
            let at = position(first)?;
            for class in &classes {
                if position(class[0])? != at {
                    return Err(format!(
                        "these models predict other targets beside `{name}`, and not the same rows: \
                         filter the models of one output"
                    ));
                }
            }
            vec![Some(at)]
        }
        None if width > 1 => (0..width).map(Some).collect(),
        None => vec![None],
    };
    // One model stands for all those with its rows.
    let read = |classes: &[Vec<Place>]| -> Result<Vec<(&RunStore, Wanted)>, String> {
        let models = classes.iter().map(|class| {
            let predictor = predictor(score);
            let wanted = selected.wanted_by(class[0], score.partition, predictor, unit)?;
            Ok((selected.store(class[0]), wanted))
        });
        models.collect()
    };
    let mut excluded = Vec::new();
    let common = loop {
        let models = read(&classes)?;
        let models = models
            .iter()
            .map(|(store, wanted)| (*store, wanted))
            .collect::<Vec<_>>();
        let (mut rows, mut left_out) = (Vec::new(), BTreeMap::new());
        for target in &targets {
            let common = common::common_rows(&models, *target);
            rows.push((*target, common.names));
            left_out.extend(common.left_out);
        }
        if left_out.is_empty() {
            break rows;
        }
        // A model that leaves for one target leaves for all of them.
        let mut at = 0;
        classes.retain(|class| {
            let reason = left_out.get(&at);
            at += 1;
            let places = class.iter().filter(|_| reason.is_some());
            excluded.extend(places.map(|place| Excluded {
                place: *place,
                reason: reason.cloned().unwrap_or_default(),
            }));
            reason.is_none()
        });
    };
    let mut whole = HashSet::new();
    for (class, (store, wanted)) in classes.iter().zip(read(&classes)?) {
        let mut targets = common.iter();
        if targets.all(|(target, rows)| {
            common::common_rows(&[(store, &wanted)], *target)
                .names
                .len()
                == rows.len()
        }) {
            whole.extend(class.iter().copied());
        }
    }
    if excluded.is_empty() && whole.len() == places.len() {
        return Ok(None);
    }
    let common = CommonRows {
        targets: common,
        unit,
        whole,
    };
    Ok(Some((common, excluded)))
}

/// Whose rows a score counts.
fn predictor(score: &ScoreName) -> Option<Predictor> {
    let of_folds = matches!(score.partition, Partition::Cv | Partition::Validation);
    match score.basis {
        Basis::Pooled => None,
        _ if of_folds => None,
        Basis::WeightedAverage => Some(Predictor::WeightedAverage),
        _ => Some(Predictor::Average),
    }
}

/// The models that predict the same rows, together. Most models of a run share one list of rows,
/// so that a thousand of them are compared by the addresses of their lists.
fn same_rows(selected: &Selected, places: &[Place], score: &ScoreName) -> Vec<Vec<Place>> {
    let of_folds = score.basis != Basis::Pooled
        || matches!(score.partition, Partition::Cv | Partition::Validation);
    let mut classes: Vec<Vec<Place>> = Vec::new();
    let (mut by_address, mut by_rows) = (HashMap::new(), HashMap::new());
    for place in places {
        let store = selected.store(*place);
        let output = selected.output(*place).unwrap_or_default();
        let own = evaluations(store, place.model).iter().filter(|one| {
            let by_fold = matches!(one.predictor, Predictor::Fold(_));
            let by_folds = of_folds && one.predictor != Predictor::External;
            one.partition == score.partition && one.output == output && by_fold == by_folds
        });
        let addresses = own
            .clone()
            .map(|one| (one.rows.as_ptr() as usize, one.rows.len()));
        let address = (place.store, addresses.collect::<Vec<_>>());
        let class = *by_address.entry(address).or_insert_with(|| {
            let mut rows = own
                .flat_map(|one| one.rows.iter().copied())
                .collect::<Vec<_>>();
            rows.sort_unstable();
            rows.dedup();
            // Runs that compare have the same dataset, with its rows at the same positions.
            *by_rows.entry(rows).or_insert_with(|| {
                classes.push(Vec::new());
                classes.len() - 1
            })
        });
        classes[class].push(*place);
    }
    classes
}

/// The score of a model on these rows alone. Each target counts its own rows.
pub fn score_on(selected: &Selected, place: Place, score: &ScoreName, rows: &CommonRows) -> Score {
    OnRows::new(selected, rows).score(place, score)
}

/// The scores of several models on the same rows.
struct OnRows<'s, 'a> {
    selected: &'s Selected<'a>,
    rows: &'s CommonRows,
    /// What reads the rows in each store.
    readers: HashMap<usize, Reader<'a>>,
}

impl<'s, 'a> OnRows<'s, 'a> {
    fn new(selected: &'s Selected<'a>, rows: &'s CommonRows) -> Self {
        Self {
            selected,
            rows,
            readers: HashMap::new(),
        }
    }

    fn score(&mut self, place: Place, score: &ScoreName) -> Score {
        let own = self.selected.score_by_unit(place, score, self.rows.unit);
        if self.rows.whole.contains(&place) || own.value.is_err() {
            return own;
        }
        let wanted = self
            .selected
            .wanted_by(place, score.partition, None, self.rows.unit);
        let Ok(wanted) = wanted else {
            return own;
        };
        let reader = self.readers.entry(place.store).or_insert_with(|| {
            let reader = self.selected.store(place).reader(&wanted.scans);
            let mut reader = reader.expect("the own score has read these rows");
            for (target, names) in &self.rows.targets {
                reader.keep_for(*target, &names.iter().map(String::as_str).collect());
            }
            reader
        });
        // One target alone, or all of them with the rows of each one.
        let target = match &self.rows.targets[..] {
            [(target, _)] => *target,
            _ => None,
        };
        reader.score(&wanted, score.basis, &score.metric, target)
    }
}

/// Why these models have no single order. None when their scores compare.
pub fn incomparable(selected: &Selected, places: &[Place]) -> Option<String> {
    let mut seen = HashSet::new();
    // The models of a run with the same targets compare: one stands for all of them.
    let mut others = places.iter().filter(|place| {
        let outputs = &selected.model(**place).outputs;
        let output = selected.output(**place).unwrap_or_default();
        seen.insert((
            place.store,
            outputs.get(output as usize).map(|output| &output.targets),
        ))
    });
    let first = *others.next()?;
    // The partition is the one of the ranking.
    let wanted = |place| selected.wanted(place, Partition::Cv, None);
    let scales = |place| {
        let chose = selected.store(place).selection.as_ref()?;
        chose
            .scales
            .as_ref()
            .filter(|_| chose.score.ends_with(".rmse_scaled"))
    };
    let named = |place| {
        let run = &selected.store(place).run.id;
        format!("`{}` (run {run})", selected.model(place).name)
    };
    others.find_map(|other| {
        let (one, two) = (wanted(first).ok()?, wanted(*other).ok()?);
        let stores = (selected.store(first), selected.store(*other));
        let found = match &selected.scoring.target {
            // A model can predict other targets beside the one that is compared.
            Some(_) => same_dataset(stores.0, stores.1),
            None => common::comparable((stores.0, &one), (stores.1, &two)),
        };
        let found = found.and_then(|()| same_classes(stores.0, stores.1));
        let reason = found.err().or_else(|| {
            let (one, two) = (scales(first)?, scales(*other)?);
            (one != two).then(|| {
                "the runs divide the errors of their targets by different numbers".to_owned()
            })
        })?;
        Some(format!(
            "{} and {} do not compare: {reason}",
            named(first),
            named(*other)
        ))
    })
}

/// A recipe that cuts a measured number makes its own classes.
fn same_classes(one: &RunStore, other: &RunStore) -> Result<(), String> {
    let cut = |store: &RunStore| store.run.extra.get(CUT_POINTS).cloned();
    if cut(one) == cut(other) {
        return Ok(());
    }
    Err("the runs cut the target into classes at different values".into())
}

fn same_dataset(one: &RunStore, other: &RunStore) -> Result<(), String> {
    let name = &one.run.dataset;
    match dag_ml_results::common::same_dataset(one, other) {
        Some(true) => Ok(()),
        Some(false) => Err(format!(
            "the dataset `{name}` does not have the same content in the two runs"
        )),
        None => Err(format!(
            "one of the files does not say which content its dataset `{name}` has: export it again \
             with the part `identity`"
        )),
    }
}
