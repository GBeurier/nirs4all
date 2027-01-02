//! Models two by two, on the rows that both predict. A difference is described by default. A test
//! is asked for, runs in the Methods library, and is refused when its conditions are absent.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};

use dag_ml_core::{MetricObjective, RegressionMetricKind as Kind};
use dag_ml_results::store::{Basis, Column, Labels, Metric, Partition, Predictor, RunStore, Task};
use dag_ml_results::table::Answer;
use serde_json::{json, Value};

use super::consensus::{by_field, Block};
use super::index::not_independent;
use super::question::Compare;
use super::ranking::{common_rows, incomparable, score_on};
use super::select::{Place, Selected};
use super::summary::{fold_scores, level, procedure, score_of, student_limit};
use super::table::{answer, notes_on, Lines};
use super::ScoreName;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Test {
    Bootstrap,
    T,
    Wilcoxon,
    CorrectedT,
    McNemar,
    Friedman,
}

impl Test {
    fn read(name: &str) -> Result<Self, String> {
        Ok(match name {
            "bootstrap" => Self::Bootstrap,
            "t" => Self::T,
            "wilcoxon" => Self::Wilcoxon,
            "corrected_t" => Self::CorrectedT,
            "mcnemar" => Self::McNemar,
            "friedman" => Self::Friedman,
            _ => {
                return Err(format!(
                    "unknown test `{name}`: use bootstrap, t, wilcoxon, corrected_t, mcnemar or friedman"
                ))
            }
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Bootstrap => "bootstrap",
            Self::T => "t",
            Self::Wilcoxon => "wilcoxon",
            Self::CorrectedT => "corrected_t",
            Self::McNemar => "mcnemar",
            Self::Friedman => "friedman",
        }
    }
}

/// How the p-values of one table count that there are several.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Adjust {
    Holm,
    BenjaminiHochberg,
    None,
}

impl Adjust {
    fn read(name: Option<&str>) -> Result<Self, String> {
        match name.unwrap_or("holm") {
            "holm" => Ok(Self::Holm),
            "bh" => Ok(Self::BenjaminiHochberg),
            "none" => Ok(Self::None),
            name => Err(format!("unknown `adjust`: `{name}`. Use holm, bh or none")),
        }
    }

    /// The p-values adjusted as one family. An empty one is no member of it.
    fn apply(self, p_values: &[f64]) -> Result<Vec<f64>, String> {
        let method = match self {
            Self::Holm => "diagnostics.holm_adjust",
            Self::BenjaminiHochberg => "diagnostics.bh_adjust",
            Self::None => return Ok(vec![f64::NAN; p_values.len()]),
        };
        let family = p_values.iter().copied().filter(|p| !p.is_nan());
        let family = Vec::from_iter(family);
        if family.is_empty() {
            return Ok(p_values.to_vec());
        }
        let made = procedure(method, json!({}), (&family, 1), None, None)?;
        let mut adjusted = made["adjusted"].iter().copied();
        let of = |p: &f64| {
            if p.is_nan() {
                f64::NAN
            } else {
                adjusted.next().unwrap_or(f64::NAN)
            }
        };
        Ok(p_values.iter().map(of).collect())
    }
}

/// What a test on rows compares for each of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loss {
    Absolute,
    Squared,
    Signed,
}

impl Loss {
    /// The loss whose mean orders two models on the same rows as the metric does.
    fn of(metric: &Metric) -> Option<Self> {
        let Metric::Native(kind) = metric else {
            return None;
        };
        match kind {
            Kind::Mae | Kind::Nmae => Some(Self::Absolute),
            Kind::Bias => Some(Self::Signed),
            Kind::Mse
            | Kind::Rmse
            | Kind::R2
            | Kind::Nmse
            | Kind::Nrmse
            | Kind::RpdRmse
            | Kind::Rpiq
            | Kind::Consistency
            | Kind::RmseScaled => Some(Self::Squared),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Absolute => "the mean absolute error (MAE)",
            Self::Squared => "the mean squared error (MSE)",
            Self::Signed => "the bias",
        }
    }

    /// Whether the mean of the loss is the score itself, in its unit.
    fn is_score(metric: &Metric) -> bool {
        matches!(metric, Metric::Native(Kind::Mae | Kind::Mse | Kind::Bias))
    }

    fn value(self, measured: f64, predicted: f64) -> f64 {
        let residual = predicted - measured;
        match self {
            Self::Absolute => residual.abs(),
            Self::Squared => residual * residual,
            Self::Signed => residual,
        }
    }
}

/// The predictions of one model for one target, by row of its store and repetition of the
/// cross-validation. The lines of one row are side by side.
struct Side {
    keys: Vec<(u32, u32)>,
    /// What the fold of each line has in common with the same fold of another run.
    draws: Vec<u64>,
    names: Vec<String>,
    /// Not a number is a hidden value.
    measured: Vec<f64>,
    predicted: Vec<f64>,
}

impl Side {
    /// `draws` has one number for each fold of the store.
    fn read(
        selected: &Selected,
        place: Place,
        name: &ScoreName,
        draws: &[u64],
    ) -> Result<Self, String> {
        let predictor = match name.basis {
            Basis::Average => Some(Predictor::Average),
            Basis::WeightedAverage => Some(Predictor::WeightedAverage),
            _ => None,
        };
        let rows = selected.rows(place, name.partition, predictor)?;
        let width = rows.predicted.width();
        let target = match selected.target(place)? {
            Some(target) => target as usize,
            None if width == 1 => 0,
            None => {
                let names = selected.target_names(place)?.join(", ");
                return Err(format!(
                    "a model predicts several targets ({names}): name one with score_on(target=...)"
                ));
            }
        };
        let folds = &selected.store(place).folds;
        let fold = |line: usize| Some(rows.fold.as_ref()?[line] as usize);
        let mut keys: Vec<(u32, u32)> = Vec::with_capacity(rows.places.len());
        for (line, row) in rows.places.iter().enumerate() {
            let repetition = match fold(line).and_then(|fold| folds.get(fold)) {
                Some(fold) => fold.cv_repetition,
                // The folds of one repetition together: the lines of a row follow the repetitions.
                None => match keys.last() {
                    Some((last, repetition)) if last == row => repetition + 1,
                    _ => 0,
                },
            };
            keys.push((*row, repetition));
        }
        let draw = |line| fold(line).and_then(|fold| draws.get(fold)).copied();
        let draws = (0..keys.len()).map(|line| draw(line).unwrap_or_default());
        let measured = rows.measured.iter().enumerate().map(|(line, cells)| {
            let known = rows
                .mask
                .as_ref()
                .is_none_or(|mask| mask[line * width + target]);
            // A row without a prediction is not compared.
            let known = known && !rows.predicted[line][target].is_nan();
            match cells.get(target) {
                Some(cell) if known => *cell,
                _ => f64::NAN,
            }
        });
        Ok(Self {
            draws: draws.collect(),
            keys,
            measured: measured.collect(),
            predicted: rows.predicted.iter().map(|cells| cells[target]).collect(),
            names: rows.names,
        })
    }

    fn residual(&self, line: usize) -> f64 {
        self.predicted[line] - self.measured[line]
    }
}

/// A number for each fold of a store: the same in two runs when it predicts the same samples. The
/// second fold with the same samples has another number than the first one.
fn draws_of(store: &RunStore) -> Vec<u64> {
    let mut known = HashMap::new();
    let draws = store.folds.iter().map(|fold| {
        let names = fold.predicted.iter();
        let mut names = Vec::from_iter(names.map(|row| store.samples.names.get(*row as usize)));
        names.sort_unstable();
        let count = known.entry(names.clone()).or_insert(0_usize);
        *count += 1;
        let mut hash = DefaultHasher::new();
        (names, *count).hash(&mut hash);
        hash.finish()
    });
    draws.collect()
}

/// The lines of two models for the same measured rows.
#[derive(Debug, Default, PartialEq)]
struct Matched {
    /// The predictions two by two: those of one row in one repetition, and of one fold when there
    /// are several.
    lines: Vec<[usize; 2]>,
    /// One line of each model for the rows that both predict, in no common fold.
    apart: Vec<[usize; 2]>,
}

fn matched(model: &Side, reference: &Side, one_store: bool) -> Matched {
    fn join<'s, K: Hash + Eq>(
        sides: [&'s Side; 2],
        sample: impl Fn(&'s Side, usize) -> K,
    ) -> Matched {
        // The lines of one row in one repetition.
        let [model, reference] = sides.map(|side| {
            let lines = Vec::from_iter(0..side.keys.len());
            let same = lines.chunk_by(|one, next| side.keys[*one] == side.keys[*next]);
            let same = same.map(|lines| {
                let key = (sample(side, lines[0]), side.keys[lines[0]].1);
                (key, lines[0]..lines[0] + lines.len())
            });
            same.collect::<Vec<_>>()
        });
        let reference = reference.into_iter().collect::<HashMap<_, _>>();
        let mut found = Matched::default();
        for (key, lines) in model {
            let Some(others) = reference.get(&key) else {
                continue;
            };
            let first = [lines.start, others.start];
            if lines.len() == 1 && others.len() == 1 {
                found.lines.push(first);
                continue;
            }
            let before = found.lines.len();
            for line in lines {
                let draw = sides[0].draws[line];
                let mut others = others.clone();
                let other = others.find(|other| sides[1].draws[*other] == draw);
                found.lines.extend(other.map(|other| [line, other]));
            }
            if found.lines.len() == before {
                found.apart.push(first);
            }
        }
        found
    }
    let mut found = if one_store && model.keys == reference.keys && model.draws == reference.draws {
        Matched {
            lines: (0..model.keys.len()).map(|line| [line, line]).collect(),
            apart: Vec::new(),
        }
    } else if one_store {
        join([model, reference], |side, line| side.keys[line].0)
    } else {
        // Two runs number their rows in their own way: the name says which sample it is.
        join([model, reference], |side, line| side.names[line].as_str())
    };
    let known = |lines: &[usize; 2]| {
        !model.measured[lines[0]].is_nan() && !reference.measured[lines[1]].is_nan()
    };
    found.lines.retain(known);
    found.apart.retain(known);
    found
}

/// What makes two rows depend on each other, from the weakest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kinship {
    None,
    Sample,
    Group,
}

/// The independent unit of each row of a store: the rows that a group, a sample or an origin
/// links, directly or through other rows, or the row alone.
struct Units {
    kinship: Kinship,
    codes: Vec<i64>,
}

impl Units {
    /// The declared links, and the ones of a column of the question beside them.
    fn of(store: &RunStore, column: Option<&str>) -> Result<Self, String> {
        let samples = &store.samples;
        let found = column.map(|name| samples.metadata.iter().find(|(own, _)| own == name));
        // An added row names the row that it was made from, which has no origin itself.
        let origin = samples.origin.as_ref().map(|added| {
            let codes = (0..).zip(added.values.iter());
            let codes: HashMap<_, u32> = codes.map(|(code, name)| (name, code)).collect();
            let own = samples.names.iter().zip(added.codes.iter());
            let own = own.map(|(name, code)| *codes.get(name).unwrap_or(code));
            Labels {
                values: added.values.clone(),
                codes: own.collect(),
            }
        });
        let asked = match (column, found.flatten()) {
            (_, Some((_, cells))) => Some(coded(cells)),
            (Some(name), None) if name != "group" || samples.group.is_none() => {
                let names = samples.metadata.iter().map(|(name, _)| name.as_str());
                let names = names.collect::<Vec<_>>().join(", ");
                return Err(format!(
                    "the dataset `{}` has no column `{name}` in its metadata ({names}) to group the samples",
                    store.run.dataset
                ));
            }
            _ => None,
        };
        let links = [
            (Kinship::Group, asked),
            (Kinship::Group, samples.group.as_ref().map(labelled)),
            (Kinship::Group, origin.as_ref().map(labelled)),
            (Kinship::Sample, samples.sample.as_ref().map(labelled)),
        ];
        let links = links.into_iter();
        let links = links.filter_map(|(kind, codes)| Some((kind, codes?)));
        let (kinds, columns): (Vec<_>, Vec<_>) = links.unzip();
        Ok(Self {
            kinship: kinds.into_iter().max().unwrap_or(Kinship::None),
            codes: linked(&columns, samples.names.len()),
        })
    }
}

/// The rows that share a value in one of the columns, directly or through other rows, have one
/// number: the first of them. A row without a value is linked to none.
fn linked(columns: &[Vec<Option<i64>>], rows: usize) -> Vec<i64> {
    fn first(of: &mut [usize], mut row: usize) -> usize {
        while of[row] != row {
            of[row] = of[of[row]];
            row = of[row];
        }
        row
    }
    let mut of = Vec::from_iter(0..rows);
    for column in columns {
        let mut known = BTreeMap::new();
        let coded = column.iter().enumerate();
        for (row, code) in coded.filter_map(|(row, code)| Some((row, (*code)?))) {
            let other = *known.entry(code).or_insert(row);
            let (one, other) = (first(&mut of, row), first(&mut of, other));
            of[one.max(other)] = one.min(other);
        }
    }
    (0..rows).map(|row| first(&mut of, row) as i64).collect()
}

fn labelled(labels: &Labels) -> Vec<Option<i64>> {
    let codes = labels.codes.iter();
    codes
        .map(|code| (*code != Labels::NONE).then_some(i64::from(*code)))
        .collect()
}

/// A number for each different value of a column.
fn coded(column: &Column) -> Vec<Option<i64>> {
    fn number<K: Ord>(cells: impl Iterator<Item = Option<K>>) -> Vec<Option<i64>> {
        let mut known = BTreeMap::new();
        let mut code = |cell: K| {
            let next = known.len() as i64;
            *known.entry(cell).or_insert(next)
        };
        cells.map(|cell| cell.map(&mut code)).collect()
    }
    match column {
        Column::Text(labels) => labelled(labels),
        Column::Integer(cells) => number(cells.iter().copied()),
        Column::Bool(cells) => number(cells.iter().copied()),
        Column::Number(cells) => number(
            cells
                .iter()
                .map(|cell| (!cell.is_nan()).then(|| cell.to_bits())),
        ),
    }
}

/// What a test gives for two models. Not a number is an empty cell.
#[derive(Clone, Copy, Debug)]
struct Tested {
    statistic: f64,
    p_value: f64,
    limits: [f64; 2],
    effect_size: f64,
}

/// The rows that two models share, ready for a test.
struct Pairs<'a> {
    model: &'a Side,
    reference: &'a Side,
    lines: &'a [[usize; 2]],
    /// The independent unit of each line.
    units: Vec<i64>,
    n_units: usize,
}

impl Pairs<'_> {
    /// One number for the model and one for the reference, line after line.
    fn of(&self, value: impl Fn(&Side, usize) -> f64) -> Vec<f64> {
        let values = self
            .lines
            .iter()
            .flat_map(|[left, right]| [value(self.model, *left), value(self.reference, *right)]);
        values.collect()
    }

    fn measured(&self) -> Vec<f64> {
        self.lines
            .iter()
            .map(|[line, _]| self.model.measured[*line])
            .collect()
    }

    fn losses(&self, loss: Loss) -> Vec<f64> {
        self.of(|side, line| loss.value(side.measured[line], side.predicted[line]))
    }

    /// The correlation of the residuals of the two models.
    fn correlation(&self) -> Option<f64> {
        let residuals = self.of(Side::residual);
        let [left, right] = [0, 1].map(|side| {
            let own = residuals.iter().skip(side).step_by(2);
            own.copied().collect::<Vec<_>>()
        });
        let moves = |values: &[f64]| values.iter().any(|value| *value != values[0]);
        if left.len() < 3 || !moves(&left) || !moves(&right) {
            return None;
        }
        let params = json!({"n_permutations": 0});
        let made = procedure(
            "diagnostics.correlation_test",
            params,
            (&left, 1),
            Some(right),
            None,
        );
        made.ok()?["coefficient"].first().copied()
    }

    fn bootstrap(&self, metric: &Metric, level: f64, seed: u64) -> Result<Tested, String> {
        let mut params = json!({"confidence": level, "seed": seed});
        let own = match metric {
            Metric::Native(Kind::Rmse) => Some("rmse"),
            Metric::Native(Kind::Mae) => Some("mae"),
            Metric::Native(Kind::R2) => Some("r2"),
            Metric::Native(Kind::Accuracy) => Some("accuracy"),
            _ => None,
        };
        params["metric"] = own.unwrap_or("mean_score").into();
        let (x, y) = match own {
            Some(_) => (
                self.of(|side, line| side.predicted[line]),
                Some(self.measured()),
            ),
            None => (self.losses(Loss::of(metric).unwrap_or(Loss::Signed)), None),
        };
        // The rows of a group are drawn together.
        let groups = (self.n_units < self.lines.len()).then(|| self.units.clone());
        let made = procedure("diagnostics.paired_bootstrap", params, (&x, 2), y, groups)?;
        Ok(Tested {
            statistic: f64::NAN,
            p_value: f64::NAN,
            limits: [made["interval"][0], made["interval"][1]],
            effect_size: f64::NAN,
        })
    }

    fn student(&self, metric: &Metric, loss: Loss, level: f64) -> Result<Tested, String> {
        let mut tested = student(&self.losses(loss), 0.0, level)?;
        if !Loss::is_score(metric) {
            // The limits are in squared units, and the difference of the table is not.
            tested.limits = [f64::NAN; 2];
        }
        Ok(tested)
    }

    fn wilcoxon(&self, loss: Loss) -> Result<Tested, String> {
        let params = json!({"test": "wilcoxon"});
        let made = procedure(
            "diagnostics.model_comparison",
            params,
            (&self.losses(loss), 2),
            None,
            None,
        )?;
        let [above, below] = ["r_plus", "r_minus"].map(|name| made[name][0]);
        Ok(Tested {
            statistic: made["statistic"][0],
            p_value: made["p_value"][0],
            limits: [f64::NAN; 2],
            effect_size: (above - below) / (above + below),
        })
    }

    fn mcnemar(&self) -> Result<Tested, String> {
        let right = self.of(|side, line| f64::from(side.predicted[line] == side.measured[line]));
        let params = json!({"test": "mcnemar"});
        let made = procedure(
            "diagnostics.model_comparison",
            params,
            (&right, 2),
            None,
            None,
        )?;
        let [model, reference] = ["first_only", "second_only"].map(|name| made[name][0]);
        Ok(Tested {
            statistic: made["statistic"][0],
            p_value: made["p_value"][0],
            limits: [f64::NAN; 2],
            effect_size: model / (model + reference) - 0.5,
        })
    }
}

/// The paired Student test of two columns, with the variance that `ratio` adds for training rows
/// in common (Nadeau and Bengio 2003).
fn student(pairs: &[f64], ratio: f64, level: f64) -> Result<Tested, String> {
    let n = pairs.len() / 2;
    let params = match ratio > 0.0 {
        true => json!({"test": "corrected_t", "test_train_ratio": ratio}),
        false => json!({"test": "paired_t"}),
    };
    let made = procedure(
        "diagnostics.model_comparison",
        params,
        (pairs, 2),
        None,
        None,
    )?;
    let [difference, error] = ["difference", "standard_error"].map(|name| made[name][0]);
    let reach = student_limit(n, level)? * error;
    Ok(Tested {
        statistic: made["statistic"][0],
        p_value: made["p_value"][0],
        limits: [difference - reach, difference + reach],
        effect_size: difference / (error / (1.0 / n as f64 + ratio).sqrt()),
    })
}

/// The rows of validation for each training row, for the corrected test. Its correction holds for
/// folds of one size: the rest of a division may make them differ by one sample.
fn test_train_ratio(store: &RunStore) -> Result<f64, String> {
    let samples = store.samples.sample.iter().map(labelled);
    let samples = linked(&Vec::from_iter(samples), store.samples.names.len());
    let count = |rows: &[u32]| {
        let codes = rows.iter().map(|row| samples[*row as usize]);
        codes.collect::<BTreeSet<_>>().len()
    };
    let folds = store.folds.iter().filter(|fold| !fold.held_out);
    let sizes = folds.map(|fold| (count(&fold.predicted), count(&fold.learned)));
    let sizes = Vec::from_iter(sizes);
    let ends = |of: fn(&(usize, usize)) -> usize| {
        let sizes = sizes.iter().map(of);
        (sizes.clone().min().unwrap_or(0), sizes.max().unwrap_or(0))
    };
    let (predicted, learned) = (ends(|size| size.0), ends(|size| size.1));
    if sizes.len() < 2 || learned.0 == 0 {
        return Err("corrected_t compares the scores of several folds, and this run has no cross-validation".into());
    }
    if predicted.1 - predicted.0 > 1 || learned.1 - learned.0 > 1 {
        return Err(format!(
            "corrected_t needs folds of the same size. These predict {} to {} samples and learn {} to {}",
            predicted.0, predicted.1, learned.0, learned.1
        ));
    }
    // The largest ratio gives the widest interval.
    let ratios = sizes
        .iter()
        .map(|(predicted, learned)| *predicted as f64 / *learned as f64);
    Ok(ratios.fold(0.0, f64::max))
}

/// Whether two runs cut the same samples into the same folds.
fn same_folds(left: &RunStore, right: &RunStore) -> bool {
    let named = |store: &RunStore| {
        let folds = store
            .folds
            .iter()
            .filter(|fold| !fold.held_out)
            .map(|fold| {
                let names = |rows: &[u32]| {
                    let names = rows
                        .iter()
                        .map(|row| store.samples.names[*row as usize].clone());
                    names.collect::<BTreeSet<_>>()
                };
                (
                    fold.cv_repetition,
                    names(&fold.learned),
                    names(&fold.predicted),
                )
            });
        folds.collect::<Vec<_>>()
    };
    named(left) == named(right)
}

/// Refuse a test whose conditions are absent for this score.
fn admit(test: Test, name: &ScoreName, classes: bool) -> Result<(), String> {
    let (asked, partition) = (test.name(), name.partition);
    let metric = &name.metric;
    if name.partition == Partition::Train {
        return Err(format!(
            "no test on `{name}`: the models learned these rows. Use the scores of a test set, such as score=\"test.{metric}\""
        ));
    }
    if test == Test::CorrectedT {
        return match (name.partition, name.basis) {
            (Partition::Cv, Basis::Mean) => Ok(()),
            (Partition::Cv, _) => Err(format!(
                "corrected_t compares the mean of the scores of the folds, and says nothing on `{name}`: write score=\"cv_mean.{metric}\""
            )),
            _ => Err(format!(
                "corrected_t is for the folds of a cross-validation, and `{name}` is on `{partition}`: use bootstrap, t or wilcoxon there"
            )),
        };
    }
    if name.partition == Partition::Cv {
        return Err(format!(
            "no {asked} on `{name}`: the folds share their training rows, and the result would look more certain than it is. Use the scores of a test set, such as score=\"test.{metric}\", or test=\"corrected_t\" with score=\"cv_mean.{metric}\""
        ));
    }
    let whole = [Basis::Pooled, Basis::Average, Basis::WeightedAverage];
    if !whole.contains(&name.basis) {
        return Err(format!(
            "{asked} compares the predictions of the rows, and `{name}` joins the scores of the folds: write score=\"{partition}.{metric}\""
        ));
    }
    match test {
        Test::McNemar if !classes => Err(
            "mcnemar compares two classifiers. For measured quantities use bootstrap, t or wilcoxon".into(),
        ),
        Test::T | Test::Wilcoxon if classes => Err(format!(
            "{asked} compares errors of measured quantities. For classes use mcnemar, or bootstrap with score=\"{partition}.accuracy\""
        )),
        Test::T | Test::Wilcoxon if Loss::of(&name.metric).is_none() => Err(format!(
            "{asked} cannot test `{metric}`, which is no mean over the samples: use mae, rmse, r2 or bias"
        )),
        Test::Bootstrap
            if !matches!(
                &name.metric,
                Metric::Native(Kind::Rmse | Kind::Mse | Kind::Mae | Kind::R2 | Kind::Bias | Kind::Accuracy)
            ) =>
        {
            Err(format!(
                "the bootstrap has no `{metric}`: use rmse, mse, mae, r2, bias or accuracy"
            ))
        }
        _ => Ok(()),
    }
}

/// The model that the others are compared with, when the question names none.
fn usual_reference(selected: &Selected, places: &[Place]) -> Result<Place, String> {
    let chosen = selected.stores().into_iter().filter_map(|store| {
        let selection = selected.results.stores[store].selection.as_ref()?;
        let model = selection.chosen?;
        Some(Place { store, model })
    });
    let chosen = Vec::from_iter(chosen);
    if let Some(call) = selected.results.call.as_ref().filter(|_| chosen.len() > 1) {
        // The best model of the whole call of `run`.
        let best = find(selected, &call.chosen)?;
        if places.contains(&best) {
            return Ok(best);
        }
    }
    match chosen.as_slice() {
        [one] if places.contains(one) => Ok(*one),
        [_] => Err("the best model of the run is not in this selection: give `reference`, the id of a model, or \"all\" for every pair".into()),
        [] => Err("these results come without a choice of the best model: give `reference`, the id of a model, or \"all\" for every pair".into()),
        _ => Err("these models come from several runs, and no single one is the best: give `reference`, the id of a model, or \"all\" for every pair".into()),
    }
}

/// The model of an id, in the selection or else in all the results.
fn find(selected: &Selected, id: &str) -> Result<Place, String> {
    let named = |place: &Place| selected.model(*place).id == id;
    let all = selected
        .results
        .stores
        .iter()
        .enumerate()
        .flat_map(|(store, run)| {
            (0..run.models.len() as u32).map(move |model| Place { store, model })
        });
    let found = selected.models.iter().copied().chain(all).find(named);
    found.ok_or_else(|| {
        format!("no model has the id `{id}`. The column `id` of `table()` lists them")
    })
}

/// Whether the scores on a partition chose one of these models, in its run or in the question.
fn chose(selected: &Selected, stores: &[usize], partition: Partition) -> bool {
    let of_run = |store: &usize| {
        let place = Place {
            store: *store,
            model: 0,
        };
        let usual = selected.score_name(place, None);
        selected.results.stores[*store].selection.is_some()
            && usual.is_ok_and(|name| name.partition == partition)
    };
    selected.chosen_on.contains(&partition) || stores.iter().any(of_run)
}

/// Keep the predictions of the models: of each one for every pair, or of the reference alone.
struct Sides<'s, 'a> {
    selected: &'s Selected<'a>,
    name: ScoreName,
    keep: bool,
    known: HashMap<Place, Result<std::rc::Rc<Side>, String>>,
    /// The number of each fold, by store.
    draws: HashMap<usize, Vec<u64>>,
}

impl Sides<'_, '_> {
    fn get(&mut self, place: Place, keep: bool) -> Result<std::rc::Rc<Side>, String> {
        if let Some(side) = self.known.get(&place) {
            return side.clone();
        }
        let draws = self.draws.entry(place.store);
        let draws = draws.or_insert_with(|| draws_of(self.selected.store(place)));
        let side = Side::read(self.selected, place, &self.name, draws).map(std::rc::Rc::new);
        if keep || self.keep {
            self.known.insert(place, side.clone());
        }
        side
    }
}

pub fn compare(selected: &Selected, asked: &Compare) -> Result<Answer, String> {
    let test = asked.test.as_deref().map(Test::read).transpose()?;
    let adjust = Adjust::read(asked.adjust.as_deref())?;
    let level = level(asked.level)?;
    if test == Some(Test::Friedman) {
        return friedman(selected, asked, adjust);
    }
    let places = selected
        .models
        .iter()
        .filter(|place| !selected.stays_out(**place));
    let places = Vec::from_iter(places.copied());
    let all = asked.reference.as_deref() == Some("all");
    let pairs = if all {
        let pairs = places.iter().enumerate();
        let pairs =
            pairs.flat_map(|(at, first)| places[at + 1..].iter().map(|next| (*next, *first)));
        Vec::from_iter(pairs)
    } else {
        let reference = match asked.reference.as_deref() {
            Some(id) => find(selected, id)?,
            None => usual_reference(selected, &places)?,
        };
        let others = places.iter().filter(|place| **place != reference);
        others.map(|place| (*place, reference)).collect()
    };
    let Some((_, first)) = pairs.first().copied() else {
        return Err("a comparison needs two models: this selection has one at most".into());
    };
    let involved = places
        .iter()
        .copied()
        .chain([first])
        .collect::<BTreeSet<_>>();
    let involved = Vec::from_iter(involved);
    if let Some(reason) = incomparable(selected, &involved) {
        return Err(reason);
    }

    // One score for all the pairs: the one of the reference.
    let mut name = score_of(selected, first, asked.score.as_deref())?;
    if test == Some(Test::CorrectedT) && asked.score.is_none() {
        name.basis = Basis::Mean;
    }
    let classes = selected.store(first).run.task == Task::Classification;
    let mut stores = Vec::from_iter(involved.iter().map(|place| place.store));
    stores.dedup();
    if let Some(test) = test {
        admit(test, &name, classes)?;
        for store in &stores {
            let store = &selected.results.stores[*store];
            let shared = not_independent(store, &selected.scoring.scans(store));
            if let Some(why) = shared.get(&name.partition) {
                return Err(format!("no {} here: {why}", test.name()));
            }
        }
    }
    let ratio = match test {
        Some(Test::CorrectedT) => test_train_ratio(selected.store(first))?,
        _ => 0.0,
    };
    let other = stores.iter().filter(|store| **store != first.store);
    for store in other.filter(|_| test == Some(Test::CorrectedT)) {
        if !same_folds(&selected.results.stores[*store], selected.store(first)) {
            return Err("corrected_t needs the same folds for every model, and these runs cut the samples in different ways".into());
        }
    }

    let units = stores.iter().map(|store| {
        let units = Units::of(&selected.results.stores[*store], asked.group.as_deref());
        (*store, units)
    });
    let units = units.collect::<BTreeMap<_, _>>();
    let objective = selected.objective(&name);
    let seed = asked.random_state.unwrap_or(0);
    let exploratory = chose(selected, &stores, name.partition);
    let mut sides = Sides {
        selected,
        name: name.clone(),
        keep: all,
        known: HashMap::new(),
        draws: HashMap::new(),
    };
    let mut found = Vec::new();
    let mut unread = BTreeSet::new();
    let mut apart = false;
    for (model, reference) in pairs {
        let mut line = Line::new(model, reference);
        let common = common_rows(selected, &[model, reference], &name)?;
        let left_out = common.iter().flat_map(|(_, excluded)| excluded).next();
        line.reason = left_out.map(|excluded| excluded.reason.clone());
        let score = |place| match &common {
            Some((rows, _)) => score_on(selected, place, &name, rows),
            None => selected.own_score(place, &name),
        };
        if line.reason.is_none() {
            let scores = [score(model), score(reference)];
            line.n = Some(scores[0].count);
            for (to, score) in line.scores.iter_mut().zip(scores) {
                match score.value {
                    Ok(value) => *to = value,
                    Err(reason) => line.reason = Some(reason.0),
                }
            }
        }
        let read = sides.get(reference, true);
        let read = read.and_then(|reference| Ok((sides.get(model, false)?, reference)));
        match read {
            Ok((left, right)) => {
                let found = matched(&left, &right, model.store == reference.store);
                apart |= !found.apart.is_empty();
                let lines = found.lines;
                let differ = |[at, other]: &[usize; 2]| {
                    let (one, two) = (left.measured[*at], right.measured[*other]);
                    (one - two).abs() > 1e-9 * one.abs().max(two.abs())
                };
                if let Some([at, _]) = lines.iter().find(|lines| differ(lines)) {
                    return Err(format!(
                        "the runs do not have the same measured value for `{}`: their models do not predict the same thing",
                        left.names[*at]
                    ));
                }
                // The units of the run that says most about its samples.
                let kin = [(model, 0), (reference, 1)];
                let kin = kin.map(|(place, side)| (&units[&place.store], side));
                let known = kin
                    .iter()
                    .filter_map(|(units, side)| Some((units.as_ref().ok()?, *side)));
                let known = known.max_by_key(|(units, side)| (units.kinship, 1 - side));
                let Some((own, side)) = known else {
                    return Err(kin[0].0.as_ref().err().cloned().unwrap_or_default());
                };
                let keys = [&left.keys, &right.keys][side];
                let code = |lines: &[usize; 2]| own.codes[keys[lines[side]].0 as usize];
                let codes = Vec::from_iter(lines.iter().map(code));
                let others = found.apart.iter().map(code);
                let rows = Pairs {
                    model: &left,
                    reference: &right,
                    lines: &lines,
                    n_units: BTreeSet::from_iter(codes.iter().copied().chain(others)).len(),
                    units: codes,
                };
                line.n_groups = Some(rows.n_units);
                line.correlation = (!classes).then(|| rows.correlation()).flatten();
                if let (Some(test), None) = (test, &line.reason) {
                    let alone = [Test::T, Test::Wilcoxon, Test::McNemar].contains(&test);
                    if alone && rows.n_units < lines.len() {
                        return Err(dependent(test, own.kinship, lines.len(), rows.n_units));
                    }
                    let loss = Loss::of(&name.metric).unwrap_or(Loss::Squared);
                    let tested = match test {
                        Test::Bootstrap => rows.bootstrap(&name.metric, level, seed),
                        Test::T => rows.student(&name.metric, loss, level),
                        Test::Wilcoxon => rows.wilcoxon(loss),
                        Test::McNemar => rows.mcnemar(),
                        Test::CorrectedT if common.is_some() => {
                            Err("the two models do not predict the same rows".into())
                        }
                        _ => on_folds(selected, [model, reference], &name, ratio, level),
                    };
                    line.tested(tested);
                }
            }
            Err(why) if test.is_some() => {
                return Err(format!(
                    "the test needs the predictions of the models: {why}"
                ))
            }
            Err(why) => {
                unread.insert(why);
            }
        }
        found.push(line);
    }

    let p_values = Vec::from_iter(found.iter().map(|line| line.p_value()));
    let adjusted = adjust.apply(&p_values)?;
    let mut notes = notes_on(selected, &BTreeSet::from([name.partition]));
    let on_rows = found.iter().any(|line| line.correlation.is_some());
    for why in unread {
        notes.push(format!(
            "the residuals and the groups of some pairs are not known: {why}"
        ));
    }
    if apart {
        notes.push("the folds of some models predict other rows: `residual_correlation` is on the predictions of the folds that both models have".into());
    }
    let limits = found.iter().any(|line| line.has_limits());
    let reasons = test.is_some() || found.iter().any(|line| line.reason.is_some());
    let columns = [
        "model",
        "reference",
        "#score_model",
        "#score_reference",
        "#difference",
    ];
    let mut lines = Lines::new(&columns);
    for (line, adjusted) in found.iter().zip(adjusted) {
        let id = |place| selected.model(place).id.as_str();
        let [model, reference] = line.scores;
        let difference = model - reference;
        let better = match objective {
            Some(MetricObjective::Minimize) => Some(difference < 0.0),
            Some(MetricObjective::Maximize) => Some(difference > 0.0),
            None => None,
        };
        // Neither of two equal models is the better one.
        let better = better.filter(|_| difference != 0.0 && !difference.is_nan());
        let mut cells = vec![
            ("model", json!(id(line.model))),
            ("reference", json!(id(line.reference))),
            ("score_model", json!(model)),
            ("score_reference", json!(reference)),
            ("difference", json!(difference)),
            ("better", json!(better)),
            ("n", json!(line.n)),
            ("n_groups", json!(line.n_groups)),
        ];
        if on_rows {
            cells.push(("residual_correlation", json!(line.correlation)));
        }
        if let Some(test) = test {
            let made = line.tested;
            let number = |of: fn(&Tested) -> f64| json!(made.as_ref().map(of));
            cells.push(("test", json!(test.name())));
            if test != Test::Bootstrap {
                cells.push(("statistic", number(|made| made.statistic)));
                cells.push(("p_value", number(|made| made.p_value)));
                if adjust != Adjust::None {
                    cells.push(("p_adjusted", json!(adjusted)));
                }
                cells.push(("effect_size", number(|made| made.effect_size)));
            }
            if limits {
                cells.push(("lower", number(|made| made.limits[0])));
                cells.push(("upper", number(|made| made.limits[1])));
            }
            cells.push(("exploratory", json!(exploratory)));
        }
        if reasons {
            cells.push(("reason", json!(line.reason)));
        }
        lines.push(cells);
    }
    let mut record = json!({"score": name.to_string(), "reference": match all {
        true => "all",
        false => selected.model(first).id.as_str(),
    }});
    if let Some(test) = test {
        let family = p_values.iter().filter(|p| !p.is_nan()).count();
        let (tested, text) = describe(test, &name, level, seed);
        notes.push(text);
        record["test"] = json!(test.name());
        record["tested"] = json!(tested);
        record["level"] = json!(level);
        if test == Test::Bootstrap {
            record["random_state"] = json!(seed);
            if found.len() > 1 {
                notes.push(
                    "each interval is for its own pair, without a correction for their number"
                        .into(),
                );
            }
        } else if adjust != Adjust::None && family > 1 {
            let way = match adjust {
                Adjust::Holm => "Holm: the chance of one false difference or more in the table",
                _ => "Benjamini and Hochberg: the share of false differences among those found",
            };
            notes.push(format!(
                "`p_adjusted` counts the {family} tests of this table ({way})"
            ));
        }
        if exploratory {
            notes.push(format!(
                "the rows of `{}` also chose the models: these tests explore, and another test set must confirm them",
                name.partition
            ));
        }
    }
    Ok(Answer {
        record,
        ..answer(lines.table("compare", notes))
    })
}

/// A pair of the table.
struct Line {
    model: Place,
    reference: Place,
    scores: [f64; 2],
    n: Option<u32>,
    n_groups: Option<usize>,
    correlation: Option<f64>,
    tested: Option<Tested>,
    reason: Option<String>,
}

impl Line {
    fn new(model: Place, reference: Place) -> Self {
        Self {
            model,
            reference,
            scores: [f64::NAN; 2],
            n: None,
            n_groups: None,
            correlation: None,
            tested: None,
            reason: None,
        }
    }

    fn tested(&mut self, tested: Result<Tested, String>) {
        match tested {
            Ok(tested) => self.tested = Some(tested),
            Err(reason) => self.reason = Some(reason),
        }
    }

    fn p_value(&self) -> f64 {
        self.tested.map_or(f64::NAN, |tested| tested.p_value)
    }

    fn has_limits(&self) -> bool {
        self.tested.is_some_and(|tested| !tested.limits[0].is_nan())
    }
}

/// Why rows that depend on each other have no test for independent samples.
fn dependent(test: Test, kinship: Kinship, rows: usize, units: usize) -> String {
    let (test, what) = (
        test.name(),
        if kinship == Kinship::Sample {
            "samples"
        } else {
            "groups"
        },
    );
    let cure = match kinship {
        Kinship::Sample => "Average them first with average_scans(), or use bootstrap",
        _ => "Use bootstrap, which draws whole groups",
    };
    format!("{test} needs independent rows, and these {rows} rows come from {units} {what}. {cure}")
}

/// The corrected test on the scores of two models in the same folds.
fn on_folds(
    selected: &Selected,
    places: [Place; 2],
    name: &ScoreName,
    ratio: f64,
    level: f64,
) -> Result<Tested, String> {
    let scores = |place| -> Result<Vec<f64>, String> {
        let found = fold_scores(selected, place, name, selected.target(place)?)?.into_iter();
        let found = found.filter_map(|(_, score)| score.value.ok());
        Ok(found.collect())
    };
    let [model, reference] = [scores(places[0])?, scores(places[1])?];
    let folds = selected
        .store(places[0])
        .folds
        .iter()
        .filter(|fold| !fold.held_out)
        .count();
    if model.len() != folds || reference.len() != folds {
        return Err("a model has no score in some of the folds".into());
    }
    let pairs = model
        .iter()
        .zip(&reference)
        .flat_map(|(model, reference)| [*model, *reference]);
    student(&Vec::from_iter(pairs), ratio, level)
}

/// What a test compares, and how to read it.
fn describe(test: Test, name: &ScoreName, level: f64, seed: u64) -> (String, String) {
    let share = 100.0 * level;
    let loss = Loss::of(&name.metric).unwrap_or(Loss::Squared).name();
    match test {
        Test::Bootstrap => (
            name.to_string(),
            format!("`lower` and `upper` hold the difference of `{name}` at {share} %: bootstrap of whole samples or groups, 9999 draws, random_state={seed}"),
        ),
        Test::T => (
            loss.into(),
            format!("t tests {loss}, and no other score. It needs differences close to normal. `statistic` is positive when the model has the larger one. `effect_size` is the mean difference divided by its standard deviation (Cohen)"),
        ),
        Test::Wilcoxon => (
            loss.into(),
            format!("wilcoxon ranks the differences of the errors of {loss}, and needs them to be symmetric. `effect_size` is the rank correlation, from -1 (the model is better on every sample) to 1"),
        ),
        Test::McNemar => (
            "accuracy".into(),
            "mcnemar tests the accuracy, on the samples where one model alone is right. `effect_size` is the share of them where it is the model, minus one half (Cohen g)".into(),
        ),
        _ => (
            name.to_string(),
            format!("corrected_t tests `{name}`, the mean over the folds. It is approximate: it corrects for the training rows that the folds share (Nadeau and Bengio 2003). `lower` and `upper` hold the difference at {share} %"),
        ),
    }
}

/// The recipes over several datasets: the ranks in each dataset, then the pairs.
fn friedman(selected: &Selected, asked: &Compare, adjust: Adjust) -> Result<Answer, String> {
    if adjust == Adjust::BenjaminiHochberg {
        return Err("friedman compares its pairs with holm. Use adjust=\"holm\", or \"none\" for the test without pairs".into());
    }
    let blocks = by_field(selected, asked.score.as_deref(), "dataset")?;
    let mut recipes: Vec<(&str, &str)> = Vec::new();
    for place in &selected.models {
        let model = selected.model(*place);
        let recipe = (model.recipe_id.as_str(), model.name.as_str());
        if !selected.stays_out(*place) && !recipes.iter().any(|known| known.0 == recipe.0) {
            recipes.push(recipe);
        }
    }
    if recipes.len() < 3 || blocks.len() < 2 {
        return Err(format!(
            "friedman compares three recipes or more on two datasets or more. This selection has {} recipes and {} datasets",
            recipes.len(),
            blocks.len()
        ));
    }
    let mut x = Vec::new();
    let (mut partitions, mut scores) = (BTreeSet::new(), BTreeSet::new());
    for Block { name, groups, .. } in &blocks {
        let [group] = groups.as_slice() else {
            return Err(format!(
                "the dataset `{name}` has scores of a cross-validation and of held-out rows, which do not compare: name one with `score`"
            ));
        };
        if group.score.partition == Partition::Train {
            return Err(format!(
                "no test on `{}`: the models learned these rows",
                group.score
            ));
        }
        let stores = group.ranked.iter().map(|one| one.place.store);
        for store in stores.collect::<BTreeSet<_>>() {
            let store = &selected.results.stores[store];
            let shared = not_independent(store, &selected.scoring.scans(store));
            if let Some(why) = shared.get(&group.score.partition) {
                return Err(format!("no friedman with the dataset `{name}`: {why}"));
            }
        }
        partitions.insert(group.score.partition);
        scores.insert(group.score.to_string());
        for (id, recipe) in &recipes {
            let own = group.ranked.iter();
            let own = own.filter(|one| selected.model(one.place).recipe_id == *id);
            let own = Vec::from_iter(own.map(|one| one.value));
            match own.as_slice() {
                // Methods gives the rank 1 to the smallest number.
                [value] => x.push(if group.descending { -value } else { *value }),
                [] => {
                    return Err(format!(
                        "friedman needs each recipe on each dataset, and `{recipe}` has no score on `{name}`: filter this recipe or this dataset out"
                    ))
                }
                several => {
                    return Err(format!(
                        "friedman needs one score of each recipe on each dataset, and `{recipe}` has {} on `{name}`: keep one run",
                        several.len()
                    ))
                }
            }
        }
    }
    let control = match asked.reference.as_deref() {
        None | Some("all") => None,
        Some(id) => {
            let recipe = selected.model(find(selected, id)?).recipe_id.as_str();
            let at = recipes.iter().position(|known| known.0 == recipe);
            Some(at.ok_or("the recipe of `reference` is not in this selection")?)
        }
    };
    let mut params = json!({"test": "friedman", "posthoc": "none"});
    if adjust == Adjust::Holm {
        params["posthoc"] = json!("holm");
        params["control"] = json!(control.map_or(-1, |at| at as i64));
    }
    let made = procedure(
        "diagnostics.model_comparison",
        params,
        (&x, recipes.len()),
        None,
        None,
    )?;
    let number = |name: &str| made[name][0];
    let (ranks, n) = (&made["average_ranks"], blocks.len());
    // Without pairs of Methods, every pair is described.
    let pairs = made.get("pairs").map(|pairs| {
        let pairs = pairs
            .chunks_exact(2)
            .map(|pair| (pair[0] as usize, pair[1] as usize));
        pairs.collect::<Vec<_>>()
    });
    let pairs = pairs.unwrap_or_else(|| {
        let count = recipes.len();
        let all = (0..count).flat_map(|one| (one + 1..count).map(move |other| (one, other)));
        let kept = |(one, other): &(usize, usize)| {
            control.is_none_or(|control| control == *one || control == *other)
        };
        all.filter(kept).collect()
    });
    let exploratory = !selected.chosen_on.is_disjoint(&partitions);
    let mut lines = Lines::default();
    for (at, (one, other)) in pairs.into_iter().enumerate() {
        let (reference, model) = match control == Some(other) {
            true => (other, one),
            false => (one, other),
        };
        let difference = ranks[model] - ranks[reference];
        let mut cells = vec![
            ("model", json!(recipes[model].0)),
            ("reference", json!(recipes[reference].0)),
            ("rank_model", json!(ranks[model])),
            ("rank_reference", json!(ranks[reference])),
            ("difference", json!(difference)),
            (
                "better",
                json!((difference != 0.0).then_some(difference < 0.0)),
            ),
            ("n", json!(n)),
            ("test", json!("friedman")),
        ];
        if let Some(adjusted) = made.get("adjusted_p_values") {
            cells.push(("p_adjusted", json!(adjusted[at])));
        }
        cells.push(("exploratory", json!(exploratory)));
        lines.push(cells);
    }
    let (statistic, p_value) = (number("statistic"), number("p_value"));
    let mut notes = notes_on(selected, &partitions);
    for block in &blocks {
        for note in &block.notes {
            if !notes.contains(note) {
                notes.push(note.clone());
            }
        }
    }
    notes.push(format!(
        "friedman on {n} datasets and {} recipes: chi-square {statistic:.4}, p = {p_value:.4}. The pairs mean something when this p-value is small",
        recipes.len()
    ));
    notes.push("`model` and `reference` are recipes, and the difference is the one of their mean ranks: a negative one favours the model".into());
    if adjust == Adjust::Holm {
        notes.push("`p_adjusted` counts all the pairs of this table (Holm)".into());
    }
    let named = recipes.iter().zip(ranks);
    let named =
        named.map(|((id, name), rank)| json!({"recipe_id": id, "name": name, "rank": rank}));
    let degrees = n as f64 * (recipes.len() as f64 - 1.0);
    let record = json!({
        "test": "friedman", "score": Vec::from_iter(scores).join(", "),
        "statistic": statistic, "p_value": p_value,
        "iman_davenport": number("iman_davenport"), "iman_davenport_p_value": number("iman_davenport_p_value"),
        // Kendall's W: 1 when every dataset gives the same order.
        "effect_size": statistic / degrees,
        "n": n, "recipes": Value::from_iter(named),
    });
    Ok(Answer {
        record,
        ..answer(lines.table("compare", notes))
    })
}

#[cfg(test)]
#[path = "compare_tests.rs"]
pub(super) mod tests;
