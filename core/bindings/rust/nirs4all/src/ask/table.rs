//! The fields of a model, the scores as columns, and the table of models.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use dag_ml_results::store::{
    Basis, Column, FitState, Labels, Partition, RunStore, Score, Step, Unit,
};
use dag_ml_results::table::{Answer, Table};
use serde_json::{json, Value};

use super::index::{fits, not_independent, refit, refitted};
use super::question::TableOf;
use super::ranking::Ranking;
use super::select::{failure, Place, Selected};
use super::ScoreName;

/// The fields that every model has, as columns and as filters.
const FIELDS: [&str; 33] = [
    "id",
    "name",
    "operator",
    "preprocessings",
    "steps",
    "branch",
    "source",
    "group",
    "params",
    "choices",
    "dataset",
    "run",
    "recipe_id",
    "task",
    "metric",
    "role",
    "input_of",
    "refitted",
    "selected_by",
    "state",
    "error",
    "seconds",
    "seed",
    "n_features",
    "n_train",
    "n_excluded",
    "chosen",
    "variant",
    "node",
    "rank",
    "ranked_by",
    "rank_score",
    "rank_count",
];

/// A column of the table of models, which is also a filter.
#[derive(Clone, Debug, PartialEq)]
pub enum Field {
    /// One of the names above.
    Of(&'static str),
    /// The name of the branch at this depth, from 0.
    Branch(usize),
    Param(String),
    Choice(String),
    /// A score as text. A metric alone is on the partition that chose each model.
    Score(String),
}

impl Field {
    /// The field that a text names. The error lists them.
    pub fn parse(selected: &Selected, text: &str) -> Result<Self, String> {
        if let Some(name) = FIELDS.into_iter().find(|name| *name == text) {
            return Ok(Self::Of(name));
        }
        let depth = text
            .strip_prefix("branch_")
            .and_then(|depth| depth.parse::<usize>().ok());
        if let Some(depth) = depth.and_then(|depth| depth.checked_sub(1)) {
            return Ok(Self::Branch(depth));
        }
        type Members = (
            &'static str,
            fn(String) -> Field,
            fn(&RunStore) -> Vec<&str>,
        );
        let members: [Members; 2] = [
            ("params.", Self::Param, params_of),
            ("choices.", Self::Choice, choices_of),
        ];
        for (prefix, field, names) in members {
            let Some(name) = text.strip_prefix(prefix) else {
                continue;
            };
            let stores = selected.results.stores.iter();
            let known = stores
                .flat_map(|store| names(store))
                .collect::<BTreeSet<&str>>();
            if known.is_empty() || known.contains(name) {
                return Ok(field(name.into()));
            }
            let known = Vec::from_iter(known).join("`, `");
            return Err(format!(
                "no model has `{text}`. After `{prefix}`, there are: `{known}`"
            ));
        }
        match selected.named(text, Partition::Cv) {
            Ok(_) => Ok(Self::Score(text.into())),
            Err(error) if text.contains('.') => Err(error),
            Err(_) => Err(format!(
                "a model has no field `{text}`. Its fields: {}, `params.…`, `choices.…`, \
                 `branch_1`, and scores such as `cv.rmse`",
                FIELDS.join(", ")
            )),
        }
    }

    /// The value of a model in the table. Null when it has none.
    pub fn value(&self, selected: &Selected, place: Place) -> Value {
        let (store, model) = (selected.store(place), selected.model(place));
        let fits = || fits(store, place.model).iter();
        let refit = refit(store, place.model);
        let name = match self {
            Self::Of(name) => *name,
            Self::Branch(depth) => return json!(model.branch.get(*depth)),
            Self::Param(name) => {
                let found = || refit.and_then(|fit| fit.params.get(name));
                return json!(model.params.get(name).or_else(found));
            }
            Self::Choice(name) => return json!(model.choices.get(name)),
            Self::Score(text) => {
                let name = selected.score_name(place, Some(text));
                let score = name
                    .ok()
                    .and_then(|name| selected.score(place, &name).value.ok());
                return json!(score);
            }
        };
        match name {
            "id" => json!(model.id),
            "name" => json!(model.name),
            "operator" => json!(model.operator),
            "preprocessings" => json!(model.preprocessings),
            "steps" => {
                let names = model.steps.iter().map(|step| step.name.as_str());
                json!(names.collect::<Vec<_>>().join(", "))
            }
            "branch" if model.branch.is_empty() => Value::Null,
            "branch" => json!(model.branch.join("/")),
            "source" => json!(model.source),
            "group" => json!(model.group),
            "params" => listed(&model.params),
            "choices" => listed(&model.choices),
            "dataset" => json!(store.run.dataset),
            "run" => json!(store.run.id),
            "recipe_id" => json!(model.recipe_id),
            "task" => json!(store.run.task),
            "metric" => json!(selected.usual_score(place).metric.to_string()),
            "role" => json!(model.role),
            "input_of" => {
                let readers = readers_of(selected, place);
                (!readers.is_empty()).then(|| readers.join(", ")).into()
            }
            "refitted" => json!(refitted(store, place.model)),
            "selected_by" => {
                let refits = store.selection.iter().flat_map(|one| &one.refits);
                let mut own = refits.filter(|refit| refit.model == place.model);
                json!(own.next().map(|refit| &refit.selected_by))
            }
            "state" => json!(state(selected, place)),
            "error" => {
                let of_fit = fits().find_map(|fit| failure(&fit.state));
                let of_run = || {
                    let mut failures = store.failures.iter();
                    let own = failures.find(|one| one.model == Some(place.model));
                    own.map(|one| one.message.as_str())
                };
                json!(of_fit.or_else(of_run))
            }
            "seconds" => {
                let seconds = fits().filter_map(|fit| fit.seconds);
                json!(seconds.reduce(|sum, one| sum + one))
            }
            "seed" => {
                let state = &store.run.random_state;
                let own = &state["steps"][model.node.as_str()];
                let seed = if own.is_null() { &state["seed"] } else { own };
                seed.clone()
            }
            "n_features" => {
                let mut widths = fits().map(|fit| fit.n_features);
                let first = widths.next().flatten();
                let same = first.filter(|first| widths.all(|one| one == Some(*first)));
                json!(refit.and_then(|fit| fit.n_features).or(same))
            }
            "n_train" | "n_excluded" => {
                let fit = refit.filter(|fit| fit.state == FitState::Completed);
                json!(fit.map(|fit| match name {
                    "n_train" => fit.n_learned,
                    _ => fit.n_excluded,
                }))
            }
            "chosen" => {
                let chosen = store.selection.as_ref().and_then(|one| one.chosen);
                json!(chosen == Some(place.model))
            }
            "variant" => json!(model.variant),
            "node" => json!(model.node),
            _ => {
                let ranking = selected.ranking.as_ref();
                let found = ranking.and_then(|ranking| ranking.find(place));
                let Some((group, Some(line))) = found else {
                    return Value::Null;
                };
                match name {
                    "ranked_by" => json!(group.score.to_string()),
                    "rank_score" => json!(line.value),
                    "rank_count" => json!(line.count),
                    _ => json!(ranking.and_then(|ranking| ranking.rank(place))),
                }
            }
        }
    }

    /// The values that a filter accepts for a model: a model has several steps, the path of its
    /// branch and each branch of it, and an operator with a long and a short name.
    pub fn values(&self, selected: &Selected, place: Place) -> Vec<Value> {
        let model = selected.model(place);
        match self {
            Self::Of("steps") => {
                let names = |step: &Step| [names_of(&step.name), names_of(&step.operator)].concat();
                model.steps.iter().flat_map(names).collect()
            }
            Self::Of("operator") => model
                .operator
                .iter()
                .flat_map(|name| names_of(name))
                .collect(),
            Self::Of("branch") => {
                let path = (model.branch.len() > 1).then(|| model.branch.join("/"));
                path.iter()
                    .chain(&model.branch)
                    .map(|name| json!(name))
                    .collect()
            }
            Self::Of("input_of") => {
                let readers = readers_of(selected, place);
                readers.into_iter().map(Value::from).collect()
            }
            _ => vec![self.value(selected, place)],
        }
    }
}

/// The ids of the models that read this one.
pub fn readers_of<'a>(selected: &Selected<'a>, place: Place) -> Vec<&'a str> {
    let models = &selected.store(place).models;
    let readers = selected.index(place).read_by[place.model as usize].iter();
    readers.map(|at| models[*at as usize].id.as_str()).collect()
}

fn params_of(store: &RunStore) -> Vec<&str> {
    let of_models = store.models.iter().flat_map(|model| model.params.keys());
    let of_fits = store.fits.iter().flat_map(|fit| fit.params.keys());
    of_models.chain(of_fits).map(String::as_str).collect()
}

fn choices_of(store: &RunStore) -> Vec<&str> {
    let names = store.models.iter().flat_map(|model| model.choices.keys());
    names.map(String::as_str).collect()
}

/// `models.pls.pls_regression` is also `pls_regression`, and `PLSRegression` finds it.
pub fn names_of(name: &str) -> Vec<Value> {
    let short = name.rsplit(['.', ':']).next().unwrap_or(name);
    vec![json!(name), json!(short), json!(short.replace('_', ""))]
}

/// `n_components=5, scale=true`
fn listed(values: &BTreeMap<String, Value>) -> Value {
    let pairs = values
        .iter()
        .map(|(name, value)| format!("{name}={}", text_of(value)));
    (!values.is_empty())
        .then(|| pairs.collect::<Vec<_>>().join(", "))
        .into()
}

/// A value for a reader: `1` for 1.0, `[snv, detrend]` for a list and `{a=1, b=2}` for a record.
fn text_of(value: &Value) -> String {
    let joined = |parts: Vec<String>| parts.join(", ");
    match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => {
            let text = number.to_string();
            text.strip_suffix(".0").unwrap_or(&text).to_owned()
        }
        Value::Array(values) => format!("[{}]", joined(values.iter().map(text_of).collect())),
        // A mapping whose keys are numbers, as a recipe writes it.
        Value::Object(members) if members.len() == 1 && members.contains_key("dict") => {
            let pairs = members["dict"].as_array().into_iter().flatten();
            let pairs = pairs.map(|pair| format!("{}={}", text_of(&pair[0]), text_of(&pair[1])));
            format!("{{{}}}", joined(pairs.collect()))
        }
        Value::Object(members) => {
            let members = members
                .iter()
                .map(|(name, value)| format!("{name}={}", text_of(value)));
            format!("{{{}}}", joined(members.collect()))
        }
        other => other.to_string(),
    }
}

/// Whether all the trainings of a model ended. `failed` is a model that no training gave.
pub fn state(selected: &Selected, place: Place) -> &'static str {
    let fits = fits(selected.store(place), place.model).iter();
    let (ended, others): (Vec<_>, Vec<_>) = fits.partition(|fit| fit.state == FitState::Completed);
    match (ended.is_empty(), others.is_empty()) {
        (_, true) => "complete",
        (true, false) => "failed",
        (false, false) => "incomplete",
    }
}

/// A column of these cells, with the type that all of them have. Other types are written as texts.
pub fn column(cells: &[Value]) -> Column {
    let given = || cells.iter().filter(|cell| !cell.is_null());
    if given().next().is_some() {
        if given().all(Value::is_boolean) {
            return Column::Bool(cells.iter().map(Value::as_bool).collect());
        }
        if given().all(|cell| cell.is_i64() || cell.is_u64()) {
            return integers(cells.iter().map(Value::as_i64));
        }
        if given().all(Value::is_number) {
            return numbers(cells.iter().map(|cell| cell.as_f64().unwrap_or(f64::NAN)));
        }
    }
    let written = cells
        .iter()
        .map(|cell| (!cell.is_null()).then(|| text_of(cell)));
    let written = written.collect::<Vec<_>>();
    texts(written.iter().map(Option::as_deref))
}

/// Not a number is an empty cell.
pub fn numbers(cells: impl IntoIterator<Item = f64>) -> Column {
    Column::Number(cells.into_iter().collect())
}

pub fn integers(cells: impl IntoIterator<Item = Option<i64>>) -> Column {
    Column::Integer(cells.into_iter().collect())
}

pub fn texts<'a>(cells: impl IntoIterator<Item = Option<&'a str>>) -> Column {
    let mut texts = Texts::default();
    let codes = cells
        .into_iter()
        .map(|cell| cell.map_or(Labels::NONE, |cell| texts.code(cell)));
    let codes = codes.collect::<Arc<[u32]>>();
    texts.column(codes)
}

/// The different texts of a column.
#[derive(Default)]
pub struct Texts {
    values: Vec<String>,
    codes: HashMap<String, u32>,
}

impl Texts {
    pub fn code(&mut self, text: &str) -> u32 {
        if let Some(code) = self.codes.get(text) {
            return *code;
        }
        let code = self.values.len() as u32;
        self.values.push(text.into());
        self.codes.insert(text.into(), code);
        code
    }

    pub fn column(self, codes: impl Into<Arc<[u32]>>) -> Column {
        Column::Text(Labels {
            values: self.values.into(),
            codes: codes.into(),
        })
    }
}

/// A column of texts, written cell by cell.
#[derive(Default)]
pub struct TextCells {
    texts: Texts,
    codes: Vec<u32>,
}

impl TextCells {
    pub fn push(&mut self, cell: Option<&str>) {
        let code = cell.map_or(Labels::NONE, |cell| self.texts.code(cell));
        self.codes.push(code);
    }

    /// Whether a cell has a text.
    pub fn has_text(&self) -> bool {
        !self.texts.values.is_empty()
    }

    pub fn column(self) -> Column {
        self.texts.column(self.codes)
    }
}

/// A small table, written line by line.
#[derive(Default)]
pub struct Lines {
    columns: Vec<(String, Vec<Value>)>,
    numbers: BTreeSet<String>,
    rows: usize,
}

impl Lines {
    /// With these columns, also when no line has a value for them. `#` marks a number.
    pub fn new(columns: &[&str]) -> Self {
        let mut lines = Self::default();
        for column in columns {
            let name = column.trim_start_matches('#');
            if name != *column {
                lines.numbers.insert(name.into());
            }
            lines.columns.push((name.into(), Vec::new()));
        }
        lines
    }

    /// A name without a column makes a new one, after the others.
    pub fn push<N: Into<String>>(&mut self, cells: impl IntoIterator<Item = (N, Value)>) {
        for (name, value) in cells {
            let name = name.into();
            let found = self.columns.iter().position(|(own, _)| *own == name);
            let at = found.unwrap_or_else(|| {
                self.columns.push((name, Vec::new()));
                self.columns.len() - 1
            });
            let column = &mut self.columns[at].1;
            column.resize(self.rows, Value::Null);
            column.push(value);
        }
        self.rows += 1;
    }

    pub fn table(mut self, name: &str, notes: Vec<String>) -> Table {
        let rows = self.rows;
        let columns = self.columns.drain(..).map(|(name, mut cells)| {
            cells.resize(rows, Value::Null);
            let empty = self.numbers.contains(&name) && cells.iter().all(Value::is_null);
            let column = match empty {
                true => numbers(cells.iter().map(|_| f64::NAN)),
                false => column(&cells),
            };
            (name, column)
        });
        Table {
            name: name.into(),
            columns: columns.collect(),
            rows,
            notes,
        }
    }
}

/// The answer that is one table.
pub fn answer(table: Table) -> Answer {
    Answer {
        tables: vec![table],
        ..Answer::default()
    }
}

pub fn unit_name(unit: Unit) -> &'static str {
    match unit {
        Unit::Scan => "scan",
        Unit::Sample => "sample",
    }
}

/// The notes of an answer that shows scores or predictions of these partitions.
pub fn notes_on(selected: &Selected, partitions: &BTreeSet<Partition>) -> Vec<String> {
    let mut notes = selected.notes.clone();
    for store in selected.stores() {
        let store = &selected.results.stores[store];
        for (partition, text) in not_independent(store, &selected.scoring.scans(store)) {
            if partitions.contains(&partition) && !notes.contains(&text) {
                notes.push(text);
            }
        }
    }
    notes
}

/// The score of each choice, with the same metric on the other partitions, in the order of a
/// reader: the choice, the mean over the folds, the test.
pub fn usual_scores(selected: &Selected) -> Vec<ScoreName> {
    let mut names: Vec<ScoreName> = Vec::new();
    let mut add = |name: ScoreName| {
        if !names.contains(&name) {
            names.push(name);
        }
    };
    // First the score that gave the order, when the question named another one.
    for group in selected.ranking.iter().flat_map(|ranking| &ranking.groups) {
        add(group.score.clone());
    }
    for store in selected.stores() {
        let place = Place { store, model: 0 };
        let partitions = &selected.index(place).partitions;
        let chose = selected.usual_score(place);
        let on = |partition, basis| ScoreName {
            partition,
            basis,
            metric: chose.metric.clone(),
        };
        add(chose.clone());
        if chose.partition == Partition::Cv && !selected.store(place).folds.is_empty() {
            add(on(Partition::Cv, Basis::Mean));
        }
        if partitions.contains(&Partition::Test) {
            add(on(Partition::Test, Basis::Pooled));
        }
    }
    names
}

fn usual_columns(selected: &Selected) -> Vec<Field> {
    let mut columns = vec![
        Field::Of("id"),
        Field::Of("name"),
        Field::Of("preprocessings"),
    ];
    if selected.datasets(&selected.models).len() > 1 {
        columns.push(Field::Of("dataset"));
    }
    if selected.stores().len() > 1 {
        columns.push(Field::Of("run"));
    }
    let scores = usual_scores(selected).into_iter();
    columns.extend(scores.map(|name| Field::Score(name.to_string())));
    columns.push(Field::Of("refitted"));
    columns
}

/// The columns of a field: each parameter has its own.
fn columns_of(selected: &Selected, name: &str) -> Result<Vec<(String, Field)>, String> {
    let members = match name {
        "params" => params_of as fn(&RunStore) -> Vec<&str>,
        "choices" => choices_of,
        _ => return Ok(vec![(name.into(), Field::parse(selected, name)?)]),
    };
    let stores = selected.stores();
    let stores = stores.iter().map(|store| &*selected.results.stores[*store]);
    let names = stores.flat_map(members).collect::<BTreeSet<_>>();
    let field = |member: &str| match name {
        "params" => Field::Param(member.into()),
        _ => Field::Choice(member.into()),
    };
    let columns = names
        .iter()
        .map(|member| (format!("{name}.{member}"), field(member)));
    Ok(columns.collect())
}

/// One line for each model, in the order of the selection.
pub fn table(selected: &Selected, asked: &TableOf) -> Result<Answer, String> {
    let fields = match &asked.columns {
        Some(names) => {
            let fields = names.iter().map(|name| columns_of(selected, name));
            fields.collect::<Result<Vec<_>, _>>()?.concat()
        }
        None => {
            let usual = usual_columns(selected).into_iter();
            usual.map(|field| (field_name(&field), field)).collect()
        }
    };
    let page = selected.models.iter().copied().skip(asked.offset);
    let page = page
        .take(asked.limit.unwrap_or(usize::MAX))
        .collect::<Vec<_>>();
    let mut partitions = BTreeSet::new();
    let columns = fields
        .into_iter()
        .map(|(name, field)| -> Result<_, String> {
            if let Field::Score(text) = &field {
                let mut cells = Vec::with_capacity(page.len());
                for place in &page {
                    let score = selected.score_name(*place, Some(text))?;
                    partitions.insert(score.partition);
                    cells.push(selected.score(*place, &score).value.unwrap_or(f64::NAN));
                }
                return Ok((name, numbers(cells)));
            }
            let cells = page.iter().map(|place| field.value(selected, *place));
            Ok((name, column(&cells.collect::<Vec<_>>())))
        });
    let columns = columns.collect::<Result<Vec<_>, String>>()?;
    Ok(Answer {
        record: json!({
            "total": selected.models.len(),
            "ranking": selected.ranking.as_ref().map(|ranking| ranking_record(selected, ranking)),
        }),
        ..answer(Table {
            name: "models".into(),
            columns,
            rows: page.len(),
            notes: notes_on(selected, &partitions),
        })
    })
}

fn field_name(field: &Field) -> String {
    match field {
        Field::Of(name) => (*name).into(),
        Field::Branch(depth) => format!("branch_{}", depth + 1),
        Field::Param(name) => format!("params.{name}"),
        Field::Choice(name) => format!("choices.{name}"),
        Field::Score(text) => text.clone(),
    }
}

/// What gave the order: for each ranking the score, the rows in common, and for each model its
/// score on them, its own score and the predictions that both count.
pub fn ranking_record(selected: &Selected, ranking: &Ranking) -> Value {
    let id = |place: Place| selected.model(place).id.as_str();
    let groups = ranking.groups.iter().map(|group| {
        let ranked = group.ranked.iter().zip(1..).map(|(one, rank)| {
            json!({
                "id": id(one.place), "rank": rank, "value": one.value, "count": one.count,
                "own_value": value_of(&one.own), "own_count": one.own.count,
            })
        });
        let excluded = group.excluded.iter().map(|one| {
            json!({"id": id(one.place), "name": selected.model(one.place).name, "reason": one.reason})
        });
        let common = group.common.as_ref().map(|common| {
            let counts = common.targets.iter().map(|(_, names)| names.len());
            counts.collect::<Vec<_>>()
        });
        json!({
            "each": group.each.iter().cloned().collect::<serde_json::Map<_, _>>(),
            "score": group.score.to_string(), "unit": group.unit.map(unit_name),
            "descending": group.descending,
            "common_rows": common, "ranked": ranked.collect::<Vec<_>>(),
            "excluded": excluded.collect::<Vec<_>>(),
        })
    });
    groups.collect()
}

pub fn value_of(score: &Score) -> Option<f64> {
    score.value.as_ref().ok().copied()
}
