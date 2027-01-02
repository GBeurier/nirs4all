//! One order of the recipes over several datasets, runs or partitions, from their rank in each.
use std::collections::BTreeMap;

use dag_ml_results::store::Partition;
use dag_ml_results::table::{Answer, Table};
use serde_json::{json, Value};

use super::ranking::{rank, Group, Order};
use super::select::Selected;
use super::table::{integers, numbers, texts};
use super::ScoreName;

/// How several ranks make one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Method {
    /// The sum over the ranks of the number of recipes that stand below.
    Borda,
    /// The recipes that this one beats in most ranks, minus those that beat it.
    Copeland,
    /// The geometric mean of the ranks. A small one is the best.
    GeometricMean,
}

impl Method {
    pub(super) fn read(name: &str) -> Result<Self, String> {
        match name {
            "borda" => Ok(Self::Borda),
            "copeland" => Ok(Self::Copeland),
            "geometric_mean" => Ok(Self::GeometricMean),
            _ => Err(format!(
                "unknown method `{name}`: use borda, copeland or geometric_mean"
            )),
        }
    }

    /// The points of each item. `ranks` holds the ranks of all the items, one list for each block.
    pub(super) fn points(self, ranks: &[Vec<f64>]) -> Vec<f64> {
        let count = ranks.first().map_or(0, Vec::len);
        let of = |item: usize| ranks.iter().map(move |block| block[item]);
        let points = (0..count).map(|item| match self {
            Self::Borda => of(item).map(|rank| count as f64 - rank).sum(),
            Self::GeometricMean => {
                // In one order, so that the same ranks in other blocks give the same bits.
                let mut logs = Vec::from_iter(of(item).map(f64::ln));
                logs.sort_by(f64::total_cmp);
                (logs.iter().sum::<f64>() / ranks.len() as f64).exp()
            }
            Self::Copeland => {
                let duels = (0..count).map(|other| {
                    let sides = of(item).zip(of(other));
                    // Above in more blocks than below.
                    let sides = sides.map(|(own, other)| f64::from(other.total_cmp(&own) as i8));
                    let won = sides.sum::<f64>();
                    f64::from(won.total_cmp(&0.0) as i8)
                });
                duels.sum()
            }
        });
        points.collect()
    }

    /// The place of each item after all the blocks.
    pub(super) fn places(self, ranks: &[Vec<f64>]) -> Vec<f64> {
        let points = Vec::from_iter(self.points(ranks).into_iter().map(Some));
        self::ranks(&points, self != Self::GeometricMean)
    }
}

/// The rank of each score, 1 for the best one. Equal scores share the mean of their ranks. A
/// missing score has the worst rank.
pub(super) fn ranks(scores: &[Option<f64>], larger_is_better: bool) -> Vec<f64> {
    let mut order = Vec::from_iter((0..scores.len()).filter(|at| scores[*at].is_some()));
    let value = |at: &usize| scores[*at].unwrap_or(f64::NAN);
    order.sort_by(|left, right| {
        let order = value(left).total_cmp(&value(right));
        if larger_is_better {
            order.reverse()
        } else {
            order
        }
    });
    let mut ranks = vec![scores.len() as f64; scores.len()];
    let mut above = 0;
    for tied in order.chunk_by(|left, right| value(left) == value(right)) {
        let rank = above as f64 + (tied.len() + 1) as f64 / 2.0;
        tied.iter().for_each(|at| ranks[*at] = rank);
        above += tied.len();
    }
    ranks
}

/// One dataset, run or partition, with its ranking.
pub(super) struct Block {
    pub name: String,
    pub groups: Vec<Group>,
    pub notes: Vec<String>,
}

pub fn consensus(
    selected: &Selected,
    by: Option<&str>,
    over: Option<&str>,
    method: Option<&str>,
) -> Result<Answer, String> {
    let (over, method) = (over.unwrap_or("dataset"), method.unwrap_or("borda"));
    let way = Method::read(method)?;
    let blocks = match over {
        "dataset" | "run" => by_field(selected, by, over)?,
        "partition" => by_partition(selected, by)?,
        _ => {
            return Err(format!(
                "unknown `over`: `{over}`. Use dataset, run or partition"
            ))
        }
    };

    // The recipes in the order of the runs, with the name of their first model.
    let mut recipes: Vec<(&str, &str)> = Vec::new();
    let mut place_of = BTreeMap::new();
    let ranked = blocks.iter().flat_map(|block| &block.groups);
    let ranked = ranked.flat_map(|group| &group.ranked);
    let mut ranked = Vec::from_iter(ranked.map(|one| one.place));
    ranked.sort_unstable();
    for place in ranked {
        let model = selected.model(place);
        place_of.entry(model.recipe_id.as_str()).or_insert_with(|| {
            recipes.push((&model.recipe_id, &model.name));
            recipes.len() - 1
        });
    }
    if recipes.is_empty() {
        return Err("no model of this selection has the score that ranks".into());
    }

    let mut notes = Vec::new();
    let mut seen = vec![0_i64; recipes.len()];
    let mut joined = false;
    let mut ranks_of = Vec::new();
    for block in &blocks {
        for note in &block.notes {
            if !notes.contains(note) {
                notes.push(note.clone());
            }
        }
        for group in &block.groups {
            // Several runs of a recipe on a dataset count as one, by their mean.
            let mut sums = vec![(0.0, 0); recipes.len()];
            for one in &group.ranked {
                let sum = &mut sums[place_of[selected.model(one.place).recipe_id.as_str()]];
                *sum = (sum.0 + one.value, sum.1 + 1);
            }
            joined |= sums.iter().any(|(_, count)| *count > 1);
            let scores = sums.into_iter().map(|(sum, count)| {
                let count = f64::from(count);
                (count > 0.0).then_some(sum / count)
            });
            let scores = Vec::from_iter(scores);
            for (seen, score) in seen.iter_mut().zip(&scores) {
                *seen += i64::from(score.is_some());
            }
            // A dataset can have a ranking for its folds and another one for its held-out rows.
            let name = match block.groups.len() {
                1 => block.name.clone(),
                _ => format!("{}.{}", block.name, group.score),
            };
            ranks_of.push((name, ranks(&scores, group.descending)));
        }
    }
    if joined {
        notes.push(format!(
            "a recipe with several models in one {over} counts once, by the mean of their scores"
        ));
    }
    let blocks = ranks_of.len();
    let missing = seen.iter().filter(|seen| **seen < blocks as i64).count();
    if missing > 0 {
        notes.push(format!(
            "{missing} recipes have no score in some of the {blocks} rankings and take the worst rank there: `n` counts their scores"
        ));
    }
    if blocks == 1 {
        notes.push(format!(
            "there is one {over} only: this is its own ranking, and no consensus"
        ));
    }
    let (names, ranks): (Vec<_>, Vec<_>) = ranks_of.into_iter().unzip();
    let (points, places) = (way.points(&ranks), way.places(&ranks));
    let mut order = Vec::from_iter(0..recipes.len());
    order.sort_by(|left, right| places[*left].total_cmp(&places[*right]));
    let pick = |values: &[f64]| numbers(order.iter().map(|at| values[*at]));
    let mut columns = vec![
        (
            "name".into(),
            texts(order.iter().map(|at| Some(recipes[*at].1))),
        ),
        (
            "recipe_id".into(),
            texts(order.iter().map(|at| Some(recipes[*at].0))),
        ),
        ("rank".into(), pick(&places)),
        ("points".into(), pick(&points)),
        ("n".into(), integers(order.iter().map(|at| Some(seen[*at])))),
    ];
    let each = names.iter().zip(&ranks);
    columns.extend(each.map(|(name, ranks)| (format!("rank.{name}"), pick(ranks))));
    let table = Table {
        name: "consensus".into(),
        columns,
        rows: recipes.len(),
        notes: [selected.notes.clone(), notes].concat(),
    };
    Ok(Answer {
        record: json!({"over": over, "method": method, "rankings": names}),
        tables: vec![table],
        ..Answer::default()
    })
}

/// A block for each dataset or run.
pub(super) fn by_field(
    selected: &Selected,
    by: Option<&str>,
    over: &str,
) -> Result<Vec<Block>, String> {
    let order = Order {
        by: by.map(str::to_owned),
        descending: None,
        each: vec![over.into()],
    };
    let ranking = rank(selected, &order)?;
    let mut blocks: Vec<Block> = Vec::new();
    for group in ranking
        .groups
        .into_iter()
        .filter(|group| !group.ranked.is_empty())
    {
        let value = group.each.iter().find(|(field, _)| field == over);
        let name = match value {
            Some((_, Value::String(name))) => name.clone(),
            Some((_, other)) => other.to_string(),
            None => over.into(),
        };
        match blocks.iter_mut().find(|block| block.name == name) {
            Some(block) => block.groups.push(group),
            None => blocks.push(Block {
                name,
                groups: vec![group],
                notes: ranking.notes.clone(),
            }),
        }
    }
    Ok(blocks)
}

/// A block for each partition that has the metric, on one dataset.
fn by_partition(selected: &Selected, by: Option<&str>) -> Result<Vec<Block>, String> {
    let first = selected.models.first().ok_or("no model to rank")?;
    let named = selected.score_name(*first, by)?;
    let mut blocks = Vec::new();
    for partition in [Partition::Cv, Partition::Validation, Partition::Test] {
        let score = ScoreName {
            partition,
            ..named.clone()
        };
        let has = |place| selected.own_score(place, &score).value.is_ok();
        if !selected.models.iter().any(|place| has(*place)) {
            continue;
        }
        let order = Order {
            by: Some(score.to_string()),
            ..Order::default()
        };
        let ranking = rank(selected, &order)?;
        if ranking.groups.len() > 1 {
            return Err(
                "the partitions of one dataset make a consensus, and this selection has several: keep one with filter(dataset=...), or use over=\"dataset\"".into(),
            );
        }
        blocks.push(Block {
            name: score.to_string(),
            groups: ranking.groups,
            notes: ranking.notes,
        });
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three recipes on three datasets.
    const RANKS: [[f64; 3]; 3] = [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [3.0, 1.0, 2.0]];

    fn blocks() -> Vec<Vec<f64>> {
        RANKS.iter().map(|block| block.to_vec()).collect()
    }

    #[test]
    fn ties_share_their_rank_and_a_missing_score_is_the_worst() {
        let scores = [Some(0.5), Some(0.2), None, Some(0.5), Some(0.9)];
        assert_eq!(ranks(&scores, false), [2.5, 1.0, 5.0, 2.5, 4.0]);
        assert_eq!(ranks(&scores, true), [2.5, 4.0, 5.0, 2.5, 1.0]);
    }

    #[test]
    fn the_three_methods_by_hand() {
        // Borda: 2 + 2 + 0, 1 + 1 + 2, 0 + 0 + 1.
        assert_eq!(Method::Borda.points(&blocks()), [4.0, 4.0, 1.0]);
        assert_eq!(Method::Borda.places(&blocks()), [1.5, 1.5, 3.0]);
        // The first recipe is above each other one in two datasets of three.
        assert_eq!(Method::Copeland.points(&blocks()), [2.0, 0.0, -2.0]);
        assert_eq!(Method::Copeland.places(&blocks()), [1.0, 2.0, 3.0]);
        // The cubic roots of 3, 4 and 18.
        let points = Method::GeometricMean.points(&blocks());
        for (point, product) in points.iter().zip([3.0_f64, 4.0, 18.0]) {
            assert!((point - product.cbrt()).abs() < 1e-12);
        }
        assert_eq!(Method::GeometricMean.places(&blocks()), [1.0, 2.0, 3.0]);
        // One above and one below is no win.
        let even = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        assert_eq!(Method::Copeland.points(&even), [0.0, 0.0]);
    }

    #[test]
    fn the_recipes_over_datasets() {
        use crate::ask::compare::tests::{number, results, store};
        let results = results(vec![
            store("corn", &[0.0; 2], &[("A", &[1.0; 2]), ("B", &[2.0; 2])]),
            store(
                "milk",
                &[0.0; 2],
                &[("A", &[10.0; 2]), ("B", &[20.0; 2]), ("C", &[5.0; 2])],
            ),
        ]);
        let selected = Selected::of(&results, &[]).unwrap();
        let answer = consensus(&selected, None, None, None).unwrap();
        let table = &answer.tables[0];
        // The ranks are 1 and 2 for A, 2 and 3 for B, and for C the worst one and 1.
        let points = [0, 1, 2].map(|row| number(table, "points", row));
        assert_eq!(points, [3.0, 2.0, 1.0]);
        assert_eq!(number(table, "n", 1), 1.0);
        assert!(table.notes.iter().any(|note| note.contains("worst rank")));
        // A consensus of test scores is an order by them.
        assert!(table
            .notes
            .iter()
            .any(|note| note.contains("independent estimate")));
        assert!(consensus(&selected, None, Some("fold"), None).is_err());
    }
}
