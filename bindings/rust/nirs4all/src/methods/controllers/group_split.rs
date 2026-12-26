//! A splitter that reads no groups shares out the groups: it receives one row for each.
use super::*;
use dag_ml_core::SplitFoldIndices;

/// The mean features and target of each group, or its most frequent class. The groups are in
/// the order of their first sample, which gives its name to the row.
pub(super) struct GroupRows {
    pub(super) rows: NumericView,
    members: Vec<Vec<usize>>,
}

impl GroupRows {
    pub(super) fn of(rows: &NumericView, codes: &[i64], classes: bool) -> Self {
        let mut places = BTreeMap::new();
        let mut members = Vec::<Vec<usize>>::new();
        for (row, code) in codes.iter().enumerate() {
            let place = *places.entry(*code).or_insert(members.len());
            if place == members.len() {
                members.push(Vec::new());
            }
            members[place].push(row);
        }
        let of_groups = |matrix: &NumericMatrix, one: fn(&mut [f64]) -> f64| {
            let value = |group: &Vec<usize>, column: usize| {
                let values = group.iter().map(|row| row * matrix.cols + column);
                one(&mut values.map(|at| matrix.values[at]).collect::<Vec<_>>())
            };
            let values = members
                .iter()
                .flat_map(|group| (0..matrix.cols).map(move |column| value(group, column)));
            NumericMatrix {
                rows: members.len(),
                cols: matrix.cols,
                values: values.collect(),
            }
        };
        let first = members
            .iter()
            .map(|group| rows.sample_ids[group[0]].clone());
        let target = if classes { most_frequent } else { mean };
        let rows = NumericView {
            y_validity_masks: None,
            sample_ids: first.collect(),
            x: of_groups(&rows.x, mean),
            y: rows.y.as_ref().map(|y| of_groups(y, target)),
            target_names: rows.target_names.clone(),
        };
        Self { rows, members }
    }

    /// The rows of the groups of each fold.
    pub(super) fn folds(&self, folds: Vec<SplitFoldIndices>) -> Result<Vec<SplitFoldIndices>> {
        let rows = |groups: Vec<usize>| -> Result<Vec<usize>> {
            let mut rows = Vec::new();
            for group in groups {
                rows.extend(self.members.get(group).ok_or_else(|| {
                    DagMlError::CampaignValidation(format!(
                        "the splitter returned the row {group} of {} groups",
                        self.members.len()
                    ))
                })?);
            }
            Ok(rows)
        };
        let fold = |fold: SplitFoldIndices| {
            Ok(SplitFoldIndices {
                train: rows(fold.train)?,
                validation: rows(fold.validation)?,
            })
        };
        folds.into_iter().map(fold).collect()
    }
}

fn mean(values: &mut [f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The smallest of the most frequent values.
fn most_frequent(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let runs = values.chunk_by(|a, b| a == b);
    let longest = runs.rev().max_by_key(|run| run.len());
    longest.map_or(f64::NAN, |run| run[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_group_is_the_mean_of_its_rows_and_its_most_frequent_class() {
        let matrix = |cols: usize, values: &[f64]| NumericMatrix {
            rows: values.len() / cols,
            cols,
            values: values.to_vec(),
        };
        let ids = (0..6).map(|row| SampleId::new(format!("s{row}")).unwrap());
        // Groups of three, two and one rows, which are not in a sequence.
        let codes = [7, 3, 7, 5, 3, 7];
        let rows = NumericView {
            y_validity_masks: None,
            sample_ids: ids.collect(),
            x: matrix(2, &[1., 10., 2., 20., 3., 30., 4., 40., 6., 60., 8., 80.]),
            y: Some(matrix(1, &[0., 1., 2., 4., 0., 2.])),
            target_names: vec!["y".into()],
        };
        let groups = GroupRows::of(&rows, &codes, false);
        let names = groups.rows.sample_ids.iter().map(ToString::to_string);
        assert_eq!(names.collect::<Vec<_>>(), ["s0", "s1", "s3"]);
        assert_eq!(groups.rows.x.values, [4., 40., 4., 40., 4., 40.]);
        let target = |groups: &GroupRows| groups.rows.y.as_ref().unwrap().values.clone();
        assert_eq!(target(&groups), [4. / 3., 0.5, 4.]);
        // Two classes with one row each: the smallest.
        assert_eq!(target(&GroupRows::of(&rows, &codes, true)), [2., 0., 4.]);
        let fold = |train, validation| SplitFoldIndices { train, validation };
        let folds = groups.folds(vec![fold(vec![0, 2], vec![1])]).unwrap();
        assert_eq!(folds[0].train, [0, 2, 5, 3]);
        assert_eq!(folds[0].validation, [1, 4]);
        assert!(groups.folds(vec![fold(vec![0], vec![3])]).is_err());
    }
}
