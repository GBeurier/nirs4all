use dag_ml_core::{DataRequestPartition, NodeId};
use nirs4all_io_core::dataset::{
    sample_names, Axis, Column, ListedFold, NamesFrom, Representation, Rows, Target, Values,
};
use serde_json::json;

use super::*;

const SIX: [&str; 6] = ["a", "b", "c", "d", "t", "u"];
const PARTS: [&str; 6] = ["train", "train", "train", "train", "test", "test"];

fn codes(cells: &[&str]) -> Codes {
    Codes::of(cells.iter().map(|cell| (!cell.is_empty()).then_some(*cell)))
}

/// A source of `width` columns, whose cells are `first`, `first + 1` and so on.
fn table(name: &str, rows: usize, width: usize, first: f64) -> Source {
    let cells = (0..rows * width).map(|cell| first + cell as f64).collect();
    let values = Values::Numbers(Matrix::new(cells, rows).unwrap().into());
    let axes = [Axis::new("feature", width)];
    Source::new(name, Representation::NumericTable, values, axes)
}

fn target(name: &str, cells: Column) -> Target {
    Target {
        columns: vec![cells],
        names: vec![name.into()],
        names_from: NamesFrom::User,
    }
}

/// Four training rows and two test rows, with two features and a measured target.
fn six() -> Dataset {
    let rows = Rows::new(sample_names(SIX).unwrap(), codes(&PARTS));
    let mut data = Dataset::new("six", rows, vec![table("nir", 6, 2, 0.0)]);
    let cells = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    data.target = Some(target("y", Column::of_numbers(cells)));
    data
}

fn read(places: &[usize], presence: bool) -> ReadSources {
    let name = match places {
        [0] => "nir",
        _ => "joined",
    };
    ReadSources {
        name: name.into(),
        places: places.to_vec(),
        presence,
    }
}

fn run_of(data: Dataset) -> RunProvider {
    let data = data.check().unwrap();
    RunProvider::new(&data, &read(&[0], false), Some(false), None).unwrap()
}

fn ids(names: &[&str]) -> Vec<SampleId> {
    let names = names.iter().map(|name| SampleId::new(*name).unwrap());
    names.collect()
}

fn reasons(rows: &[(&str, &str)]) -> BTreeMap<String, String> {
    let rows = rows.iter();
    rows.map(|(row, why)| (row.to_string(), why.to_string()))
        .collect()
}

fn binding(run: &RunProvider, node: &str) -> DataBinding {
    let envelope = run.external_envelope();
    DataBinding {
        node_id: NodeId::new(node).unwrap(),
        input_name: "x".into(),
        request_id: "r".into(),
        schema_fingerprint: envelope.schema_fingerprint.clone(),
        plan_fingerprint: envelope.plan_fingerprint.clone(),
        relation_fingerprint: envelope.relation_fingerprint.clone(),
        output_representation: "tabular_numeric".into(),
        feature_set_id: Some(run.source_id().into()),
        source_ids: vec![run.source_id().into()],
        require_relations: true,
        view_policy: Default::default(),
        metadata: BTreeMap::new(),
    }
}

fn request(run: &RunProvider, phase: Phase, fit: &[&str], other: &[&str]) -> NumericViewRequest {
    let view = |names: &[&str]| DataProviderViewSpec {
        sample_ids: Some(ids(names)),
        partition: DataRequestPartition::FullTrain,
        fold_id: None,
        source_ids: None,
        columns: None,
        include_augmented: false,
        include_excluded: false,
        branch_view: None,
        extra: BTreeMap::new(),
    };
    let binding = binding(run, "model:one");
    NumericViewRequest {
        node_id: binding.node_id.clone(),
        phase,
        variant_id: None,
        fold_id: None,
        identity: run.training_data_identity(&binding).unwrap(),
        binding,
        feature_only: false,
        fit_view: view(fit),
        prediction_view: (!other.is_empty()).then(|| view(other)),
    }
}

fn names(relations: &SampleRelationSet) -> Vec<&str> {
    let rows = relations.records.iter();
    rows.map(|row| row.sample_id.as_str()).collect()
}

#[test]
fn the_steps_that_read_the_same_rows_share_their_numbers() {
    let run = run_of(six());
    let asked = request(&run, Phase::FitCv, &["c", "a"], &["d", "b"]);
    let first = run.numeric_view(&asked).unwrap();
    first.validate_for(&asked).unwrap();
    assert_eq!(first.fit.x.values[..], [4.0, 5.0, 0.0, 1.0]);
    assert_eq!(first.fit.y.as_ref().unwrap().values[..], [3.0, 1.0]);
    assert_eq!(first.fit.y_validity_masks, None);

    let same = |one: &NumericView, other: &NumericView| {
        let y = |view: &NumericView| view.y.as_ref().unwrap().values.as_ptr();
        one.x.values.as_ptr() == other.x.values.as_ptr() && y(one) == y(other)
    };
    let second = run.numeric_view(&asked).unwrap();
    assert!(same(&first.fit, &second.fit));
    // The side of one fold is another side of the next one.
    let turned = request(&run, Phase::FitCv, &["d", "b"], &["c", "a"]);
    let turned = run.numeric_view(&turned).unwrap();
    assert!(same(first.prediction.as_ref().unwrap(), &turned.fit));
    assert!(same(
        &run.numeric_prediction_view(&asked).unwrap(),
        &turned.fit
    ));
    assert_eq!(run.gathered.lock().unwrap().len(), 2);
}

#[test]
fn the_rows_read_the_longest_ago_leave_before_new_ones_come() {
    let run = run_of(six());
    let set = |rows: &[u32]| {
        run.view(rows.to_vec()).unwrap();
    };
    set(&[2, 0]);
    set(&[3, 1]);
    set(&[2, 0]);
    let kept = || {
        let kept = run.gathered.lock().unwrap();
        kept.iter().map(|set| set.rows.clone()).collect::<Vec<_>>()
    };
    assert_eq!(kept(), [[3, 1], [2, 0]]);

    // Each set has 6 numbers: 4 features and 2 targets.
    let left = |numbers: usize, room: usize| {
        let gather = |rows: &[u32]| Gathered {
            rows: rows.to_vec(),
            view: run.gather(rows).unwrap(),
        };
        let mut sets = vec![gather(&[3, 1]), gather(&[2, 0])];
        make_room(&mut sets, numbers, room);
        sets.len()
    };
    assert_eq!(left(6, 18), 2);
    assert_eq!(left(6, 17), 1);
    assert_eq!(left(6, 11), 0);

    for row in 0..KEPT_SETS as u32 {
        set(&[row % 6, (row / 6) % 6, row / 36]);
    }
    assert_eq!(kept().len(), KEPT_SETS);
    assert!(!kept().contains(&vec![3, 1]));
}

#[test]
fn a_model_learns_from_training_rows_only() {
    let run = run_of(six()).with_test_rows(&BTreeMap::new()).unwrap();
    let refused = |fit: &[&str]| {
        let asked = request(&run, Phase::Refit, fit, &[]);
        run.numeric_view(&asked).unwrap_err().to_string()
    };
    let what = "split scope differs from training relations";
    assert!(refused(&["a", "t"]).contains(what));
    assert!(refused(&[]).contains(what));
    assert!(refused(&["a", "z"]).contains("`z` is not a row of the dataset"));
    let targets = |rows: &[&str]| {
        let binding = binding(&run, "model:one");
        RuntimeDataProvider::training_targets(&run, &binding, &ids(rows))
    };
    assert!(targets(&["t"]).unwrap_err().to_string().contains(what));
    assert_eq!(targets(&["d", "a"]).unwrap().unwrap().values, [4.0, 1.0]);

    // The test rows are only predicted.
    let asked = request(&run, Phase::Refit, &["a", "b"], &["u", "t"]);
    let rows = run.numeric_view(&asked).unwrap().prediction.unwrap();
    assert_eq!(rows.x.values[..], [10.0, 11.0, 8.0, 9.0]);
    assert_eq!(rows.y.unwrap().values[..], [6.0, 5.0]);
}

#[test]
fn a_target_without_a_value_has_a_mask() {
    let mut data = six();
    let cells = vec![1.0, f64::NAN, 3.0, 4.0, 5.0, f64::NAN];
    data.target = Some(target("y", Column::of_numbers(cells)));
    let run = run_of(data).with_test_rows(&BTreeMap::new()).unwrap();
    let asked = request(&run, Phase::FitCv, &["b", "a"], &["c", "d"]);
    let rows = run.numeric_view(&asked).unwrap();
    rows.validate_for(&asked).unwrap();
    assert_eq!(rows.fit.y.unwrap().values[..], [0.0, 1.0]);
    let masks = rows.fit.y_validity_masks.unwrap();
    assert_eq!(masks, [[false], [true]]);
    assert_eq!(rows.prediction.unwrap().y_validity_masks, None);

    let binding = binding(&run, "model:one");
    let targets = RuntimeDataProvider::training_targets(&run, &binding, &ids(&["b", "a"]));
    let targets = targets.unwrap().unwrap();
    assert_eq!(
        (targets.values, targets.names),
        (vec![0.0, 1.0], vec!["y".to_string()])
    );
    assert_eq!(targets.mask, Some(vec![false, true]));
    assert_eq!(targets.sample_ids, ids(&["b", "a"]));
    let known = run.training_targets(&["y".into()]).unwrap();
    assert_eq!(known[&ids(&["b"])[0]], [None]);
    assert_eq!(known[&ids(&["c"])[0]], [Some(3.0)]);
    assert_eq!(
        run.unused_input_warnings(),
        ["1 of 2 test rows have a target without a value: they are predicted and left out of the test score of this target"]
    );
}

#[test]
fn a_dataset_without_targets_has_no_identity_of_training_data() {
    let mut data = six();
    data.target = None;
    let checked = data.clone().check().unwrap();
    let refused = RunProvider::new(&checked, &read(&[0], false), Some(false), None);
    assert_eq!(refused.err().unwrap(), NO_TARGET);
    let run = RunProvider::new(&checked, &read(&[0], false), None, None).unwrap();
    let binding = binding(&run, "model:one");
    assert_eq!(run.training_data_identity(&binding).unwrap(), None);
    let asked = request(&run, Phase::Plan, &["a"], &[]);
    assert_eq!(run.numeric_view(&asked).unwrap().fit.y, None);
    let targets = RuntimeDataProvider::training_targets(&run, &binding, &ids(&["a"]));
    assert!(targets.unwrap().is_none());
}

#[test]
fn a_binding_has_its_identity_made_once() {
    let run = run_of(six());
    let one = run.training_data_identity(&binding(&run, "model:one"));
    let one = one.unwrap().unwrap();
    let again = run.training_data_identity(&binding(&run, "model:one"));
    assert_eq!(again.unwrap().unwrap(), one);
    let other = run.training_data_identity(&binding(&run, "model:two"));
    assert_ne!(other.unwrap().unwrap(), one);
    assert_eq!(run.identities.lock().unwrap().len(), 2);

    // Other training rows are other data.
    let run = run.without_rows(&reasons(&[("b", "are lost")])).unwrap();
    assert!(run.identities.lock().unwrap().is_empty());
    let left = run.training_data_identity(&binding(&run, "model:one"));
    let left = left.unwrap().unwrap();
    assert_ne!(left.relation_fingerprint, one.relation_fingerprint);
    assert_eq!(left.data_content_fingerprint, one.data_content_fingerprint);
}

#[test]
fn a_copy_trains_with_its_row_and_is_in_no_relation() {
    let mut data = six();
    data.rows.copies = Some(vec![NONE, 0, NONE, NONE, NONE, NONE].into());
    data.rows.origins = Some(codes(&["a", "a", "c", "d", "t", "u"]));
    let cells = vec![1.0, 1.0, 3.0, 4.0, 5.0, 6.0];
    data.target = Some(target("y", Column::of_numbers(cells)));
    data.rows.folds = Some(codes(&["g", "g", "f", "f", "", ""]));
    let run = run_of(data.clone()).without_rows(&BTreeMap::new()).unwrap();
    assert_eq!(names(run.relations()), ["a", "c", "d"]);
    let copies = &run.operands.copies;
    assert_eq!(copies[&ids(&["b"])[0]].as_str(), "a");
    let asked = request(&run, Phase::FitCv, &["a", "b"], &["c", "d"]);
    let rows = run.numeric_view(&asked).unwrap();
    assert_eq!(rows.fit.x.values[..], [0.0, 1.0, 2.0, 3.0]);

    let (folds, named) = run.listed_folds();
    let named = named.iter().map(|name| name.as_str()).collect::<Vec<_>>();
    assert_eq!(named, ["fold:declared:0", "fold:declared:1"]);
    assert_eq!(
        (&folds[0].train, &folds[0].validation),
        (&vec![0], &vec![1, 2])
    );
    assert_eq!(
        (&folds[1].train, &folds[1].validation),
        (&vec![1, 2], &vec![0])
    );

    let run = run_of(data).without_rows(&reasons(&[("a", "are lost")]));
    let run = run.unwrap();
    let asked = request(&run, Phase::FitCv, &["b", "c"], &["d"]);
    assert!(run.numeric_view(&asked).is_err());
}

#[test]
fn rows_left_out_leave_the_folds_of_the_dataset() {
    let mut data = six();
    data.rows.folds = Some(codes(&["2", "1", "2", "1", "", ""]));
    let run = run_of(data.clone());
    let (folds, named) = run.without_rows(&BTreeMap::new()).unwrap().listed_folds();
    assert!(named.is_empty());
    assert_eq!(
        (&folds[0].train, &folds[0].validation),
        (&vec![0, 2], &vec![1, 3])
    );

    let given = vec![FoldAssignment {
        fold_id: FoldId::new("one").unwrap(),
        train_sample_ids: ids(&["a"]),
        validation_sample_ids: ids(&["b"]),
        metadata: BTreeMap::new(),
    }];
    assert_eq!(
        run_of(data.clone()).with_folds(Some(given)).err().unwrap(),
        "the folds are given twice: in `folds` and in the dataset"
    );

    let out = reasons(&[("a", "have no spectrum"), ("t", "are test rows")]);
    let run = run_of(data.clone()).without_rows(&out).unwrap();
    assert_eq!(names(run.relations()), ["b", "c", "d"]);
    let (folds, named) = run.listed_folds();
    assert_eq!(named.len(), 2);
    assert_eq!(
        (&folds[0].train, &folds[0].validation),
        (&vec![1], &vec![0, 2])
    );
    let told = run.unused_input_warnings();
    assert!(told
        .contains(&"1 of 4 training rows take no part in the run: 1 have no spectrum".to_string()));

    let all = reasons(&[("a", "x"), ("b", "x"), ("c", "x"), ("d", "w")]);
    assert_eq!(
        run_of(data).without_rows(&all).err().unwrap(),
        "no training row can take part in the run: 1 w, 3 x"
    );
}

#[test]
fn listed_folds_choose_the_training_rows() {
    let mut data = six();
    data.listed_folds = vec![
        ListedFold {
            id: "one".into(),
            train: vec![0, 1].into(),
            validation: vec![3].into(),
            repetition: 0,
        },
        ListedFold {
            id: "two".into(),
            train: vec![3].into(),
            validation: vec![0, 1].into(),
            repetition: 0,
        },
    ];
    let data = data.check().unwrap();
    let folds = listed_folds(&data).unwrap().unwrap();
    let new = || RunProvider::new(&data, &read(&[0], false), Some(false), None).unwrap();
    let run = new().with_folds(Some(folds.clone())).unwrap();
    assert_eq!(names(run.relations()), ["a", "b", "d"]);
    let (places, named) = run.listed_folds();
    assert_eq!(named[1].as_str(), "two");
    assert_eq!(
        (&places[0].train, &places[0].validation),
        (&vec![0, 1], &vec![2])
    );
    let told = run.unused_input_warnings();
    assert_eq!(
        told[0],
        "1 of 4 training rows are in no fold, so the final model does not learn from them either"
    );

    let without = new().without_rows(&reasons(&[("b", "are lost")])).unwrap();
    let without = without.with_folds(Some(folds.clone())).unwrap();
    assert_eq!(without.listed_folds().0[1].validation, [0]);

    let mut wrong = folds;
    wrong[0].train_sample_ids = ids(&["t", "a"]);
    assert_eq!(
        new().with_folds(Some(wrong)).err().unwrap(),
        "a fold names `t`, which is not a training row of the dataset"
    );
    assert_eq!(
        new().with_folds(Some(Vec::new())).err().unwrap(),
        "`folds` lists no folds"
    );
    assert!(listed_folds(&six().check().unwrap()).unwrap().is_none());
}

#[test]
fn a_fit_without_folds_learns_from_the_rows_of_the_final_model() {
    let run = run_of(six()).with_learned_rows(Ok(Some(ids(&["d", "b"]))));
    let run = run.unwrap();
    assert_eq!(names(run.relations()), ["b", "d"]);
    let binding = binding(&run, "model:one");
    let refit = run.refit_sample_ids(&binding).unwrap().unwrap();
    assert_eq!(refit, ids(&["b", "d"]));
    let told = run.unused_input_warnings();
    assert!(told.contains(
        &"the model learns from 2 of 4 training rows, as the final model of a run with these folds"
            .to_string()
    ));
}

#[test]
fn test_rows_are_told_when_they_have_no_prediction() {
    let why = reasons(&[("t", "the filter cannot read it")]);
    let run = run_of(six()).with_test_rows(&why).unwrap();
    let relations = run.run_relations();
    assert_eq!(names(relations[1]), ["u"]);
    assert_eq!(
        run.unused_input_warnings(),
        ["1 of 2 test rows have no prediction and are left out of the test scores: t (the filter cannot read it)"]
    );
    let cohort = run.cv_test_cohort(&binding(&run, "model:one")).unwrap();
    assert_eq!(cohort, run.external_envelope().predict_cohort);
}

#[test]
fn classes_have_the_names_of_the_training_first() {
    let mut data = six();
    let cells = ["red", "blue", "red", "blue", "green", "red"];
    data.target = Some(target("color", Column::Text(codes(&cells))));
    data.task = Some(Task::Classification);
    let data = data.check().unwrap();
    let new = |classes| RunProvider::new(&data, &read(&[0], false), Some(classes), None);
    assert_eq!(
        new(false).err().unwrap(),
        "the role of the model and the task_type `classification` of the dataset disagree"
    );
    let run = new(true).unwrap();
    let run = run.with_test_rows(&BTreeMap::new()).unwrap();
    assert_eq!(run.class_numbers("color"), [0.0, 1.0]);
    let trained = &run.class_labels()[0];
    assert_eq!(trained.len(), 2);
    assert_eq!(run.categories("color").unwrap()[2], "green");
    assert_eq!(run.categories("other"), None);
    let classes = run.classes("color").unwrap();
    assert_eq!(classes[&ids(&["a"])[0]], "red");
    assert_eq!(classes[&ids(&["b"])[0]], "blue");
    assert_eq!(
        run.classes("y").unwrap_err(),
        "the dataset has no target `y`"
    );
    assert_eq!(
        run.unused_input_warnings(),
        ["1 test row has the class `green` of `color`, which no training row has: no model can predict it, so each prediction there is wrong"]
    );
}

#[test]
fn the_relations_have_the_metadata_as_texts() {
    let mut data = six();
    let years = vec![2020.0, 2021.5, f64::NAN, 2020.0, 2020.0, 2020.0];
    let years = Column::of_numbers(years);
    data.metadata.insert("year".into(), years);
    let run = run_of(data);
    let cells = |name: &str| {
        let rows = run.relations().records.iter();
        rows.map(|row| row.metadata[name].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        cells("year"),
        [json!("2020"), json!("2021.5"), json!(null), json!("2020")]
    );
    // The labels of IO stay beside them.
    assert_eq!(cells("origin_id")[0], json!("a"));

    // Without metadata, nothing is copied.
    let data = six().check().unwrap();
    let run = RunProvider::new(&data, &read(&[0], false), Some(false), None).unwrap();
    assert!(run.dataset_rows.same(data.relations()));
}

#[test]
fn a_source_says_which_rows_it_has() {
    let mut data = six();
    let mut mir = table("mir", 4, 1, 100.0);
    mir.places = io::Places::At(vec![0, NONE, 1, 2, NONE, 3].into());
    data.sources.push(mir);
    let data = data.check().unwrap();
    let read = read(&[0, 1], true);
    let columns = |name: &str, columns: usize| SourceColumns {
        name: name.into(),
        columns,
        axis: None,
        presence: true,
        form: None,
        view_of: None,
    };
    let run = RunProvider::new(&data, &read, Some(false), None).unwrap();
    let run = run.with_sources(
        &[columns("nir", 3), columns("mir", 2)],
        &[vec![], vec![1, 4]],
    );
    let run = run.with_test_rows(&BTreeMap::new()).unwrap();
    assert_eq!(
        run.operands.feature_ids,
        ["nir:x0", "nir:x1", "nir:presence", "mir:x0", "mir:presence"]
    );
    let asked = request(&run, Phase::Refit, &["b", "a"], &[]);
    let rows = run.numeric_view(&asked).unwrap().fit.x;
    assert_eq!(
        rows.values[..],
        [2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 100.0, 1.0]
    );
    let absent = run.absent_training_samples();
    assert_eq!(absent.len(), 1);
    assert_eq!(absent["mir"], BTreeSet::from_iter(ids(&["b"])));
    let binding = binding(&run, "model:one");
    let has = |source: &str| {
        let has = run.source_presence(&binding, Phase::Refit, source);
        let has = has.unwrap().unwrap().into_iter();
        has.map(|(id, has)| (id.to_string(), has))
            .collect::<Vec<_>>()
    };
    assert_eq!(has("mir"), [("t".into(), false), ("u".into(), true)]);
    assert_eq!(has("nir"), [("t".into(), true), ("u".into(), true)]);
}

#[test]
fn spectra_without_names_have_those_of_their_wavelengths() {
    let mut data = six();
    let nir = &mut data.sources[0];
    nir.representation = Representation::Signal;
    nir.axes = [Axis {
        unit: Some("nm".into()),
        places: Some(Column::Numbers(vec![1000.0, 1010.0].into(), true)),
        ..Axis::new("wavelength", 2)
    }]
    .into();
    let run = run_of(data.clone());
    assert_eq!(run.operands.feature_ids, ["1000", "1010"]);
    let axis = run.operands.axis.as_ref().unwrap();
    assert_eq!(
        (axis.unit.as_str(), axis.coordinates["1010"]),
        ("nm", 1010.0)
    );

    data.sources[0].features = Some(["p", "q"].map(Name::from).into());
    assert_eq!(run_of(data).operands.feature_ids, ["p", "q"]);
}

/// Two rows apart, with the sources of [`six`].
fn apart(data: &mut Dataset, mode: io::DomainMode) {
    let sources = data.sources.iter();
    let sources = sources.map(|source| table(&source.name, 2, source.width(), 50.0));
    let domain = io::Domain {
        mode,
        names: ["p", "q"].map(Name::from).into(),
        origins: codes(&["p", "leaf"]),
        sources: sources.collect(),
    };
    data.domains.insert("other".into(), domain);
}

#[test]
fn the_rows_of_a_domain_are_in_the_identity_of_the_data() {
    let data = |first: f64| {
        let mut data = six();
        data.sources.push(table("mir", 6, 1, first));
        apart(&mut data, io::DomainMode::Independent);
        data.check().unwrap()
    };
    let (one, two) = (data(7.0), read(&[1], false));
    let two = ReadSources {
        name: "mir".into(),
        ..two
    };
    let operands = with_domains(None, &one, &two).unwrap().unwrap();
    let domain = &operands.domains["other"];
    assert_eq!(domain.feature_ids, ["x0"]);
    assert_eq!(domain.rows["q"], [51.0]);
    assert_eq!(domain.origins.len(), 1);
    assert_eq!(domain.origins["q"], "leaf");

    let content = |operands: Option<MethodsDatasetOperands>| {
        let run = RunProvider::new(&one, &two, Some(false), operands).unwrap();
        run.external_envelope().data_content_fingerprint.clone()
    };
    let with = content(Some(operands.clone()));
    assert_ne!(with, content(None));
    assert_eq!(with, content(Some(operands.clone())));
    let mut moved = operands;
    let cells = moved.domains.get_mut("other").unwrap();
    cells.rows.get_mut("q").unwrap()[0] = 52.0;
    assert_ne!(with, content(Some(moved)));

    let plain = six().check().unwrap();
    assert!(with_domains(None, &plain, &two).unwrap().is_none());
}

#[test]
fn a_domain_lacks_no_row() {
    let mut data = six();
    apart(&mut data, io::DomainMode::Partition);
    let sources = &mut data.domains.get_mut("other").unwrap().sources;
    sources[0].places = io::Places::At(vec![0, NONE].into());
    let refused = with_domains(None, &data.check().unwrap(), &read(&[0], false));
    assert_eq!(refused.unwrap_err(), "invalid reference domain `other`");
}
