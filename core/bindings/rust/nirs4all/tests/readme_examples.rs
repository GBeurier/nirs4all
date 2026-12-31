//! The Rust example of `README.md`, run on the library that `N4M_LIBRARY_PATH` names.

/// The body of `readme_example`, which must be the example of the page.
fn readme_example() -> Result<nirs4all::RolePredictions, String> {
    use nirs4all::{N4mRolePipeline, RoleTarget};

    let recipe = serde_json::json!({"pipeline": [
        "n4m:preprocessing.scatter.snv",
        {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 1}}
    ]});
    let names = ["1100", "1110", "1120"];
    let x = [0.1, 0.2, 0.4, 0.2, 0.5, 0.6, 0.3, 0.3, 0.7, 0.4, 0.9, 1.1];
    let y = RoleTarget::Values {
        data: vec![1.0, 2.0, 1.5, 3.0],
        cols: 1,
    };
    let fitted = N4mRolePipeline::fit_recipe(&recipe, &x, 4, 3, Some(&names), &y)?;
    let envelope = fitted.to_json(false)?;
    let replayed = N4mRolePipeline::from_json(&envelope)?;
    let predictions = replayed.predict(&x[..6], 2, Some(&names))?;
    Ok(predictions)
}

/// The lines without their indentation.
fn lines(text: &str) -> Vec<&str> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect()
}

#[test]
fn readme_shows_the_example_of_this_file() {
    let (page, source) = (
        include_str!("../README.md"),
        include_str!("readme_examples.rs"),
    );
    let blocks: Vec<_> = page.split("```rust\n").skip(1).collect();
    assert_eq!(blocks.len(), 1, "run each Rust example of the page here");
    let shown = blocks[0].split("```").next().unwrap();
    let body = source
        .split("Result<nirs4all::RolePredictions, String> {\n")
        .nth(1)
        .unwrap();
    let body = body.split("    Ok(predictions)\n").next().unwrap();
    assert_eq!(lines(shown), lines(body));
}

#[test]
fn readme_example_predicts_one_value_per_sample() {
    if cfg!(feature = "methods-dynamic") && std::env::var_os("N4M_LIBRARY_PATH").is_none() {
        assert_ne!(
            std::env::var("NIRS4ALL_CORE_REQUIRE_METHODS_PARITY").as_deref(),
            Ok("1"),
            "the example requires N4M_LIBRARY_PATH"
        );
        eprintln!("skipping the README example: N4M_LIBRARY_PATH is not set");
        return;
    }
    let nirs4all::RolePredictions::Values { data, rows, cols } = readme_example().unwrap() else {
        panic!("expected regression")
    };
    assert_eq!((rows, cols), (2, 1));
    assert!(data.iter().all(|value| value.is_finite()));
}
