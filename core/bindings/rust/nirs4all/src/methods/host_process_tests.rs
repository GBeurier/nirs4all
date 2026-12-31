//! The child is this test program with one test, so its first lines are those of the test
//! harness, as a library that prints.
use super::*;
use crate::methods::host::{HostAction, HostRows, HostTask};
use std::collections::BTreeMap;

const CHILD: &str = "NIRS4ALL_HOST_PROGRAM_TEST";

/// It answers the sum of `x` and `y`, then the state backwards. It stops for `stops`.
#[test]
fn child() {
    let Ok(protocol) = std::env::var(CHILD) else {
        return;
    };
    let (mut calls, mut answers) = (io::stdin().lock(), io::stdout().lock());
    let mut answer = |fields: &str, block: Option<&[u8]>| {
        answers.write_all(ANSWER_MARK).unwrap();
        for length in [Some(fields.len()), block.map(<[u8]>::len)] {
            let length = length.map_or(-1, |length| length as i64);
            answers.write_all(&length.to_le_bytes()).unwrap();
        }
        answers.write_all(fields.as_bytes()).unwrap();
        answers.write_all(block.unwrap_or_default()).unwrap();
        answers.flush().unwrap();
    };
    let greeting = r#"{"protocol": PROTOCOL, "language": "toy", "version": "Toy 1"}"#;
    answer(&greeting.replace("PROTOCOL", &protocol), None);
    let mut lengths = [0; 32];
    while calls.read_exact(&mut lengths).is_ok() {
        let parts = lengths.chunks_exact(8).map(|length| {
            let length = i64::from_le_bytes(length.try_into().unwrap());
            let mut part = vec![0; length.max(0) as usize];
            calls.read_exact(&mut part).unwrap();
            (length >= 0).then_some(part)
        });
        let [fields, x, y, state] = parts.collect::<Vec<_>>().try_into().unwrap();
        let fields: serde_json::Value = serde_json::from_slice(&fields.unwrap()).unwrap();
        println!("printed by a library");
        match fields["operator"].as_str().unwrap() {
            "draw" => {
                assert_eq!(fields["action"], "render");
                assert_eq!(fields["task"]["role"], "chart_renderer");
                let chart = &fields["params"]["chart"];
                assert_eq!(chart["schema"], crate::charts::CHART_SCHEMA);
                assert_eq!(chart["renderer"], "toy:draw");
                let label = &chart["panels"][0]["x"]["label"];
                let svg = format!("<svg>{}</svg>", label.as_str().unwrap());
                answer(r#"{"result":"svg"}"#, Some(svg.as_bytes()));
            }
            "stops" => {
                eprintln!("no more memory");
                std::process::exit(3);
            }
            "refuses" => answer(
                r#"{"error": {"message": "2 rows are not enough", "refused": true}}"#,
                None,
            ),
            "turns" => {
                let mut state = state.unwrap();
                state.reverse();
                answer("{}", Some(&state));
            }
            _ => {
                assert_eq!((&fields["rows"]["x"][0], state), (&2.into(), None));
                let number = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().unwrap());
                let (x, y) = (x.unwrap(), y.unwrap());
                let sums = x.chunks_exact(8).zip(y.chunks_exact(8));
                let sums = sums.flat_map(|(x, y)| (number(x) + number(y)).to_le_bytes());
                answer(r#"{"shape": [2, 1]}"#, Some(&sums.collect::<Vec<_>>()));
            }
        }
    }
    std::process::exit(0);
}

fn program(protocol: u32) -> HostProgram {
    // The program is `env`, because the variables of this process belong to every test.
    let this = std::env::current_exe().unwrap().display().to_string();
    let test = "methods::host_process::tests::child";
    let mut program = HostProgram::new("toy", "env");
    program.arguments = [&format!("{CHILD}={protocol}"), &this, "--exact", test]
        .map(ToString::to_string)
        .into();
    program.arguments.push("--nocapture".into());
    program
}

fn ask(host: &dyn Host, operator: &str, state: Option<&[u8]>) -> Result<HostAnswer, HostError> {
    let matrix = |values: [f64; 2]| NumericMatrix {
        rows: 2,
        cols: 1,
        values: values.into(),
    };
    let (x, y) = (matrix([1.0, f64::MIN_POSITIVE]), matrix([0.5, 0.0]));
    host.call(&HostCall {
        action: HostAction::Fit,
        operator,
        params: &BTreeMap::new(),
        task: &HostTask::default(),
        handle: None,
        rows: HostRows {
            x: Some(&x),
            y: Some(&y),
            ..HostRows::default()
        },
        state,
    })
}

#[test]
#[cfg(unix)]
fn a_program_answers_numbers_bytes_and_refusals_and_says_why_it_stops() {
    let host = program(PROTOCOL);
    assert!(host.program().is_none(), "it starts with the first call");
    let sums = ask(&host, "adds", None).unwrap().values.unwrap();
    assert_eq!(sums.values, [1.5, f64::MIN_POSITIVE]);
    assert_eq!(host.program().unwrap().1, "Toy 1");
    assert_eq!(
        ask(&host, "turns", Some(&[0, 10, 255]))
            .unwrap()
            .state
            .unwrap(),
        [255, 10, 0]
    );
    let refused = ask(&host, "refuses", None).unwrap_err();
    assert_eq!(
        (&refused.message[..], refused.refused),
        ("2 rows are not enough", true)
    );

    // A worker is another process, which goes on when this one stops.
    let worker = host.worker().unwrap().unwrap();
    ask(worker.as_ref(), "adds", None).unwrap();
    for _ in 0..2 {
        let stopped = ask(&host, "stops", None).unwrap_err();
        assert!(!stopped.refused);
        assert!(
            stopped.message.contains("exit status: 3"),
            "{}",
            stopped.message
        );
        assert!(
            stopped.message.ends_with("no more memory"),
            "{}",
            stopped.message
        );
    }
    ask(worker.as_ref(), "adds", None).unwrap();
}

#[test]
#[cfg(unix)]
fn another_version_of_the_frames_and_a_missing_program_are_refused() {
    let other = ask(&program(PROTOCOL + 1), "adds", None)
        .unwrap_err()
        .message;
    assert!(
        other.contains("install the same version of nirs4all"),
        "{other}"
    );
    let missing = HostProgram::new("r", "/no/Rscript");
    let missing = ask(&missing, "adds", None).unwrap_err().message;
    assert!(missing.contains("does not start"), "{missing}");
    assert!(missing.contains("NIRS4ALL_HOST_R"), "{missing}");
}

#[test]
#[cfg(target_os = "linux")]
fn an_installation_that_core_prepared_runs_with_its_own_packages() {
    use std::os::unix::fs::PermissionsExt;
    let folder = tempfile::tempdir().unwrap();
    let installed = folder.path().join("distribution");
    std::fs::create_dir_all(installed.join("R/bin")).unwrap();
    std::fs::create_dir(installed.join("packages")).unwrap();
    let rscript = installed.join("R/bin/Rscript");
    std::fs::write(
        &rscript,
        "#!/bin/sh\necho \"$1 $2 $R_LIBS_USER\" >&2\nexit 1\n",
    )
    .unwrap();
    std::fs::set_permissions(&rscript, std::fs::Permissions::from_mode(0o755)).unwrap();
    let error = ask(&HostProgram::new("r", &rscript), "adds", None).unwrap_err();
    let packages = installed.join("packages");
    let expected = format!("--vanilla -e {}", packages.display());
    assert!(error.message.ends_with(&expected), "{}", error.message);
}

#[test]
#[cfg(unix)]
fn chart_renderer_runs_only_for_a_picture() {
    use crate::charts::chart_json;
    let host = Arc::new(program(PROTOCOL));
    crate::methods::host::with_hosts(vec![host.clone()], || {
        let chart = serde_json::json!({
            "schema": crate::charts::CHART_SCHEMA, "chart": "spectra", "renderer": "toy:draw",
            "title": "Corn", "columns": 1, "legend": [],
            "panels": [{"title":"", "x":{"label":"Wavelength"}, "y":{}, "series":[]}]
        })
        .to_string();
        let description = chart_json(&chart, "description").unwrap();
        assert!(host.program().is_none());
        let description = std::str::from_utf8(&description).unwrap();
        assert_eq!(
            chart_json(description, "svg").unwrap(),
            b"<svg>Wavelength</svg>"
        );
        let error = chart_json(description, "png").unwrap_err();
        assert!(
            error.contains("toy:draw") && error.contains("svg"),
            "{error}"
        );
        let broken = description.replace("toy:draw", "toy:refuses");
        let error = chart_json(&broken, "svg").unwrap_err();
        assert!(
            error.contains("toy:refuses") && error.contains("2 rows"),
            "{error}"
        );
    });
}

#[test]
fn octave_calls_the_installed_function() {
    let host = HostProgram::new("octave", "octave-cli");
    assert_eq!(host.arguments.last().unwrap(), "nirs4all.serve_host()");
}
