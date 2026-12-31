#![cfg(feature = "onnx-linear")]

use nirs4all::n4a::{open_n4a_bytes, N4aError, N4aMemoryBudget};
use nirs4all::n4a_onnx_neural::{self as neural, Axes, Request, PROFILE};
use serde_json::{json, Value};

/// Synthetic two-target Torch MLP: standardize 5 features, Gemm(5,12), ReLU,
/// Gemm(12,2). Exported with torch.onnx.export, opset 18, one symbolic batch
/// dimension on both ports, and embedded float32 parameters. Training uses
/// torch.manual_seed(173), 64 of 80 generated rows and 220 Adam iterations.
const GRAPH: &[u8] = include_bytes!("fixtures/onnx-neural-regression.onnx");
const GRAPH_SHA256: &str = "9143ed55030ae8eff4ac45a0ffd606118f6a6603c911ee3f6b703d03bd114418";
// See fixtures/onnx-neural-standardized.md for the training and reference procedure.
const STANDARDIZED: &[u8] = include_bytes!("fixtures/onnx-neural-standardized.onnx");

fn axes() -> Axes {
    Axes {
        feature_names: ["a", "b", "c", "d", "e"].map(str::to_owned).into(),
        target_names: ["y1", "y2"].map(str::to_owned).into(),
        input_representation: "raw".into(),
        output_representation: "original".into(),
    }
}

fn request() -> Request {
    Request {
        feature_names: axes().feature_names,
        sample_ids: ["sample-12", "sample-2"].map(str::to_owned).into(),
        input_representation: "raw".into(),
        shape: [2, 5],
    }
}

#[test]
fn neural_archive_closes_graph_identity_and_seals_ordered_output() {
    let archive = neural::write(GRAPH, axes()).unwrap();
    let container = open_n4a_bytes(&archive, N4aMemoryBudget::host_allocator()).unwrap();
    assert_eq!(container.member("model/graph.onnx").unwrap().bytes, GRAPH);
    let [artifact] = container.manifest().artifacts.as_slice() else {
        panic!("one model artifact");
    };
    assert_eq!(artifact.content_type.id, "nirs4all.onnx-neural.v1");
    let [predict] = container.manifest().entrypoints.as_slice() else {
        panic!("one prediction entrypoint");
    };
    assert_eq!(predict.operation, "predict");
    assert_eq!(predict.required_features, [PROFILE]);
    assert!(nirs4all::n4a_onnx_linear::inspect(&archive).is_err());
    assert!(nirs4all::n4a_onnx_linear::write(GRAPH, axes()).is_err());

    let info = neural::inspect(&archive).unwrap();
    assert_eq!(info.profile, PROFILE);
    assert_eq!(info.graph_sha256, GRAPH_SHA256);
    assert_eq!(info.graph.input_name, "spectra");
    assert_eq!(info.graph.input_dtype, neural::InputDtype::Float32);
    assert_eq!(info.graph.output_name, "prediction");
    assert_eq!((info.graph.feature_count, info.graph.target_count), (5, 2));
    assert!(info.graph.scaled);
    let plan = neural::prepare(&archive, request(), [0.0; 10].into_iter()).unwrap();
    assert_eq!(plan.model(), GRAPH);
    assert_eq!(plan.info().container_sha256, info.container_sha256);
    assert!(plan.seal("other", [2, 2], [0.0; 4].into_iter()).is_err());
    assert!(plan
        .seal("prediction", [2, 2], [0.0; 3].into_iter())
        .is_err());
    assert!(plan
        .seal("prediction", [2, 2], [f32::NAN; 4].into_iter())
        .is_err());
    let receipt = plan
        .seal("prediction", [2, 2], [0.0; 4].into_iter())
        .unwrap();
    assert_eq!(receipt.sample_ids, ["sample-12", "sample-2"]);
    assert_eq!(receipt.target_names, ["y1", "y2"]);
    assert_eq!(receipt.output_representation, "original");
    assert_eq!(receipt.model_fingerprint, artifact.identity.fingerprint);
}

#[test]
fn neural_prepare_refuses_misaligned_requests_and_nonfinite_values() {
    let archive = neural::write(GRAPH, axes()).unwrap();
    let mut reversed = request();
    reversed.feature_names.reverse();
    assert!(matches!(
        neural::prepare(&archive, reversed, [0.0; 10].into_iter()),
        Err(N4aError::Request(reason)) if reason.contains("invalid_feature_order"),
    ));
    let mut wrong_scale = request();
    wrong_scale.input_representation = "standardized".into();
    assert!(matches!(
        neural::prepare(&archive, wrong_scale, [0.0; 10].into_iter()),
        Err(N4aError::Request(reason)) if reason.contains("input_representation_mismatch"),
    ));
    let mut duplicate_ids = request();
    duplicate_ids.sample_ids[0] = duplicate_ids.sample_ids[1].clone();
    assert!(neural::prepare(&archive, duplicate_ids, [0.0; 10].into_iter()).is_err());
    assert!(neural::prepare(&archive, request(), [f32::INFINITY; 10].into_iter()).is_err());
    assert!(neural::prepare(&archive, request(), [f64::MAX; 10].into_iter()).is_err());
}

#[test]
fn double_standardization_declares_the_input_precision_and_rejects_nonfinite_rows() {
    let archive = neural::write(STANDARDIZED, axes()).unwrap();
    let info = neural::inspect(&archive).unwrap();
    assert_eq!(info.graph.input_dtype, neural::InputDtype::Float64);
    assert!(info.graph.scaled);
    assert_eq!(
        info.graph_sha256,
        "2e72348ba03632f2ad365c7334fbe175145f2df1137803776fb035cba7ff0aa7"
    );
    assert!(neural::prepare(&archive, request(), [f64::NAN; 10].into_iter()).is_err());
}

#[cfg(feature = "onnx-runtime")]
#[test]
#[ignore = "requires ORT_DYLIB_PATH pointing to ONNX Runtime 1.23"]
fn cli_keeps_narrow_variation_before_standardization() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/onnx-neural-standardized.json")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let archive = dir.path().join("pipeline.n4a");
    std::fs::write(&archive, neural::write(STANDARDIZED, axes()).unwrap()).unwrap();
    let input = dir.path().join("request.json");
    std::fs::write(
        &input,
        serde_json::to_vec(&json!({
            "archive": archive,
            "feature_names": axes().feature_names,
            "sample_ids": request().sample_ids,
            "input_representation": "raw",
            "values": fixture["values"]
        }))
        .unwrap(),
    )
    .unwrap();
    let reply = std::process::Command::new(env!("CARGO_BIN_EXE_nirs4all-core-archive"))
        .args(["onnx-neural-predict", "--input"])
        .arg(input)
        .output()
        .unwrap();
    assert!(
        reply.status.success(),
        "{}",
        String::from_utf8_lossy(&reply.stderr)
    );
    let actual: Value = serde_json::from_slice(&reply.stdout).unwrap();
    assert_eq!(actual["sample_ids"], json!(request().sample_ids));
    assert_eq!(actual["shape"], json!([2, 2]));
    for row in 0..2 {
        for col in 0..2 {
            let error = actual["values"][row][col].as_f64().unwrap()
                - fixture["expected"][row][col].as_f64().unwrap();
            assert!(
                error.abs() <= 2e-6,
                "row {row}, column {col}, error {error}"
            );
        }
    }
}

#[test]
fn cli_writes_and_inspects_the_neural_profile() {
    let dir = tempfile::tempdir().unwrap();
    let graph = dir.path().join("graph.onnx");
    std::fs::write(&graph, GRAPH).unwrap();
    let archive = dir.path().join("model.n4a");
    let invoke = |command: &str, data: Value| {
        let input = dir.path().join("input.json");
        std::fs::write(&input, serde_json::to_vec(&data).unwrap()).unwrap();
        let reply = std::process::Command::new(env!("CARGO_BIN_EXE_nirs4all-core-archive"))
            .arg(command)
            .arg("--input")
            .arg(input)
            .output()
            .unwrap();
        assert!(
            reply.status.success(),
            "{}",
            String::from_utf8_lossy(&reply.stderr)
        );
        serde_json::from_slice::<Value>(&reply.stdout).unwrap()
    };
    let written = invoke(
        "onnx-neural-write",
        json!({
            "graph": graph,
            "archive": archive,
            "feature_names": axes().feature_names,
            "target_names": axes().target_names,
            "input_representation": "raw",
            "output_representation": "original"
        }),
    );
    assert_eq!(written["profile"], PROFILE);
    let inspected = invoke("onnx-neural-inspect", json!({"archive": archive}));
    assert_eq!(inspected["profile"], PROFILE);
    assert_eq!(inspected["graph_sha256"], GRAPH_SHA256);
    assert_eq!(inspected["feature_names"], json!(["a", "b", "c", "d", "e"]));
}

#[cfg(feature = "onnx-runtime")]
#[test]
fn cli_refuses_ragged_input_before_opening_an_archive_or_runtime() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.json");
    std::fs::write(
        &input,
        serde_json::to_vec(&json!({
            "archive": dir.path().join("not-opened.n4a"),
            "feature_names": axes().feature_names,
            "sample_ids": ["one", "two"],
            "input_representation": "raw",
            "values": [[0.0, 0.0, 0.0, 0.0, 0.0], [1.0]]
        }))
        .unwrap(),
    )
    .unwrap();
    let reply = std::process::Command::new(env!("CARGO_BIN_EXE_nirs4all-core-archive"))
        .args(["onnx-neural-predict", "--input"])
        .arg(input)
        .output()
        .unwrap();
    assert!(!reply.status.success());
    assert!(reply.stdout.is_empty());
    assert!(String::from_utf8_lossy(&reply.stderr).contains("expected 5 values in every row"));
}
