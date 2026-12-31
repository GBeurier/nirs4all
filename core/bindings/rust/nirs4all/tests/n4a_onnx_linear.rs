#![cfg(feature = "onnx-linear")]

//! Core's closed ONNX archive and host boundary, without an inference runtime.

use base64::{engine::general_purpose::STANDARD, Engine};
use nirs4all::n4a::{
    open_n4a_bytes, write_n4a_update, N4aError, N4aMemberInput, N4aMemoryBudget, StorageStatus,
};
use nirs4all::n4a_onnx_linear::{self as linear, Axes, Request, PROFILE};
use sha2::{Digest, Sha256};

const ROOT: &str = "model/descriptor.json";
const GRAPH: &str = "model/graph.onnx";
const GRAPH_SHA: &str = "c8894a080dd40c5b836328133f71311c182ec0274ac987f219886052ef86c462";

fn model() -> Vec<u8> {
    // Generate with sklearn 1.9.1, skl2onnx 1.20.0 and ONNX 1.20.1:
    // x = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.float64)
    // y = x @ np.array([[2, -1], [1, 3]]) + np.array([0.5, -1])
    // model = LinearRegression().fit(x, y)
    // graph = convert_sklearn(model, name="synthetic_linear",
    //     initial_types=[("features", FloatTensorType([None, 2]))], target_opset=17)
    // print(base64.b64encode(graph.SerializeToString(deterministic=True)).decode())
    STANDARD
        .decode(concat!(
            "CAgSCHNrbDJvbm54GgYxLjIwLjAiB2FpLm9ubngoADIAOt0BCpQBCghmZWF0dXJlcxIIdmFyaWFibGUa",
            "D0xpbmVhclJlZ3Jlc3NvciIPTGluZWFyUmVncmVzc29yKiUKDGNvZWZmaWNpZW50cz0AAABAPQAAgD89",
            "AACAvz0AAEBAoAEGKhkKCmludGVyY2VwdHM9AAAAPz0AAIC/oAEGKg4KB3RhcmdldHMYAqABAjoKYWku",
            "b25ueC5tbBIQc3ludGhldGljX2xpbmVhcloYCghmZWF0dXJlcxIMCgoIARIGCgAKAggCYhgKCHZh",
            "cmlhYmxlEgwKCggBEgYKAAoCCAJCDgoKYWkub25ueC5tbBABQgQKABARQgQKABAR",
        ))
        .unwrap()
}

fn axes() -> Axes {
    Axes {
        feature_names: vec!["signal".into(), "reference".into()],
        target_names: vec!["response".into(), "calibration".into()],
        input_representation: "dense-f32".into(),
        output_representation: "standardized".into(),
    }
}

fn request() -> Request {
    Request {
        sample_ids: vec!["sample-12".into(), "sample-2".into()],
        feature_names: axes().feature_names,
        input_representation: "dense-f32".into(),
        shape: [2, 2],
    }
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn refused<T>(result: Result<T, N4aError>, expected: &str) {
    match result {
        Err(N4aError::Request(reason)) => assert!(reason.contains(expected), "{reason}"),
        Err(error) => panic!("expected owner refusal containing {expected:?}; got {error}"),
        Ok(_) => panic!("expected owner refusal containing {expected:?}"),
    }
}

#[test]
fn closed_archive_binds_the_original_graph_and_ordered_axes() {
    let graph = model();
    assert_eq!(sha256(&graph), GRAPH_SHA);
    let archive = linear::write(&graph, axes()).unwrap();
    let container = open_n4a_bytes(&archive, N4aMemoryBudget::default()).unwrap();
    assert_eq!(container.inspect().storage, StorageStatus::Verified);
    let manifest = container.manifest();
    let root = container.member(ROOT).unwrap();
    assert_eq!(container.member(GRAPH).unwrap().bytes, graph);
    let [artifact] = manifest.artifacts.as_slice() else {
        panic!("one model artifact");
    };
    let [entrypoint] = manifest.entrypoints.as_slice() else {
        panic!("one prediction entrypoint");
    };
    assert_eq!(
        manifest
            .members
            .iter()
            .map(|member| member.path.as_str())
            .collect::<Vec<_>>(),
        [ROOT, GRAPH]
    );
    assert!(manifest.links.is_empty());
    assert_eq!(artifact.owner, "nirs4all-core");
    assert_eq!(artifact.identity.fingerprint, sha256(root.bytes));
    assert_eq!(
        manifest.container_id,
        format!("onnx-linear:{}", artifact.identity.fingerprint)
    );
    assert_eq!(entrypoint.id, "predict");
    assert_eq!(entrypoint.operation, "predict");
    assert_eq!(entrypoint.root_artifact, artifact.id);
    assert_eq!(entrypoint.required_features, [PROFILE]);
    assert!(entrypoint.input_artifacts.is_empty());

    let info = linear::inspect(&archive).unwrap();
    assert_eq!(info.profile, PROFILE);
    assert_eq!(info.container_sha256, sha256(&archive));
    assert_eq!(info.model_fingerprint, artifact.identity.fingerprint);
    assert_eq!(info.graph_sha256, GRAPH_SHA);
    assert_eq!(info.graph.input_name, "features");
    assert_eq!(info.graph.output_name, "variable");
    assert_eq!([info.graph.feature_count, info.graph.target_count], [2, 2]);
    assert_eq!(info.graph.batch_symbol, None);
    assert_eq!(info.axes.feature_names, axes().feature_names);
    assert_eq!(info.axes.target_names, axes().target_names);
    assert_eq!(info.axes.input_representation, axes().input_representation);
    assert_eq!(info.axes.output_representation, "standardized");
}

#[test]
fn prepare_and_seal_preserve_two_sample_ids_and_refuse_invalid_requests() {
    let archive = linear::write(&model(), axes()).unwrap();
    let inputs = [2.0, 1.0, -1.0, 3.0];
    let output = [5.5, 0.0, 1.5, 9.0];
    let plan = linear::prepare(&archive, request(), inputs.into_iter()).unwrap();
    assert_eq!(sha256(plan.model()), GRAPH_SHA);
    let result = plan.seal("variable", [2, 2], output.into_iter()).unwrap();
    assert_eq!(result.shape, [2, 2]);
    assert_eq!(result.output_representation, "standardized");
    assert_eq!(result.sample_ids, ["sample-12", "sample-2"]);
    assert_eq!(result.target_names, ["response", "calibration"]);
    assert_eq!(result.graph_sha256, GRAPH_SHA);
    assert_eq!(result.container_sha256, plan.info().container_sha256);
    assert_eq!(result.model_fingerprint, plan.info().model_fingerprint);

    let mut swapped = request();
    swapped.feature_names.swap(0, 1);
    refused(
        linear::prepare(&archive, swapped, inputs.into_iter()),
        "feature order",
    );
    let wrong_shape = Request {
        shape: [2, 3],
        ..request()
    };
    refused(
        linear::prepare(&archive, wrong_shape, inputs.into_iter()),
        "matrix shape",
    );
    let duplicate = Request {
        sample_ids: vec!["sample-12".into(), "sample-12".into()],
        ..request()
    };
    refused(
        linear::prepare(&archive, duplicate, inputs.into_iter()),
        "unique, nonempty sample labels",
    );
    refused(
        plan.seal("features", [2, 2], output.into_iter()),
        "output name",
    );
    refused(
        plan.seal("variable", [1, 4], output.into_iter()),
        "matrix shape",
    );
    refused(
        plan.seal("variable", [2, 2], output[..3].iter().copied()),
        "matrix shape",
    );
    for bad in [f32::NAN, f32::INFINITY] {
        let mut output = output;
        output[3] = bad;
        refused(
            plan.seal("variable", [2, 2], output.into_iter()),
            "finite float32",
        );
    }
}

#[test]
fn physically_verified_repacks_cannot_change_graph_or_entrypoint_identity() {
    let mut graph = model();
    let archive = linear::write(&graph, axes()).unwrap();
    let budget = N4aMemoryBudget::default();
    let original = open_n4a_bytes(&archive, budget).unwrap();

    // Make a second admissible graph by changing only its equal-length name.
    let label = b"synthetic_linear";
    let offset = graph
        .windows(label.len())
        .position(|bytes| bytes == label)
        .unwrap();
    graph[offset] = b'S';
    assert!(linear::write(&graph, axes()).is_ok());
    let (_, repacked) = write_n4a_update(
        &original,
        original.manifest().clone(),
        vec![N4aMemberInput {
            path: GRAPH,
            bytes: &graph,
        }],
        budget,
    )
    .unwrap();
    let verified = open_n4a_bytes(&repacked, budget).unwrap();
    assert_eq!(verified.inspect().storage, StorageStatus::Verified);
    assert_ne!(
        verified.receipt().container_sha256,
        original.receipt().container_sha256
    );
    assert_eq!(verified.member(GRAPH).unwrap().bytes, graph);
    assert_eq!(
        verified.member(ROOT).unwrap().bytes,
        original.member(ROOT).unwrap().bytes
    );
    assert!(matches!(linear::inspect(&repacked),
        Err(N4aError::Manifest(reason)) if reason.contains("graph identity mismatch")));

    let mut manifest = original.manifest().clone();
    manifest.entrypoints[0].operation = "inspect".into();
    let (_, repacked) = write_n4a_update(&original, manifest, vec![], budget).unwrap();
    let verified = open_n4a_bytes(&repacked, budget).unwrap();
    assert_eq!(verified.inspect().storage, StorageStatus::Verified);
    assert_eq!(verified.manifest().entrypoints[0].operation, "inspect");
    assert!(matches!(linear::inspect(&repacked),
        Err(N4aError::Manifest(reason)) if reason.contains("closed linear prediction profile")));
}
