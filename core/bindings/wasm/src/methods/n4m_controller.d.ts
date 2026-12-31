import type { LinearStackCompress, RolePipeline } from "@nirs4all/methods";

export declare const N4M_PIPELINE_STEPS_PARAM: "pipeline_steps_v1";
export declare const N4M_PIPELINE_STEPS_CONTROLLER_VERSION: "1.1.0";
export declare const N4M_PIPELINE_STEPS_PROFILE: "pipeline_steps.v1";
export type MethodsRecipeStep =
  | { class: string; methodId?: never; params?: Record<string, unknown> }
  | { methodId: string; class?: never; params?: Record<string, unknown> };
/** Reserved node parameter; opt into controller_version 1.1.0. */
export interface N4mPipelineStepsV1Params {
  pipeline_steps_v1: MethodsRecipeStep[];
  [model_parameter: string]: unknown;
}

export interface HostMatrix {
  data: Float64Array;
  rows: number;
  cols: number;
}
export interface HostRows {
  sample_ids: string[];
  matrix: HostMatrix;
  feature_names?: string[];
}
export interface HostView {
  sample_ids: string[];
  partition: string;
  source_ids?: string[];
  [key: string]: unknown;
}
export interface MethodsRegressionControllerOptions {
  methods: { RolePipeline: typeof RolePipeline };
  /** Operators from the compiled graph; NodeTask intentionally has no operator object. */
  operators: Record<string, { type: string; steps?: Array<{ class?: string; methodId?: string; params?: Record<string, unknown> }> }>;
  resolve_features(request: { key: string; view: HostView; task: Record<string, unknown> }): HostRows;
  resolve_targets(request: { sample_ids: string[]; target_names: string[]; task: Record<string, unknown> }): HostRows;
  target_names?: string[];
  controller_id?: string;
  /** Default 1.0.0; pipeline_steps_v1 requires 1.1.0 and payload profile v2. */
  controller_version?: string;
  /** Synchronous lowercase SHA-256; required for REFIT and portable hydration. */
  /** Synchronous SHA-256 for portable state and lineage identifiers beyond 128 UTF-8 bytes. */
  digest?: ((bytes: Uint8Array) => string) | null;
}
export interface ControllerModelHandle {
  handle: number;
  kind: "model";
  owner_controller: string;
}
export interface ControllerArtifactRequest {
  controller_id: string;
  node_id: string;
  params_fingerprint: string;
  artifact: { id: string; content_fingerprint: string; [key: string]: unknown };
}
/** Numerical buffers and model ownership are host-local; CV/OOF/scoring are native. */
export declare class N4mWasmRegressionController {
  constructor(options: MethodsRegressionControllerOptions);
  readonly controller_id: string;
  readonly controller_version: string;
  readonly callback: (controller_id: string, task_json: string, exact_seed?: string | null) => string;
  manifest(dag_ml: { derive_controller_manifest_json(json: string): string }): Record<string, unknown>;
  invoke(controller_id: string, task_json: string): string;
  artifact_payload(artifact_id: string): Uint8Array;
  hydrate(request: ControllerArtifactRequest, payload: Uint8Array): ControllerModelHandle;
  close(): void;
}

export interface MethodsNestedStackRefitOptions {
  methods: MethodsRegressionControllerOptions["methods"] & { LinearStackCompress?: typeof LinearStackCompress };
  request: {
    target_name: string;
    outer_folds: { sample_ids: string[] };
    branches: Array<{
      target_node: string;
      graph: { nodes: Array<{ id: string; params: Record<string, unknown>;
        operator: MethodsRegressionControllerOptions["operators"][string] }>; edges?: unknown[] };
      candidates: Array<{ candidate_id: string; params: Record<string, unknown> }>;
    }>;
  };
  selection: {
    branches: Record<string, { full_fit: { decision: { selected_candidate_id: string } } }>;
    calibration: {
      features: { sample_ids: string[]; columns: string[]; values: number[][] };
      targets: { level: string; target_names: string[]; unit_ids: Array<{ id: string; level: string }>;
        values: number[][]; validity_masks?: boolean[][] | null };
    };
  };
  resolve_training_features(request: { node_id: string; sample_ids: string[] }): HostRows;
  meta_steps: NonNullable<MethodsRegressionControllerOptions["operators"][string]["steps"]>;
  response_names?: string[];
}
export declare function refit_methods_nested_stack(options: MethodsNestedStackRefitOptions): {
  predict_base(query_ids: string[], resolve_features: MethodsNestedStackRefitOptions["resolve_training_features"]): HostMatrix;
  predict(query_ids: string[], resolve_features: MethodsNestedStackRefitOptions["resolve_training_features"]): HostMatrix;
  export_affine(): { coefficients: HostMatrix; intercept: HostMatrix };
  close(): void;
};

/** An explicit Methods host with a Ridge grid procedure returning an `alphas` matrix. */
interface MethodsRidgeGridHost {
  /** Methods descriptors, read for the default head of an AOM chain. */
  manifest(): { methods: Array<{ method_id: string; params: Array<{ name: string; default: unknown }> }> };
  LinearRidgeGrid: new () => {
    run(matrix: HostMatrix): Record<string, { data: ArrayLike<number> } | number[] | string[] | number>;
  };
}

export declare function prepare_linear_ridge_candidates(
  methods: MethodsRidgeGridHost,
  matrix: HostMatrix,
): Array<{ candidate_id: string; params: { alpha: number } }>;

export declare function prepare_linear_ridge_stack_request<Request extends MethodsNestedStackRefitOptions["request"]>(options: {
  methods: MethodsRidgeGridHost;
  dag_ml: { contiguous_stack_training_scopes_json(json: string, splits: number): string };
  request: Request;
  resolve_raw_features(request: { sample_ids: string[] }): HostRows;
  inner_splits?: number;
}): Request & { scope_overrides: Record<string, unknown> };
