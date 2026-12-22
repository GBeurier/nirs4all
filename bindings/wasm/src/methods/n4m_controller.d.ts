import type { LinearStackCompress, RolePipeline } from "@nirs4all/methods";

export declare const N4M_PIPELINE_STEPS_PARAM: "pipeline_steps_v1";
export declare const N4M_PIPELINE_STEPS_CONTROLLER_VERSION: "1.1.0";
export declare const N4M_PIPELINE_STEPS_PROFILE: "pipeline_steps.v1";
export type MethodsRecipeStep =
  | { class: string; methodId?: never; params?: Record<string, unknown> }
  | { methodId: string; class?: never; params?: Record<string, unknown> };
/** Reserved node parameter; opt into controllerVersion 1.1.0. */
export interface N4mPipelineStepsV1Params {
  pipeline_steps_v1: MethodsRecipeStep[];
  [modelParameter: string]: unknown;
}

export interface HostMatrix {
  data: Float64Array;
  rows: number;
  cols: number;
}
export interface HostRows {
  sampleIds: string[];
  matrix: HostMatrix;
  featureNames?: string[];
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
  resolveFeatures(request: { key: string; view: HostView; task: Record<string, unknown> }): HostRows;
  resolveTargets(request: { sampleIds: string[]; targetNames: string[]; task: Record<string, unknown> }): HostRows;
  targetNames?: string[];
  controllerId?: string;
  /** Default 1.0.0; pipeline_steps_v1 requires 1.1.0 and payload profile v2. */
  controllerVersion?: string;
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
  readonly controllerId: string;
  readonly controllerVersion: string;
  readonly callback: (controllerId: string, taskJson: string, exactSeed?: string | null) => string;
  manifest(dagMl: { derive_controller_manifest_json(json: string): string }): Record<string, unknown>;
  invoke(controllerId: string, taskJson: string): string;
  artifactPayload(artifactId: string): Uint8Array;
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
  resolveTrainingFeatures(request: { nodeId: string; sampleIds: string[] }): HostRows;
  metaSteps: NonNullable<MethodsRegressionControllerOptions["operators"][string]["steps"]>;
  responseNames?: string[];
}
export declare function refitMethodsNestedStack(options: MethodsNestedStackRefitOptions): {
  predictBase(queryIds: string[], resolveFeatures: MethodsNestedStackRefitOptions["resolveTrainingFeatures"]): HostMatrix;
  predict(queryIds: string[], resolveFeatures: MethodsNestedStackRefitOptions["resolveTrainingFeatures"]): HostMatrix;
  exportAffine(): { coefficients: HostMatrix; intercept: HostMatrix };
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

export declare function prepareLinearRidgeCandidates(
  methods: MethodsRidgeGridHost,
  matrix: HostMatrix,
): Array<{ candidate_id: string; params: { alpha: number } }>;

export declare function prepareLinearRidgeStackRequest<Request extends MethodsNestedStackRefitOptions["request"]>(options: {
  methods: MethodsRidgeGridHost;
  dagMl: { contiguous_stack_training_scopes_json(json: string, splits: number): string };
  request: Request;
  resolveRawFeatures(request: { sampleIds: string[] }): HostRows;
  innerSplits?: number;
}): Request & { scope_overrides: Record<string, unknown> };
