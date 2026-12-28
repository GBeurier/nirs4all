import type { HostRows, ControllerArtifactRequest, ControllerModelHandle } from './n4m_controller.d.ts';
export declare const N4M_SOURCE_PROFILE: 'source_composition.v1';
export declare const N4M_SOURCE_CONTROLLER_VERSION: '1.0.0';
export declare const N4M_SOURCE_RECIPE_PARAM: 'source_composition_v1';
export interface SourceOperation { source_id: string; steps: Array<{methodId: string; params?: Record<string, unknown>}> }
export interface SourceSchema { representation: string; input_shape: number[]; feature_names: string[]; identity: string }
export interface SourcePipelineOperator {
  type: 'N4mSourcePipeline'; source_ops: SourceOperation[]; source_schemas: Record<string, SourceSchema>;
  steps: Array<{methodId: string; params?: Record<string, unknown>}>; hybrid: boolean;
}
export interface SourceControllerOptions {
  methods: { RolePipeline: any; NativeEstimator: any; methodClass(methodId: string): any;
    manifest(): {methods: Array<Record<string, any>>} };
  operators: Record<string, SourcePipelineOperator>;
  resolve_source(request: {source_id: string; sample_ids: string[]; task: Record<string, any>}): HostRows;
  resolve_targets(request: {sample_ids: string[]; target_names: string[]; task: Record<string, any>}): HostRows;
  target_names?: string[]; controller_id?: string; digest(bytes: Uint8Array): string;
  on_task?: ((task: {node_id: string; phase: string; fold_id: string | null}) => void) | null;
  /** Default 'regression'. Classification needs one target whose values are class ids 0..k-1. */
  task?: 'regression' | 'classification';
  /** Classification only: ordered vocabulary; class id i is class_labels[i]. */
  class_labels?: string[] | null;
}
export declare class N4mWasmSourceController {
  constructor(options: SourceControllerOptions);
  readonly controller_id: string; readonly controller_version: string;
  readonly callback: (controller_id: string, task_json: string, exact_seed?: string | null) => string;
  readonly audit: Array<Record<string, unknown>>;
  readonly task: 'regression' | 'classification';
  readonly classification: boolean;
  manifest(dag_ml: {derive_controller_manifest_json(json: string): string}): Record<string, unknown>;
  artifact_payload(id: string): Uint8Array;
  hydrate(request: ControllerArtifactRequest, payload: Uint8Array): ControllerModelHandle;
  invoke(controller_id: string, task_json: string, exact_seed?: string | null): string;
  close(): void;
}
