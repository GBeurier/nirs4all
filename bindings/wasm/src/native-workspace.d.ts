import type { ExperimentResult, NativeLinkedScoreSummary, NativePredictionRow, NativeResultsManifest, NativeScoreReport } from './result-view.js';

export interface NativeWorkspaceOptions {
  cli?: string;
  /** Defaults to true. Read-only catalog access still allows explicit exports and prediction. */
  readOnly?: boolean;
  /** Require the catalog to be at this revision before the operation. */
  expectedRevision?: number;
  /** Read the catalog as it was at this earlier revision. Not with `expectedRevision`. */
  atRevision?: number;
  /** Require the catalog workspace ID returned by a previous Core receipt. */
  expectedWorkspaceId?: string;
  methodsLibrary?: string;
}

export interface NativeWorkspaceResponse {
  schema: 'nirs4all.native-workspace.v1';
  workspace_id: string;
  project_id: string;
  revision: number;
  result: unknown;
  /** Original response, including exact integer fingerprints. */
  toNativeJSON(): string;
}

export interface NativeWorkspaceCapabilities {
  schema: 'nirs4all.native-workspace-capabilities.v1';
  request_schema: NativeWorkspaceResponse['schema'];
  operations: Record<string, { read_only: boolean }>;
}

/** Node only. Pass trusted operation JSON text to preserve numeric parameter types. */
export function nativeWorkspace(path: string, operation: { name: 'query_score_summaries'; run_id: string },
  options?: NativeWorkspaceOptions): Promise<NativeWorkspaceResponse & { result: NativeLinkedScoreSummary[] }>;
export function nativeWorkspace(path: string, operation: string | { name: string; [field: string]: unknown },
  options?: NativeWorkspaceOptions): Promise<NativeWorkspaceResponse>;
export function nativeWorkspaceCapabilities(options?: { cli?: string }): Promise<NativeWorkspaceCapabilities>;


export interface NativeWorkspaceExperimentView {
  manifest: NativeResultsManifest;
  score_set: Record<string, unknown> & { reports: NativeScoreReport[]; selection_metric?: string | null };
  predictions: NativePredictionRow[];
}

export interface NativeWorkspaceExperiment extends Omit<ExperimentResult,
  'validationLevel' | 'modelPredictionClosure' | 'predictMethods'> {
  readonly validationLevel: 'core_workspace_projection';
  readonly workspaceId: string;
  readonly workspaceRevision: number;
  /** Detached copy of the exact result projection, in owner order. */
  readonly view: NativeWorkspaceExperimentView;
  /** Original Core query receipt. */
  toNativeJSON(): string;
}

/** Node only. Read one closed experiment without opening its fitted state. */
export function openWorkspaceExperiment(path: string, runId: string,
  options?: Pick<NativeWorkspaceOptions, 'cli' | 'expectedRevision' | 'atRevision' | 'expectedWorkspaceId'>): Promise<NativeWorkspaceExperiment>;
