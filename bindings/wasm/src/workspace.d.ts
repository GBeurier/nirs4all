import type { ExperimentMethodsPrediction, NativePredictionRow, NativeResultReport } from './result-view.js';
export interface WorkspaceExperimentEvidence {
  readonly runId: string;
  readonly winnerVariantId: string;
  /** Digest of the retained experiment.json bytes. */
  readonly sha256: string;
  /** Whether the experiment retains portable or opaque fitted state. */
  readonly modelRetained: boolean;
  /** Whether the experiment retains a portable native model closure. */
  readonly portableModelRetained: boolean;
  readonly members: Readonly<Record<string, { readonly sha256: string; readonly byteLength: number }>>;
  /** Copy one retained experiment member while the snapshot is open. */
  read(name: string): Uint8Array;
}

export interface WorkspaceSnapshotCatalog extends Record<string, unknown> {
  readonly runs: ReadonlyArray<Readonly<Record<string, unknown>> & { readonly run_id: string; readonly profile: string }>;
  readonly datasets?: ReadonlyArray<{
    readonly dataset_id: string;
    readonly input_content_fingerprint: string;
    /** Digest of the retained bytes, absent for fingerprint-only datasets. */
    readonly sha256?: string;
  }>;
}

export type WorkspaceRecordReference =
  | { readonly kind: 'run'; readonly run_id: string; readonly sha256: string }
  | { readonly kind: 'dataset'; readonly dataset_id: string; readonly sha256: string }
  | { readonly kind: 'record'; readonly profile: string; readonly record_id: string; readonly sha256: string };

export interface WorkspaceRecord {
  readonly profile: string;
  readonly record_id: string;
  readonly fingerprint: string;
  /** Exact opaque payload text. Scientific validation belongs to the declared host profile. */
  readonly payload_json: string;
  readonly references?: readonly WorkspaceRecordReference[];
}

/** Retained native inventory and unambiguous supported experiment closures. */
export interface WorkspaceSnapshot {
  readonly validationLevel: 'hashed_native_snapshot_and_native_experiments';
  readonly workspaceId: string;
  readonly projectId: string;
  readonly revision: number;
  /** Detached Core catalog projection from the snapshot index. SQLite is opaque. */
  readonly catalog: WorkspaceSnapshotCatalog;
  readonly closed: boolean;
  close(): void;
  runs(): Array<{ runId: string; winnerVariantId: string; variantIds: string[] }>;
  /** Inspect a single native experiment without copying the database or executing a model. */
  resolve(runId: string): WorkspaceExperimentEvidence;
  compare(runId: string, query?: { variantId?: string; partition?: string }): NativeResultReport[];
  predictions(runId: string, query?: { variantId?: string; partition?: string; foldId?: string }): NativePredictionRow[];
  predictMethods(runId: string, data: unknown, options?: { methods?: unknown }): Promise<ExperimentMethodsPrediction>;
  /** Read an exact host record by profile and ID, or return null if absent. */
  record(profile: string, recordId: string): WorkspaceRecord | null;
  /** Read a page of verified records in descending publication order. The offset is zero-based. */
  records(profile: string, options?: { offset?: number; limit?: number }): WorkspaceRecord[];
  export(): { indexBytes: Uint8Array; members: Record<string, Uint8Array> };
}
/** Open exact workspace.json and byte members extracted from a native .n4w snapshot. */
export function openWorkspace(indexBytes: Uint8Array, members: Record<string, Uint8Array>): Promise<WorkspaceSnapshot>;
