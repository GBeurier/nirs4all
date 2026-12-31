import type { N4aSource, N4aOpenOptions, N4aContainerView } from './n4a.js';

export interface N4aInspectionArtifact {
  id: string; kind: string; owner: string;
  content_type: { id: string; version: number };
  storage: { kind: 'embedded'; root_member: string; member_paths: string[] } | { kind: 'reference'; root_sha256?: string };
}
export interface N4aOwnerPreview {
  artifact_id?: string;
  kind: 'dataset' | 'pipeline' | 'result' | 'model' | 'document';
  title: string;
  status: 'not_evaluated' | 'validated' | 'opaque' | 'unresolved' | 'refused';
  detail: string;
  fields: { label: string; value: string }[];
  tables: { title: string; columns: string[]; rows: (string | number | boolean | null)[][]; total_rows?: number }[];
  spectra?: { title: string; axis: number[]; axis_unit: string; axis_label: string; y_label: string; series: { id: string; label?: string; values: (number | null)[] }[]; total_samples: number }[];
  graph?: unknown;
}
export interface N4aInspectionPort {
  owner: string; content_type: string; version: number;
  inspect(bytes: Uint8Array, artifact: N4aInspectionArtifact, options: { max_rows?: number; read_member(path: string): Promise<Uint8Array | undefined> }): N4aOwnerPreview | Promise<N4aOwnerPreview>;
}
export interface N4aInspectionDocument {
  view: N4aContainerView;
  byteLength: string;
  member_byte_lengths: Record<string, string>;
  manifest_text: string;
}
export class N4aInspectionSession {
  private constructor();
  readonly closed: boolean;
  report(): N4aInspectionDocument;
  preview(artifact_id: string, options?: { max_rows?: number }): Promise<N4aOwnerPreview & { artifact_id: string }>;
  close(): void;
}
export function inspect_n4a_container(source: N4aSource, options?: N4aOpenOptions & { previewers?: readonly N4aInspectionPort[] }): Promise<N4aInspectionSession>;
