import {
  nativeWorkspace, nativeWorkspaceCapabilities, openWorkspace, openWorkspaceExperiment, type NativeWorkspaceResponse,
  type NativeWorkspaceExperiment, type NativeWorkspaceExperimentView, type OofAverageBlock,
  type WorkspaceExperimentEvidence, type WorkspaceSnapshot,
} from '../../src/index.js';

async function retainedIndex(indexBytes: Uint8Array, members: Record<string, Uint8Array>, runId: string): Promise<Uint8Array> {
  const snapshot: WorkspaceSnapshot = await openWorkspace(indexBytes, members);
  const identity: [string, string, number] = [snapshot.workspaceId, snapshot.projectId, snapshot.revision];
  const profiles: string[] = snapshot.catalog.runs.map(run => run.profile);
  const evidence: WorkspaceExperimentEvidence = snapshot.resolve(runId);
  const recordPayloads: string[] = snapshot.records('example.report.v1', { offset: 1, limit: 2 })
    .map(record => record.payload_json);
  const datasetIds: string[] = snapshot.records('example.report.v1').flatMap(record =>
    (record.references ?? []).flatMap(reference => reference.kind === 'dataset' ? [reference.dataset_id] : [])
  );
  const firstDatasetDigest: string | undefined = snapshot.catalog.datasets?.[0]?.sha256;
  void datasetIds;
  void firstDatasetDigest;
  void identity;
  void profiles;
  void recordPayloads;
  return evidence.read('experiment.json');
}

const capabilities = await nativeWorkspaceCapabilities();
const identity: NativeWorkspaceResponse = await nativeWorkspace('fruit', { name: 'identity' });
if (capabilities.operations.list?.read_only) {
  const catalog = await nativeWorkspace('fruit', '{"name":"list"}', { expectedRevision: identity.revision });
  const exact: string = catalog.toNativeJSON();
  void exact;
  const experiment: NativeWorkspaceExperiment = await openWorkspaceExperiment('fruit', 'run', {
    expectedRevision: catalog.revision,
  });
  const view: NativeWorkspaceExperimentView = experiment.view;
  const metrics: Record<string, number> = view.score_set.reports[0].metrics;
  const samples: string[] | null = experiment.predictions()[0].sample_ids;
  const grouped: OofAverageBlock | undefined = experiment.predictions()[0].independent_units;
  const unitId: string | undefined = grouped?.predictions.unit_ids[0].id;
  const observed: boolean | undefined = grouped?.y_true.validity_masks?.[0][0];
  const unit: string | undefined = view.manifest.independent_units?.unit_by_sample['sample-1'];
  const summaries = await nativeWorkspace('fruit', { name: 'query_score_summaries', run_id: 'run' });
  const selectionLevel: 'group' | undefined = summaries.result[0].selection_level;
  void metrics;
  void samples;
  void unitId;
  void observed;
  void unit;
  void selectionLevel;
}
