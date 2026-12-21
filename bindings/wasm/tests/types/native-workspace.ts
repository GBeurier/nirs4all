import {
  nativeWorkspace, nativeWorkspaceCapabilities, openWorkspace, openWorkspaceExperiment, type NativeWorkspaceResponse,
  type NativeWorkspaceExperiment, type NativeWorkspaceExperimentView,
  type WorkspaceExperimentEvidence, type WorkspaceSnapshot,
} from '../../src/index.js';

async function retainedIndex(indexBytes: Uint8Array, members: Record<string, Uint8Array>, runId: string): Promise<Uint8Array> {
  const snapshot: WorkspaceSnapshot = await openWorkspace(indexBytes, members);
  const identity: [string, string, number] = [snapshot.workspaceId, snapshot.projectId, snapshot.revision];
  const profiles: string[] = snapshot.catalog.runs.map(run => run.profile);
  const evidence: WorkspaceExperimentEvidence = snapshot.resolve(runId);
  const recordPayloads: string[] = snapshot.records('example.report.v1', { offset: 1, limit: 2 })
    .map(record => record.payload_json);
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
  void metrics;
  void samples;
}
