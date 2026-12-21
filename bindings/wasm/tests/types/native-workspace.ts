import {
  nativeWorkspace, nativeWorkspaceCapabilities, openWorkspaceExperiment, type NativeWorkspaceResponse,
  type NativeWorkspaceExperiment, type NativeWorkspaceExperimentView,
  type WorkspaceExperimentEvidence, type WorkspaceSnapshot,
} from '../../src/index.js';

function retainedIndex(snapshot: WorkspaceSnapshot, runId: string): Uint8Array {
  const evidence: WorkspaceExperimentEvidence = snapshot.resolve(runId);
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
