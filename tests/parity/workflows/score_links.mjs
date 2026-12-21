import { pathToFileURL } from 'node:url';

const { openWorkspaceExperiment } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
const [project, runId, revision] = process.argv.slice(2);
const experiment = await openWorkspaceExperiment(project, runId, { expectedRevision: Number(revision) });
process.stdout.write(experiment.toNativeJSON());
