// nirs4all for JavaScript: the functions of every language, which ask Core. On a page, Core is compiled to
// WebAssembly; in Node.js, it is the program of Core.
import { executionProfilesData } from './capability-profiles.js';

export { useWasm } from './core.js';
export {
  dataset, rows, datasetSummary, signalType, bands, x, xRows, y, metadata, metadataNumeric, getTag, setTag, setFolds,
  declare, addMetadata, addMetadataColumn, updateMetadata, addTargets, addSamples, augmentSamples,
} from './dataset.js';
export { operator, expandRecipe, generateVariants, getKeywordRegistry, pipelineColumns } from './recipe.js';
export {
  session, diagnostics, run, runMultimodal, predict, transform, retrain, results, model, explain, exportModel as export, loadModel, loadSession,
  inspectN4a, trainedOn, trainingColumns, scoringTargets, nativeJSON, getActiveWorkspace, setActiveWorkspace,
} from './model.js';
export {
  calibrate, calibratePredictions, applyCalibration, predictCalibrated, conformalMetrics, robustness, robustnessReport, robustnessRows, changeSpectra,
  saveWorkspaceCalibratedResult, loadWorkspaceCalibratedResult, saveWorkspaceRobustnessReport, loadWorkspaceRobustnessReport,
} from './audit.js';
export { workspace, createWorkspace, openWorkspace, importWorkspace, saveExperiment, openExperiment } from './workspace.js';
export {
  command, chart, resolvePythonRuntime, resolveRRuntime, preparePythonRuntime, prepareRRuntime, bindTrainingRuntimes, restoreRuntimes,
} from './commands.js';
export { controller } from './host.js';

// The parts that the products read, until each one asks Core by the functions above.
export { upstreams, loadMethodsWasm, methodsWasm, loadDagMlWasm, loadDagMlDataWasm, loadDatasetsWasm, loadDataIoWasm } from './upstreams.js';
export { loadPipelineDefinition, portableClassNames } from './definitions.js';
export { loadArchiveV2Native, readPortableArchiveV2, inspectMethodsArchiveV2Predictors, replayMethodsArchiveV2 } from './archive-v2.js';
export { createDagMlModelManifest, createDagMlNodeResult, createJsEstimatorController, createAsyncJsEstimatorController } from './js-estimator-controller.js';
export { N4aContainer, openN4aContainer, writeN4aContainer, writeN4aStream, inspectN4aBytes, produceN4aNative, predictN4aNative, retrainN4aNative } from './n4a.js';
export { inspectN4aContainer, N4aInspectionSession } from './n4a-inspection.js';
export { writeOnnxLinear, inspectOnnxLinear, predictOnnxLinear } from './onnx-linear.js';

/** What each language can do, for a product that shows it. */
export const capabilityManifest = () => structuredClone({
  schema: 'nirs4all-core.capabilities.v1', aggregate: 'nirs4all-core',
  runtimeSurfaces: executionProfilesData.runtime_surfaces, executionProfiles: executionProfilesData,
});
