// Exact native snapshot inventory with native experiment semantic gates.
import { experimentMemberPaths, openExperiment } from './result-view.js';
import { loadArchiveV2Native } from './archive-v2.js';

const decoder = new TextDecoder('utf-8', { fatal: true });
const EXPERIMENT = 'nirs4all.experiment.v2';
const MEMBER = /^(experiment\.json|model\.n4a|host_state|results\/(manifest\.json|score_set\.json|predictions\.parquet))$/u;
const digestPattern = /^[a-f0-9]{64}$/u;

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isDigest(value) {
  return typeof value === 'string' && value.length === 64 && digestPattern.test(value);
}

function isPortableExperiment(record) {
  return record.profile === EXPERIMENT && !Object.hasOwn(record, 'host_refit');
}

function matchesHostRequirement(declared, retained) {
  return isObject(declared) && isObject(retained)
    && Object.keys(declared).length === 3 && Object.keys(retained).length === 3
    && ['node', 'runtime'].every(key => typeof declared[key] === 'string'
      && !!declared[key] && declared[key] === retained[key])
    && isDigest(declared.lock_sha256) && declared.lock_sha256 === retained.lock_sha256;
}

function matchesHostRefit(declared, retained) {
  const fields = ['codec', 'sha256', 'controller_id', 'controller_version'];
  return isObject(declared) && isObject(retained)
    && Object.keys(declared).length === 5 && Object.keys(retained).length === 5
    && fields.every(key => typeof declared[key] === 'string' && declared[key] && declared[key] === retained[key])
    && matchesHostRequirement(declared.requirement, retained.requirement) && isDigest(declared.sha256);
}

function matchesNamedHostRefit(declared, record, view) {
  const retained = record.host_refit;
  const identifier = value => typeof value === 'string' && value.length > 0 && !/[^A-Za-z0-9._:-]/u.test(value);
  if (!isObject(declared) || !isObject(retained)
      || Object.keys(declared).length !== 3 || Object.keys(retained).length !== 3
      || !identifier(declared.codec) || declared.codec !== retained.codec
      || !isDigest(declared.sha256) || declared.sha256 !== retained.sha256
      || !Array.isArray(declared.outputs) || !Array.isArray(retained.outputs)
      || declared.outputs.length < 2 || declared.outputs.length !== retained.outputs.length) return false;

  const outputKey = (node, port, variant) => JSON.stringify([node, port, variant]);
  const reportKey = (report) => JSON.stringify([report.producer_node, report.producer_port,
    report.variant_id, report.partition]);
  const reports = new Set(
    ['final', 'test'].flatMap(partition => view.compare({ partition }))
      .filter(report => report.fold_id == null && report.level === 'sample').map(reportKey),
  );
  const measured = new Set();
  for (const row of view.predictions({ foldId: 'final' })) {
    if (row.arrays_present !== true || (row.partition !== 'train' && row.partition !== 'test')) continue;
    const link = row.score_links?.[row.partition];
    const report = link?.report;
    if (link?.purpose !== 'measurement' || !isObject(report)
        || report.partition !== (row.partition === 'train' ? 'final' : 'test')
        || report.fold_id != null || report.level !== 'sample'
        || report.variant_id !== row.variant_id || !reports.has(reportKey(report))) continue;
    measured.add(outputKey(report.producer_node, report.producer_port, report.variant_id));
  }

  const ids = ['output_binding_id', 'artifact_id', 'variant_id', 'producer_port', 'controller_id', 'controller_version'];
  const bindings = new Set(), artifacts = new Set(), controllers = new Map();
  let winner = false;
  for (const [i, output] of declared.outputs.entries()) {
    const summary = retained.outputs[i];
    if (!isObject(output) || !isObject(summary)
        || Object.keys(output).length !== 7 || Object.keys(summary).length !== 7
        || !ids.every(key => identifier(output[key]) && output[key] === summary[key])
        || !matchesHostRequirement(output.requirement, summary.requirement)
        || !identifier(output.requirement.node) || !identifier(output.requirement.runtime)
        || bindings.has(output.output_binding_id) || artifacts.has(output.artifact_id)
        || !measured.delete(outputKey(output.requirement.node, output.producer_port, output.variant_id))) return false;
    bindings.add(output.output_binding_id);
    artifacts.add(output.artifact_id);
    const previous = controllers.get(output.requirement.node);
    if (previous && (previous.controller_id !== output.controller_id
        || previous.controller_version !== output.controller_version
        || !matchesHostRequirement(previous.requirement, output.requirement))) return false;
    controllers.set(output.requirement.node, output);
    if (output.variant_id === view.winnerVariantId) winner = true;
  }
  if (!winner || !isObject(record.controllers) || Object.keys(record.controllers).length !== controllers.size
      || !Array.isArray(record.requirements) || record.requirements.length !== controllers.size) return false;
  const nodes = [...controllers.keys()].sort();
  return nodes.every((node, i) => {
    const output = controllers.get(node);
    const controller = record.controllers[node];
    return isObject(controller) && Object.keys(controller).length === 2
      && controller.controller_id === output.controller_id && controller.controller_version === output.controller_version
      && matchesHostRequirement(output.requirement, record.requirements[i]);
  });
}

async function openSnapshotExperiment(record, inventory) {
  if (!isObject(record.members) || !Object.hasOwn(record.members, 'experiment.json')
      || record.members['experiment.json']?.sha256 !== record.sha256) {
    throw new TypeError('Invalid workspace experiment inventory');
  }
  const subset = Object.create(null);
  const descriptors = Object.create(null);
  for (const [name, reference] of Object.entries(record.members)) {
    const digest = reference?.sha256;
    if (!isDigest(digest) || !Object.hasOwn(inventory, `objects/${digest}`)) {
      throw new TypeError(`Invalid workspace experiment member reference: ${name}`);
    }
    const bytes = inventory[`objects/${digest}`];
    subset[name] = bytes;
    descriptors[name] = Object.freeze({ sha256: digest, byteLength: bytes.byteLength });
  }
  const host = Object.hasOwn(record, 'host_refit');
  const resultMembers = { ...subset };
  if (host) {
    if (JSON.parse(decoder.decode(subset['experiment.json'])).model_archive !== null
        || !Object.hasOwn(subset, 'host_state') || Object.hasOwn(subset, 'model.n4a')) {
      throw new TypeError('Invalid workspace host experiment inventory');
    }
    delete resultMembers.host_state;
  }
  const view = await openExperiment(subset['experiment.json'], resultMembers);
  const manifest = JSON.parse(decoder.decode(subset['results/manifest.json']));
  const unmeasured = Object.hasOwn(manifest, 'refit_lineage');
  const lineage = manifest.refit_lineage;
  const hostLevel = unmeasured
    ? 'native_results_and_unmeasured_host_refit'
    : 'native_results_and_opaque_host_bytes';
  if (host !== Object.hasOwn(manifest, 'host_refit') || (host && (
    !(isObject(manifest.host_refit) && Object.hasOwn(manifest.host_refit, 'outputs')
      ? !unmeasured && ['dag-ml.score-links.v1', 'dag-ml.score-links.v2', 'dag-ml.score-links.v3'].includes(manifest.score_links)
        && matchesNamedHostRefit(manifest.host_refit, record, view)
      : matchesHostRefit(manifest.host_refit, record.host_refit))
    || (unmeasured && (!isObject(lineage) || lineage.schema !== 'dag-ml.refit-lineage.v1'
      || lineage.phase !== 'REFIT' || lineage.variant_id !== view.winnerVariantId
      || lineage.node_id !== record.host_refit.requirement.node
      || lineage.controller_id !== record.host_refit.controller_id
      || lineage.controller_version !== record.host_refit.controller_version))
    || descriptors.host_state.sha256 !== record.host_refit.sha256
    || record.validation_level !== hostLevel
  ))) throw new TypeError('Workspace host refit differs from experiment');
  const paths = experimentMemberPaths(view);
  if (host) paths.push('host_state');
  if (paths.length !== Object.keys(subset).length || paths.some(name => !Object.hasOwn(subset, name))) {
    throw new TypeError('Invalid workspace experiment inventory');
  }
  if (view.runId !== record.run_id || view.winnerVariantId !== record.winner_variant_id
      || (host || view.modelPredictionClosure) !== record.model_retained) {
    throw new TypeError('Workspace catalog run differs from experiment');
  }
  return { view, host, subset, descriptors: Object.freeze({ ...descriptors }) };
}

const recordKey = (profile, recordId) => JSON.stringify([profile, recordId]);

function isDatasetId(value) {
  return typeof value === 'string' && value.length > 0 && !/[^A-Za-z0-9._:-]/u.test(value);
}

function recordReferenceKey(reference) {
  if (!isObject(reference) || !isDigest(reference.sha256)) throw new TypeError('Invalid workspace record reference');
  if (reference.kind === 'run' && typeof reference.run_id === 'string' && reference.run_id
      && Object.keys(reference).length === 3) {
    return JSON.stringify(['run', reference.run_id, reference.sha256]);
  }
  if (reference.kind === 'dataset' && isDatasetId(reference.dataset_id)
      && Object.keys(reference).length === 3) {
    return JSON.stringify(['dataset', reference.dataset_id, reference.sha256]);
  }
  if (reference.kind === 'record' && typeof reference.profile === 'string' && reference.profile
      && typeof reference.record_id === 'string' && reference.record_id && Object.keys(reference).length === 4) {
    return JSON.stringify(['record', reference.profile, reference.record_id, reference.sha256]);
  }
  throw new TypeError('Invalid workspace record reference');
}

/** Open exact bytes from a native workspace snapshot with no SQLite decoder. */
export async function openWorkspace(indexBytes, members) {
  if (!(indexBytes instanceof Uint8Array)) throw new TypeError('Workspace index requires bytes');
  const retainedIndex = new Uint8Array(indexBytes);
  const index = JSON.parse(decoder.decode(retainedIndex));
  if (!isObject(index) || index.schema !== 'nirs4all.native-snapshot.v1'
      || typeof index.workspace_id !== 'string' || !index.workspace_id
      || typeof index.project_id !== 'string' || !index.project_id
      || !Number.isSafeInteger(index.revision) || index.revision < 0
      || !isObject(index.catalog) || !Array.isArray(index.catalog.runs)
      || (Object.hasOwn(index.catalog, 'experiment_variants') && !Array.isArray(index.catalog.experiment_variants))
      || (Object.hasOwn(index.catalog, 'removed_runs') && !Array.isArray(index.catalog.removed_runs))
      || (Object.hasOwn(index.catalog, 'records') && !Array.isArray(index.catalog.records))
      || (Object.hasOwn(index.catalog, 'datasets') && !Array.isArray(index.catalog.datasets))
      || !isObject(index.files) || !Object.hasOwn(index.files, 'catalog.sqlite')) {
    throw new TypeError('Unsupported native workspace snapshot');
  }

  const files = Object.entries(index.files);
  if (!isObject(members) || Object.keys(members).some(name => !Object.hasOwn(index.files, name))) {
    throw new TypeError('Workspace inventory includes unlisted members');
  }
  const inventory = Object.create(null);
  for (const [path, digest] of files) {
    if (path !== 'catalog.sqlite' && !/^objects\/[a-f0-9]{64}$/u.test(path)) {
      throw new TypeError('Invalid workspace member path');
    }
    if (!isDigest(digest)
        || (path !== 'catalog.sqlite' && path !== `objects/${digest}`)) {
      throw new TypeError('Invalid workspace member digest');
    }
    if (!Object.hasOwn(members, path) || !(members[path] instanceof Uint8Array)) {
      throw new TypeError(`Missing workspace member bytes: ${path}`);
    }
    // Hash retained bytes, including when a host mutates its buffers during
    // asynchronous WASM initialization.
    inventory[path] = new Uint8Array(members[path]);
  }
  const native = await loadArchiveV2Native();
  for (const [path, digest] of files) {
    if (native.sha256_bytes(inventory[path]) !== digest) throw new TypeError(`Workspace member integrity mismatch: ${path}`);
  }

  const records = new Map();
  for (const record of index.catalog.runs) {
    if (!isObject(record) || typeof record.run_id !== 'string' || !record.run_id
        || typeof record.profile !== 'string' || !record.profile) throw new TypeError('Invalid workspace run record');
    if (records.has(record.run_id)) throw new TypeError(`Ambiguous workspace run: ${record.run_id}`);
    records.set(record.run_id, record);
  }
  const variants = new Map();
  for (const variant of index.catalog.experiment_variants ?? []) {
    const primary = isObject(variant) && records.get(variant.run_id);
    if (!primary || !isPortableExperiment(primary) || !isPortableExperiment(variant)) {
      throw new TypeError('Invalid workspace experiment variant');
    }
    if (variants.has(variant.run_id)) throw new TypeError(`Ambiguous workspace experiment: ${variant.run_id}`);
    variants.set(variant.run_id, variant);
  }

  const unavailable = new Map();
  const experiments = new Map();
  for (const [runId, record] of records) {
    if (record.profile !== EXPERIMENT) {
      unavailable.set(runId, `Unsupported workspace experiment profile for run: ${runId} (${record.profile})`);
      continue;
    }
    const later = Object.keys(record.members ?? {}).find(name => !MEMBER.test(name));
    if (later !== undefined) {
      unavailable.set(runId, `Unsupported workspace experiment member for run: ${runId} (${later})`);
      continue;
    }
    const primary = await openSnapshotExperiment(record, inventory);
    const variant = variants.get(runId);
    if (!variant) {
      experiments.set(runId, primary);
      continue;
    }
    const alternate = await openSnapshotExperiment(variant, inventory);
    if (primary.view.modelPredictionClosure === alternate.view.modelPredictionClosure) {
      throw new TypeError(`Ambiguous workspace experiment: ${runId}`);
    }
    const [withModel, withoutModel] = primary.view.modelPredictionClosure ? [primary, alternate] : [alternate, primary];
    const sameResults = experimentMemberPaths(withoutModel.view).every(name =>
      name === 'experiment.json' || withoutModel.subset[name] === withModel.subset[name]);
    if (withModel.view.runId !== withoutModel.view.runId
        || withModel.view.winnerVariantId !== withoutModel.view.winnerVariantId || !sameResults) {
      throw new TypeError(`Complementary workspace experiments disagree: ${runId}`);
    }
    experiments.set(runId, withModel);
  }

  if (unavailable.size) {
    console.warn(`The workspace holds runs of another version of nirs4all that cannot be read: ${[...unavailable.values()].join('; ')}`);
  }

  const removed = new Map();
  for (const receipt of index.catalog.removed_runs ?? []) {
    if (!isObject(receipt) || typeof receipt.run_id !== 'string' || !receipt.run_id
        || records.has(receipt.run_id) || removed.has(receipt.run_id)
        || !Number.isSafeInteger(receipt.removed_revision) || receipt.removed_revision < 1
        || receipt.removed_revision > index.revision || !isDigest(receipt.sha256)
        || (Object.hasOwn(receipt, 'variant_sha256') && !isDigest(receipt.variant_sha256))) {
      throw new TypeError('Invalid workspace removal receipt');
    }
    removed.set(receipt.run_id, receipt);
  }
  const datasets = new Map();
  for (const summary of index.catalog.datasets ?? []) {
    if (!isObject(summary) || !isDatasetId(summary.dataset_id)
        || !isDigest(summary.input_content_fingerprint)
        || (Object.hasOwn(summary, 'sha256') && !isDigest(summary.sha256))) {
      throw new TypeError('Invalid workspace dataset summary');
    }
    if (datasets.has(summary.dataset_id)) throw new TypeError('Ambiguous workspace dataset');
    datasets.set(summary.dataset_id, summary);
  }
  const hostRecords = new Map();
  for (const summary of index.catalog.records ?? []) {
    if (!isObject(summary) || typeof summary.profile !== 'string' || !summary.profile
        || typeof summary.record_id !== 'string' || !summary.record_id) {
      throw new TypeError('Invalid workspace record summary');
    }
    const key = recordKey(summary.profile, summary.record_id);
    if (hostRecords.has(key)) throw new TypeError('Ambiguous workspace record');
    hostRecords.set(key, summary);
  }

  function readHostRecord(summary) {
    const bytes = inventory[`objects/${summary.sha256}`];
    if (!isDigest(summary.sha256) || !(bytes instanceof Uint8Array)) throw new TypeError('Missing workspace record object');
    const value = JSON.parse(decoder.decode(bytes));
    const references = isObject(value) && Object.hasOwn(value, 'references') ? value.references : [];
    const declared = Object.hasOwn(summary, 'references') ? summary.references : [];
    if (!isObject(value) || value.profile !== summary.profile || value.record_id !== summary.record_id
        || typeof value.fingerprint !== 'string' || !value.fingerprint || value.fingerprint !== summary.fingerprint
        || summary.validation_level !== 'host_declared'
        || Object.keys(summary).length !== (Object.hasOwn(summary, 'references') ? 6 : 5)
        || typeof value.payload_json !== 'string' || !value.payload_json.trimStart().startsWith('{')
        || Object.keys(value).length !== (Object.hasOwn(value, 'references') ? 5 : 4)
        || !Array.isArray(references) || !Array.isArray(declared) || references.length !== declared.length
        || references.some((reference, i) => recordReferenceKey(reference) !== recordReferenceKey(declared[i]))) {
      throw new TypeError('Workspace record object differs from catalog summary');
    }
    for (const reference of references) {
      // A retired result is still part of the record's history. A compact
      // snapshot only retains the digests on the removal receipt.
      const retired = reference.kind === 'run' && removed.get(reference.run_id);
      if (retired && (retired.sha256 === reference.sha256 || retired.variant_sha256 === reference.sha256)) continue;
      let matched;
      if (reference.kind === 'run') {
        matched = [records.get(reference.run_id), variants.get(reference.run_id)].some(run => run?.sha256 === reference.sha256);
      } else if (reference.kind === 'dataset') {
        matched = datasets.get(reference.dataset_id)?.sha256 === reference.sha256;
      } else {
        matched = hostRecords.get(recordKey(reference.profile, reference.record_id))?.sha256 === reference.sha256;
      }
      if (!matched || !Object.hasOwn(inventory, `objects/${reference.sha256}`)) {
        throw new TypeError('Workspace record reference differs from catalog');
      }
    }
    return value;
  }

  let closed = false;
  function requireOpen() { if (closed) throw new Error('Workspace is closed'); }
  function lookup(runId) {
    requireOpen();
    if (unavailable.has(runId)) throw new RangeError(unavailable.get(runId));
    const experiment = experiments.get(runId);
    if (!experiment) throw new RangeError('Unknown run');
    return experiment;
  }
  return Object.freeze({
    validationLevel: 'hashed_native_snapshot_and_native_experiments',
    workspaceId: index.workspace_id,
    projectId: index.project_id,
    revision: index.revision,
    get catalog() { requireOpen(); return structuredClone(index.catalog); },
    get closed() { return closed; },
    close() { closed = true; },
    runs() { requireOpen(); return [...experiments].map(([runId, { view }]) => ({ runId,
      winnerVariantId: view.winnerVariantId, variantIds: [...view.variantIds] })); },
    compare(runId, query) { return lookup(runId).view.compare(query); },
    predictions(runId, query) { return lookup(runId).view.predictions(query); },
    async predictMethods(runId, data, options) {
      const { view, host } = lookup(runId);
      if (host) throw new Error('host_runtime_required');
      return view.predictMethods(data, options);
    },
    record(profile, recordId) {
      requireOpen();
      if (typeof profile !== 'string' || !profile || typeof recordId !== 'string' || !recordId) {
        throw new TypeError('Workspace record lookup requires a profile and record ID');
      }
      const summary = hostRecords.get(recordKey(profile, recordId));
      if (!summary) return null;
      return readHostRecord(summary);
    },
    records(profile, options = {}) {
      requireOpen();
      if (typeof profile !== 'string' || !profile) throw new TypeError('Workspace record lookup requires a profile');
      if (!isObject(options)) throw new TypeError('Workspace record page requires options');
      const { offset = 0, limit } = options;
      if (!Number.isSafeInteger(offset) || offset < 0
          || (limit !== undefined && (!Number.isSafeInteger(limit) || limit < 0))) {
        throw new RangeError('Workspace record offset and limit must be nonnegative safe integers');
      }
      const page = [];
      const summaries = index.catalog.records ?? [];
      let skip = offset;
      // Core publishes catalog entries in ascending revision order.
      for (let i = summaries.length - 1; i >= 0 && page.length !== limit; i--) {
        const summary = summaries[i];
        if (summary.profile !== profile) continue;
        if (skip > 0) { skip--; continue; }
        page.push(readHostRecord(summary));
      }
      return page;
    },
    resolve(runId) {
      const { view, host, subset, descriptors } = lookup(runId);
      return Object.freeze({
        runId, winnerVariantId: view.winnerVariantId,
        sha256: descriptors['experiment.json'].sha256, modelRetained: host || view.modelPredictionClosure,
        portableModelRetained: view.modelPredictionClosure, members: descriptors,
        read(name) {
          requireOpen();
          if (name === 'model.n4a' && !view.modelPredictionClosure) throw new RangeError('Model not retained');
          if (typeof name !== 'string' || !Object.hasOwn(descriptors, name)) throw new RangeError('Unknown experiment member');
          return new Uint8Array(subset[name]);
        },
      });
    },
    export() { requireOpen(); return { indexBytes: new Uint8Array(retainedIndex), members: Object.fromEntries(Object.entries(inventory).map(([path, value]) => [path, new Uint8Array(value)])) }; },
  });
}
