// The reader of a recipe that nirs4all-web still uses. Core reads the recipes of `run` by itself.
import { parse as parseYaml } from 'yaml';
import { methodsWasm } from './upstreams.js';

const methodIdOf = (name) => (typeof name === 'string' && name.startsWith('n4m:') ? name.slice(4) : null);

/** Whether Methods has the class of an `n4m:<method id>`. */
function resolves(name, methods) {
  if (methodIdOf(name) === null || typeof methods?.methodClass !== 'function') return false;
  try { return Boolean(methods.methodClass(methodIdOf(name))); } catch { return false; }
}

const loaded = () => { try { return methodsWasm(); } catch { return null; } };
const clone = (value) => (value == null ? value : JSON.parse(JSON.stringify(value)));

export function loadPipelineDefinition(source, options = {}) {
  const data = typeof source === 'string' ? parsePipelineText(source) : clone(source);
  const normalized = normalizePipelineRoot(data);
  const pipeline = normalized.pipeline;
  if (!Array.isArray(pipeline)) {
    throw new Error("Pipeline definition key 'pipeline' or 'steps' must contain an array of steps.");
  }

  const definition = {
    name: String(normalized.name || 'pipeline'),
    description: String(normalized.description || ''),
    pipeline: stripComments(pipeline),
  };
  if (Number.isInteger(normalized.random_state)) {
    definition.random_state = normalized.random_state;
  }

  // "n4m:<method id>" tokens resolve through the loaded Methods manifest.
  // Legacy runner class aliases are refused; no recipe conversion is performed.
  const methods = options.methods ?? loaded();
  const classes = portableClassNames(definition);
  const unsupported = classes.filter((name) => !resolves(name, methods));
  if (unsupported.length > 0) {
    const hint = !methods && unsupported.some((name) => methodIdOf(name) !== null)
      ? ' (n4m:<method id> steps resolve through the Methods manifest: await loadMethodsWasm() or pass {methods})'
      : '';
    throw new Error(
      `Pipeline uses operators outside the current nirs4all-core portable subset: ${[...new Set(unsupported)].join(', ')}${hint}`,
    );
  }

  return definition;
}

/** Class names occurring in the supplied definition, not a supported-operator list. */
export function portableClassNames(definition) {
  const root = definition && Array.isArray(definition.pipeline) ? definition.pipeline : definition;
  const classes = [];
  collectClasses(root, classes);
  return classes;
}

function parsePipelineText(text) {
  // The YAML 1.2 reader also checks decoded JSON keys before object creation.
  return parseYaml(text, { uniqueKeys: true });
}

function normalizePipelineRoot(data) {
  if (Array.isArray(data)) {
    return { pipeline: data };
  }
  if (!data || typeof data !== 'object') {
    throw new TypeError("Pipeline definition must be an array or an object with a 'pipeline'/'steps' key.");
  }
  if (data.pipeline !== undefined) {
    return data;
  }
  if (data.steps !== undefined) {
    return { ...data, pipeline: data.steps };
  }
  throw new Error("Invalid pipeline definition format. Expected an array or an object with a 'pipeline' or 'steps' key.");
}

function stripComments(value) {
  if (Array.isArray(value)) {
    return value.filter((item) => !isCommentStep(item)).map(stripComments);
  }
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value)
        .filter(([key]) => key !== '_comment')
        .map(([key, item]) => [key, stripComments(item)]),
    );
  }
  return value;
}

function isCommentStep(value) {
  return value && typeof value === 'object' && !Array.isArray(value) && Object.keys(value).length === 1 && value._comment !== undefined;
}

function collectClasses(value, output) {
  if (Array.isArray(value)) {
    for (const item of value) {
      if (methodIdOf(item) !== null) {
        output.push(item);
      }
      collectClasses(item, output);
    }
    return;
  }
  if (value && typeof value === 'object') {
    if (typeof value.class === 'string') {
      output.push(value.class);
    }
    for (const item of Object.values(value)) {
      collectClasses(item, output);
    }
  }
}
