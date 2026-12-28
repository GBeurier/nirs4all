// Both real WASM hosts run the same actions, fit traps and refusal probes.
export async function exchange(job, { methods, actions, load_archive_v2_native, read, writeArchive }) {
  const { inspect_n4a_bytes, predict_n4a_native, produce_n4a_native, retrain_n4a_native } = actions;
  const text = path => new TextDecoder('utf-8', { fatal: true }).decode(read(path));

  const runtime = { methods };

  // Replay must never fit: any native FIT entry point aborts the call.
  async function noFit(action) {
    const native = methods.getModule(), ccall = native.ccall;
    native.ccall = function guarded(name, ...rest) {
      if (name.includes('_fit')) throw new Error('Native FIT forbidden in replay');
      return ccall.call(this, name, ...rest);
    };
    try { return await action(); } finally { native.ccall = ccall; }
  }

  async function refusal(action) {
    try { await action(); } catch (error) { return { refused: true, message: String(error?.message ?? error) }; }
    return { refused: false, message: '' };
  }

  const commands = {
    async produce(job) {
      const result = await produce_n4a_native(read(job.record), { ...runtime, source_id: job.source_id,
        recipe: text(job.recipe), run_id: job.run_id, container_id: job.container_id });
      const inspected = await inspect_n4a_bytes(result.archive_bytes);
      writeArchive(result.archive_bytes);
      return { outcome: result.view.training.outcome, source_id: result.view.training.source_id,
        containerSha256: result.view.receipt.container_sha256, inspectedContainerSha256: inspected.receipt.container_sha256,
        inspectedRequestFingerprint: inspected.training.outcome.training_request_fingerprint };
    },
    async retrain(job) {
      const result = await retrain_n4a_native(read(job.archive), read(job.record), { ...runtime, run_id: job.run_id, container_id: job.container_id, mode: job.mode });
      writeArchive(result.archive_bytes);
      return { outcome: result.view.training.outcome, source_id: result.view.training.source_id, containerSha256: result.view.receipt.container_sha256 };
    },
    async predict(job) {
      const archive = read(job.archive), cases = [];
      for (const item of job.cases) {
        const prediction = await noFit(() => predict_n4a_native(archive, { ...runtime, record: item.record ? read(item.record) : undefined,
          entrypoint: item.entrypoint, source_id: job.source_id, partition: item.partition }));
        cases.push({ name: item.name, ...prediction });
      }
      // Y is unreachable: the native plan has no target accessor.
      const native = await load_archive_v2_native();
      const planMembers = Object.getOwnPropertyNames(native.N4aPredictPlan.prototype);
      return { cases, planMembers };
    },
    async boundaries(job) {
      const archive = read(job.archive), train = JSON.parse(text(job.trainRecord));
      const recipe = JSON.parse(text(job.recipe));
      const encode = (value) => new TextEncoder().encode(JSON.stringify(value));
      const produce = (record, changed = recipe) => () => produce_n4a_native(encode(record), { ...runtime, source_id: job.source_id, recipe: changed });
      const out = {};

      // A record mixing train and test partitions is supported: the training
      // cohort is its train rows and the test rows are prediction-only. The Rust
      // gate covers it positively through the `produce` and `predict` commands.

      const classifier = structuredClone(recipe);
      classifier.steps = [{ method_id: 'models.classification.pls_lda', role: 'classifier', params: { n_components: 1 } }];
      classifier.candidates = [{}];
      out.classifier = await refusal(produce(train, classifier));

      const indexed = structuredClone(recipe);
      indexed.steps.at(-1).params.native_target_index = 1;
      out.nativeTargetIndex = await refusal(produce(train, indexed));

      const masked = structuredClone(train);
      const [rows, targets] = masked.dataset.y.shape;
      masked.schema = 'nirs4all.dataset.v2'; masked.schema_version = 2;
      masked.dataset.target_mask = { dtype: 'bool', shape: [rows, targets],
        values: Array.from({ length: rows }, (_, row) => Array.from({ length: targets }, (_, col) => !(row === 0 && col === 1))) };
      out.partialTargetMask = await refusal(produce(masked));

      const changed = JSON.parse(text(job.externalRecord));
      changed.dataset.sources[0].axis_units = { wavelength: 'changed' };
      out.schemaChange = await refusal(() => predict_n4a_native(archive, { ...runtime, record: encode(changed),
        entrypoint: 'predict-external', source_id: job.source_id }));
      return out;
    },
  };

  if (typeof commands[job.command] !== 'function') throw new Error(`Unknown exchange command '${job.command}'`);
  return commands[job.command](job);
}
