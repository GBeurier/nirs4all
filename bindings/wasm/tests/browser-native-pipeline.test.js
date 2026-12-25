import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import test from 'node:test';
import {runBrowserPipeline,loadBrowserPipeline} from '../src/browser-native-pipeline.js';
const paths = ['NIRS4ALL_METHODS_JS','NIRS4ALL_IO_JS','NIRS4ALL_DAG_JS','NIRS4ALL_ESTIMATOR_ADAPTER_JS'];
const qualified = paths.every(key => process.env[key]);
async function dependencies() {
  const [methods,io,dagMl,estimatorAdapter] = await Promise.all(paths.map(key=>import(pathToFileURL(process.env[key]))));
  await dagMl.default({module_or_path:await readFile(new URL('dag_ml_wasm_bg.wasm',pathToFileURL(process.env.NIRS4ALL_DAG_JS)))});
  await methods.loadModule();return {methods,io,dagMl,estimatorAdapter};
}
const X=Array.from({length:12},(_,i)=>Array.from({length:7},(_,j)=>Math.sin(i+j*.4)+i*.3+j*.2));
const pipeline={steps:[{method_id:'preprocessing.scaling.standard_scale',role:'transformer',params:{}},{method_id:'models.regularized.ridge',role:'regressor',params:{}}],candidates:[{alpha:.1},{alpha:1}]};
test('WASM role nodes retain one N4ME each; grouped multi-target replay cannot fit', {skip:!qualified}, async()=>{
  const options={...await dependencies(),pipeline};
  const y=X.map(row=>[row[0]*2-row[2]+.7,row[1]*-.5+row[4]*.3]);
  const input=options.io.Dataset.fromSources({spectra:X},{sampleIds:X.map((_,i)=>`id-${i}`),y,targetNames:['a','b'],groups:X.map((_,i)=>`group-${Math.floor(i/2)}`),foldIds:X.map((_,i)=>`fold-${Math.floor(i/2)%3}`)});
  const model=await runBrowserPipeline(input.toJSON(),options);
  assert.equal(model.outcome.execution_bundle.refit_artifacts.length,2);
  assert.equal(model.outcome.effective_plan.variants.length,2);
  assert.equal(model.outcome.effective_plan.fold_set.folds.length,3);
  for(const fold of model.outcome.effective_plan.fold_set.folds) {
    const group=id=>Math.floor(Number(id.split('-')[1])/2);
    assert.ok(fold.train_sample_ids.every(id=>!fold.validation_sample_ids.some(other=>group(id)===group(other))));
  }
  const inference=options.io.Dataset.fromSources({spectra:X.slice(0,3)},{sampleIds:['new:0','new:1','new:2'],targetNames:['a','b'],partitions:['predict','predict','predict']});
  const native=options.methods.getModule(), original=native.ccall;
  native.ccall=function(name,...args){if(name.includes('_fit'))throw Error('Native FIT forbidden in replay');return original.call(this,name,...args);};
  try {
    const restored=await loadBrowserPipeline(model.export(),options), out=await restored.predict(inference.toJSON(),options);
    assert.ok(out.lineage.every(row=>row.phase==='PREDICT'));
    assert.deepEqual(out.outputs[0].predictions[0].sample_ids,['new:0','new:1','new:2']);
    assert.ok(out.outputs[0].predictions[0].values.every(row=>row.length===2&&row.every(Number.isFinite)));
    const bad=inference.toJSON();bad.dataset.sources[0].axis_units.wavelength='changed';
    await assert.rejects(restored.predict(bad,options),/schema differs/);
    await assert.rejects(runBrowserPipeline(input.toJSON(),{...options,pipeline:{...pipeline,candidates:[{alpha:'1'}]}}),/invalid or missing parameter|parameter type/);
    const oversized=structuredClone(pipeline);oversized.steps[1].method_id='models.pls.pls_regression';oversized.steps[1].params.n_components=Number.MAX_SAFE_INTEGER+1;oversized.candidates=[{}];
    await assert.rejects(runBrowserPipeline(input.toJSON(),{...options,pipeline:oversized}),/invalid or missing parameter|parameter type|method\/role/);
    const unsafe=structuredClone(pipeline);unsafe.steps[0].params.with_mean='yes';
    await assert.rejects(runBrowserPipeline(input.toJSON(),{...options,pipeline:unsafe}),/invalid or missing parameter|parameter type/);
  }finally{native.ccall=original;}
});
test('a choice that cannot be fitted is left out with a warning', {skip:!qualified}, async t=>{
  const options={...await dependencies(),pipeline:{steps:[{method_id:'models.pls.pls_regression',role:'regressor',params:{}}],candidates:[{n_components:2},{n_components:8}]}};
  const input=options.io.Dataset.fromSources({spectra:X},{sampleIds:X.map((_,i)=>`id-${i}`),y:X.map(row=>row[0]*2-row[2])});
  const {mock}=t.mock.method(console,'warn',()=>{});
  const model=await runBrowserPipeline(input.toJSON(),options);
  const {score_set:scores,selected_variant_id:selected}=model.outcome;
  assert.equal(scores.failed_variants.length,1);
  assert.match(scores.failed_variants[0].error,/got 8, fold /);
  assert.notEqual(selected,scores.failed_variants[0].variant_id);
  assert.match(mock.calls.map(call=>call.arguments[0]).join('\n'),/1 of 2 variants failed/);
});
test('PLS-LDA classification uses native labels through CV/refit/replay', {skip:!qualified}, async()=>{
  const options={...await dependencies(),pipeline:{steps:[{method_id:'models.classification.pls_lda',role:'classifier',params:{n_components:1}}],candidates:[{}]}};
  const input=options.io.Dataset.fromSources({spectra:X},{sampleIds:X.map((_,i)=>`id-${i}`),y:X.map((_,i)=>Math.floor(i/2)%2),taskType:'classification',targetNames:['class']});
  const unsafeLabels=options.io.Dataset.fromSources({spectra:X},{sampleIds:X.map((_,i)=>`id-${i}`),y:X.map((_,i)=>i%2 ? 16777217 : 0),taskType:'classification',targetNames:['class']});
  const fit=options.methods.NativeEstimator.prototype.fit;
  options.methods.NativeEstimator.prototype.fit=()=>{throw Error('FIT before label validation');};
  try {await assert.rejects(runBrowserPipeline(unsafeLabels.toJSON(),options),/exactly representable/);} finally {options.methods.NativeEstimator.prototype.fit=fit;}
  const model=await runBrowserPipeline(input.toJSON(),options);
  const input2=options.io.Dataset.fromSources({spectra:X.slice(0,3)},{sampleIds:['new:0','new:1','new:2'],partitions:['predict','predict','predict'],targetNames:['class']});
  const original=options.methods.NativeEstimator.prototype.fit;
  options.methods.NativeEstimator.prototype.fit=()=>{throw Error('Classifier replay FIT');};
  try {
    const out=await (await loadBrowserPipeline(model.export(),options)).predict(input2.toJSON(),options);
    assert.equal(out.outputs[0].binding.prediction_kind,'class_label');
    assert.ok(out.outputs[0].predictions[0].values.flat().every(label=>[0,1].includes(label)));
    assert.ok(out.lineage.every(row=>row.phase==='PREDICT'));
  }finally{options.methods.NativeEstimator.prototype.fit=original;}
});
test('Train-scope augmentation receives the IO axis and reports DAG-ML receipts', {skip:!qualified}, async()=>{
  const deps=await dependencies();
  const y=X.map(row=>[row[0]*2-row[2]+.7]);
  const input=deps.io.Dataset.fromSources({spectra:X},{sampleIds:X.map((_,i)=>`id-${i}`),y,targetNames:['a'],
    axisCoordinates:{spectra:{wavelength:X[0].map((_,j)=>1100+j*2)}},axisUnits:{spectra:{wavelength:'nm'}}}).toJSON();
  const ridge=augmentation=>({steps:[{...augmentation,role:'augmenter',
    augmentation_policy:{sample_scope:'train_only',feature_scope:'none'},
    ...(augmentation.method_id.includes('edge_')?{fit_inputs:{axis:{source:true,unit:'nm'}}}:{})},
    {method_id:'models.regularized.ridge',role:'regressor',params:{}}],candidates:[{alpha:1}]});
  const receipts=[];
  const mixed=await runBrowserPipeline(input,{...deps,folds:3,pipeline:ridge({method_id:'augmentation.mixup.local_mixup',params:{alpha:.65,k_neighbors:2,seed:3}}),
    onTrainingAugmentation:receipt=>receipts.push(receipt)});
  assert.deepEqual(receipts.map(r=>r.phase),['FIT_CV','FIT_CV','FIT_CV','REFIT']);
  for(const r of receipts){
    assert.equal(r.methodId,'augmentation.mixup.local_mixup');
    assert.ok(r.evaluationIds.every(id=>!r.calibrationIds.includes(id)));
    assert.equal(r.spectra.length,r.calibrationIds.length);
    assert.ok(r.spectra.every(row=>row.length===7)&&r.targets.every(row=>row.length===1));
    assert.ok(r.parentIds.every(parents=>parents.length===2&&parents.every(id=>r.calibrationIds.includes(id))));
  }
  assert.equal(receipts.at(-1).calibrationIds.length,12);
  assert.equal(mixed.outcome.execution_bundle.refit_artifacts.length,1);
  const axisReceipts=[];
  await runBrowserPipeline(input,{...deps,pipeline:ridge({method_id:'augmentation.edge_artifacts.edge_curvature',params:{seed:5}}),
    onTrainingAugmentation:receipt=>axisReceipts.push(receipt)});
  assert.equal(axisReceipts.at(-1).phase,'REFIT');
  const noAxis=deps.io.Dataset.fromSources({spectra:X},{sampleIds:X.map((_,i)=>`id-${i}`),y,targetNames:['a']}).toJSON();
  await assert.rejects(runBrowserPipeline(noAxis,{...deps,pipeline:ridge({method_id:'augmentation.edge_artifacts.edge_curvature',params:{seed:5}})}),
    /missing source axis/);
});

test('Fold-local keyed weights preserve binary64 input and reject missing identities', {skip:!qualified}, async()=>{
  const deps=await dependencies();
  const ids=X.map((_,i)=>'s'+i);
  const y=X.map(row=>[row[0]*2-row[2]+.7]);
  const input=deps.io.Dataset.fromSources({spectra:X},{sampleIds:ids,y,targetNames:['response']}).toJSON();
  const method_id='models.regularized.weighted_pls';
  const pipeline={steps:[{method_id,role:'regressor',params:{n_components:1},
    fit_inputs:{sample_weight:{metadata:'weight'}}}],candidates:[{}]};
  const weights=ids.map((_,i)=>1+i%3);
  const weight=Object.fromEntries(ids.map((id,i)=>[id,weights[i]]).reverse());
  const options={...deps,pipeline,operands:{metadata:{weight}}};
  const trained=await runBrowserPipeline(input,options);
  const direct=new (deps.methods.methodClass(method_id))({n_components:1});
  const dense=data=>({rows:data.length,cols:data[0].length,data:Float64Array.from(data.flat())});
  try {
    // The refit reads the rows in dataset order, although s10 sorts before s2.
    const order=ids;
    const gather=data=>order.map(id=>data[ids.indexOf(id)]);
    const fitInputs={sampleWeight:gather(weights)};
    direct.fit(dense(gather(X)),dense(gather(y)),fitInputs);
    const exact=Array.from(direct.predict(dense(gather(X))).data);
    const block=trained.outcome.outputs[0].predictions[0];
    assert.deepEqual(block.sample_ids,order);
    assert.deepEqual(block.values.flat(),exact);
    const rounded=gather(X).map(row=>row.map(Math.fround));
    direct.fit(dense(rounded),dense(gather(y).map(row=>row.map(Math.fround))),fitInputs);
    assert.notDeepEqual(Array.from(direct.predict(dense(rounded)).data),exact);
  } finally {direct.dispose();}
  delete weight.s0;
  await assert.rejects(runBrowserPipeline(input,options),/weight|metadata|s0/);
});

test('Cold retraining retains automatic CV settings but never reuses row assignments', {skip:!qualified}, async()=>{
  const deps=await dependencies();
  const rows={sampleIds:X.map((_,i)=>'id-'+i), y:X.map(row=>row[0]*2-row[2]), targetNames:['a']};
  const input=deps.io.Dataset.fromSources({spectra:X},rows).toJSON();
  const trained=await runBrowserPipeline(input,{...deps,pipeline,seed:487,folds:4});
  const restored=await loadBrowserPipeline(trained.export());
  const plan=trained.outcome.effective_plan;
  assert.equal(plan.campaign.root_seed,487);
  assert.equal(plan.fold_set.folds.length,4);
  const again=(await restored.retrain(input,deps)).outcome.effective_plan;
  assert.equal(again.campaign.root_seed,487);
  assert.deepEqual(again.fold_set,plan.fold_set);
  assert.deepEqual(again.variants,plan.variants);
  const changed=(await restored.retrain(input,{...deps,seed:0,folds:2})).outcome.effective_plan;
  assert.equal(changed.campaign.root_seed,0);
  assert.equal(changed.fold_set.folds.length,2);
  const declared=deps.io.Dataset.fromSources({spectra:X},{...rows,foldIds:X.map((_,i)=>'group-'+i%3)});
  const fixed=await restored.retrain(declared.toJSON(),deps);
  const folds=fixed.outcome.effective_plan.fold_set.folds;
  assert.equal(folds.length,3);
  for(const fold of folds) {
    assert.equal(fold.validation_sample_ids.length,4);
    assert.equal(new Set(fold.validation_sample_ids.map(id=>Number(id.slice(3))%3)).size,1);
  }
  const automatic=await (await loadBrowserPipeline(fixed.export())).retrain(input,deps);
  assert.equal(automatic.outcome.effective_plan.fold_set.folds.length,2);
});

test('A group crossing declared folds cannot reach Methods', {skip:!qualified}, async()=>{
  const deps=await dependencies();
  const input=deps.io.Dataset.fromSources({spectra:X},{sampleIds:X.map((_,i)=>'s'+i),
    y:X.map(row=>row[0]),targetNames:['y'],groups:X.map((_,i)=>'g'+Math.floor(i/2)),
    foldIds:X.map((_,i)=>'f'+Math.floor(i/2)%2)}).toJSON();
  input.fold_ids[0]='f1';
  const fit=deps.methods.NativeEstimator.prototype.fit;
  deps.methods.NativeEstimator.prototype.fit=()=>{throw Error('FIT before fold validation');};
  try {await assert.rejects(runBrowserPipeline(input,{...deps,pipeline}),/group|leak/);}
  finally {deps.methods.NativeEstimator.prototype.fit=fit;}
});

test('the folds of the dataset win over the option and an unknown option is ignored', {skip:!qualified}, async()=>{
  const options={...await dependencies(),pipeline};
  const input=options.io.Dataset.fromSources({spectra:X},{sampleIds:X.map((_,i)=>`id-${i}`),y:X.map(row=>row[0]),targetNames:['a'],foldIds:X.map((_,i)=>`fold-${i%3}`)}).toJSON();
  const model=await runBrowserPipeline(input,{...options,folds:5,fold:4});
  assert.equal(model.outcome.effective_plan.fold_set.folds.length,3);
});

test('results stay comparable with masked targets, scored on the observed cells only', {skip:!qualified}, async()=>{
  const steps=structuredClone(pipeline.steps);steps[1].params.native_target_index=1;
  const options={...await dependencies(),pipeline:{steps,candidates:pipeline.candidates}};
  const ids=X.map((_,i)=>`id-${i}`), y=X.map(row=>[row[0]*2-row[2]+.7,row[1]*-.5+row[4]*.3]);
  const mask=y.map((_,i)=>[true,i%4!==1]);
  const input=options.io.Dataset.fromSources({spectra:X},{sampleIds:ids,y,targetNames:['a','b']}).toJSON();
  input.dataset.target_mask={dtype:'bool',shape:[X.length,2],values:mask};
  const model=await runBrowserPipeline(input,options), {predictions:oof}=model.outcome.oof_averages[0];
  const errors=oof.unit_ids.map((unit,i)=>[ids.indexOf(unit.id),oof.values[i][0]]).filter(([row])=>mask[row][1]).map(([row,value])=>(value-y[row][1])**2);
  assert.equal(errors.length,X.length-3);
  const report=model.compare({partition:'validation'}).find(value=>value.isWinner&&value.fold_id==='avg');
  assert.ok(Math.abs(report.metrics.rmse-Math.sqrt(errors.reduce((sum,value)=>sum+value,0)/errors.length))<1e-9,JSON.stringify(report));
  assert.throws(()=>model.predictions(),/cannot represent masked targets/);
});
test('a classification result is labelled as classification', {skip:!qualified}, async()=>{
  const labels=X.map((_,i)=>Math.floor(i/2)%2), ids=X.map((_,i)=>`id-${i}`);
  const options={...await dependencies(),pipeline:{steps:[{method_id:'models.classification.pls_lda',role:'classifier',params:{n_components:1}}],candidates:[{}]}};
  const input=options.io.Dataset.fromSources({spectra:X},{sampleIds:ids,y:labels,taskType:'classification',targetNames:['class']});
  const rows=(await runBrowserPipeline(input.toJSON(),options)).predictions();
  assert.ok(rows.length>0&&rows.every(row=>row.task_type==='classification'));
  const [row]=rows.filter(value=>value.y_true.length>0);
  assert.deepEqual(row.y_true,row.sample_ids.map(id=>labels[ids.indexOf(id)]));
  assert.ok((await runBrowserPipeline(options.io.Dataset.fromSources({spectra:X},{sampleIds:ids,y:X.map(value=>value[0]),targetNames:['a']}).toJSON(),
    {...options,pipeline})).predictions().every(value=>value.task_type==='regression'));
});
test('a model fitted on a resampled axis predicts from its saved state', {skip:!qualified}, async()=>{
  const deps=await dependencies(), {methods,io}=deps, wavelengths=X[0].map((_,j)=>1000+10*j), y=X.map(row=>row[0]*2-row[2]+.7), query=X.slice(0,3).map(row=>row.map(value=>value+.05));
  const params={target_wavelengths:[1005,1015,1035,1055]}, matrix=rows=>({data:Float64Array.from(rows.flat()),rows:rows.length,cols:rows[0].length});
  const resampler=new (methods.methodClass('preprocessing.resampling.resampler'))(params), ridge=new (methods.methodClass('models.regularized.ridge'))({alpha:.1});
  resampler.fit(matrix(X),undefined,{axis:wavelengths});
  ridge.fit(resampler.transform(matrix(X)),matrix(y.map(value=>[value])));
  const expected=Array.from(ridge.predict(resampler.transform(matrix(query))).data);
  const input=io.Dataset.fromSources({spectra:X},{sampleIds:X.map((_,i)=>`id-${i}`),y,targetNames:['a']}).toJSON();
  const inference=io.Dataset.fromSources({spectra:query},{sampleIds:['q2','q10','q1'],targetNames:['a'],partitions:['predict','predict','predict']}).toJSON();
  for(const record of [input,inference]) Object.assign(record.dataset.sources[0],{axis_units:{wavelength:'nm'},axis_coordinates:{wavelength:wavelengths}});
  for(const axis of [{source:true,unit:'nm'},{source:true}]) {
    const steps=[{method_id:'preprocessing.resampling.resampler',role:'transformer',params,fit_inputs:{axis}},{method_id:'models.regularized.ridge',role:'regressor',params:{alpha:.1}}];
    const model=await runBrowserPipeline(input,{...deps,pipeline:{steps,candidates:[{}]}});
    const [block]=(await (await loadBrowserPipeline(model.export())).predict(inference,deps)).outputs[0].predictions;
    block.sample_ids.forEach((id,i)=>assert.equal(block.values[i][0],expected[['q2','q10','q1'].indexOf(id)]));
  }
  resampler.dispose();ridge.dispose();
});
test('rows are dealt to the requested folds in dataset order', {skip:!qualified}, async()=>{
  const options={...await dependencies(),pipeline}, ids=X.map((_,i)=>`s${(i*5)%12}`);
  const input=options.io.Dataset.fromSources({spectra:X},{sampleIds:ids,y:X.map(row=>row[0]),targetNames:['a']}).toJSON();
  for(const folds of [2,3]) {
    const {fold_set}=(await runBrowserPipeline(input,{...options,folds})).outcome.effective_plan;
    assert.deepEqual(fold_set.folds.map(fold=>[...fold.validation_sample_ids].sort()),
      Array.from({length:folds},(_,k)=>ids.filter((_,i)=>i%folds===k).sort()));
  }
});
test('the names of the samples change neither the folds nor the scores', {skip:!qualified}, async()=>{
  const options=await dependencies(), rows=30, x=Array.from({length:rows},(_,i)=>[Math.sin(i*1.7),Math.cos(i*.9),Math.sin(i*i)]);
  const y=x.map((row,i)=>2*row[0]-row[1]+.3*Math.cos(i*3.1));
  const ridge={steps:[{method_id:'models.regularized.ridge',role:'regressor',params:{alpha:.5,scale_x:false}}],candidates:[{}]};
  const scores=[];
  for(const ids of [x.map((_,i)=>`s${i}`),x.map((_,i)=>`s${(i*7)%rows}`),x.map((_,i)=>`s${String(i).padStart(2,'0')}`)]) {
    const input=options.io.Dataset.fromSources({spectra:x},{sampleIds:ids,y,targetNames:['a']}).toJSON();
    const {outcome}=await runBrowserPipeline(input,{...options,pipeline:ridge,folds:5});
    assert.deepEqual(outcome.effective_plan.fold_set.folds.map(fold=>[...fold.validation_sample_ids].sort()),
      Array.from({length:5},(_,k)=>ids.filter((_,i)=>i%5===k).sort()));
    scores.push(outcome.score_set.reports.map(({partition,fold_id,metrics})=>[partition,fold_id,metrics]));
  }
  // scikit-learn: cross_val_predict(Ridge(0.5), x, y, cv=PredefinedSplit(arange(30) % 5)).
  assert.ok(scores[0].some(([,,metrics])=>Math.abs(metrics.rmse-0.27030440716243087)<1e-12));
  assert.deepEqual(scores[1],scores[0]);
  assert.deepEqual(scores[2],scores[0]);
});
test('a model of 1.10 retrains with the defaults that it was trained with', {skip:!qualified}, async()=>{
  const options=await dependencies(), folder=new URL('../../rust/nirs4all/tests/parity/fixtures/n4a_published_1_10/',import.meta.url);
  const expected=JSON.parse(await readFile(new URL('retrained.json',folder),'utf8'));
  const stored=await loadBrowserPipeline(await readFile(new URL('robust_pls.pipeline.json',folder),'utf8'),options);
  const again=await stored.retrain(expected.train.regression,options);
  const {predictions}=(await again.predict(expected.predict,options)).outputs[0];
  predictions[0].values.flat().forEach((value,i)=>assert.ok(Math.abs(value-expected.cases.robust_pls.retrained[i])<=1e-9,`${value}`));
  assert.equal(predictions[0].values.length,expected.cases.robust_pls.retrained.length);
});
