# 11. Progress from a baseline to an advanced workflow

```{toctree}
:hidden:

interop
```

**Your goal:** complete seven practical stages, each adding one mechanism you can explain. You may stop at the simplest stage that answers your scientific question. The final exercise combines source-specific preprocessing, fusion and correction, then tests saved-model replay.

Keep an experiment notebook with inputs, recipe, split, figure and conclusion. When an example is Python-only, use its native counterpart in {doc}`languages` for the shared operations; the tabs mark actual availability.

| Recipe | Executable guide | What to retain |
|---|---|---|
| First regression and candidate selection | {doc}`start` and {doc}`/getting_started/quickstart` | Dataset, candidates, OOF, selected refit and export |
| Compare preprocessing and models | {doc}`/examples/user/preprocessing` and {doc}`/examples/user/models` | Comparable validation protocol and metric direction |
| Cross-validation and grouped observations | {doc}`/examples/user/cross_validation` and {doc}`/user_guide/data/aggregation` | Group/repetition/origin IDs and fold memberships |
| Several sources, such as spectra and markers | {doc}`/user_guide/pipelines/multi_source` | Names of the sources and of the samples |
| Tuning | {doc}`/user_guide/models/hyperparameter_tuning` | Search space, number of trials and seed |
| Conformal intervals | {doc}`/user_guide/models/calibration_and_robustness` | Calibration cohort, calibrator and observed coverage |
| Reuse/deploy a selected model | {doc}`/examples/user/deployment` | Frozen input schema and portable/host-specific artifact profile |
| Native pipeline, Python experiment workspace and browser/CPU transport | {doc}`interop` | Profile/version, masks, native state, workspace snapshot and closeable sessions |

The {doc}`examples index </examples/index>` connects runnable examples with guides. Synthetic datasets illustrate behavior and support deterministic qualification; they do not substitute for evidence on a real acquisition or instrument. Label that distinction in reports and charts.

A successful producer run is only half of an interlanguage tutorial. Verify the actual exported bytes and repeat prediction in the target language with fitting disabled and no access to the training workspace.


## Work through the stages in order

Complex pipelines become manageable when each added mechanism has a purpose
and a check. Keep the same IDs and evaluation protocol until the lesson
explicitly changes them. The following stages form a practical learning path,
not a claim that a single API accepts every configuration in every language.

```{figure} /assets/guide/workflow.svg
:alt: The learning sequence goes from a baseline through validation and selection to a reusable predictor.

**Build one understanding at a time.** First explain the input/target and validation. Then add transforms, groups, branches and sources. Finish by reloading the complete learned predictor.
```

Explanation: learn how a single model is evaluated, then how transforms,
identity, branches and multiple modalities change its inputs. Optimize and
calibrate only after that protocol is understood. Finish by replaying the
selected fitted state in the intended deployment language.

### Stage 1 — Read the data contract and fit a baseline

Run {doc}`start` in your language, then the finite Ridge recipe in
{doc}`languages`. State what one row represents, the target's physical unit and
whether observations are independent. Identify `X`, `y`, sample IDs, source IDs,
partitions and target names before fitting. The downloadable twelve-row dataset
is synthetic; its score demonstrates software behavior.

**Checkpoint:** explain why a validation prediction uses a model fitted without
that row, why full refit follows selection and why the deployment predictor has
no need for labels. Inspect the selected candidate and exported artifact, then
reload it. Compare `sample_ids` and `target_names`, not just the numeric array.

### Stage 2 — Compare preprocessing without changing the question

Follow {doc}`/examples/user/preprocessing` and
{doc}`/user_guide/preprocessing/overview`. Start with a fixed model and fixed
folds. Add SNV to suppress sample-wise scatter effects, then try a
Savitzky–Golay smoother or derivative with explicit window/order parameters.
Plot raw and transformed spectra against the same wavelength coordinates.
A derivative changes the signal and its interpretation; a visually smooth
spectrum alone does not establish predictive improvement.

**Checkpoint:** distinguish a row-wise transform (SNV) from a learned
feature-wise transform (standardization). Explain which values are estimated
on the training fold, which parameters are predetermined and which choices are
selected by held-out scores. Compare RMSE using the same folds and target unit.

The executable Python examples are
`examples/user/03_preprocessing/U01_preprocessing_basics.py`,
`U02_feature_augmentation.py` and `U03_sample_augmentation.py` in the same
folder. Feature augmentation creates additional feature views; sample
augmentation creates training observations whose origin IDs must remain known.
An augmented sibling of a validation sample must not enter the training fold.

### Stage 3 — Preserve groups and repetitions

Follow {doc}`/examples/user/cross_validation` and
{doc}`/user_guide/data/aggregation`. If several spectra come from one physical
specimen, a random row split can place the same specimen in training and
validation. The score then answers a different, easier question. Choose the
independent unit that matches deployment and split that unit.

For the portable dense fixture, this Python exercise declares six two-row
groups and three fold assignments. It illustrates contract construction;
replace the artificial groups with acquisition identities in real work:

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "dataset.groups": {
    "dtype": "<U3",
    "shape": [
      12
    ],
    "values": [
      "g0",
      "g0",
      "g1",
      "g1",
      "g2",
      "g2",
      "g3",
      "g3",
      "g4",
      "g4",
      "g5",
      "g5"
    ]
  },
  "fold_ids": [
    "f0",
    "f0",
    "f1",
    "f1",
    "f2",
    "f2",
    "f0",
    "f0",
    "f1",
    "f1",
    "f2",
    "f2"
  ]
}
```

:::

:::{tab-item} YAML
:sync: yaml

```yaml
dataset.groups:
  dtype: <U3
  shape:
  - 12
  values:
  - g0
  - g0
  - g1
  - g1
  - g2
  - g2
  - g3
  - g3
  - g4
  - g4
  - g5
  - g5
fold_ids:
- f0
- f0
- f1
- f1
- f2
- f2
- f0
- f0
- f1
- f1
- f2
- f2
```

:::

:::{tab-item} Python
:sync: python

```python
import json
from pathlib import Path
from nirs4all_core import run_pipeline

record = json.loads(Path("dataset.json").read_text())
recipe = json.loads(Path("ridge.recipe.json").read_text())
count = len(record["origin_ids"])
record["dataset"]["groups"] = {
    "dtype": "<U3", "shape": [count],
    "values": [f"g{i // 2}" for i in range(count)],
}
record["fold_ids"] = [f"f{(i // 2) % 3}" for i in range(count)]
model = run_pipeline(record, recipe)
ids = record["origin_ids"]
groups = dict(zip(ids, record["dataset"]["groups"]["values"]))
for fold in model.outcome["effective_plan"]["fold_set"]["folds"]:
    training = {groups[s] for s in fold["train_sample_ids"]}
    validation = {groups[s] for s in fold["validation_sample_ids"]}
    assert training.isdisjoint(validation)
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)
record <- jsonlite::fromJSON("dataset.json", simplifyVector = FALSE)
recipe <- jsonlite::fromJSON("ridge.recipe.json", simplifyVector = FALSE)
record$dataset$groups <- list(dtype = "<U3", shape = list(12L),
  values = as.list(paste0("g", rep(0:5, each = 2))))
record$fold_ids <- as.list(paste0("f", rep(c(0, 1, 2, 0, 1, 2), each = 2)))
model <- nirs4all_run_pipeline(record, recipe)
print(model$outcome$effective_plan$fold_set$folds)
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
record = fileread('dataset.json');
recipe = fileread('ridge.recipe.json');
% Replace only these fields, preserving exact array declarations elsewhere.
groups = ['{"dtype":"<U3","shape":[12],"values":' ...
  '["g0","g0","g1","g1","g2","g2","g3","g3","g4","g4","g5","g5"]}'];
folds = '["f0","f0","f1","f1","f2","f2","f0","f0","f1","f1","f2","f2"]';
record = regexprep(record, '"groups"\s*:\s*null', ['"groups":' groups], 'once');
record = regexprep(record, '"fold_ids"\s*:\s*\[[^\]]*\]', ['"fold_ids":' folds], 'once');
model = nirs4all.runPipeline(record, recipe);
disp(model.outcome.effective_plan.fold_set.folds);
```

:::

:::{tab-item} WASM / JavaScript
:sync: javascript

```javascript
import {runBrowserPipeline} from 'nirs4all';
const record = await (await fetch('./dataset.json')).json();
const pipeline = await (await fetch('./ridge.recipe.json')).json();
record.dataset.groups = {dtype: '<U3', shape: [12],
  values: Array.from({length: 12}, (_, i) => `g${Math.floor(i/2)}`)};
record.fold_ids = Array.from({length: 12}, (_, i) => `f${Math.floor(i/2)%3}`);
const model = await runBrowserPipeline(record, {pipeline});
console.log(model.outcome.effective_plan.fold_set.folds);
```

:::

::::

The JSON/YAML tabs show the **two changed fields**, not a full dataset document: `dataset.groups` names the nested field and `fold_ids` remains at the outer level. Apply these changes to the downloaded twelve-row record. The Octave tab edits only the two declared fields in the exact JSON text so singleton `shape` arrays elsewhere remain arrays.

**Expected result:** six groups of two observations, divided into three folds. Both rows of each group have the same fold ID. The Python assertions inspect the effective plan and confirm no group appears on both sides.

**Checkpoint:** remove `fold_ids` and check that grouped native execution refuses
an implicit unsafe split. Describe whether prediction is scored per observation
or after specimen aggregation. Keep group, repetition and origin identity
separate; each describes a different relationship.

### Stage 4 — Branch, merge and stack

Read {doc}`/user_guide/pipelines/branching`,
{doc}`/user_guide/pipelines/merging` and
{doc}`/user_guide/pipelines/stacking`. A branch creates parallel paths or
separates observations by a declared condition. Merging **features** concatenates
compatible feature views; merging **predictions** constructs model outputs for
another estimator. Neither operation should quietly reorder samples.

For stacking, use the worked example
`examples/user/04_models/U03_stacking_ensembles.py`. Read the feature/prediction
merge before copying its pipeline. Each meta-training row must contain a
base-model prediction made without fitting on that row. Predictions from
full-data fitted base models are useful for deployment, but would leak
information if used to train the meta-model on those same observations.

**Checkpoint:** draw the sources of each meta-feature and locate its OOF
prediction. Explain what gets refitted when the winner is selected: base models,
meta-model and any fitted preprocessing. Confirm the merge carries IDs rather
than relying on incidental row positions.

### Stage 5 — Add other sources

Read {doc}`/user_guide/pipelines/multi_source`. It joins spectra, tables, images and
series by the names of the samples, and gives a transform to each source.

**Checkpoint:** inspect the shapes of the sources and the number of columns that each
transform gives. Explain whether you join features or predictions.

### Stage 6 — Tune, then calibrate

Use {doc}`/user_guide/models/hyperparameter_tuning` for the parameters of a model, and
{doc}`/user_guide/pipelines/generators` to compare steps, models and branches. Keep
the search space, the number of trials, the direction of the metric and the seed.
The best score of a large search is optimistic: a separate test set, or nested
folds, estimates the performance of the whole procedure.

Then follow {doc}`/user_guide/models/calibration_and_robustness` on separate
calibration and test samples. Measure the coverage and the width of the intervals on
held-out data, in the unit of the target.

**Checkpoint:** distinguish the fitted model from the calibration, which adds
intervals without a new fit of the model.

### Stage 7 — Assemble an advanced workflow and qualify its consumer

Your own final workflow should declare typed sources, explicit identity-safe folds,
fold-fitted preprocessing/encoders, a bounded candidate search, a fusion design,
selection/full refit and a separate calibration/test cohort when intervals are
needed. Draw its graph before executing it. Label each node's accepted input,
output shape and fitted-state owner. Use the executable structural examples
above as the starting point for the topology that matches your data.

**Checkpoint:** export, close the producer, start the target-language consumer
and predict target-free inputs. Follow {doc}`deployment` and {doc}`interop`.
Change one source unit or feature order deliberately and verify rejection.
Compare values within a declared tolerance and IDs exactly. A complex training
run is complete only when its selected model can be replayed with the same
scientific meaning.

## Keep a small experiment notebook

For every stage, retain the following record with the output rather than relying
on recollection:

| Field | What to write |
|---|---|
| Scientific question | Target, unit, independent unit and intended new cohort |
| Data | Source schemas, masks, IDs, provenance and exclusions |
| Evaluation | Folds/partitions, aggregation, metrics and selection rule |
| Pipeline | Ordered nodes, parameters, branch/merge semantics and runtime |
| Search | Candidates/budget, seed, study/checkpoint identity |
| Result | OOF scores, selected candidate, refit state and test result |
| Deployment | Export type, consumer cohort, replay comparison and refusals |

This record also supplies the captions and provenance for your charts. It makes
an impressive graph inspectable: a reader can follow where each input went,
what each fitted node learned and which unseen observations justified the
reported result.

## Explain the final experiment without mentioning APIs

Describe: “I align spectrum and marker rows by specimen ID; normalize spectra and scale markers within training folds; join their prepared features; compare candidate model settings on held-out specimens; refit the winner; save all learned transformations; and apply the saved predictor to raw new measurements.”

Then draw your actual graph and add each node's name, input shape and expected output. If that description and graph agree with the executed recipe, you are ready to explain the model to a collaborator.
