# Data Workflow

Understanding how NIRS4ALL manages data is crucial. The data layer is designed to make modeling **safe** and **flexible**.

## Data Layer Mission

**Safe** means:
- No silent sample misalignment
- No silent leakage across folds
- Traceable transformations
- Predictable selection semantics

**Flexible** means:
- Multi-source support (spectra + metadata markers)
- Multiple processing branches (try many preprocessing variants)
- Dynamic metadata filtering
- Augmentation-aware retrieval

## The Central Data Object: SpectroDataset

Everything revolves around `SpectroDataset`. It shows the rows of a dataset as NumPy arrays, and
holds what the user declared about them. It has the parts of the dataset record of `nirs4all-io`,
which a run gives to Core. The state of a run, as its preprocessed spectra, is not in it.

### Parts

| Part | Read it with |
| --- | --- |
| One matrix of 64-bit numbers for each source, with the names of its columns and their unit | `x()`, `headers()`, `header_unit()` |
| Targets, one column for each | `y()` |
| Metadata, one row for each sample | `metadata()`, `metadata_column()` |
| The id, the partition and the origin of each row | `index_column()` |
| Tags of the user | `get_tag()` |
| Folds | `folds` |
| Repetition, groups and independent units | `repetition`, `identity_columns`, `independent_unit_ids` |
| How predictions are joined | `aggregate`, `aggregate_method` |

The rows keep the order in which they were added.

## Sample Identity Model

Each row has two identifiers, which `index_column` reads:

- **`sample`**: the id of the row, given by the user, or its number
- **`origin`**: the id of the row that it copies, or its own

::::{admonition} Key Insight
:class: tip

- Base samples have `sample == origin`
- Augmented samples have `sample != origin`

This enables a crucial behavior: augmented samples can have different `X` values, but `y` maps back to the origin. This preserves label consistency.
::::

**Example scenario:**

```python
# You have 100 base samples
# You apply spectral augmentation (add noise, shift, etc.)
# Now you have 500 samples (100 base + 400 augmented)

# During training:
# - All 500 samples are used
# - Augmented samples have different X values
# - But y values map back to their origin

# During splitting:
# - Only 100 base samples determine train/test
# - This prevents augmented variants from leaking across folds
```

## Multi-Source Data Model

A dataset can carry **one or many sources**. Each source can have:
- Distinct feature dimensionality (1000 wavelengths vs 20 chemical markers)
- Different headers (wavelength units vs marker names)
- An independent preprocessing in the recipe

At retrieval time, you can:
- Keep sources separate (for multi-input models)
- Concatenate them (for unified feature vectors)

**Use cases:**
- Combine NIR spectra with chemical markers
- Merge data from multiple instruments
- Apply source-specific preprocessing then merge

```mermaid
flowchart LR
    A[Dataset] --> B[Source 0: NIR]
    A --> C[Source 1: Markers]
    B --> D[Preprocessing Chain A]
    C --> E[Preprocessing Chain B]
    D --> F[Merged Features]
    E --> F
    F --> G[Model]
```

## Retrieval

`x`, `y`, `metadata`, `metadata_column` and `index_column` take one selector. Its entries are:

| Entry | Rows |
| --- | --- |
| `{"partition": "train"}` | Those of a partition: `train`, `val`, `test` or `predict` |
| `{"sample": [0, 4]}` | Those with these ids |
| `{"site": ["A", "B"]}` | Those with one of these values in a metadata column or a tag |

Several entries select the rows that match all of them. An unknown name is refused.

```python
X = dataset.x({"partition": "train", "site": "A"})
y = dataset.y({"partition": "train", "site": "A"})
blocks = dataset.x({"partition": "train"}, concat_source=False)  # one matrix for each source
measured = dataset.x({"partition": "train"}, include_augmented=False)
```

`y` gives numbers, and the number of its class for a text. `dataset.y({"y": "raw"})` gives the values of the user.

`x` has the layout `2d`, one row for each sample. A run keeps the preprocessed spectra in Core: a model that takes several
processings as a tensor declares it in its step (see {doc}`/reference/nodes/operator_step`).

## Augmented Sample Handling

Augmented samples are **inclusion-optional** at selection time:

- **For split operations**: Only base samples should drive fold assignment
- **For training**: Augmented samples are typically included
- **For targets**: Augmented samples map to origin `y` values

This keeps augmentation powerful without breaking target consistency.

## Excluded Sample Handling

The step `exclude` of a recipe leaves rows out of the training of a run. The dataset does not change: each fold decides
from its own training rows, and the validation and test rows stay.

## Tags as Data-State Annotations

**Tags** are marks on rows. They annotate samples without removing them. In a recipe, the step `tag` computes them for the
branches of a run. `dataset.set_tag(name, ids, values)` puts your own marks on a dataset, for its selectors.
`dataset.remove_tag(name)` takes them off.

**Use cases:**
- Mark outliers for analysis (without excluding them)
- Label samples for conditional branching
- Track diagnostic flags
- Enable metadata-based filtering

::::{admonition} Tag vs Exclude
:class: note

- **Tag**: Annotate samples (non-destructive)
- **Exclude**: Mark samples to be filtered out during training

Tags and exclusion are distinct behaviors. You can tag samples as outliers for diagnostics while still training on them, or you can exclude them.
::::

## Repetition Semantics

**Repetition** means multiple spectra for one physical sample — a frequent NIRS reality.

The dataset can define a **repetition column** that drives:
- **Group-aware split behavior** — keep all repetitions of a sample in the same fold
- **Aggregation in scoring** — average predictions across repetitions

Without grouping by repetition, train/test can share the same biological entity, causing **data leakage**.

::::{admonition} Example
:class: warning

You have 50 soil samples, each measured 3 times (150 spectra total).

**Wrong approach**: Random split on 150 spectra
- Repetitions of the same sample can end up in both train and test
- Model learns to recognize the specific sample, not general patterns
- Test scores are optimistically biased

**Right approach**: Group-aware split on 50 samples
- All repetitions of a sample stay in the same fold
- Model generalizes across samples
- Test scores are honest
::::

## Aggregation Semantics

**Aggregation** groups predictions by metadata column, repetition semantics, or task-specific policies.

Available methods:
- **mean** — average predictions
- **median** — median predictions
- **vote** — majority vote (classification)

Outlier-aware aggregation can be enabled to handle noisy replicates.

## Folds

The splitter of the recipe gives the folds of a run, and every variant uses the same ones. A dataset can also
declare its folds: see {doc}`/user_guide/data/loading_data`.

## Targets and Y-Processing

Targets are handled **separately** from features. `y_processing` can transform targets.

**Use case**: Scaling targets for neural network training, then inverse-transforming predictions back to original scale.

**Benefits:**
- Scaled target training
- Inverse-consistent prediction logic
- The saved model holds the target transforms

## Metadata Handling

Metadata is **index-aligned** and **queryable**. It participates in:
- Grouping (e.g., by site or batch)
- Splitting (e.g., stratified by class)
- Branching rules (e.g., separate models per site)
- Sample selection (e.g., filter by date range)
- Reporting (e.g., per-site metrics)

The data layer treats metadata as **operational context**, not just display context.

## Signal Type and Header Semantics

Spectral data comes in different physical representations. The `SignalType` enum tracks:

| Category | Values |
| --- | --- |
| Core types | `absorbance`, `reflectance`, `reflectance%`, `transmittance`, `transmittance%` |
| Special types | `kubelka_munk`, `log_1_r`, `log_1_t` |
| Detection states | `auto`, `unknown`, `preprocessed` |

Header units:
- `cm-1` (wavenumber)
- `nm` (wavelength)
- `none`, `text`, `index`
- `None` when nobody declared a unit

**Why this matters:**

Some operators need to know signal type (e.g., signal conversion, Kubelka-Munk transform). Wavelength-aware transforms (e.g., resampling, smoothing) need correct units.

## Task Type Semantics

The `TaskType` enum defines three task types:

- `REGRESSION` — continuous target prediction
- `BINARY_CLASSIFICATION` — two-class classification
- `MULTICLASS_CLASSIFICATION` — multi-class classification

Task type influences:
- Scorer behavior (RMSE vs accuracy)
- Aggregation method defaults (mean vs vote)
- Model interpretation logic
- Probability handling

## Leakage Prevention Patterns

Leakage prevention is **layered**, not a single control:

1. **Split-first logic** — define folds before any model fitting
2. **Explicit base-sample selection** — only base samples determine folds
3. **Repetition-aware grouping** — keep repetitions together
4. **Fits inside the folds** — each step learns from the training rows of its fold
5. **Exclusion and tag-based filtering** — exclude outliers without deleting them

## Data Logic Concept Map

```mermaid
flowchart LR
    A[Raw Sources] --> B[Loaders and Parsers]
    B --> C[SpectroDataset]
    C --> J[Core]
    J --> M[Predictions]
    M --> N[Workspace]
```

## Next Steps

Now that you understand how data flows, learn about:

- **[Pipeline Workflow](pipeline_workflow.md)** — How execution orchestrates steps
- **[Workspace Intro](workspace_intro.md)** — How data and results are persisted

```{seealso}
**Related Examples:**
- [U01: Flexible Inputs](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U01_flexible_inputs.py) - All data input formats and SpectroDataset usage
- [U03: Multi-Source](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U03_multi_source.py) - Working with multi-source datasets
- [U04: Repetition Aggregation](https://github.com/GBeurier/nirs4all/blob/main/examples/user/05_cross_validation/U04_aggregation.py) - Handling repeated measurements
- [U04: Signal Conversion](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U04_signal_conversion.py) - Signal type detection and conversion
```
