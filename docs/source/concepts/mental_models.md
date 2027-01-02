# Mental Models

Building the right mental model of NIRS4ALL will help you understand not just *how* to use it, but *why* it works the way it does.

## The Problem Space

NIRS workflows are rarely linear. Real projects require:
- Comparing many preprocessing choices
- Evaluating multiple model families
- Ensuring repeatable evaluation
- Producing traceable outputs
- Handling complex data scenarios (multi-source, repeated measurements, heterogeneous metadata)

Traditional ML pipelines fall short because they assume simple tabular data and linear workflows. NIRS4ALL was built to handle the complexity of spectroscopy from the ground up.

## The Three-Layer Mental Model

Think of NIRS4ALL in three conceptual layers:

```{figure} ../assets/pipeline_diagram.png
:alt: Three-layer architecture
:align: center
:width: 80%

The three-layer mental model: Data, Workflow, and Runtime
```

### Layer 1: Data

**Mission**: Make modeling safe and flexible.

- **Safe** means no silent sample misalignment, no leakage across folds, traceable transformations
- **Flexible** means multi-source support, branching, dynamic filtering, augmentation-aware retrieval

**Key object**: `SpectroDataset` — the core data container holding features, targets, metadata, folds, and index semantics.

### Layer 2: Workflow

**Mission**: Turn intent into controlled execution.

Core takes your recipe, writes its variants, runs them in the folds and selects one.

**Key object**: the recipe, a list of steps

### Layer 3: Runtime

**Mission**: Provide durable experiment memory.

Keeps the runs, their predictions and their models after the Python process ends.

**Key object**: `Workspace`, the folder of Core that every language reads

::::{admonition} In Short
:class: tip

**Data is the state. Pipeline is the plan. Operators are the behavior. Workspace is the memory.**
::::

## Architecture at a Glance

Here's how data flows through the system:

```mermaid
flowchart TD
    A[User Intent] --> B[Pipeline Definition]
    A --> C[Dataset Definition]
    B --> D[nirs4all.run]
    C --> D
    D --> E[Core: folds, variants, selection]
    E --> F[n4m operators, in Methods]
    E --> G[Operators of Python libraries]
    F --> H[Predictions and scores]
    G --> H
    H --> I[Final model]
    I --> J[.n4a file and new predictions]
```

Core checks the recipe before the training. It asks each operator to fit and to predict on the
samples that it gives.

## Key Conceptual Objects

| Object | Role |
| --- | --- |
| Recipe | The list of steps, with its choices |
| `SpectroDataset` | Features, targets, metadata, partitions and wavelengths |
| `DatasetConfigs` | The files of one or several datasets |
| Results | The models of a run, with their scores, their predictions and the final model |
| Workspace | The stored runs, predictions, models and named recipes |

## Any library, one recipe

A step is an operator, and the recipe does not change with its library:

- a class of `n4m` runs in the Methods library, in every language;
- a scikit-learn estimator, or a class with the same interface, runs in Python;
- a network of PyTorch, TensorFlow or JAX trains with the options of `train_params`.

Keywords such as `model`, `y_processing`, `branch` and `merge` say what a step does. {doc}`/developer/architecture`
explains how to add an operator.

## Why the Dataset Abstraction Matters

Traditional ML libraries assume simple 2D arrays: `X` (samples × features) and `y` (targets).

NIRS4ALL supports much more:
- **Multi-source data** — combine NIR spectra with chemical markers or metadata
- **Processing chains** — track multiple preprocessing variants without overwriting
- **Sample identity** — distinguish base samples from augmented variants
- **Metadata-driven logic** — enable grouping, splitting, and branching by metadata
- **Fold assignments** — store cross-validation splits in the dataset for consistency

This abstraction enables spectroscopy workflows where:
- One sample can have multiple spectral measurements (repetitions)
- One project can combine heterogeneous sources
- Preprocessing branches need consistent sample alignment

## Why the Workspace Matters

A pipeline result isn't just a final score — it's also **traceability** and **deployability**.

The workspace stores:
- **Run metadata** — what you ran, when, with what config
- **Recipes** — the selected steps of each run
- **Predictions** — row-level outputs with fold/partition context
- **Models** — the final model of each run, in a `.n4a` file

This gives you a durable experiment memory that supports:
- Comparing dozens of variants across runs
- Exporting winning models for production
- Replaying predictions on new data
- Auditing what happened months later

## High-Level Execution Story

1. You give the recipe and the dataset to `nirs4all.run()`.
2. Core writes the variants of the recipe and checks them.
3. In each fold, the model and the steps before it learn from the training rows of the fold.
4. The validation predictions determine the winner.
5. The final fit uses all the training rows. The test rows stay outside both the selection and the fits.

At the end, you get the results: one object for each model, to rank, filter, compare, draw and export.

## The functions

Use `run` to fit a pipeline and `predict` to apply its fitted state.
`explain` and `retrain` have their own input and capability requirements.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

result = nirs4all.run(
    pipeline=[MinMaxScaler(), KFold(n_splits=3), PLSRegression(10)],
    dataset="sample_data/regression.yaml",
)
result.export("model.n4a")
predictions = nirs4all.predict(model="model.n4a", data=X_new)
```

## Main Concept Diagram

Here's how the layers interact:

```mermaid
flowchart LR
    U[User Goals] --> D1[Data Strategy]
    U --> P1[Pipeline Strategy]
    D1 --> DS[SpectroDataset State]
    P1 --> PC[Variants of the recipe]
    DS --> EX[Core]
    PC --> EX
    EX --> RS[Scores and predictions]
    EX --> AR[Final model]
    RS --> WS[Workspace]
    AR --> WS
    WS --> R1[Predict]
    WS --> R2[Export]
    WS --> R3[Compare]
```

## Next Steps

Now that you have the big picture, you can dive deeper:

- **[Data Workflow](data_workflow.md)** — Learn how `SpectroDataset` works
- **[Pipeline Workflow](pipeline_workflow.md)** — Understand execution flow
- **[Architecture](../developer/architecture.md)** — See how to add an operator of another library
- **[Workspace Intro](workspace_intro.md)** — Explore persistence and replay

```{seealso}
**Related Examples:**
- [U01: Hello World](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U01_hello_world.py) - Your first pipeline to see the basic workflow
- [U02: Basic Regression](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U02_basic_regression.py) - Complete example with preprocessing and visualization
- [D01: Session Workflow](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/06_internals/D01_session_workflow.py) - Stateful workflows with workspace persistence
```
