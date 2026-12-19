# Outputs vs Artifacts: Serialization Architecture

## Overview

The nirs4all serialization system distinguishes between two types of saved files:

1. **Artifacts** - Internal binary objects (models, transformers, scalers) stored in content-addressed storage
2. **Outputs** - Human-readable files (charts, reports, CSV) stored in organized directories

> **Scope:** The `StepOutput` examples describe the Python controller
> implementation. For public DAG runs, use the saving options
> below. Storage layout depends on the selected profile.

## Architecture: "Return, Don't Save"

To ensure clean separation of concerns and testability, controllers **do not save files directly**. Instead, they return a `StepOutput` object containing the data to be saved. The `PipelineExecutor` handles the actual file I/O.

### Artifacts (Internal Binary Storage)

**Purpose:** Deduplicated storage of trained models and transformers
**Location:** `workspace/artifacts/<hash[:2]>/<hash>.<ext>`
**Method:** Return `StepOutput(artifacts={...})`
**Respects save_artifacts flag:** Yes

**What gets stored as artifacts:**
- Trained models (sklearn, keras, pytorch, catboost, lightgbm)
- Fitted transformers (scalers, preprocessors)
- Fitted splitters (cross-validation objects)
- Resampler objects

**Benefits:**
- Automatic deduplication (identical objects stored once)
- Content-addressed (SHA256) for integrity
- Referenced in SQLite `artifacts` table with `ref_count` tracking
- Space-efficient (e.g., 25% reduction in tests)

**Example:**
```python
# In model controller
from nirs4all.pipeline.execution.result import StepOutput

return context, StepOutput(
    artifacts={"model": trained_model}
)
# Executor saves to: workspace/artifacts/ab/abc123...joblib
```

### Outputs (Human-Readable Files)

**Purpose:** User-accessible files for viewing and sharing
**Location:** `workspace/outputs/<filename>`
**Method:** Return `StepOutput(outputs=[...])`
**Respects save_charts flag:** Yes

**What gets stored as outputs:**
- Charts (PNG images)
- Reports (CSV, TXT)
- Summaries
- Exported predictions

**Benefits:**
- Easy to find and open
- Organized by dataset and pipeline
- Readable names (e.g., `2D_Chart.png`)
- Can be copied, shared, or included in papers

**Example:**
```python
# In chart controller
from nirs4all.pipeline.execution.result import StepOutput

# Generate chart data
img_png_binary = ...

return context, StepOutput(
    outputs=[(img_png_binary, "2D_Chart", "png")]
)
# Executor saves to: workspace/outputs/2D_Chart.png
```

## Directory Structure

```
workspace/
├── store.sqlite                  # All structured data (runs, pipelines, chains,
│                                 #   predictions, artifacts registry, logs)
├── artifacts/                    # Binary artifacts (models, transformers)
│   ├── ab/
│   │   └── abc123...joblib       # Content-addressed storage
│   └── cd/
│       └── cdef456...pkl
│
├── exports/                      # User-triggered exports (.n4a bundles, etc.)
├── outputs/                      # Pipeline step outputs (charts, reports)
│   ├── 2D_Chart.png
│   ├── Y_distribution_train_test.png
│   └── fold_visualization_3folds_train.png
│
└── library/                      # Reusable pipeline templates
    └── templates/
        └── baseline_pls.json
```

## save_artifacts / save_charts Flag Behavior

For a general DAG run, request artifact persistence independently of chart
saving. For example, keep the fitted model for replay and skip chart files.

```python
import nirs4all

result = nirs4all.run(
    pipeline=pipeline,
    dataset=dataset,
    engine="dag-ml",
    save_artifacts=True,
    save_charts=False,
)
```

- `save_artifacts=False` disables the default persistence of captured models.
  Training still runs. Other options can still write results.
- `save_charts=True` saves charts requested by supported pipeline steps.
  `plots_visible` controls interactive display separately.

## Code Examples

### Saving a Chart (Output)

```python
def execute(self, step_info, dataset, context, runtime_context, ...):
    # Generate chart
    fig, ax = plt.subplots()
    ax.plot(data)

    # Save to buffer
    img_buffer = io.BytesIO()
    fig.savefig(img_buffer, format='png', dpi=300)
    img_png_binary = img_buffer.getvalue()

    # Return StepOutput
    return context, StepOutput(
        outputs=[(img_png_binary, "2D_Chart", "png")]
    )
```

### Saving a Model (Artifact)

```python
def execute(self, step_info, dataset, context, runtime_context, ...):
    # Train model
    model.fit(X, y)

    # Return StepOutput
    return context, StepOutput(
        artifacts={"model": model}
    )
```

## Migration Notes

### Before (Old System)

Controllers called `saver.save_output()` or `saver.persist_artifact()` directly:
- ❌ Coupled to file system
- ❌ Hard to test without mocking I/O
- ❌ Inconsistent return types

### After (New System)

Controllers return `StepOutput`:
- ✅ Decoupled from I/O
- ✅ Easy to test (check returned object)
- ✅ Consistent return type (`StepOutput`)

## Finding Your Files

### Charts and Reports (Outputs)

```bash
# All step outputs are written to the outputs directory
workspace/outputs/
├── 2D_Chart.png                  # Your charts are here
├── 3D_Chart.png
├── Y_distribution_train_test.png
└── fold_visualization_3folds_train.png
```

### Models and Transformers (Artifacts)

```bash
# Artifact references are in store.sqlite (artifacts and chains tables)
workspace/store.sqlite

# Binary artifacts are in content-addressed storage
workspace/artifacts/ab/abc123...joblib  # Model file
workspace/artifacts/cd/cdef456...pkl    # Scaler file
```

## Best Practices

1. **For human viewing** (charts, reports) -- Return in `outputs` list
2. **For pipeline replay** (models, transformers) -- Return in `artifacts` dict
3. **Disable saving for tests** -- Set `save_artifacts=False, save_charts=False`
4. **Check outputs directory** -- `workspace/outputs/`

## Implementation Details

### StepOutput Class

```python
@dataclass
class StepOutput:
    """Standardized output from a controller execution."""
    # Internal binaries (models, transformers)
    artifacts: Dict[str, Any] = field(default_factory=dict)

    # User outputs (charts, reports)
    # List of tuples: (data_object, filename_hint, type_hint)
    outputs: List[Tuple[Any, str, str]] = field(default_factory=list)
```

### PipelineExecutor

The executor handles the actual saving:

```python
# In PipelineExecutor._execute_steps
if self.save_charts:
    for output_data, name, ext in step_result.outputs:
        output_path = self.store.workspace_path / "outputs" / f"{name}.{ext}"
        ...

if self.save_artifacts:
    for artifact in step_result.artifacts:
        self._process_step_artifacts(...)
```

## FAQ

**Q: Why not store charts as artifacts?**
A: Charts are outputs meant for human viewing, not pipeline replay. They don't need deduplication or content-addressing.

**Q: Where did my charts go after the refactoring?**
A: Check `workspace/outputs/`.

**Q: Can I disable chart saving?**
Pass `save_charts=False` to `nirs4all.run()`. You can still save fitted artifacts.

**Q: What if two pipelines generate the same chart?**
A: Pipeline step outputs are written to `workspace/outputs/` using the returned filename hint. If you need per-run archival, export or rename them after the run.

**Q: Can I extract artifacts to readable locations?**
A: Models are binary -- not human-readable. Use `WorkspaceStore.replay_chain()` or export to `.n4a` bundle to load them.

## Summary

| Feature | Artifacts | Outputs |
|---------|-----------|---------|
| **Purpose** | Internal binary objects | Human-readable files |
| **Location** | `artifacts/<hash[:2]>/` | `exports/<dataset>_<pipeline>/` |
| **Registry** | SQLite `artifacts` table | On-disk files |
| **Names** | Hash-based | Human-readable |
| **Deduplication** | Yes (content-addressed) | No |
| **Easy to find** | No (use store queries) | Yes |
| **Respects save flag** | save_artifacts | save_charts |
| **Examples** | Models, transformers | Charts, reports |

This system provides the best of both worlds: efficient storage for internal objects and easy access for human outputs.
