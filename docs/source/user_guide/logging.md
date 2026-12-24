# Logging System User Guide

This guide explains what `nirs4all.run` prints, and how to use the logger of nirs4all in your own scripts.

## Overview

The logger of nirs4all provides:

- **Console output** with a level that you choose
- **Log files** for the messages of your own scripts, as text or JSON Lines
- **Progress bars** that adapt to the terminal
- **Context tracking** for runs, branches, and sources
- **ASCII output** for HPC and cluster terminals

## Quick Start

```python
import nirs4all

result = nirs4all.run(pipeline=pipeline, dataset=dataset, verbose=1)
```

A run prints one line at the start and one line at the end:

```
[INFO] Training pipeline with engine='dag-ml'
[SUCCESS] DAG-ML completed: RMSECV=0.3810
```

The scores of all models are in the result, not in the log. See
{doc}`/user_guide/predictions/analyzing_results`.

## Verbosity Levels

`verbose` sets the lowest level that is printed.

| `verbose` | Level | What a run prints |
|-------|------|----------|
| 0 | WARNING | Warnings and errors only |
| 1 | INFO | The start line and the end line, with the validation score |
| 2 | DEBUG | Same as 1, and the debug messages of your own loggers |
| 3 | TRACE | Same as 2 |

## Configuration Options

### nirs4all.run() Parameters

`verbose` is the only logging option of `run`. `run` refuses `log_file`, `log_format`,
`json_output`, `use_unicode`, `use_colors` and `show_progress_bar=True`. Set the first
five with `configure_logging`, as shown in [File Logging](#file-logging), or use the
environment variables.

### Environment Variables

Override settings via environment variables:

```bash
# Override log level
export NIRS4ALL_LOG_LEVEL=DEBUG

# Force ASCII-only output (for clusters)
export NIRS4ALL_ASCII_ONLY=1

# Disable colors
export NIRS4ALL_NO_COLOR=1
```

## Progress Bars

The logging system includes TTY-aware progress bars that automatically adapt to terminal capabilities.

### Basic Usage

```python
from nirs4all.core.logging import ProgressBar, EvaluationProgress

# Simple progress bar
with ProgressBar(total=100, description="Processing") as pbar:
    for i in range(100):
        # do work
        pbar.update(1)

# With iterator
for item in ProgressBar.wrap(items, description="Processing"):
    process(item)
```

### ML-Specific Evaluation Progress

```python
from nirs4all.core.logging import EvaluationProgress

# Track pipeline evaluation with best score
with EvaluationProgress(
    total_pipelines=42,
    metric_name="RMSE",
    higher_is_better=False
) as progress:
    for pipeline in pipelines:
        score = evaluate(pipeline)
        is_new_best = progress.update(score=score, pipeline_name=pipeline.name)
        if is_new_best:
            print(f"New best: {score}")
```

### Multi-Level Progress

For nested operations (datasets → pipelines → folds):

```python
from nirs4all.core.logging import MultiLevelProgress

progress = MultiLevelProgress(run_total=5, run_description="Datasets")

with progress.run_level() as run_pbar:
    for dataset in datasets:
        with progress.pipeline_level(total=10) as pipe_pbar:
            for pipeline in pipelines:
                with progress.fold_level(total=5) as fold_pbar:
                    for fold in folds:
                        # evaluate
                        fold_pbar.update(1)
                pipe_pbar.update(1)
        run_pbar.update(1)
```

### Spinner for Unknown Duration

```python
from nirs4all.core.logging import spinner

with spinner("Loading large dataset") as s:
    data = load_dataset()
    s.update("Parsing...")
    parsed = parse(data)
```

## File Logging

`configure_logging` writes the messages of the nirs4all loggers to files. Give `log_dir`:
without it, no file is written.

```python
from nirs4all.core.logging import configure_logging, get_logger

configure_logging(
    log_file=True,
    log_dir="./workspace/logs",
    json_output=True,          # Also write JSON Lines
    max_log_runs=50,           # Keep the last 50 log files (default: 100)
    max_log_age_days=14,       # Remove files older than 14 days (default: 30)
    max_log_bytes=10_000_000,  # Start a new file at 10 MB (default: no limit)
    compress_logs=True,        # Compress old files with gzip
)
get_logger("my_script").info("Spectra checked")
```

The files are:

```
{log_dir}/{run_id}.log      # Text
{log_dir}/{run_id}.jsonl    # JSON Lines, with json_output=True
```

```{note}
`nirs4all.run` sets the logging again from `verbose`, and this closes the log file. The
file does not receive the messages of the run. Call `configure_logging` again after
the run to write more messages. To keep the console output of a script, redirect it:
`python my_script.py > run.log 2>&1`.
```

## Context Tracking

### Run Context

Track entire runs for reproducibility:

```python
from nirs4all.core.logging import LogContext, get_logger

logger = get_logger(__name__)

with LogContext(run_id="experiment-001", project="protein-analysis"):
    logger.info("Starting analysis")
    # All logs include run_id
```

### Branch Context

Track pipeline branches:

```python
with LogContext.branch("snv", index=0, total=4):
    logger.info("Processing SNV preprocessing")
    # Output: [branch:snv] Processing SNV preprocessing
```

### Source Context

Track multi-source pipelines:

```python
with LogContext.source("NIR", index=0, total=3):
    logger.info("Processing NIR spectra")
    # Output: [source:0/NIR] Processing NIR spectra
```

## Module-Level Logging

For library code, use module-level loggers:

```python
from nirs4all.core.logging import get_logger

logger = get_logger(__name__)

def my_function():
    logger.info("Starting processing")
    logger.debug("Detailed info for debugging")
    logger.warning("Something unexpected happened")
    logger.success("Operation completed")  # [OK] prefix
```

### Available Methods

| Method | Level | Symbol | Use |
|--------|-------|--------|-----|
| `logger.info()` | INFO | (none) | General information |
| `logger.debug()` | DEBUG | (none) | Detailed debugging |
| `logger.warning()` | WARNING | `[!]` | Non-fatal issues |
| `logger.error()` | ERROR | `[X]` | Fatal errors |
| `logger.success()` | INFO | `[OK]` | Successful completion |
| `logger.starting()` | INFO | `>` | Starting an operation |
| `logger.progress()` | INFO | `*` | Progress updates (throttled) |

## HPC/Cluster Environments

For terminals without Unicode or colors, set the environment variables before Python starts:

```bash
export NIRS4ALL_ASCII_ONLY=1
export NIRS4ALL_NO_COLOR=1
```

## Troubleshooting

### Logs not appearing

Check the verbosity level: `verbose=0` prints warnings and errors only.

### Progress bars not working

Progress bars require a TTY. In non-interactive environments (notebooks, CI), they fall back to line-based updates.

### Unicode errors on cluster

Set `NIRS4ALL_ASCII_ONLY=1`, see [HPC/Cluster Environments](#hpc-cluster-environments).

### Finding log files

They are in the `log_dir` given to `configure_logging`.
