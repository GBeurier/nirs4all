# Messages of a run

nirs4all prints its messages with the `logging` module of Python.

```python
import nirs4all

result = nirs4all.run(pipeline=pipeline, dataset=dataset, verbose=1)
```

A run prints one line at the start and one line at the end:

```
Training pipeline with engine='dag-ml'
[OK] DAG-ML completed: cross-validation rmse=0.3810
```

The scores of all models are in the result, not in the messages. See
{doc}`/user_guide/predictions/analyzing_results`.

## Choose what is printed

| `verbose` | What a run prints |
|-------|----------|
| 0 | Warnings and errors |
| 1 | The start line and the end line too |
| 2 | The details too |

The variable `NIRS4ALL_LOG_LEVEL` replaces `verbose`. Its values are `DEBUG`, `INFO`, `WARNING`
and `ERROR`:

```bash
export NIRS4ALL_LOG_LEVEL=WARNING
```

A terminal shows the marks in color. The variable `NO_COLOR=1` removes the colors.

## Write the messages to a file

Call `configure_logging` before the runs:

```python
from nirs4all.core.logging import configure_logging

configure_logging(log_file="logs/wheat.log")
```

The runs keep the file, and new messages follow the old ones. A run changes only the level, for the
file too: with `verbose=0`, the file receives warnings and errors only. `json_output=True` writes one
JSON object for each message, on the console and in the file. `use_colors=False` removes the colors.

For another destination, add a handler of Python. For example, this one starts a new file at 10 MB
and keeps the last five:

```python
import logging
from logging.handlers import RotatingFileHandler

logging.getLogger("nirs4all").addHandler(RotatingFileHandler("nirs4all.log", maxBytes=10_000_000, backupCount=5))
```

## Use the logger in your code

```python
from nirs4all.core.logging import get_logger

logger = get_logger(__name__)
logger.info("Spectra checked")
```

| Method | Mark | Printed with |
|--------|------|-----|
| `logger.error()` | `[X]` | every `verbose` |
| `logger.warning()` | `[!]` | every `verbose` |
| `logger.success()` | `[OK]` | `verbose=1` |
| `logger.starting()` | `>` | `verbose=1` |
| `logger.info()` | | `verbose=1` |
| `logger.debug()` | | `verbose=2` |
