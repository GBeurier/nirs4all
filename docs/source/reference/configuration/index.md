# Configuration Reference

This section documents configuration objects used to customize nirs4all behavior.

## Available Configurations

```{toctree}
:maxdepth: 1

cache_config
```

::::{grid} 2
:gutter: 3

:::{grid-item-card} CacheConfig
:link: cache_config
:link-type: doc

Settings of the step cache of an older engine. `nirs4all.run` refuses them.
:::

::::

## Usage Pattern

Configuration objects are passed to API functions like `nirs4all.run()`:

```python
from nirs4all.data import DatasetConfigs

result = nirs4all.run(
    pipeline=pipeline,
    dataset=DatasetConfigs("path/to/data", task_type="regression"),
)
```

Most configurations are optional and use sensible defaults.

## See Also

- {doc}`/user_guide/pipelines/cache_optimization` - Time and memory of large searches
- {doc}`/reference/pipeline_syntax` - Pipeline syntax reference
