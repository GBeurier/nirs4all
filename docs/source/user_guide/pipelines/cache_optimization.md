# Time and Memory of Large Searches

Every variant of a generator pipeline is a complete run: its preprocessing and its
model are fitted in each fold. The time of a search is close to

    number of variants × number of folds × time of one fit

`nirs4all.run` has no cache of preprocessing steps shared between variants.

```{warning}
`nirs4all.run(cache=CacheConfig(...))` is refused, whatever the settings. Leave
`cache` out. `CacheConfig` belongs to an older execution engine that is no longer
part of the library.
```

## Count the Variants First

`PipelineConfigs` expands a pipeline without running it:

```python
from n4m import roles
from nirs4all.pipeline import PipelineConfigs
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

pipeline = [
    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
    {"_or_": [None, roles.SNV(), roles.EMSC(), roles.Detrend()]},
    {"_or_": [None, roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), roles.SavitzkyGolay(window_length=15, polyorder=3, mode="interp")]},
    {"_range_": [5, 20, 5], "param": "n_components", "model": PLSRegression},
]

variants = len(PipelineConfigs(pipeline).steps)
print(f"{variants} variants, {variants * 3} fits")  # 48 variants, 144 fits
```

## Make a Search Faster

1. **Search in two steps.** Compare the preprocessings with one reasonable model,
   then tune the model on the best one or two.
2. **Use fewer folds to explore**, for example 3, and more folds to confirm.
3. **Draw some variants.** `"count": 20` beside a generator keeps 20 of its choices.
   `_sample_` draws random parameter values. See {doc}`generators`.
4. **Reduce the number of wavelengths** with `roles.Resampler` or
   `roles.CropTransformer` when neighbouring wavelengths carry the same information.
5. **Tune with a budget.** `finetune_params` with `n_trials` fixes the number of
   trials. See {doc}`/user_guide/models/hyperparameter_tuning`.

## Use Less Memory

- `save_charts=False` does not write the charts.
- `feature_augmentation` with several preprocessings multiplies the number of columns
  of X. Prefer `_or_`, which tries them one after the other.
- Close a result when you no longer need it. `with nirs4all.run(...) as result:` does it
  for you.

## See Also

- {doc}`generators` - The generator keywords
- [D03 Cache Performance Example](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/06_internals/D03_cache_performance.py) - Measures the time and memory of two identical runs
