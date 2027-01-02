# Comparing Models

Two models never have exactly the same error. This page shows how to say how large the difference is, and how sure you can be
of it.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

pipeline = [KFold(5, shuffle=True, random_state=1), {"_or_": [PLSRegression(3), PLSRegression(8), Ridge()]}]
result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1, refit={"top_k": 3})
```

`refit={"top_k": 3}` fits the three best recipes on all the training rows, so that each of them predicts the test samples.

## The difference

```python
result.models.compare()                                 # each model against the best one
result.models.compare(reference=result.models[1].id)    # against the model that you name
result.models.compare(reference="all")                  # every pair
```

| Column | Meaning |
| --- | --- |
| `score_model`, `score_reference` | The score of each model on the samples that both predict |
| `difference` | The score of the model minus the score of the reference |
| `better` | Whether the model has the better score |
| `n` | The number of samples in common |
| `residual_correlation` | Near 1, the two models make the same errors, and a mean of the two brings little |

## The uncertainty of the difference

Ask for a test on the test samples. The bootstrap draws the samples again many times, and gives an interval around the
difference:

```python
table = result.models.compare(score="test.rmse", test="bootstrap", random_state=1)
print(table[["model", "difference", "lower", "upper"]])
```

When the interval holds zero, these samples do not show which model is better. The scans of a sample, or the samples of a group,
are drawn together. `group="plot"` names the metadata column of the group.

| `test` | Question | It needs |
| --- | --- | --- |
| `"bootstrap"` | How large is the difference? | Test samples |
| `"t"`, `"wilcoxon"` | Are the errors of one model smaller? | One row for each independent sample |
| `"mcnemar"` | Does one classifier make fewer mistakes? | Classes |
| `"corrected_t"` | Does one recipe do better over the folds? | The same folds, with `score="cv_mean.rmse"` |
| `"friedman"` | Do recipes differ over several datasets? | The same recipes on each dataset |

```python
result.models.compare(score="cv_mean.rmse", test="corrected_t")
```

The models of the folds share most of their training rows, so their scores are not independent. `corrected_t` takes this into
account. The other tests refuse the cross-validation for this reason.

With several models, a small p-value appears by chance. `p_adjusted` corrects for the number of comparisons, with the method
of Holm (`adjust="bh"` for Benjamini-Hochberg). `exploratory` is true when the same rows chose the models and compare them: take
such a p-value as a hint, and confirm it with new samples.

## Scans of the same sample

The scans of one sample are not independent. Average them first:

```python
from nirs4all.data import DatasetConfigs

data = DatasetConfigs("path/to/data", repetition="sample_id")
repeated = nirs4all.run(pipeline, data, random_state=1, refit={"top_k": 3})
repeated.models.average_scans().compare(score="test.rmse", test="wilcoxon")
```

## Several datasets

```python
datasets = ["sample_data/regression.yaml", "path/to/data"]
several = nirs4all.run(pipeline, datasets, random_state=1)
several.models.summary(each="name")                       # mean, deviation and limits of the scores of each model
several.models.consensus(by="recipe_id", over="dataset")  # one rank over the datasets
```

The errors of two datasets have different units, so the consensus uses the rank in each dataset.

## Show it

```python
result.models.chart("score_bars", score="cv.rmse", file="scores.svg")
result.models.chart("top_models", partition="test", n=3, file="top_models.svg")
result.models.save("comparison.tex", what="compare", score="test.rmse", test="bootstrap", random_state=1)
```

## See Also

- {doc}`analyzing_results` - Choose with the cross-validation, never with the test
- {doc}`custom_metrics` - Compare by your own score
- {doc}`/user_guide/visualization/prediction_charts` - The charts and their options
