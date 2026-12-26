# Models of R and of Other Languages

A recipe can name a model of another language beside the objects of Python. nirs4all makes the
folds, the selection and the scores, and starts one R process that fits this model.

```python
import os

import nirs4all
from n4m import roles
from sklearn.model_selection import KFold

os.environ["NIRS4ALL_HOST_R"] = "/usr/bin/Rscript"

result = nirs4all.run(
    [
        roles.SNV(),
        KFold(5, shuffle=True, random_state=1),
        {"model": {"class": "r:mixOmics::pls", "params": {"ncomp": 8}}},
    ],
    "sample_data/regression.yaml",
    random_state=1,
)
print(result.operators)
result.export("model.n4a")
```

`NIRS4ALL_HOST_R` is the path of the `Rscript` of an R that has the packages `nirs4all` and
`mixOmics`. Without it, the recipe is refused before any fit.

`result.operators` gives, for each step that a library ran, the `operator`, the `library` with its
version, the path of the `program` and the `version` of the language.

| Name | Model |
| --- | --- |
| `r:mixOmics::pls`, `spls`, `plsda`, `splsda` | The PLS models of mixOmics |
| `r:pls::plsr`, `r:pls::pcr` | PLS and PCR of the package pls |
| `r:stats::lm`, `r:glmnet::glmnet`, `r:ranger::ranger` | Linear model, elastic net with one `lambda`, random forest |
| `r:<package>::<function>` | A function of your package that returns a `nirs4all_controller()` |

Models of both languages can stand in one `_or_`, or in the branches of one stack: they have the same folds, and one table
of scores.

The parameters have the names of R. The file `model.n4a` holds the fitted R model. To predict
with it, from Python or from another language, the same variable must name an R with the same
packages. Open only the files that you trust.

## Octave and JavaScript

| Name | Variable | What you write |
| --- | --- | --- |
| `octave:mymodel` | `NIRS4ALL_HOST_OCTAVE`, the path of `octave-cli` | A function `mymodel` that fits and predicts |
| `javascript:./models.js#ridge` | `NIRS4ALL_HOST_JAVASCRIPT`, the path of Node.js | An object with `fit` and `predict` |

## The same recipe from another language

The same recipe runs from R, Octave, Node.js and Rust. There, write `python:` before the name of a
class, as `python:sklearn.preprocessing.MinMaxScaler`, and give the path of this Python in
`NIRS4ALL_HOST_PYTHON`. The page
[Operators of several languages](https://github.com/GBeurier/nirs4all-core/blob/main/docs/host_programs.md)
of nirs4all-core has the form of these functions, and how to add another language.

## See also

- [U09: Models of R](https://github.com/GBeurier/nirs4all/blob/main/examples/user/04_models/U09_models_of_r.py): two models of R and one of scikit-learn on the same folds
- {doc}`/guide/languages`: the whole work in each language
