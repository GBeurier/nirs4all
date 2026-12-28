"""Regenerate scoring.json with NumPy and scikit-learn. No nirs4all imports."""
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn import metrics as sk

SEED = 18033
rng = np.random.default_rng(SEED)
cases = []
rules = [
    "Regression arrays average the scores of the targets equally. RMSECV pools the squared errors of all measured cells, so that each error counts once (nirs4all 1.10.0).",
    "A validation fold with constant truth withholds R2 because it cannot rank by explained variation. Descriptive R2 follows scikit-learn force_finite, and needs two observations.",
    "Missing targets are excluded per target before scoring. Numeric text is measured for regression. Arrays require measured numeric rows.",
    "Class codes follow the model's declared column order. A single binary column gives the second probability. The first maximum wins a tie.",
    "Specificity is recall of the declared negative class, zero without negatives. Multiclass specificity averages one-vs-rest over observed or predicted classes.",
    "A model trained on just one class cannot score the held-out class by log loss. The pool gives the missing class a zero probability before clipping.",
    "If the complete models disagree on column order, use sorted labels to give every fold order the same negative class.",
    "As in nirs4all 1.10.0, precision, recall and F1 use support weights. AUC weights one-vs-rest scores by support, so absent classes contribute nothing.",
]


def number(value):
    return float(value) if np.isfinite(value) else None


def regression(y, p):
    def scores(a, b):
        known = [i for i, t in enumerate(a) if t is not None]
        a, b = np.array(a, float)[known], np.array(b)[known]
        return dict(mse=sk.mean_squared_error(a, b), rmse=sk.root_mean_squared_error(a, b),
                    mae=sk.mean_absolute_error(a, b), r2=sk.r2_score(a, b),
                    explained_variance=sk.explained_variance_score(a, b),
                    median_ae=sk.median_absolute_error(a, b), max_error=sk.max_error(a, b))

    columns = [scores(a, b) for a, b in zip(zip(*y), zip(*p))]
    mean = {k: number(np.mean([s[k] for s in columns])) for k in columns[0]}
    entry = dict(task="regression", truth=y, predicted=p, expected=mean)
    if len(columns) > 1:
        entry["columns"] = [{k: number(v) for k, v in s.items()} for s in columns]
    return entry


def classification(names, y, p, prob=None):
    a, b = (np.array([names.index(x) for x in rows]) for rows in (y, p))
    scores = dict(accuracy=sk.accuracy_score(a, b), balanced_accuracy=sk.balanced_accuracy_score(a, b),
                  matthews_corrcoef=sk.matthews_corrcoef(a, b), cohen_kappa=sk.cohen_kappa_score(a, b),
                  hamming_loss=sk.hamming_loss(a, b), jaccard=sk.jaccard_score(a, b, average="weighted"))
    for avg in ("weighted", "macro", "micro"):
        values = sk.precision_recall_fscore_support(a, b, average=avg, zero_division=0)
        for key, value in zip(("precision", "recall", "f1"), values):
            scores[key if avg == "weighted" else f"{key}_{avg}"] = value
    if len(names) == 2:
        scores["specificity"] = sk.recall_score(a, b, pos_label=0, zero_division=0)
    else:
        classes = np.union1d(a, b)
        scores["specificity"] = np.mean([sk.recall_score(a != c, b != c, zero_division=0) for c in classes])
    entry = dict(task="classification", class_labels=names, truth=y, predicted=p)
    if prob is not None:
        entry["probabilities"] = prob
        dist = np.array(prob)
        if dist.ndim == 1:
            dist = np.column_stack((1 - dist, dist))
        scores["log_loss"] = sk.log_loss(a, dist, labels=np.arange(len(names)))
        if len(np.unique(a)) == 1:
            scores["roc_auc"] = np.nan
        elif len(names) == 2:
            scores["roc_auc"] = sk.roc_auc_score(a, dist[:, 1])
        else:
            labels, counts = np.unique(a, return_counts=True)
            scores["roc_auc"] = np.average([sk.roc_auc_score(a == c, dist[:, c]) for c in labels], weights=counts)
    entry["expected"] = {k: number(v) for k, v in scores.items()}
    return entry


def generate():
    for width in (1, 2, 3):
        for i in range(24):
            y = rng.integers(-4, 6, (1 + i % 8, width))
            p = rng.integers(-4, 6, y.shape)
            if i % 6 == 0:
                y[:, 0] = 2
            if i % 7 == 0:
                p = y.copy()
            y = y.tolist()
            if i % 4 == 2:
                y[0][0] = None
                y[1][0] = str(y[1][0])
            cases.append(regression(y, p.tolist()))

    for axis in ([2, 10, 19], ["oak", "fir", "ash"], ["2", "10", "01"]):
        for size in (2, 3):
            for i in range(30):
                names = axis[:size]
                if i % 2:
                    names.reverse()
                n = 1 + i % 8
                y = rng.integers(size - int(i % 3 == 0), size=n)
                p = rng.integers(size - int(i % 5 == 0), size=n)
                prob = None
                if i % 3 != 1:
                    weights = rng.integers(1, 5, (n, size))
                    weights[0] = 1
                    p = weights.argmax(axis=1)
                    dist = weights / weights.sum(axis=1, keepdims=True)
                    prob = (dist[:, 1] if size == 2 and i % 2 else dist).tolist()
                cases.append(classification(names, [names[k] for k in y], [names[k] for k in p], prob))

    # Each pool refers to three individual cases. Replay all six orders.
    pools = []
    for names in ([0, 1], ["10", "2"], ["01", "10", "2"], [2, 10, 19]):
        for reverse in (False, True):
            axis = names[::-1] if reverse else names
            a, b = axis[:2]
            last = axis[-1]
            folds = [classification(axis, [a], [b], [[0., 1.] + [0.] * (len(axis) - 2)]),
                     classification(axis, [b, a], [a, b], [0.25, 0.75] if len(axis) == 2 else
                                    [[0.75, 0.25, 0.], [0.25, 0.75, 0.]]),
                     classification(axis, [last, b, last], [last] * 3, [[0.] * (len(axis) - 1) + [1.]] * 3)]
            ids = list(range(len(cases), len(cases) + 3))
            cases.extend(folds)
            full = [row for f in folds for row in f["probabilities"]]
            full = [r if isinstance(r, list) else [1 - r, r] for r in full]
            pooled = classification(axis, [a, b, a, last, b, last], [b, a, b, last, last, last], full)
            pool = dict(cases=ids, class_labels=axis, expected=pooled["expected"])
            pools.extend([pool, dict(pool, partial=True)])
            if not reverse:
                # The last model uses the opposite column order for the same predictions.
                last_fold = folds[2]
                flipped = classification(axis[::-1], last_fold["truth"], last_fold["predicted"],
                                         [row[::-1] for row in last_fold["probabilities"]])
                pools.append(dict(pool, cases=[*ids[:2], len(cases)]))
                cases.append(flipped)
    for width in (1, 2, 3):
        ids = [24 * (width - 1) + i for i in (0, 1, 3)]
        y, p = ([row for i in ids for row in cases[i][key]] for key in ("truth", "predicted"))
        pools.append(dict(cases=ids, expected=regression(y, p)["expected"],
                          rmsecv=sk.root_mean_squared_error(np.ravel(y), np.ravel(p))))
    return pools


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        pools = generate()
    header = dict(sklearn=sklearn.__version__, seed=SEED, rules=rules,
                  orders=list(itertools.permutations(range(3))))
    text = json.dumps(header, indent=2)[:-2]
    for key, rows in (("cases", cases), ("pools", pools)):
        lines = [json.dumps(row, separators=(",", ":"), allow_nan=False) for row in rows]
        text += ',\n  "' + key + '": [\n    ' + ",\n    ".join(lines) + "\n  ]"
    Path(__file__).with_suffix(".json").write_text(text + "\n}\n", encoding="utf-8")
