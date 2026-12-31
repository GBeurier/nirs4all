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


# Fixed inputs to sklearn.metrics. The first nine distributions of PLS logistic are
# out of fold, followed by three test predictions. Fold 1 lacks the middle class.
PROBABILITIES = {
    2: [
        [0.9996747162662042, 0.0003252837337959125],
        [0.9995916725493287, 0.00040832745067122906],
        [0.9994874389533034, 0.0005125610466965861],
        [0.0024732898873086008, 0.9975267101126913],
        [0.002018711507460658, 0.9979812884925394],
        [0.0016475443805006593, 0.9983524556194994],
        [0.9979759453957722, 0.0020240546042278626],
        [0.00038443002889603943, 0.999615569971104],
        [0.00031230857214584835, 0.9996876914278541],
        [0.9969811591025592, 0.0030188408974406783],
        [0.0004777701391180792, 0.999522229860882],
        [0.9954217786024541, 0.004578221397545881],
    ],
    3: [
        [0.9954976172610936, 0.004502382643799746, 9.510656081095429e-11],
        [0.9947725431428093, 0.0052274567262875354, 1.3090331267649147e-10],
        [0.9939314132282319, 0.0060685865916158006, 1.801523198569189e-10],
        [0.6361461176250731, 0.0, 0.3638538823749269],
        [0.001410230643189365, 0.0, 0.9985897693568107],
        [0.5861798337048352, 0.0, 0.4138201662951648],
        [0.9923756524882544, 0.007624346461097817, 1.0506476353975502e-09],
        [4.520592494941062e-10, 0.004612235880188548, 0.9953877636677523],
        [3.3046474388623125e-10, 0.003942356065034942, 0.9960576436045002],
        [0.9869407952408209, 0.013059195958851496, 8.80032758435722e-09],
        [0.007123094322689258, 0.9825616207434479, 0.01031528493386296],
        [0.9826641630978352, 0.01733582113096185, 1.577120287265995e-08],
    ],
}


def recipes():
    """Nine training rows in three folds. The last three are the independent test."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    train, test = np.arange(9), np.arange(9, 12)
    folds = {f"fold{i}": rows for i, rows in enumerate(np.split(train, 3))}
    for size in (2, 3):
        y = np.array([0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0])
        if size == 3:
            y[[4, 7, 8]] = 2
        measured = 10 + 2 * y + np.arange(12) * .01
        x = measured + np.arange(12) * .02
        x[10] = 12.2
        labels = {"text": ["ash", "fir", "oak"], "integer": [2, 10, 19], "digits": ["01", "02", "10"]}
        if size == 2:
            labels["boolean"] = [False, True]

        for model in ("pls_lda", "pls_logistic"):
            axis = list(range(size))
            decision = y.copy()
            if size == 3:
                decision[3] = 0
                decision[5] = 2 if model == "pls_lda" else 0
            decision[10] = 1
            proba = np.array(PROBABILITIES[size]) if model == "pls_logistic" else None
            expected = {}
            for key, rows in {**folds, "avg": train, "final": test}.items():
                prob = None if proba is None else proba[rows].tolist()
                entry = classification(axis, y[rows].tolist(), decision[rows].tolist(), prob)
                expected[key] = entry["expected"]
            for kind in [*labels, "learned", "fixed", "selected", "both"]:
                values = np.array(labels[kind])[y] if kind in labels else measured
                if kind in ("selected", "both"):
                    values = np.column_stack((size - 1 - y, y))
                yield dict(name=f"{kind}-{size}-{model}", model=model, kind=kind, x=x[:, None].tolist(),
                           targets=values.reshape(12, -1).T.tolist(), classes=labels.get(kind, axis)[:size],
                           truth=y.tolist(), expected=expected)

            if size == 2 and model == "pls_logistic":
                common = dict(model=model, x=x[:, None].tolist(), classes=axis, truth=y.tolist(), expected=expected)
                yield dict(common, name="text-measurement", kind="measured", targets=[measured.astype(str).tolist()])
                # The middle test row is above the second cut but below the first.
                amounts = measured.copy()
                amounts[10] = 12.1
                truth = y.copy()
                truth[10] = 1
                final = classification(axis, truth[test].tolist(), decision[test].tolist(), proba[test].tolist())
                yield dict(common, name="two-cuts", kind="cuts", targets=[(200 - amounts).tolist(), amounts.tolist()],
                           truth=truth.tolist(), expected=dict(expected, final=final["expected"]))
                known = test[1:]
                final = classification(axis, y[known].tolist(), decision[known].tolist(), proba[known].tolist())
                masked = y.tolist()
                masked[9] = None
                yield dict(common, name="masked-class", kind="masked", targets=[masked], expected=dict(expected, final=final["expected"]))

    x = np.arange(12, dtype=float).reshape(-1, 1)
    for width in (1, 2):
        for kind in ("plain", "scale", "log", "missing"):
            y = np.array([[i + 1 + i % 3, 1 + (i * 3) % 7] for i in range(12)], float)[:, :width]
            predicted = np.empty_like(y)
            for rows in [*folds.values(), test]:
                fit = np.setdiff1d(train, rows)
                scale = StandardScaler().fit(y[fit])
                targets = scale.transform(y[fit]) if kind == "scale" else y[fit]
                if kind == "log":
                    targets = np.log(targets)
                p = Ridge(alpha=.3).fit(x[fit], targets).predict(x[rows]).reshape(-1, width)
                if kind == "log":
                    p = np.exp(p)
                predicted[rows] = scale.inverse_transform(p) if kind == "scale" else p
            truth = y.tolist()
            if kind == "missing":
                truth[9][0] = None
            expected = {}
            for key, rows in {**folds, "avg": train, "final": test}.items():
                entry = regression([truth[i] for i in rows], predicted[rows].tolist())
                expected[key] = entry["expected"]
                if key == "final":
                    columns = entry.get("columns", [entry["expected"]])
            yield dict(name=f"{kind}-{width}-ridge", model="ridge", kind=kind, x=x.tolist(),
                       targets=list(zip(*truth)), truth=truth, expected=expected, columns=columns)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        pools = generate()
        runs = list(recipes())
    header = dict(sklearn=sklearn.__version__, seed=SEED, rules=rules,
                  orders=list(itertools.permutations(range(3))))
    text = json.dumps(header, indent=2)[:-2]
    for key, rows in (("cases", cases), ("pools", pools), ("recipes", runs)):
        lines = [json.dumps(row, separators=(",", ":"), allow_nan=False) for row in rows]
        text += ',\n  "' + key + '": [\n    ' + ",\n    ".join(lines) + "\n  ]"
    Path(__file__).with_suffix(".json").write_text(text + "\n}\n", encoding="utf-8")
