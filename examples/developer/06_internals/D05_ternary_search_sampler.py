"""
D05 - Ternary Search of a Whole Number
=======================================

The score of a PLS model often has one best number of components: it gets better
up to that number, and worse after it. The sampler `ternary` uses this shape. It
tries two values, drops the third of the range that cannot hold the best one, and
starts again.

This tutorial covers:

* A ternary search of the number of components
* A search in two phases: ternary, then TPE around the best values
* When another sampler is better

Prerequisites
-------------
- 04_models/U02_hyperparameter_tuning for the search of parameters

Duration: ~2 minutes
Difficulty: ★★★☆☆
"""

import argparse

from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all

parser = argparse.ArgumentParser(description="D05 Ternary Search Example")
parser.add_argument("--plots", action="store_true", help="(unused)")
parser.add_argument("--show", action="store_true", help="(unused)")
args = parser.parse_args()


def search(title: str, **options):
    """Search the number of components, and print the trials of the final search."""
    result = nirs4all.run(
        [
            roles.SNV(),
            KFold(n_splits=3, shuffle=True, random_state=42),
            {"model": PLSRegression(), "finetune_params": {"seed": 42, "model_params": {"n_components": ("int", 1, 30)}, **options}},
        ],
        dataset="sample_data/regression.yaml",
        name=title,
        verbose=0,
    )
    print(f"\n{title}")
    trials = result.searches
    print(trials[trials["fold"] == "refit"][["trial", "params.n_components", "score"]].to_string(index=False))
    print(f"  Best: {result.best.refit_params}, test RMSE {result.best.score('test.rmse'):.4f}")


print("=" * 60)
print("D05 - Ternary Search of a Whole Number")
print("=" * 60)

search("Ternary search", n_trials=12, sampler="ternary")

# The first phase finds the region, and the second one tries values around the best.
search("Ternary search, then TPE", phases=[{"n_trials": 8, "sampler": "ternary"}, {"n_trials": 5, "sampler": "tpe"}])

print("""
Which sampler?

  ternary   a whole number with one best region, such as n_components or n_neighbors
  tpe       several parameters, or a parameter with several good regions
  sobol     a regular coverage of the ranges
  random    a first look, or many parameters

A class or a name, such as a kernel, has no order: use tpe or random for it.
""")
