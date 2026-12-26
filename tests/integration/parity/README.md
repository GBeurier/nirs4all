# Recipes with known answers

These tests give recipes to `nirs4all.run` and compare the answers with numbers that nirs4all did not compute:

- `test_recipes.py` runs every registered recipe and compares the final model with what nirs4all 1.10 predicted. The
  measurements are in `fixtures/historical_dual_observations.json`.
- `test_ported_b_registry_cv_evidence.py` computes the folds, the scores and the predictions of the same recipes with
  scikit-learn.
- The other files compare one kind of recipe with independent fits: stacking, residual models, separation branches,
  augmentation, exclusion, splitters and archives.

A recipe is registered in one of the `cases_*.py` files. Never write a new expected number from the answer of the
code under test: compute it with another library.

```bash
python -m pytest -n 4 tests/integration/parity/test_recipes.py
```
