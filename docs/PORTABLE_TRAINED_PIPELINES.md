# Trained n4m pipelines between R and Python

`nirs4all_export_trained_pipeline()` writes a JSON document without RDS, pickle or
executable code. `nirs4all_import_trained_pipeline()` checks the recipe, the
preprocessing state, the SHA-256 digests, the N4MM descriptor and the dimensions
before it predicts. `PortableN4MTrainedPipeline` of the Python package `nirs4all`
reads the same document.

| Schema | Model | Portable content | Retraining |
|---|---|---|---|
| `nirs4all.n4m.trained_pipeline.v1` | PLS SIMPLS, one numeric target | Recipe, MSC/EMSC references and PLS N4MM; embedded SNV→SG profile under conditions | Recipe fitted again in each host |
| `nirs4all.n4m.trained_pipeline.v2` | sparse PLS-DA, at least two text classes | Recipe, MSC/EMSC references, multiclass affine N4MM and label order | New sparse PLS-DA fitted on the new rows, without the old weights |
| `nirs4all.n4m.trained_pipeline.v3` | PLS SIMPLS with an external SPA | Ranked SPA indices, zero-based in the file, and PLS N4MM | SPA and PLS fitted again on the new rows |
| `nirs4all.n4m.trained_pipeline.v4` | PLS SIMPLS with an external generic selector | Ranked indices, zero-based in the file, and PLS N4MM | Selector and PLS fitted again on the new rows |
| `nirs4all.n4m.trained_pipeline.v5` | Thirteen affine MethodResult regressions, N-PLS included, one numeric target | Recipe, external states of MSC/EMSC, selectors and branches, recipe assertion, affine N4MM for prediction only | Method fitted again from the recipe on the new rows |
| `nirs4all.n4m.trained_pipeline.v8` | Any linear recipe of n4m roles (`n4m:<id>`): sample filters, transformers or selectors, then one regressor (one or more targets) or one classifier | Recipe, one N4ME state per fitted step (base64 and SHA-256), `class_names` of the classifier; additive fields `feature_names`, and `contains_training_rows` per state | Recipe fitted again by the native role pipeline of n4m |

For v2, the N4MM output is a `samples × classes` matrix of *scores*. The controller
takes the first class with the highest score and computes, on request, an uncalibrated
softmax. The recipe and the ordered list of classes must travel with the bytes: an N4MM
alone is not enough to decode the labels. Both hosts use n4m for the spectral
computations and the model scores, and the validation rows are left out of the
MSC/EMSC fit.

The affine N4MM descriptor v2 attests the number of features, the number of classes and
the prediction equation. It does **not** attest that this equation comes from sparse
PLS-DA, nor `n_components`, the penalty or the class names. The producer declares these
facts in the manifest. The SHA-256 digests detect an accidental change of the document.
They are not a signature or a proof of origin: a malicious producer can compute them
again. Load only files from a source that you trust.

In v5, `fit_recipe_assertion` declares the class of the recipe for retraining. The affine
N4MM does not prove which method produced its coefficients. Both hosts check the digests,
the recipe class, the transformed dimensions and the affine N4MM profile without an
embedded pipeline. Named columns must keep exactly their names and their order for
prediction and retraining. The descriptor that the R binding sees has no
`training_samples`, unlike the Python inspection. R therefore cannot require a positive
value on import, although its own exports always carry the number of fitted rows. This
difference does not change the prediction-only scope of the binary.

In v8, the pipeline itself is the native role pipeline of n4m (ABI 2.14). n4m validates
the recipe (order of the roles, final model), passes all the columns of `y` to the
supervised steps, filters training rows only, and refuses on import a state that
contradicts the recipe (method, resolved parameters, widths). The R package only writes
and reads the JSON. Two fields are additive. `feature_names` holds the column names of
`X`, written when the training matrix has them: prediction then refuses a renamed or
moved column, and a matrix without names stays positional. `contains_training_rows` is
given per state. A state that keeps training rows (kernel or local models) is exported
only with `allow_training_rows = TRUE`. Earlier v8 documents without these fields can
still be read.

This bounded format is not a DAG-ML archive V2/V3: it carries no FoldSet, out-of-fold
predictions, selection, sample identities or training lineage. It does not make the R
models of `ranger`, `glmnet` or `torch` portable. The JSON/YAML recipes of these
controllers stay specific to R.
