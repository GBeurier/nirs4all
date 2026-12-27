# 9. Choose transforms and models for a reason

**Your goal:** connect a visible measurement problem to a candidate operation, then test whether that choice helps held-out predictions. Begin with a simple baseline; complexity should answer a specific question.

A preprocessor changes what the model sees. A model changes the relation you try to learn. A smooth spectrum or a low training error is not, by itself, evidence of better future predictions.

| Role | Reference | Questions to answer |
|---|---|---|
| Preprocessing of spectra | {doc}`/reference/transforms` | Does it learn from the rows? Does it need evenly spaced wavelengths? |
| Regression and classification | {doc}`/reference/models` | One or several targets? Does it need scaled features? |
| Folds | {doc}`/reference/splitters` | What is the independent unit? |
| Filters and selection | {doc}`/reference/filters` | Which rows or columns leave the training? |
| Augmentation | {doc}`/reference/augmentations` | Is the change plausible for this instrument? |
| Choices and searches | {doc}`/reference/generator_keywords` | How many candidates? |

The methods of `n4m` run in every language: the [catalog of Methods](https://github.com/GBeurier/nirs4all-methods/tree/main/catalog) lists their names and parameters. In Python, the {doc}`operator catalog </reference/operator_catalog>` also has those of the Python libraries.

An **operator** is a computation, and a **node** gives it a place in the recipe. The place counts: the same noise is a preprocessing as a step, and makes new training rows inside `sample_augmentation`.

## Learn preprocessing by observing its effect

```{figure} /assets/guide/preprocessing.svg
:alt: Spectra [1,2,3] and [3,5,7] have different offset and scale, but both become approximately [-1.225,0,1.225] after SNV.

**SNV changes values without adding rows or columns.** Spectrum A has mean 2 and population standard deviation about 0.816; B has mean 5 and standard deviation about 1.633. After subtracting the mean and dividing by the spread, their normalized shapes coincide. These three-point spectra illustrate the arithmetic, not predictive performance.
```

SNV subtracts each spectrum's own mean and divides by its own standard
deviation. MSC instead fits a reference spectrum from training rows and
estimates each row's offset and slope against that reference. A derivative
removes a constant offset but amplifies short-scale noise. Consequently,
SNV, MSC and derivatives address related problems through different mechanisms.
Evaluate them as alternatives before chaining all of them.

| Observation in raw data | Candidate experiment | What to inspect after fitting |
|---|---|---|
| Additive offset or gain between repeated acquisitions | SNV, MSC, EMSC | Whether relevant concentration differences were also removed |
| Smooth baseline drift | Detrend, polynomial or asymmetric baseline correction | Peak integrity and residual baseline |
| High-frequency detector noise | Savitzky–Golay, Gaussian, wavelet denoising | Narrow peaks, boundaries, smoothing bias |
| Broad background conceals slopes or shoulders | Smoothed first/second derivative | Noise amplification and wavelength spacing |
| Dense correlated wavelengths | PLS, PCA/SVD followed by a model | Validation error versus retained dimensions |
| Many irrelevant channels | CARS, MCUVE, sparse/interval PLS | Selection stability across training folds |
| Sensor grids differ | Physical resampling and documented cropping | Grid overlap, extrapolation and coordinate units |

{doc}`/reference/transforms` has the families, their parameters and an example that runs. {doc}`/examples/user/preprocessing` compares them.

## Choose model complexity by evidence

```{figure} /assets/guide/model_selection.svg
:alt: Illustrative training error decreases with more PLS components while validation error reaches its minimum at four components and then increases.

An illustrative capacity curve, computed from explicit synthetic formulas.
The validation minimum is four components. No measured benchmark is represented.
```

PLS learns directions that relate X to y; PCA learns directions of high X
variance without looking at y. Increasing components may explain more training
variation while worsening generalization. A component count must also fit the
rank and sample count of the smallest training fold. Search on development
folds, then score the selected complete predictor on independent test data.

| Family | Useful hypothesis | Main cost or failure mode |
|---|---|---|
| PLS/SIMPLS/IKPLS | A few latent directions capture a mostly linear calibration | Too many components fit noise; scaling conventions affect coefficients |
| Ridge/linear regression | Many correlated predictors have a smooth linear effect | Regularization and feature scaling need validation |
| Sparse/interval PLS | Only some wavelengths carry stable predictive information | Channel selection can be unstable on small folds |
| OPLS/OSC plus PLS | A large part of X variation is unrelated to y | Supervised filtering must stay inside training folds |
| Kernel PLS/SVR | Relationships are nonlinear but samples are limited | Kernel scale and regularization are sensitive; dense kernels use quadratic memory |
| Random forests/boosting | Thresholds and interactions matter | Extrapolation outside training ranges is weak |
| AOM/POP | Preprocessing choice should be learned with the calibration | Internal model selection adds CV and resource cost |
| MBPLS/early fusion | Sources contain complementary feature information | Large or highly scaled blocks can dominate |
| Stacking/late fusion | Source-specific predictors make complementary errors | The final model must learn from out-of-fold predictions |
| Neural models | Enough data justify representation learning | Dependency, device, stochasticity and fitted-artifact profile |

{doc}`/reference/models` has the parameters, and {doc}`/examples/user/models` runs the families. For classes, use a
classifier and its metrics, not a regression with a threshold.

## Augmentation is an assumption about future measurements

```{figure} /assets/guide/augmentation.svg
:alt: Eight training rows plus two generated versions per row produce 24 fitting rows; the four validation rows remain unchanged.

**Augmentation adds training variations, not independent evidence.** Eight originals plus sixteen derived rows give 24 rows used for fitting. All versions keep their original specimen relationship. The four held-out validation observations receive no synthetic siblings.
```

Specify a plausible nuisance mechanism: noise level, instrument offset,
wavelength drift, missing detector band or optical path length. Choose its
magnitude in the units used by the input. A perturbation that destroys the
target relationship creates mislabeled training data. Augment training rows
after their independent origins have been separated from validation; compare
against an unaugmented baseline using identical folds. See {doc}`/reference/augmentations`.

## Estimate a search before running it

```{figure} /assets/guide/search_budget.svg
:alt: Three preprocessing choices, four component counts and two seeds produce 24 recipes; five folds require 120 model fits before refit.

Cartesian search arithmetic: 3 × 4 × 2 = 24 recipes. Five evaluation folds
multiply this to 120 model fits; nested CV and adaptive banks add further fits.
```

Alternatives generate separate candidate recipes. Branches keep multiple
paths within a recipe. This distinction determines both the computational
budget and what gets exported. Start with a small reproducible grid and a
simple baseline. Introduce adaptive optimization, structural search and
ensembles only when the prior experiment identifies a reason to do so.
{doc}`pipelines` and {doc}`/reference/nodes/generators` explain the words.

## Open a worked node before choosing its parameters

| I need to… | Open… | Observe… |
|---|---|---|
| Remove spectrum-wise offset/gain | {doc}`preprocessing </reference/nodes/preprocessing>` | Raw versus corrected spectra |
| Scale a target and return original units | {doc}`target processing </reference/nodes/y_processing>` | Model-scale y versus final predictions |
| Compare model sizes | {doc}`generators </reference/nodes/generators>` | Expanded list of candidate recipes |
| Keep complementary sources | {doc}`branch </reference/nodes/branch>` and {doc}`merge </reference/nodes/merge>` | Each source's columns and the joined matrix |
| Combine distinct predictors | {doc}`prediction merge </reference/nodes/merge>` | OOF prediction columns used by the final model |
| Simulate plausible acquisition noise | {doc}`sample augmentation </reference/nodes/sample_augmentation>` | Derived rows and unchanged origin relationships |
| Select or flag suspicious observations | {doc}`tag </reference/nodes/tag>` and {doc}`exclude </reference/nodes/exclude>` | Which training observations remain |
| Correct a base model's remaining error | {doc}`residual model </reference/nodes/residual>` | Base estimate plus learned correction |

**Checkpoint:** explain which nuisance your operation addresses, what values or dimensions it changes, and how you will compare it with the baseline. Continue to {doc}`languages`.
