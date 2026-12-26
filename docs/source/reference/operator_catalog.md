# Operator catalog: choose a job, then inspect the method

An **operator** is a numerical operation such as SNV, a learner such as PLS, or a sampling rule. A **node** tells the pipeline how to use it: transform features, transform targets, create training copies, tag observations or fit a model. The same transformer under sample augmentation and ordinary preprocessing has different effects on the dataset.

Start from the job you need. Each link below leads to the parameter table and explanation; the corresponding node links lead to a worked recipe, expected result figure, exercise and common mistake.

| Job | Detailed method list | Workflow example |
|---|---|---|
| Correct spectra or change features | {doc}`transforms` | {doc}`nodes/preprocessing` |
| Scale or discretize the target | {doc}`transforms` | {doc}`nodes/y_processing` |
| Predict a number or category | {doc}`models` | {doc}`nodes/model` |
| Assign independent validation units | {doc}`splitters` | {doc}`nodes/split` |
| Diagnose unusual observations | {doc}`filters` | {doc}`nodes/tag` |
| Exclude eligible training observations | {doc}`filters` | {doc}`nodes/exclude` |
| Generate plausible training variants | {doc}`augmentations` | {doc}`nodes/sample_augmentation` |
| Build multiple representations | {doc}`transforms` | {doc}`nodes/feature_augmentation` and {doc}`nodes/concat_transform` |
| Combine sources or fitted predictions | {doc}`models` | {doc}`nodes/branch` and {doc}`nodes/merge` |
| Correct a base prediction | {doc}`models` | {doc}`nodes/residual` |
| Generate alternative recipes | {doc}`generator_keywords` | {doc}`nodes/generators` |
| Inspect spectra, folds, copies or exclusions | {doc}`nodes/charts` | {doc}`/user_guide/visualization/index` |

## Enumerated spectroscopy methods

These are the spectroscopy families maintained by the nirs4all Python library, not UI component counts. A class listed here does not imply native/WASM execution support. For native IDs, supported host/runtime combinations and portable recipes, consult {doc}`/guide/catalog` and {doc}`/guide/languages`.

### Transforms

[roles.SNV](transforms.md#scatter-correction-and-normalization) · [roles.LSNV](transforms.md#scatter-correction-and-normalization) · [roles.RNV](transforms.md#scatter-correction-and-normalization) · [roles.MSC](transforms.md#scatter-correction-and-normalization) · [roles.EMSC](transforms.md#scatter-correction-and-normalization) · [roles.AreaNormalization](transforms.md#scatter-correction-and-normalization) · [roles.Normalize](transforms.md#scatter-correction-and-normalization) · [roles.SimpleScale](transforms.md#scatter-correction-and-normalization) · [roles.SavitzkyGolay](transforms.md#smoothing) · [roles.Gaussian](transforms.md#smoothing) · [roles.WaveletDenoise](transforms.md#smoothing) · [roles.FirstDerivative](transforms.md#derivatives) · [roles.SecondDerivative](transforms.md#derivatives) · [roles.NorrisWilliams](transforms.md#derivatives) · [roles.Derivate](transforms.md#derivatives) · [roles.BaselineCenter](transforms.md#baseline-correction) · [roles.Detrend](transforms.md#baseline-correction) · [PyBaselineCorrection](transforms.md#baseline-correction) · [roles.AsLS](transforms.md#baseline-correction) · [roles.AirPLS](transforms.md#baseline-correction) · [roles.ArPLS](transforms.md#baseline-correction) · [roles.IModPoly](transforms.md#baseline-correction) · [roles.ModPoly](transforms.md#baseline-correction) · [roles.SNIP](transforms.md#baseline-correction) · [roles.RollingBall](transforms.md#baseline-correction) · [roles.IAsLS](transforms.md#baseline-correction) · [roles.BEADS](transforms.md#baseline-correction) · [roles.OSC](transforms.md#orthogonalization) · [roles.EPO](transforms.md#orthogonalization) · [roles.ToAbsorbance](transforms.md#signal-conversion) · [roles.ToAbsorbance](transforms.md#signal-conversion) · [roles.FromAbsorbance](transforms.md#signal-conversion) · [roles.KubelkaMunk](transforms.md#signal-conversion) · [roles.LogTransform](transforms.md#signal-conversion) · [roles.PercentToFraction](transforms.md#signal-conversion) · [roles.FractionToPercent](transforms.md#signal-conversion) · [roles.Wavelet](transforms.md#wavelet-transforms-and-feature-extraction) · [roles.Haar](transforms.md#wavelet-transforms-and-feature-extraction) · [roles.WaveletFeatures](transforms.md#wavelet-transforms-and-feature-extraction) · [roles.WaveletPCA](transforms.md#wavelet-transforms-and-feature-extraction) · [roles.WaveletSVD](transforms.md#wavelet-transforms-and-feature-extraction) · [roles.CARS](transforms.md#feature-selection) · [roles.UVE](transforms.md#feature-selection) · [roles.FlexiblePCA](transforms.md#feature-selection) · [roles.FlexibleSVD](transforms.md#feature-selection) · [roles.Resampler](transforms.md#resampling-and-cropping) · [roles.CropTransformer](transforms.md#resampling-and-cropping) · [roles.ResampleTransformer](transforms.md#resampling-and-cropping) · [roles.IntegerKBinsDiscretizer](transforms.md#target-transforms) · [roles.RangeDiscretizer](transforms.md#target-transforms)

### Models

[AOMPLSRegressor](models.md#adaptive-pls-auto-preprocessing) · [POPPLSRegressor](models.md#adaptive-pls-auto-preprocessing) · [roles.AOMRidgeGlobal](models.md#aom-ridge-and-operator-chains) · [roles.AOMRidgeSuperblock](models.md#aom-ridge-and-operator-chains) · [roles.AOMRidgeActiveSuperblock](models.md#aom-ridge-and-operator-chains) · [roles.AOMRidgeMKLSuperblock](models.md#aom-ridge-and-operator-chains) · [roles.AOMRidgePLSSuperblock](models.md#aom-ridge-and-operator-chains) · [roles.AOMRidgeBlender](models.md#aom-ridge-and-operator-chains) · [roles.AOMChainRidgePLS](models.md#aom-ridge-and-operator-chains) · [roles.PLSRegression](models.md#native-pls-models) · [roles.RobustPLS](models.md#native-pls-models) · [roles.RecursivePLS](models.md#native-pls-models) · [roles.OPLS](models.md#native-pls-models) · [roles.KOPLS](models.md#native-pls-models) · [roles.KernelPLS](models.md#native-pls-models) · [roles.LWPLS](models.md#native-pls-models) · [roles.MBPLS](models.md#native-pls-models) · [roles.SparseSIMPLS](models.md#native-pls-models) · [roles.PLSDA](models.md#native-pls-models) · [roles.OPLSDA](models.md#native-pls-models) · [roles.SparsePLSDA](models.md#native-pls-models) · [OKLMPLS](models.md#kernel-pls-with-featurizers) · [MetaModel](models.md#meta-model-stacking)

### Splitters

[roles.KennardStone](splitters.md#nirs-specific-splitters) · [roles.SPXY](splitters.md#nirs-specific-splitters) · [roles.KMeans](splitters.md#nirs-specific-splitters) · [roles.KBinsStratified](splitters.md#nirs-specific-splitters) · [roles.SystematicCircular](splitters.md#nirs-specific-splitters) · [roles.SPlitSplitter](splitters.md#nirs-specific-splitters) · [roles.SPXYFold](splitters.md#nirs-specific-splitters) · [roles.SPXYGroupFold](splitters.md#nirs-specific-splitters) · [roles.BinnedStratifiedGroupKFold](splitters.md#nirs-specific-splitters) · [KFold](splitters.md#commonly-used-sklearn-splitters) · [StratifiedKFold](splitters.md#commonly-used-sklearn-splitters) · [ShuffleSplit](splitters.md#commonly-used-sklearn-splitters) · [RepeatedKFold](splitters.md#commonly-used-sklearn-splitters) · [LeaveOneOut](splitters.md#commonly-used-sklearn-splitters) · [GroupKFold](splitters.md#commonly-used-sklearn-splitters) · [StratifiedGroupKFold](splitters.md#commonly-used-sklearn-splitters)

### Filters



### Augmentations

[GaussianAdditiveNoise](augmentations.md#noise) · [MultiplicativeNoise](augmentations.md#noise) · [SpikeNoise](augmentations.md#noise) · [HeteroscedasticNoiseAugmenter](augmentations.md#noise) · [LinearBaselineDrift](augmentations.md#baseline-drift) · [PolynomialBaselineDrift](augmentations.md#baseline-drift) · [augmentation.wavelength.wavelength_shift](augmentations.md#wavelength-distortion) · [augmentation.wavelength.wavelength_stretch](augmentations.md#wavelength-distortion) · [augmentation.wavelength.local_warp](augmentations.md#wavelength-distortion) · [augmentation.spectral.magnitude_warp](augmentations.md#spectral-distortion) · [BandPerturbation](augmentations.md#spectral-distortion) · [augmentation.spectral.gauss_jitter](augmentations.md#spectral-distortion) · [augmentation.spectral.unsharp_mask](augmentations.md#spectral-distortion) · [augmentation.spectral.band_mask](augmentations.md#spectral-distortion) · [augmentation.spectral.channel_dropout](augmentations.md#spectral-distortion) · [augmentation.spectral.local_clip](augmentations.md#spectral-distortion) · [augmentation.mixup.mixup](augmentations.md#mixup) · [augmentation.mixup.local_mixup](augmentations.md#mixup) · [ScatterSimulationMSC](augmentations.md#mixup) · [PathLengthAugmenter](augmentations.md#physical--instrumental) · [BatchEffectAugmenter](augmentations.md#physical--instrumental) · [augmentation.scattering.instrument_broaden](augmentations.md#physical--instrumental) · [augmentation.scattering.dead_band](augmentations.md#physical--instrumental) · [TemperatureAugmenter](augmentations.md#environmental) · [augmentation.environmental.moisture](augmentations.md#environmental) · [augmentation.scattering.particle_size](augmentations.md#scattering) · [augmentation.scattering.emsc_distort](augmentations.md#scattering) · [augmentation.edge_artifacts.detector_rolloff](augmentations.md#edge-artifacts) · [augmentation.edge_artifacts.stray_light](augmentations.md#edge-artifacts) · [augmentation.edge_artifacts.edge_curvature](augmentations.md#edge-artifacts) · [augmentation.edge_artifacts.truncated_peak](augmentations.md#edge-artifacts) · [augmentation.edge_artifacts.edge_artifacts](augmentations.md#edge-artifacts) · [augmentation.splines.spline_smoothing](augmentations.md#spline-based) · [Spline_X_Perturbations](augmentations.md#spline-based) · [augmentation.splines.spline_y_perturbations](augmentations.md#spline-based) · [augmentation.splines.spline_x_simplification](augmentations.md#spline-based) · [augmentation.splines.spline_curve_simplification](augmentations.md#spline-based) · [augmentation.random.rotate_translate](augmentations.md#random-geometric) · [Random_X_Operation](augmentations.md#random-geometric)

## Compatible host estimators beyond this list

The nirs4all Python library also accepts compatible sklearn estimators and installed neural frameworks. For regression, useful comparison families include Ridge/Lasso/ElasticNet, PLS, SVR, random forests, boosting, Gaussian processes and a dummy baseline. Classification counterparts include logistic regression, discriminant analysis, PLSDA, SVC, tree ensembles and calibrated probability models. Their input and target constraints still apply; discovery alone does not establish that an estimator is suitable.

Examples connect these choices to experiments: [multiple models](https://github.com/nirs4all/nirs4all/blob/main/examples/user/04_models/U01_multi_model.py), [PLS variants](https://github.com/nirs4all/nirs4all/blob/main/examples/user/04_models/U04_pls_variants.py), [augmentation](https://github.com/nirs4all/nirs4all/blob/main/examples/user/03_preprocessing/U03_sample_augmentation.py), and [CV strategies](https://github.com/nirs4all/nirs4all/blob/main/examples/user/05_cross_validation/U01_cv_strategies.py). Exact constructors, fitting methods and learned attributes are under {doc}`/api/modules`.

## How to use a catalog entry

1. Identify the measurement or prediction question.
2. Open the family reference and compare mechanisms and parameters.
3. Open the node page to understand shape, sample count, fitting population and prediction behavior.
4. Choose your language's supported recipe from {doc}`/guide/languages`.
5. Run the matching example and inspect its expected artifacts before composing a larger pipeline.

For several sources, repeated scans and target masks, use {doc}`/guide/datasets` and {doc}`/user_guide/pipelines/multi_source`. Preserve sample identity and source schema throughout.
