# Move from 1.6 (Python)

This page is for people with scripts written for nirs4all 1.6. Two versions changed these scripts:

- 1.7 moved the spectral methods to the package `n4m`, which is installed with nirs4all. This page has the new name of
  each of them.
- 1.11 runs every recipe with Core. Read {doc}`python_1_11` after this page: it has the options of `run`, the results,
  the workspace, the charts and the command line. Its column "1.10" is also true for 1.6, unless this page says
  something else. The results changed again after 1.11: read {doc}`from_1_11` last.

The column "Same values" compares 1.6.1 with n4m 1.11 on the same simulated spectra. "Yes" means a relative difference below
0.00001 %.

## Import the methods from n4m

An old import such as `from nirs4all.operators.transforms import MultiplicativeScatterCorrection` gives an
`ImportError`. Write this at the top of your script, then copy the middle column of the tables:

```python
from n4m import roles
```

These rules are the same for all the methods:

| 1.6 | Today |
| --- | --- |
| `SavitzkyGolay(15, 2)` | Write the name of each parameter: `roles.SavitzkyGolay(window_length=15, polyorder=2, mode="interp")` |
| `random_state=1` | `seed=1` |
| `copy=False` | Remove it: a method never changes its input |
| `gain_range=(0.9, 1.1)` | Two parameters: `gain_lo=0.9, gain_hi=1.1`. Their names are in the tables |
| `transform(X)` without `fit` | `fit(X)` first, or `fit_transform(X)` |
| `inverse_transform(X)` | The reverse method, such as `roles.FromAbsorbance()` after `roles.ToAbsorbance()` |
| `backend="jax"` | Remove it: these methods run on the processor |
| `StandardNormalVariate(axis=0)`, `RobustStandardNormalVariate(axis=0)` | Not in n4m. `StandardScaler()` or `RobustScaler()` of scikit-learn, which are other methods: they learn from the training rows |
| `"class": "nirs4all.operators.transforms.FirstDerivative"` in a JSON or YAML recipe | `"class": "n4m.roles.FirstDerivative"` for Python, or `"class": "n4m:preprocessing.derivatives.first_derivative"` for every language |

## Preprocessing

`SNV`, `SavitzkyGolay` and `IdentityTransformer` are in {doc}`python_1_11`.

| 1.6 | Today | Same values |
| --- | --- | --- |
| `MultiplicativeScatterCorrection()`, `MSC()` | `roles.MSC()` | yes |
| `ExtendedMultiplicativeScatterCorrection()`, `EMSC()` | `roles.EMSC()` | yes |
| `RobustStandardNormalVariate()`, `RNV()` | `roles.RNV()` | yes |
| `LocalStandardNormalVariate()` | `roles.LSNV()` | yes |
| `AreaNormalization()` | `roles.AreaNormalization()` | yes |
| `Normalize(feature_range=(0, 1))` | `roles.Normalize(feature_min=0, feature_max=1)` | yes |
| `SimpleScale()` | `roles.SimpleScale()` | yes |
| `Baseline()` | `roles.BaselineCenter()` | yes |
| `LogTransform()` | `roles.LogTransform()` | yes |
| `FirstDerivative()` | `roles.FirstDerivative()` | yes |
| `SecondDerivative()` | `roles.SecondDerivative()` | yes |
| `NorrisWilliams(deriv=2)` | `roles.NorrisWilliams(derivative_order=2, formulation="smooth_then_difference")` | yes |
| `Gaussian()` | `roles.Gaussian(order=2, sigma=1)` | yes |
| `Detrend(bp=[20])` | `roles.Detrend(bp=(20,))` | yes |
| `Derivate()` | `roles.Derivate()` | no: the difference between neighbours, with one column less for each order |
| `ASLSBaseline()` | `roles.AsLS()` | yes |
| `AirPLS()` | `roles.AirPLS(edge_fraction=0, edge_weight=0)` | yes |
| `ArPLS()` | `roles.ArPLS(lam=1e6)` | yes |
| `IASLS()` | `roles.IAsLS()` | yes |
| `ModPoly()` | `roles.ModPoly(polyorder=5, reference_spectrum="previous", stop_rule="baseline_change")` | yes |
| `IModPoly()` | `roles.IModPoly(polyorder=5, deviation_points="all", tol=0.001)` | yes |
| `SNIP()` | `roles.SNIP(max_half_window=40, decreasing=True)` | yes |
| `RollingBall()` | `roles.RollingBall(half_window=50, smooth_half_window=50, edge_mode="linear_extrapolate")` | yes |
| `BEADS()` | `roles.BEADS(lam_0=1, lam_1=1, lam_2=1, tol=0.01)` | yes |
| `ToAbsorbance()` | `roles.ToAbsorbance()` | yes |
| `ToAbsorbance(source_type="reflectance%")` | `roles.ToAbsorbance(is_percent=True)` | yes |
| `ReflectanceToAbsorbance()` | `roles.ToAbsorbance(epsilon=1e-8)` | yes |
| `FromAbsorbance(target_type="reflectance%")` | `roles.FromAbsorbance(is_percent=True)` | yes |
| `PercentToFraction()`, `FractionToPercent()` | `roles.PercentToFraction()`, `roles.FractionToPercent()` | yes |
| `KubelkaMunk()`, and its `inverse_transform` | `roles.KubelkaMunk()`, `roles.FromKubelkaMunk()` | yes |
| `SignalTypeConverter("reflectance", "absorbance")` | The method of this change: `roles.ToAbsorbance()` | yes |
| `OSC()` | `roles.OSC()` | yes |
| `EPO().fit(X, temperature)` | `roles.EPO().fit(X, temperature)` | yes |
| `WaveletDenoise(wavelet="db4")` | `roles.WaveletDenoise(family="db4", level=5)` | yes, for spectra of 224 bands or more |
| `WaveletFeatures()` | `roles.WaveletFeatures(family="db4", mode="symmetric", max_level=5, entropy="histogram", n_coeffs_per_level=10)` | yes |
| `WaveletSVD()` | `roles.WaveletSVD(family="db4", mode="symmetric", max_level=4, n_components=3, per_level=True)` | nearly: 0.1 % apart, because the old one drew random numbers |
| `WaveletPCA()` | `roles.WaveletPCA(family="db4", mode="symmetric", max_level=4, n_components=3, per_level=True, whiten=True)` | no: the coefficients are centred and no longer scaled |
| `Haar()`, `Wavelet(wavelet="haar")` | `roles.Haar()`, `roles.Wavelet(family="haar")` | no: the approximation, then the detail. The old ones stretched the detail to the width of the spectrum |
| `FlexiblePCA()` | `roles.FlexiblePCA(n_components=0.95, svd_solver="full")` | yes |
| `FlexibleSVD()` | `roles.FlexibleSVD(n_components=0.95, algorithm="full")` | yes |
| `CARS()` | `roles.CARS(n_components=10, n_variables_ratio_end=0.1, fit_samples_ratio=0.8)` | no: other bands |
| `MCUVE()` | `roles.UVE(n_components=10, resampling="monte_carlo", n_runs=100, ratio=0.8, threshold_percentile=99)` | no: other bands |
| `CropTransformer(start=0, end=-4)` | `roles.CropTransformer(start=0, end=X.shape[1] - 4)` | yes |
| `ResampleTransformer(num_samples=32)` | `roles.ResampleTransformer(num_samples=32)` | yes |
| `Resampler(bands, method="cubic")` | `roles.Resampler(target_wavelengths=bands, method="cubic")`. `"slinear"` is now `"linear"` | yes |
| `Resampler(bands).fit(X, wavelengths=old)` | `roles.Resampler(target_wavelengths=bands).fit(X, axis=old)` | yes |
| `FCKStaticTransformer()` | `roles.FCKStaticTransformer(alphas=(0.5, 1, 1.5, 2), sigmas=(1, 2), kernel_size=15, additional_kernel_sizes=(31,))` | yes |
| `IntegerKBinsDiscretizer()` | `roles.IntegerKBinsDiscretizer(n_bins=5, strategy="quantile")` | yes, but a value on a limit can change class |
| `RangeDiscretizer([2, 4, 6])` | `roles.RangeDiscretizer(edges=[2, 4, 6])` | yes |
| `SequenceSummary()` | `RaggedSeriesEncoder(roles.RaggedSummary(include_duration=False, include_presence=False))`, with `RaggedSeriesEncoder` of `nirs4all.operators.transforms` | not compared |
| `FeatureConcat([...])` | `{"concat_transform": [roles.SNV(), roles.FirstDerivative()]}` in a recipe, or `make_union(roles.SNV(), roles.FirstDerivative())` of `sklearn.pipeline` | yes |

`PyBaselineCorrection(method=...)` stays in `nirs4all.operators.transforms`, for every method of `pybaselines`.

The functions are gone too. Use the method on your matrix:

| 1.6 | Today | Same values |
| --- | --- | --- |
| `savgol(X)` | `roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp").fit_transform(X)` | yes |
| `msc(X)`, `detrend(X)`, `first_derivative(X)`, `second_derivative(X)`, `log_transform(X)` | `roles.MSC().fit_transform(X)` and so on, with the names of the first table | yes |
| `gaussian(X)` | `roles.Gaussian(order=2, sigma=1).fit_transform(X)` | yes |
| `norris_williams(X)` | `roles.NorrisWilliams(formulation="smooth_then_difference").fit_transform(X)` | yes |
| `reflectance_to_absorbance(X)` | `roles.ToAbsorbance(epsilon=1e-8).fit_transform(X)` | yes |
| `spl_norml(X)` | `roles.SimpleScale().fit_transform(X)` | yes |
| `norml(X)` | `roles.Normalize().fit_transform(X)` | yes |
| `norml(X, (0, 1))`, which used the limits of the complete matrix | `roles.Normalize(feature_min=0, feature_max=1).fit_transform(X.reshape(-1, 1)).reshape(X.shape)` | yes |
| `baseline(X)` | `roles.BaselineCenter().fit_transform(X)` | yes |
| `wavelet_denoise(X)`, `wavelet_transform(X, "haar")` | `roles.WaveletDenoise(level=5).fit_transform(X)`, `roles.Wavelet(family="haar").fit_transform(X)` | as the methods above |

## Augmentation

Use these methods in `{"sample_augmentation": {"transformers": [...], "count": 2}}`. An old class without parameters
becomes the second column: **write these values**. The defaults of n4m are others, and often smaller.

| 1.6 | Today |
| --- | --- |
| `GaussianAdditiveNoise()` | `roles.GaussianNoise(sigma=0.01)` |
| `MultiplicativeNoise()` | `roles.MultiplicativeNoise(sigma_gain=0.05)` |
| `HeteroscedasticNoiseAugmenter()` | `roles.HeteroNoise(noise_base=0.001, noise_signal_dep=0.005)` |
| `SpikeNoise()` | `roles.SpikeNoise(amplitude_min=-0.5, amplitude_max=0.5)` |
| `LinearBaselineDrift()` | `roles.LinearDrift(offset_min=-0.1, offset_max=0.1, slope_min=-0.001, slope_max=0.001)` |
| `PolynomialBaselineDrift()` | `roles.PolyDrift(coeff_min=(-0.1, -0.05, -0.02, -0.01), coeff_max=(0.1, 0.05, 0.02, 0.01))`: one value for each degree, from 0 |
| `PathLengthAugmenter()` | `roles.PathLength(path_length_std=0.05, min_path_length=0.5)` |
| `BatchEffectAugmenter()` | `roles.BatchEffect(offset_std=0.02, slope_std=0.01, gain_std=0.03)` |
| `ScatterSimulationMSC()` | `roles.ScatterSimMSC(a_low=-0.1, a_high=0.1, b_low=0.9, b_high=1.1)` |
| `EMSCDistortionAugmenter()` | `roles.EMSCDistort(mult_low=0.9, mult_high=1.1, add_low=-0.05, add_high=0.05)` |
| `ParticleSizeAugmenter()` | `roles.ParticleSize()`. `size_range_um=(20, 80)` becomes `use_size_range=True, size_range_low_um=20, size_range_high_um=80` |
| `InstrumentalBroadeningAugmenter()` | `roles.InstrumentBroaden(fwhm=3)`. `fwhm_range=(2, 6)` becomes `use_fwhm_range=True, fwhm_low=2, fwhm_high=6` |
| `DeadBandAugmenter()` | `roles.DeadBand(width_low=10, width_high=30, probability=1)` |
| `TemperatureAugmenter()` | `roles.Temperature(temperature_delta=5)`. `temperature_range=(-5, 5)` becomes `use_temp_range=True, temp_low=-5, temp_high=5` |
| `MoistureAugmenter()` | `roles.Moisture(water_activity_delta=0.1)`. `water_activity_range=(0.3, 0.7)` becomes `use_aw_range=True, aw_low=0.3, aw_high=0.7` |
| `WavelengthShift()` | `roles.WavelengthShift(shift_lo=-2, shift_hi=2)` |
| `WavelengthStretch()` | `roles.WavelengthStretch(stretch_lo=0.99, stretch_hi=1.01)` |
| `LocalWavelengthWarp()` | `roles.LocalWarp(n_control_points=5, max_shift=1)` |
| `SmoothMagnitudeWarp()` | `roles.MagnitudeWarp(n_control_points=5, gain_lo=0.9, gain_hi=1.1)` |
| `BandPerturbation()` | `roles.BandPerturb(n_bands=3, bw_lo=5, bw_hi=20)` |
| `BandMasking()` | `roles.BandMask(bw_lo=5, bw_hi=20, mode="interp")` |
| `ChannelDropout()` | `roles.ChannelDropout(dropout_prob=0.01, mode="interp")` |
| `LocalClipping()` | `roles.LocalClip(width_lo=5, width_hi=20)` |
| `GaussianSmoothingJitter()` | `roles.GaussJitter(sigma_lo=0.5, sigma_hi=2, kernel_width=11)` |
| `UnsharpSpectralMask()` | `roles.UnsharpMask(amount_lo=0.1, amount_hi=0.5)` |
| `Spline_Smoothing()` | `roles.SplineSmoothing()` |
| `Spline_X_Perturbations()` | `roles.SplineXPerturbations(perturbation_range_min=-10, perturbation_range_max=10)` |
| `Spline_Y_Perturbations()` | `roles.SplineYPerturbations()` |
| `Spline_X_Simplification()`, `Spline_Curve_Simplification()` | `roles.SplineXSimplification()`, `roles.SplineCurveSimplification()` |
| `Rotate_Translate()` | `roles.RotateTranslate()` |
| `Random_X_Operation()` | `roles.RandomXOp(op_kind="multiply", operator_range_min=0.97, operator_range_max=1.03)`. `op_kind` is `"multiply"`, `"add"` or `"subtract"`. Your own `operator_func` has no replacement |
| `DetectorRollOffAugmenter()` | `roles.DetectorRolloff(detector_model="generic_nir")`. The names of `DETECTOR_MODELS` are the values of `detector_model` |
| `StrayLightAugmenter()`, `EdgeCurvatureAugmenter()`, `EdgeArtifactsAugmenter()` | `roles.StrayLight()`, `roles.EdgeCurvature()`, `roles.EdgeArtifacts()` |
| `TruncatedPeakAugmenter()` | `roles.TruncatedPeak(peak_probability=0.3)` |
| `MixupAugmenter()`, `LocalMixupAugmenter()` | `roles.Mixup(alpha=0.2)`, `roles.LocalMixup(alpha=0.2, k_neighbors=5)`. They mix the targets with the spectra |

With these values, the change of the spectra has the size that it had in 1.6.1. `LocalWarp` and `MagnitudeWarp` give a change
about 20 % smaller, because they draw straight lines between their points.

Outside a recipe, `transform(X, wavelengths=w)` becomes `roles.Temperature(temperature_delta=5).augment(X, axis=w)`.

## Splitters

| 1.6 | Today | Same rows |
| --- | --- | --- |
| `KennardStoneSplitter(test_size=0.25)` | `roles.KennardStone(test_size=0.25)` | yes |
| `SPXYSplitter(test_size=0.25)` | `roles.SPXY(test_size=0.25)` | yes |
| `SPXYFold(n_splits=5)` | `roles.SPXYFold(n_splits=5)` | yes |
| `SPXYFold(n_splits=5, y_metric=None)`, with the distances of the spectra alone | `roles.SPXYFold(n_splits=5, y_metric="x_only")` | yes |
| `SPXYGFold(n_splits=5)` | `roles.SPXYGroupFold(n_splits=5)` | yes |
| `KBinsStratifiedSplitter(test_size=0.25)` | `roles.KBinsStratified(test_size=0.25, n_bins=10)` | yes, with the same seed |
| `KMeansSplitter(test_size=0.25)` | `roles.KMeans(test_size=0.25)` | no |
| `SPlitSplitter(test_size=0.25)` | `roles.SPlitSplitter(test_size=0.25)` | no |
| `SystematicCircularSplitter(test_size=0.25)` | `roles.SystematicCircular(test_size=0.25)` | yes, with the same seed |
| `BinnedStratifiedGroupKFold(n_splits=5)` | `roles.BinnedStratifiedGroupKFold(n_splits=5, n_bins=10, strategy="quantile", shuffle=False)` | no |

`metric` takes `"euclidean"`, `"manhattan"` (the old `"cityblock"`) or `"cosine"`. The other distances of SciPy have no
replacement. `pca_components` is a whole number: a part of the variance such as `0.95` is refused. Remove `random_state` from
`KennardStone`, `SPXY`, `SPXYFold` and `SPXYGroupFold`: they draw no number.

## Filters of samples

| 1.6 | Today | Same rows |
| --- | --- | --- |
| `YOutlierFilter()` | `roles.YOutlierFilter()` | yes |
| `YOutlierFilter(method="zscore")`, `"mad"` | `roles.YOutlierFilter(method="zscore", threshold=1.5)`, `roles.YOutlierFilter(method="mad", threshold=1.5)` | yes |
| `XOutlierFilter()` | `roles.XOutlierFilter()` | yes |
| `XOutlierFilter(method="pca_residual")`, `"pca_leverage"` | `roles.XOutlierFilter(method="pca_residual")`, `roles.XOutlierFilter(method="pca_leverage")` | yes |
| `XOutlierFilter(method="robust_mahalanobis")`, `"isolation_forest"`, `"lof"` | `roles.XOutlierFilter(method="robust_mahalanobis")`, `roles.XOutlierFilter(method="isolation_forest")`, `roles.XOutlierFilter(method="lof")` | no: a few other rows |
| `HighLeverageFilter(method="pca", n_components=3)` | `roles.HighLeverageFilter(method="pca", n_components=3)` | yes |
| `SpectralQualityFilter()` | `roles.SpectralQualityFilter()` | yes |

`MetadataFilter` and `CompositeFilter` stay in `nirs4all.operators.filters`. The reports of the filters are in
[the table of 1.11](python_1_11.md#what-left-the-package).

## Models

The PLS methods of n4m start with two components. The classes of 1.6 started with 1, 5 or 10: **write `n_components`**.

| 1.6 | Today | Same values |
| --- | --- | --- |
| `IKPLS(n_components=5)` | `roles.PLSRegression(n_components=5, solver="kernel_algorithm", kernel_variant="ikpls1")` | yes |
| `SIMPLS(n_components=5)` | `roles.PLSRegression(n_components=5, solver="simpls")` | yes |
| `PCR(n_components=5)` | `roles.PCR(n_components=5, scale_x=False)` | yes |
| `MBPLS(n_components=5)` | `roles.MBPLS(n_components=5, standardize=True, scale_y=True)` | yes |
| `SparsePLS(n_components=5, alpha=0.1)` | `roles.PLSRegression(n_components=5, sparse_alpha=0.1)` | nearly: below 0.1 % |
| `KernelPLS(n_components=5)`, `NLPLS`, `KPLS` | `roles.KernelPLS(n_components=5, scale_y=True)` | yes with the kernel `"rbf"`. Another kernel is a few percent apart, and `"poly"` is now `"polynomial"` |
| `LWPLS(n_components=5)` | `make_pipeline(StandardScaler(), roles.LWPLS(n_components=5, n_neighbors=len(X_train)))`. In a recipe, `StandardScaler()` is a step before the model | yes |
| `RobustPLS(n_components=5)` | `roles.RobustPLS(n_components=5, weighting="huber", max_irls_iter=100, tol=1e-6, scale_x=True, scale_y=True)` | nearly: 0.2 % |
| `RecursivePLS(n_components=5)` | `roles.ExponentialPLS(n_components=5, forgetting_factor=0.99)` | no: 2 % apart |
| `OPLS(n_components=1, pls_components=1)` | `roles.OPLS(n_components=2, pls_components=1)`: the total of both numbers | no: 5 % apart, as the spectra are scaled once and not twice |
| `KOPLS(n_components=1, n_ortho_components=1)` | `roles.KOPLS(n_components=1, n_orthogonal=1, scale_y=True)` | no: 24 % apart |
| `PLSDA(n_components=5)` | `roles.PLSDA(n_components=5)` | the same classes |
| `OPLSDA(n_components=1, pls_components=5)` | `roles.OPLSDA(n_components=6, pls_components=5)`: the total of both numbers | no: the old one gave an order to the classes |
| `IntervalPLS(mode="single")` | Two steps: `roles.IntervalSelect(n_components=5, interval_width=7, interval_step=7, search="forward_stepwise", max_steps=1)`, then `roles.PLSRegression(n_components=5, scale_x=False, scale_y=False)`. For `"forward"`, a larger `max_steps` | no |
| `IntervalPLS(mode="backward")` | `roles.BiPLS(n_components=5, procedure="simpls_stepwise")`, then the same PLS | no |
| `DiPLS(n_components=3).fit(X, y).predict(new)` | `roles.DynamicPLS(n_components=3).run(X, y, X_target=new)["predictions"]`, outside a recipe. The first rows, which have no past, have no prediction, and `"row_indices"` names the others | no: the old one filled the first rows with values of the future |

`KernelPLS`, `LWPLS` and `KOPLS` keep the training spectra in their model file. In a recipe, allow it beside the model:

```python
{"model": roles.KernelPLS(n_components=5, scale_y=True), "allow_training_rows_in_artifact": True}
```

The AOM and POP models, `OKLMPLS`, `FCKPLS`, `MetaModel` and `ResidualModel` are in {doc}`python_1_11`. Of the AOM family, the
operators (`SavitzkyGolayOperator` and the others), their banks, `AOMLocalRidge`, `AOMMultiBranchMKL`,
`SparseMultiKernelRidge` and `FastAOMConfig` have no replacement.

## Networks

The networks did not change. Two imports did:

| 1.6 | Today |
| --- | --- |
| `from nirs4all.operators.models import nicon`, and `decon` and the others | `from nirs4all.operators.models.tensorflow.nicon import nicon`, or `pytorch.nicon`, or `jax.nicon` |
| `DagMLTorchEstimator(factory_path="nirs4all.operators.models.pytorch.mlp.structural_mlp", ...)` | `{"model": structural_mlp, "model_params": {"hidden_units": 8}, "train_params": {"epochs": 50}}`, with `from nirs4all.operators.models.pytorch.mlp import structural_mlp` |

The views of `feature_augmentation` are the channels of a network, as in 1.6. See
[the input of a network](../user_guide/models/deep_learning.md#the-input-of-a-network).

`"custom_callbacks"` in `train_params`, or `"callbacks"` in its `"fit"`, still takes your Keras callbacks. Each fit works on new copies, so read what a fit
learned in the results, and not in the object that you gave.

## Choose a preprocessing for another instrument

The step `auto_transfer_preproc` has new names for its options. An old name is refused with the new one.

| 1.6 | Today |
| --- | --- |
| `run_stage2`, `stage2_max_depth` | `depth`, the longest chain: 2 or more |
| `stage2_top_k`, `stage3_top_k` | `keep`, the number of candidates that make the chains |
| `stage2_exhaustive` | `"preset": "exhaustive"`, or `keep` with the number of candidates |
| `run_stage3`, `stage3_max_order` | `side_by_side`, the largest number of chains side by side: 2 or more |
| `run_stage4`, `stage4_top_k` | `top_k`: the folds of the recipe compare the best chains |
| `stage4_cv_folds`, `stage4_models` | The splitter and the models of the recipe |
| `metric_weights` | `weights`, with `centroid`, `covariance` (the old `cka`), `spread` and `evr` |
| `use_augmentation` | `merge`: `true` gives the `top_k` chains side by side |
| `preprocessings`, `use_generator` of the class | `preprocessing_spec`, which takes a list or a generator |
| `source_partition`, `target_partition` | Remove them. The first instrument gives the training rows, and the second the test rows |
| `apply_recommendation: false` | The command `nirs4all transfer-choice`, which compares without a run |
| `applicability_checks` | Remove it. Write the candidates that fit your spectra in `preprocessing_spec` |
| `k_neighbors`, `random_state`, `n_jobs`, `verbose` | Remove them |

The short names `"snv"`, `"msc"`, `"d1"`, `"savgol"` and the others still work in `preprocessing_spec`, and `"snv>d1"` is a
chain: see {doc}`/reference/nodes/auto_transfer_preproc`. `"wav_sym5"` and `"wav_coif3"` are gone, and `"haar"` gives
[other values](#preprocessing). Without `top_k`, the folds now compare the three best chains; 1.6 took the first one.

The class `TransferPreprocessingSelector` and its tables and figures are gone: see {doc}`python_1_11`. The other functions of
`nirs4all.analysis` are in the next table.

## Other imports

| 1.6 | Today |
| --- | --- |
| `expand_spec(spec)` of `nirs4all.pipeline.config.generator` | `nirs4all.generate_variants(spec)` |
| `expand_spec_iter(spec)` | `nirs4all.generate_variants(spec, start=10, stop=12)` makes only these variants |
| `count_combinations(spec)` | `nirs4all.expand_recipe(spec, stop=0)["total_count"]` |
| `OR_KEYWORD`, `RANGE_KEYWORD`, `PICK_KEYWORD`, `ARRANGE_KEYWORD`, `THEN_PICK_KEYWORD`, `THEN_ARRANGE_KEYWORD`, `COUNT_KEYWORD` | The texts `"_or_"`, `"_range_"`, `"pick"`, `"arrange"`, `"then_pick"`, `"then_arrange"`, `"count"` |
| `is_pure_or_node`, `is_pure_range_node`, `extract_modifiers`, `extract_base_node`, `unregister_preset` | Removed |
| `validate_spec(spec)` | `nirs4all recipe-check` for a file, and `nirs4all.generate_variants(spec)` to see what it makes |
| `get_available_metrics("regression")` | `[word["name"] for word in nirs4all.get_keyword_registry() if word["place"] == "metric"]`, for all the tasks |
| `abbreviate_metric(name)` | Removed: charts and tables write the complete name |
| `get_stats(y)` of `nirs4all.core.metrics` | `pandas.Series(y).describe()` |
| `TransferMetricsComputer(n_components=3).compute(X_1, X_2)` | `procedure_outputs(roles.TransferMetrics(n_components=3), X_1, target=X_2)`, from `nirs4all.core.procedures`. Other values: the two matrices now share one PCA |
| `compute_pca_projection` of `nirs4all.analysis` | `PCA(n_components=2).fit_transform(X)`, from `sklearn.decomposition` |
| `get_base_preprocessings`, `apply_pipeline`, `generate_stacked_pipelines` and the other functions of `nirs4all.analysis`, and its projections, distances and descriptors for interactive pages | Removed |
| `plot_pipeline_diagram(...)` | `result.best.chart("pipeline_diagram")`, or `nirs4all.chart("pipeline_diagram", pipeline=recipe, dataset=(X, y))` before a run |
| `DagRunCancelled` | An error of your own in `progress`: it stops the run, and you catch the same error |
| `EvaluationProgress`, `MultiLevelProgress` | `nirs4all.run(..., progress=function)`: Core calls the function after each fold |
| `explain_preflight`, `generate_preflight` | Remove them: the functions check their arguments |
| `SignalTypeDetector().detect(X)` | `detect_signal_type(X)` of `nirs4all.data` |
| `RepetitionSpec`, `RepresentationPlan`, `MergeReport`, `build_relation_replay_manifest` | `repetitions` in the dataset: see {doc}`/user_guide/data/repetitions_by_source` |
| `FileConfig`, `ColumnConfig`, `PartitionConfig`, `LoadingParams`, `parse_config`, `DiagnosticBuilder`, `ValidationResult` of `nirs4all.data` | The same options in a dictionary or a file. `nirs4all dataset-check` checks it |
| `PredictionResult`, `PredictionResultsList`, `TaskType` of `nirs4all.data` | The objects of `result.models`, see {doc}`from_1_11`. `dataset.task_type` has the task |
| `normalize_header_unit`, `normalize_layout` | Removed |
| `ArrayStore`, `ChainBuilder`, `replay_chain` | `nirs4all.open_workspace(path)`, and `nirs4all.predict("model.n4a", X)` |
| `Predictor`, `Explainer`, `Retrainer` and the other classes of `nirs4all.pipeline` | `nirs4all.predict`, `explain` and `retrain` |
| `StepMode`, `StepOutput`, `ParsedStep`, `ExecutionContext`, `RuntimeContext`, `FoldStrategy` | Removed, with the Python engine |
| `PortableN4MRolePipeline(...)`, `nirs4all_core.NativePipeline` | `nirs4all.run(recipe, data)`, then `result.export("model.n4a")` |
| `KERAS_AVAILABLE`, `IKPLS_AVAILABLE` | `is_available("tensorflow")` of `nirs4all.utils`. `ikpls` is no longer used |
| `get_gpu_info()`, `print_backend_status()` | `is_gpu_available()` of `nirs4all.utils` |
| `lazy_import("torch")` | `importlib.import_module("torch")` |
| `AXIS_LABELS`, `clear_availability_cache`, `BaseModelOperator`, `FilterResult` | Removed |
| `nirs4all.synthesis` | Removed: see [synthetic spectra](python_1_11.md#synthetic-spectra) |

## Chart steps

`exclusion_chart` keeps `color_by`, `n_components`, `title`, `partition` and `show_legend`, and `augment_chart` keeps
`max_samples`, `alpha_original` and `alpha_augmented`: see {doc}`/reference/nodes/charts`. For all the rows in
`exclusion_chart`, write `"partition": "all"`, and not `None`.

## One Python script with the model inside

`result.export("model.n4a.py")` wrote a script that predicted without nirs4all. This format no longer exists. The call is
refused, and the message names `model.n4a`. Use one of these files:

- `result.export("model.n4a")`, then `nirs4all.predict("model.n4a", X)` . R, Octave, JavaScript and Rust also
  read the file of a recipe made of n4m methods. From a shell, `nirs4all predict` reads it: see {doc}`/reference/cli`.
- `result.export_model("model.joblib")`, for a machine with scikit-learn and without nirs4all. The file has the model only:
  give it spectra that are already preprocessed.
- An ONNX file, for a machine without Python: see {doc}`/api/module_api`.

## Defaults that changed

These methods keep a name that looks like the old one, but start from other settings. The tables above have the values of 1.6.

| Method | 1.6 | Today |
| --- | --- | --- |
| Every PLS | 1, 5 or 10 components | 2 components |
| `SavitzkyGolay` | Window 11, order 3, ends fitted | Window 5, order 2, ends mirrored |
| `Gaussian` | Second derivative | Smoothing |
| `NorrisWilliams` | Smoothing, then difference | Centred gap |
| `ArPLS` | `lam=1e6` | `lam=1e5` |
| `IModPoly`, `ModPoly` | Degree 5 | Degree 2 |
| `SNIP` | Half window of 40, decreasing | Half window of 20, increasing |
| `RollingBall` | Half window of 50 | Half window of 20 |
| `FlexiblePCA`, `FlexibleSVD` | 95 % of the variance | 5 components |
| `YOutlierFilter` with `"zscore"`, `"mad"` | Threshold 1.5 | Threshold 3, 3.5 |
| `KBinsStratified`, `BinnedStratifiedGroupKFold` | 10 bins | 5 bins |
| Most methods of augmentation | The values of [the table](#augmentation) | Other values, often smaller |
| `explain` of a model that is not linear | One value for each band | One value for a group of 20 bands. `group_width=1` gives one for each band |
| `augment_chart` | Measured rows at 0.8 and copies at 0.4 of opacity | Both opaque. `alpha_original` and `alpha_augmented` change them |
| `finetune_params` without `engine` | Optuna | `n4m`. `"engine": "optuna"` needs `nirs4all[optuna]` |

## Results that changed

Train again and compare the scores when your recipe has one of these methods. No option gives the old values:
`Derivate`, `Haar`, `Wavelet`, `WaveletPCA`, `CARS`, `MCUVE`, `KMeansSplitter`, `SPlitSplitter`, `BinnedStratifiedGroupKFold`,
the three filters of the spectra marked "no", `RecursivePLS`, `OPLS`, `KOPLS`, `OPLSDA`, `IntervalPLS`, `DiPLS`, `KernelPLS` with another kernel
than `"rbf"`, the AOM models except `AOMPLSRegressor` and `POPPLSRegressor`, and every recipe with a random augmentation.

`explain` has no exact method for trees or networks (`"tree"` and `"deep"`): see {doc}`python_1_11`, which also has the changes of
the robustness reports, the intervals and the scores.
