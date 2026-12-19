"""SpectralDistributionController - Spectral envelope visualization for train/test/folds."""

import io
from typing import TYPE_CHECKING, Any

import numpy as np

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller
from nirs4all.utils.header_units import get_axis_label
from nirs4all.utils.lazy import lazy_module
from nirs4all.visualization.display import keep_or_close_figures

# matplotlib is imported lazily (deferred to first render) so the controller
# registry can import this module at `import nirs4all` without loading matplotlib.
cm = lazy_module("matplotlib.cm")
plt = lazy_module("matplotlib.pyplot")

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.config.context import ExecutionContext
    from nirs4all.pipeline.steps.parser import ParsedStep

@register_controller
class SpectralDistributionController(OperatorController):
    """Controller for spectral distribution envelope visualization.

    Shows envelope (min/max/mean/IQR) for train vs test partitions,
    with optional per-fold visualization when cross-validation folds exist.
    """

    priority = 10

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
        return keyword in ["spectra_dist", "spectral_distribution", "spectra_envelope"]

    @classmethod
    def use_multi_source(cls) -> bool:
        return True  # Handle each source separately

    @classmethod
    def supports_prediction_mode(cls) -> bool:
        """Chart controllers should skip execution during prediction mode."""
        return False

    def execute(
        self,
        step_info: 'ParsedStep',
        dataset: 'SpectroDataset',
        context: 'ExecutionContext',
        runtime_context: Any,
        source: int = -1,
        mode: str = "train",
        loaded_binaries: Any = None,
        prediction_store: Any = None
    ) -> tuple['ExecutionContext', Any]:
        """Execute spectral distribution envelope visualization.

        Creates envelope plots showing min/max/mean/IQR for train vs test.
        If CV folds exist, creates a grid showing each fold.

        Returns:
            Tuple of (context, StepOutput)
        """
        from nirs4all.pipeline.execution.result import StepOutput

        # Skip execution in prediction mode
        if mode == "predict" or mode == "explain":
            return context, StepOutput()

        outputs = []
        plotted_processings = []
        plotted_axes = []

        # Fold and partition selectors return observation IDs. The plotted
        # matrices contain only the observed rows of this compact view.
        sample_ids = dataset._indexer.x_indices(context.selector, include_augmented=False)
        if not len(sample_ids):
            return context, StepOutput()
        row_of = {int(sample): row for row, sample in enumerate(sample_ids)}

        def selected_ids(ids):
            return [int(sample) for sample in ids if sample in row_of]

        train_ids = selected_ids(dataset._indexer.x_indices(context.with_partition("train"), include_augmented=False))
        test_ids = selected_ids(dataset._indexer.x_indices(context.with_partition("test"), include_augmented=False))
        train_rows = [row_of[sample] for sample in train_ids]
        test_rows = [row_of[sample] for sample in test_ids]

        folds = dataset.folds or []
        has_validation_folds = any(len(validation) for _, validation in folds)
        fold_rows = []
        plotted_groups = {}
        if has_validation_folds:
            for index, (train, validation) in enumerate(folds, start=1):
                train_members = selected_ids(train)
                validation_members = selected_ids(validation)
                fold_rows.append(([row_of[sample] for sample in train_members], [row_of[sample] for sample in validation_members]))
                if train_members and validation_members:
                    plotted_groups[f"fold_{index}_train"] = train_members
                    plotted_groups[f"fold_{index}_validation"] = validation_members
        if not has_validation_folds or test_ids:
            plotted_groups.update(train=train_ids, test=test_ids)

        spectra_data = dataset.x(context.selector, "3d", False, include_augmented=False)
        if not isinstance(spectra_data, list):
            spectra_data = [spectra_data]

        # Get colormap colors
        viridis_cmap = plt.colormaps['viridis']
        train_color = viridis_cmap(0.85)
        train_color_dark = viridis_cmap(0.95)
        test_color = viridis_cmap(0.15)
        test_color_dark = viridis_cmap(0.05)

        for sd_idx, x in enumerate(spectra_data):
            processing_ids = dataset.features_processings(sd_idx)
            n_processings = x.shape[1]
            plotted_processings.append([0] if has_validation_folds else list(range(n_processings)))

            # Get headers for x-axis
            spectra_headers = dataset.headers(sd_idx)
            current_n_features = x.shape[2]

            # Use headers if they match
            if spectra_headers and len(spectra_headers) == current_n_features:
                try:
                    wavelengths = np.array([float(h) for h in spectra_headers])
                    x_label = self._get_x_label(dataset, sd_idx)
                except (ValueError, TypeError):
                    wavelengths = np.arange(current_n_features)
                    x_label = 'Feature Index'
            else:
                wavelengths = np.arange(current_n_features)
                x_label = 'Feature Index'

            plotted_axes.append({"label": x_label, "values": wavelengths.tolist()})

            if has_validation_folds:
                # Grid mode: one plot per fold + test
                fig, chart_name = self._create_fold_grid_spectral(
                    dataset.name, fold_rows, train_rows, test_rows, x, wavelengths, x_label,
                    processing_ids, train_color, train_color_dark,
                    test_color, test_color_dark
                )
            else:
                # Simple mode: train vs test
                fig, chart_name = self._create_simple_spectral(
                    dataset.name, train_rows, test_rows, x, wavelengths, x_label,
                    processing_ids, train_color, train_color_dark,
                    test_color, test_color_dark
                )

            # Save plot to memory buffer
            img_buffer = io.BytesIO()
            fig.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
            img_buffer.seek(0)
            img_png_binary = img_buffer.getvalue()
            img_buffer.close()

            # Add source suffix if multi-source
            if dataset.is_multi_source():
                chart_name += f"_src{sd_idx}"

            outputs.append((img_png_binary, chart_name, "png"))

            keep_or_close_figures(
                fig,
                visible=runtime_context.step_runner.plots_visible,
                figure_refs=runtime_context.step_runner._figure_refs,
            )

        return context, StepOutput(outputs=outputs, metadata={
            "include_augmented": False,
            "plotted_processings": plotted_processings,
            "plotted_groups": [plotted_groups] * len(outputs),
            "plotted_axes": plotted_axes,
        })

    def _get_x_label(self, dataset: 'SpectroDataset', source_idx: int) -> str:
        """Get appropriate x-axis label based on header unit."""
        try:
            header_unit = dataset.header_unit(source_idx)
            return get_axis_label(header_unit)
        except (AttributeError, IndexError):
            return 'Feature Index'

    def _create_simple_spectral(
        self,
        dataset_name: str,
        train_rows: list[int],
        test_rows: list[int],
        x: np.ndarray,
        wavelengths: np.ndarray,
        x_label: str,
        processing_ids: list[str],
        train_color, train_color_dark, test_color, test_color_dark
    ) -> tuple[Any, str]:
        """Create simple train vs test spectral distribution plot."""
        n_processings = x.shape[1]

        # Calculate grid for processings
        n_cols = min(3, n_processings)
        n_rows = (n_processings + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))

        axes = [axes] if n_processings == 1 else axes.flatten() if hasattr(axes, 'flatten') else [axes]

        for proc_idx in range(n_processings):
            ax = axes[proc_idx]
            x_2d = x[:, proc_idx, :]

            X_train = x_2d[train_rows]
            X_test = x_2d[test_rows]

            self._plot_spectral_distribution(
                ax, X_train, X_test, wavelengths, x_label,
                processing_ids[proc_idx],
                train_color, train_color_dark, test_color, test_color_dark
            )

        # Hide unused subplots
        for idx in range(n_processings, len(axes)):
            axes[idx].set_visible(False)

        partitions = " vs ".join(name for name, rows in (("Train", train_rows), ("Test", test_rows)) if rows)
        fig.suptitle(f'{dataset_name} - Spectral Distribution: {partitions}',
                     fontsize=14, fontweight='bold')
        plt.tight_layout(rect=(0, 0, 1, 0.96))

        return fig, "spectral_distribution_train_test"

    def _create_fold_grid_spectral(
        self,
        dataset_name: str,
        folds: list[tuple[list[int], list[int]]],
        train_rows: list[int],
        test_rows: list[int],
        x: np.ndarray,
        wavelengths: np.ndarray,
        x_label: str,
        processing_ids: list[str],
        train_color, train_color_dark, test_color, test_color_dark
    ) -> tuple[Any, str]:
        """Create grid of spectral distribution plots for each fold."""
        n_folds = len(folds)
        has_test = bool(test_rows)
        n_plots = n_folds + (1 if has_test else 0)

        # The fold grid shows only the first processing.
        x_2d = x[:, 0, :]

        # Calculate grid dimensions
        n_cols = min(4, n_plots)
        n_rows = (n_plots + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))

        axes = [axes] if n_plots == 1 else axes.flatten() if hasattr(axes, 'flatten') else [axes]

        for fold_idx, (train, validation) in enumerate(folds):
            ax = axes[fold_idx]

            if not train or not validation:
                missing = "training" if not train else "validation"
                ax.text(0.5, 0.5, f"No {missing} samples in this view", transform=ax.transAxes,
                        ha="center", va="center", fontsize=12, color="gray")
                ax.set_title(f"Fold {fold_idx + 1}")
                continue

            X_train = x_2d[train]
            X_val = x_2d[validation]

            self._plot_spectral_distribution(
                ax, X_train, X_val, wavelengths, x_label,
                f'Fold {fold_idx + 1}',
                train_color, train_color_dark, test_color, test_color_dark,
                legend_labels=('Train', 'Val')
            )

        # Plot test partition if available
        if has_test:
            ax = axes[n_folds]
            X_train_all = x_2d[train_rows]
            X_test = x_2d[test_rows]

            self._plot_spectral_distribution(
                ax, X_train_all, X_test, wavelengths, x_label,
                'Test Partition',
                train_color, train_color_dark, test_color, test_color_dark
            )
            ax.set_title('Test Partition', fontsize=11, color='darkred')

        # Hide unused subplots
        for idx in range(n_plots, len(axes)):
            axes[idx].set_visible(False)

        proc_name = processing_ids[0] if processing_ids else "raw"
        folds_label = "fold" if n_folds == 1 else "folds"
        fig.suptitle(f'{dataset_name} - Spectral Distribution ({proc_name}): {n_folds} {folds_label}',
                     fontsize=14, fontweight='bold')
        plt.tight_layout(rect=(0, 0, 1, 0.96))

        return fig, f"spectral_distribution_{n_folds}{folds_label}"

    def _plot_spectral_distribution(
        self,
        ax,
        X_train: np.ndarray,
        X_test: np.ndarray | None,
        wavelengths: np.ndarray,
        x_label: str,
        title: str,
        train_color, train_color_dark, test_color, test_color_dark,
        legend_labels: tuple[str, str] = ('Train', 'Test')
    ) -> None:
        """Plot spectral distribution showing envelope (min/max/mean/IQR) for train and test.

        Args:
            ax: Matplotlib axis to plot on
            X_train: Training spectra array (n_samples, n_features)
            X_test: Test spectra array (n_samples, n_features) or None
            wavelengths: Array of wavelength/feature values for x-axis
            x_label: Label for x-axis
            title: Subplot title
            train_color: Color for train envelope
            train_color_dark: Darker color for train mean line
            test_color: Color for test envelope
            test_color_dark: Darker color for test mean line
            legend_labels: Labels for train and test in legend
        """
        if len(X_train):
            # Calculate statistics for train
            train_mean = np.mean(X_train, axis=0)
            train_min = np.min(X_train, axis=0)
            train_max = np.max(X_train, axis=0)
            train_p25 = np.percentile(X_train, 25, axis=0)
            train_p75 = np.percentile(X_train, 75, axis=0)

            # Plot train envelope
            ax.fill_between(wavelengths, train_min, train_max,
                            alpha=0.15, color=train_color, label=f'{legend_labels[0]} (min-max)')
            ax.fill_between(wavelengths, train_p25, train_p75,
                            alpha=0.3, color=train_color, label=f'{legend_labels[0]} (IQR)')
            ax.plot(wavelengths, train_mean, color=train_color_dark, linewidth=2,
                    label=f'{legend_labels[0]} mean', alpha=0.95)

        # Plot test envelope if available
        if X_test is not None and len(X_test) > 0:
            test_mean = np.mean(X_test, axis=0)
            test_min = np.min(X_test, axis=0)
            test_max = np.max(X_test, axis=0)
            test_p25 = np.percentile(X_test, 25, axis=0)
            test_p75 = np.percentile(X_test, 75, axis=0)

            ax.fill_between(wavelengths, test_min, test_max,
                            alpha=0.15, color=test_color, label=f'{legend_labels[1]} (min-max)')
            ax.fill_between(wavelengths, test_p25, test_p75,
                            alpha=0.3, color=test_color, label=f'{legend_labels[1]} (IQR)')
            ax.plot(wavelengths, test_mean, color=test_color_dark, linewidth=2,
                    label=f'{legend_labels[1]} mean', alpha=0.95)

        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel('Intensity', fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.legend(loc='upper right', fontsize=7, ncol=2, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_xlim(wavelengths[0], wavelengths[-1])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
