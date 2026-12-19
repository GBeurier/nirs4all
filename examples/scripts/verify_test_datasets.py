"""
Verification script for dataset configuration testing.

Check the generated train/test matrices and the positional loader's explicit
refusals. Category G has its own relation-table tests.

Usage:
    python -m examples.scripts.verify_test_datasets [--configs-dir PATH] [--verbose]
"""

from __future__ import annotations

import argparse
import traceback
from contextlib import chdir
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

_PARTITION_REFUSAL = "Dataset-config partition rules are not supported by the positional loader"
_EXPECTED_REFUSALS = {
    "C02_combined_single": _PARTITION_REFUSAL,
    "D01_column_partition": _PARTITION_REFUSAL,
    "D02_percentage_partition": _PARTITION_REFUSAL,
    "D03_index_partition": _PARTITION_REFUSAL,
    "D04_stratified_partition": _PARTITION_REFUSAL,
    "D05_custom_folds": "Dataset-config folds are not supported by the positional loader",
    "F04_variations_separate": "variation_mode='separate' with multiple variations is not supported by DatasetConfigs",
}


def _category_key(name: str) -> str:
    """Return the letter category for names like A01_csv_semicolon."""
    prefix = name.split("_", maxsplit=1)[0]
    if len(prefix) > 1 and prefix[0].isalpha() and prefix[1:].isdigit():
        return prefix[0]
    return prefix


@dataclass
class VerificationResult:
    """Result of verifying a single dataset."""

    name: str
    success: bool
    config_valid: bool = False
    loads_correctly: bool = False
    n_train_samples: int = 0
    n_test_samples: int = 0
    n_features: int = 0
    skipped: bool = False
    expected_refusal: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class DatasetVerifier:
    """Verifies all test datasets load correctly."""

    def __init__(
        self,
        configs_dir: Path,
        verbose: bool = False,
    ) -> None:
        self.configs_dir = Path(configs_dir)
        self.verbose = verbose
        self.results: list[VerificationResult] = []

    def verify_all(self) -> bool:
        """Verify all datasets, return True if all pass."""
        config_files = sorted(self.configs_dir.glob("*.yaml"))

        if not config_files:
            print(f"No YAML configs found in {self.configs_dir}")
            return False

        print(f"Found {len(config_files)} configurations to verify\n")

        for config_path in config_files:
            result = self.verify_single(config_path)
            self.results.append(result)

            if result.skipped:
                status = "\033[94mSKIP\033[0m"
            elif result.expected_refusal:
                status = "\033[92mREFUSED\033[0m"
            elif result.success:
                status = "\033[92mPASS\033[0m"
            else:
                status = "\033[91mFAIL\033[0m"
            print(f"[{status}] {result.name}")

            if result.expected_refusal:
                print(f"       {result.expected_refusal}")
            if result.loads_correctly and self.verbose:
                print(f"       train={result.n_train_samples}, test={result.n_test_samples}, features={result.n_features}")
            for err in result.errors:
                print(f"       \033[91mERROR:\033[0m {err}")
            for warn in result.warnings:
                print(f"       \033[93mWARN:\033[0m {warn}")

        return all(r.success for r in self.results)

    def verify_single(self, config_path: Path) -> VerificationResult:
        """Verify a single dataset configuration."""
        name = config_path.stem
        result = VerificationResult(name=name, success=False)

        try:
            # Step 1: Load and parse YAML config
            with open(config_path) as f:
                raw_config = yaml.safe_load(f)

            result.config_valid = True

            if _category_key(name) == "G" and isinstance(raw_config, dict) and raw_config.get("experimental_relation_pipeline") is True:
                result.success = True
                result.skipped = True
                result.warnings.append(
                    "Experimental relation config, skipped by the positional loader verifier. "
                    "See the relation-table tests in tests/unit/data/test_config_loading.py."
                )
                return result

            # Step 2: Try to load the dataset
            from nirs4all.data import DatasetConfigs

            # Generated paths start at the common root of sample_configs and sample_datasets.
            config_path = config_path.resolve()
            root = config_path.parents[2] if config_path.parent.parent.name == "sample_configs" else Path.cwd()
            refusal = _EXPECTED_REFUSALS.get(name)
            try:
                with chdir(root):
                    dataset = DatasetConfigs(str(config_path)).get_dataset_at(0)
            except ValueError as exc:
                if not refusal or not str(exc).startswith(refusal):
                    raise
                result.expected_refusal = refusal
                result.success = True
                return result
            if refusal:
                result.errors.append(f"Unexpectedly loaded a config that should raise ValueError: {refusal}")
                return result

            # Step 3: Check both partitions, including target availability.
            expected_train, expected_test = (144, 36) if name == "E06_repeated_classification" else (48, 12)
            width = 400 if name == "F05_variations_concat" else 200
            for partition, rows in (("train", expected_train), ("test", expected_test)):
                selector = {"partition": partition}
                x = dataset.x(selector, layout="2d")
                y = dataset.y(selector)
                for label, values, shape in (("X", x, (rows, width)), ("y", y, (rows, 1))):
                    if np.shape(values) != shape:
                        result.errors.append(f"Expected {partition} {label} shape {shape}, got {np.shape(values)}")
                    elif not np.isfinite(values).all():
                        result.errors.append(f"Non-finite {partition} {label} values")
                if partition == "train":
                    result.n_train_samples, result.n_features = x.shape
                else:
                    result.n_test_samples = x.shape[0]
            result.loads_correctly = not result.errors
            result.success = result.loads_correctly

        except yaml.YAMLError as e:
            result.errors.append(f"YAML parsing error: {e}")
        except ImportError as e:
            result.errors.append(f"Import error: {e}")
        except FileNotFoundError as e:
            result.errors.append(f"File not found: {e}")
        except Exception as e:
            result.errors.append(f"Loading error: {type(e).__name__}: {e}")
            if self.verbose:
                traceback.print_exc()

        return result

    def print_summary(self) -> None:
        """Print verification summary."""
        passed = sum(1 for r in self.results if r.success and r.loads_correctly)
        refused = sum(1 for r in self.results if r.expected_refusal)
        skipped = sum(1 for r in self.results if r.skipped)
        failed = sum(1 for r in self.results if not r.success)
        total = len(self.results)

        print(f"\n{'=' * 60}")
        print(f"Verification Summary: {passed}/{total} passed, {refused} expected refusals, {skipped} skipped, {failed} failed")
        print(f"{'=' * 60}")

        if failed:
            print("\nFailed datasets:")
            for r in self.results:
                if not r.success:
                    print(f"  - {r.name}")
                    for err in r.errors:
                        print(f"      {err}")

        # Category breakdown
        categories = {}
        for r in self.results:
            cat = _category_key(r.name)
            if cat not in categories:
                categories[cat] = {"passed": 0, "refused": 0, "skipped": 0, "total": 0}
            categories[cat]["total"] += 1
            if r.skipped:
                categories[cat]["skipped"] += 1
            elif r.expected_refusal:
                categories[cat]["refused"] += 1
            elif r.success:
                categories[cat]["passed"] += 1

        print("\nBy category:")
        for cat in sorted(categories.keys()):
            info = categories[cat]
            status = "\033[92mOK\033[0m" if info["passed"] + info["refused"] + info["skipped"] == info["total"] else "\033[91mFAIL\033[0m"
            print(f"  {cat}: {info['passed']} passed, {info['refused']} refused, {info['skipped']} skipped / {info['total']} {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify test datasets load correctly")
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=Path(__file__).parent.parent / "sample_configs" / "datasets",
        help="Directory containing YAML configs",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show verbose output",
    )

    args = parser.parse_args()

    verifier = DatasetVerifier(
        configs_dir=args.configs_dir,
        verbose=args.verbose,
    )

    success = verifier.verify_all()
    verifier.print_summary()

    exit(0 if success else 1)

if __name__ == "__main__":
    main()
