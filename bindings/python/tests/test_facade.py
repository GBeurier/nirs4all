"""Tests for the canonical `nirs4all_core` aggregate and `n4a` facade.

These guard three properties of the slice:

1. ``nirs4all_core`` is the canonical aggregate import;
2. ``n4a`` exposes the full aggregate surface without drift;
3. the core contract includes the execution exports required by the aggregate;
4. neither import root shadows the full Python ``nirs4all`` library.
"""

import importlib
import unittest
from pathlib import Path

import n4a
import nirs4all_core
import nirs4all_core as n4core

FIXTURE_DIR = Path(__file__).resolve().parents[3] / "tests" / "parity" / "fixtures"


class FacadeImportSurfaceTests(unittest.TestCase):
    def test_canonical_aggregate_import_is_nirs4all_core(self) -> None:
        self.assertEqual(n4core.__name__, "nirs4all_core")
        self.assertTrue(hasattr(n4core, "upstreams"))
        self.assertTrue(hasattr(n4core, "load_pipeline_definition"))

    def test_aggregate_public_surface_is_explicit(self) -> None:
        expected_exports = [
            "NativePipeline",
            "NativeMultimodal",
            "run_multimodal",
            "run_pipeline",
            "inspect_onnx_linear",
            "predict_onnx_linear",
            "write_onnx_linear",
            "BrowserTuningResult",
            "Workspace",
            "import_workspace",
            "load_browser_tuning",
            "native_workspace",
            "native_workspace_capabilities",
            "bind_training_runtimes",
            "prepare_python_runtime",
            "prepare_r_runtime",
            "resolve_python_runtime",
            "resolve_r_runtime",
            "restore_runtimes",
            "open_workspace",
            "save_workspace",
            "TuningResult",
            "load_tuning",
            "robustness",
            "CalibratedWorkflow",
            "calibrate",
            "predict_calibrated",
            "conformal_metrics",
            "classification_diagnostics",
            "regression_diagnostics",
            "validation_diagnostics",
            "export_calibrated",
            "load_calibrated",
            "generate",
            "tune",
            "resume_tuning",
            "predict_multimodal_archive",
            "Dataset",
            "Experiment",
            "LazyUpstream",
            "MultimodalPredictor",
            "N4M_ROLE_PREFIX",
            "N4M_TRAINED_PIPELINE_SCHEMA",
            "N4mRolePipeline",
            "NativeArchiveUnavailableError",
            "PortableDataset",
            "PipelineDefinition",
            "CORE_FACADE_EXPORTS",
            "EXECUTION_ENGINE_EXPORTS",
            "TOPOLOGY_EXPORTS",
            "Upstream",
            "Workflow",
            "available_upstreams",
            "capability_manifest",
            "core_facade_exports",
            "execution_profiles",
            "dataset",
            "dag_ml",
            "dag_ml_data",
            "datasets",
            "execution_engine_exports",
            "export",
            "formats",
            "import_upstream",
            "inspect_methods_archive_v2_predictors",
            "N4aContainer",
            "N4aFile",
            "N4aMemberStream",
            "inspect_n4a_bytes",
            "io",
            "load_pipeline_definition",
            "load",
            "local_implementation_registry",
            "methods",
            "n4m_role_capabilities",
            "open_experiment",
            "open_workspace_experiment",
            "open_n4a_container",
            "open_n4a_file",
            "parse_execution_plan",
            "portable_class_names",
            "predict",
            "predict_methods_archive_v2_matrix",
            "predict_n4a_native",
            "produce_n4a_native",
            "release_topology_manifest",
            "retrain",
            "retrain_n4a_native",
            "write_n4a_container",
            "write_n4a_file",
            "read_archive_v3_view",
            "open_native_package",
            "read_archive_v2_payloads",
            "read_native_package_view",
            "read_portable_predictor_package_v2",
            "read_portable_refit_package_v3",
            "replay_methods_archive_v2",
            "replay_methods_archive_v2_conformal_presentation_v1",
            "replay_methods_archive_v2_conformal_presentation_v2",
            "replay_methods_archive_v3",
            "write_native_predictor_package",
            "write_native_refit_package",
            "require_upstream",
            "run_portable_pipeline",
            "run",
            "save_experiment",
            "runtime_surfaces",
            "upstream_status",
            "upstreams",
            "validate_core_facade",
        ]

        self.assertCountEqual(n4core.__all__, expected_exports)
        for name in expected_exports:
            with self.subTest(name=name):
                self.assertTrue(hasattr(n4core, name))

    def test_n4a_advertises_the_same_public_surface(self) -> None:
        self.assertEqual(set(n4a.__all__), set(n4core.__all__))

    def test_n4a_re_exports_the_same_objects(self) -> None:
        for name in n4core.__all__:
            with self.subTest(name=name):
                self.assertIs(getattr(n4a, name), getattr(n4core, name))

    def test_core_advertises_the_complete_aggregate_contract(self) -> None:
        expected = set(n4core.__all__)
        self.assertEqual(set(nirs4all_core.__all__), expected)
        self.assertTrue(
            set(n4core.execution_engine_exports()) <= set(nirs4all_core.__all__)
        )
        self.assertEqual(
            n4core.validate_core_facade(nirs4all_core),
            {"missing_public_exports": (), "missing_execution_exports": ()},
        )

    def test_core_re_exports_core_contract_objects(self) -> None:
        for name in n4core.core_facade_exports():
            with self.subTest(name=name):
                self.assertIs(getattr(nirs4all_core, name), getattr(n4core, name))

    def test_core_exposes_execution_imports_directly(self) -> None:
        from nirs4all_core import run_portable_pipeline

        self.assertIs(run_portable_pipeline, n4core.run_portable_pipeline)
        for name in n4core.execution_engine_exports():
            with self.subTest(name=name):
                self.assertIs(getattr(nirs4all_core, name), getattr(n4core, name))

    def test_facades_point_at_the_shipped_aggregate(self) -> None:
        for facade in (n4a, nirs4all_core):
            with self.subTest(facade=facade.__name__):
                self.assertEqual(facade.__aggregate_import__, "nirs4all_core")

    def test_n4a_reaches_non_exported_aggregate_attributes(self) -> None:
        # `_upstreams` is an internal submodule of the aggregate, not in __all__.
        self.assertIs(n4a._upstreams, n4core._upstreams)

    def test_facades_do_not_shadow_the_full_nirs4all_library(self) -> None:
        # The Python facade roots are `n4a` / `nirs4all_core`, never `nirs4all`.
        self.assertEqual(n4a.__name__, "n4a")
        self.assertEqual(nirs4all_core.__name__, "nirs4all_core")
        self.assertNotEqual(n4a.__name__, "nirs4all")
        self.assertNotEqual(nirs4all_core.__name__, "nirs4all")


class FacadeBehaviourParityTests(unittest.TestCase):
    def test_upstream_registry_is_shared(self) -> None:
        for facade in (n4a, nirs4all_core):
            with self.subTest(facade=facade.__name__):
                self.assertIs(facade.upstreams, n4core.upstreams)
                self.assertEqual(facade.upstream_status(), n4core.upstream_status())

    def test_from_import_binds_eagerly(self) -> None:
        # `from n4a import formats` must resolve without tripping __getattr__.
        from n4a import formats as n4a_formats
        from nirs4all_core import formats as core_formats

        self.assertIs(n4a_formats, n4core.formats)
        self.assertIs(core_formats, n4core.formats)

    def test_pipeline_loading_is_identical_through_the_facade(self) -> None:
        fixture = FIXTURE_DIR / "portable_methods_pipeline.json"

        reference = n4core.load_pipeline_definition(fixture)
        for facade in (n4a, nirs4all_core):
            with self.subTest(facade=facade.__name__):
                self.assertEqual(
                    facade.load_pipeline_definition(fixture).as_dict(),
                    reference.as_dict(),
                )
                self.assertEqual(
                    facade.portable_class_names(reference),
                    n4core.portable_class_names(reference),
                )

    def test_facades_are_importable_by_name(self) -> None:
        for module_name in ("n4a", "nirs4all_core"):
            with self.subTest(module=module_name):
                self.assertIsNotNone(importlib.import_module(module_name))


if __name__ == "__main__":
    unittest.main()
