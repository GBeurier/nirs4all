"""Documentation checks for the strict Methods live-execution evidence."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import yaml
from packaging.requirements import Requirement

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DOCS_ROOT = REPOSITORY_ROOT / "docs" / "source"
PUBLIC_INTERFACES = DOCS_ROOT / "reference" / "public_interfaces.md"
MODULE_API = DOCS_ROOT / "api" / "module_api.md"
R2_AUDIT = DOCS_ROOT / "developer" / "r2_native_recovery_audit.md"
CHANGELOG = REPOSITORY_ROOT / "CHANGELOG.md"
COMPATIBILITY = REPOSITORY_ROOT / "docs" / "compatibility.md"
DOCUMENTED_LEDGER = REPOSITORY_ROOT / "docs" / "compatibility.json"
PACKAGED_LEDGER = REPOSITORY_ROOT / "nirs4all" / "compatibility_ledger.json"


def _normalized(text: str) -> str:
    return " ".join(text.split())


def test_native_methods_live_witness_is_documented_as_local_and_non_durable() -> None:
    """Public native docs distinguish the live observation from durable evidence."""

    public_interfaces = _normalized(PUBLIC_INTERFACES.read_text(encoding="utf-8"))
    module_api = _normalized(MODULE_API.read_text(encoding="utf-8"))

    required_public_interfaces = (
        "`native_execution_claim` and `native_execution_is_live`",
        "audit-only, process-local observation",
        "not a portable attestation",
        "`result.close()` or `result.detach()`",
        "`NativeMethodsSession.close()`",
        '`result.export("model.n4a")` may still write the Core Archive V2',
    )
    required_module_api = (
        "`result.native_execution_claim`",
        "process-local rather than a portable receipt",
        "`result.close()`, `result.detach()`",
        '`result.export("model.n4a")` remains valid',
    )

    missing_public_interfaces = [phrase for phrase in required_public_interfaces if phrase not in public_interfaces]
    missing_module_api = [phrase for phrase in required_module_api if phrase not in module_api]
    assert not missing_public_interfaces, "public Interfaces missing:\n" + "\n".join(missing_public_interfaces)
    assert not missing_module_api, "module API missing:\n" + "\n".join(missing_module_api)


def test_native_terminal_predict_form_is_documented_as_strict_and_non_durable() -> None:
    """The terminal run form remains distinct from ordinary portable Methods run."""

    public_interfaces = _normalized(PUBLIC_INTERFACES.read_text(encoding="utf-8"))
    required_terminal_form = (
        '`run(..., terminal_predict={"X", "sample_ids"}, engine="native")`',
        "Supported strict terminal form",
        "callback-free DAG-ML CV→REFIT→terminal-PREDICT facade",
        "opaque frozen receipt is process-local",
        "Archive V2 never archives, reloads, or forges that terminal receipt",
    )

    missing = [phrase for phrase in required_terminal_form if phrase not in public_interfaces]
    assert not missing, "public Interfaces terminal form missing:\n" + "\n".join(missing)


def test_native_installation_docs_match_the_package_and_installed_workflow() -> None:
    """Keep current dependency ranges separate from the historical qualification pins."""

    project = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    workflow = yaml.safe_load((REPOSITORY_ROOT / ".github/workflows/methods-installed.yml").read_text(encoding="utf-8"))
    public = _normalized(PUBLIC_INTERFACES.read_text(encoding="utf-8"))
    compatibility = _normalized(COMPATIBILITY.read_text(encoding="utf-8"))
    requirements = {Requirement(req).name: req for req in project["dependencies"]}
    for package in ("dag-ml", "dag-ml-data", "nirs4all-io", "nirs4all-formats", "nirs4all-core", "nirs4all-methods", "pls4all"):
        assert f"`{requirements[package]}`" in public
    methods = workflow["on"]["workflow_dispatch"]["inputs"]["methods_package"]["default"]
    dag = requirements["dag-ml"]
    assert methods == requirements["nirs4all-methods"]
    commands = "\n".join(step.get("run", "") for step in workflow["jobs"]["n4m-binding"]["steps"])
    assert f'"{dag}"' in commands and "scripts/smoke_installed_package.py" in commands
    assert f"`methods-installed.yml` installs `{dag}` and defaults to `{methods}`" in compatibility
    assert "`scripts/smoke_installed_package.py`" in compatibility
    assert "Historical SDK 1.0.1" in public
    assert "`dag-ml==0.3.25`" in public
    assert "Historical SDK 1.4.0" in compatibility
    assert "`dag-ml==0.3.34` and `nirs4all-methods==1.3.2`" in compatibility


def test_installed_methods_evidence_and_r2_release_record_are_published() -> None:
    """The documented CI proof preserves its narrow R2/default boundary."""

    compatibility = _normalized(COMPATIBILITY.read_text(encoding="utf-8"))
    changelog = _normalized(CHANGELOG.read_text(encoding="utf-8"))
    r2_audit = _normalized(R2_AUDIT.read_text(encoding="utf-8"))

    assert "`test_terminal_predict_lowerer.py`" in compatibility
    assert "`test_native_methods_witness.py`" in compatibility
    meter = json.loads(PACKAGED_LEDGER.read_text(encoding="utf-8"))["coverage_meter"]
    assert f"| → fail closed (`EXPECTED_REFUSAL`) | **{meter['refusal']}**" in compatibility
    assert f"| → run native on dag-ml | **{meter['native']}**" in compatibility
    assert f"| `NUM_PREDICTIONS_DIVERGENCE` parity-notes (PASS) | **{meter['num_predictions_divergence']}**" in compatibility
    assert "`refit_params_use_all_partitions`" in compatibility

    assert "process-local live Methods execution observation" in changelog
    assert "strict callback-free terminal prediction form" in changelog
    assert "`dag-ml==0.3.25`" in changelog
    assert "`dag-ml-data==0.2.11`" in changelog
    assert "`nirs4all-core==0.3.30`" in changelog
    assert "`nirs4all-methods==1.0.18`" in changelog
    assert "`nirs4all-io>=0.1.18`" in changelog
    assert "one remaining explicitly ledgered native coverage refusal" in changelog

    assert "Le lot #122 (merge `0f612509`)" in r2_audit
    assert "À l'instant historique du lot #122" in r2_audit
    assert "`dag-ml==0.3.19` et `nirs4all-methods==1.0.13`" in r2_audit
    assert "ne rend pas R2 complet" in r2_audit
    assert "ne change pas le défaut `legacy`" in r2_audit


def test_r2_audit_links_to_the_available_root_roadmap_without_reclassifying_historical_ids() -> None:
    """The audit must not cite a removed roadmap or invent sections in the current one."""

    r2_audit = _normalized(R2_AUDIT.read_text(encoding="utf-8"))

    assert (REPOSITORY_ROOT / "Roadmap.md").is_file()
    assert "[`Roadmap.md`](../../../Roadmap.md)" in r2_audit
    assert "ROADMAP_BACKEND_NATIF_V1.md" not in r2_audit
    assert "repères historiques de portage" in r2_audit
    assert "ne désignent pas des sections de cette feuille de route" in r2_audit


def test_documented_compatibility_counts_follow_the_packaged_ledger() -> None:
    """The prose and byte-identical compatibility resources keep their scopes separate."""

    assert DOCUMENTED_LEDGER.read_bytes() == PACKAGED_LEDGER.read_bytes()
    ledger = json.loads(PACKAGED_LEDGER.read_text(encoding="utf-8"))
    assert ledger["coverage_meter"]["refusal"] == 2
    assert ledger["coverage_meter"]["native"] == 93
    assert ledger["coverage_meter"]["expected_refusal_target"] == 0
    assert [row["case"] for row in ledger["expected_refusal"]] == ["branch_separation_by_filter", "branch_separation_by_tag"]
    assert ledger["coverage_meter"]["num_predictions_divergence"] == 4
    methods_installed = next(entry for entry in ledger["cross_engine_surfaces"] if entry["surface"] == "methods_installed")
    assert methods_installed["status"] == "exists"
