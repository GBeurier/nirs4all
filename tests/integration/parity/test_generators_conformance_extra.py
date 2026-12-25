"""The exact variants that the constraint cases of the parity registry keep.

DAG-ML tests the constraints themselves. These tests hold the cases of the registry to their
variants, which the scores of a dual run cannot show.
"""

from __future__ import annotations

import pytest
from n4m import roles
from n4m.roles import FirstDerivative

from nirs4all.pipeline.config.generator import expand_spec, is_generator_node

pytestmark = pytest.mark.parity


# ---------------------------------------------------------------------------
# EXACT survivor-set lock for the constraint cases (MUST-FIX 2).
#
# The dual-engine conformance test asserts num_predictions / scores / top-models
# / y_pred — all of which pass even if a constraint pruned the WRONG members as
# long as the COUNT is right and the winner happens to coincide. These DSL-level
# assertions pin the EXACT surviving variant identities (by operator class name)
# that ``expand_spec`` — the single source of truth BOTH engines host-expand from
# — produces, so a wrong-prune (right count, wrong members) fails here.
#
# CRITICAL: the survivor signature is derived from the ACTUAL runnable case's
# ``pipeline_factory()`` generator node (looked up in the registry), NOT from a
# hand-copied lambda. So ``_CONSTRAINT_SURVIVORS`` holds ONLY the expected RESULT;
# there is no second copy of the spec to drift from. If a case's generator node
# changes, ``expand_spec`` on the real node yields a different survivor set and the
# assertion fails — there is no stale lambda to mask the drift.
# ---------------------------------------------------------------------------


def _survivor_signatures(node: dict) -> set[frozenset[str]]:
    """Canonical survivor set: each variant -> frozenset of its operator class names.

    A `_or_`-pick / `_cartesian_` variant is a LIST of operator classes; order is
    irrelevant to "which preprocessors co-occur", so each variant collapses to a
    frozenset of class names and the whole expansion to a set of those frozensets.
    """
    out: set[frozenset[str]] = set()
    for variant in expand_spec(node):
        members = variant if isinstance(variant, list) else [variant]
        out.add(frozenset(getattr(m, "__name__", str(m)) for m in members))
    return out


def _extract_generator_node(pipeline: list) -> dict:
    """Return the single top-level generator-node dict in a pipeline's steps.

    The constraint cases each have exactly one step dict carrying a generation
    keyword (``_or_`` / ``_cartesian_``). Raise if zero or more than one is found,
    so a structural change to the case (no longer a single generator node) fails
    loudly rather than silently picking the wrong step.
    """
    nodes = [s for s in pipeline if isinstance(s, dict) and is_generator_node(s)]
    if len(nodes) != 1:
        raise AssertionError(f"expected exactly one generator node in the pipeline, found {len(nodes)}")
    return nodes[0]


def _names(*classes: type) -> frozenset[str]:
    return frozenset(c.__name__ for c in classes)


# (case_name -> EXACT expected survivor signatures). NO spec copy here — the spec
# is read from the registry case's pipeline_factory() at assert time, so this dict
# is purely the expected post-prune RESULT each case must produce.
_CONSTRAINT_SURVIVORS: dict[str, set[frozenset[str]]] = {
    # generator_or_pick_mutex: C(4,2)=6, mutex [SNV,MSC] removes {SNV,MSC} -> 5.
    "generator_or_pick_mutex": {
        _names(roles.SNV, roles.Detrend),
        _names(roles.SNV, FirstDerivative),
        _names(roles.MSC, roles.Detrend),
        _names(roles.MSC, FirstDerivative),
        _names(roles.Detrend, FirstDerivative),
    },
    # generator_or_pick_mutex3: SIZE-3 mutex [SNV,MSC,Detrend] over pick=3 of 4. C(4,3)=4; legacy
    # ("not all co-occur" / issubset) forbids ONLY {SNV,MSC,Detrend} (the all-three-present combo)
    # and KEEPS every combo with just two of the group -> 3 survivors. A "<=1 present" reading would
    # wrongly prune all four to 0, so this lock catches a >2-mutex over-prune (member-level, not count).
    "generator_or_pick_mutex3": {
        _names(roles.SNV, roles.MSC, FirstDerivative),
        _names(roles.SNV, roles.Detrend, FirstDerivative),
        _names(roles.MSC, roles.Detrend, FirstDerivative),
    },
    # generator_or_pick_requires: SNV requires MSC -> SNV-without-MSC pairs drop -> 4.
    "generator_or_pick_requires": {
        _names(roles.SNV, roles.MSC),
        _names(roles.MSC, roles.Detrend),
        _names(roles.MSC, FirstDerivative),
        _names(roles.Detrend, FirstDerivative),
    },
    # generator_or_pick_exclude: exact pair {SNV,Detrend} dropped -> 5.
    "generator_or_pick_exclude": {
        _names(roles.SNV, roles.MSC),
        _names(roles.SNV, FirstDerivative),
        _names(roles.MSC, roles.Detrend),
        _names(roles.MSC, FirstDerivative),
        _names(roles.Detrend, FirstDerivative),
    },
    # generator_cartesian_exclude: 2x2 cartesian (4 pipelines), {SNV,Detrend} pruned -> 3.
    "generator_cartesian_exclude": {
        _names(roles.SNV, FirstDerivative),
        _names(roles.MSC, roles.Detrend),
        _names(roles.MSC, FirstDerivative),
    },
    # generator_constraint_prunes_to_one: two mutex pairs prune C(3,2)=3 -> 1 ({MSC,Detrend}).
    "generator_constraint_prunes_to_one": {_names(roles.MSC, roles.Detrend)},
    # generator_combined_constraints: mutex [SNV,MSC] + exclude {Detrend,1stDer} -> 6-1-1 = 4.
    "generator_combined_constraints": {
        _names(roles.SNV, roles.Detrend),
        _names(roles.SNV, FirstDerivative),
        _names(roles.MSC, roles.Detrend),
        _names(roles.MSC, FirstDerivative),
    },
}


@pytest.mark.parametrize("name,expected", sorted(_CONSTRAINT_SURVIVORS.items()), ids=sorted(_CONSTRAINT_SURVIVORS))
def test_constraint_exact_survivor_set(name: str, expected: set[frozenset[str]]) -> None:
    """The EXACT surviving variant set (members, not just count) of the ACTUAL registry case.

    Reads the generator node from the REAL runnable case (``get(name).pipeline_factory()``)
    and asserts ``expand_spec`` (the host-expansion source of truth both engines use)
    yields precisely ``expected``. Because the spec comes from the registry — not a
    hand-copied lambda — a wrong-prune (right COUNT, wrong MEMBERS) OR a drift in the
    case's generator node both fail here; there is no second spec to mask it.
    """
    from tests.integration.parity import conftest  # noqa: F401  populate registry
    from tests.integration.parity._registry import get

    node = _extract_generator_node(get(name).pipeline_factory())
    actual = _survivor_signatures(node)
    assert actual == expected, (
        f"{name}: registry case's constraint pruned the WRONG survivor set\n"
        f"  expected: {sorted(sorted(s) for s in expected)}\n"
        f"  actual:   {sorted(sorted(s) for s in actual)}"
    )


def test_constraint_survivor_lock_covers_registry() -> None:
    """Drift guard (both directions): the survivor lock and the registry stay in lockstep.

    Two failure modes:

    * a survivor-locked name that is NOT a real registry case (renamed/removed case
      without updating the lock) -> the per-case test above would error on lookup, and
      this fails fast with a clear message;
    * a registry case that DECLARES a constraint keyword (`_mutex_` / `_requires_` /
      `_exclude_`) but is NOT survivor-locked -> a new constraint case shipped without
      an EXACT-survivor lock, a silent coverage hole. This direction is what makes the
      lock self-extending: you cannot add a constraint case and forget to lock it.
    """
    from tests.integration.parity import conftest  # noqa: F401  populate registry
    from tests.integration.parity._registry import all_cases

    cases = {c.name: c for c in all_cases()}
    locked = set(_CONSTRAINT_SURVIVORS)

    missing = locked - set(cases)
    assert not missing, f"survivor-locked names not in the case registry (renamed/removed?): {sorted(missing)}"

    # A registry case whose generator node carries a pruning constraint keyword but
    # has no survivor lock is an uncovered constraint case.
    constraint_kw = {"_mutex_", "_requires_", "_exclude_"}
    unlocked_constraint_cases = set()
    for name, case in cases.items():
        if name in locked or case.skip_reason:
            continue
        try:
            node = _extract_generator_node(case.pipeline_factory())
        except AssertionError:
            continue  # not a single-generator-node case
        if constraint_kw & set(node):
            unlocked_constraint_cases.add(name)
    assert not unlocked_constraint_cases, (
        "constraint cases without an EXACT-survivor lock (add to _CONSTRAINT_SURVIVORS): "
        f"{sorted(unlocked_constraint_cases)}"
    )


def test_survivor_lock_catches_simulated_registry_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """PROOF the guard catches drift: drift a registry case's node and the REAL lock FAILS.

    Simulates a genuine registry drift by replacing the case in the global
    ``_REGISTRY`` with a ``dataclasses.replace`` copy whose ``pipeline_factory``
    yields a generator node that prunes a DIFFERENT survivor set (the COUNT is even
    preserved — exclude a different pair so 5 survivors remain — but the MEMBERS
    differ). It then invokes the EXACT assertion path
    ``test_constraint_exact_survivor_set`` uses against the unchanged locked expected
    set and asserts it RAISES. This proves the lock is bound to the ACTUAL registry
    spec: had drift been masked by a stale spec copy, the assertion would pass.
    """
    import dataclasses

    from tests.integration.parity import (
        _registry,
        conftest,  # noqa: F401  populate registry
    )

    name = "generator_or_pick_exclude"  # locked: {SNV,Detrend} excluded -> 5 survivors
    case = _registry.get(name)
    expected = _CONSTRAINT_SURVIVORS[name]
    tail = case.pipeline_factory()[1:]  # splitter + model, unchanged

    # Drifted node: same 4 ops + pick 2, but exclude a DIFFERENT pair {MSC,1stDer}.
    # Still 5 survivors (same COUNT) but a different MEMBER set than the lock.
    def _drifted_factory() -> list:
        return [
            {"_or_": [roles.SNV, roles.MSC, roles.Detrend, FirstDerivative], "pick": 2, "_exclude_": [[roles.MSC, FirstDerivative]]},
            *tail,
        ]

    drifted_case = dataclasses.replace(case, pipeline_factory=_drifted_factory)
    monkeypatch.setitem(_registry._REGISTRY, name, drifted_case)  # noqa: SLF001

    # Sanity: the drift keeps the same survivor COUNT, so only a MEMBER-level lock can catch it.
    drifted_node = _extract_generator_node(_registry.get(name).pipeline_factory())
    assert len(_survivor_signatures(drifted_node)) == len(expected)

    # Invoke the REAL production assertion (not an inline copy) against the unchanged
    # locked expected set — with the registry drifted, it MUST raise. This is the proof
    # the lock binds to the live registry spec, so a drift in a runnable case fails.
    with pytest.raises(AssertionError, match="WRONG survivor set"):
        test_constraint_exact_survivor_set(name, expected)
