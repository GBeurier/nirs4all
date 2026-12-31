# CLI controls

Run these from the Core root with `NIRS4ALL_CORE_CLI`, `N4M_LIBRARY_PATH`
and `N4M_EXPECTED_LIBRARY_SHA256` set as in the [installed check](../workflows/README.md).

```sh
python tests/parity/catalog/operations.py
python tests/parity/catalog/guards.py
```

They exercise training-only operations, terminal procedures, explicit stacks,
operand alignment and refusals. For individual Methods roles across languages,
run the [node battery](../../../conformance/batteries/README.md).

Methods builds without RFR or MIXEFF must give the specific backend refusal
for fANOVA or mixed effects. The log names each unavailable backend. On builds
with those backends the checks exercise evaluation rows and group identities.
