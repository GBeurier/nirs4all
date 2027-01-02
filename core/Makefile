PYTHON ?= python3
DIST_DIR ?= dist
NIRS4ALL_METHODS_ROOT ?= $(if $(wildcard nirs4all-methods),$(abspath nirs4all-methods),$(abspath ../../nirs4all-methods))
NIRS4ALL_METHODS_LIB_DIR ?= $(NIRS4ALL_METHODS_ROOT)/build/dev-release/cpp/src
NIRS4ALL_METHODS_JS_DIST ?= $(abspath $(NIRS4ALL_METHODS_ROOT)/bindings/js/dist)

.PHONY: test test-workflow-parity test-cross-language-e2e test-e2e-entrypoints test-rust test-python check-wasm-methods-artifact test-wasm test-wasm-strict test-matlab test-matlab-if-available build build-python build-npm build-matlab package-rust clean

test: test-rust test-python test-wasm test-matlab-if-available

test-e2e-entrypoints:
	$(PYTHON) -m py_compile scripts/e2e/*.py

test-cross-language-e2e: test-e2e-entrypoints test-workflow-parity
	$(PYTHON) tests/parity/workflows/onnx_linear.py

# Installed clients as documented in tests/parity/workflows.
test-workflow-parity:
	$(PYTHON) conformance/archives/exchange.py

test-rust:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets -- -D warnings
	cargo test --workspace

test-python:
	PYTHONPATH=bindings/python/src $(PYTHON) -m unittest discover -s bindings/python/tests

check-wasm-methods-artifact:
	@missing=""; \
	for file in index.js n4m.js n4m.wasm; do \
		if [ ! -f "$(NIRS4ALL_METHODS_JS_DIST)/$$file" ]; then \
			missing="$${missing}$${missing:+, }$$file"; \
		fi; \
	done; \
	if [ -n "$$missing" ]; then \
		printf '%s\n' "ERROR: nirs4all-methods JS/WASM dist is incomplete: $(NIRS4ALL_METHODS_JS_DIST) (missing $$missing)"; \
		printf '%s\n' "Build/stage it in the methods checkout:"; \
		printf '%s\n' "  cd $(NIRS4ALL_METHODS_ROOT)"; \
		printf '%s\n' "  cmake --preset emscripten"; \
		printf '%s\n' "  cmake --build --preset emscripten --target n4m_wasm --parallel"; \
		printf '%s\n' "  cd bindings/js && npm ci && npm run build && npm run stage:wasm"; \
		printf '%s\n' "Or set NIRS4ALL_METHODS_JS_DIST=/path/to/nirs4all-methods/bindings/js/dist."; \
		exit 1; \
	fi

test-wasm:
	npm ci --prefix bindings/wasm
	npm test --prefix bindings/wasm

test-wasm-strict: check-wasm-methods-artifact
	npm ci --prefix bindings/wasm
	NIRS4ALL_METHODS_JS_DIST="$(NIRS4ALL_METHODS_JS_DIST)" NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 npm test --prefix bindings/wasm

test-matlab:
	cargo build -p nirs4all --bin nirs4all-core-archive
	NIRS4ALL_CORE_CLI=$(abspath target/debug/nirs4all-core-archive) \
	N4M_LIBRARY_PATH=$(NIRS4ALL_METHODS_LIB_DIR)/libn4m.so \
	octave --quiet --eval "addpath('bindings/matlab/tests'); values; controllers; functions; progress; workspaces"

test-matlab-if-available:
	@if command -v octave >/dev/null 2>&1; then \
		$(MAKE) test-matlab; \
	else \
		printf '%s\n' "SKIP/RISK: the MATLAB/Octave package was not checked: octave is not installed"; \
	fi

build: build-python build-npm build-matlab package-rust

build-python:
	$(PYTHON) -m build bindings/python --outdir $(abspath $(DIST_DIR)/python)

build-npm:
	mkdir -p $(DIST_DIR)/npm
	npm pack ./bindings/wasm --pack-destination $(DIST_DIR)/npm

build-matlab:
	scripts/build-matlab-package.sh $(DIST_DIR)/matlab

package-rust:
	cargo package -p nirs4all

clean:
	rm -rf $(DIST_DIR)
