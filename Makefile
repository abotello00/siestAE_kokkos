# siesta_kokkos single-entry CI & quality gates (IMPLEMENTATION_PLAN.md §6.3)

PY          := .venv/bin/python
PYTEST      := $(PY) -m pytest
REPORTS     := reports
LLVM_BIN    := $(firstword $(wildcard /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin))
CLANG_FMT   := $(shell if [ -x $(LLVM_BIN)/clang-format ]; then echo $(LLVM_BIN)/clang-format; else command -v clang-format; fi)
SPGLIB_INC  := $(firstword $(wildcard $(SPGLIB_ROOT)/include /opt/homebrew/opt/spglib/include /usr/local/opt/spglib/include))
CLANG_TIDY  := $(shell if [ -x $(LLVM_BIN)/clang-tidy ]; then echo $(LLVM_BIN)/clang-tidy; else command -v clang-tidy; fi)
CPP_SOURCES := $(shell find include src apps tests/cpp -type f \( -name '*.hpp' -o -name '*.cpp' \) | sort)
TIDY_SRCS   := $(shell find src apps -type f -name '*.cpp' | sort)
# OpenMP preset: Homebrew libomp on macOS, the compiler's OpenMP on Linux (same build/cpu-openmp directory).
OMP_PRESET  := $(if $(filter Darwin,$(shell uname -s)),cpu-openmp,linux-openmp)
# Doxygen 1.18.0 segfaults on this tree (OPEN_ISSUES E10); 1.14.0 is clean: make docs DOXYGEN=/path/to/doxygen
DOXYGEN     ?= doxygen

.PHONY: venv build build-serial build-openmp format lint docs tutorials kg kg-results test test-refs check clean

venv:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r requirements-dev.txt

build-serial:
	cmake --preset cpu-serial
	cmake --build --preset cpu-serial -j

build-openmp:
	cmake --preset $(OMP_PRESET)
	cmake --build --preset $(OMP_PRESET) -j

build: build-serial build-openmp

format:
	$(CLANG_FMT) -i $(CPP_SOURCES)

lint:
	$(CLANG_FMT) --dry-run --Werror $(CPP_SOURCES)
	$(CLANG_TIDY) --quiet -p build/cpu-serial $(addprefix --extra-arg=-I,$(SPGLIB_INC)) $(TIDY_SRCS)
	$(PY) -m ruff check python kg tests
	$(PY) -m mypy python kg

docs:
	$(DOXYGEN) docs/Doxyfile
	$(PY) -m sphinx -E -W -b html docs docs/_build/html

# The tutorials are "percent" scripts (# %% cells). Each is converted to a notebook and executed, so the notebooks
# in the documentation always show real output. Commit the .py and the .ipynb together. Needs the cpu-openmp
# engine and `pip install -e ".[plot]"` (about 15 minutes on a laptop).
VENV_BIN := $(abspath $(dir $(PY)))
tutorials:
	cd docs/tutorials && for f in [0-9]*.py; do \
	    echo "== $$f"; \
	    $(VENV_BIN)/jupytext --quiet --to ipynb --set-kernel python3 $$f && \
	    PATH="$(VENV_BIN):$$PATH" $(VENV_BIN)/jupyter-execute --inplace --timeout=3600 $${f%.py}.ipynb || exit 1; \
	done

kg: docs
	$(PY) kg/build_kg.py

# Each report is stamped with the source fingerprint, commit and dirty state it ran against
# (kg/provenance.py), so the KG can tell whether its test results still describe the sources (S-9).
STAMP := $(PY) kg/provenance.py run --junit

test:
	mkdir -p $(REPORTS)
	$(STAMP) $(REPORTS)/ctest_serial.junit.xml -- ./build/cpu-serial/siesta_kokkos_tests --reporter junit -o $(REPORTS)/ctest_serial.junit.xml
	OMP_PROC_BIND=false $(STAMP) $(REPORTS)/ctest_openmp.junit.xml -- ./build/cpu-openmp/siesta_kokkos_tests --reporter junit -o $(REPORTS)/ctest_openmp.junit.xml
	$(STAMP) $(REPORTS)/pytest.junit.xml -- $(PYTEST) -q -rfEs --junitxml=$(REPORTS)/pytest.junit.xml

test-refs:
	mkdir -p $(REPORTS)
	$(STAMP) $(REPORTS)/ctest_serial.junit.xml -- ./build/cpu-serial/siesta_kokkos_tests --reporter junit -o $(REPORTS)/ctest_serial.junit.xml
	OMP_PROC_BIND=false $(STAMP) $(REPORTS)/ctest_openmp.junit.xml -- ./build/cpu-openmp/siesta_kokkos_tests --reporter junit -o $(REPORTS)/ctest_openmp.junit.xml
	$(STAMP) $(REPORTS)/pytest.junit.xml -- $(PYTEST) -q -rfEs --require-refs --junitxml=$(REPORTS)/pytest.junit.xml

kg-results:
	$(PY) kg/build_kg.py \
		--junit cpu-serial=$(REPORTS)/ctest_serial.junit.xml \
		--junit cpu-openmp=$(REPORTS)/ctest_openmp.junit.xml \
		--junit local=$(REPORTS)/pytest.junit.xml

check: build lint kg test kg-results

clean:
	rm -rf build docs/_build docs/_doxygen docs/_generated docs/tutorials/work reports .pytest_cache .mypy_cache .ruff_cache
