# Shortcuts for native builds, the JS/TS workspace and desktop packaging.
# Options and targets are documented in docs/guide/build.md.

BUILD_DIR  ?= build
BUILD_TYPE ?= Release

CLANG_FORMAT   ?= clang-format
CLANG_TIDY     ?= clang-tidy
RUN_CLANG_TIDY ?= run-clang-tidy
TIDY           ?= 1

TARGET := tyloi-host

ifeq ($(OS),Windows_NT)
  DEFAULT_CC  := clang-cl
  DEFAULT_CXX := clang-cl
  JOBS        ?= $(NUMBER_OF_PROCESSORS)
  EXE         := .exe
else
  DEFAULT_CC  := clang
  DEFAULT_CXX := clang++
  JOBS        ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu)
endif

# GNU Make predefines CC and CXX, so ?= alone would keep cc and g++.
ifneq ($(filter default undefined,$(origin CC)),)
  CC := $(DEFAULT_CC)
endif
ifneq ($(filter default undefined,$(origin CXX)),)
  CXX := $(DEFAULT_CXX)
endif

.PHONY: all help configure engine server studio plugins build package serve test clean check lint format

BUILD_PARTS := engine server studio plugins
DEFAULT_BUILD_PARTS := engine server studio

all: help

help:
	@echo "make build                          build engine, server and studio Web UI"
	@echo "make build engine|server|studio|plugins"
	@echo "                                    build one part"
	@echo "make serve [studio]                 start Studio on http://127.0.0.1:11435 (needs make build)"
	@echo "make serve agent                    build plugin and start Agent Web on http://127.0.0.1:8092"
	@echo "make engine R=<target>              build one native target, e.g. a test binary"
	@echo "make test [ts|cpp|engine]           run TS and/or C++ tests (R=<target> for one C++ test)"
	@echo "make configure                      use Clang (override CC/CXX, run make clean when switching)"
	@echo "make check [ts|cpp]                 format check, type check, lint and proto check (both languages by default)"
	@echo "make lint [ts|cpp]                  ESLint and clang-tidy (R=<regex> filters C++ paths)"
	@echo "make format [ts|cpp]                Prettier and clang-format (CHECK=1 or true for dry run)"
	@echo "                                    FILES=\"csrc/path.cpp ...\" limits C++ formatting"
	@echo "make package [studio|agent]         package one app (default: studio; CLEAN=1 for clean rebuild)"
	@echo "make clean                          remove $(BUILD_DIR)/ and JS dist outputs"

$(BUILD_DIR)/build.ninja: Makefile
	CC="$(CC)" CXX="$(CXX)" cmake -S csrc -B $(BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DCMAKE_C_COMPILER="$(CC)" -DCMAKE_CXX_COMPILER="$(CXX)" -DTYLOINFER_BUILD_RPC=ON $(CMAKE_ARGS)

configure: $(BUILD_DIR)/build.ninja

# The native inference runtime; R=<target> builds that one target instead.
ifneq ($(filter test,$(MAKECMDGOALS)),)
engine:
	@:
else
engine: configure
	cmake --build $(BUILD_DIR) --target $(or $(R),$(TARGET) tyloi-engine) --parallel $(JOBS)
endif

# A named part makes 'make build <part>' build just that part.
build: $(or $(filter $(BUILD_PARTS),$(MAKECMDGOALS)),$(DEFAULT_BUILD_PARTS))

node_modules/.modules.yaml: pnpm-lock.yaml pnpm-workspace.yaml package.json
node_modules/.modules.yaml node_modules/.bin/dsh:
	pnpm install --frozen-lockfile --prod=false

server: node_modules/.modules.yaml
	pnpm build:server

plugins: node_modules/.modules.yaml
	pnpm build:plugins

ifneq ($(filter package serve,$(MAKECMDGOALS)),)
.PHONY: studio agent
studio agent:
	@:
else
studio: node_modules/.modules.yaml
	pnpm build:studio
endif

ifneq ($(filter-out 0 1 false true,$(CLEAN)),)
$(error Invalid CLEAN='$(CLEAN)'; expected 1/true or 0/false)
endif

package: node_modules/.modules.yaml
	node packaging/build.ts --app "$(or $(filter studio agent,$(MAKECMDGOALS)),studio)" $(if $(filter 1 true,$(CLEAN)),--clean)

ifneq ($(filter agent,$(MAKECMDGOALS)),)
serve: export TYLOINFER_RUNTIME := $(abspath $(BUILD_DIR)/$(TARGET)$(EXE))
serve: $(if $(and $(wildcard $(BUILD_DIR)/$(TARGET)$(EXE)),$(wildcard $(BUILD_DIR)/tyloi-engine$(EXE))),,engine) node_modules/.bin/dsh
	pnpm build:plugins
	node scripts/serve-agent.mjs
else
# Studio uses the existing make build output.
serve:
	node dist/server/main.js --runtime "$(abspath $(BUILD_DIR)/$(TARGET)$(EXE))" --web app/web/dist
endif

# Language selectors shared by test, check, lint and format.
ifneq ($(filter test check lint format,$(MAKECMDGOALS)),)
.PHONY: ts cpp
ts cpp:
	@:
endif

# make test [ts|cpp|engine]: runs both languages by default, or only C++ when R=<target> is set.
ifneq ($(filter test,$(MAKECMDGOALS)),)
TEST_SELECTED := $(filter ts cpp,$(MAKECMDGOALS)) $(if $(filter engine,$(MAKECMDGOALS)),cpp)
TEST_PARTS := $(or $(strip $(TEST_SELECTED)),$(if $(R),cpp,ts cpp))

test: $(if $(filter ts,$(TEST_PARTS)),node_modules/.modules.yaml) $(if $(filter cpp,$(TEST_PARTS)),configure)
ifneq ($(filter ts,$(TEST_PARTS)),)
	pnpm test
endif
ifneq ($(filter cpp,$(TEST_PARTS)),)
ifneq ($(R),)
	cmake -Dbuild="$(BUILD_DIR)" -Dselector="$(R)" -Djobs="$(JOBS)" -P csrc/tests/run_selected.cmake
else
	cmake --build $(BUILD_DIR) --parallel $(JOBS)
	ctest --test-dir $(BUILD_DIR) --parallel $(JOBS) --no-tests=error --output-on-failure
endif
endif
endif

# Quality commands: check, lint and format.
ifneq ($(filter check lint format,$(MAKECMDGOALS)),)
QUALITY_PARTS := $(or $(filter ts cpp,$(MAKECMDGOALS)),ts cpp)

ifneq ($(filter-out 0 1 false true,$(CHECK)),)
$(error Invalid CHECK='$(CHECK)'; expected 1/true or 0/false)
endif
ifneq ($(filter-out 0 1 false true,$(TIDY)),)
$(error Invalid TIDY='$(TIDY)'; expected 1/true or 0/false)
endif

CPP_COMMANDS := $(wildcard $(BUILD_DIR)/compile_commands.json)
# run-clang-tidy ORs separate regexes. Keep R inside the first-party filter.
CPP_LINT_EXCLUDE := engine/tensor/encoding/ggml/|engine/backends/cuda/kernels/ggml/|engine/requests/text/src/unicode-data\.cpp$$|.*\.cu$$
CPP_LINT_FILTER := ^$(if $(R),(?=.*(?:$(value R)))).*/csrc/(?!$(CPP_LINT_EXCLUDE))
CPP_FORMAT_PATTERNS := $(addprefix csrc/%.,c h hpp cc cpp cu cuh m mm)
CPP_FORMAT_FILES := $(or $(FILES),$(subst %,*,$(CPP_FORMAT_PATTERNS)))
CPP_FORMAT_EXCLUDES := ':(exclude,glob)csrc/engine/tensor/encoding/ggml/**' \
	':(exclude,glob)csrc/engine/backends/cuda/kernels/ggml/**' \
	':(exclude,glob)csrc/engine/requests/text/src/unicode-data.cpp'

check lint: $(if $(filter ts,$(QUALITY_PARTS)),node_modules/.modules.yaml)
ifneq ($(filter ts,$(QUALITY_PARTS)),)
	pnpm $(if $(filter check,$@),check,lint)
endif
ifneq ($(filter cpp,$(QUALITY_PARTS)),)
	$(if $(filter check,$@),$(MAKE) format cpp CHECK=1)
	node lint/cpp/check.ts --baseline lint/cpp/baseline.json $(if $(CPP_COMMANDS),--compile-commands "$(CPP_COMMANDS)")
ifeq ($(filter 0 false,$(TIDY)),)
	$(MAKE) configure
	@command -v "$(RUN_CLANG_TIDY)" >/dev/null || { echo "Missing $(RUN_CLANG_TIDY) on PATH" >&2; exit 1; }
	@command -v "$(CLANG_TIDY)" >/dev/null || { echo "Missing $(CLANG_TIDY) on PATH" >&2; exit 1; }
	$(RUN_CLANG_TIDY) -p $(BUILD_DIR) -j $(JOBS) -clang-tidy-binary $(CLANG_TIDY) \
		-config-file csrc/.clang-tidy '$(CPP_LINT_FILTER)'
endif
endif

ifeq ($(words $(QUALITY_PARTS)),2)
# Report both formatters' results even when the first finds unformatted files.
format:
	@status=0; \
	$(MAKE) format ts || status=$$?; \
	$(MAKE) format cpp || status=$$?; \
	exit $$status
else ifeq ($(QUALITY_PARTS),ts)
format: node_modules/.modules.yaml
	pnpm $(if $(filter 1 true,$(CHECK)),format:check,format)
else
format:
	@command -v "$(CLANG_FORMAT)" >/dev/null || { echo "Missing $(CLANG_FORMAT) on PATH" >&2; exit 1; }
	$(if $(filter-out $(CPP_FORMAT_PATTERNS),$(FILES)),$(error FILES must name C/C++ sources under csrc/))
	@set -e; \
	matched=$$(git ls-files -- $(foreach path,$(CPP_FORMAT_FILES),'$(path)') $(CPP_FORMAT_EXCLUDES)); \
	if [ -z "$$matched" ]; then echo "No tracked first-party C++ files matched" >&2; exit 1; fi; \
	git ls-files -z -- $(foreach path,$(CPP_FORMAT_FILES),'$(path)') $(CPP_FORMAT_EXCLUDES) | \
		xargs -0 -n 100 -P $(JOBS) $(CLANG_FORMAT) --style=file:csrc/.clang-format \
			$(if $(filter 1 true,$(CHECK)),--dry-run --Werror,-i)
endif
endif

clean:
	rm -rf $(BUILD_DIR) dist app/web/dist app/plugins/dist
