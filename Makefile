# Shortcuts for native builds, the app workspace and desktop packaging.
# Options and targets are documented in docs/guide/build.md.

BUILD_DIR  ?= build
BUILD_TYPE ?= Release

TARGET := tyloi-host

ifeq ($(OS),Windows_NT)
  DEFAULT_CC  := clang-cl
  DEFAULT_CXX := clang-cl
  JOBS      ?= $(NUMBER_OF_PROCESSORS)
  RUNTIME   := $(BUILD_DIR)/$(TARGET).exe
else
  DEFAULT_CC  := clang
  DEFAULT_CXX := clang++
  JOBS      ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu)
ifeq ($(shell uname -s),Darwin)
  RUNTIME   := $(BUILD_DIR)/metal/$(TARGET)
else
  RUNTIME   := $(BUILD_DIR)/$(TARGET)
endif
endif

# GNU Make predefines CC and CXX, so ?= alone would keep cc and g++.
ifneq ($(filter default undefined,$(origin CC)),)
  CC := $(DEFAULT_CC)
endif
ifneq ($(filter default undefined,$(origin CXX)),)
  CXX := $(DEFAULT_CXX)
endif

.PHONY: all help configure engine server ui dev build package serve test clean check lint format

PARTS := engine server ui

all: help

help:
	@echo "make build                       all three parts below"
	@echo "make build engine|server|ui      one part: C++ runtime / TS server / Web UI"
	@echo "make serve [studio]              start Studio on http://127.0.0.1:11435 (needs make build)"
	@echo "make serve agent                 start Agent Web on http://127.0.0.1:8092 (installs plugin once)"
	@echo "make engine R=<target>           build one native target, e.g. a test binary"
	@echo "make test engine                 build and run the native C++ tests (R=<target> for one)"
	@echo "make configure                   use Clang (override CC/CXX, run make clean when switching)"
	@echo "make check [ts|cpp]              typecheck and lint"
	@echo "make lint [ts|cpp]               run ESLint"
	@echo "make format [ts|cpp]             run Prettier (CHECK=1 to check without writing)"
	@echo "                                 default runs ts and reports the cpp TODO"
	@echo "make dev                         build all three parts"
	@echo "make package studio|agent        package one app (default: Studio)"
	@echo "make package agent -- --clean    clean rebuild of Agent"
	@echo "make clean                       remove $(BUILD_DIR)/"

$(BUILD_DIR)/CMakeCache.txt: Makefile
	cmake -S csrc -B $(BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DCMAKE_C_COMPILER="$(CC)" -DCMAKE_CXX_COMPILER="$(CXX)"

configure: $(BUILD_DIR)/CMakeCache.txt

# The native inference runtime; R=<target> builds that one target instead.
ifneq ($(filter test,$(MAKECMDGOALS)),)
engine: test
else
engine: configure
	cmake --build $(BUILD_DIR) --target $(or $(R),$(TARGET)) --parallel $(JOBS)
endif

# A named part makes make build <part> build just that part.
build: $(or $(filter $(PARTS),$(MAKECMDGOALS)),$(PARTS))

server: app/node_modules/.modules.yaml
	cd app && pnpm build:server

dev: engine server ui

app/node_modules/.modules.yaml: app/pnpm-lock.yaml app/pnpm-workspace.yaml app/package.json
app/node_modules/.modules.yaml app/node_modules/.bin/dsh:
	cd app && pnpm install --frozen-lockfile --prod=false

ui: app/node_modules/.modules.yaml
	cd app && pnpm build:studio

package: app/node_modules/.modules.yaml
	node packaging/build.ts --app "$(or $(filter studio agent,$(MAKECMDGOALS)),studio)" $(if $(filter --clean,$(MAKECMDGOALS)),--clean)

ifneq ($(filter agent,$(MAKECMDGOALS)),)
serve: export TYLOINFER_RUNTIME := $(abspath $(RUNTIME))
serve: $(if $(wildcard $(RUNTIME)),,engine) app/plugins/dist/dsh/package.json
	node scripts/serve-agent.mjs

app/plugins/dist/dsh/package.json: app/package.json $(wildcard app/plugins/*.ts app/plugins/*.yml app/plugins/host/*.ts app/plugins/client/*) | app/node_modules/.bin/dsh
	cd app && pnpm build:plugins
else
# Studio uses the existing make build output.
serve:
	node app/dist/server/main.js --runtime "$(abspath $(RUNTIME))" --web app/web/dist
endif

# make test engine runs the native tests: the full build covers every test
# executable CMake configured. R selects a build target and its exact test name
# or an exact CTest label for targets with a differently named self-test.
test: configure
ifneq ($(R),)
	cmake -Dbuild="$(BUILD_DIR)" -Dselector="$(R)" -Djobs="$(JOBS)" -P csrc/tests/run_selected.cmake
else
	cmake --build $(BUILD_DIR) --parallel $(JOBS)
	ctest --test-dir $(BUILD_DIR) --no-tests=error --output-on-failure
endif

# Only quality commands accept language selectors.
ifneq ($(filter check lint format,$(MAKECMDGOALS)),)
QUALITY_PARTS := $(or $(filter ts cpp,$(MAKECMDGOALS)),ts cpp)
.PHONY: ts cpp check-ts lint-ts format-ts
ts cpp:
	@:

ifneq ($(filter-out 0 1 false true,$(CHECK)),)
$(error Invalid CHECK='$(CHECK)'; expected 1/true or 0/false)
endif

check lint format: %: $(if $(filter ts,$(QUALITY_PARTS)),%-ts)
ifneq ($(filter cpp,$(QUALITY_PARTS)),)
	@echo "[TODO] cpp $@ is not implemented yet (see TyloInfer TODO)"
endif

check-ts lint-ts format-ts: app/node_modules/.modules.yaml
lint-ts:
	cd app && pnpm lint

check-ts:
	cd app && pnpm typecheck && pnpm lint

format-ts:
	cd app && pnpm $(if $(filter 1 true,$(CHECK)),format:check,format)
endif

# App names select the package or Web entry point.
ifneq ($(filter package serve,$(MAKECMDGOALS)),)
.PHONY: studio agent
studio agent:
	@:
endif

ifneq ($(filter package,$(MAKECMDGOALS)),)
.PHONY: --clean
--clean:
	@:
ifneq ($(filter clean,$(MAKECMDGOALS)),)
$(error Use 'make package $(or $(filter studio agent,$(MAKECMDGOALS)),studio) -- --clean')
endif
else
clean:
	rm -rf $(BUILD_DIR)
endif
