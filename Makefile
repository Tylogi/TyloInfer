# Shortcuts for native builds, the app workspace and desktop packaging.
# Options and targets are documented in docs/guide/build.md.

BUILD_DIR  ?= build
BUILD_TYPE ?= Release

TARGET := tyloi-host

ifeq ($(OS),Windows_NT)
  JOBS      ?= $(NUMBER_OF_PROCESSORS)
  RUNTIME   := $(BUILD_DIR)/$(TARGET).exe
else
  JOBS      ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu)
ifeq ($(shell uname -s),Darwin)
  RUNTIME   := $(BUILD_DIR)/metal/$(TARGET)
else
  RUNTIME   := $(BUILD_DIR)/$(TARGET)
endif
endif

.PHONY: all help configure engine server ui dev build package serve test clean

PARTS := engine server ui

all: help

help:
	@echo "make build                       all three parts below"
	@echo "make build engine|server|ui      one part: C++ runtime / TS server / Web UI"
	@echo "make serve                       start Studio on http://127.0.0.1:11435 (needs make build)"
	@echo "make engine R=<target>           build one native target, e.g. a test binary"
	@echo "make test engine                 build and run the native C++ tests (R=<target> for one)"
	@echo "make dev                         build all three parts"
	@echo "make package studio|agent        package one app (default: Studio)"
	@echo "make package agent -- --clean    clean rebuild of Agent"
	@echo "make clean                       remove $(BUILD_DIR)/"

$(BUILD_DIR)/CMakeCache.txt: Makefile
	cmake -S csrc -B $(BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)

configure: $(BUILD_DIR)/CMakeCache.txt

# The native inference runtime; R=<target> builds that one target instead.
engine: configure
	cmake --build $(BUILD_DIR) --target $(or $(R),$(TARGET)) --parallel $(JOBS)

# Everything a local run needs; serve depends on none of it. A named part makes
# make build <part> build just that part.
build: $(or $(filter $(PARTS),$(MAKECMDGOALS)),$(PARTS))

server: app/node_modules/.modules.yaml
	cd app && pnpm build:server

dev: engine server ui

app/node_modules/.modules.yaml: app/pnpm-lock.yaml app/pnpm-workspace.yaml app/package.json
	cd app && pnpm install --frozen-lockfile --prod=false

ui: app/node_modules/.modules.yaml
	cd app && pnpm build:studio

package: app/node_modules/.modules.yaml
	node packaging/build.ts --app "$(or $(filter studio agent,$(MAKECMDGOALS)),studio)" $(if $(filter --clean,$(MAKECMDGOALS)),--clean)

# Start only; run make build first so the runtime and Web UI exist.
serve:
	node app/dist/server/main.js --runtime "$(abspath $(RUNTIME))" --web app/web/dist

# make test engine runs the native tests: the full build covers every test
# executable CMake configured. R=<target> builds and runs that one only; engine
# then rebuilds the same target, which ninja reports as no work.
test: configure
	cmake --build $(BUILD_DIR) $(if $(R),--target $(R),) --parallel $(JOBS)
	ctest --test-dir $(BUILD_DIR) -R '$(or $(R),.)' --output-on-failure

# With package, these goals are arguments, not separate build or cleanup jobs.
ifneq ($(filter package,$(MAKECMDGOALS)),)
.PHONY: studio agent --clean
studio agent --clean:
	@:
ifneq ($(filter clean,$(MAKECMDGOALS)),)
$(error Use 'make package $(or $(filter studio agent,$(MAKECMDGOALS)),studio) -- --clean')
endif
else
clean:
	rm -rf $(BUILD_DIR)
endif
