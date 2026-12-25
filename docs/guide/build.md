# Build and release

CMake builds the native inference runtime in `csrc/` and selects Metal, CUDA or
HIP from the host toolchain. Run the result with
the [TypeScript Server](server.md) and `--runtime`.

[Native build](#quick-start) · [Testing](#testing) · [Stage the Server](#stage-the-typescript-server) · [Desktop packaging](#desktop-packaging) · [Contributing](#contributing)

## Quick start

Install CMake 3.26 or newer, a C++ toolchain, Node.js (`^24.22.3 || >=26.13.1`) and pnpm. CMake uses Node to generate the Unicode table for DeepSeek Engram.

```shell
cd /path/to/TyloInfer

# NVIDIA (Linux or Windows)
cmake -S csrc -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target tyloi-host --parallel

(cd app && pnpm install --frozen-lockfile && pnpm build:studio)
node app/server/main.ts --web app/web/dist --models ./models \
  --runtime build/tyloi-host
```

From the repository root the same build is available through the Makefile:

```sh
make build                             # engine, server and web assets
make build engine                      # one component only (also: server, ui)
make test engine                       # build and run the engine tests
make build engine BUILD_DIR=build/native  # separate build directory
```

For Linux HIP builds use the separate `tyloi-engine` target and executable.
For CUDA and Metal, keep the `tyloi-engine` worker next to `tyloi-host`.

On Apple silicon the target is `tyloi-host` and the binary lands in
`build/metal/`. CMake verifies the SHA-256 hashes of the MLX 0.32.4 source and its dependencies, then builds the C++ library and Metal kernels. For an offline build, set `-DTYLOINFER_MLX_ROOT=/path/to/mlx` to an existing native SDK.

```shell
cmake -S csrc -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target tyloi-host --parallel

(cd app && pnpm install --frozen-lockfile && pnpm build:studio)
node app/server/main.ts --web app/web/dist --models ./models \
  --runtime build/metal/tyloi-host
```

## Backend requirements

### Metal

- Apple silicon macOS;
- CMake 3.26 or newer and a C++ toolchain;
- Xcode with the Metal toolchain (`xcrun metal` and `xcrun metallib`) for source builds.

### CUDA

- Linux or Windows;
- CMake 3.26 or newer and a C++/CUDA toolchain with `nvcc`;
- CUDA Toolkit 12 or newer, including `nvcc`, cuBLAS, and the CUDA runtime.

The CUDA engine uses the NVIDIA CUDA Toolkit.

### HIP (experimental)

- Linux with a ROCm/HIP toolchain and `hipcc`;
- CMake 3.26 or newer and a C++ toolchain.

This is not a claim of CUDA feature parity; consult the
[known gaps](server.md#amd-gpus-and-rocm-hip) before choosing a
model.

## Build options

| Option | Meaning | Default |
| --- | --- | --- |
| `-DTYLOINFER_BUILD_CUDA_ENGINE=ON/OFF` | Build the CUDA runtime. | `ON` off macOS when `nvcc` is found |
| `-DTYLOINFER_BUILD_METAL_RUNTIME=ON/OFF` | Build the MLX/Metal runtime. | `ON` on Apple |
| `-DTYLOINFER_BUILD_HIP_RUNTIME=ON/OFF` | Build the ROCm/HIP runtime. | `ON` when `hipcc` is found and CUDA was not selected |
| `-DTYLOINFER_MLX_ROOT=PATH` | MLX C++ SDK root with `include/`, `lib/libmlx.dylib`, and `lib/mlx.metallib`. | MLX 0.32.4 built from source |
| `-DTYLOINFER_BUILD_PRECOMPILED_METAL=ON` | Build the bundled Metal libraries for packaging. | `OFF` |
| `-DTYLOINFER_BUILD_TRANSPORT=ON/OFF` | Build the runtime transport component. | `ON` |
| `-DBUILD_TESTING=OFF` | Skip the native test executables. | `ON` |

CUDA architectures follow `CMAKE_CUDA_ARCHITECTURES`, for example
`-DCMAKE_CUDA_ARCHITECTURES=90`.

## Native format profiles

The default build includes shared floating-point/FP8/MX operators and TQ.
Legacy MFQ inference operators are kept under each backend's `ops/mfq/` and
excluded from the ordinary build. Use a separate build directory for a
compatibility runtime:

```shell
cmake -S csrc -B build/native-compat -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTYLOINFER_ENABLE_MFQ_COMPAT=ON
```

Compatibility adds legacy NINT/NVQ/MFE/SQ inference; it does not add offline
quantization or calibration. ROCm's existing model/format coverage is unchanged;
this switch does not add a TQ HIP implementation.

## Output

| Backend | Executable |
| --- | --- |
| Metal | `<build>/metal/tyloi-host` |
| CUDA | `<build>/tyloi-host` |
| HIP | `<build>/tyloi-engine` |
| CUDA on Windows | usually `<build>\tyloi-host.exe`; multi-configuration generators may add `Release\` |

`tyloi-host` runs inference and service mode. Multi-configuration generators may
place the executable in a configuration subdirectory, so pass the path you built
to the Server with `--runtime`.

On Windows, keep `tyloi-host.exe`, `tyloi-engine.exe`, and `tyloi-runtime.dll`
from the same build together. Both executables load their CUDA code from this DLL.

## Testing

### App

Run these commands from the repository root after installing dependencies.
The [base TypeScript configuration](../../app/tsconfig.json) checks the server,
desktop, inference code and plugins, including Client TSX views. The
[web configuration](../../app/tsconfig.web.json) extends coverage to the rest of
the app, tests and build scripts. The Node build emits just the server, desktop
and plugin host entry points and their imports.

```sh
pnpm --dir app typecheck
pnpm --dir app check:types
pnpm --dir app lint
pnpm --dir app test:lint
pnpm --dir app format:check
pnpm --dir app test
```

`typecheck` runs the TypeScript compiler. [ESLint](../../app/eslint.config.mjs)
checks TypeScript, React Hooks, accessibility and imports between app layers.
Run `pnpm --dir app exec eslint path/to/file.ts` to inspect one file.
`check:types` runs just the [type rules](../../app/lint/types.mjs) included
in `lint`. Run `test:lint` to exercise the rules against a small test project.

Preview automatic fixes on a file first. Some fixes can change TypeScript
assignability, for example when converting a type alias to an interface.
Review the diff and run both checks after applying fixes.

```sh
pnpm --dir app lint --fix-dry-run --format json path/to/file.ts
pnpm --dir app lint --fix path/to/file.ts
pnpm --dir app lint
pnpm --dir app typecheck
```

The CLI defers the two project-wide reviews (`local/prefer-inference` and
`local/review-type-shapes`) during `--fix` and `--fix-dry-run`. Neither rule
edits files. Running them after fixes avoids rescanning the project for each
edit. Both `lint` and `check:types` include these reviews in read-only mode.

Inline object types in parameters are errors, including destructured props,
arrays and unions. Object defaults and return types are allowed. Prefer contextual
inference, then reuse an existing type. Name a distinct input contract when needed.
ESLint also rejects trivially inferred annotations, unnecessary generic constraints
and duplicate union or intersection members.

Warnings flag potential issues for review, including single-use parameter types,
duplicate object shapes, redundant utility types and unsafe assertions. The
[inference check](../../app/lint/inference.ts) removes annotations in memory in
one batch and compares inferred types. Edits can affect one another, so review
each suggestion separately. The check never rewrites files.

`format:check` reports differences from the [Prettier configuration](../../app/.prettierrc.json).
Run `pnpm --dir app format` to rewrite all matching files.

The app test command builds the plugin and runs server, Studio, plugin and desktop tests.
For browser smoke tests, install Playwright Chromium and run the following commands.

```sh
pnpm --dir app build:studio
pnpm --dir app test:e2e:studio live-server desktop-window asset-recovery
```

The full browser suite still contains fixtures for the retired `/api/v1` routes.
GPU inference, Token2Wav quality and installer behavior require model weights or release hardware.

### Native code

CTest is enabled by default. Run the configured tests with `make test engine`
or select a single executable with `make test engine R=tyloinfer-file-range-reader-test`.
For a Linux build without GPU backends, use a separate build directory.

```sh
cmake -S csrc -B build/host -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTYLOINFER_BUILD_CUDA_ENGINE=OFF -DTYLOINFER_BUILD_HIP_RUNTIME=OFF
make test engine BUILD_DIR=build/host
```

| Location | Requirements |
| --- | --- |
| `csrc/tests/` | Host tests, plus engine integration cases when CUDA or Metal is enabled |
| `csrc/engine/backends/cuda/tests/` | CUDA build and an NVIDIA GPU for runtime cases |
| `csrc/backends/metal/tests/` | Apple silicon |
| `csrc/backends/hip/tests/` | HIP build |

`ctest --test-dir build -N` lists the tests for the selected build.
CMake generates `compile_commands.json` for Ninja. Native tools use the
[clang-tidy](../../csrc/.clang-tidy) and [clang-format](../../csrc/.clang-format)
configuration in `csrc/`.

```sh
clang-tidy -p build csrc/tests/kv_precision_test.cpp
clang-format --dry-run csrc/tests/kv_precision_test.cpp
```

## Troubleshooting

### No supported accelerator was detected

CMake enables a backend only when its compiler is available. Make `nvcc` visible
through `PATH` or `CUDACXX`, or provide a supported Linux ROCm/HIP toolchain, or
build on Apple silicon.

### CMake completed without producing the executable

Check the configured backend in the CMake output
(`TYLOINFER_BUILD_*`), then the generator-specific path under the build
directory. `cmake --build build --target <name>` builds one target; configure
output lists the backend that was selected.

## Stage the TypeScript Server

Run from the repository root.

```sh
node packaging/staging/server.ts /absolute/staging/tyloinfer-server
```

Staging copies Node from the running official distribution and requires its LICENSE. The destination must be named `tyloinfer-server`. Staging replaces that directory.

## Desktop packaging

TyloInfer Studio and Agent desktop releases support macOS and Windows. Run
`node packaging/build.ts` with `--app studio` (default) or `--app agent`.
Electron packages Studio and Agent. Studio installers and portable
artifacts go to `packaging/dist/` by default. Agent installers go to
`packaging/dist/agent/`.

Build helpers live in `packaging/lib/` and runtime staging scripts live in
`packaging/staging/`. Platform icons, the macOS
signing entitlements and the Windows installer template live in `packaging/macos/`
and `packaging/windows/`. Build intermediates go under `packaging/build/` in
`shared/`, `studio/` and `agent/`.

Run `make package` for Studio or `make package agent` for Agent. Both reuse
the native build by default. To start from scratch, run `make package -- --clean`
or `make package agent -- --clean`. Only one release build can run per checkout
because both products write to `app/dist` and the same native build directory.

Packaging checks the official Node distribution against [app/package.json](../../app/package.json) and verifies
its license before compiling. It runs the product's test suites with
`TYLOINFER_TEST_HOST` pointing to the staged executable. Runtime packages are
selected from compiled imports and installed from the workspace lockfile.

Electron sources live in `app/desktop/`. Packaging uses the JavaScript emitted
to `app/dist/desktop/` by the app workspace's TypeScript build. For Studio
development, start `pnpm --dir app dev:studio` and run `pnpm --dir app electron:studio`.

Both desktop packages include the native host, engine and runtime libraries. Studio bundles the TypeScript Server, Node.js and the web UI.
Agent runs the engine through DSH and the TyloInfer plugin.

### macOS

The macOS release packages the TyloInfer service (`tyloinfer-server`), the
native `tyloi-host` and `tyloi-engine` executables and Studio into an Apple Silicon DMG.
It includes:

- Node and `tyloinfer-server/dist/main.js`, started by Studio for local mode;
- ONNX Runtime and the MiniCPM-o voice graphs for optional voice inference;
- the native `tyloi-host` and `tyloi-engine` executables;
- `libmlx`, `libjaccl`, `mlx.metallib`, and the AVFoundation video bridge;
- TyloInfer and its production Web UI, plus Token2Wav numerical dependencies.

Build from a clean checkout on Apple Silicon:

```shell
node packaging/build.ts --target macos
```

The script builds from the canonical `csrc` source tree, validates the
native runtime, the Electron desktop app, Web UI, architectures, and
code signatures, then copies the DMG to `packaging/dist/`.

### Windows

The Windows release packages the TyloInfer service (`node.exe` and `dist/main.js`),
Studio, and the native CUDA `tyloi-host` and `tyloi-engine` executables
into a single x64 NSIS installer.
The CUDA, cuBLAS, MSVC, and optional OpenMP runtime DLLs are
bundled with the sidecar, so end users do not need Python, the CUDA Toolkit, or a
native build environment.

Build on 64-bit Windows:

```shell
node packaging/build.ts --target windows
```

Prepare Visual Studio Build Tools with the C++ x64 workload, CUDA Toolkit 12.8 or newer,
CMake, Ninja, and Node.js/pnpm. Packaging uses the built-in Windows
PowerShell (`powershell.exe`). Studio portable builds also require NSIS
(`makensis` on PATH).
Run from an **x64 Native Tools Command Prompt** or an x64-configured Developer
PowerShell. The caller owns toolchain setup: the build script does not run
`VsDevCmd.bat`, patch toolchain PATH entries, or guess an installed CUDA version.

Studio and Agent use the same Windows release targets. The default
`80-real;86-real;89;120-real` includes native code for GeForce RTX 50 series
GPUs and retains PTX for forward compatibility. Set `CUDA_PATH` to the intended
Toolkit and ensure `nvcc` on PATH resolves to its `bin/nvcc.exe`.
The VS terminal must provide `cl`, the SDK/linker
environment and `VCToolsRedistDir` with x64 redistributables. Missing prerequisites
fail before building. For example, check the prepared terminal with:

```powershell
Get-Command cl, nvcc, cmake, ninja, node, pnpm.cmd
nvcc --list-gpu-code
$env:CUDA_PATH
$env:VCToolsRedistDir
```

The script keeps temporary files and Electron staging under the build directory.
Compiler and signing options apply to child processes. C and C++ overrides use
`CFLAGS` and `CXXFLAGS`. CUDA overrides, including NVCC host options, use `CUDAFLAGS`.

With an older toolkit, explicitly select a reduced target list. For example,
the following build omits native Blackwell code. Pass `--clean` after switching toolkits.

```powershell
$env:TYLOINFER_RELEASE_CUDA_ARCHITECTURES = '80-real;86-real;89'
$env:TYLOINFER_RELEASE_JOBS = '2'
node packaging/build.ts --target windows --clean
```

The build checks the unpacked Electron application and runs its bundled Node
entry point. For portable Studio it also extracts the launcher to a temporary
directory and repeats the checks before publishing the executable and ZIP.

The installer supports 64-bit Windows with a compatible NVIDIA GPU and driver.
It bundles CUDA runtime DLLs from the build machine, so users do not need the
CUDA Toolkit.

### Agent

Build on the target OS (Windows x64 or Apple Silicon):

```shell
node packaging/build.ts --app agent --target windows
# On macOS, use --target macos.
```

Agent uses the same Core build prerequisites as Studio, including the
CUDA Toolkit on Windows or the Metal toolchain on macOS.
Both products require an official Node.js archive matching `app/package.json`, including its LICENSE.

The Agent staging script (`packaging/staging/agent.ts`) deploys the locked DSH production dependencies and checks
the bundled manifests before Electron assembles the installer.

Agent packages Electron, one Node runtime for DSH, the TyloInfer plugin with
`shared/inference`, the native host, engine and platform
libraries. It does not stage or include `tyloinfer-server` or Studio's Web UI.
The plugin connects to the local host over sockets and closes its workers when DSH stops.

Agent uses the existing Studio model catalog and data directory. A directory
lock prevents concurrent access; close Studio before opening Agent with the
same catalog. CLI users can select a separate `TYLOINFER_DATA_DIR`.

Startup failures report `~/.tyloinfer/dsh/agent-startup.log`. The desktop host requires readiness within 30 seconds. Run the desktop
lifecycle and update tests with `pnpm --dir app test:electron`.

### Runtime behavior

Studio starts bundled Node with `tyloinfer-server/dist/main.js` locally without a model. The model collection and native
file picker can load, unload, or replace GGUF and TQ models (`.mfq` is also
recognized). Architecture and tensor-format coverage still follows the
[runtime support matrix](server.md#model-and-backend-support). Studio records external
paths without copying files; selecting one shard registers the full sibling
shard family.

## Media support

Install FFmpeg and ffprobe for media input. To bundle them for Studio and Agent, point `TYLOINFER_MEDIA_BIN` at a directory with both standalone executables and their `LICENSE.ffmpeg` notice. Otherwise both commands must be on the runtime PATH. The [voice component](../runtime/minicpmo45.md) uses ONNX Runtime through the app workspace.

The package uses the [Apache 2.0 license](../../LICENSE). Third-party
notices are in [NOTICE](../../NOTICE) and [LICENSES](../../LICENSES/).

## Fit row residuals

Build the optional native fitter with `make engine R=tyloi-fit-residual`. To generate a correction file and a runtime manifest for a GGUF tensor, run

```sh
build/tyloi-fit-residual --base base.gguf --tensor blk.0.ffn_up.weight \
  --reference reference.gguf --format TQK6 --output up.bin --manifest residual.json
```

Use `--reference-tensor` when names differ. The fitter also reads little-endian, C-order
float16, float32 and float64 NPY matrices. A runtime manifest requires a named GGUF base.
An optional `--row-formats` JSON array selects TQ2_T, TQK4 through TQK7, TQP5 through TQP7
or `null` per row. Use `--importance weights.npy` for weighting. The fitter keeps a
correction only if it reduces the error.

## Contributing

### Ignore files

The root `.gitignore` records two kinds of paths, and only those two:

1. Files that this repository's own tooling produces — the Node toolchain in `app/`, the CMake
   build in `csrc/`, and the packaging scripts in `packaging/`.
2. Editor and OS noise that nobody working in this repository can avoid.

Everything else is the developer's own environment policy, not the repository's.

#### What stays ignored here

| Block | Entries |
| --- | --- |
| Node | `node_modules/`, `.pnpm-store/` |
| Native build | `CMakeFiles/`, `CMakeCache.txt`, `cmake_install.cmake`, `compile_commands.json`, `*.o`, `*.obj`, `*.a`, `*.lib`, `*.dll`, `*.dylib`, `*.so`, `*.metallib` |
| Optional project-local runtime output | `.tyloinfer/` |
| Editors and OS | `.idea/`, `.vscode/`, `*.swp`, `*.swo`, `*~`, `.DS_Store`, `Thumbs.db`, `desktop.ini` |

#### What is not ignored here

Downloaded content and personal scratch: model files (`*.gguf`,
`*.safetensors`, `*.pt`, `*.pth`), containers this project can also generate
(`*.tq`, `*.mfq`), `*.logits`, `*.jsonl`, `*.sqlite`, `*.sqlite3`, `data/`,
`models/`, `*.log`, `tmp/`, `runs/`, local credentials such as `deploy.env`, and
any personal tooling directory.

Put those in your own global ignore (`git config --global core.excludesfile`), or
delete them yourself.

The reason is asymmetric cost. A large file committed by mistake shows up in
`git status` and is cheap to undo. A fixture that a test or a release needs, and
that `.gitignore` swallowed, is expensive to notice. `data/` and `models/` are
also ordinary source directory names in this repository, so an unanchored ignore
rule would hide real files.

#### Before you add an entry

- Name the tool in this repository that produces it. If nothing here produces
  it, the entry does not belong here.
- Anchor the pattern (`/models/`) when the same name is used for source
  directories. `csrc/backends/cuda/models/` and
  `app/web/features/models/` are source.
- Keep nested `.gitignore` files for paths that only that subtree's tooling
  creates and the root file does not already cover. See `packaging/.gitignore`
  and `app/web/.gitignore`.
- Do not add un-ignore (`!`) rules for source directories. The two that covered
  `app/web/features/models/` were dead and were removed.

#### Checking an ignore change

```sh
git ls-files -i -c --exclude-standard          # must print nothing
git ls-files --others --exclude-standard       # must list only expected files
git check-ignore -v <path>                     # shows which rule matched, if any
```
