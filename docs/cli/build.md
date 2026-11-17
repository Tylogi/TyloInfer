# `tyloinfer build`

`tyloinfer build` compiles the native inference runtime for the current machine. It
detects Metal or CUDA, invokes CMake, and records the resulting executable so
that [`tyloinfer serve`](serve.md) can find it without a binary path.

The `mfq` command must come from an MFQ source checkout containing
`csrc/CMakeLists.txt`. MFQ derives the repository root from the installed
Python package, not from the current working directory. In an editable
development environment, run the CLI through uv from that checkout.

## Quick start

Sync the dependency set for the current host once:

```shell
cd /path/to/MFQ
uv sync --extra metal
```

On a CUDA host, the native build itself needs no Python accelerator package:

```shell
uv sync
```

Build with automatic backend detection:

```shell
uv run tyloinfer build
```

Automatic backend selection uses:

- Metal on Apple silicon macOS;
- CUDA on Linux or Windows when `nvcc` is available.

Backend detection does not check every compiler dependency. Requirements are
listed below. Pass the backend explicitly when debugging a build:

```shell
uv run tyloinfer build --backend metal
uv run tyloinfer build --backend cuda
```

## Native format profiles

The default build includes shared floating-point/FP8/MX operators and TQ.
CUDA legacy MFQ inference operators are conditionally provided by the CUDA
projection/FFN sources and excluded from the ordinary build; the former
`csrc/ops/mfq/` tree is removed by this CUDA move. Other backend paths are
unchanged. Use a separate build directory for a
compatibility runtime:

```shell
uv run tyloinfer build --build-dir build/native-compat -- -DTYLOINFER_ENABLE_MFQ_COMPAT=ON
```

Compatibility adds legacy NINT/NVQ/MFE/SQ inference; it does not add offline
quantization or calibration. CMake and release packaging default to `OFF`;
packaging accepts the same `TYLOINFER_ENABLE_MFQ_COMPAT=ON` environment setting.
ROCm's existing model/format coverage is unchanged; this switch does not add a
TQ HIP implementation.

## CUDA backend layout

Directory responsibilities and remaining work are defined by the
CUDA numerical implementation lives under `csrc/engine/backends/cuda/`;
shared state and weight management live under `csrc/engine/state/` and
`csrc/engine/weights/`. Entry points and tools live under `csrc/apps/`,
`csrc/commands/`, `csrc/eval/` and `csrc/diagnostics/`.

`mfq-weight-source` provides container reads and HF/GGUF/TQ weight preparation
without model interpretation. `mfq-model-source` provides canonical model
names, layout and graph interpretation and links the weight source target.
Their sources live under `engine/weights` and `engine/models`; the former
`csrc/source` directory has been removed.

The existing `mfq-cuda-core`, `mfq-cuda-ops`, `mfq-cuda-execution` and
`mfq-cuda-loading` targets provide device primitives, numerical operations,
execution and loading. `mfq-cuda-models` provides model implementations,
loading assembly/finalization and shared model generation/MTP template instantiations;
`mfq-cuda-runtime` combines them with the remaining assembly code.
`mfq-engine` provides shared generation, request and state code. The shared
session stores retain the `mfq-prefix-blocks` and `mfq-qsa-kv-store` targets,
defined by `engine/state/CMakeLists.txt`.
Compute, loading, evaluation and diagnostics can build without service
communication. The full service and Torch reference runtime require
`TYLOINFER_BUILD_RUNTIME_COMMUNICATION=ON`.

CUDA kernels have one source root: `csrc/engine/backends/cuda/kernels`.
Native CMake and `tyloinfer.kernels.cuda._ext` compile sources from that root.
JIT native headers and `env.cpp` use `engine/backends/cuda/native`.
`packaging/python/build.py` collects kernel resources into the wheel's
`tyloinfer/kernels/cuda` layout; `tq.py` uses checkout sources or installed
wheel resources. Standalone releases install that wheel for PyInstaller.

Directory and interface changes have only been checked statically.
Compilation, runtime behavior and Qwen35 full-chain acceptance remain unverified;
public Engine/Executor assembly is still being refactored.

## Output and build manifest

The default CMake build directory is `<repo>/build/csrc`. Executable
paths:

| Backend | Executable |
| --- | --- |
| Metal | `<repo>/build/csrc/metal/mfq-decode-metal` |
| CUDA | `<repo>/build/csrc/tyloi-engine` |
| CUDA on Windows | Usually `<repo>\build\csrc\tyloi-engine.exe`; multi-configuration generators may add `Release\` |

`tyloi-engine` runs inference and service mode; CUDA checks and benchmarks use
`mfq-diagnostics`, which is built separately:

```shell
uv run tyloinfer build -- -DTYLOINFER_BUILD_DIAGNOSTICS=ON
cmake --build build/csrc --target mfq-diagnostics
build/csrc/mfq-diagnostics --check-deepseek-v41
```

MFQ searches the build tree after compilation, so generators may place the
executable in a configuration subdirectory.

A successful build writes `<repo>/build/tyloi-engine.json`. This location is
fixed relative to the source checkout even when `--build-dir` points elsewhere.
The manifest stores the backend, source directory, build directory, build type,
generator, forwarded CMake arguments, target, and the actual absolute
executable path. It is internal CLI state under the ignored `build/` directory;
users do not add the native executable to `PATH`.

To inspect a generator-dependent path, read the `executable` field for the
selected backend in the manifest:

```shell
uv run -m json.tool build/tyloi-engine.json
```

`tyloinfer serve` reads this manifest automatically. If the executable exists, it is
used directly. If it was deleted, MFQ rebuilds it in the recorded directory with
the recorded configuration.

## Custom build directory

Use `--build-dir` when the build tree belongs on another disk:

```shell
cd /path/to/MFQ
uv run tyloinfer build --build-dir /mnt/fast-build/mfq
```

The manifest records the absolute build directory and executable path. A later
`tyloinfer serve` command finds this custom build without another option:

```shell
uv run tyloinfer serve --model /models/model.gguf
```

Both commands must use the `mfq` installation associated with the same source
checkout. The current working directory may change between them.

## Forward CMake configuration arguments

Arguments after `--` are passed to the CMake configure command. The separator
is required so the arguments are not parsed as `tyloinfer build` options.

```shell
uv run tyloinfer build --backend cuda -- \
  -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DGGML_CCACHE=OFF
```

The build manifest saves these arguments and reuses them when rebuilding a
missing executable.

## Command options

| Option | Meaning | Default |
| --- | --- | --- |
| `--backend {auto,cuda,metal}` | Select or detect the accelerator backend. | `auto` |
| `--build-dir PATH` | Set the CMake build directory. | `<repo>/build/csrc` |
| `--build-type TYPE` | Set `CMAKE_BUILD_TYPE` and the build configuration. | `Release` |
| `-j N`, `--jobs N` | Set parallel build jobs. | Host CPU count |
| `--generator NAME` | Select a CMake generator. | Ninja when available, otherwise CMake default |
| `--dry-run` | Print configure and build commands without executing them. | Off |
| `-- CMAKE_ARG...` | Forward remaining arguments to CMake configuration. | None |

`--dry-run` does not compile an executable or update the manifest.

## Backend requirements

### Metal

- Apple silicon macOS;
- CMake 3.26 or newer;
- a C++ toolchain;
- the `metal` optional dependency, which provides MLX and its native assets.

For a source checkout managed by uv:

```shell
uv sync --extra metal
uv run tyloinfer build
```

### CUDA

- Linux or Windows;
- CMake 3.26 or newer;
- a C++/CUDA toolchain with `nvcc`;
- CUDA Toolkit 12 or newer, including `nvcc`, cuBLAS, and the CUDA runtime.

The default CUDA runtime needs no Python, PyTorch, or LibTorch. Migration A/B
builds may set `-DTYLOINFER_BUILD_TORCH_REFERENCE_RUNTIME=ON`; that reference target
has separate Python and LibTorch requirements.

MFQ checks `CUDACXX`, `PATH`, `CUDA_HOME`, and `CUDA_PATH` when locating
`nvcc`.

## Troubleshooting

### No supported accelerator was detected

Confirm the host is Apple silicon, or make `nvcc` visible through one of the
CUDA locations above. `--backend` validates the requested backend; it does not
bypass platform and toolchain checks.

### CMake completed without producing the executable

Check the printed configure and build commands. MFQ searches custom generator
layouts by executable name; if the search still fails, the target was not
produced.

### Inspect the exact commands

```shell
uv run tyloinfer build --dry-run --backend cuda -- \
  -DCMAKE_CUDA_ARCHITECTURES=90
```

Next: [`tyloinfer serve`](serve.md).
