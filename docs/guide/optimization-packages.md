# Optimization packages

Core includes the default kernels. CUDA packages add optional kernels for compatible model operators or draft heads.

| Package | Activated when | Core log |
| --- | --- | --- |
| `qwen4` | Loading a compatible TQ or GGUF Qwen4 or Flash-Next model | `model_optimization=qwen4` |
| `dflash2` | Loading a supported DFlash2 draft head | `draft_optimization=dflash2` |

Flash-Next uses the Qwen4 package for compatible routing and expert operations. Other operators
continue to use the built-in implementation. The log identifies the selected adapter for the model.
Individual operators can still fall back to built-in kernels.

The packages work independently and can run together. The DFlash2 package accelerates draft selection. For adaptive greedy decoding it uses
draft confidence, the fraction of short prefixes accepted so far in this request, and measured verification
times to choose between a shorter block and a full one.
Concurrent requests share the initial verification budget. Fixed draft depths stay fixed.
The package contains no model weights. Load the draft checkpoint as usual with `--dflash2-draft`.

The engine can reuse tokens from the current request as drafts for native MTP and DFlash2
with or without either package. During greedy decoding without penalties or constraints,
a six-token match can supply a continuation up to the draft limit. The target verifies
every proposed token.

## Install

As an administrator in Studio or the DSH inference panel, open **Downloads → Optimization packages**
to download or update a package. Use **Service → Optimizations** to enable or disable
installed packages. Changes apply when the model is loaded again. Unload local models before installing or updating packages.
The catalog only lists packages published for the current platform and CUDA runtime.

For manual installation:

Extract the package ZIP beside the `tyloi-host` executable used by the service or CLI.

```text
tyloi-host.exe
plugins/
  cuda/
    dflash2/
      tyloinfer-opt-dflash2.dll
      plugin.json
      LICENSE
      LICENSES/
    qwen4/
      tyloinfer-opt-qwen4.dll
      plugin.json
      LICENSE
      LICENSES/
```

Linux uses the corresponding `.so` libraries.
For a separate installation directory, set `TYLOINFER_PLUGIN_DIR` to the directory containing `cuda/`.
Reload the model and check the Core log for the selected packages.
Users need the existing Core runtime and GPU driver, without a compiler or CUDA toolkit.

Set `TYLOINFER_MODEL_OPTIMIZATIONS=off` to disable packages for newly loaded models.
Already loaded models keep their selection. Stop workers using a package before manually replacing or removing it.
A first installation is detected when loading the model again, without restarting Core.

## Compatibility

The loader checks package identity, C ABI, CUDA runtime major version and the model interface.
It probes GPU code support before selecting the package. Missing or incompatible packages use the generic implementation.
A failure after kernel submission is reported as an inference error, without retrying possibly partial work.

`plugin.json` identifies the platform, architecture, interfaces, compiled GPU targets and binary SHA-256.
Install packages from a trusted source. A native library executes code in the Core process.
The installer verifies each downloaded file against its SHA-256 before replacing an installation.
Runtime compatibility checks use the exported interface.

## Build a package

From an existing CUDA build configuration, select either package or both.

```sh
cmake -S csrc -B build "-DTYLOINFER_MODEL_OPTIMIZATIONS=qwen4;dflash2"
cmake --build build --target tyloinfer-opt-qwen4 tyloinfer-opt-dflash2 --config Release
cmake --install build --component qwen4-plugin --config Release --prefix staging
cmake --install build --component dflash2-plugin --config Release --prefix staging
```

The plugin target does not build or link Core. It inherits the CUDA targets of its build tree.
To match a [Windows desktop release](build.md), use `packaging/build/shared/runtime` as the build
directory in all three commands above, using the same CUDA Toolkit. The default Windows release
includes native Blackwell code. A standalone `native` build targets the detected GPU.
Set `TYLOINFER_PLUGIN_CUDA_ARCHITECTURES` only to override the plugin targets independently.

Create the ZIP with:

```sh
node scripts/package_optimization.mjs --library staging/plugins/cuda/qwen4/tyloinfer-opt-qwen4.dll --manifest staging/plugins/cuda/qwen4/plugin.json --output qwen4-plugin.zip
node scripts/package_optimization.mjs --library staging/plugins/cuda/dflash2/tyloinfer-opt-dflash2.dll --manifest staging/plugins/cuda/dflash2/plugin.json --output dflash2-plugin.zip
```

Use the SO filename on Linux. The ZIP includes the library, compatibility manifest and required licenses.
The same prebuilt Core can load this ZIP's library without relinking. Package updates must preserve ABI and
interface contracts; incompatible changes require a new interface version and a matching Core adapter.

To prepare the downloadable catalog, add `--release-url` with the official release's
download URL. Upload the generated `assets/` contents to that release. The installer
reads [optimization-packages.json](https://github.com/Tylogi/TyloInfer/releases/latest/download/optimization-packages.json)
from the latest release. Include this catalog in each new latest release so package
discovery remains available.
