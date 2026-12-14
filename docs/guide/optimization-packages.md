# Optimization packages

A package adds optional kernels for one model family. Core works without packages.
The Qwen4 CUDA package is available as an independent DLL on Windows or SO on Linux.

## Install

As an administrator in Studio or the DSH inference panel, open **Downloads → Optimization packages**
to download or update a package. Use **Service → Optimizations** to enable or disable
installed packages. Changes apply when the model is loaded again. Unload local models before installing or updating packages.
The catalog only lists packages published for the current platform and CUDA runtime.

For manual installation:

Extract the package ZIP beside the `tyloi-engine` executable used by the service or CLI.

```text
tyloi-engine.exe
plugins/
  cuda/
    qwen4/
      tyloinfer-opt-qwen4.dll
      plugin.json
      LICENSE
      LICENSES/
```

Linux uses `tyloi-engine` and `tyloinfer-opt-qwen4.so`.
For a separate installation directory, set `TYLOINFER_PLUGIN_DIR` to the directory containing `cuda/`.
Load Qwen4 to activate it. The Core log reports `model_optimization=qwen4`; other models retain their implementations.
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

From an existing CUDA build configuration:

```sh
cmake -S csrc -B build -DTYLOINFER_MODEL_OPTIMIZATIONS=qwen4
cmake --build build --target tyloinfer-opt-qwen4 --config Release
cmake --install build --component qwen4-plugin --config Release --prefix staging
```

The plugin target does not build or link Core. It inherits the CUDA targets of its build tree.
To match a [Windows desktop release](build.md), use `packaging/build/shared/runtime` as the build
directory in all three commands above, using the same CUDA Toolkit. The default Windows release
includes native Blackwell code. A standalone `native` build targets the detected GPU.
Set `TYLOINFER_PLUGIN_CUDA_ARCHITECTURES` only to override the plugin targets independently.

Create the ZIP with:

```sh
node scripts/package_optimization.mjs --library staging/plugins/cuda/qwen4/tyloinfer-opt-qwen4.dll --manifest staging/plugins/cuda/qwen4/plugin.json --output qwen4-plugin.zip
```

Use the SO filename on Linux. The ZIP includes the library, compatibility manifest and required licenses.
The same prebuilt Core can load this ZIP's library without relinking. Package updates must preserve ABI and
interface contracts; incompatible changes require a new interface version and a matching Core adapter.

To prepare the downloadable catalog, add `--release-url` with the official release's
download URL. Upload the generated `assets/` contents to that release. The installer
reads [optimization-packages.json](https://github.com/Tylogi/TyloInfer/releases/latest/download/optimization-packages.json)
from the latest release. Include this catalog in each new latest release so package
discovery remains available.
