# Self-contained releases

TyloInfer Studio and Agent desktop releases support macOS and Windows. One script,
`packaging/build.py --app studio|agent --target macos|windows`, builds either app
on the target OS. Studio artifacts go to `packaging/dist/`; Agent artifacts go to
`packaging/dist/agent/`. Omitting `--app` selects Studio. On macOS and Windows,
`--target` defaults to the current host.

From the repository root:

```shell
make package studio                 # Studio (also the default for make package)
make package agent                  # Agent
make package agent -- --clean       # Agent, clean rebuild; -- stops Make parsing its own options
```

Without Make, use `pnpm --dir app package:studio` or
`pnpm --dir app package:agent`. Both forward extra arguments to the same packaging
script; the existing explicit `--target macos|windows` commands still work.

Run `pnpm run package:studio --target <platform>` from
`app/` to invoke the full release build. It combines the Python server
from `app/server/`, the Web UI from `app/web/`, and the Electron desktop
app from `app/electron/`. For desktop development, start
`pnpm --dir app dev:studio` on `127.0.0.1:5173`, then run
`pnpm --dir app electron:studio` in a second terminal.

The packages include the server, Python environment, native runtime, and
required runtime libraries. `python -m serve` or TyloInfer manages the native
sidecars.

## macOS

The macOS release packages the TyloInfer service (`tyloinfer-server`), the
private native `mfq-decode-metal` sidecar and Studio into an Apple Silicon DMG.
It includes:

- the frozen service process, started by Studio for local mode;
- the private native `mfq-decode-metal` sidecar;
- `libmlx`, `libjaccl`, `mlx.metallib`, and the AVFoundation video bridge;
- TyloInfer and its production Web UI, without PyTorch.

Build from a clean checkout on Apple Silicon:

```shell
cd app
pnpm run package:studio --target macos
```

The script builds the native runtime from `csrc`, checks its architecture
and code signatures, then runs the Metal self-test and the frozen server's
version command from the mounted DMG. It copies the verified DMG to
`packaging/dist/TyloInfer_<version>_arm64.dmg`.

## Windows

The Windows release packages the TyloInfer service (`tyloinfer-server.exe`),
Studio, and the native CUDA `mfq-runtime` sidecar
into a single x64 NSIS installer. The package
excludes PyTorch and the training, calibration, quantization, and MiniCPM-o
dependency groups. The CUDA, cuBLAS, MSVC, and optional OpenMP runtime DLLs are
bundled with the sidecar, so end users do not need Python, the CUDA Toolkit, or a
native build environment.

Build on 64-bit Windows:

```shell
cd app
pnpm run package:studio --target windows
```

Build both apps in an x64 Visual Studio developer terminal with the C++ x64
workload, a CUDA Toolkit, `uv`, CMake, Ninja, and Node.js with pnpm. Put `nvcc`
from `CUDA_PATH` on `PATH` and set `VCToolsRedistDir` to the toolchain's x64
redistributables directory parent. Studio also needs NSIS on `PATH`. The release script
declares its supported CUDA architectures. Override release inputs when
needed, and pass `--clean` to rebuild the native sidecar from scratch.

```shell
TYLOINFER_RELEASE_CUDA_ARCHITECTURES=89 TYLOINFER_RELEASE_JOBS=2 \
  pnpm run package:studio --target windows --clean
```

The installer supports 64-bit Windows with a compatible NVIDIA GPU and driver.
It bundles CUDA runtime DLLs from the build machine, so users do not need the
CUDA Toolkit.

The installer is `TyloInfer_<version>_x64-setup.exe`. The build also writes
`TyloInfer_<version>_x64-portable.zip` with `TyloInfer.exe` inside.
The portable launcher extracts Studio to a local cache and reuses that
copy on the next launch. The standalone executable and portable ZIP each
have a SHA-256 checksum file.

## Agent desktop

TyloInfer Agent is a separate Electron app (`com.tylogi.tyloinfer.agent`). Its
installer includes the native Node binary, the official DSH runtime declared in
`app/package.json`, and the normal `@tyloinfer/dsh-plugin` workspace bundle.
All dependencies share `app/pnpm-lock.yaml`. Staging uses `pnpm deploy --prod`
with a hoisted layout to copy the DSH and plugin dependencies. The package
includes the same inference server and native runtime as Studio. Agent starts
its bundled Core when its profile points to a loopback Core URL and no Core is
running there. The default URL is `http://127.0.0.1:8090/v1`. It reuses a running
Core at that URL and connects directly to a remote URL when configured.

Use the official Node.js 24 archive (24.9 or newer, with `LICENSE`) on the build
machine for the target OS and architecture. Agent uses the same Core build
toolchain as Studio. On macOS, this includes the Xcode Metal Toolchain. Run from
the repository root.

```shell
# On Apple Silicon macOS
pnpm --dir app package:agent --target macos
# On Windows x64
pnpm --dir app package:agent --target windows
```

The script installs the locked app dependencies, stages the Agent runtime,
and copies the DMG or NSIS installer to `packaging/dist/agent/`.
Pass `--clean` to remove Agent's build files under `packaging/build-agent/`
and its staged runtime before rebuilding. Studio clean builds keep published artifacts,
including Agent installers. Set `TYLOINFER_RELEASE_OUTPUT_DIR` to override the exact
artifact directory for either app.

For public macOS builds, install the Developer ID Application certificate in an
unlocked keychain. Set `APPLE_SIGNING_IDENTITY` and the Apple notarization
credentials for electron-builder. The staging hook signs the bundled Node
and native modules before electron-builder signs and notarizes the app.
Publish Agent on separate release tags (for example `agent-v0.1.0`) so that
already-installed Studio versions cannot mistake its installers for their own.

The first launch needs no npm or pnpm. The app uses DSH's official `profile-boot`
entry on a dynamic loopback port, opens its authenticated Web UI, and stores the profile under `dsh/` in the
Agent's own app-data directory. It does not read or migrate a Studio, DS Bot, or
standalone DSH profile. On exit it shuts down the Host it started. Updating the
app does not replace the profile. It also stops any Core it started. Host startup
diagnostics are saved in `dsh/agent-startup.log`. Installing additional third-party plugins
through DSH still requires the package-manager setup expected by DSH.

## Runtime behavior

Studio starts the bundled `tyloinfer-server` binary locally without a model. The catalog and native
file picker can load, unload, or replace GGUF and TQ models (`.mfq` is also
recognized). Architecture and tensor-format coverage still follows the
[runtime support matrix](runtime/support.md). Studio records external
paths without copying files; selecting one shard registers the full sibling
shard family.

If you saved an API key in the previous Studio desktop app, enter it again in
Studio's API authentication settings after upgrading to Electron.
