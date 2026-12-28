# Agent installation and maintenance

The [desktop Agent package](build.md#agent) ships the DSH Host, the TyloInfer plugin, the native Host, and the Engine. The plugin manages models and calls the engine directly and does not start the TyloInfer Server.

[Build the plugin](#build-the-plugin) · [Start the Host](#usage) · [DS Bot](#use-in-ds-bot) · [Models and output budget](#model-registration-and-output-budget) · [Upgrade and rollback](#upgrade-and-rollback)

## Startup

From the repository root, run `make serve agent`. It builds the native Host and plugin if missing and initializes the `tyloinfer` Web profile under `$DSH_HOME/profiles` (default `~/.tyloinfer/dsh/profiles`). It links the local plugin once so subsequent launches pick up rebuilt files. An earlier `file:` installation from this checkout is converted to a link on the next launch, preserving profile settings. If the browser does not open, use the private login link printed for `127.0.0.1:8092`.

Stop Agent before running `make serve studio` (or `make serve`) with the same data directory. Studio requires `make build` first.

The remaining steps are for manual installation and maintenance with the official `dsh` CLI.

With the CLI, specify the native Host through `TYLOINFER_RUNTIME`. The plugin connects to the Host over a local socket. `dsh --port` only sets the DSH web port. [Agent architecture](../architecture/app/plugins/README.md#host)

## Build the plugin

Install dependencies and build the DSH plugin from the repository root.

```sh
pnpm --dir app install --frozen-lockfile
pnpm --dir app build:plugins
```

DSH artifacts are in `app/plugins/dist/dsh/`. DS Bot uses `pnpm --dir app build:dsbot`, with artifacts in `app/plugins/dist/dsbot/`. Both builds produce a manifest containing the Host and Client entry points.

Run `pnpm --dir app test:plugins` to build and test the DSH plugin. Studio, plugin tests, and the plugin manifest use the React version from the app manifest. The official DSH `0.2.3-alpha.3` frontend provides React `19.3.1`. [App manifest](../../app/package.json) · [Agent architecture](../architecture/app/plugins/README.md)

## Installation layout and versions

The plugin package is named `@tyloinfer/dsh-plugin`. `lib/host/index.js` and `lib/client.js` are the Host and Client entry points. Use `DSH_HOME` to designate the private profile, cache, and temporary directories.

Three checks must pass before startup. The official CLI does not perform these checks; it starts as usual and produces hard-to-locate failures (a blank web page or an unloaded bundle):

1. The three packages `@deepseek-ai/dsh`, `@deepseek-ai/dsh-base`, and `@deepseek-ai/dsh-web-app` have exactly matching versions: `(cd app && pnpm list --depth=0)`.
2. `engines.dsh` in `app/plugins/dist/dsh/package.json` equals the CLI version: `./app/node_modules/.bin/dsh --version`. The current plugin only declares the verified DSH `0.2.3-alpha.3`; simulating future-version metadata only validates the declaration mechanism and is not compatibility evidence for a real new release.
3. `app/plugins/dist/dsh/lib/client.js` is built. When it is missing, do not borrow artifacts from another installation.

Upstream versions are pinned by `app/package.json` to the official `0.2.3-alpha.3` release package. The official source is not distributed with this repository and there are no local Core patches; the runtime package still comes from the official release artifacts, and byte-for-byte reproduction from source is not verified.

## Usage

After building the plugin, run the following commands from the repository root. Set private directories as your deployment requires.

```sh
export DSH_HOME="$HOME/.tyloinfer/dsh"
export TYLOINFER_RUNTIME=/absolute/path/to/tyloi-host
if [ ! -d "$DSH_HOME/profiles/tyloinfer" ]; then
  ./app/node_modules/.bin/dsh --profile tyloinfer --from-default-profile web --dump-config
fi
./app/node_modules/.bin/dsh plugin --profile tyloinfer add "file:$PWD/app/plugins/dist/dsh" '--allow-build=!onnxruntime-node'
./app/node_modules/.bin/dsh --profile tyloinfer --host 127.0.0.1 --port 8092
```

Only use `--from-default-profile web` for a new profile because it replaces any existing profile of the same name. The `plugin` command uses pnpm to install the local build as a `file:` dependency and skips the `onnxruntime-node` install script to match the app workspace. It may need network access. Repeat this command after rebuilding the plugin to update the installed copy.

When an independent official installation already exists, replace `./app/node_modules/.bin/dsh` with that installation's CLI path; `DSH_HOME` still decides where the profile lands. Do not reuse your existing DS Bot profile directory.

The bundle registers `tyloinfer-engine` in DSH. After a model is loaded it becomes available in the conversation model selector. It does not need the `llm-pi-ai` `baseURL` configuration. On Windows the engine is `mfq-runtime.exe`; on macOS it is `mfq-decode-metal`. The model adapter and platform dynamic libraries are produced by the [desktop build](build.md#agent); the desktop Agent sets these paths automatically.

The CLI plugin, desktop Agent, Studio and standalone server share `~/.tyloinfer/` by default. Close the other backend before switching. Set `TYLOINFER_DATA_DIR` to give the CLI plugin a separate data directory. New desktop Agent profiles use `~/.tyloinfer/dsh/` by default. Upgrades keep the existing DSH profile when the new profile directory is absent.

Private profiles, caches, and temporary files all live under `DSH_HOME`. The authentication entry for the first Web connection is provided by the official Web output and must not be spread as a public link, in logs, or in release resources.

The Host plugin's `connectionFile` is optional. Only when `tyloinfer-host`'s `connectionFile` is explicitly given in the profile or an overlay does the Host write the private authentication entry to that path; otherwise no connection file is written. See [upgrade notes](#upgrade-and-rollback) for checking compatibility and preserving private state.

## Use in DS Bot

Using the same Client build dependencies, generate the DS Bot installer from the repository root, then install the artifact into an existing DS Bot profile. Replace `my-dsbot` with that profile's name.

```sh
pnpm --dir app build:dsbot
dsh plugin --profile my-dsbot add "file:$PWD/app/plugins/dist/dsbot"
```

The DS Bot sidebar shows an "Inference engine" entry. Before starting DS Bot, set the engine, model adapter, and data directory the same way. The plugin registers `tyloinfer-engine` and keeps DS Bot's original default model selection.

## Model registration and output budget

Agent and DS Bot read the model list through the shared model code. Register and load a model on the inference engine page first, then select it from the conversation model selector. Set the context size when loading the model.

In Agent, **Settings → Models → TyloInfer** stays visible even when no model is loaded. Select a loaded model to save defaults for Thinking, maximum output tokens, temperature, Top P, Top K, penalties and seed. Clear a field to restore the model default. The conversation model selector offers only the Thinking switch and effort levels the model advertises. An explicit conversation choice takes priority over the saved default.

For models with a Thinking switch, **off** disables thinking and **default** enables it at the model's own effort. The initial selection follows the engine's thinking setting. Named levels such as **high** and **max** enable thinking with that explicit effort.

`tyloinfer-engine` uses the model's own loading configuration. Existing profiles need to select `tyloinfer-engine` in the model selector; the plugin does not read or migrate old Server provider configuration.

## Upgrade and rollback

The TyloInfer inference core, the complete official DSH runtime package, and the external product plugin are three independent update units. All upgrade actions are performed by the official `dsh` CLI and npm/pnpm: a plugin upgrade does not move model files or session data. Standalone Studio keeps using its own build and settings and is not required to build the Agent Client because of a DSH upgrade.

### Read-only pre-check before updating

Run from the project root; the paths below are the installation and private-state locations chosen by the user. The pre-check uses read-only entry points only:

```sh
DSH_HOME=<private-state>/home ./app/node_modules/.bin/dsh --version
DSH_HOME=<private-state>/home ./app/node_modules/.bin/dsh --profile tyloinfer --dump-config
(cd app && pnpm list --depth=0)
```

Use these outputs to check the CLI, base, and Web versions, then confirm `engines.dsh` and the artifact entry points with the checks above. The official CLI still starts installations with mismatched versions or a missing Client artifact. Stop the upgrade when a check fails. Rebuild when the client artifact is missing. [Version and artifact checks](#installation-layout-and-versions)

### State and rollback

- Stop the corresponding Host before replacing the runtime package; do not pass off a copy of a live service's plain directory as a consistent recovery snapshot. The current tooling has no automatic stop, snapshot, or restore entry point.
- Private state is independent of the installation directory (`DSH_HOME`). When backing up, keep the complete native sessions, settings, credentials, media, and workspace state; keeping only the browser connection file cannot restore sessions or authorization.
- Before upgrading, copy the private state and rehearse the new runtime package and new plugin installation on the copy. When checks disagree, return to the original runtime package and plugin installation; a failed check does not require rebuilding the profile or clearing user settings.
- When a profile is already bound to one plugin installation and you want to switch to another, do not delete the old link to force it through: rehearse in a private copy first. Atomic re-binding/rollback across plugin installations is not implemented yet.
- After a genuinely new release has run, whether old versions can read back the data and whether backups must be restored is decided by that release's data-compatibility evidence. Before upgrading, check in an isolated state copy whether sessions, settings, and credentials can be recovered.
