"""Start the TyloInfer inference server process."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from _version import __version__
from server.runtime.native_build import (
    BuildError,
    detect_backend,
    load_managed_build,
)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _prefill_chunk_size(value: str) -> int | str:
    if value == "auto":
        return value
    parsed = _positive_int(value)
    if parsed > 8192:
        raise argparse.ArgumentTypeError("prefill chunk size must be at most 8192")
    return parsed


def _port(value: str) -> int:
    parsed = _positive_int(value)
    if parsed > 65535:
        raise argparse.ArgumentTypeError("port must be at most 65535")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("probability must be in [0, 1]")
    return parsed


def _mtp_runtime_environment(args: argparse.Namespace, backend: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for attribute, variable in (
        ("mtp_spec_min_p", "TYLOINFER_MTP_SPEC_MIN_P"),
        ("mtp_draft_conf", "TYLOINFER_DFLASH2_DRAFT_CONF"),
        ("mtp_cost_aware", "TYLOINFER_MTP_SPEC_COST"),
    ):
        value = getattr(args, attribute, None)
        if value is not None:
            if backend != "cuda":
                raise ValueError("explicit MTP probability and cost policies require the CUDA runtime")
            result[variable] = str(int(value)) if isinstance(value, bool) else str(value)
    native = getattr(args, "mtp_native_draft", None)
    if native is not None:
        if backend != "cuda":
            raise ValueError("--mtp-native-draft requires the CUDA runtime")
        native = native.expanduser().resolve()
        if not native.is_file():
            raise FileNotFoundError(native)
        result["TYLOINFER_MTP_NATIVE_GGUF"] = str(native)
    return result


def _byte_size(value: str) -> int:
    text = value.strip().lower()
    multipliers = {
        "": 1,
        "k": 1 << 10,
        "kb": 1 << 10,
        "m": 1 << 20,
        "mb": 1 << 20,
        "g": 1 << 30,
        "gb": 1 << 30,
        "t": 1 << 40,
        "tb": 1 << 40,
    }
    suffix = ""
    while text and text[-1].isalpha():
        suffix = text[-1] + suffix
        text = text[:-1]
    try:
        number = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("invalid byte size") from error
    if suffix not in multipliers or not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("invalid byte size")
    return int(number * multipliers[suffix])


def _validate_web_root(path: Path, *, source: str) -> Path:
    root = path.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{source} Web UI directory does not exist: {root}")
    index = root / "index.html"
    if not index.is_file():
        raise FileNotFoundError(f"{source} Web UI entry point does not exist: {index}")
    return root


# app/package.json identifies a source checkout with the sibling Web UI.
APP_DIR = Path(__file__).resolve().parents[1]
WEB_DIR = APP_DIR / "web"


def _prepare_web_root(configured: Path | None, *, disabled: bool) -> Path | None:
    if disabled:
        return None
    if configured is not None:
        return _validate_web_root(configured, source="--web-root")
    environment_root = os.environ.get("TYLOINFER_SERVER_WEB_ROOT")
    if environment_root:
        return _validate_web_root(
            Path(environment_root),
            source="TYLOINFER_SERVER_WEB_ROOT",
        )
    if getattr(sys, "frozen", False):
        bundled_root = Path(sys.executable).resolve().parent.parent / "web-ui"
        if bundled_root.is_dir():
            return _validate_web_root(bundled_root, source="bundled")
    web_dir = WEB_DIR
    package = APP_DIR / "package.json"
    output = web_dir / "dist"
    index = output / "index.html"
    if not package.is_file():
        if index.is_file():
            return output
        raise FileNotFoundError(
            "Web UI assets were not found. Pass --web-root with a prebuilt frontend "
            "or explicitly use --no-web-ui for an API-only server."
        )

    # The app/ manifests decide which dependencies the frontend builds with, so a
    # lockfile-only bump must rebuild the served dist too.
    inputs = [
        package,
        APP_DIR / "pnpm-lock.yaml",
        *(path for path in web_dir.iterdir() if path.is_file()),
        APP_DIR / "vite.config.ts",
        APP_DIR / "tsconfig.json",
        APP_DIR / "pnpm-workspace.yaml",
        *(path for name in ("app", "features", "public", "shared", "stores")
          for path in (web_dir / name).rglob("*") if path.is_file()),
        *(path for path in (APP_DIR / "shared").rglob("*") if path.is_file()),
    ]
    newest_input = max(
        (path.stat().st_mtime_ns for path in inputs if path.is_file()),
        default=0,
    )
    if index.is_file() and index.stat().st_mtime_ns >= newest_input:
        return output

    # The app/ workspace is pnpm-managed (app/pnpm-lock.yaml); npm cannot install from it.
    pnpm = shutil.which("pnpm")
    if pnpm is None:
        raise RuntimeError(
            "Web UI needs to be built but pnpm is unavailable. Install Node.js/pnpm, "
            "pass --web-root with a prebuilt frontend, or explicitly use --no-web-ui "
            "for an API-only server."
        )
    print("Building TyloInfer Web UI...", flush=True)
    try:
        subprocess.run([pnpm, "install", "--frozen-lockfile"], cwd=APP_DIR, check=True)
        subprocess.run([pnpm, "run", "build:studio"], cwd=APP_DIR, check=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"TyloInfer Web UI build failed with exit code {error.returncode}") from error
    if not index.is_file():
        raise RuntimeError(f"Web UI build completed without producing {index}")
    return output


def _resolve_runtime_executable(
    backend: str,
    configured: Path | None = None,
) -> Path:
    if configured is not None:
        executable = configured.expanduser().resolve()
        if not executable.is_file():
            raise FileNotFoundError(
                f"--running-executable does not exist or is not a file: {executable}"
            )
        print(f"Using configured native runtime: {executable}", flush=True)
        return executable
    managed = load_managed_build(backend)
    if managed is not None:
        print(f"Using managed native runtime: {managed.executable}", flush=True)
        return managed.executable
    raise BuildError(
        f"no native {backend} runtime was found; build it with CMake or pass --running-executable"
    )


def _select_backend(requested: str, running_executable: Path | None) -> str:
    if running_executable is None:
        return detect_backend(requested)
    system = platform.system()
    machine = platform.machine().lower()
    if requested == "auto":
        if system == "Darwin" and machine in {"arm64", "aarch64"}:
            return "metal"
        if system == "Linux":
            from server.runtime.native_build import _cuda_compiler, _hip_compiler

            if _cuda_compiler() is not None:
                return "cuda"
            if _hip_compiler() is not None:
                return "hip"
            return "cuda"
        if system == "Windows":
            return "cuda"
        raise BuildError(f"no prebuilt TyloInfer runtime backend is supported on {system} {machine}")
    if requested == "metal":
        if system != "Darwin" or machine not in {"arm64", "aarch64"}:
            raise BuildError("the Metal runtime requires Apple silicon and macOS")
        return "metal"
    if requested == "cuda":
        if system not in {"Linux", "Windows"}:
            raise BuildError("the CUDA runtime is supported on Linux and Windows")
        return "cuda"
    if requested == "hip":
        if system != "Linux":
            raise BuildError("the HIP runtime is supported on Linux")
        return "hip"
    raise BuildError(f"unsupported inference backend: {requested}")


def _server_storage_paths(
    data_dir: Path,
    database: Path | None,
) -> tuple[Path, Path]:
    resolved_data_dir = data_dir.expanduser().resolve()
    if database is not None:
        database_path = database.expanduser().resolve()
        return database_path, database_path.with_name(f"{database_path.name}.media")

    database_path = resolved_data_dir / "server.sqlite3"
    legacy_database_path = resolved_data_dir / "tyloinfer-server.sqlite3"
    if not database_path.exists() and legacy_database_path.exists():
        return (
            legacy_database_path,
            legacy_database_path.with_name(f"{legacy_database_path.name}.media"),
        )
    return database_path, resolved_data_dir / "media"


def _run(args: argparse.Namespace) -> int:
    from server.api.network import network_auth_error
    from server.instance import ServerAlreadyRunningError, ServerInstanceLock

    if error := network_auth_error(args.host, os.environ.get(args.api_key_env, "")):
        raise ValueError(error)
    instance_id = getattr(args, "studio_instance_id", None)
    studio_owned = bool(getattr(args, "exit_on_stdin_close", False))
    if instance_id and not studio_owned:
        raise ValueError("--studio-instance-id requires --exit-on-stdin-close")
    try:
        with ServerInstanceLock(args.data_dir, instance_id=instance_id, studio_owned=studio_owned) as instance:
            return _run_locked(args, instance.identity)
    except ServerAlreadyRunningError as error:
        print(f"TyloInfer Server not started: {error}", file=sys.stderr)
        return 1


def _run_locked(args: argparse.Namespace, identity: dict[str, str | int]) -> int:
    from server.api.network import install_system_proxy_environment, network_auth_error

    client_api_key = os.environ.get(args.api_key_env, "")
    install_system_proxy_environment()
    import uvicorn

    from server.api import create_app
    from server.api.auth import ApiKeyManager
    from server.api.listener import RuntimeServer, saved_service_port
    from server.protocol.models import ModelLoadRequest
    from server.runtime.cluster import ClusterBackend
    from server.runtime.runtime_pool import RuntimePool
    from server.services.components import VoiceOutputComponent
    from server.services.download_policy import apply_download_policy
    from server.services.jobs import JobManager
    from server.services.service import ServerService
    from server.services.tool_jobs import ToolJobHandlers, ToolJobPaths
    from server.state.catalog import ModelCatalog
    from server.state.storage import SessionStore
    from server.vision import clear_image_decode_cache

    data_dir = args.data_dir.expanduser().resolve()
    work_dir = args.work_dir.expanduser().resolve()
    model = args.model.expanduser().resolve() if args.model is not None else None
    if model is not None and not (model.is_file() or model.is_dir()):
        raise FileNotFoundError(model)
    web_root = _prepare_web_root(args.web_root, disabled=args.no_web_ui)
    selected_backend = _select_backend(args.backend, args.running_executable)
    executable = _resolve_runtime_executable(selected_backend, args.running_executable)
    runtime_environment = _mtp_runtime_environment(args, selected_backend)
    if args.dflash2_draft is not None:
        if selected_backend not in {"cuda", "metal"}:
            raise ValueError("--dflash2-draft requires the CUDA or Metal runtime")
        draft = args.dflash2_draft.expanduser().resolve()
        if not draft.is_dir():
            raise FileNotFoundError(draft)
        runtime_environment["TYLOINFER_DFLASH2_DRAFT"] = str(draft)
    if args.dfly2_draft is not None:
        if selected_backend != "metal":
            raise ValueError("--dfly2-draft requires the Metal runtime")
        draft = args.dfly2_draft.expanduser().resolve()
        if not draft.is_file():
            raise FileNotFoundError(draft)
        runtime_environment["TYLOINFER_DFLY2_DRAFT"] = str(draft)
    if args.no_prefix_cache:
        runtime_environment["TYLOINFER_RUNTIME_DISABLE_PREFIX_CACHE"] = "1"
    if args.prefix_cache_dir is not None:
        runtime_environment["TYLOINFER_RUNTIME_PREFIX_CACHE_DIR"] = str(
            args.prefix_cache_dir.expanduser().resolve()
        )
    if args.prefix_cache_disk_size is not None:
        runtime_environment["TYLOINFER_RUNTIME_PREFIX_CACHE_DISK_BYTES"] = str(
            args.prefix_cache_disk_size
        )
    if args.prefix_cache_hot_size is not None:
        runtime_environment["TYLOINFER_RUNTIME_PREFIX_CACHE_HOT_BYTES"] = str(
            args.prefix_cache_hot_size
        )
    if args.prefix_cache_block_tokens is not None:
        runtime_environment["TYLOINFER_RUNTIME_PREFIX_CACHE_BLOCK_TOKENS"] = str(
            args.prefix_cache_block_tokens
        )
    configured_roots = [path.expanduser().resolve() for path in args.model_dir]
    if not configured_roots:
        configured_roots = [
            Path(value)
            for value in os.environ.get("TYLOINFER_SERVER_MODEL_DIRS", "").split(os.pathsep)
            if value
        ]
    if not configured_roots:
        configured_roots = [data_dir / "models"]
    configured_roots = [path.expanduser().resolve() for path in configured_roots]
    if model is not None:
        model_catalog_root = model if model.is_dir() else model.parent
        if model_catalog_root not in configured_roots:
            configured_roots.append(model_catalog_root)
    if args.dflash2_draft is not None and draft not in configured_roots:
        configured_roots.append(draft)
    configured_roots[0].mkdir(parents=True, exist_ok=True)
    from server.runtime.native_metadata import NativeModelInspector
    catalog = ModelCatalog(configured_roots, native_inspector=NativeModelInspector(executable, selected_backend))
    voice_component = VoiceOutputComponent(data_dir)
    startup_loads: list[ModelLoadRequest] = []
    if model is not None:
        initial_artifact = asyncio.run(catalog.resolve_path(model))
        startup_loads.append(
            ModelLoadRequest(
                model=initial_artifact.resource.name,
                artifact_uri=f"mfq://{initial_artifact.resource.id}",
                context_size=args.context_size or None,
                prefill_chunk_size=args.prefill_chunk_size,
                jev_weights=args.jev_weights,
                moe_gpu_cache_gb=args.moe_gpu_cache_gb,
                prefix_cache_enabled=not args.no_prefix_cache,
                prefix_cache_disk_bytes=args.prefix_cache_disk_size,
                prefix_cache_hot_bytes=args.prefix_cache_hot_size,
                prefix_cache_block_tokens=args.prefix_cache_block_tokens,
                **({"kv_memory": {"qsa_mode": args.qsa_cache_mode}} if args.qsa_cache_mode is not None else {}),
            )
        )
    runtime_manager = RuntimePool(
        catalog,
        executable,
        startup_timeout_seconds=args.runtime_startup_timeout,
        max_instances=args.max_runtime_instances,
        max_requests_per_instance=args.max_requests_per_runtime or (8 if selected_backend in {"cuda", "metal"} else 1),
        max_queued_requests_per_instance=args.max_queued_requests_per_runtime,
        max_runtime_memory_bytes=args.max_runtime_memory or None,
        automatic_memory_budget=(
            not args.no_memory_guard and args.max_runtime_memory is None
        ),
        default_idle_ttl_seconds=args.runtime_idle_timeout,
        backend=selected_backend,
        voice_component=voice_component,
        runtime_environment=runtime_environment,
        startup_loads=startup_loads,
        shared_cache_reclaimer=clear_image_decode_cache,
        transport=args.transport,
    )
    database_path, media_root = _server_storage_paths(data_dir, args.db)
    store = SessionStore(database_path, media_root=media_root)
    backend = ClusterBackend(runtime_manager, store)
    binary_dir = Path(sys.executable).parent
    handlers = ToolJobHandlers(
        catalog,
        apply_download_policy(ToolJobPaths(
            work_root=work_dir,
            python=Path(sys.executable),
            modelscope=(
                (binary_dir / "modelscope") if (binary_dir / "modelscope").is_file() else None
            ),
            huggingface=(binary_dir / "hf") if (binary_dir / "hf").is_file() else None,
            runtime=executable,
            standalone_cli=bool(getattr(sys, "frozen", False)),
        ), getattr(args, "downloads", "auto")),
        voice_component=voice_component,
        activate_voice_output=runtime_manager.enable_realtime,
        runtime_manager=runtime_manager,
    )
    jobs = JobManager(store, handlers.handlers())
    service = ServerService(
        store,
        backend,
        jobs=jobs,
        catalog=catalog,
        runtime_manager=runtime_manager,
        tool_handlers=handlers,
        cluster=backend,
        voice_component=voice_component,
    )
    api_keys = ApiKeyManager(store, client_api_key) if client_api_key else None
    if web_root is None:
        print("Web UI disabled by --no-web-ui; serving the API only")
    listener_settings = data_dir / "listener.json"
    app = create_app(service, web_root=web_root, api_keys=api_keys, auth_settings_path=data_dir / "auth.json",
        server_identity=identity)
    if error := network_auth_error(args.host, "configured" if app.state.auth_policy.enabled else ""):
        raise ValueError(error)
    RuntimeServer(uvicorn.Config(
        app,
        host=args.host,
        port=args.port if args.port is not None else saved_service_port(listener_settings),
        log_level=args.log_level,
        access_log=args.access_log,
        timeout_graceful_shutdown=5 if args.exit_on_stdin_close else None,
    ), listener_settings, anthropic_port=(
        args.anthropic_port if args.anthropic_port is not None else saved_service_port(listener_settings, "anthropic")
    ), parent_input=getattr(sys.stdin, "buffer", sys.stdin) if args.exit_on_stdin_close else None).run()
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tyloinfer-server",
        description=(
            "Resolve the native runtime for this machine and expose the TyloInfer API and Web UI. "
            "An initial TyloInfer model is optional; additional models can be loaded through the API."
        ),
    )
    parser.add_argument("-V", "--version", action="version", version=f"tyloinfer-server {__version__}")
    parser.add_argument("--model", type=Path, help="optional TyloInfer model to load at startup")
    draft = parser.add_mutually_exclusive_group()
    draft.add_argument("--dflash2-draft", type=Path, help="DFlash2 checkpoint directory for compatible CUDA or Metal targets")
    draft.add_argument("--mtp-native-draft", type=Path, help="native MTP GGUF companion for a CUDA GGUF target")
    parser.add_argument("--dfly2-draft", type=Path, help="Hy4 Flash DFly2 safetensors shard for Metal")
    parser.add_argument("--spec-min-p", "--mtp-min-probability", dest="mtp_spec_min_p", type=_probability,
                        help="CUDA greedy draft probability threshold; 0 disables it")
    parser.add_argument("--draft-conf", "--dflash2-draft-confidence", dest="mtp_draft_conf", type=_probability,
                        help="CUDA greedy DFlash2 cumulative draft confidence; overrides --spec-min-p when nonzero")
    parser.add_argument("--mtp-cost-aware", action=argparse.BooleanOptionalAction, default=None,
                        help="choose native CUDA greedy MTP depth from measured cost and calibrated draft probabilities")
    parser.add_argument("--exit-on-stdin-close", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--studio-instance-id", help=argparse.SUPPRESS)
    parser.add_argument(
        "--running-executable",
        type=Path,
        help="prebuilt native runtime executable; skips managed runtime lookup and compilation",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help=(
            "public API bind host (default: 127.0.0.1; non-loopback binds "
            "require an API key)"
        ),
    )
    parser.add_argument(
        "--port",
        type=_port,
        default=None,
        help="OpenAI API bind port (default: saved listener port or 8090)",
    )
    parser.add_argument(
        "--anthropic-port", type=_port, default=None,
        help="Anthropic Messages API bind port (default: saved listener port or 8091)",
    )
    parser.add_argument("--jev-weights", choices=("stream", "vram"), default="stream",
        help="Jev layer weights: two streaming buffers (default) or full VRAM")
    parser.add_argument("--context-size", type=_nonnegative_int, default=0)
    parser.add_argument("--qsa-cache-mode", choices=("auto", "fp16", "affine8", "tq4", "legacy"),
                        help="QSA RAM cache policy; Auto adapts precision, numeric precision modes stay fixed")
    parser.add_argument(
        "--prefill-chunk-size", type=_prefill_chunk_size, default="auto",
        metavar="auto|N",
        help="prefill compute chunk limit (default: auto; CUDA chooses up to 8192)",
    )
    parser.add_argument(
        "--moe-gpu-cache-gb",
        type=_nonnegative_float,
        help=(
            "resident routed-expert cache in GiB; zero keeps experts resident, "
            "while native HF Metal models otherwise choose an automatic budget"
        ),
    )
    parser.add_argument(
        "--prefix-cache-dir",
        type=Path,
        help="persistent Session KV cache directory",
    )
    parser.add_argument(
        "--prefix-cache-disk-size",
        type=_byte_size,
        help="maximum persistent Session KV cache size, such as 100G",
    )
    parser.add_argument(
        "--prefix-cache-hot-size",
        type=_byte_size,
        help="maximum RAM hot-cache size, such as 2G",
    )
    parser.add_argument(
        "--prefix-cache-block-tokens",
        type=_positive_int,
        help="tokens per content-addressed Session KV block",
    )
    parser.add_argument(
        "--no-prefix-cache",
        action="store_true",
        help="disable persistent Session KV caching",
    )
    parser.add_argument("--runtime-startup-timeout", type=_positive_float, default=1800.0)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(".tyloinfer"),
        help="managed server data directory (default: ./.tyloinfer)",
    )
    parser.add_argument(
        "--db",
        type=Path,
        help=(
            "deprecated explicit session database path; overrides "
            "<data-dir>/server.sqlite3"
        ),
    )
    web = parser.add_mutually_exclusive_group()
    web.add_argument("--web-root", type=Path)
    web.add_argument("--no-web-ui", action="store_true")
    parser.add_argument("--model-dir", action="append", type=Path, default=[])
    parser.add_argument("--work-dir", type=Path, default=Path.cwd())
    parser.add_argument("--downloads", choices=("auto", "disabled", "enabled"), default="auto",
        help="Hub handlers: auto detects installed providers, disabled registers none, enabled requires an installed provider")
    parser.add_argument(
        "--api-key-env",
        default="TYLOINFER_SERVER_API_KEY",
        help=(
            "environment variable containing the root API key "
            "(required for non-loopback binds)"
        ),
    )
    parser.add_argument("--max-runtime-instances", type=_positive_int, default=2)
    parser.add_argument("--max-requests-per-runtime", type=_positive_int, default=None)
    parser.add_argument(
        "--max-queued-requests-per-runtime",
        type=_nonnegative_int,
        help="maximum waiting requests per model runtime (default: max(32, 4x concurrency))",
    )
    parser.add_argument(
        "--max-runtime-memory",
        type=_byte_size,
        help="aggregate resident-model admission budget, such as 96G",
    )
    parser.add_argument(
        "--no-memory-guard",
        action="store_true",
        help="disable the automatic Metal model-residency budget",
    )
    parser.add_argument(
        "--runtime-idle-timeout",
        type=_nonnegative_int,
        help="default seconds before an idle unpinned model is unloaded",
    )
    parser.add_argument("--log-level", default="info")
    parser.add_argument(
        "--access-log",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="emit one HTTP access-log line per request (default: enabled)",
    )
    parser.add_argument("--backend", choices=("auto", "cuda", "hip", "metal"), default="auto")
    parser.add_argument(
        "--transport",
        type=str.lower,
        choices=("stdio", "http"),
        default="stdio",
        help="Python-to-native-runtime transport (default: stdio)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    return _run(_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
