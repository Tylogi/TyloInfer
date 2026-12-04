from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tyloinfer.commands import build

ROOT = Path(__file__).parents[1]


def test_cli_parser_does_not_import_quantization_or_server_frameworks() -> None:
    script = """
import sys
from tyloinfer.cli import _build_parser
_build_parser()
heavy = sorted(
    name for name in sys.modules
    if name == 'torch'
    or name.startswith('tyloinfer.quantize')
    or name.startswith('tyloinfer.calibration')
    or name in {'fastapi', 'uvicorn'}
)
if heavy:
    raise SystemExit('eager imports: ' + ', '.join(heavy))
"""

    subprocess.run([sys.executable, "-c", script], check=True)


def test_inference_cli_does_not_expose_quantization_workflows() -> None:
    from tyloinfer.cli import _build_parser

    parser = _build_parser()
    for command in ('calibrate', 'quantize', 'optimize'):
        with pytest.raises(SystemExit):
            parser.parse_args([command])


def test_mlx_namespace_package_root_is_detected(tmp_path: Path, monkeypatch) -> None:
    mlx_root = tmp_path / "mlx"
    (mlx_root / "lib").mkdir(parents=True)
    (mlx_root / "lib" / "mlx.metallib").write_bytes(b"metal")
    monkeypatch.setitem(
        build.sys.modules,
        "mlx",
        SimpleNamespace(__file__=None, __path__=[str(mlx_root)]),
    )

    assert build._mlx_root() == mlx_root


def test_detect_backend_selects_metal_on_apple_silicon(monkeypatch) -> None:
    monkeypatch.setattr(build.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(build.platform, "machine", lambda: "arm64")

    assert build.detect_backend() == "metal"


def test_detect_backend_selects_cuda_when_nvcc_is_available(monkeypatch) -> None:
    monkeypatch.setattr(build.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(build, "_cuda_compiler", lambda: Path("/opt/cuda/bin/nvcc"))

    assert build.detect_backend() == "cuda"


def test_detect_backend_rejects_an_unsupported_host(monkeypatch) -> None:
    monkeypatch.setattr(build.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(build.platform, "machine", lambda: "x86_64")

    with pytest.raises(build.BuildError, match="no supported inference accelerator"):
        build.detect_backend()


def test_build_plan_selects_only_the_metal_server_target_and_forwards_cmake_args(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "source"
    (root / "csrc").mkdir(parents=True)
    (root / "csrc" / "CMakeLists.txt").write_text("", encoding="utf-8")
    mlx = tmp_path / "mlx"
    monkeypatch.setattr(build, "repository_root", lambda: root)
    monkeypatch.setattr(build, "detect_backend", lambda _: "metal")
    monkeypatch.setattr(build, "_mlx_root", lambda: mlx)
    monkeypatch.setattr(
        build.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"cmake", "ninja"} else None,
    )

    plan = build.create_build_plan(
        backend="auto",
        build_dir=tmp_path / "output",
        jobs=3,
        cmake_args=["-DTYLOINFER_EXPERIMENTAL_KERNEL=ON"],
    )

    assert plan.backend == "metal"
    assert plan.target == "tyloi-engine"
    assert "-DTYLOINFER_BUILD_TRANSPORT=ON" in plan.configure_command
    assert "-DTYLOINFER_BUILD_METAL_RUNTIME=ON" in plan.configure_command
    assert "-DTYLOINFER_EXPERIMENTAL_KERNEL=ON" in plan.configure_command
    assert plan.build_command[-2:] == ("-j", "3")


def test_cuda_build_plan_is_native_and_does_not_import_or_configure_torch(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "source"
    (root / "csrc").mkdir(parents=True)
    (root / "csrc" / "CMakeLists.txt").write_text("", encoding="utf-8")
    monkeypatch.setattr(build, "repository_root", lambda: root)
    monkeypatch.setattr(build, "detect_backend", lambda _: "cuda")
    monkeypatch.setattr(
        build.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"cmake", "ninja"} else None,
    )

    plan = build.create_build_plan(
        backend="cuda",
        build_dir=tmp_path / "output",
        jobs=2,
    )

    command = " ".join(plan.configure_command)
    assert plan.target == "tyloi-engine"
    assert plan.build_command[plan.build_command.index("--target") + 1 : -2] == (
        "tyloi-engine",
        "tyloinfer-d1-native",
    )
    assert "-DTYLOINFER_BUILD_CUDA_ENGINE=ON" in command
    assert plan.executable == tmp_path / "output" / ("tyloi-engine.exe" if sys.platform == "win32" else "tyloi-engine")
    assert "CMAKE_PREFIX_PATH" not in command
    assert "Python_EXECUTABLE" not in command
    source = (ROOT / "tyloinfer" / "commands" / "build.py").read_text(encoding="utf-8")
    assert "import torch" not in source
    assert "from torch" not in source


@pytest.mark.parametrize("backend", ["cuda", "hip", "metal"])
def test_build_plan_disables_unselected_accelerators(tmp_path, monkeypatch, backend):
    monkeypatch.setattr(build, "detect_backend", lambda _: backend)
    monkeypatch.setattr(build, "_mlx_root", lambda: tmp_path / "mlx")
    monkeypatch.setattr(build.shutil, "which", lambda name: "/usr/bin/cmake" if name == "cmake" else None)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("ROCM_HOME", raising=False)
    plan = build.create_build_plan(backend=backend, build_dir=tmp_path)
    for name in ("CUDA", "HIP", "METAL"):
        expected = "ON" if name.lower() == backend else "OFF"
        assert f"-DTYLOINFER_BUILD_{name}_{'ENGINE' if name == 'CUDA' else 'RUNTIME'}={expected}" in plan.configure_command


def test_build_plan_does_not_enable_retired_mfq_formats(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "detect_backend", lambda _: "cuda")
    monkeypatch.setattr(build.shutil, "which", lambda name: "/usr/bin/cmake" if name == "cmake" else None)
    plan = build.create_build_plan(backend="cuda", build_dir=tmp_path)
    assert not any("MFQ_COMPAT" in value for value in plan.configure_command)


def test_default_cuda_cmake_target_has_no_python_or_libtorch_dependency() -> None:
    cmake = (ROOT / "csrc" / "engine" / "backends" / "cuda" / "CMakeLists.txt").read_text(
        encoding="utf-8"
    )
    assembly = (ROOT / "csrc" / "engine" / "cuda.cmake").read_text(encoding="utf-8")
    apps = (ROOT / "csrc" / "apps" / "cuda.cmake").read_text(encoding="utf-8")
    assert "add_library(mfq-cuda-engine STATIC" in assembly
    assert "mfq-cuda-core" in assembly
    assert "mfq-cuda-native-kernels" in assembly
    assert "add_executable(tyloi-engine" in apps
    for source in (cmake, assembly, apps):
        assert "TORCH_LIBRARIES" not in source
        assert "Python::Python" not in source
        assert "find_package(Torch" not in source
        assert "find_package(Python" not in source


def test_native_cuda_runtime_compilation_units_do_not_include_torch() -> None:
    cmake = (ROOT / "csrc" / "engine" / "backends" / "cuda" / "CMakeLists.txt").read_text(
        encoding="utf-8"
    )
    source_block = cmake.split("set(TYLOINFER_CUDA_KERNEL_SOURCES", 1)[1].split("\n)", 1)[0]
    cuda_kernels = ROOT / "csrc" / "engine" / "backends" / "cuda" / "kernels"
    tq_kernels = ROOT / "tyloinfer" / "kernels" / "cuda"
    sources = [
        ROOT / "csrc" / "apps" / "runtime_main.cpp",
        ROOT / "csrc" / "commands" / "runtime.cpp",
        ROOT / "csrc" / "engine" / "models" / "minicpmo45" / "model.h",
        ROOT / "csrc" / "engine" / "models" / "minicpmo45" / "ops.cpp",
        *(cuda_kernels / name for name in re.findall(r"TYLOINFER_CUDA_KERNEL_ROOT}/([^\s]+\.cu)", source_block)),
        *(tq_kernels / name for name in re.findall(r"TYLOINFER_CUDA_TQ_ROOT}/([^\s]+\.cu)", source_block)),
    ]
    forbidden = ("<torch", "<ATen", "<c10", "torch::", "at::", "c10::")

    assert len(sources) > 20
    for source_path in sources:
        source = source_path.read_text(encoding="utf-8")
        assert not any(token in source for token in forbidden), source_path

    assert "mfq_cuda.cpp" not in source_block
    assert "rope_jit.cu" not in source_block
    assert "sampling_jit.cu" not in source_block
    assert "gated_delta_net_jit.cu" not in source_block


def test_native_cuda_cmake_uses_consistent_windows_cuda_settings() -> None:
    cmake = (ROOT / "csrc" / "engine" / "backends" / "cuda" / "CMakeLists.txt").read_text(
        encoding="utf-8"
    )

    assert "--expt-relaxed-constexpr" in cmake
    assert "--extended-lambda" in cmake
    assert "function(mfq_add_cuda_test target source)" in cmake
    assert cmake.count("mfq_add_cuda_test(") >= 3

    helper_start = cmake.index("function(mfq_add_cuda_test target source)")
    helper_end = cmake.index("endfunction()", helper_start)
    helper = cmake[helper_start:helper_end]
    assert "CUDA_RUNTIME_LIBRARY Shared" in helper
    assert "CUDA_STANDARD 20" in helper
    assert "CUDA_STANDARD_REQUIRED ON" in helper


def test_native_cuda_buffer_retains_its_selected_stream() -> None:
    native = ROOT / "csrc" / "engine" / "backends" / "cuda" / "native"
    header = (native / "stream.h").read_text(encoding="utf-8")
    memory = (native / "memory.h").read_text(encoding="utf-8")
    source = (native / "memory.cpp").read_text(encoding="utf-8")

    stream_class = header[
        header.index("class Stream final") : header.index("class StreamHandle final")
    ]
    buffer_class = memory[
        memory.index("class Buffer final") : memory.index("class HostBuffer final")
    ]
    assert "cudaStream_t stream_ = nullptr;" in stream_class
    assert "StreamHandle stream_;" in buffer_class
    assert "std::shared_ptr<Stream> owner_" in header
    assert "stream_ = current_stream(context_->device());" in source
    assert "context_->release(data_, bytes_, stream_.stream());" in source



def test_double_dash_arguments_are_forwarded_without_the_separator(monkeypatch) -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    build.add_parser(subparsers)
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        build,
        "build_runtime",
        lambda **options: captured.update(options) or Path("runtime"),
    )

    args = parser.parse_args(["build", "--", "-DTYLOINFER_CUDA_ARCHITECTURES=90"])
    assert args._impl(args) == 0
    assert captured["cmake_args"] == ["-DTYLOINFER_CUDA_ARCHITECTURES=90"]


def test_custom_build_is_recorded_and_loaded_for_serve(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "source"
    (root / "csrc").mkdir(parents=True)
    (root / "csrc" / "CMakeLists.txt").write_text("", encoding="utf-8")
    mlx = tmp_path / "mlx"
    monkeypatch.setattr(build, "repository_root", lambda: root)
    monkeypatch.setattr(build, "detect_backend", lambda _: "metal")
    monkeypatch.setattr(build, "_mlx_root", lambda: mlx)
    monkeypatch.setattr(
        build.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"cmake", "ninja"} else None,
    )
    custom_build = tmp_path / "custom-native-output"
    executable = custom_build / ("tyloi-engine.exe" if sys.platform == "win32" else "tyloi-engine")
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"runtime")
    plan = build.create_build_plan(
        backend="metal",
        build_dir=custom_build,
        build_type="RelWithDebInfo",
        generator="Ninja",
        cmake_args=["-DTYLOINFER_EXPERIMENTAL_KERNEL=ON"],
    )

    manifest = build.record_managed_build(plan, executable)
    managed = build.load_managed_build("metal")

    assert manifest == root / "build" / "tyloi-engine.json"
    assert managed is not None
    assert managed.executable == executable.resolve()
    assert managed.build_dir == custom_build.resolve()
    assert managed.build_type == "RelWithDebInfo"
    assert managed.generator == "Ninja"
    assert managed.cmake_args == ("-DTYLOINFER_EXPERIMENTAL_KERNEL=ON",)
