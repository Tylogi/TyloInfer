from pathlib import Path
import json
import re
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
METAL = ROOT / "csrc/backends/metal"
ENGINE_METAL = ROOT / "csrc/engine/backends/metal"
SCRIPT = ENGINE_METAL / "compile_metal_libraries.py"


def test_compilation_uses_all_cpus_bounded_by_jobs(monkeypatch):
    workers = runpy.run_path(str(SCRIPT))["worker_count"]
    monkeypatch.setattr("os.cpu_count", lambda: 18)
    assert workers(416) == 18
    assert workers(6) == 6
    monkeypatch.setattr("os.cpu_count", lambda: None)
    assert workers(416) == 1
    assert workers(0) == 1


def test_aot_fingerprint_covers_source_options_and_language():
    fingerprint = runpy.run_path(str(SCRIPT))["fingerprint"]
    base = fingerprint(b"source", 2, 4 << 16)
    assert len(base) == 64
    assert base != fingerprint(b"changed", 2, 4 << 16)
    assert base != fingerprint(b"source", 0, 4 << 16)
    assert base != fingerprint(b"source", 2, (3 << 16) + 2)


def test_release_requires_and_bundles_precompiled_libraries():
    script = (ROOT / "packaging/build.mjs").read_text()
    assert script.index("preflight(context);") < script.index("initializeStaging(context);")
    assert "['xcrun', '--find', shader]" in script
    assert "-DTYLOINFER_BUILD_PRECOMPILED_METAL=ON" in script
    assert "join(metalSource, 'manifest.json')" in script
    assert "cpSync(metalSource, metal," in script


def test_native_preparation_uses_parallel_cache_for_evaluation_too():
    for path in [
        ENGINE_METAL / "ops/gguf/mlx_gguf.cpp",
        ENGINE_METAL / "ops/gguf/native/mlx_native_gguf.cpp",
        ENGINE_METAL / "ops/common/mlx_csa2.cpp",
        ENGINE_METAL / "ops/common/mlx_dsa_cache_ops.cpp",
        ENGINE_METAL / "ops/common/mlx_linear_attention.cpp",
        ENGINE_METAL / "ops/common/mlx_sparse_attention.cpp",
        METAL / "models/flash_next/qwen4_ops.cpp",
    ]:
        source = path.read_text()
        assert "kernel_device(" in source
        assert not re.search(r'mlx::core::metal::device\([^\n]+\)\.get_library\(', source)
    sparse = (ENGINE_METAL / 'ops/common/mlx_sparse_attention.cpp').read_text()
    assert 'void prepare_gpu() override { (void)prepared_kernel(); }' in sparse
    source = (ENGINE_METAL / "native/kernel.cpp").read_text()
    assert source.index("precompiled_library(device_") < source.index("auto config =")
    assert "promise.set_exception(std::current_exception())" in source


def test_compile_command_fails_without_a_source_catalog(tmp_path, monkeypatch):
    script = runpy.run_path(str(SCRIPT))
    monkeypatch.setattr("sys.argv", [str(SCRIPT), str(tmp_path), str(tmp_path / "out"),
        "--metal", "missing", "--metallib", "missing", "--sdk", "missing"])
    with pytest.raises(SystemExit):
        script["main"]()


def test_native_gguf_exports_use_metal4_and_source_fingerprints(tmp_path, monkeypatch):
    script = runpy.run_path(str(SCRIPT))
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "generic.metal").write_text("generic")
    (sources / "tinfer_gguf_moe.metal").write_text("native GGUF")
    commands = []

    def compile(command, check):
        commands.append(command)
        Path(command[-1]).write_bytes(b"compiled test fixture")

    monkeypatch.setattr("subprocess.run", compile)
    monkeypatch.setattr("sys.argv", [str(SCRIPT), str(sources), str(tmp_path / "out"),
        "--metal", "metal", "--metallib", "metallib", "--sdk", "sdk"])
    script["main"]()
    libraries = json.loads((tmp_path / "out/manifest.json").read_text())["libraries"]
    assert len(libraries) == 3
    native = [item for item in libraries if item["name"] == "tinfer_gguf_moe"]
    assert len(native) == 1 and native[0]["language"] == 4 << 16
    assert native[0]["file"] == script["fingerprint"](b"native GGUF", 2, 4 << 16) + ".metallib"
    assert any("-mmacosx-version-min=26.0" in command for command in commands)


def test_native_gguf_pair_kernel_has_its_own_export():
    exporter = (METAL / "apps/mfq_metal_source_export.cpp").read_text()
    header = (ENGINE_METAL / "ops/gguf/native/gguf_sources.h.in").read_text()
    assert '"tinfer_gguf_moe_pair"' in exporter
    assert "native_gguf::pair_moe_source" in exporter
    assert "char pair_moe_source[]" in header


def test_native_gguf_vector_kernel_has_its_own_export():
    exporter = (METAL / "apps/mfq_metal_source_export.cpp").read_text()
    header = (ENGINE_METAL / "ops/gguf/native/gguf_sources.h.in").read_text()
    assert '"tinfer_gguf_vector"' in exporter
    assert "native_gguf::vector_source" in exporter
    assert "char vector_source[]" in header
