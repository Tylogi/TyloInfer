"""Package a separately built optimization library without Core binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


def package(library: Path, metadata: Path, output: Path) -> None:
    manifest = json.loads(metadata.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or manifest.get("id") != "qwen4":
        raise ValueError("Unsupported plugin manifest")
    if manifest["library"] != library.name or library.suffix not in (".dll", ".so"):
        raise ValueError("Library does not match the manifest")
    architectures = manifest.get("cuda_architectures", [])
    if not architectures or any(not re.fullmatch(r"[0-9]+(?:-real|-virtual)?", a) for a in architectures):
        raise ValueError("Manifest must contain resolved CUDA architecture numbers")
    payload = library.read_bytes()
    manifest["sha256"] = hashlib.sha256(payload).hexdigest()
    base = "plugins/cuda/qwen4/"
    repository = Path(__file__).resolve().parents[1]
    notices = ["LICENSE", "LICENSES/llama.cpp-MIT.txt", "LICENSES/Strata-MIT.txt"]
    license_data = {name: (repository / name).read_bytes() for name in notices}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(base + library.name, payload)
        archive.writestr(base + "plugin.json", json.dumps(manifest, indent=2) + "\n")
        for name, data in license_data.items():
            archive.writestr(base + name, data)
    print(f"{output.name}: {len(payload):,} library bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package(args.library, args.manifest, args.output)
