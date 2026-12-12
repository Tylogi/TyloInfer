"""Package a separately built optimization library without Core binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile
import shutil


def package(library: Path, metadata: Path, output: Path, release_url: str | None = None) -> None:
    manifest = json.loads(metadata.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or not re.fullmatch(r"[a-z0-9-]{1,64}", manifest.get("id", "")):
        raise ValueError("Unsupported plugin manifest")
    if manifest["library"] != library.name or library.suffix not in (".dll", ".so"):
        raise ValueError("Library does not match the manifest")
    architectures = manifest.get("cuda_architectures", [])
    if not architectures or any(not re.fullmatch(r"[0-9]+(?:-real|-virtual)?", a) for a in architectures):
        raise ValueError("Manifest must contain resolved CUDA architecture numbers")
    payload = library.read_bytes()
    manifest["sha256"] = hashlib.sha256(payload).hexdigest()
    base = f"plugins/cuda/{manifest['id']}/"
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
    if release_url:
        if not re.fullmatch(r"https://github\.com/Tylogi/TyloInfer/releases/download/[A-Za-z0-9_.-]+", release_url):
            raise ValueError("Use an official release download URL without a trailing slash")
        identity = "-".join(str(manifest[field]) for field in ("id", "version", "platform", "architecture", "cuda_runtime_major"))
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", identity):
            raise ValueError("Invalid release asset identity")
        assets = output.parent / "assets"
        assets.mkdir(exist_ok=True)
        files = []
        for name, data in {library.name: payload, **license_data}.items():
            asset = identity + "-" + name.replace("/", "-")
            if name == library.name:
                shutil.copyfile(library, assets / asset)
            else:
                (assets / asset).write_bytes(data)
            files.append({"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                          "url": release_url + "/" + asset})
        index = assets / "optimization-packages.json"
        catalog = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {"schema": 1, "packages": []}
        identity_fields = ("id", "platform", "architecture", "cuda_runtime_major")
        catalog["packages"] = [item for item in catalog["packages"]
                               if any(item.get(key) != manifest.get(key) for key in identity_fields)]
        catalog["packages"].append({**manifest, "files": files, "download_bytes": sum(item["size"] for item in files)})
        index.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-url", help="Official release download URL; also emit installer assets and catalog")
    args = parser.parse_args()
    package(args.library, args.manifest, args.output, args.release_url)
