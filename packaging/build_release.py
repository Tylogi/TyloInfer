"""Dispatch release builds to the platform's native service packager."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def release_command(args: argparse.Namespace) -> list[str]:
    scripts = Path(__file__).resolve().parent
    if args.target == "windows":
        if sys.platform != "win32":
            raise ValueError("the Windows release requires a Windows build host")
        shell = shutil.which("pwsh")
        if shell is None:
            raise ValueError("PowerShell 7 is required for the native Windows packager")
        command = [shell, "-NoProfile", "-File", str(scripts / "build_release_windows.ps1")]
        for flag, value in (("-BuildPython", args.build_python), ("-NativePrefix", args.native_prefix),
                            ("-CudaArchitectures", args.cuda_architectures), ("-Jobs", args.jobs)):
            if value is not None:
                command.extend((flag, str(value)))
        if args.portable_only:
            command.append("-PortableOnly")
        if args.clean:
            command.append("-Clean")
        if args.prepare_only:
            raise ValueError("--prepare-only applies to macOS")
        return command
    if sys.platform != "darwin":
        raise ValueError("the macOS release requires a macOS build host")
    if args.portable_only or args.clean:
        raise ValueError("portable-only and clean options apply to the Windows packager")
    if not args.prepare_only:
        raise ValueError("native macOS release packaging is incomplete; --prepare-only stages native resources")
    return ["bash", str(scripts / "build_release_mac.sh"), "--prepare-only"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("windows", "macos"), required=True)
    parser.add_argument("--build-python", default=os.environ.get("TYLOINFER_RELEASE_BUILD_PYTHON"))
    parser.add_argument("--native-prefix", default=os.environ.get("TYLOINFER_RELEASE_NATIVE_PREFIX"))
    parser.add_argument("--cuda-architectures", default=os.environ.get("TYLOINFER_RELEASE_CUDA_ARCHITECTURES"))
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--portable-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        return subprocess.call(release_command(args))
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
