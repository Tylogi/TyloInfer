"""Build the Python package with the same Gyro sources as the native engine."""

import shutil
import sys
from pathlib import Path

from setuptools import Extension, find_namespace_packages, setup


# Stage shared repository inputs so an unpacked source distribution builds on its own.
shared = Path(".build-inputs")
gyro = shared / "agention-gyro"
source = Path("../csrc/components/agention-gyro")
if source.is_dir():
    shutil.copytree(source, gyro, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("README.md", "LICENSE", "NOTICE"):
        shutil.copyfile(Path("..") / name, shared / name)
    shutil.copytree("../LICENSES", shared / "LICENSES", dirs_exist_ok=True)

modules = find_namespace_packages(exclude=["build", "build.*", "dist", "dist.*", "__pycache__", "*.__pycache__"])
setup(
    script_name="setup.py",
    packages=["tyloinfer", "tyloinfer._gyro", *(f"tyloinfer.{name}" for name in modules)],
    package_dir={"tyloinfer": ".", "tyloinfer._gyro": (gyro / "python").as_posix()},
    package_data={"tyloinfer._gyro": ["LICENSE", "NOTICE"]},
    ext_modules=[
        Extension(
            "tyloinfer._gyro_fit",
            sources=[(gyro / name).as_posix() for name in ("module.c", "codebook.c")],
            depends=[(gyro / name).as_posix() for name in ("fit_core.inc", "gyro_internal.h", "codebook_f16.inc")],
            libraries=[] if sys.platform == "win32" else ["m"],
        )
    ],
)
