"""Build the portable CPU residual fitter and its Python bindings."""

import sys

from setuptools import Extension, find_namespace_packages, setup


GYRO = "csrc/components/agention-gyro"
packages = find_namespace_packages(include=["tyloinfer", "tyloinfer.*"])
if "tyloinfer._gyro" not in packages:
    packages.append("tyloinfer._gyro")

setup(
    packages=packages,
    package_dir={"tyloinfer._gyro": f"{GYRO}/python"},
    package_data={"tyloinfer._gyro": ["LICENSE", "NOTICE"]},
    ext_modules=[
        Extension(
            "tyloinfer._gyro_fit",
            sources=[f"{GYRO}/module.c", f"{GYRO}/codebook.c"],
            depends=[
                f"{GYRO}/fit_core.inc",
                f"{GYRO}/gyro_internal.h",
                f"{GYRO}/codebook_f16.inc",
            ],
            libraries=[] if sys.platform == "win32" else ["m"],
        )
    ],
)
