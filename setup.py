# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io

from pathlib import Path
from setuptools import setup, find_packages

ROOT = Path(__file__).parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
REQUIREMENTS = [
    line.strip()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
]

setup(
    name="sofar",
    version="0.4.0",
    description=(
        "Signal-Optimized Frequency-Aligned Routing: a bio-inspired acoustic "
        "geometry routing layer for transformer models."
    ),
    long_description=README,
    long_description_content_type="text/markdown",
    author="Kristian Baer",
    author_email="kristian@northtek.io",
    url="https://github.com/NORTHTEKDevs/SOFAR",
    license="Proprietary - Patent Pending",
    packages=find_packages(exclude=("tests", "examples")),
    install_requires=REQUIREMENTS,
    python_requires=">=3.10",
    entry_points={
        "console_scripts": [
            "sofar=sofar.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: Other/Proprietary License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
