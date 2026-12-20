#!/usr/bin/env python3
"""Check that all Python packages used by the sandbox are installed.

This file only checks installed packages. It does not inspect the project
folder or import local project modules.

Run:

    python check_env.py

It does not install anything; it prints the pip commands to run if a package is
missing.
"""

from __future__ import annotations

import importlib
import re
import sys
from dataclasses import dataclass


@dataclass
class PackageSpec:
    import_name: str
    pip_name: str
    minimum: str
    purpose: str


PACKAGES = [
    PackageSpec("numpy", "numpy", "1.23", "lake, GP and MI arrays"),
    PackageSpec("scipy", "scipy", "1.9", "GP linear algebra and optimisation"),
    PackageSpec("matplotlib", "matplotlib", "3.6", "plots and daily figures"),
    PackageSpec("pytest", "pytest", "7.0", "public and hidden tests"),
    PackageSpec("networkx", "networkx", "2.8", "standalone NetworkX GRG code"),
    PackageSpec("setuptools", "setuptools", "61.0", "building the package"),
]


def parse_version(text: str) -> tuple[int, int, int]:
    """Extract the first three integer parts of a version string."""
    parts = re.findall(r"\d+", str(text))
    values = [int(part) for part in parts[:3]]
    while len(values) < 3:
        values.append(0)
    return tuple(values[:3])


def version_text(version: tuple[int, int, int]) -> str:
    return ".".join(str(part) for part in version)


def check_package(spec: PackageSpec) -> tuple[str, str, str]:
    """Return (status, version, detail)."""
    try:
        module = importlib.import_module(spec.import_name)
    except Exception as exc:  # noqa: BLE001 - report, do not crash
        return "MISSING", "-", f"{type(exc).__name__}: {exc}"

    raw_version = getattr(module, "__version__", None)
    if raw_version is None:
        return "UNKNOWN", "unknown", "installed but no __version__ attribute"

    installed = parse_version(raw_version)
    minimum = parse_version(spec.minimum)
    text = version_text(installed)
    if installed < minimum:
        return "TOO OLD", text, f"requires >= {spec.minimum}"
    return "OK", text, f"requires >= {spec.minimum}"


def print_row(
    label: str, version: str, requirement: str, status: str, detail: str
) -> None:
    print(f"{label:<18} {version:<14} {requirement:<20} {status:<11} {detail}")


def main() -> int:
    print("=" * 78)
    print("COLD'26 Formation Control - package check")
    print("=" * 78)
    print()

    python_ok = sys.version_info >= (3, 9)
    python_version = (
        f"{sys.version_info.major}.{sys.version_info.minor}."
        f"{sys.version_info.micro}"
    )
    print_row(
        "Python",
        python_version,
        "requires >= 3.9",
        "OK" if python_ok else "TOO OLD",
        "interpreter",
    )

    print()
    print("Installed packages:")
    missing = []

    for spec in PACKAGES:
        status, version, detail = check_package(spec)
        print_row(
            spec.pip_name,
            version,
            f">= {spec.minimum}",
            status,
            spec.purpose,
        )
        if status in {"MISSING", "TOO OLD"}:
            missing.append(spec)

    print()
    print("-" * 78)

    if not python_ok:
        print("Python 3.9 or newer is required.")
        print("Install a newer Python, then run this check again.")
        return 1

    if missing:
        print("Missing or outdated packages:")
        for spec in missing:
            print(f"  - {spec.pip_name} (need >= {spec.minimum})")
        print()
    else:
        print("All packages are installed.")

    print()
    if not missing and python_ok:
        print("All done. Next step:")
        print("  python grg_ipp_project.py check")
        return 0

    print("Package check failed. Fix the items above, then run it again.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
