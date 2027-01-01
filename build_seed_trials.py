"""Build optional native kernels before the simulation imports them."""

import argparse
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np


ROOT = Path(__file__).resolve().parent
MODULES = ("_seed_trials", "_soil")
SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")


def _stamp(name):
    return ROOT / "build" / f"{name}{SUFFIX}.sha256"


def _fingerprint(name):
    # Detect preserved timestamps, changed build settings and replaced binaries.
    digest = hashlib.sha256((ROOT / "build_seed_trials.py").read_bytes())
    digest.update((ROOT / "simulation" / f"{name}.c").read_bytes())
    if name == "_seed_trials":
        digest.update(np.__version__.encode())
    digest.update((ROOT / "simulation" / (name + SUFFIX)).read_bytes())
    return digest.hexdigest()


def _current(name):
    binary = ROOT / "simulation" / (name + SUFFIX)
    source = binary.with_name(name + ".c")
    try:
        newest_input = max(source.stat().st_mtime_ns, (ROOT / "build_seed_trials.py").stat().st_mtime_ns)
        return (binary.stat().st_mtime_ns >= newest_input
                and _stamp(name).read_text(encoding="ascii") == _fingerprint(name))
    except (OSError, UnicodeError):
        return False


def ensure_extensions(*, worker=False):
    """Run setuptools separately. Spawned workers only check the result."""
    stale = [name for name in MODULES if not _current(name)]
    if not stale:
        return
    if not worker:
        print(f"Building native extensions: {', '.join(stale)}", file=sys.stderr, flush=True)
        try:
            result = subprocess.run(
                [sys.executable, str(ROOT / "build_seed_trials.py"), "--if-needed"],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            )
            if result.returncode:
                print(result.stdout.rstrip(), file=sys.stderr)
        except OSError as exc:
            print(f"Could not start the native build: {exc}", file=sys.stderr)
        importlib.invalidate_caches()
        stale = [name for name in stale if not _current(name)]
        if stale:
            print(f"Warning: using Python fallbacks for {', '.join(stale)}. "
                  "Check your C compiler and run python build_seed_trials.py to retry.", file=sys.stderr)
    # Never load an outdated binary if rebuilding failed (e.g. a locked DLL).
    for name in stale:
        sys.modules[f"simulation.{name}"] = None


def build(*, if_needed):
    from filelock import FileLock
    from setuptools import Extension, setup

    os.chdir(ROOT)
    (ROOT / "build").mkdir(exist_ok=True)
    with FileLock(str(ROOT / "build" / "native.lock")):
        # A concurrent viewer or trainer may have finished while we waited.
        names = [name for name in MODULES if not if_needed or not _current(name)]
        if not names:
            return
        extensions = {
            "_seed_trials": Extension("simulation._seed_trials", ["simulation/_seed_trials.c"],
                                      include_dirs=[np.get_include()]),
            "_soil": Extension("simulation._soil", ["simulation/_soil.c"],
                               extra_compile_args=[] if sys.platform == "win32" else ["-ffp-contract=off"]),
        }
        setup(name="sim-world-seed-trials", packages=[],
              ext_modules=[extensions[name] for name in names],
              script_args=["build_ext", "--inplace", "--force"])
        for name in names:
            _stamp(name).write_text(_fingerprint(name), encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--if-needed", action="store_true", help="Build only missing or changed extensions")
    build(if_needed=parser.parse_args().if_needed)
