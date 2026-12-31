"""Build the optional local extensions with python build_seed_trials.py."""

import sys
import numpy as np
from setuptools import Extension, setup


if __name__ == "__main__":
    setup(
        name="sim-world-seed-trials",
        packages=[],
        ext_modules=[Extension("simulation._seed_trials", ["simulation/_seed_trials.c"],
                               include_dirs=[np.get_include()]),
                     Extension("simulation._soil", ["simulation/_soil.c"],
                               extra_compile_args=[] if sys.platform == "win32" else ["-ffp-contract=off"])],
        script_args=["build_ext", "--inplace"],
    )
