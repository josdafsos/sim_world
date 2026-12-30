"""Build the optional local extension with python build_seed_trials.py."""

import numpy as np
from setuptools import Extension, setup


if __name__ == "__main__":
    setup(
        name="sim-world-seed-trials",
        packages=[],
        ext_modules=[Extension("simulation._seed_trials", ["simulation/_seed_trials.c"],
                               include_dirs=[np.get_include()])],
        script_args=["build_ext", "--inplace"],
    )
