"""Exercise startup checks without compiling or replacing the developer's binaries."""

from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_seed_trials as native


class NativeBuildTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        root = patch.object(native, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        (self.root / "build").mkdir()
        (self.root / "simulation").mkdir()
        (self.root / "build_seed_trials.py").write_bytes(b"recipe")
        for name in native.MODULES:
            (self.root / "simulation" / f"{name}.c").write_bytes(b"source")
            self.install(name)

    def install(self, name):
        binary = self.root / "simulation" / (name + native.SUFFIX)
        binary.write_bytes(b"compiled")
        native._stamp(name).write_text(native._fingerprint(name), encoding="ascii")
        return binary

    def test_current_extensions_skip_subprocess_and_check_build_inputs(self):
        with patch.object(subprocess, "run") as run:
            native.ensure_extensions()
            run.assert_not_called()
        with patch.object(native.np, "__version__", "different"):
            self.assertFalse(native._current("_seed_trials"))
            self.assertTrue(native._current("_soil"))
        (self.root / "build_seed_trials.py").write_bytes(b"new recipe")
        self.assertFalse(any(native._current(name) for name in native.MODULES))

    def test_changed_source_with_preserved_timestamp_rebuilds_using_active_python(self):
        source = self.root / "simulation" / "_soil.c"
        old = source.stat()
        source.write_bytes(b"edited")
        os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns))
        self.assertFalse(native._current("_soil"))
        self.assertTrue(native._current("_seed_trials"))

        def compile_soil(command, **options):
            self.assertEqual(command, [sys.executable, str(self.root / "build_seed_trials.py"), "--if-needed"])
            self.assertEqual(options["cwd"], self.root)
            self.install("_soil")
            return subprocess.CompletedProcess(command, 0)

        with patch.object(subprocess, "run", side_effect=compile_soil) as run, redirect_stderr(StringIO()):
            native.ensure_extensions()
            native.ensure_extensions()
            run.assert_called_once()

    def test_workers_never_build_and_failed_build_disables_only_stale_binary(self):
        binary = self.install("_seed_trials")
        binary.write_bytes(b"broken")
        with patch.dict(sys.modules), patch.object(subprocess, "run") as run:
            native.ensure_extensions(worker=True)
            run.assert_not_called()
            self.assertIsNone(sys.modules["simulation._seed_trials"])
        with (patch.dict(sys.modules), patch.object(subprocess, "run") as run,
              redirect_stderr(StringIO()) as output):
            soil = sys.modules.get("simulation._soil")
            run.return_value = subprocess.CompletedProcess([], 1, "compiler unavailable")
            native.ensure_extensions()
            self.assertIn("compiler unavailable", output.getvalue())
            self.assertIn("Python fallbacks for _seed_trials", output.getvalue())
            self.assertIsNone(sys.modules["simulation._seed_trials"])
            self.assertIs(sys.modules.get("simulation._soil"), soil)

    def test_missing_binary_with_existing_stamp_falls_back_if_build_cannot_start(self):
        (self.root / "simulation" / ("_soil" + native.SUFFIX)).unlink()
        self.assertFalse(native._current("_soil"))
        with (patch.dict(sys.modules), patch.object(subprocess, "run", side_effect=OSError("cannot launch")),
              redirect_stderr(StringIO()) as output):
            native.ensure_extensions()
            self.assertIn("cannot launch", output.getvalue())
            self.assertIsNone(sys.modules["simulation._soil"])
