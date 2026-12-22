# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check bundle admission without starting or stopping any desktop services."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class BundleListenerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("NOCA_", "BROWSER_", "TERMINAL_", "CREDENTIALS_DIRECTORY"))
        }

    def run_shell(self, script, action="start", **settings):
        shutil.copyfile(ROOT / script, self.root / script)
        (self.root / "venv").mkdir(exist_ok=True)
        for service in ("browser", "computer", "terminal"):
            (self.root / f"{service}_controller").touch()
        mac = script == "run_macos.sh"
        for name, command in {
            "uname": "echo Darwin" if mac else "echo Linux",
            "id": "echo 501",
            "shasum": "cat >/dev/null; echo 0123456789abcdef",
            "launchctl": "echo launchctl >> calls; exit 1",
        }.items():
            tool = self.root / name
            tool.write_text("#!/bin/sh\n" + command + "\n")
            tool.chmod(0o755)
        # Valid configurations stop at the next (missing credentials) check.
        env = dict(self.env, PATH=f"{self.root}:{self.env['PATH']}", NOCA_SECURE_CREDENTIALS="1", **settings)
        return subprocess.run(["bash", script, action], cwd=self.root, env=env,
                              capture_output=True, text=True, timeout=10)

    @staticmethod
    def invalid_settings(script):
        yield "BROWSER_PORT", "18001"
        yield "BROWSER_HOST", "  "
        if script not in ("start.sh", "start.bat"):
            yield "TERMINAL_PORT", "18002"
            yield "TERMINAL_HOST", "  "

    @unittest.skipIf(os.name == "nt", "POSIX shell fixture")
    def test_bundle_checks_environment_before_starting_services(self):
        for script in ("run_executables.sh", "start.sh", "run_macos.sh"):
            for variable, value in self.invalid_settings(script):
                with self.subTest(script=script, variable=variable):
                    (self.root / ".env").write_text(f"{variable}='{value}'\n")
                    result = self.run_shell(script)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(variable, result.stderr)
                    self.assertFalse((self.root / "logs").exists())
            # The terminal source runner already supports custom ports.
            port = 18002 if script == "start.sh" else 8002
            (self.root / ".env").write_text(f"BROWSER_PORT=8001\nTERMINAL_PORT={port}\n")
            result = self.run_shell(script)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn({
                "start.sh": "NOCA_SERVICE_TLS_CERT_FILE",
                "run_executables.sh": "secure service credentials are missing",
                "run_macos.sh": "Missing or unreadable credential",
            }[script], result.stdout + result.stderr)
        self.assertFalse((self.root / "calls").exists())

    @unittest.skipIf(os.name == "nt", "POSIX shell fixture")
    def test_mac_health_host_checked_before_launch_but_stop_remains_available(self):
        for variable in ("BROWSER_HOST", "TERMINAL_HOST"):
            for host, health, accepted in (
                ("0.0.0.0", "localhost", True), ("127.0.0.1", "localhost", True),
                ("::1", "localhost", True), ("192.0.2.5", "192.0.2.5", True),
                (" LOCALHOST ", "127.0.0.1", True), ("127.0.0.1", "LOCALHOST", True),
                ("NOCA.example", "noca.example", True),
                ("192.0.2.5", "localhost", False), ("::1", "127.0.0.1", False),
            ):
                with self.subTest(variable=variable, host=host, health=health):
                    result = self.run_shell("run_macos.sh", NOCA_SERVICE_HEALTH_HOST=health, **{variable: host})
                    self.assertIn("Missing or unreadable credential" if accepted else variable, result.stderr)
        self.assertFalse((self.root / "calls").exists())
        result = self.run_shell("run_macos.sh", "stop", BROWSER_HOST="192.0.2.5", TERMINAL_PORT="18002")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "calls").exists())

    @unittest.skipUnless(os.name == "nt", "Windows batch fixture")
    def test_windows_checks_listeners_before_provisioning(self):
        for script in ("run_executables.bat", "start.bat"):
            shutil.copyfile(ROOT / script, self.root / script)
            for variable, value in self.invalid_settings(script):
                with self.subTest(script=script, variable=variable):
                    env = dict(self.env, **{variable: value})
                    result = subprocess.run(["cmd.exe", "/d", "/c", script], cwd=self.root, env=env,
                                            capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn(variable, result.stderr)
            port = "18002" if script == "start.bat" else "8002"
            env = dict(self.env, BROWSER_PORT="8001", TERMINAL_PORT=port)
            result = subprocess.run(["cmd.exe", "/d", "/c", script], cwd=self.root, env=env,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("not found", result.stdout)
