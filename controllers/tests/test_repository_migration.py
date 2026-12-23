# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the third-party notices delivered with controller packages."""

from email.message import Message
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import stage_package

ROOT = Path(__file__).resolve().parents[1]


class PackageNoticeTests(unittest.TestCase):
    def test_notices_use_utf8_with_a_legacy_windows_default_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            relative = Path('example.dist-info/licenses/LICENSE.日本語')
            source = root / relative
            source.parent.mkdir(parents=True)
            original = 'Copyright 示例 Author\nMIT license fixture\n'.encode('utf-8') + b'Legacy byte: \xff\n'
            source.write_bytes(original)
            metadata = Message()
            metadata['Name'] = 'example'
            metadata['License-Expression'] = 'MIT'
            distribution = SimpleNamespace(metadata=metadata, version='1.0', files=[relative],
                                            locate_file=lambda item: root / item)
            output = root / 'output'
            output.mkdir()
            original_open = Path.open

            def legacy_open(path, mode='r', buffering=-1, encoding=None, errors=None, newline=None):
                if 'b' not in mode and encoding in (None, 'locale'):
                    encoding = 'cp1252'
                return original_open(path, mode, buffering, encoding, errors, newline)

            with patch.object(stage_package.importlib.metadata, 'distributions', return_value=[distribution]), \
                    patch.object(Path, 'open', legacy_open):
                stage_package.collect_notices(output)
            retained = output / 'third_party/licenses/example@1.0' / relative
            self.assertEqual(retained.read_bytes(), original)
            self.assertIn('Copyright 示例 Author', (output / 'THIRD-PARTY.txt').read_text(encoding='utf-8'))
            self.assertIn('Legacy byte: \ufffd', (output / 'THIRD-PARTY.txt').read_text(encoding='utf-8'))
            self.assertIn(relative.name, (output / 'third_party/SUMMARY.csv').read_text(encoding='utf-8'))
            records = json.loads((output / 'third_party/LICENSE_SOURCES.json').read_text(encoding='utf-8'))
            self.assertEqual(records[0]['path'], str(retained.relative_to(output)))

    def test_staging_preserves_the_upstream_notice_and_records_its_location(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dist").mkdir()
            for name in stage_package.BINARIES:
                (root / "dist" / name).write_bytes(b"synthetic binary for staging only")
            for name in (*stage_package.HELPERS["linux"], "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture\n")
            shutil.copyfile(ROOT / "service-transport.json", root / "service-transport.json")
            shutil.copyfile(ROOT / "credential-contract.json", root / "credential-contract.json")
            (root / "scripts").mkdir()
            shutil.copyfile(ROOT / "scripts/verify_service_artifacts.py", root / "scripts/verify_service_artifacts.py")
            relative = Path("example.dist-info/licenses/LICENSE")
            notice = root / relative
            notice.parent.mkdir(parents=True)
            notice.write_text("Copyright Example Author\nMIT license fixture\n")
            metadata = Message()
            metadata["Name"] = "example"
            metadata["License-Expression"] = "MIT"
            distribution = SimpleNamespace(metadata=metadata, version="1.0", files=[relative],
                                            locate_file=lambda item: root / item)
            output = root / "artifacts-linux"
            with patch.object(stage_package, "ROOT", root), \
                    patch.object(stage_package.importlib.metadata, "distributions", return_value=[distribution]):
                stage_package.stage("linux", output)
            self.assertEqual(json.loads((output / "credential-contract.json").read_text()), {
                "version": 1, "token_format": "sha256-v1", "runtime_tls": True,
            })
            delivered = output / "third_party/licenses/example@1.0" / relative
            self.assertEqual(delivered.read_bytes(), notice.read_bytes())
            self.assertIn("Copyright Example Author", (output / "THIRD-PARTY.txt").read_text())
            summary = (output / "third_party/SUMMARY.csv").read_text()
            self.assertIn("example,1.0,MIT", summary)
            self.assertIn(str(delivered.relative_to(output)), summary)
            self.assertTrue((output / "LICENSE").is_file())


if __name__ == "__main__":
    unittest.main()
