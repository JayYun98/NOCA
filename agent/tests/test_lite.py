# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import httpx2

from noca_agent import lite
from noca_agent.cli import main
from noca_agent.config import load_settings
from interaction_fixtures import PNG, image_payload, screenshot
from test_config import VALID


class RouteTests(unittest.TestCase):
    def test_known_routes_and_path_parameters_match(self):
        self.assertEqual(lite.match_route("computer", "GET", "/screenshot/").name, "computer.screenshot")
        self.assertEqual(lite.match_route("terminal", "DELETE", "/operation/op-1").name, "terminal.operation_cancel")
        self.assertEqual(lite.match_route("browser", "GET", "/interaction/clipboard/s_1").name, "browser.clipboard_get")

    def test_unknown_routes_and_unsafe_paths_are_rejected(self):
        for service, method, path, code in (
            ("computer", "GET", "/screenshot/zoom", "unknown_route"),
            ("computer", "POST", "/screenshot/", "unknown_route"),
            ("browser", "GET", "/test", "unknown_route"),
            ("computer", "GET", "/screenshot", "unknown_route"),
            ("terminal", "GET", "/operation/../status", "invalid_path"),
            ("terminal", "GET", "/operation/a%2Fb", "invalid_path"),
            ("terminal", "GET", "/status?x=1", "invalid_path"),
            ("terminal", "GET", "status", "invalid_path"),
            ("terminal", "GET", "//status", "invalid_path"),
            ("computer", "GET", "/artifacts/a/b", "unknown_route"),
        ):
            with self.subTest(path=path), self.assertRaises(lite.LiteError) as caught:
                lite.match_route(service, method, path)
            self.assertEqual(caught.exception.code, code)

    def test_catalog_lists_every_route_once(self):
        tools = lite.tool_catalog()["tools"]
        self.assertEqual(len({t["name"] for t in tools}), len(tools))
        self.assertEqual(len({(t["service"], t["method"], t["path"]) for t in tools}), len(tools))
        self.assertTrue(all(t["available"] for t in tools))

    def test_params_require_key_value(self):
        self.assertEqual(lite.parse_params(["path=/tmp", "a=b=c", "e="]), [("path", "/tmp"), ("a", "b=c"), ("e", "")])
        for value in ("novalue", "=x"):
            with self.subTest(value=value), self.assertRaises(lite.LiteError):
                lite.parse_params([value])


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "state"
        self.store = lite.LiteStore(self.root)

    def test_one_running_session_and_force_replaces_it(self):
        first = self.store.start("one", force=False)
        self.assertEqual((first["session_id"], first["status"]), ("one", "running"))
        with self.assertRaises(lite.LiteError) as caught:
            self.store.start("two", force=False)
        self.assertEqual(caught.exception.code, "session_running")
        second = self.store.start("two", force=True)
        self.assertEqual(second["replaced_session"]["session_id"], "one")
        self.assertEqual(second["replaced_session"]["status"], "interrupted")
        self.assertEqual(second["replaced_session"]["replaced_by"], "two")
        self.assertEqual(self.store.running(), "two")
        with self.assertRaises(lite.LiteError) as caught:
            self.store.start("one", force=True)
        self.assertEqual(caught.exception.code, "session_exists")
        self.assertEqual(self.store.running(), "two")

    def test_generated_id_terminate_and_status(self):
        session = self.store.start(None, force=False)["session_id"]
        self.assertRegex(session, r"^[0-9a-f]{32}$")
        seq = self.store.begin_request(session, "terminal", "POST", "/command/execute",
                                       [("auth_token", "param-secret"), ("path", "/tmp"), ("path", "/var")],
                                       {"command": "ls", "auth_token": "secret"})
        self.store.finish_request(seq, duration_ms=5, status_code=500)
        ended = self.store.terminate("failed")
        self.assertEqual((ended["status"], ended["request_count"], ended["error_count"]), ("failed", 1, 1))
        status = self.store.status(None, limit=10)
        self.assertEqual(status["session_id"], session)
        self.assertEqual(status["requests"][0]["path"], "/command/execute")
        with sqlite3.connect(self.root / "lite.sqlite3") as db:
            body, params = db.execute("SELECT body, params FROM requests").fetchone()
        self.assertNotIn("secret", body)
        self.assertNotIn("param-secret", params)
        self.assertEqual(json.loads(params), [{"auth_token": "[redacted]"}, {"path": "/tmp"}, {"path": "/var"}])
        with self.assertRaises(lite.LiteError) as caught:
            self.store.terminate("succeeded")
        self.assertEqual(caught.exception.code, "no_running_session")
        with self.assertRaises(lite.LiteError):
            self.store.begin_request(session, "terminal", "GET", "/status", [], None)

    def test_reads_without_a_database_create_nothing(self):
        for call in (self.store.running, lambda: self.store.status(None, limit=1),
                     lambda: self.store.terminate("succeeded")):
            with self.assertRaises(lite.LiteError):
                call()
        self.assertFalse(self.root.exists())

    def test_unknown_schema_is_rejected(self):
        self.store.start("one", force=False)
        with sqlite3.connect(self.root / "lite.sqlite3") as db:
            db.execute("PRAGMA user_version=7")
        with self.assertRaises(lite.LiteError) as caught:
            self.store.running()
        self.assertEqual(caught.exception.code, "unsupported_schema")


class RequestTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / "config.toml").write_text(VALID)
        self.settings = load_settings(root / "config.toml", state_dir=root / "state", environ={})
        self.store = lite.LiteStore(self.settings.state_dir)
        self.requests = []
        self.response = httpx2.Response(200, json={"success": True})

        def service(request):
            self.requests.append(request)
            if request.url.path.startswith("/artifacts/"):
                return httpx2.Response(200, content=base64.b64decode(PNG))
            return self.response() if callable(self.response) else deepcopy(self.response)

        self.transport = httpx2.MockTransport(service)

    async def send(self, **overrides):
        args = dict(service="terminal", method="POST", path="/command/execute", params=[],
                    body={"command": "ls", "timeout": 5}, timeout=None)
        args.update(overrides)
        return await lite.request(self.settings, self.store, transport=self.transport, **args)

    async def test_request_requires_a_running_session_before_any_call(self):
        with self.assertRaises(lite.LiteError) as caught:
            await self.send()
        self.assertEqual(caught.exception.code, "session_not_found")
        self.assertEqual(self.requests, [])

    async def test_request_forwards_with_auth_and_returns_service_response(self):
        self.store.start("s1", force=False)
        result = await self.send(params=[("wait", "true")])
        request = self.requests[0]
        self.assertEqual(str(request.url), "https://target.example:8002/command/execute?wait=true")
        self.assertEqual(request.headers["authorization"], "Bearer service-secret")
        self.assertEqual(json.loads(request.content), {"command": "ls", "timeout": 5})
        self.assertEqual((result["status_code"], result["body"], result["route"]),
                         (200, {"success": True}, "terminal.command_execute"))
        self.assertTrue(result["mutating"])
        logged = self.store.status("s1", limit=5)["requests"][0]
        self.assertEqual((logged["status_code"], logged["error"]), (200, None))

    async def test_http_errors_are_returned_and_logged(self):
        self.store.start("s1", force=False)
        self.response = httpx2.Response(422, json={"ok": False, "error": {"code": "invalid_request"}})
        result = await self.send()
        self.assertEqual(result["status_code"], 422)
        self.assertEqual(self.store.status("s1", limit=5)["error_count"], 1)

    async def test_binary_and_text_bodies(self):
        self.store.start("s1", force=False)
        result = await self.send(service="computer", method="GET", path="/artifacts/a1", body=None)
        self.assertEqual(result["body"]["media_type"], "application/octet-stream")
        self.assertEqual(result["body"]["base64"], PNG)
        self.response = httpx2.Response(200, text="plain", headers={"content-type": "text/plain"})
        self.assertEqual((await self.send(service="terminal", method="GET", path="/status", body=None))["body"], "plain")

    async def test_unknown_route_and_transport_errors(self):
        self.store.start("s1", force=False)
        with self.assertRaises(lite.LiteError) as caught:
            await self.send(path="/command/run")
        self.assertEqual(caught.exception.code, "unknown_route")
        self.assertEqual(self.requests, [])

        def fail():
            raise httpx2.ConnectError("down")
        self.response = fail
        with self.assertRaises(lite.LiteError) as caught:
            await self.send()
        self.assertEqual(caught.exception.code, "service_transport_error")
        self.assertEqual(self.store.status("s1", limit=5)["requests"][-1]["error"], "service_transport_error")

    async def test_cancelled_calls_are_logged_as_interrupted(self):
        self.store.start("s1", force=False)

        async def block(request):
            started.set()
            await asyncio.Event().wait()

        self.transport = httpx2.MockTransport(block)
        for call in (lambda: lite.view(self.settings, self.store, transport=self.transport), self.send):
            started = asyncio.Event()
            task = asyncio.create_task(call())
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        status = self.store.status("s1", limit=10)
        self.assertEqual((status["request_count"], status["error_count"]), (2, 2))
        for row in status["requests"]:
            self.assertEqual(row["error"], "interrupted")
            self.assertIsNone(row["status_code"])
            self.assertIsNone(row["artifact"])

    async def test_view_saves_screenshot_and_returns_state(self):
        self.store.start("s1", force=False)
        self.response = httpx2.Response(200, json=screenshot(image_payload("artifact")))
        result = await lite.view(self.settings, self.store, transport=self.transport)
        self.assertEqual((result["state_id"], result["width"], result["height"]), ("state_test", 1, 1))
        self.assertEqual(Path(result["path"]).read_bytes(), base64.b64decode(PNG))
        self.assertEqual(result["screenshot"], PNG)
        self.assertEqual(self.store.status("s1", limit=5)["requests"][0]["artifact"], result["path"])

    async def test_view_reports_invalid_screenshots(self):
        self.store.start("s1", force=False)
        bad = image_payload()
        bad["sha256"] = "0" * 64
        self.response = httpx2.Response(200, json=screenshot(bad))
        with self.assertRaises(lite.LiteError) as caught:
            await lite.view(self.settings, self.store, transport=self.transport)
        self.assertEqual(caught.exception.code, "invalid_screenshot")
        self.assertEqual(self.store.status("s1", limit=5)["requests"][0]["error"], "invalid_screenshot")

    async def test_view_reports_the_service_rejection_code(self):
        self.store.start("s1", force=False)
        self.response = httpx2.Response(409, json={"ok": False, "error": {"code": "state_expired"}})
        with self.assertRaises(lite.LiteError) as caught:
            await lite.view(self.settings, self.store, transport=self.transport)
        self.assertEqual(caught.exception.code, "state_expired")
        self.assertNotIn("state_expired", lite.INPUT_ERRORS)
        self.assertEqual(self.store.status("s1", limit=5)["requests"][0]["error"], "state_expired")


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Lite needs the target services only, not a model.
        config = VALID.split("[models.default]")[0] + "[services]" + VALID.split("[services]")[1]
        self.assertNotIn("model", config)
        (self.root / "agent.toml").write_text(config)
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["--config", str(self.root / "agent.toml"), "--state-dir", str(self.root / "state"), *args])
        return code, json.loads(stdout.getvalue())

    def test_session_lifecycle_and_errors(self):
        code, out = self.run_cli("lite-tools")
        self.assertEqual((code, out["command"], out["data"]["version"]), (0, "lite-tools", 2))
        self.assertFalse((self.root / "state").exists())
        code, out = self.run_cli("lite-start", "--session-id", "s1")
        self.assertEqual((code, out["data"]["status"]), (0, "running"))
        code, out = self.run_cli("lite-start")
        self.assertEqual((code, out["error"]["code"]), (2, "session_running"))
        code, out = self.run_cli("lite-request", "--service", "terminal", "--method", "post",
                                 "--path", "/command/execute", "--json", "{bad")
        self.assertEqual((code, out["error"]["code"]), (2, "invalid_json"))
        code, out = self.run_cli("lite-request", "--service", "terminal", "--method", "PUT", "--path", "/status")
        self.assertEqual((code, out["error"]["code"]), (2, "invalid_arguments"))
        code, out = self.run_cli("lite-request", "--service", "terminal", "--method", "GET", "--path", "/nope")
        self.assertEqual((code, out["error"]["code"]), (2, "unknown_route"))
        code, out = self.run_cli("lite-status")
        self.assertEqual((code, out["data"]["session_id"], out["data"]["request_count"]), (0, "s1", 0))
        code, out = self.run_cli("lite-terminate", "--status", "interrupted")
        self.assertEqual((code, out["data"]["status"]), (0, "interrupted"))
        code, out = self.run_cli("lite-terminate")
        self.assertEqual((code, out["error"]["code"]), (2, "no_running_session"))

    def test_service_failures_exit_five(self):
        self.run_cli("lite-start")
        with patch("noca_agent.lite.request", side_effect=lite.LiteError("service_timeout")):
            code, out = self.run_cli("lite-request", "--service", "terminal", "--method", "GET", "--path", "/status")
        self.assertEqual((code, out["error"]["code"]), (5, "service_timeout"))


if __name__ == "__main__":
    unittest.main()
