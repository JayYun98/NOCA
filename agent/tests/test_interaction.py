# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

import httpx2
from PIL import Image
from pydantic import TypeAdapter
from pydantic_ai import BinaryContent, ModelRetry
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart

from noca_agent.clients import ServiceClients, ServiceError
from noca_agent.config import load_settings, ServiceSettings
from noca_agent.interaction_models import Action
from test_config import VALID
import test_executor as fixtures

from interaction_fixtures import PNG, action_result, image_payload, screenshot


class InteractionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        config = self.root / "config.toml"
        config.write_text(VALID)
        self.settings = load_settings(config, environ={})
        self.requests = []
        self.response = screenshot()
        self.status = 200
        self.artifact_status = 200
        self.artifact = base64.b64decode(PNG)

        def service(request):
            self.requests.append(request)
            if request.url.path.startswith("/artifacts/"):
                return httpx2.Response(self.artifact_status, content=self.artifact)
            return httpx2.Response(self.status, json=deepcopy(self.response))

        self.clients = ServiceClients(self.settings, transport=httpx2.MockTransport(service))
        self.addAsyncCleanup(self.clients.aclose)

    run_step = fixtures.ExecutorTests.run_step
    finish = staticmethod(fixtures.ExecutorTests.finish)

    async def test_https_default_and_legacy_configuration_rejected(self):
        self.assertEqual(ServiceSettings(base_host="target").computer_use_url, "https://target:8000")
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            ServiceSettings(base_host="target", computer_api="legacy")

    async def test_removed_desktop_actions_cannot_reach_service(self):
        for action in ("click", "zoom", "click_element", "clipboard_read", "key_down"):
            with self.subTest(action=action), self.assertRaises(ModelRetry):
                await self.clients.interaction.computer(action)
        self.assertEqual(self.requests, [])
        self.assertFalse(hasattr(self.clients, "computer"))
        self.assertFalse(hasattr(self.clients, "remember_parser"))

    async def test_inline_and_artifact_screenshots_keep_state_and_geometry(self):
        for disposition in ("inline", "artifact"):
            self.response = screenshot(image_payload(disposition))
            self.requests.clear()
            result = await self.clients.interaction.computer(root_id="root_test")
            state = result["data"]["state"]
            self.assertEqual(state["screenshot"], PNG)
            self.assertEqual(state["header"]["state_id"], "state_test")
            self.assertNotIn("base64", state["image"])
            self.assertEqual(self.requests[0].url.params["root_id"], "root_test")
            self.assertTrue(all(r.headers["Authorization"] == "Bearer service-secret" for r in self.requests))
        self.assertEqual(self.requests[-1].url.path, "/artifacts/artifact_test")
        self.assertEqual((await self.clients.observe_computer())["screenshot"], PNG)

    async def test_expired_and_corrupt_artifacts_retain_transaction_facts(self):
        for status, body in ((404, b"expired"), (200, b"corrupt")):
            self.artifact_status, self.artifact = status, body
            self.response = {"ok": True, "data": {"transaction_id": "tx_test", "results": [
                {"execution": {"status": "failed"}, "dispatched": True,
                 "successor": {"visual": {"image": image_payload("artifact")}}}]}}
            action = TypeAdapter(Action).validate_python(
                {"action": "click", "target": {"point": {"space": "capture_px", "x": 0, "y": 0}}})
            result = await self.clients.interaction.computer_action("state_test", [action])
            evidence = result["data"]["results"][0]
            self.assertTrue(evidence["dispatched"])
            self.assertEqual(evidence["execution"]["status"], "failed")
            self.assertIn("observation_error", evidence["successor"]["visual"])

    async def run_action_with_successors(self, last, final):
        self.response = action_result()
        data = self.response["data"]
        if last is not None:
            data["results"][-1]["successor"] = last
        data["final_successor"] = final
        images, returns = [], []

        def model(messages, info):
            if not any(isinstance(m, ModelResponse) for m in messages):
                click = {"action": "click", "target": {"point": {"space": "capture_px", "x": 0, "y": 0}}}
                return ModelResponse(parts=[ToolCallPart("computer_action", {
                    "state_id": "state_test", "actions": [click],
                }, "click")])
            for part in messages[-1].parts:
                if isinstance(part, ToolReturnPart):
                    returns.append(part.content)
                elif isinstance(getattr(part, "content", None), list):
                    images.extend(i.data for i in part.content if isinstance(i, BinaryContent))
            return self.finish(messages)

        result = await self.run_step(model, profile="computer_use")
        self.assertEqual(result.status, "completed", result.error)
        observation, = result.observations
        return observation, returns[0], images

    async def test_action_successor_is_attached_once_and_keeps_both_references(self):
        for disposition in ("inline", "artifact"):
            with self.subTest(disposition=disposition):
                successor = {"state_id": "state_after", "visual": {"image": image_payload(disposition)}}
                obs, content, images = await self.run_action_with_successors(successor, deepcopy(successor))
                self.assertEqual(images, [self.artifact])
                self.assertNotIn("image_count", content)
                path, = obs.artifacts
                self.assertEqual(Path(path).read_bytes(), self.artifact)
                self.assertEqual(obs.artifact_media_types, {path: "image/png"})
                data = obs.result["data"]
                self.assertEqual(data["results"][-1]["successor"]["visual"]["screenshot"], path)
                self.assertEqual(data["final_successor"]["visual"]["screenshot"], path)

    async def test_action_keeps_distinct_or_unidentified_screenshots_in_order(self):
        buffer = BytesIO()
        Image.new("RGB", (1, 1), "red").save(buffer, format="PNG")
        red = buffer.getvalue()
        other = dict(image_payload(), decoded_bytes=len(red), sha256=hashlib.sha256(red).hexdigest(),
                     base64=base64.b64encode(red).decode())
        first = {"state_id": "state_after", "visual": {"image": image_payload()}}
        for state, payload, expected in (
            ("state_other", image_payload(), self.artifact),
            ("state_after", other, red),
            (None, image_payload(), self.artifact),
        ):
            with self.subTest(state=state):
                final = {"visual": {"image": payload}}
                if state:
                    final["state_id"] = state
                obs, content, images = await self.run_action_with_successors(first, final)
                self.assertEqual(images, [self.artifact, expected])
                self.assertEqual(content["image_count"], 2)
                self.assertEqual(len(set(obs.artifacts)), 2)
                self.assertEqual([Path(p).read_bytes() for p in obs.artifacts], images)

    async def test_action_keeps_screenshot_present_only_on_final_successor(self):
        final = {"state_id": "state_after", "visual": {"image": image_payload()}}
        obs, _, images = await self.run_action_with_successors(None, final)
        self.assertEqual(images, [self.artifact])
        self.assertEqual(obs.artifacts, [obs.result["data"]["final_successor"]["visual"]["screenshot"]])

    async def test_action_tool_uses_observed_state_and_typed_payload(self):
        calls = 0

        def model(messages, info):
            nonlocal calls
            calls += 1
            if calls == 1:
                names = {tool.name for tool in info.function_tools}
                self.assertTrue({"computer", "computer_action", "accessibility"} <= names)
                return ModelResponse(parts=[ToolCallPart("computer", {"action": "screenshot"}, "observe")])
            if calls == 2:
                self.response = {"ok": True, "data": {"transaction_id": "tx_test",
                    "results": [{"dispatched": True, "execution": {"status": "dispatched"}}]}}
                return ModelResponse(parts=[ToolCallPart("computer_action", {
                    "state_id": "state_test", "idempotency_key": "intent_test",
                    "actions": [{"action": "click", "count": 3,
                                 "target": {"point": {"space": "capture_px", "x": 0, "y": 0}}}],
                }, "click")])
            return self.finish(messages)

        result = await self.run_step(model, profile="computer_use")
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual([r.url.path for r in self.requests], ["/screenshot/", "/actions"])
        payload = json.loads(self.requests[-1].content)
        self.assertEqual(payload["state_id"], "state_test")
        self.assertEqual(payload["actions"][0]["count"], 3)
        self.assertEqual(payload["idempotency_key"], "intent_test")
        self.assertTrue(Path(result.observations[0].artifacts[0]).exists())
        self.assertNotIn(PNG, json.dumps(result.observations[0].result))
        self.assertEqual(result.observations[1].arguments["actions"], [{"action": "click"}])

    async def test_accessibility_state_and_ref_are_forwarded_without_nulls(self):
        self.response = {"ok": True, "data": {"state_id": "state_semantic"}}
        for command, kwargs, expected in [
            ("snapshot", {"root_id": "root_test"}, {"scope": {"type": "root", "root_id": "root_test"},
                "view": "actionable", "retain": True, "max_nodes": 100}),
            ("search", {"state_id": "state_semantic", "query": "Save"},
                {"state_id": "state_semantic", "query": "Save", "limit": 100}),
            ("inspect", {"state_id": "state_semantic", "ref": "@e1", "fields": ["value"]},
                {"state_id": "state_semantic", "ref": "@e1", "fields": ["value"], "refresh": False}),
            ("read_text", {"state_id": "state_semantic", "ref": "@e1"},
                {"state_id": "state_semantic", "ref": "@e1", "offset": 0, "length": 4096, "source": "snapshot"}),
        ]:
            await self.clients.interaction.accessibility(command, **kwargs)
            self.assertEqual(json.loads(self.requests[-1].content), expected)
        self.assertEqual(self.requests[-1].url.path, "/accessibility/read-text")
        before = len(self.requests)
        with self.assertRaises(ModelRetry):
            await self.clients.interaction.accessibility("inspect", state_id="state_test", ref="@e1")
        self.assertEqual(len(self.requests), before)

    async def test_envelope_failure_is_not_success_and_actions_are_not_retried(self):
        for response in ({"ok": False, "error": {"code": "STALE_STATE"}}, {"ok": True, "data": []}):
            self.response = response
            with self.assertRaises(ServiceError):
                await self.clients.interaction.computer()
        self.assertEqual(len(self.requests), 2)

    async def test_terminal_nonzero_exit_retains_output_and_error(self):
        self.response = {"success": False, "return_code": 7, "output": "build output",
                         "error": "Command exited with status 7", "working_directory": "/work"}
        result = await self.clients.terminal("run", shell_command="build")
        self.assertEqual(result, self.response)
        self.assertEqual(len(self.requests), 1)

    async def test_stale_state_requests_fresh_evidence_but_server_failure_is_uncertain(self):
        action = TypeAdapter(Action).validate_python({"action": "press", "target": {"ref": "@e1"}})
        self.response = {"ok": False, "error": {"code": "state_expired", "message": "private detail"}}
        self.status = 410
        with self.assertRaises(ModelRetry) as caught:
            await self.clients.interaction.computer_action("state_test", [action])
        self.assertIn("fresh observation", str(caught.exception))
        self.assertNotIn("private detail", str(caught.exception))
        self.status = 500
        with self.assertRaises(ServiceError) as caught:
            await self.clients.interaction.computer_action("state_test", [action])
        self.assertTrue(caught.exception.uncertain)
        self.assertEqual(len(self.requests), 2)

    async def test_admission_rejections_are_definite_and_only_correctable_errors_retry(self):
        action = TypeAdapter(Action).validate_python({"action": "press", "target": {"ref": "@e1"}})
        for status, code, retry in (
            (400, "invalid_request", True), (422, "validation_error", True),
            (409, "visual_focus_precondition_failed", True),
            (401, "invalid_bearer", False), (403, "scope_required", False),
            (403, "policy_refused", False), (429, "rate_limited", False),
            (409, "idempotency_conflict", False), (400, "unknown-private-code", False),
        ):
            with self.subTest(code=code):
                self.status = status
                self.response = {"ok": False, "error": {"code": code, "message": "secret"}}
                with self.assertRaises(ModelRetry if retry else ServiceError) as caught:
                    await self.clients.interaction.computer_action("state_test", [action])
                self.assertNotIn("secret", str(caught.exception))
                if not retry:
                    self.assertFalse(caught.exception.uncertain)
                    self.assertNotIn(code, str(caught.exception))
        for response in ({"detail": "proxy error"}, {"ok": False, "error": "malformed"}):
            self.status, self.response = 400, response
            with self.assertRaises(ServiceError) as caught:
                await self.clients.interaction.computer_action("state_test", [action])
            self.assertTrue(caught.exception.uncertain)
