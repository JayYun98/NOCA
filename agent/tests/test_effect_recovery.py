# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Effect-aware failure handling, bounded tool corrections and provider retries."""

import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx2
from pydantic_ai.exceptions import ContentFilterError, ModelHTTPError
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from noca_agent.audit import ModelRetryPolicy
from noca_agent.clients import ServiceClients
from noca_agent.compaction import estimated_tokens
from noca_agent.config import Limits, load_settings
from noca_agent.executor import execute_step, needs_approval, pending_approvals, read_only_call
from interaction_fixtures import action_result, screenshot, type_action
from test_config import VALID


def screenshot_call(call_id="screen"):
    return ModelResponse(parts=[ToolCallPart("computer", {"action": "screenshot"}, call_id)])


def feedback(messages):
    return [str(p.content) for m in messages for p in m.parts if isinstance(p, RetryPromptPart)]


class EffectAwareExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        config = self.root / "config.toml"
        config.write_text(VALID)
        self.settings = load_settings(config, environ={})
        self.requests = []
        self.screenshot_failures = 0
        self.screenshot_error = RuntimeError("private bridge detail")
        self.action_response = None

        async def service(request):
            self.requests.append(request)
            if "/screenshot/" in request.url.path:
                if self.screenshot_failures:
                    self.screenshot_failures -= 1
                    raise self.screenshot_error
                return httpx2.Response(200, json=screenshot())
            if request.url.path == "/actions":
                if isinstance(self.action_response, BaseException):
                    raise self.action_response
                return self.action_response or httpx2.Response(200, json=action_result())
            return httpx2.Response(200, json={"success": True, "return_code": 0, "output": "ok"})

        self.clients = ServiceClients(self.settings, transport=httpx2.MockTransport(service))
        self.addAsyncCleanup(self.clients.aclose)

    async def run_step(self, model, **kwargs):
        return await execute_step(
            step_id="step-1", instructions="Verify the result", profile="computer_use",
            settings=self.settings, clients=self.clients, workspace=self.root,
            approval_required=lambda tool, args: False, model=FunctionModel(model), **kwargs)

    @staticmethod
    def finish(messages):
        return ModelResponse(parts=[ToolCallPart("terminate", {
            "status": "completed", "conclusion": "done", "evidence": []})])

    def screenshots(self):
        return [r for r in self.requests if "/screenshot/" in r.url.path]

    async def test_read_only_failure_is_returned_to_model_without_uncertainty(self):
        # Bridge-style RuntimeError and a service transport failure are both definite reads.
        for error in (RuntimeError("secret-bridge-detail"), httpx2.ConnectError("secret-endpoint")):
            with self.subTest(error=type(error).__name__):
                self.requests.clear()
                self.screenshot_failures, self.screenshot_error = 1, error
                seen = []

                def model(messages, info):
                    seen.append(messages)
                    return screenshot_call(f"screen-{len(seen)}") if len(seen) < 3 else self.finish(messages)

                result = await self.run_step(model)
                self.assertEqual(result.status, "completed", result.error)
                self.assertIsNone(result.uncertain_call_id)
                self.assertEqual(len(self.screenshots()), 2)
                self.assertTrue(any("cannot change the target" in f for f in feedback(seen[1])))
                self.assertNotIn("secret-", str(result))

    async def test_repeated_read_failures_end_with_their_code_not_recovery(self):
        for error, code in ((RuntimeError("private"), "read_tool_failed"),
                            (httpx2.ConnectError("private"), "service_transport_error")):
            with self.subTest(code=code):
                self.requests.clear()
                self.screenshot_failures, self.screenshot_error = 99, error
                result = await self.run_step(lambda messages, info: screenshot_call())
                self.assertEqual(result.status, "failed")
                # The orchestrator still sees an unavailable service, not an unknown action.
                self.assertEqual(result.error, code)
                self.assertIsNone(result.uncertain_call_id)
                self.assertEqual(len(self.screenshots()), self.settings.limits.tool_retries + 1)

    async def test_content_filtered_image_analysis_is_recoverable(self):
        def vision(messages, info):
            raise ContentFilterError("private filtered content")

        calls = []

        def model(messages, info):
            calls.append(1)
            if len(calls) == 1:
                return screenshot_call()
            if len(calls) == 2:
                observation = next(p.content["observation_id"] for m in messages for p in m.parts
                                   if isinstance(p, ToolReturnPart) and isinstance(p.content, dict))
                return ModelResponse(parts=[ToolCallPart(
                    "inspect_image", {"observation_id": observation, "question": "Read the label"}, "look")])
            self.assertTrue(any("inspect_image failed" in f for f in feedback(messages)))
            return self.finish(messages)

        result = await self.run_step(model, vision_model=FunctionModel(vision))
        self.assertEqual(result.status, "completed", result.error)
        self.assertIsNone(result.uncertain_call_id)

    async def test_possibly_dispatched_mutation_remains_uncertain(self):
        self.action_response = RuntimeError("private bridge detail")
        result = await self.run_step(lambda messages, info: ModelResponse(parts=[
            ToolCallPart("computer_action", type_action("value"), "type")]))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.uncertain_call_id, "type")

    async def test_rejected_mutation_does_not_mark_later_failure_uncertain(self):
        # Before: a rejected action stayed "current", so an unrelated later
        # failure turned it into an uncertain action and forced recovery.
        self.action_response = httpx2.Response(410, json={"ok": False, "error": {"code": "state_expired"}})
        calls = []

        def model(messages, info):
            calls.append(1)
            if len(calls) == 1:
                return ModelResponse(parts=[ToolCallPart("computer_action", type_action("value"), "type")])
            raise RuntimeError("private provider failure")

        result = await self.run_step(model)
        self.assertEqual(result.error, "execution_error")
        self.assertIsNone(result.uncertain_call_id)

    async def test_tool_corrections_use_configured_bound(self):
        self.action_response = httpx2.Response(410, json={"ok": False, "error": {"code": "state_expired"}})
        for retries in (1, 3):
            with self.subTest(retries=retries):
                self.requests.clear()
                self.settings.limits.tool_retries = retries
                result = await self.run_step(lambda messages, info: ModelResponse(parts=[
                    ToolCallPart("computer_action", type_action("value"), "type")]))
                self.assertEqual(result.error, "tool_retries_exhausted")
                self.assertIsNone(result.uncertain_call_id)
                self.assertEqual(len([r for r in self.requests if r.url.path == "/actions"]), retries + 1)

    async def interrupt_during(self, call):
        started = asyncio.Event()

        async def blocking(request):
            self.requests.append(request)
            started.set()
            await asyncio.Event().wait()

        await self.clients.aclose()
        self.clients = ServiceClients(self.settings, transport=httpx2.MockTransport(blocking))
        self.addAsyncCleanup(self.clients.aclose)
        task = asyncio.create_task(self.run_step(lambda messages, info: ModelResponse(parts=[call])))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        return await task

    async def test_interrupted_read_is_closed_for_resume(self):
        result = await self.interrupt_during(ToolCallPart("computer", {"action": "screenshot"}, "screen"))
        self.assertEqual(result.status, "interrupted")
        self.assertIsNone(result.uncertain_call_id)
        self.assertEqual(pending_approvals(result.history, "step-1", "computer_use"), [])
        closed = [p for m in result.history for p in m.parts
                  if isinstance(p, ToolReturnPart) and p.tool_call_id == "screen"]
        self.assertIn("cannot change the target", str(closed[0].content))

    async def test_interrupted_mutation_stays_unresolved(self):
        result = await self.interrupt_during(ToolCallPart("computer_action", type_action("value"), "type"))
        self.assertEqual(result.status, "interrupted")
        self.assertEqual(result.uncertain_call_id, "type")
        self.assertEqual([c["call_id"] for c in pending_approvals(result.history, "step-1", "computer_use")],
                         ["type"])

    async def test_transient_model_error_is_retried_within_one_prediction(self):
        calls, reservations, events = [], [], []

        def model(messages, info):
            calls.append(1)
            if len(calls) == 1:
                raise ModelHTTPError(503, "test", "private body")
            return self.finish(messages)

        with patch("noca_agent.executor.asyncio.sleep", new=AsyncMock()) as sleep:
            result = await self.run_step(model, on_request=lambda: reservations.append(1),
                                         audit=events.append)
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(result.model_requests, 2)
        self.assertEqual(len(reservations), 2)
        self.assertEqual(result.substeps, 1)
        self.assertEqual(sleep.await_count, 1)
        self.assertEqual([e["status"] for e in events if e["event"] == "model_retry"], [503])
        self.assertNotIn("private body", str(events))

    async def test_filtered_response_is_requested_again_within_bounds(self):
        calls, events = [], []

        def model(messages, info):
            calls.append(1)
            if len(calls) == 1:
                return ModelResponse(parts=[], finish_reason="content_filter")
            return self.finish(messages)

        result = await self.run_step(model, audit=events.append)
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(result.model_requests, 2)
        self.assertEqual([e["error"] for e in events if e["event"] == "model_retry"], ["content_filter"])

        calls.clear()

        def always_filtered(messages, info):
            calls.append(1)
            return ModelResponse(parts=[], finish_reason="content_filter")

        result = await self.run_step(always_filtered)
        self.assertNotEqual(result.status, "completed")
        self.assertEqual(len(calls), 3)  # The first request and two retries.

    async def test_filtered_response_tokens_are_counted(self):
        calls, events = [], []

        def model(messages, info):
            calls.append(1)
            if len(calls) < 3:
                return ModelResponse(parts=[], finish_reason="content_filter",
                                     usage=RequestUsage(input_tokens=100, output_tokens=10))
            return ModelResponse(parts=self.finish(messages).parts,
                                 usage=RequestUsage(input_tokens=100, output_tokens=5))

        result = await self.run_step(model, audit=events.append)
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual((result.usage.input_tokens, result.usage.output_tokens), (300, 25))
        retries = [e for e in events if e["event"] == "model_retry"]
        self.assertEqual([e["usage"].input_tokens for e in retries], [100, 100])
        kept = [e["usage"] for e in events if e["event"] == "model_response"]
        self.assertEqual([(u.input_tokens, u.output_tokens) for u in kept], [(300, 25)])

    async def test_filtered_retries_charge_all_attempts_but_only_keep_one_context(self):
        for retries, kept_input in ((0, 6000), (1, 6000), (2, 6000), (1, 0)):
            with self.subTest(retries=retries, kept_input=kept_input):
                attempts = 0
                def model(messages, info):
                    nonlocal attempts
                    attempts += 1
                    if attempts <= retries:
                        return ModelResponse(parts=[], finish_reason="content_filter",
                                             usage=RequestUsage(input_tokens=7000, output_tokens=1))
                    return ModelResponse(parts=self.finish(messages).parts, metadata={"tag": "keep"},
                                         usage=RequestUsage(input_tokens=kept_input, output_tokens=10))

                result = await self.run_step(model)
                self.assertEqual(result.status, "completed", result.error)
                expected = (7000 * retries + kept_input, retries + 10)
                self.assertEqual((result.usage.input_tokens, result.usage.output_tokens), expected)
                restored = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(result.history))
                for history in (result.history, restored):
                    index = next(i for i, message in enumerate(history) if isinstance(message, ModelResponse))
                    response = history[index]
                    self.assertEqual(response.metadata["tag"], "keep")
                    self.assertEqual((response.usage.input_tokens, response.usage.output_tokens), expected)
                    if kept_input:
                        tail = estimated_tokens(history[index + 1:], use_usage=False)
                        self.assertEqual(estimated_tokens(history), 6010 + tail)
                    else:
                        self.assertEqual(estimated_tokens(history), estimated_tokens(history, use_usage=False))

    async def test_filtered_usage_survives_rejected_retry(self):
        def model(messages, info):
            return ModelResponse(parts=[], finish_reason="content_filter",
                                 usage=RequestUsage(input_tokens=100, output_tokens=10))

        result = await self.run_step(model, request_budget=1)
        self.assertEqual(result.error, "model_request_budget_exhausted")
        self.assertEqual(result.model_requests, 1)
        self.assertEqual((result.usage.input_tokens, result.usage.output_tokens), (100, 10))

    async def test_filtered_usage_survives_terminal_provider_error(self):
        calls = []

        def model(messages, info):
            calls.append(1)
            if len(calls) == 3:
                raise ModelHTTPError(400, "test", "private body")
            return ModelResponse(parts=[], finish_reason="content_filter",
                                 usage=RequestUsage(input_tokens=100, output_tokens=10))

        result = await self.run_step(model)
        self.assertEqual(result.error, "model_http_400")
        self.assertEqual(result.model_requests, 3)
        self.assertEqual((result.usage.input_tokens, result.usage.output_tokens), (200, 20))

    async def test_filtered_and_error_retries_share_one_bound(self):
        self.settings = self.settings.model_copy(
            update={"limits": self.settings.limits.model_copy(update={"model_retries": 2})})
        calls, events = [], []

        def model(messages, info):
            calls.append(1)
            if len(calls) == 1:
                raise ModelHTTPError(503, "test", "private body")
            return ModelResponse(parts=[], finish_reason="content_filter")

        with patch("noca_agent.executor.asyncio.sleep", new=AsyncMock()):
            result = await self.run_step(model, audit=events.append)
        self.assertNotEqual(result.status, "completed")
        self.assertEqual(len(calls), 3)  # The first request and two retries, of either kind.
        self.assertEqual([e["attempt"] for e in events if e["event"] == "model_retry"], [2, 3])

    async def test_brief_auth_rejection_is_retried(self):
        calls = []

        def model(messages, info):
            calls.append(1)
            if len(calls) == 1:
                raise ModelHTTPError(401, "test", "private body")
            return self.finish(messages)

        with patch("noca_agent.executor.asyncio.sleep", new=AsyncMock()) as sleep:
            result = await self.run_step(model)
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(len(calls), 2)
        self.assertGreaterEqual(sleep.await_args.args[0], 15)

    async def test_rejected_request_is_not_retried(self):
        calls = []

        def model(messages, info):
            calls.append(1)
            raise ModelHTTPError(400, "test", "private body")

        result = await self.run_step(model)
        self.assertEqual(result.error, "model_http_400")
        self.assertEqual(len(calls), 1)

    async def test_retry_respects_budget_and_cancellation(self):
        def unavailable(messages, info):
            raise ModelHTTPError(503, "test", "private body")

        with patch("noca_agent.executor.asyncio.sleep", new=AsyncMock()):
            result = await self.run_step(unavailable, request_budget=2)
        self.assertEqual(result.error, "model_request_budget_exhausted")
        self.assertEqual(result.model_requests, 2)

        cancel = asyncio.Event()

        def cancelled(messages, info):
            cancel.set()
            raise ModelHTTPError(503, "test", "private body")

        started = asyncio.get_running_loop().time()
        result = await self.run_step(cancelled, cancel=cancel)
        # Cancellation ends the backoff immediately rather than after the delay.
        self.assertLess(asyncio.get_running_loop().time() - started, 0.5)
        self.assertEqual(result.status, "interrupted")
        self.assertEqual(result.model_requests, 1)


class RetryPolicyTests(unittest.TestCase):
    def test_only_transient_errors_are_retried_within_bounds(self):
        policy = ModelRetryPolicy(retries=2, window_seconds=60)
        unavailable = ModelHTTPError(503, "test")
        self.assertIsNotNone(policy.delay(unavailable, 1, 0))
        self.assertIsNone(policy.delay(unavailable, 3, 0))
        self.assertIsNone(policy.delay(unavailable, 1, 59.5))
        self.assertIsNone(policy.delay(ModelHTTPError(400, "test"), 1, 0))
        # A 401 gets a couple of spaced-out retries, then fails.
        policy = ModelRetryPolicy(retries=5, window_seconds=600)
        self.assertGreaterEqual(policy.delay(ModelHTTPError(401, "test"), 1, 0), 15)
        self.assertIsNotNone(policy.delay(ModelHTTPError(401, "test"), 2, 0))
        self.assertIsNone(policy.delay(ModelHTTPError(401, "test"), 3, 0))
        policy = ModelRetryPolicy(retries=2, window_seconds=60)
        self.assertIsNone(policy.delay(RuntimeError(), 1, 0))
        self.assertIsNotNone(policy.delay(TimeoutError(), 1, 0))

    def test_filtered_retries_use_the_shared_bound(self):
        policy = ModelRetryPolicy(retries=1, window_seconds=60)
        self.assertTrue(policy.retry_filtered(1, 1, 0))
        self.assertFalse(policy.retry_filtered(2, 2, 0))  # The configured bound applies first.
        policy = ModelRetryPolicy(retries=5, window_seconds=60)
        self.assertTrue(policy.retry_filtered(2, 2, 0))
        self.assertFalse(policy.retry_filtered(3, 3, 0))  # Then the smaller filtered-retry cap.
        self.assertFalse(policy.retry_filtered(1, 1, 60))

    def test_retry_after_is_honored_inside_window(self):
        policy = ModelRetryPolicy(retries=3, window_seconds=60)
        self.assertGreaterEqual(policy.delay(ModelHTTPError(429, "test", headers={"retry-after": "20"}), 1, 0), 20)
        self.assertIsNone(policy.delay(ModelHTTPError(429, "test", headers={"retry-after": "90"}), 1, 0))

    def test_limits_configure_or_disable_retries(self):
        self.assertIsNone(ModelRetryPolicy.from_limits(Limits(model_retries=0)))
        self.assertEqual(ModelRetryPolicy.from_limits(Limits()).retries, 4)
        for field, value in (("model_retries", -1), ("tool_retries", 21), ("model_retry_seconds", 0)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                Limits(**{field: value})

    def test_effect_classification_defaults_to_mutating(self):
        self.assertTrue(read_only_call("computer", {"action": "screenshot"}))
        self.assertTrue(read_only_call("terminal", {"command": "read_file"}))
        self.assertFalse(read_only_call("terminal", {"command": "run"}))
        self.assertFalse(read_only_call("computer_action", {}))
        self.assertFalse(read_only_call("browser", {"command": "click"}))
        self.assertFalse(read_only_call("unknown_tool", {"command": "state"}))

    def test_reads_are_auto_approved_except_browser_session_starts(self):
        for tool, args in (("computer", {"action": "screenshot"}), ("accessibility", {"command": "snapshot"}),
                           ("transfer_status", {"transfer_id": "id"}), ("zoom_screenshot", {}), ("inspect_image", {}), ("recall_context", {}), ("wait", {}),
                           ("terminal", {"command": "read_file"}), ("local_file", {"command": "list"})):
            self.assertFalse(needs_approval(tool, args), tool)
        for tool, args in (("terminal", {"command": "run"}), ("computer_action", {}), ("local_file", {"command": "write"}),
                           ("transfer_artifact", {}), ("unknown_tool", {"command": "state"}),
                           # Any browser call can start a session and open a window.
                           ("browser", {"command": "state"}), ("browser", {"command": "click"})):
            self.assertTrue(needs_approval(tool, args), tool)


if __name__ == "__main__":
    unittest.main()
