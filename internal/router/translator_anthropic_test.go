// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bufio"
	"encoding/json"
	"io"
	"reflect"
	"strings"
	"testing"
)

// ─── Task 6: Request Translation ─────────────────────────────────────────────

func TestAnthropicTranslatorToolHistory(t *testing.T) {
	t.Setenv("TEST_ANTH_KEY", "test-key")
	input := []byte(`{"model":"alias","messages":[
		{"role":"user","content":"Read files"},
		{"role":"assistant","content":"Reading.","tool_calls":[
			{"id":"a","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.txt\"}"}},
			{"id":"b","type":"function","function":{"name":"read","arguments":"{\"path\":\"b.txt\"}"}}]},
		{"role":"tool","tool_call_id":"a","content":"first"},
		{"role":"tool","tool_call_id":"b","content":[{"type":"text","text":"second"}]},
		{"role":"assistant","content":null,"tool_calls":[
			{"id":"c","type":"function","function":{"name":"finish","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"c","content":"done"}
	]}`)
	translated, err := (&AnthropicTranslator{}).TranslateRequest(input, Route{Model: "claude-sonnet-5-5"},
		Provider{Type: "anthropic", APIKeyEnv: "TEST_ANTH_KEY"}, "/v1/chat/completions")
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(translated.Body, &got); err != nil {
		t.Fatal(err)
	}
	var want any
	if err := json.Unmarshal([]byte(`[
		{"role":"user","content":"Read files"},
		{"role":"assistant","content":[{"type":"text","text":"Reading."},
			{"type":"tool_use","id":"a","name":"read","input":{"path":"a.txt"}},
			{"type":"tool_use","id":"b","name":"read","input":{"path":"b.txt"}}]},
		{"role":"user","content":[
			{"type":"tool_result","tool_use_id":"a","content":"first"},
			{"type":"tool_result","tool_use_id":"b","content":[{"type":"text","text":"second"}]}]},
		{"role":"assistant","content":[{"type":"tool_use","id":"c","name":"finish","input":{}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":"done"}]}
	]`), &want); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got["messages"], want) {
		t.Fatalf("tool history translation mismatch: %s", translated.Body)
	}
}

func TestAnthropicTranslatorToolHistoryPreservesNumbers(t *testing.T) {
	t.Setenv("TEST_ANTH_KEY", "test-key")
	for _, value := range []string{
		`9007199254740993`,
		`18446744073709551615`,
		`-9007199254740993`,
		`0.12345678901234567890123456789`,
		`1.234567890123456789e+100`,
		`1e400`,
		`{"nested":[9007199254740993,0.1234567890123456789]}`,
	} {
		t.Run(value, func(t *testing.T) {
			checkToolHistoryNumber(t, value)
		})
	}
}

func checkToolHistoryNumber(t *testing.T, value string) {
	t.Helper()
	arguments := `{"value":` + value + `}`
	encoded, err := json.Marshal(arguments)
	if err != nil {
		t.Fatal(err)
	}
	body := []byte(`{"messages":[{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"lookup","arguments":` + string(encoded) + `}}]}]}`)
	got, err := (&AnthropicTranslator{}).TranslateRequest(body, Route{Model: "claude-sonnet-5-5"},
		Provider{Type: "anthropic", APIKeyEnv: "TEST_ANTH_KEY"}, "/v1/chat/completions")
	if err != nil {
		t.Fatal(err)
	}
	var result struct {
		Messages []struct {
			Content []struct{ Input json.RawMessage }
		}
	}
	if err := json.Unmarshal(got.Body, &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Messages) != 1 || len(result.Messages[0].Content) != 1 {
		t.Fatalf("missing tool input: %s", got.Body)
	}
	if actual := string(result.Messages[0].Content[0].Input); actual != arguments {
		t.Fatalf("numeric arguments changed: got %s, want %s", actual, arguments)
	}
}

func TestAnthropicTranslatorToolHistoryRejectsTrailingJSON(t *testing.T) {
	for _, arguments := range []string{`{} {}`, `{} null`, `{} trailing`, `{"value":NaN}`} {
		t.Run(arguments, func(t *testing.T) {
			encoded, err := json.Marshal(arguments)
			if err != nil {
				t.Fatal(err)
			}
			body := []byte(`{"messages":[{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"lookup","arguments":` + string(encoded) + `}}]}]}`)
			_, err = (&AnthropicTranslator{}).TranslateRequest(body, Route{}, Provider{}, "/v1/chat/completions")
			if err == nil || !strings.Contains(err.Error(), "JSON object arguments") {
				t.Fatalf("expected argument validation error, got %v", err)
			}
		})
	}
}

func TestAnthropicTranslatorRejectsMalformedToolHistory(t *testing.T) {
	for _, message := range []string{
		`{"role":"tool","content":"missing id"}`,
		`{"role":"assistant","tool_calls":{}}`,
		`{"role":"user","tool_calls":[]}`,
		`{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"broken"}}]}`,
		`{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"null"}}]}`,
		`{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"[]"}}]}`,
		`{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"read","arguments":"{}"}}]}`,
	} {
		_, err := (&AnthropicTranslator{}).TranslateRequest([]byte(`{"messages":[`+message+`]}`), Route{}, Provider{}, "/v1/chat/completions")
		if err == nil || !strings.HasPrefix(err.Error(), "anthropic translator:") {
			t.Fatalf("invalid tool history was not rejected: %s: %v", message, err)
		}
	}
}

func TestAnthropicTranslator_TranslateRequest_Basic(t *testing.T) {
	t.Setenv("TEST_ANTH_KEY", "sk-ant-test")

	translator := &AnthropicTranslator{}
	provider := Provider{Type: "anthropic", APIKeyEnv: "TEST_ANTH_KEY"}
	route := Route{Provider: "anth", Model: "claude-3-5-sonnet-20241022", Timeout: 60}

	input := map[string]any{
		"model": "original-model",
		"messages": []map[string]any{
			{"role": "system", "content": "You are helpful."},
			{"role": "user", "content": "Hello"},
		},
		"max_tokens": 100,
	}
	inputJSON, _ := json.Marshal(input)

	result, err := translator.TranslateRequest(inputJSON, route, provider, "/v1/chat/completions")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// URL must always be baseURL + /v1/messages
	wantURL := "https://api.anthropic.com/v1/messages"
	if result.URL != wantURL {
		t.Errorf("URL = %q, want %q", result.URL, wantURL)
	}

	// x-api-key header set, Authorization absent
	if result.Headers["x-api-key"] != "sk-ant-test" {
		t.Errorf("x-api-key = %q, want %q", result.Headers["x-api-key"], "sk-ant-test")
	}
	if _, ok := result.Headers["Authorization"]; ok {
		t.Error("Authorization header should not be set for Anthropic")
	}
	if result.Headers["anthropic-version"] != "2023-06-01" {
		t.Errorf("anthropic-version = %q, want %q", result.Headers["anthropic-version"], "2023-06-01")
	}
	if result.Headers["Content-Type"] != "application/json" {
		t.Errorf("Content-Type = %q, want %q", result.Headers["Content-Type"], "application/json")
	}

	var body map[string]any
	if err := json.Unmarshal(result.Body, &body); err != nil {
		t.Fatalf("unmarshal result body: %v", err)
	}

	// Model rewritten
	if body["model"] != "claude-3-5-sonnet-20241022" {
		t.Errorf("model = %q, want %q", body["model"], "claude-3-5-sonnet-20241022")
	}

	// System extracted
	if body["system"] != "You are helpful." {
		t.Errorf("system = %q, want %q", body["system"], "You are helpful.")
	}

	// Messages array should contain only non-system messages
	msgs := body["messages"].([]any)
	if len(msgs) != 1 {
		t.Fatalf("messages len = %d, want 1", len(msgs))
	}
	msg := msgs[0].(map[string]any)
	if msg["role"] != "user" {
		t.Errorf("messages[0].role = %q, want %q", msg["role"], "user")
	}
}

func TestAnthropicTranslator_TranslateRequest_PreservesStructuredSystemContent(t *testing.T) {
	t.Setenv("TEST_ANTH_KEY", "sk-ant-test")
	input := map[string]any{
		"messages": []map[string]any{
			{"role": "system", "content": []any{map[string]any{"type": "text", "text": "structured"}}},
			{"role": "user", "content": "Hello"},
		},
		"response_format": map[string]any{"type": "json_object"},
	}
	body, err := json.Marshal(input)
	if err != nil {
		t.Fatal(err)
	}
	result, err := (&AnthropicTranslator{}).TranslateRequest(body, Route{Model: "claude"}, Provider{Type: "anthropic", APIKeyEnv: "TEST_ANTH_KEY"}, "/v1/chat/completions")
	if err != nil {
		t.Fatalf("TranslateRequest() error = %v", err)
	}
	var translated map[string]any
	if err := json.Unmarshal(result.Body, &translated); err != nil {
		t.Fatal(err)
	}
	system, ok := translated["system"].([]any)
	if !ok || len(system) != 2 {
		t.Fatalf("system = %#v, want instructions and JSON hint blocks", translated["system"])
	}
	block, ok := system[0].(map[string]any)
	if !ok || block["type"] != "text" || block["text"] != "structured" {
		t.Fatalf("system block = %#v", system[0])
	}
	hint, ok := system[1].(map[string]any)
	hintText, textOK := hint["text"].(string)
	if !ok || hint["type"] != "text" || !textOK || !strings.Contains(hintText, "valid JSON only") {
		t.Fatalf("JSON hint block = %#v", system[1])
	}
}

func TestAnthropicTranslator_TranslateRequest_StopSequences(t *testing.T) {
	t.Setenv("TEST_ANTH_KEY", "sk-ant-test")

	translator := &AnthropicTranslator{}
	provider := Provider{Type: "anthropic", APIKeyEnv: "TEST_ANTH_KEY"}
	route := Route{Provider: "anth", Model: "claude-3-haiku-20240307", Timeout: 60}

	input := map[string]any{
		"model":      "x",
		"messages":   []map[string]any{{"role": "user", "content": "hi"}},
		"max_tokens": 50,
		"stop":       []string{"END", "STOP"},
	}
	inputJSON, _ := json.Marshal(input)

	result, err := translator.TranslateRequest(inputJSON, route, provider, "/v1/chat/completions")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	var body map[string]any
	if err := json.Unmarshal(result.Body, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	// stop renamed to stop_sequences
	if _, ok := body["stop"]; ok {
		t.Error("field 'stop' should be removed and renamed to 'stop_sequences'")
	}
	seq, ok := body["stop_sequences"]
	if !ok {
		t.Fatal("stop_sequences field missing")
	}
	seqSlice := seq.([]any)
	if len(seqSlice) != 2 {
		t.Errorf("stop_sequences len = %d, want 2", len(seqSlice))
	}
}

func TestAnthropicTranslator_TranslateRequest_RejectsMultipleCompletions(t *testing.T) {
	t.Setenv("TEST_ANTH_KEY", "sk-ant-test")

	translator := &AnthropicTranslator{}
	provider := Provider{Type: "anthropic", APIKeyEnv: "TEST_ANTH_KEY"}
	route := Route{Provider: "anth", Model: "claude-3-haiku-20240307", Timeout: 60}

	input := map[string]any{
		"model":      "x",
		"messages":   []map[string]any{{"role": "user", "content": "hi"}},
		"max_tokens": 50,
		"n":          2,
	}
	inputJSON, _ := json.Marshal(input)

	_, err := translator.TranslateRequest(inputJSON, route, provider, "/v1/chat/completions")
	if err == nil {
		t.Fatal("expected error for n > 1, got nil")
	}
}

func TestAnthropicTranslator_TranslateRequest_Tools(t *testing.T) {
	t.Setenv("TEST_ANTH_KEY", "sk-ant-test")

	translator := &AnthropicTranslator{}
	provider := Provider{Type: "anthropic", APIKeyEnv: "TEST_ANTH_KEY"}
	route := Route{Provider: "anth", Model: "claude-3-5-sonnet-20241022", Timeout: 60}

	input := map[string]any{
		"model":      "x",
		"messages":   []map[string]any{{"role": "user", "content": "hi"}},
		"max_tokens": 50,
		"tools": []map[string]any{
			{
				"type": "function",
				"function": map[string]any{
					"name":        "get_weather",
					"description": "Get the weather",
					"parameters": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"location": map[string]any{"type": "string"},
						},
						"required": []string{"location"},
					},
				},
			},
		},
	}
	inputJSON, _ := json.Marshal(input)

	result, err := translator.TranslateRequest(inputJSON, route, provider, "/v1/chat/completions")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	var body map[string]any
	if err := json.Unmarshal(result.Body, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	tools, ok := body["tools"].([]any)
	if !ok || len(tools) != 1 {
		t.Fatalf("expected tools to be a slice of length 1")
	}
	tool := tools[0].(map[string]any)

	// Anthropic format: name at top level, input_schema instead of parameters
	if tool["name"] != "get_weather" {
		t.Errorf("tool.name = %q, want %q", tool["name"], "get_weather")
	}
	if _, ok := tool["input_schema"]; !ok {
		t.Error("tool.input_schema missing")
	}
	// No "type":"function" wrapper, no "function" sub-object
	if _, ok := tool["function"]; ok {
		t.Error("tool.function should be removed in Anthropic format")
	}
	if _, ok := tool["type"]; ok {
		// Anthropic tools don't have a top-level "type" field
		t.Error("tool.type should not be present in Anthropic format")
	}
}

func TestAnthropicTranslator_TranslateRequest_RemovesUnsupportedFields(t *testing.T) {
	t.Setenv("TEST_ANTH_KEY", "sk-ant-test")

	translator := &AnthropicTranslator{}
	provider := Provider{Type: "anthropic", APIKeyEnv: "TEST_ANTH_KEY"}
	route := Route{Provider: "anth", Model: "claude-3-haiku-20240307", Timeout: 60}

	input := map[string]any{
		"model":             "x",
		"messages":          []map[string]any{{"role": "user", "content": "hi"}},
		"max_tokens":        50,
		"frequency_penalty": 0.5,
		"presence_penalty":  0.3,
		"logprobs":          true,
		"top_logprobs":      5,
		"response_format":   map[string]any{"type": "json_object"},
	}
	inputJSON, _ := json.Marshal(input)

	result, err := translator.TranslateRequest(inputJSON, route, provider, "/v1/chat/completions")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	var body map[string]any
	if err := json.Unmarshal(result.Body, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	for _, field := range []string{"frequency_penalty", "presence_penalty", "logprobs", "top_logprobs", "response_format"} {
		if _, ok := body[field]; ok {
			t.Errorf("field %q should be removed but is present", field)
		}
	}
}

// ─── Task 7: Response Translation ────────────────────────────────────────────

func TestAnthropicTranslator_TranslateResponse_Basic(t *testing.T) {
	translator := &AnthropicTranslator{}

	anthropicResp := map[string]any{
		"id":    "msg_123",
		"type":  "message",
		"model": "claude-sonnet-5-5",
		"content": []any{
			map[string]any{"type": "text", "text": "Hello there!"},
		},
		"stop_reason": "end_turn",
		"usage": map[string]any{
			"input_tokens":  10.0,
			"output_tokens": 5.0,
		},
	}
	respJSON, _ := json.Marshal(anthropicResp)

	out, err := translator.TranslateResponse(respJSON)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}

	choices, ok := body["choices"].([]any)
	if body["model"] != "claude-sonnet-5-5" || body["created"] != float64(0) {
		t.Fatalf("missing Chat response metadata: %v", body)
	}
	if !ok || len(choices) == 0 {
		t.Fatal("choices missing or empty")
	}
	choice := choices[0].(map[string]any)

	msg := choice["message"].(map[string]any)
	if msg["content"] != "Hello there!" {
		t.Errorf("content = %q, want %q", msg["content"], "Hello there!")
	}

	if choice["finish_reason"] != "stop" {
		t.Errorf("finish_reason = %q, want %q", choice["finish_reason"], "stop")
	}

	usage := body["usage"].(map[string]any)
	if usage["prompt_tokens"] != 10.0 {
		t.Errorf("prompt_tokens = %v, want 10", usage["prompt_tokens"])
	}
	if usage["completion_tokens"] != 5.0 {
		t.Errorf("completion_tokens = %v, want 5", usage["completion_tokens"])
	}
	if usage["total_tokens"] != 15.0 {
		t.Errorf("total_tokens = %v, want 15", usage["total_tokens"])
	}
}

func TestAnthropicTranslator_TranslateResponse_ToolUse(t *testing.T) {
	translator := &AnthropicTranslator{}

	inputArg := map[string]any{"location": "NYC"}
	inputArgJSON, _ := json.Marshal(inputArg)

	anthropicResp := map[string]any{
		"id":   "msg_456",
		"type": "message",
		"content": []any{
			map[string]any{
				"type":  "tool_use",
				"id":    "tool_abc",
				"name":  "get_weather",
				"input": inputArg,
			},
		},
		"stop_reason": "tool_use",
		"usage": map[string]any{
			"input_tokens":  20.0,
			"output_tokens": 8.0,
		},
	}
	respJSON, _ := json.Marshal(anthropicResp)

	out, err := translator.TranslateResponse(respJSON)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	choices := body["choices"].([]any)
	choice := choices[0].(map[string]any)

	if choice["finish_reason"] != "tool_calls" {
		t.Errorf("finish_reason = %q, want %q", choice["finish_reason"], "tool_calls")
	}

	msg := choice["message"].(map[string]any)
	toolCalls, ok := msg["tool_calls"].([]any)
	if !ok || len(toolCalls) == 0 {
		t.Fatal("tool_calls missing or empty")
	}

	tc := toolCalls[0].(map[string]any)
	if tc["id"] != "tool_abc" {
		t.Errorf("tool_call.id = %q, want %q", tc["id"], "tool_abc")
	}
	if tc["type"] != "function" {
		t.Errorf("tool_call.type = %q, want %q", tc["type"], "function")
	}

	fn := tc["function"].(map[string]any)
	if fn["name"] != "get_weather" {
		t.Errorf("function.name = %q, want %q", fn["name"], "get_weather")
	}

	// arguments must be a JSON string
	argsStr, ok := fn["arguments"].(string)
	if !ok {
		t.Fatalf("function.arguments should be a string, got %T", fn["arguments"])
	}
	var argsMap map[string]any
	if err := json.Unmarshal([]byte(argsStr), &argsMap); err != nil {
		t.Fatalf("arguments is not valid JSON: %v", err)
	}
	_ = inputArgJSON // just to confirm the variable usage
	if argsMap["location"] != "NYC" {
		t.Errorf("arguments.location = %q, want %q", argsMap["location"], "NYC")
	}
}

func TestAnthropicTranslator_TranslateResponse_LargeToolArguments(t *testing.T) {
	input := []byte(`{"stop_reason":"tool_use","content":[
		{"type":"tool_use","id":"id","name":"pick","input":{"targets":[9007199254740992,9007199254740993]}}
	],"usage":{"input_tokens":10,"output_tokens":2}}`)
	translator := &AnthropicTranslator{}
	out, err := translator.TranslateResponse(input)
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	choice := body["choices"].([]any)[0].(map[string]any)
	message := choice["message"].(map[string]any)
	call := message["tool_calls"].([]any)[0].(map[string]any)
	args := call["function"].(map[string]any)["arguments"].(string)
	var parsed struct{ Targets []int64 }
	if err := json.Unmarshal([]byte(args), &parsed); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(parsed.Targets, []int64{9007199254740992, 9007199254740993}) {
		t.Errorf("wrong tool arguments: %s", args)
	}
	usage := body["usage"].(map[string]any)
	if usage["prompt_tokens"] != 10.0 || usage["completion_tokens"] != 2.0 || usage["total_tokens"] != 12.0 {
		t.Errorf("wrong usage: %v", usage)
	}
}

func TestAnthropicTranslator_TranslateResponse_RejectsTrailingJSON(t *testing.T) {
	if _, err := (&AnthropicTranslator{}).TranslateResponse([]byte(`{"content":[]} {}`)); err == nil {
		t.Fatal("accepted a second response object")
	}
}

func TestAnthropicTranslator_StopReasonMapping(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"end_turn", "stop"},
		{"stop_sequence", "stop"},
		{"max_tokens", "length"},
		{"tool_use", "tool_calls"},
	}
	for _, c := range cases {
		got := mapStopReason(c.in)
		if got != c.want {
			t.Errorf("mapStopReason(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

// ─── Task 8: Streaming Translation ───────────────────────────────────────────

func TestAnthropicTranslator_TranslateStream(t *testing.T) {
	translator := &AnthropicTranslator{}
	result := translator.TranslateStream(strings.NewReader(anthropicTextResponseSSE()))
	out, err := io.ReadAll(result)
	if err != nil {
		t.Fatalf("read stream: %v", err)
	}
	output := string(out)
	assertTranslatedTextOutput(t, output)
	chunks := parseTranslatedChunks(t, output)
	assertFirstAssistantChunk(t, chunks)
	assertFinishReasonChunk(t, chunks)
}

func anthropicTextResponseSSE() string {
	return strings.Join([]string{
		"event: message_start",
		`data: {"type":"message_start","message":{"id":"msg_1","role":"assistant","content":[],"stop_reason":null,"usage":{"input_tokens":10,"output_tokens":0}}}`,
		"",
		"event: content_block_start",
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		"",
		"event: content_block_delta",
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}`,
		"",
		"event: content_block_delta",
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" world"}}`,
		"",
		"event: content_block_stop",
		`data: {"type":"content_block_stop","index":0}`,
		"",
		"event: message_delta",
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`,
		"",
		"event: message_stop",
		`data: {"type":"message_stop"}`,
		"",
	}, "\n")
}

func assertTranslatedTextOutput(t *testing.T, output string) {
	t.Helper()
	if !strings.Contains(output, "Hello") {
		t.Error("output should contain 'Hello'")
	}
	if !strings.Contains(output, " world") {
		t.Error("output should contain ' world'")
	}

	// Should end with [DONE]
	if !strings.Contains(output, "[DONE]") {
		t.Error("output should contain [DONE]")
	}
}

func parseTranslatedChunks(t *testing.T, output string) []map[string]any {
	t.Helper()
	scanner := bufio.NewScanner(strings.NewReader(output))
	var chunks []map[string]any
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "data: ") {
			data := strings.TrimPrefix(line, "data: ")
			if data == "[DONE]" {
				continue
			}
			var chunk map[string]any
			if err := json.Unmarshal([]byte(data), &chunk); err != nil {
				t.Fatalf("invalid chunk JSON: %v\ndata: %s", err, data)
			}
			chunks = append(chunks, chunk)
		}
	}

	if len(chunks) == 0 {
		t.Fatal("no chunks produced")
	}
	return chunks
}

func assertFirstAssistantChunk(t *testing.T, chunks []map[string]any) {
	t.Helper()
	first := chunks[0]
	firstChoices, ok := first["choices"].([]any)
	if !ok || len(firstChoices) == 0 {
		t.Fatalf("first chunk missing choices: %v", first)
	}
	firstChoice := firstChoices[0].(map[string]any)
	delta, ok := firstChoice["delta"].(map[string]any)
	if !ok {
		t.Fatalf("first chunk missing delta: %v", first)
	}
	if delta["role"] != "assistant" {
		t.Errorf("first chunk delta.role = %q, want %q", delta["role"], "assistant")
	}
}

func assertFinishReasonChunk(t *testing.T, chunks []map[string]any) {
	t.Helper()
	var foundFinish bool
	for _, ch := range chunks {
		if ch["choices"] != nil {
			choices := ch["choices"].([]any)
			for _, c := range choices {
				cm := c.(map[string]any)
				if cm["finish_reason"] != nil && cm["finish_reason"] != "" {
					foundFinish = true
				}
			}
		}
	}
	if !foundFinish {
		t.Error("no chunk with finish_reason found")
	}
}

func TestAnthropicTranslator_TranslateStream_ToolUse(t *testing.T) {
	translator := &AnthropicTranslator{}

	anthropicSSE := strings.Join([]string{
		"event: message_start",
		`data: {"type":"message_start","message":{"id":"msg_2","role":"assistant","content":[],"stop_reason":null}}`,
		"",
		"event: content_block_start",
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tool_xyz","name":"get_weather","input":{}}}`,
		"",
		"event: content_block_delta",
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"location\":"}}`,
		"",
		"event: content_block_delta",
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"NYC\"}"}}`,
		"",
		"event: content_block_stop",
		`data: {"type":"content_block_stop","index":0}`,
		"",
		"event: message_delta",
		`data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}`,
		"",
		"event: message_stop",
		`data: {"type":"message_stop"}`,
		"",
	}, "\n")

	reader := strings.NewReader(anthropicSSE)
	result := translator.TranslateStream(reader)

	out, err := io.ReadAll(result)
	if err != nil {
		t.Fatalf("read stream: %v", err)
	}

	output := string(out)

	// Should contain tool call name and id
	if !strings.Contains(output, "get_weather") {
		t.Error("output should contain tool name 'get_weather'")
	}
	if !strings.Contains(output, "tool_xyz") {
		t.Error("output should contain tool id 'tool_xyz'")
	}
	if !strings.Contains(output, "[DONE]") {
		t.Error("output should contain [DONE]")
	}
}

func TestParseDataURI(t *testing.T) {
	tests := []struct {
		name      string
		uri       string
		wantMedia string
		wantData  string
		wantOK    bool
	}{
		{
			name:      "png",
			uri:       "data:image/png;base64,iVBORw0KGgo=",
			wantMedia: "image/png",
			wantData:  "iVBORw0KGgo=",
			wantOK:    true,
		},
		{
			name:      "jpeg",
			uri:       "data:image/jpeg;base64,/9j/4AAQ",
			wantMedia: "image/jpeg",
			wantData:  "/9j/4AAQ",
			wantOK:    true,
		},
		{
			name:   "url not data uri",
			uri:    "https://example.com/image.png",
			wantOK: false,
		},
		{
			name:   "no base64 marker",
			uri:    "data:image/png,rawdata",
			wantOK: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			media, data, ok := parseDataURI(tt.uri)
			if ok != tt.wantOK {
				t.Fatalf("ok = %v, want %v", ok, tt.wantOK)
			}
			if !ok {
				return
			}
			if media != tt.wantMedia {
				t.Errorf("mediaType = %q, want %q", media, tt.wantMedia)
			}
			if data != tt.wantData {
				t.Errorf("data = %q, want %q", data, tt.wantData)
			}
		})
	}
}

func TestAnthropicTranslator_TranslateRequest_Multimodal(t *testing.T) {
	tr := &AnthropicTranslator{}
	body := []byte(`{
		"model": "noca/vision",
		"messages": [
			{
				"role": "user",
				"content": [
					{"type": "text", "text": "What is this?"},
					{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
				]
			}
		],
		"max_tokens": 1024
	}`)
	route := Route{Provider: "anth", Model: "claude-sonnet-4-20250514"}
	provider := Provider{Type: "anthropic", APIKeyEnv: "TEST_MULTI_KEY"}
	t.Setenv("TEST_MULTI_KEY", "sk-ant-test")

	result, err := tr.TranslateRequest(body, route, provider, "/v1/chat/completions")
	if err != nil {
		t.Fatalf("TranslateRequest() error: %v", err)
	}

	var parsed map[string]any
	if err := json.Unmarshal(result.Body, &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	messages := parsed["messages"].([]any)
	msg := messages[0].(map[string]any)
	contentArr := msg["content"].([]any)

	if len(contentArr) != 2 {
		t.Fatalf("expected 2 content blocks, got %d", len(contentArr))
	}

	// First block: text (unchanged)
	textBlock := contentArr[0].(map[string]any)
	if textBlock["type"] != "text" {
		t.Errorf("first block type = %v, want text", textBlock["type"])
	}

	// Second block: converted from image_url to Anthropic image format
	imgBlock := contentArr[1].(map[string]any)
	if imgBlock["type"] != "image" {
		t.Errorf("image block type = %v, want 'image'", imgBlock["type"])
	}

	source, ok := imgBlock["source"].(map[string]any)
	if !ok {
		t.Fatal("image block missing 'source' field")
	}
	if source["type"] != "base64" {
		t.Errorf("source.type = %v, want 'base64'", source["type"])
	}
	if source["media_type"] != "image/png" {
		t.Errorf("source.media_type = %v, want 'image/png'", source["media_type"])
	}
	if source["data"] != "iVBORw0KGgo=" {
		t.Errorf("source.data = %v, want 'iVBORw0KGgo='", source["data"])
	}

	// Should NOT have image_url field
	if imgBlock["image_url"] != nil {
		t.Error("converted block should not have 'image_url' field")
	}
}

func TestAnthropicTranslator_ToolChoice(t *testing.T) {
	t.Setenv("TEST_ANTH_KEY", "test-key")
	for _, tt := range []struct {
		name      string
		fields    string
		want      string
		wantError bool
	}{
		{"omitted", `{}`, `null`, false},
		{"null", `{"tool_choice":null}`, `null`, false},
		{"auto", `{"tool_choice":"auto"}`, `{"type":"auto"}`, false},
		{"required", `{"tool_choice":"required"}`, `{"type":"any"}`, false},
		{"none", `{"tool_choice":"none"}`, `{"type":"none"}`, false},
		{"named", `{"tool_choice":{"type":"function","function":{"name":"propose_plan"}}}`, `{"type":"tool","name":"propose_plan"}`, false},
		{"sequential required", `{"tool_choice":"required","parallel_tool_calls":false}`, `{"type":"any","disable_parallel_tool_use":true}`, false},
		{"parallel auto", `{"tool_choice":"auto","parallel_tool_calls":true}`, `{"type":"auto","disable_parallel_tool_use":false}`, false},
		{"sequential default", `{"parallel_tool_calls":false}`, `{"type":"auto","disable_parallel_tool_use":true}`, false},
		{"sequential named", `{"tool_choice":{"type":"function","function":{"name":"propose_plan"}},"parallel_tool_calls":false}`, `{"type":"tool","name":"propose_plan","disable_parallel_tool_use":true}`, false},
		{"none ignores parallelism", `{"tool_choice":"none","parallel_tool_calls":false}`, `{"type":"none"}`, false},
		{"no tools", `{"tools":[],"parallel_tool_calls":false}`, `null`, false},
		{"unknown choice", `{"tool_choice":"sometimes"}`, `null`, true},
		{"invalid choice type", `{"tool_choice":true}`, `null`, true},
		{"invalid object", `{"tool_choice":{}}`, `null`, true},
		{"missing name", `{"tool_choice":{"type":"function","function":{}}}`, `null`, true},
		{"empty name", `{"tool_choice":{"type":"function","function":{"name":" "}}}`, `null`, true},
		{"invalid parallelism", `{"parallel_tool_calls":"false"}`, `null`, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			checkAnthropicToolChoice(t, tt.fields, tt.want, tt.wantError)
		})
	}
}

func checkAnthropicToolChoice(t *testing.T, fields, expected string, wantError bool) {
	t.Helper()
	payload := map[string]any{
		"messages": []any{map[string]any{"role": "user", "content": "Make a plan"}},
		"tools": []any{map[string]any{"type": "function", "function": map[string]any{
			"name": "propose_plan", "parameters": map[string]any{"type": "object"},
		}}},
	}
	if err := json.Unmarshal([]byte(fields), &payload); err != nil {
		t.Fatal(err)
	}
	body, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	result, err := (&AnthropicTranslator{}).TranslateRequest(body, Route{Model: "claude-sonnet-5-5"}, Provider{Type: "anthropic", APIKeyEnv: "TEST_ANTH_KEY"}, "/v1/chat/completions")
	if wantError {
		if err == nil {
			t.Fatal("expected invalid tool choice request to be rejected")
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(result.Body, &got); err != nil {
		t.Fatal(err)
	}
	var want any
	if err := json.Unmarshal([]byte(expected), &want); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got["tool_choice"], want) {
		t.Fatalf("tool_choice = %#v, want %#v", got["tool_choice"], want)
	}
	if _, ok := got["parallel_tool_calls"]; ok {
		t.Fatal("OpenAI parallel_tool_calls leaked upstream")
	}
	if want == nil {
		if _, ok := got["tool_choice"]; ok {
			t.Fatal("unnecessary tool_choice sent upstream")
		}
	}
}
