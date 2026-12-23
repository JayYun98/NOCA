// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestOpenAITranslator_TranslateRequest(t *testing.T) {
	t.Setenv("TEST_KEY", "sk-test")

	translator := &OpenAITranslator{}

	provider := Provider{
		Type:      "openai",
		APIKeyEnv: "TEST_KEY",
	}
	route := Route{
		Provider: "my-openai",
		Model:    "gpt-4o",
		Timeout:  60,
	}

	input := map[string]any{
		"model":       "original-model",
		"temperature": 0.7,
		"messages": []map[string]string{
			{"role": "user", "content": "Hello"},
		},
	}
	inputJSON, err := json.Marshal(input)
	if err != nil {
		t.Fatalf("failed to marshal input: %v", err)
	}

	result, err := translator.TranslateRequest(inputJSON, route, provider, "/v1/chat/completions")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Check model rewrite
	var body map[string]any
	if err := json.Unmarshal(result.Body, &body); err != nil {
		t.Fatalf("failed to unmarshal result body: %v", err)
	}
	if body["model"] != "gpt-4o" {
		t.Errorf("model = %q, want %q", body["model"], "gpt-4o")
	}

	// Check temperature preserved
	if body["temperature"] != 0.7 {
		t.Errorf("temperature = %v, want 0.7", body["temperature"])
	}

	// Check URL construction
	wantURL := "https://api.openai.com/v1/chat/completions"
	if result.URL != wantURL {
		t.Errorf("URL = %q, want %q", result.URL, wantURL)
	}

	// Check Authorization header
	wantAuth := "Bearer sk-test"
	if result.Headers["Authorization"] != wantAuth {
		t.Errorf("Authorization = %q, want %q", result.Headers["Authorization"], wantAuth)
	}
}

func TestOpenAITranslator_TranslateRequest_ResponsesKeepsResponsesPath(t *testing.T) {
	t.Setenv("TEST_KEY", "sk-test")

	translator := &OpenAITranslator{}
	provider := Provider{
		Type:      "openai",
		APIKeyEnv: "TEST_KEY",
	}
	route := Route{
		Provider: "my-openai",
		Model:    "gpt-4o-responses",
		Timeout:  60,
	}

	input := map[string]any{
		"model":        "noca/general",
		"instructions": "Be brief.",
		"input":        "Hello",
		"stream":       true,
	}
	inputJSON, err := json.Marshal(input)
	if err != nil {
		t.Fatalf("failed to marshal input: %v", err)
	}

	result, err := translator.TranslateRequest(inputJSON, route, provider, "/v1/responses")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	wantURL := "https://api.openai.com/v1/responses"
	if result.URL != wantURL {
		t.Fatalf("URL = %q, want %q", result.URL, wantURL)
	}

	var body map[string]any
	if err := json.Unmarshal(result.Body, &body); err != nil {
		t.Fatalf("failed to unmarshal result body: %v", err)
	}
	if body["model"] != "gpt-4o-responses" {
		t.Fatalf("model = %q, want %q", body["model"], "gpt-4o-responses")
	}
	if body["input"] != "Hello" {
		t.Fatalf("input = %q, want original Responses input", body["input"])
	}
	if _, ok := body["messages"]; ok {
		t.Fatal("Responses request was translated into chat messages")
	}
}

func TestOpenAIRewritePreservesRoutingPayload(t *testing.T) {
	provider := Provider{Type: "openai"}
	body := []byte(`{"model":"alias","input":"hello"}`)
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatal(err)
	}
	got, err := translateInferenceRequest(&OpenAITranslator{}, body, payload, Route{Model: "target"}, provider, "/v1/responses")
	if err != nil || string(got.Body) != `{"input":"hello","model":"target"}` || payload["model"] != "alias" {
		t.Fatalf("request=%s, payload=%v, err=%v", got.Body, payload, err)
	}
}

func TestOpenAIProxyMatchesByteTranslator(t *testing.T) {
	t.Setenv("TEST_KEY", "test-key")
	const path = "/v1/chat/completions"
	const body = `{"model":"ignored","messages":[{"role":"user","content":"hello"}],"metadata":{"model":"nested"},"stream":true}`
	route := Route{Provider: "p", Model: "upstream"}
	provider := Provider{Type: "openai", APIKeyEnv: "TEST_KEY"}
	want, err := (&OpenAITranslator{}).TranslateRequest([]byte(body), route, provider, path)
	if err != nil {
		t.Fatal(err)
	}
	p := NewProxy(Config{
		Routes:     map[string]Route{"alias": route},
		Providers:  map[string]Provider{"p": provider},
		Guardrails: GuardrailsConfig{Enabled: true, URL: "https://check.invalid", TimeoutSeconds: 2},
	})
	var paths []string
	checkReply := `{"status":"passed","content":"hello"}`
	p.client.Transport = nvidiaTransport(func(r *http.Request) (*http.Response, error) {
		defer r.Body.Close()
		paths = append(paths, r.URL.Path)
		reply := "data: [DONE]\n\n"
		if r.URL.Path == "/v1/checks" {
			reply = checkReply
		} else {
			got, err := io.ReadAll(r.Body)
			if err != nil || !bytes.Equal(got, want.Body) || r.URL.String() != want.URL ||
				r.Header.Get("Authorization") != want.Headers["Authorization"] || r.Header.Get(contentTypeHeader) != jsonContentType {
				t.Errorf("unexpected upstream request: %s %s, err=%v", r.URL, got, err)
			}
		}
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(reply))}, nil
	})
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("X-Model-Id", "alias")
	w := httptest.NewRecorder()
	p.ServeHTTP(w, req)
	if strings.Join(paths, ",") != "/v1/checks,"+path || w.Code != 200 || !w.Flushed || w.Body.String() != "data: [DONE]\n\n" {
		t.Fatalf("paths=%v, status=%d, flushed=%v, body=%q", paths, w.Code, w.Flushed, w.Body.String())
	}

	paths = nil
	checkReply = `{"status":"blocked","content":"hello"}`
	w = postJSON(p, path, strings.Replace(body, "ignored", "alias", 1))
	if w.Code != http.StatusForbidden || strings.Join(paths, ",") != "/v1/checks" {
		t.Fatalf("blocked request: paths=%v, status=%d", paths, w.Code)
	}
}

func TestOpenAITranslator_TranslateResponse(t *testing.T) {
	translator := &OpenAITranslator{}

	original := []byte(`{"id":"chatcmpl-123","choices":[{"message":{"content":"Hi"}}]}`)
	got, err := translator.TranslateResponse(original)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !bytes.Equal(got, original) {
		t.Errorf("TranslateResponse changed the body:\ngot:  %s\nwant: %s", got, original)
	}
}

func TestOpenAITranslator_TranslateStream(t *testing.T) {
	translator := &OpenAITranslator{}

	payload := "data: {\"id\":\"1\"}\n\ndata: [DONE]\n\n"
	reader := strings.NewReader(payload)

	result := translator.TranslateStream(reader)
	got, err := io.ReadAll(result)
	if err != nil {
		t.Fatalf("unexpected error reading stream: %v", err)
	}
	if string(got) != payload {
		t.Errorf("TranslateStream changed the stream:\ngot:  %q\nwant: %q", got, payload)
	}
}
