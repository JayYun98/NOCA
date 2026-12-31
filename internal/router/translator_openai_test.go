// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"encoding/json"
	"io"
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

func TestOpenAITranslator_RequiresSingleObject(t *testing.T) {
	for _, body := range []string{"null", "{} {}", "{} trailing"} {
		_, err := (&OpenAITranslator{}).TranslateRequest([]byte(body), Route{}, Provider{Type: "local", BaseURL: "http://localhost"}, "/v1/chat/completions")
		if err == nil {
			t.Errorf("accepted invalid request %q", body)
		}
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
