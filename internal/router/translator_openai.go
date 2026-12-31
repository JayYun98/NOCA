// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package router

import (
	"encoding/json"
	"fmt"
	"io"
)

type OpenAITranslator struct{}

func (t *OpenAITranslator) TranslateRequest(body []byte, route Route, provider Provider, path string) (TranslatedRequest, error) {
	payload, err := decodeRequestObject(body)
	if err != nil {
		return TranslatedRequest{}, fmt.Errorf("openai translator: unmarshal request body: %w", err)
	}

	// Rewrite the model field to the route's model.
	payload["model"] = route.Model

	rewritten, err := json.Marshal(payload)
	if err != nil {
		return TranslatedRequest{}, fmt.Errorf("openai translator: marshal rewritten body: %w", err)
	}

	baseURL, err := ResolveBaseURL(provider)
	if err != nil {
		return TranslatedRequest{}, fmt.Errorf("openai translator: resolve base URL: %w", err)
	}

	apiKey, err := ResolveAPIKey(provider)
	if err != nil {
		return TranslatedRequest{}, fmt.Errorf("openai translator: resolve API key: %w", err)
	}

	headers := map[string]string{}
	if apiKey != "" {
		headers["Authorization"] = "Bearer " + apiKey
	}

	return TranslatedRequest{
		Body:    rewritten,
		URL:     baseURL + path,
		Headers: headers,
	}, nil
}

func (t *OpenAITranslator) TranslateResponse(body []byte) ([]byte, error) {
	return body, nil
}

func (t *OpenAITranslator) TranslateStream(reader io.Reader) io.Reader {
	return reader
}
