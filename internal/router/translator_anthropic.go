// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// AnthropicTranslator converts between OpenAI-compatible and Anthropic API formats.
type AnthropicTranslator struct{ includeUsage bool }

// ─── Task 6: Request Translation ─────────────────────────────────────────────

func (t *AnthropicTranslator) TranslateRequest(body []byte, route Route, provider Provider, path string) (TranslatedRequest, error) {
	if path != "/v1/chat/completions" {
		return TranslatedRequest{}, fmt.Errorf("anthropic translator: %s is not supported; use /v1/chat/completions", path)
	}
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		return TranslatedRequest{}, fmt.Errorf("anthropic translator: unmarshal request: %w", err)
	}

	if err := validateAnthropicCompletionCount(payload); err != nil {
		return TranslatedRequest{}, err
	}

	payload["model"] = route.Model
	if err := extractAnthropicSystemMessages(payload); err != nil {
		return TranslatedRequest{}, err
	}
	if err := convertAnthropicMessageContent(payload); err != nil {
		return TranslatedRequest{}, err
	}
	renameAnthropicStopSequences(payload)
	convertAnthropicTools(payload)
	if err := convertAnthropicToolChoice(payload); err != nil {
		return TranslatedRequest{}, err
	}
	applyAnthropicJSONResponseHint(payload)
	delete(payload, "n")
	removeUnsupportedAnthropicFields(payload)

	// Build URL: always baseURL + /v1/messages
	baseURL, err := ResolveBaseURL(provider)
	if err != nil {
		return TranslatedRequest{}, fmt.Errorf("anthropic translator: resolve base URL: %w", err)
	}

	apiKey, err := ResolveAPIKey(provider)
	if err != nil {
		return TranslatedRequest{}, fmt.Errorf("anthropic translator: resolve API key: %w", err)
	}

	rewritten, err := json.Marshal(payload)
	if err != nil {
		return TranslatedRequest{}, fmt.Errorf("anthropic translator: marshal rewritten body: %w", err)
	}

	return TranslatedRequest{
		Body:    rewritten,
		URL:     baseURL + "/v1/messages",
		Headers: anthropicRequestHeaders(apiKey),
	}, nil
}

func validateAnthropicCompletionCount(payload map[string]any) error {
	n, ok := payload["n"].(float64)
	if ok && n > 1 {
		return fmt.Errorf("anthropic translator: n > 1 is not supported")
	}
	return nil
}

func extractAnthropicSystemMessages(payload map[string]any) error {
	msgs, ok := payload["messages"].([]any)
	if !ok {
		return nil
	}

	var systemParts []any
	var rest []any
	hasStructuredContent := false
	for _, item := range msgs {
		msg, ok := item.(map[string]any)
		if !ok {
			rest = append(rest, item)
			continue
		}
		if msg["role"] != "system" {
			rest = append(rest, item)
			continue
		}
		switch content := msg["content"].(type) {
		case string:
			systemParts = append(systemParts, content)
		case []any:
			hasStructuredContent = true
			systemParts = append(systemParts, convertAnthropicContentBlocks(content)...)
		default:
			return fmt.Errorf("anthropic translator: unsupported system message content type %T", content)
		}
	}
	if len(systemParts) > 0 {
		payload["system"] = anthropicSystemContent(systemParts, hasStructuredContent)
	}
	payload["messages"] = rest
	return nil
}

func anthropicSystemContent(parts []any, structured bool) any {
	if !structured {
		text := make([]string, len(parts))
		for i, part := range parts {
			text[i], _ = part.(string)
		}
		return strings.Join(text, "\n")
	}
	blocks := make([]any, 0, len(parts))
	for _, part := range parts {
		if text, ok := part.(string); ok {
			blocks = append(blocks, map[string]any{"type": "text", "text": text})
			continue
		}
		blocks = append(blocks, part)
	}
	return blocks
}

func convertAnthropicMessageContent(payload map[string]any) error {
	msgs, ok := payload["messages"].([]any)
	if !ok {
		return nil
	}
	converted := make([]any, 0, len(msgs))
	for _, item := range msgs {
		msg, ok := item.(map[string]any)
		if !ok {
			converted = append(converted, item)
			continue
		}
		if content, ok := msg["content"].([]any); ok {
			msg["content"] = convertAnthropicContentBlocks(content)
		}
		if msg["role"] == "tool" {
			var err error
			converted, err = appendAnthropicToolResult(converted, msg)
			if err != nil {
				return err
			}
			continue
		}
		if err := convertAnthropicToolCalls(msg); err != nil {
			return err
		}

		delete(msg, "tool_calls")
		converted = append(converted, msg)
	}
	payload["messages"] = converted
	return nil
}

func appendAnthropicToolResult(messages []any, msg map[string]any) ([]any, error) {
	id, _ := msg["tool_call_id"].(string)
	if strings.TrimSpace(id) == "" {
		return nil, fmt.Errorf("anthropic translator: tool result requires tool_call_id")
	}
	block := map[string]any{"type": "tool_result", "tool_use_id": id, "content": msg["content"]}
	if len(messages) > 0 && appendParallelToolResult(messages[len(messages)-1], block) {
		return messages, nil
	}
	return append(messages, map[string]any{"role": "user", "content": []any{block}}), nil
}

func appendParallelToolResult(previous any, block map[string]any) bool {
	last, _ := previous.(map[string]any)
	content, _ := last["content"].([]any)
	if last["role"] != "user" || len(content) == 0 {
		return false
	}
	first, _ := content[0].(map[string]any)
	if first["type"] != "tool_result" {
		return false
	}
	last["content"] = append(content, block)
	return true
}

func convertAnthropicToolCalls(msg map[string]any) error {
	raw := msg["tool_calls"]
	if raw == nil {
		return nil
	}
	calls, ok := raw.([]any)
	if !ok || msg["role"] != "assistant" {
		return fmt.Errorf("anthropic translator: tool_calls must be an assistant array")
	}
	content, _ := msg["content"].([]any)
	if text, ok := msg["content"].(string); ok && text != "" {
		content = []any{map[string]any{"type": "text", "text": text}}
	}
	for _, call := range calls {
		block, err := anthropicToolUse(call)
		if err != nil {
			return err
		}
		content = append(content, block)
	}
	msg["content"] = content
	return nil
}

func anthropicToolUse(raw any) (map[string]any, error) {
	call, _ := raw.(map[string]any)
	function, _ := call["function"].(map[string]any)
	id, _ := call["id"].(string)
	name, _ := function["name"].(string)
	arguments, _ := function["arguments"].(string)
	var input map[string]any
	decoder := json.NewDecoder(strings.NewReader(arguments))
	decoder.UseNumber() // Preserve exact numeric tool arguments when re-encoding.
	if call["type"] != "function" || strings.TrimSpace(id) == "" || strings.TrimSpace(name) == "" ||
		decoder.Decode(&input) != nil || input == nil || decoder.Decode(new(any)) != io.EOF {
		return nil, fmt.Errorf("anthropic translator: tool call requires an id, function name and JSON object arguments")
	}
	return map[string]any{"type": "tool_use", "id": id, "name": name, "input": input}, nil
}

func convertAnthropicContentBlocks(content []any) []any {
	converted := make([]any, 0, len(content))
	for _, block := range content {
		blockMap, ok := block.(map[string]any)
		if ok && blockMap["type"] == "image_url" {
			converted = append(converted, convertImageBlock(blockMap))
			continue
		}
		converted = append(converted, block)
	}
	return converted
}

func renameAnthropicStopSequences(payload map[string]any) {
	if stop, ok := payload["stop"]; ok {
		payload["stop_sequences"] = stop
		delete(payload, "stop")
	}
}

func convertAnthropicTools(payload map[string]any) {
	tools, ok := payload["tools"].([]any)
	if !ok {
		return
	}
	converted := make([]any, 0, len(tools))
	for _, tool := range tools {
		converted = append(converted, convertAnthropicTool(tool))
	}
	payload["tools"] = converted
}

func convertAnthropicTool(tool any) any {
	toolMap, ok := tool.(map[string]any)
	if !ok {
		return tool
	}
	fn, ok := toolMap["function"].(map[string]any)
	if !ok {
		return tool
	}
	converted := map[string]any{
		"name":         fn["name"],
		"input_schema": fn["parameters"],
	}
	if desc, ok := fn["description"]; ok {
		converted["description"] = desc
	}
	return converted
}

func convertAnthropicToolChoice(payload map[string]any) error {
	var choice map[string]any
	switch value := payload["tool_choice"].(type) {
	case nil:
		delete(payload, "tool_choice")
	case string:
		switch value {
		case "auto", "none":
			choice = map[string]any{"type": value}
		case "required":
			choice = map[string]any{"type": "any"}
		default:
			return fmt.Errorf("anthropic translator: unsupported tool_choice %q", value)
		}
	case map[string]any:
		if value["type"] != "function" {
			return fmt.Errorf("anthropic translator: tool_choice must select a function")
		}
		function, _ := value["function"].(map[string]any)
		name, _ := function["name"].(string)
		if strings.TrimSpace(name) == "" {
			return fmt.Errorf("anthropic translator: tool_choice requires a function name")
		}
		choice = map[string]any{"type": "tool", "name": name}
	default:
		return fmt.Errorf("anthropic translator: invalid tool_choice")
	}
	var err error
	choice, err = anthropicParallelToolChoice(payload, choice)
	if err != nil {
		return err
	}

	if choice != nil {
		payload["tool_choice"] = choice
	}
	return nil
}

func anthropicParallelToolChoice(payload map[string]any, choice map[string]any) (map[string]any, error) {
	if value, ok := payload["parallel_tool_calls"]; ok {
		parallel, ok := value.(bool)
		if !ok {
			return nil, fmt.Errorf("anthropic translator: parallel_tool_calls must be a boolean")
		}
		delete(payload, "parallel_tool_calls")
		// Anthropic puts the parallelism control inside tool_choice. It does
		// not apply when tools are disabled or no tools were supplied.
		tools, _ := payload["tools"].([]any)
		if choice != nil || len(tools) > 0 {
			if choice == nil {
				choice = map[string]any{"type": "auto"}
			}
			if choice["type"] != "none" {
				choice["disable_parallel_tool_use"] = !parallel
			}
		}
	}
	return choice, nil
}

func applyAnthropicJSONResponseHint(payload map[string]any) {
	responseFormat, ok := payload["response_format"].(map[string]any)
	if !ok || responseFormat["type"] != "json_object" {
		return
	}
	const hint = "Respond with valid JSON only. Do not include any text outside the JSON object."
	if existing, ok := payload["system"].(string); ok {
		payload["system"] = existing + "\n" + hint
		return
	}
	if existing, ok := payload["system"].([]any); ok {
		parts := append([]any(nil), existing...)
		payload["system"] = anthropicSystemContent(append(parts, hint), true)
		return
	}
	payload["system"] = hint
}

func removeUnsupportedAnthropicFields(payload map[string]any) {
	for _, field := range []string{
		"stream_options",
		"frequency_penalty",
		"presence_penalty",
		"logprobs",
		"top_logprobs",
		"response_format",
	} {
		delete(payload, field)
	}
}

func anthropicRequestHeaders(apiKey string) map[string]string {
	headers := map[string]string{
		"anthropic-version": "2023-06-01",
		"Content-Type":      "application/json",
	}
	if apiKey != "" {
		headers["x-api-key"] = apiKey
	}
	return headers
}

// convertImageBlock converts an OpenAI image_url content block to Anthropic's
// image format. OpenAI uses {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}
// while Anthropic uses {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}.
func convertImageBlock(block map[string]any) map[string]any {
	imgURL, ok := block["image_url"].(map[string]any)
	if !ok {
		return block
	}
	dataURI, ok := imgURL["url"].(string)
	if !ok {
		return block
	}

	// Parse data URI: "data:<media_type>;base64,<data>"
	mediaType, base64Data, ok := parseDataURI(dataURI)
	if !ok {
		// Not a data URI (could be a URL) — Anthropic doesn't support URL images,
		// pass through and let the API return an error.
		return block
	}

	return map[string]any{
		"type": "image",
		"source": map[string]any{
			"type":       "base64",
			"media_type": mediaType,
			"data":       base64Data,
		},
	}
}

// parseDataURI extracts media type and base64 data from a data URI.
// Returns ("", "", false) if the string is not a valid data URI.
func parseDataURI(uri string) (mediaType, data string, ok bool) {
	// Expected format: "data:<mediaType>;base64,<data>"
	if !strings.HasPrefix(uri, "data:") {
		return "", "", false
	}
	rest := uri[5:] // strip "data:"

	semicolon := strings.Index(rest, ";base64,")
	if semicolon < 0 {
		return "", "", false
	}

	mediaType = rest[:semicolon]
	data = rest[semicolon+8:] // strip ";base64,"
	return mediaType, data, true
}

// ─── Task 7: Response Translation ────────────────────────────────────────────

// mapStopReason converts Anthropic stop_reason values to OpenAI finish_reason values.
func mapStopReason(reason string) string {
	switch reason {
	case "end_turn", "stop_sequence":
		return "stop"
	case "max_tokens":
		return "length"
	case "tool_use":
		return "tool_calls"
	default:
		return "stop"
	}
}

func (t *AnthropicTranslator) TranslateResponse(body []byte) ([]byte, error) {
	var anthropic map[string]any
	if err := json.Unmarshal(body, &anthropic); err != nil {
		return nil, fmt.Errorf("anthropic translator: unmarshal response: %w", err)
	}

	textContent, toolCalls := translateAnthropicContent(anthropic["content"])
	message := anthropicAssistantMessage(textContent, toolCalls)

	// finish_reason
	stopReason, _ := anthropic["stop_reason"].(string)
	finishReason := mapStopReason(stopReason)

	// usage
	promptTokens, completionTokens := anthropicTokenUsage(anthropic["usage"])

	openAIResp := map[string]any{
		"id":     anthropic["id"],
		"object": "chat.completion",
		"model":  anthropic["model"],
		// Messages has no creation timestamp; zero means unspecified.
		"created": 0,
		"choices": []any{
			map[string]any{
				"index":         0,
				"message":       message,
				"finish_reason": finishReason,
			},
		},
		"usage": map[string]any{
			"prompt_tokens":     promptTokens,
			"completion_tokens": completionTokens,
			"total_tokens":      promptTokens + completionTokens,
		},
	}

	out, err := json.Marshal(openAIResp)
	if err != nil {
		return nil, fmt.Errorf("anthropic translator: marshal openai response: %w", err)
	}
	return out, nil
}

func translateAnthropicContent(value any) (string, []any) {
	var textContent string
	var toolCalls []any
	content, ok := value.([]any)
	if !ok {
		return textContent, toolCalls
	}
	for _, block := range content {
		text, toolCall := translateAnthropicBlock(block)
		textContent += text
		if toolCall != nil {
			toolCalls = append(toolCalls, toolCall)
		}
	}
	return textContent, toolCalls
}

func translateAnthropicBlock(block any) (string, any) {
	b, ok := block.(map[string]any)
	if !ok {
		return "", nil
	}
	switch b["type"] {
	case "text":
		text, _ := b["text"].(string)
		return text, nil
	case "tool_use":
		argsBytes, err := json.Marshal(b["input"])
		if err != nil {
			argsBytes = []byte("{}")
		}
		return "", map[string]any{
			"id": b["id"], "type": "function",
			"function": map[string]any{"name": b["name"], "arguments": string(argsBytes)},
		}
	default:
		return "", nil
	}
}

func anthropicAssistantMessage(textContent string, toolCalls []any) map[string]any {
	message := map[string]any{"role": "assistant", "content": nil}
	if textContent != "" {
		message["content"] = textContent
	}
	if len(toolCalls) > 0 {
		message["tool_calls"] = toolCalls
	}
	return message
}

func anthropicTokenUsage(value any) (float64, float64) {
	usage, ok := value.(map[string]any)
	if !ok {
		return 0, 0
	}
	promptTokens, _ := usage["input_tokens"].(float64)
	completionTokens, _ := usage["output_tokens"].(float64)
	return promptTokens, completionTokens
}

// ─── Task 8: Streaming Translation ───────────────────────────────────────────

// streamToolCall tracks partial tool call state during streaming.
type streamToolCall struct {
	Index int
	ID    string
	Name  string
}

// openAIStreamChunk builds an OpenAI-style streaming chunk map.
func openAIStreamChunk(id any, delta map[string]any) map[string]any {
	return map[string]any{
		"id":     id,
		"object": "chat.completion.chunk",
		"choices": []any{
			map[string]any{
				"index": 0,
				"delta": delta,
			},
		},
	}
}

// writeSSE marshals data to JSON and writes it as an SSE data line.
func writeSSE(w io.Writer, data any) {
	b, err := json.Marshal(data)
	if err != nil {
		return
	}
	_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
}

// toString safely converts any value to string.
func toString(v any) string {
	if v == nil {
		return ""
	}
	s, ok := v.(string)
	if !ok {
		return ""
	}
	return s
}

func (t *AnthropicTranslator) TranslateStream(reader io.Reader) io.Reader {
	pr, pw := io.Pipe()
	go translateAnthropicStream(reader, pw, t.includeUsage)
	return pr
}

type anthropicStreamState struct {
	writer                    io.Writer
	currentEvent              string
	msgID                     any
	currentTool               *streamToolCall
	toolIndex                 int
	includeUsage              bool
	inputTokens, outputTokens *float64
}

func translateAnthropicStream(reader io.Reader, writer *io.PipeWriter, includeUsage bool) {
	scanner := bufio.NewScanner(reader)
	defer func() { _ = writer.CloseWithError(scanner.Err()) }()
	state := anthropicStreamState{writer: writer, msgID: "msg_stream", includeUsage: includeUsage}
	for scanner.Scan() {
		state.processLine(scanner.Text())
	}
}

func (s *anthropicStreamState) processLine(line string) {
	if eventName, ok := strings.CutPrefix(line, "event: "); ok {
		s.currentEvent = eventName
		return
	}
	rawData, ok := strings.CutPrefix(line, "data: ")
	if !ok {
		return
	}
	var event map[string]any
	if err := json.Unmarshal([]byte(rawData), &event); err != nil {
		return
	}
	s.processEvent(event)
}

func (s *anthropicStreamState) processEvent(event map[string]any) {
	switch s.currentEvent {
	case "message_start":
		s.processMessageStart(event)
	case "content_block_start":
		s.processContentBlockStart(event)
	case "content_block_delta":
		s.processContentBlockDelta(event)
	case "message_delta":
		s.processMessageDelta(event)
	case "message_stop":
		if s.includeUsage && s.inputTokens != nil && s.outputTokens != nil {
			writeSSE(s.writer, map[string]any{
				"id": s.msgID, "object": "chat.completion.chunk", "choices": []any{},
				"usage": map[string]any{
					"prompt_tokens": *s.inputTokens, "completion_tokens": *s.outputTokens,
					"total_tokens": *s.inputTokens + *s.outputTokens,
				},
			})
		}
		_, _ = fmt.Fprint(s.writer, "data: [DONE]\n\n")
	}
}

func (s *anthropicStreamState) updateUsage(value any) {
	usage, _ := value.(map[string]any)
	if input, ok := usage["input_tokens"].(float64); ok {
		s.inputTokens = &input
	}
	// Messages streams report cumulative output, not a per-chunk increment.
	if output, ok := usage["output_tokens"].(float64); ok {
		s.outputTokens = &output
	}
}

func (s *anthropicStreamState) processMessageStart(event map[string]any) {
	if msg, ok := event["message"].(map[string]any); ok {
		s.updateUsage(msg["usage"])
		if id, ok := msg["id"]; ok {
			s.msgID = id
		}
	}
	chunk := openAIStreamChunk(s.msgID, map[string]any{"role": "assistant", "content": ""})
	writeSSE(s.writer, chunk)
}

func (s *anthropicStreamState) processContentBlockStart(event map[string]any) {
	block, ok := event["content_block"].(map[string]any)
	if !ok || block["type"] != "tool_use" {
		return
	}
	s.currentTool = &streamToolCall{
		Index: s.toolIndex,
		ID:    toString(block["id"]),
		Name:  toString(block["name"]),
	}
	toolCall := map[string]any{
		"index": s.toolIndex,
		"id":    s.currentTool.ID,
		"type":  "function",
		"function": map[string]any{
			"name":      s.currentTool.Name,
			"arguments": "",
		},
	}
	writeSSE(s.writer, openAIStreamChunk(s.msgID, map[string]any{"tool_calls": []any{toolCall}}))
	s.toolIndex++
}

func (s *anthropicStreamState) processContentBlockDelta(event map[string]any) {
	delta, ok := event["delta"].(map[string]any)
	if !ok {
		return
	}
	switch delta["type"] {
	case "text_delta":
		writeSSE(s.writer, openAIStreamChunk(s.msgID, map[string]any{"content": toString(delta["text"])}))
	case "input_json_delta":
		s.writeToolCallDelta(toString(delta["partial_json"]))
	}
}

func (s *anthropicStreamState) writeToolCallDelta(partial string) {
	if s.currentTool == nil {
		return
	}
	toolCall := map[string]any{
		"index": s.currentTool.Index,
		"function": map[string]any{
			"arguments": partial,
		},
	}
	writeSSE(s.writer, openAIStreamChunk(s.msgID, map[string]any{"tool_calls": []any{toolCall}}))
}

func (s *anthropicStreamState) processMessageDelta(event map[string]any) {
	s.updateUsage(event["usage"])
	delta, ok := event["delta"].(map[string]any)
	if !ok || toString(delta["stop_reason"]) == "" {
		return
	}
	finishChunk := map[string]any{
		"id":     s.msgID,
		"object": "chat.completion.chunk",
		"choices": []any{
			map[string]any{
				"index":         0,
				"delta":         map[string]any{},
				"finish_reason": mapStopReason(toString(delta["stop_reason"])),
			},
		},
	}
	writeSSE(s.writer, finishChunk)
}
