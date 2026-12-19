// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"bytes"
	"encoding/json"
)

const (
	// JSONRPCVersion is the JSON-RPC protocol version required by MCP.
	JSONRPCVersion = "2.0"

	// DefaultProtocolVersion is returned when the client requests an unsupported or omitted MCP version.
	DefaultProtocolVersion = "2025-03-26"

	// Standard JSON-RPC 2.0 error codes.
	ErrCodeParseError     = -32700
	ErrCodeInvalidRequest = -32600
	ErrCodeMethodNotFound = -32601
	ErrCodeInvalidParams  = -32602
	ErrCodeInternalError  = -32603
)

var supportedProtocolVersions = map[string]struct{}{
	"2025-06-18": {},
	"2025-03-26": {},
	"2024-11-05": {},
}

func negotiateProtocolVersion(requested string) string {
	if _, ok := supportedProtocolVersions[requested]; ok {
		return requested
	}
	return DefaultProtocolVersion
}

// Request models a JSON-RPC 2.0 request or notification.
type Request struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

// IsNotification reports whether the request omits an id field.
func (r Request) IsNotification() bool {
	return len(bytes.TrimSpace(r.ID)) == 0
}

// Response models a JSON-RPC 2.0 response payload.
type Response struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *RPCError       `json:"error,omitempty"`
}

// RPCError represents a JSON-RPC 2.0 error object.
type RPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
	Data    any    `json:"data,omitempty"`
}

// InitializeParams captures client metadata sent during MCP initialize.
type InitializeParams struct {
	ProtocolVersion string     `json:"protocolVersion"`
	ClientInfo      EntityInfo `json:"clientInfo,omitempty"`
}

// EntityInfo identifies an MCP client or server implementation.
type EntityInfo struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}

// InitializeResult is returned from the MCP initialize method.
type InitializeResult struct {
	ProtocolVersion string             `json:"protocolVersion"`
	Capabilities    ServerCapabilities `json:"capabilities"`
	ServerInfo      EntityInfo         `json:"serverInfo"`
}

// ServerCapabilities declares MCP capabilities supported by this server.
type ServerCapabilities struct {
	Tools *ToolsCapability `json:"tools,omitempty"`
}

// ToolsCapability declares tool discovery and invocation support.
type ToolsCapability struct {
	ListChanged bool `json:"listChanged"`
}

// ToolAnnotations declares behavioral hints for an MCP tool.
// Boolean hints omit omitempty so explicit false values are always serialized.
type ToolAnnotations struct {
	Title           string `json:"title,omitempty"`
	ReadOnlyHint    bool   `json:"readOnlyHint"`
	DestructiveHint bool   `json:"destructiveHint"`
	IdempotentHint  bool   `json:"idempotentHint"`
	OpenWorldHint   bool   `json:"openWorldHint"`
}

// ToolSpec describes an MCP tool exposed via tools/list.
type ToolSpec struct {
	Name        string           `json:"name"`
	Description string           `json:"description"`
	InputSchema map[string]any   `json:"inputSchema"`
	Annotations *ToolAnnotations `json:"annotations,omitempty"`
}

// ListToolsResult is returned by tools/list.
type ListToolsResult struct {
	Tools []ToolSpec `json:"tools"`
}

// CallToolParams holds the arguments for tools/call.
type CallToolParams struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments,omitempty"`
}

// TextContent represents a single text content item in an MCP tool result.
type TextContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// CallToolResult is returned by tools/call.
type CallToolResult struct {
	Content []TextContent `json:"content"`
	IsError bool          `json:"isError,omitempty"`
}

// ToolErrorPayload is encoded as JSON text inside a CallToolResult when IsError is true.
type ToolErrorPayload struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Hint    string `json:"hint,omitempty"`
}

// ToolResultJSON marshals v as JSON text and sanitizes any sensitive strings.
func ToolResultJSON(v any) CallToolResult {
	b, err := json.Marshal(v)
	if err != nil {
		return ToolErrorResult("marshal_error", err.Error(), "")
	}
	return CallToolResult{
		Content: []TextContent{
			{
				Type: "text",
				Text: SanitizeOutput(string(b)),
			},
		},
	}
}

// ToolErrorResult returns a structured MCP tool error result with sanitized text.
func ToolErrorResult(code, message, hint string) CallToolResult {
	payload := ToolErrorPayload{
		Code:    code,
		Message: SanitizeOutput(message),
		Hint:    SanitizeOutput(hint),
	}
	b, err := json.Marshal(payload)
	if err != nil {
		b = []byte(`{"code":"internal_error","message":"failed to encode tool error"}`)
	}
	return CallToolResult{
		Content: []TextContent{
			{
				Type: "text",
				Text: string(b),
			},
		},
		IsError: true,
	}
}

func newResultResponse(id json.RawMessage, result any) *Response {
	return &Response{
		JSONRPC: JSONRPCVersion,
		ID:      normalizeResponseID(id),
		Result:  result,
	}
}

func newErrorResponse(id json.RawMessage, code int, message string, data any) *Response {
	return &Response{
		JSONRPC: JSONRPCVersion,
		ID:      normalizeResponseID(id),
		Error: &RPCError{
			Code:    code,
			Message: message,
			Data:    data,
		},
	}
}

func normalizeResponseID(id json.RawMessage) json.RawMessage {
	trimmed := bytes.TrimSpace(id)
	if len(trimmed) == 0 {
		return json.RawMessage("null")
	}
	cp := make(json.RawMessage, len(trimmed))
	copy(cp, trimmed)
	return cp
}
