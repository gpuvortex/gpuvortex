// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
)

// ServeStdio runs a line-delimited JSON-RPC 2.0 loop over in and out until EOF or ctx cancellation.
// It never writes log output to out.
func (s *Server) ServeStdio(ctx context.Context, in io.Reader, out io.Writer) error {
	reader := bufio.NewReaderSize(in, 64*1024)
	for {
		if err := ctx.Err(); err != nil {
			return nil
		}

		line, tooLong, readErr := readBoundedLine(reader, maxMCPBodyBytes)
		if tooLong {
			if err := writeStdioResponse(out, newErrorResponse(nil, ErrCodeInvalidRequest, "message exceeds 1 MiB limit", nil)); err != nil {
				return err
			}
		} else {
			trimmed := bytes.TrimSpace(line)
			if len(trimmed) > 0 {
				var req Request
				if err := json.Unmarshal(trimmed, &req); err != nil {
					if err := writeStdioResponse(out, newErrorResponse(nil, ErrCodeParseError, "invalid JSON payload", nil)); err != nil {
						return err
					}
				} else if resp := s.HandleRequest(ctx, req); resp != nil {
					if err := writeStdioResponse(out, resp); err != nil {
						return err
					}
				}
			}
		}

		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				return nil
			}
			return readErr
		}
	}
}

func readBoundedLine(r *bufio.Reader, limit int) ([]byte, bool, error) {
	var buf []byte
	tooLong := false
	for {
		frag, err := r.ReadSlice('\n')
		if errors.Is(err, bufio.ErrBufferFull) {
			if !tooLong {
				if len(buf)+len(frag) > limit {
					tooLong = true
					buf = nil
				} else {
					buf = append(buf, frag...)
				}
			}
			continue
		}
		if !tooLong {
			if len(buf)+len(frag) > limit {
				tooLong = true
				buf = nil
			} else {
				buf = append(buf, frag...)
			}
		}
		return buf, tooLong, err
	}
}

func writeStdioResponse(out io.Writer, resp *Response) error {
	b, err := json.Marshal(resp)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	_, err = out.Write(b)
	return err
}
