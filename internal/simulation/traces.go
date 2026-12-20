// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

var builtinTraces = []TraceDataset{
	{
		ID:                   "chat-short-1k",
		Name:                 "Interactive Chat (1K)",
		Description:          "Low-latency conversational turns with ~1K prompt context and concise streaming replies.",
		Category:             "chat",
		InputTokensMean:      896,
		InputTokensStdDev:    180,
		InputTokensMin:       256,
		InputTokensMax:       1280,
		OutputTokensMean:     256,
		OutputTokensStdDev:   64,
		OutputTokensMin:      64,
		OutputTokensMax:      512,
		DefaultConcurrency:   16,
		DefaultRequestCount:  128,
		PrefixShareRatio:     0.25,
		StreamingRecommended: true,
	},
	{
		ID:                   "rag-shared-prefix-4k",
		Name:                 "RAG Shared Prefix (4K)",
		Description:          "Retrieval-augmented prompts sharing a common document prefix to stress KV-aware routing.",
		Category:             "rag",
		InputTokensMean:      4096,
		InputTokensStdDev:    512,
		InputTokensMin:       2048,
		InputTokensMax:       6144,
		OutputTokensMean:     384,
		OutputTokensStdDev:   96,
		OutputTokensMin:      128,
		OutputTokensMax:      768,
		DefaultConcurrency:   12,
		DefaultRequestCount:  96,
		PrefixShareRatio:     0.72,
		StreamingRecommended: true,
	},
	{
		ID:                   "code-gen-8k",
		Name:                 "Code Generation (8K)",
		Description:          "Repository-context prompts with longer structured code completions.",
		Category:             "code",
		InputTokensMean:      7168,
		InputTokensStdDev:    1024,
		InputTokensMin:       3072,
		InputTokensMax:       8192,
		OutputTokensMean:     1024,
		OutputTokensStdDev:   256,
		OutputTokensMin:      256,
		OutputTokensMax:      2048,
		DefaultConcurrency:   8,
		DefaultRequestCount:  64,
		PrefixShareRatio:     0.45,
		StreamingRecommended: true,
	},
	{
		ID:                   "long-context-16k",
		Name:                 "Long Context Analysis (16K)",
		Description:          "Prefill-heavy 16K context documents testing disaggregated prefill/decode efficiency.",
		Category:             "long-context",
		InputTokensMean:      15360,
		InputTokensStdDev:    2048,
		InputTokensMin:       8192,
		InputTokensMax:       16384,
		OutputTokensMean:     512,
		OutputTokensStdDev:   128,
		OutputTokensMin:      128,
		OutputTokensMax:      1024,
		DefaultConcurrency:   4,
		DefaultRequestCount:  32,
		PrefixShareRatio:     0.30,
		StreamingRecommended: true,
	},
}

// ListTraces returns a deterministic copy of all built-in trace datasets.
func ListTraces() []TraceDataset {
	out := make([]TraceDataset, len(builtinTraces))
	copy(out, builtinTraces)
	return out
}

// GetTrace resolves a built-in trace dataset by ID.
func GetTrace(id string) (TraceDataset, bool) {
	for _, t := range builtinTraces {
		if t.ID == id {
			return t, true
		}
	}
	return TraceDataset{}, false
}
