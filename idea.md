# Monarch: Original Idea and Current Resolution

This file originally contained the first TGMI concept. It remains as a historical entry point, but it is **not a second architecture specification**.

The current authoritative design is documented in the six numbered documents, starting with [the architecture overview](./01_monarch_architecture_overview.md) and ending with [the complete pipeline](./06_complete_block_by_block_pipeline.md).

## What survived

- Multimodal perception is separated from reasoning.
- A compact `ThoughtVector` represents active meaning.
- Semantic memory stores reusable knowledge.
- Episodic memory stores selected past cases.
- `PersistentSelf` carries bounded session-level state.
- Specialists contribute distinct reasoning perspectives.
- Output is generated from a reasoned latent state, not raw input.

## What changed

| Original exploration | Locked Monarch v2 decision |
| --- | --- |
| Gemini or separate CLIP/Whisper front ends | Frozen `nvidia/omni-embed-nemotron-3b` encoder |
| Several incompatible latent widths | Native `2048`-d storage and internal `1536`-d Monarch space |
| Emotional-analog controller | Five explicit assessment signals: novelty, risk, confidence, importance, and social context |
| Recurrent reasoning with a halt gate | One invocation of a fixed six-layer Reasoning Transformer |
| Raw ThoughtVector used as an episodic key | Normalized Query Head output used for both lookup and writes |
| `768`-d episodic values entering fusion | Stored/retrieved episodic values are `1536`-d |
| Unspecified output embedding | Pooled decoder hidden states in `1536`-d Monarch space |
| Flat memory scans | Trained FAISS IVF-PQ for semantic memory and dynamic HNSW for episodic memory |

## Current system in one line

```text
multimodal input -> frozen 2048-d encoder -> 1536-d adapter -> Thought Transformer
-> memory and assessment -> specialists -> fixed-depth Reasoning Transformer
-> decoder output -> selective episodic write and bounded self update
```

If this summary conflicts with a numbered document, the numbered document is authoritative.
