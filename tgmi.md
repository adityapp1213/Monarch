# TGMI to Monarch v2: Migration Note

`tgmi.md` used to be a full build plan for an earlier architecture. It included recursive reasoning, adaptive halting, an emotional-analog layer, different encoders, speculative benchmark scores, and an obsolete compute budget. Those details no longer describe the model being built.

The current implementation is **Monarch v2**.

## Locked architecture

```text
raw text, image, audio, video, or document chunk
-> nvidia/omni-embed-nemotron-3b
-> native normalized embedding in R^2048
-> trainable 2048-to-1536 adapter
-> Thought Transformer
-> ThoughtVector in R^1536
-> PersistentSelf and shared retrieval Query Head
-> semantic and episodic ANN retrieval
-> memory fusion and five-head assessment
-> workspace and routed specialists
-> one pass through a six-layer Reasoning Transformer
-> decoder output
-> selective episode write and bounded self update
```

## Non-negotiable contracts

- `2048` dimensions belong to stored encoder output.
- `1536` dimensions belong to every internal Monarch state.
- The encoder stays frozen during the compact Monarch training plan.
- The adapter is trained; preprocessing never destroys native vectors.
- Reasoning is fixed-depth, not recursive or recurrent.
- `QualityHead` is diagnostic until trained against real outcome or preference labels.
- `output_embedding` is pooled decoder hidden state, never vocabulary logits.
- Episodic keys and retrieval queries come from the same normalized Query Head space.
- Semantic and episodic values both enter Memory Fusion at `1536` dimensions.
- New sessions start from a learned `blank_self` vector.
- FAISS IVF-PQ must be trained before semantic keys are added.
- Evaluation splits are never embedded into the training corpus.

Use [README.md](./README.md) as the front page and [the complete pipeline](./06_complete_block_by_block_pipeline.md) as the end-to-end explanation. Historical performance estimates were hypotheses, not measured results; future claims must come from reproducible held-out evaluation.
