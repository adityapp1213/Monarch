# Monarch v2

> Single source of truth for the current Monarch architecture, data state, and implementation contracts.

This repository is a corrected, architecture-only snapshot of Monarch. It describes the complete path from multimodal input to thought formation, memory retrieval, reasoning, output generation, and bounded self-update.

## Architecture at a Glance

```text
Multimodal input
      ↓
Frozen `nvidia/omni-embed-nemotron-3b` → Native embeddings → Trainable adapter
      ↓
Thought Transformer → ThoughtVector (1536 dimensions)
      ↓
Semantic + episodic memory retrieval
      ↓
Specialist fusion → Fixed-depth reasoning transformer
      ↓
Generated output + episodic write + bounded self-update
```

## Core Design Decisions

### Front end and representation

- The front end is the frozen **`nvidia/omni-embed-nemotron-3b`** multimodal encoder.
- Its normalized native vectors are stored at `2048` dimensions in `float16` before Monarch training.
- A trainable adapter maps native encoder vectors into Monarch's internal `1536`-dimensional space.
- The Thought Transformer produces a `ThoughtVector`.
- Generated-output embeddings come from pooled decoder hidden states in Monarch space—never from vocabulary logits.

### Memory

- Explicit memory has exactly two sources: **semantic memory** and **episodic memory**.
- Transformer weights are the reasoning substrate, not a third retrieval source.
- Retrieval uses real approximate-nearest-neighbor (ANN) indexes, not flat list scans.
- Semantic and episodic keys are normalized when written.
- Episodic values are written and retrieved at Monarch width (`1536`) before memory fusion.
- Episodic writes and retrieval use the same learned query-key space.
- FAISS IVF-PQ is trained on representative normalized semantic keys before records are added.
- New users begin with a learned blank-self vector.

### Reasoning

- Monarch v2 uses one forward pass through a fixed-depth transformer stack of six distinct layers.
- It does not use a recursive or recurrent reasoning loop.
- There is no ACT halt controller, repeated backbone pass, or reasoning-time re-retrieval loop.
- `QualityHead` is diagnostic only. Quality is estimated, but defining its training signal remains future work.

## Documentation

| Document | Description |
| --- | --- |
| [Architecture overview](./01_monarch_architecture_overview.md) | Full-system overview and core design rules. |
| [Front end and Thought Transformer](./02_frontend_embedder_thought_transformer.md) | Encoder, adapter, Thought Transformer, and `ThoughtVector` formation. |
| [Downstream blocks](./03_downstream_blocks_after_thought_vector.md) | Block-by-block architecture after the `ThoughtVector`. |
| [Reasoning transformer](./04_reasoning_transformer.md) | Reasoning details, why recursion is excluded, and block inputs and outputs. |
| [Implementation notes](./05_implementation_notes.md) | Indexed memory, normalized keys, assessment heads, weighted specialist fusion, `[w0; s]` routing, experience vectors, and bounded self-update initialization. |
| [Complete pipeline](./06_complete_block_by_block_pipeline.md) | Plain-language walkthrough from raw input through output, episodic writing, and bounded self-update. |

The numbered documents form one specification. `idea.md` and `tgmi.md` are migration notes for older designs and must not override the numbered documents.

## Current data state

All saved encoder outputs remain native normalized `2048`-d `float16` vectors. The `2048 -> 1536` adapter is trained later.

| Domain | Confirmed completed data |
| --- | --- |
| General | Wikipedia, OpenWebText, conversation reasoning, COCO, CodeSearchNet Python, ConceptNet, AudioCaps, and Clotho |
| Mathematics | Big-Math (`100,000`), OpenMathInstruct (`100,000`), and remaining mathematics (`7,500`) |
| Physics text | SciInstruct Physics (`42,391`) and arXiv Physics (`100,000`) |
| Physics multimodal | Advanced Physics (`2,000` pairs) and ScienceQA Physics (`1,328` pairs): `3,328` aligned pairs / `6,656` embeddings |
| Biology | BioInstruct is the next active extraction (`25,005` unique rows) |

AI2D is held out because the available release exposes only a test split. Benchmark and test splits must remain outside training data.

## Scope

This documentation focuses on the architecture and implementation shape. It does **not** define the full training curriculum. Components that still require a training signal are marked explicitly rather than presented as solved.
