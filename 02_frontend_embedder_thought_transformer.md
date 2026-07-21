# Frontend: Encoder, Adapter, and Thought Transformer

This document covers the first part of Monarch:

```text
raw data
→ frozen `nvidia/omni-embed-nemotron-3b` encoder
→ native embedding
→ input adapter
→ Thought Transformer
→ ThoughtVector
```

This is the part before memory, specialists, and reasoning.

---

# Block 0 — Raw input

Input can be:

```text
text
image
audio
video
document chunk
structured extracted chunk
```

Example:

```text
image: broken bridge
text: how do I fix this?
```

The raw input is not fed directly into Monarch. It first passes through a foundation encoder.

---

# Block 1 — Frozen multimodal encoder

The current local multimodal encoder is `nvidia/omni-embed-nemotron-3b`. It is frozen while the compact Monarch model is trained.

Its job:

```text
raw multimodal input → native semantic vector
```

Example:

```text
broken bridge image + repair question
        ↓
encoder
        ↓
e ∈ R^2048
```

The exact native dimension depends on the encoder. If it outputs 2048, store 2048. If it outputs another dimension, store that native dimension.

Important rule:

```text
Store native encoder vectors first.
Do not project during preprocessing.
```

Why:

```text
native vectors preserve encoder information
adapter can be changed later
Monarch width can be changed later
encoder does not need to be rerun every time
```

---

# Block 2 — Stored encoded vectors

For every chunk, store:

```text
embedding: native encoder vector
metadata: source, domain, modality, chunk id, text pointer
```

Recommended file layout:

```text
Monarch/
  embeddings/
    general/
      wikipedia/
        embeddings_00001.npy
        metadata.jsonl
        manifest.json
        _SUCCESS
    math/<dataset_name>/
    physics/<dataset_name>/
    chemistry/<dataset_name>/
    biology/<dataset_name>/
```

Recommended dtype:

```text
float16
```

Example size:

```text
2048 dimensions × 2 bytes = 4096 bytes ≈ 4 KB per vector
```

That means:

```text
1 million vectors  ≈ 4 GB
10 million vectors ≈ 40 GB
```

---

# Block 3 — Input Adapter

The adapter maps the encoder's native vector into Monarch space.

Formula:

```text
x = Adapter(e)
```

Where:

```text
e ∈ R^2048    # example encoder output
x ∈ R^1536    # Monarch internal vector
```

A simple adapter:

```python
class InputAdapter(nn.Module):
    def __init__(self, encoder_dim=2048, d_model=1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Linear(encoder_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, e):
        return self.net(e)
```

Simple meaning:

```text
The adapter translates the encoder's language into Monarch's internal language.
```

---

# Block 4 — Thought Transformer

The Thought Transformer receives the adapted vector:

```text
x ∈ R^1536
```

Its job is not final reasoning.

Its job is:

```text
turn the input meaning into an organized active thought
```

For broken bridge:

```text
x ≈ image/text embedding
        ↓
Thought Transformer
        ↓
t ≈ damaged infrastructure + repair needed + safety risk
```

---

# What the Thought Transformer does conceptually

It does not generate text.

It organizes meaning.

For a broken bridge, it strengthens relationships like:

```text
bridge
├── infrastructure
├── concrete / steel
├── structural support
├── damage
├── unsafe
├── repair task
├── civil engineering
└── public safety
```

For an apple example:

```text
apple
├── visual shape
├── red/green/yellow colors
├── fruit
├── edible object
├── texture
├── price/context if text mentions market
└── relation to trees/food/nutrition
```

These are not stored as literal tree nodes. They are represented as vector geometry.

---

# Practical architecture

Use latent thought tokens:

```text
[THOUGHT_GLOBAL]
[THOUGHT_VISUAL]
[THOUGHT_RELATIONAL]
[THOUGHT_CAUSAL]
[THOUGHT_TASK]
```

The adapted encoder vector attends with these learned tokens.

Simplified:

```text
x + latent thought tokens
        ↓
Transformer blocks
        ↓
thought tokens updated
        ↓
pooled/gated ThoughtVector t
```

Formula:

```text
Z0 = [L ; x]
ZL = Transformer(Z0)
t  = PoolOrGate(ZL_thought_tokens)
```

Where:

```text
L = learned thought tokens
t ∈ R^1536
```

---

# ThoughtVector output

The output is:

```text
t ∈ R^1536
```

It is not text.

It is not the answer.

It is the active meaning state.

For the broken bridge:

```text
t ≈ damaged-infrastructure-fix-needed
```

This vector is then consumed by:

```text
Persistent Self
Query Head
Memory Retrieval
Assessment
Workspace
Specialist Gate
Reasoning Transformer
```

---

# Why this differs from a tokenizer

A tokenizer outputs integers:

```text
"broken bridge" → [4821, 1938]
```

The frozen multimodal encoder outputs semantic vectors:

```text
image + text → [0.12, -1.08, ...]
```

The Thought Transformer then turns that semantic embedding into Monarch's internal thought state.

So the encoder is architecturally similar to tokenizer + embedding layer, but much richer because it already contains semantic multimodal structure.
