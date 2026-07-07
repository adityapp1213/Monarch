# Monarch Architecture Overview v2

Monarch is a thought-grounded multimodal architecture. It is not a normal token-first LLM pipeline. The current version is built around this idea:

```text
raw multimodal data
→ open multimodal encoder
→ adapter into Monarch space
→ Thought Transformer
→ ThoughtVector
→ memory + self + assessment
→ workspace
→ specialist processing
→ Reasoning Transformer
→ output
→ episodic write + bounded self update
```

The architecture separates three jobs that are often collapsed into one transformer:

```text
perception     = turn raw multimodal input into semantic vectors
thought        = organize the input into an active meaning state
reasoning      = transform the active state into a solution state
```

This separation is the core difference.

---

# Current high-level pipeline

```text
Text / Image / Audio / Video / Document Chunk
        ↓
Open Multimodal Encoder
example: Omi-3B / Omni-Embed-Nemotron-style model
        ↓
Native encoder vector e
example: e ∈ R^2048
        ↓
Input Adapter
2048 → 1536
        ↓
Monarch input vector x ∈ R^1536
        ↓
Thought Transformer
        ↓
ThoughtVector t ∈ R^1536
        ↓
PersistentSelf s ∈ R^1536
        ↓
Query Head q = f_q([t ; s])
        ↓
Semantic + Episodic Retrieval
        ↓
Memory Fusion m
        ↓
Thought Assessment a
        ↓
Workspace w0
        ↓
Specialist Gate + Experts
        ↓
Cross-Specialist Fusion
        ↓
Merged Workspace w1
        ↓
Reasoning Transformer
        ↓
ReasonedState h*
        ↓
Output Head
        ↓
Self Update + Episodic Write
```

The Reasoning Transformer is a fixed six-layer stack executed exactly once per forward pass:

```text
w1 → layer 1 → layer 2 → ... → layer 6 → h*
```

This is ordinary transformer depth, not recurrence. Layers have separate parameters; the model does not feed `h*` back through the same backbone, run an adaptive halt loop, or re-retrieve memory during reasoning in v1.

---

# Core representation dimensions

Monarch has one internal latent width:

```text
d_model = 1536
```

The following all live in Monarch space:

```text
ThoughtVector t        ∈ R^1536
SelfVector s           ∈ R^1536
QueryVector q          ∈ R^1536
Semantic memory keys   ∈ R^1536
Episodic memory keys   ∈ R^1536
MemoryContext m        ∈ R^1536
Workspace w0, w1       ∈ R^1536
ReasonedState h*       ∈ R^1536
```

The external encoder may output a different dimension, for example:

```text
e ∈ R^2048
```

That is fine. The adapter maps it into Monarch space:

```text
x = Adapter(e)
x ∈ R^1536
```

Important rule:

```text
Do not compare vectors from different spaces.
```

If memory retrieval uses Monarch queries, memory keys must also be Monarch-space vectors.

---

# Knowledge sources

Explicit memory has only two sources:

```text
1. Semantic memory
2. Episodic memory
```

Semantic memory stores reusable concepts and procedures.

```text
load distribution
material failure
concrete repair
proof strategy
stoichiometry
protein folding
```

Episodic memory stores past cases.

```text
previous bridge repair answer
last failed reasoning attempt
past solved physics problem
user-specific context from earlier session
```

Both retrieved memory values must enter fusion at Monarch width:

```text
m_sem ∈ R^1536
m_epi ∈ R^1536
```

An episode may compress several source states, but its stored value is projected back to `1536` dimensions before it is written. Memory Fusion therefore always receives `[m_sem ; m_epi] ∈ R^3072`.

Memory keys use a shared learned retrieval space. The Query Head produces normalized keys for both lookup and episodic writes:

```text
q = normalize(f_q([t ; s]))
episode.key = q.detach()
```

Semantic keys must be created by the same retrieval-key encoder (using the learned blank self for context-free concepts) and trained with contrastive retrieval supervision. Raw `ThoughtVector` values must not be mixed with Query Head outputs in one ANN index.

The transformer weights are not a third retrieval source. They still contain learned knowledge, but they are the substrate through which the model computes. They are not queried with top-k search.

Correct mental model:

```text
explicit retrieval:
  semantic memory + episodic memory

implicit competence:
  transformer parameters

active reasoning:
  workspace + Reasoning Transformer
```

---

# Why this architecture is different

A standard LLM is usually:

```text
tokens → transformer → next token
```

Monarch is:

```text
multimodal input → semantic embedding → thought state → memory/context → reasoning state → output
```

In a normal LLM, the same transformer must do perception, memory use, planning, reasoning, and language generation in one stream.

In Monarch, each block has a narrower job:

```text
Encoder:
  turn raw input into semantic vector

Thought Transformer:
  organize the situation into a ThoughtVector

Memory:
  bring in useful concepts and past cases

Thought Assessment:
  score novelty, risk, confidence, importance, social context

Specialists:
  reshape the workspace through useful reasoning perspectives

Reasoning Transformer:
  turn the active workspace into a solution-ready state

Output Head:
  decode the reasoned state into text
```

---

# Broken bridge example

Input:

```text
image: broken bridge
text: how do I fix this?
```

After the encoder and Thought Transformer:

```text
ThoughtVector t ≈ damaged infrastructure + repair needed + safety risk
```

After memory:

```text
m ≈ load distribution + material failure + stabilization + safety inspection
```

After assessment:

```text
risk        high
novelty     medium
confidence  medium
importance  high
social      high
```

After workspace:

```text
w0 ≈ broken bridge + repair concepts + high risk + safety-sensitive planning
```

After specialists:

```text
causal      → what failed and what follows?
spatial     → where is the damage and what geometry matters?
planning    → what sequence of actions should happen?
```

After Reasoning Transformer:

```text
h* ≈ safety warning + inspection + stabilization + repair constraints + uncertainty boundaries
```

Then the LM head produces the answer.

---

# Current v2 design fixes

This version fixes the previous issues:

- Memory retrieval is not a flat scan in implementation.
- Semantic memory uses FAISS IVF-PQ or equivalent ANN indexing.
- FAISS IVF-PQ is trained on a representative sample of normalized semantic keys before `add()` is allowed.
- Episodic memory uses HNSW or equivalent dynamic ANN indexing.
- Query vectors are normalized.
- Memory keys are normalized at write time and live in the same learned retrieval-key space as queries.
- Episodic values are `1536`-d at storage/retrieval, so Memory Fusion always receives `3072` input features.
- `output_embedding` is explicitly the pooled `1536`-d decoder hidden state, never token logits.
- Deduplication uses top-k ANN neighbors, not a full scan.
- ThoughtAssessment uses a shared trunk plus separate scalar heads.
- SpecialistGate routes on `[w0 ; s]`, not only `w0`.
- SpecialistFusion uses gate-weighted pooling, not naive mean pooling.
- BoundedSelfUpdate initializes alpha to a small value to prevent early self drift.
- A learned `blank_self ∈ R^1536` initializes new users and sessions with no history.
- `experience_vector` is explicitly defined.
- Reasoning is one pass through a fixed-depth transformer stack in v1; no recursive/recurrent loop or halt controller is part of the current build.
- QualityHead remains in the architecture but requires a defined training signal before being trusted.
