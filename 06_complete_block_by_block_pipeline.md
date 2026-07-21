# Monarch Complete Block-by-Block Pipeline v2

This is the canonical plain-language walkthrough of the current Monarch architecture.

It starts with raw input and ends after output, episodic-memory writing, and self-state updating.

The complete path is:

```text
raw multimodal input
→ frozen `nvidia/omni-embed-nemotron-3b` encoder
→ native 2048-d embedding
→ 1536-d Input Adapter
→ Thought Transformer
→ ThoughtVector
→ PersistentSelf + Query Head
→ semantic and episodic retrieval
→ memory fusion
→ thought assessment
→ workspace
→ specialist routing and fusion
→ one fixed-depth Reasoning Transformer pass
→ quality estimate and output
→ episodic write and bounded self update
```

The dimensions below follow the current design:

```text
encoder space: 2048 dimensions
Monarch space: 1536 dimensions
```

The 2048-d width is native to `nvidia/omni-embed-nemotron-3b`. All internal Monarch states use 1536 dimensions.

---

# Block 0 — Raw multimodal input

Monarch can begin with:

```text
text
image
audio
video
document chunk
structured extracted chunk
or a supported combination of them
```

Example:

```text
image: a visibly damaged bridge
text:  "How should this be fixed?"
```

At this point the information is still raw. Monarch does not reason directly over image pixels, audio samples, or raw strings.

The raw input first goes to the external multimodal encoder.

---

# Block 1 — Frozen multimodal encoder

The current encoder is the local `nvidia/omni-embed-nemotron-3b` model and remains frozen during compact Monarch training.

Its job is:

```text
raw supported input → native semantic embedding
```

For the current encoder:

```text
e ∈ R^2048
```

For the bridge example, `e` already represents a mixture of:

```text
visible structural damage
bridge-like geometry
repair intent from the question
possible safety relevance
```

This encoder is Monarch's perception layer. It supplies a shared semantic space for text, images, audio, and other supported modalities.

It does not produce Monarch's final thought or answer.

---

# Block 2 — Store the native encoder vector

The native encoder vector is saved before any Monarch-specific projection:

```text
embedding: e ∈ R^2048
dtype: float16
metadata: source, domain, modality, record ID, and content information
```

Why store the native vector:

```text
the encoder does not need to run during every training epoch
the Monarch adapter can be retrained independently
Monarch's internal width can change without re-encoding raw data
the original encoder information is preserved
```

Important rule:

```text
Do not compare or retrieve directly between 2048-d encoder vectors
and 1536-d Monarch vectors.
```

They belong to different spaces.

---

# Block 3 — Input Adapter

The Input Adapter translates the native encoder vector into Monarch space:

```text
e ∈ R^2048
      ↓
Input Adapter
      ↓
x ∈ R^1536
```

Formula:

```text
x = Adapter(e)
```

The current adapter shape is conceptually:

```text
LayerNorm(2048)
→ Linear(2048, 1536)
→ GELU
→ Linear(1536, 1536)
→ LayerNorm(1536)
```

Simple meaning:

```text
The adapter translates the encoder's representation into Monarch's internal representation.
```

---

# Block 4 — Thought Transformer

The Thought Transformer receives the adapted vector `x`.

Its job is not to solve the problem or generate language.

Its job is:

```text
organize the perceived meaning into an active Monarch thought
```

The current design uses learned latent thought tokens such as:

```text
[THOUGHT_GLOBAL]
[THOUGHT_VISUAL]
[THOUGHT_RELATIONAL]
[THOUGHT_CAUSAL]
[THOUGHT_TASK]
```

Conceptually:

```text
adapted input x + learned thought tokens
              ↓
       Thought Transformer
              ↓
       updated thought tokens
              ↓
          pooling/gating
              ↓
        ThoughtVector t
```

Formula:

```text
Z0 = [learned thought tokens ; x]
ZL = ThoughtTransformer(Z0)
t  = PoolOrGate(updated thought tokens)
```

Output:

```text
t ∈ R^1536
```

For the bridge example, the ThoughtVector roughly means:

```text
damaged infrastructure
+ repair requested
+ structural uncertainty
+ safety-sensitive situation
```

The ThoughtVector is an active meaning state. It is not text and it is not the answer.

---

# Block 5 — PersistentSelf

Monarch combines the current thought with a fixed-size runtime self state:

```text
ThoughtVector t ∈ R^1536
PersistentSelf s ∈ R^1536
```

Simple meaning:

```text
t = what this situation currently means
s = what Monarch currently carries about its capabilities and interaction state
```

The self state can represent information such as:

```text
capability estimates
recent interaction context
user/session context
safety-sensitive interaction tendencies
```

It is one bounded vector, not an unlimited memory list.

For a new user or session with no history:

```text
s0 = learned blank_self
blank_self ∈ R^1536
```

During training, `blank_self` is learned from cold-start examples. At runtime, each new session gets its own detached copy.

---

# Block 6 — Retrieval Query Head

The current thought and self state are converted into a memory-search key:

```text
[t ; s]
   ↓
Query Head
   ↓
q
```

Formula:

```text
q = normalize(f_q([t ; s]))
q ∈ R^1536
```

The ThoughtVector says:

```text
"This is a damaged bridge and repair is requested."
```

The Query Head reshapes that meaning into:

```text
"Find memories about structural failure, stabilization, inspection, and repair."
```

The normalized query and all memory keys live in the same learned retrieval-key space.

This alignment is trained with positive and negative retrieval examples using a contrastive objective.

---

# Block 7 — Explicit memory retrieval

There are exactly two explicit memory sources:

```text
1. Semantic memory
2. Episodic memory
```

Transformer weights still contain learned competence, but they are not treated as a third searchable memory database.

## Semantic memory

Semantic memory stores reusable concepts and procedures:

```text
load distribution
material failure
structural stabilization
proof strategies
stoichiometric relationships
```

Each semantic record contains:

```text
normalized key ∈ R^1536
value ∈ R^1536
metadata
```

Semantic keys are produced in the same learned retrieval-key space as `q`. For context-free concepts, the key encoder uses the learned `blank_self`.

Semantic lookup uses a trained FAISS IVF-PQ index or equivalent ANN backend:

```text
q
↓
trained IVF-PQ index
↓
top-k semantic IDs and similarity scores
↓
fetch values and metadata
↓
weighted semantic context m_sem
```

Important operational rule:

```text
IVF-PQ must be trained before semantic records are added.
```

The lifecycle is:

```text
collect representative normalized keys
→ train IVF centroids and PQ codebooks
→ verify index.is_trained
→ add the complete semantic key set
→ save the trained index with its key-encoder revision
```

Output:

```text
m_sem ∈ R^1536
```

## Episodic memory

Episodic memory stores specific past cases:

```text
a previous related problem
a failed attempt and its correction
a past safety-sensitive answer
user-specific context from an earlier interaction
```

Each episode contains:

```text
key: normalized Query Head output q from that interaction
value: compressed episode state ∈ R^1536
metadata: time, task, quality, importance, outcome, retrieval count
```

Episodic lookup uses HNSW or another dynamic ANN index:

```text
q
↓
HNSW index
↓
top-k episode IDs and scores
↓
fetch episode values
↓
weighted episodic context m_epi
```

Output:

```text
m_epi ∈ R^1536
```

Do not store `normalize(t)` as an episodic key. Retrieval uses Query Head outputs, so writes must use the same key space:

```text
episode.key = q.detach()
```

---

# Block 8 — Memory Fusion

The two retrieved memory contexts are combined:

```text
m_sem ∈ R^1536
m_epi ∈ R^1536
        ↓ concatenate
[m_sem ; m_epi] ∈ R^3072
        ↓
Memory Fusion MLP
        ↓
m ∈ R^1536
```

Formula:

```text
m = MemoryFusion([m_sem ; m_epi])
```

Simple meaning:

```text
Turn general knowledge and remembered cases into one clean memory context.
```

For the bridge example:

```text
m ≈ load failure + inspection + stabilization + relevant previous case
```

---

# Block 9 — Thought Assessment

Thought Assessment estimates five control signals:

```text
novelty
risk
confidence
importance
social context
```

Input:

```text
[t ; s ; m] ∈ R^4608
```

Architecture:

```text
[t ; s ; m]
     ↓
shared assessment trunk
     ↓
five separate scalar heads
```

Output:

```text
a = [novelty, risk, confidence, importance, social]
```

Memory comes before assessment because retrieval changes the meaning of these scores:

```text
close episodic matches may reduce novelty
strong relevant semantic support may increase confidence
retrieved safety concepts may increase risk
```

These heads require auxiliary labels or defensible self-supervised proxy losses. Their values must not be treated as meaningful before those training signals exist.

---

# Block 10 — Workspace formation

The workspace is Monarch's active problem state:

```text
ThoughtVector t
+ MemoryContext m
+ projected assessment a
        ↓
Workspace Builder
        ↓
w0 ∈ R^1536
```

Formula:

```text
a_vec = Project(a)
w0 = f_w([t ; m ; a_vec])
```

The workspace is not long-term memory. It is the current reasoning table.

For the bridge example:

```text
w0 ≈ damaged bridge
     + repair concepts
     + high risk
     + moderate confidence
     + safety-sensitive task
```

---

# Block 11 — Specialist Gate

The gate chooses which learned specialists should process the workspace:

```text
[w0 ; s]
   ↓
Specialist Gate
   ↓
probability for each expert
   ↓
top-k expert IDs and normalized top-k weights
```

Formula:

```text
g = softmax(f_gate([w0 ; s]))
```

The gate uses both `w0` and `s`:

```text
w0 describes the current problem
s supplies session and capability context
```

It does not route directly from raw input or from `t` alone.

The gate needs task pressure plus a load-balancing loss so one specialist does not absorb every task.

---

# Block 12 — Selected specialists

The selected experts receive the same active workspace:

```text
w0 → selected expert 1 → p1
w0 → selected expert 2 → p2
w0 → selected expert 3 → p3
```

The architecture may attach human-readable labels such as causal, spatial, planning, mathematical, or language for monitoring. The expert behavior itself is learned rather than hand-coded.

Specialists do not generate the final answer. They transform the workspace from different learned perspectives.

---

# Block 13 — Cross-specialist fusion

The selected specialist outputs interact before being merged:

```text
P = [p1 ; p2 ; p3]
       ↓
multi-head self-attention across selected experts
       ↓
P'
       ↓
gate-weighted pooling
       ↓
w1 ∈ R^1536
```

Formula:

```text
P' = Attention(P, P, P)
w1 = MLP(sum(topk_weight_i × P'_i))
```

Do not use an unweighted mean. The gate probabilities preserve the relative importance of the selected specialists.

For the bridge example:

```text
w1 ≈ damage geometry + failure implications + safe action sequence
```

---

# Block 14 — Fixed-depth Reasoning Transformer

This is the current locked Monarch v2 reasoning design:

```text
w1
↓
Reasoning Transformer layer 1
↓
layer 2
↓
layer 3
↓
layer 4
↓
layer 5
↓
layer 6
↓
h* ∈ R^1536
```

Formula:

```text
h* = ReasoningTransformer(w1)
```

This is one forward pass through a six-layer transformer stack.

It is not:

```text
a recursive reasoning loop
repeated applications of one shared backbone
adaptive-depth computation
an ACT halt loop
a reasoning-time memory re-retrieval loop
```

Each of the six layers has its own parameters and executes once.

The Thought Transformer and Reasoning Transformer perform different jobs:

```text
Thought Transformer:
  What is this situation fundamentally about?

Reasoning Transformer:
  What follows from this prepared situation?
```

For the bridge example, `h*` can represent:

```text
immediate safety warning
inspection requirement
stabilization before repair
need for load and material analysis
uncertainty boundaries
verification before reopening
```

`h*` is still an internal vector, not final text.

---

# Block 15 — Quality Head

The Quality Head estimates final answer quality:

```text
h*
↓
Quality Head
↓
final_quality ∈ [0, 1]
```

Formula:

```text
final_quality = sigmoid(f_quality(h*))
```

In the current implementation this is diagnostic only.

It does not:

```text
control a recursive loop
decide how many reasoning passes run
trigger reasoning-time re-retrieval
```

It requires a real training signal such as verified correctness, task success, reward labels, or preference data before it can be trusted.

---

# Block 16 — Output generation and output embedding

The reasoned state conditions the output path:

```text
h*
↓
output/decoder path
↓
decoder hidden states
↓
LM Head
↓
token logits
↓
generated text
```

The LM Head maps hidden states to vocabulary logits. Logits are used to choose tokens; they are not used as the output embedding.

The architecture separately defines:

```text
output_embedding = pooled decoder hidden states
output_embedding ∈ R^1536
```

During teacher-forced training, pool non-padding target-token hidden states. During inference, pool generated-token hidden states.

For the bridge example, the generated answer may express:

```text
do not use the bridge
obtain a structural inspection
stabilize before repair
design repairs from measured failure and load conditions
verify safety before reopening
```

---

# Block 17 — Episodic write

After the interaction, Monarch may store a compressed episode.

Do not write every interaction automatically.

Use the assessment's importance signal and the trained quality estimate when available.

Episode value:

```text
[h* ; output_embedding ; assessment ; final_quality]
                    ↓
Episode Compressor
                    ↓
episode_value ∈ R^1536
```

Episode key:

```text
episode_key = q.detach()
```

Before adding a new record, search the top-k HNSW neighbors:

```text
if the best neighbor exceeds the deduplication threshold:
    update the existing record
else:
    add a new record
```

Stored record:

```text
episode = {
  key: normalized q,
  value: 1536-d compressed episode value,
  metadata: {
    importance,
    final_quality,
    timestamp,
    retrieval_count,
    domain
  }
}
```

The `1536`-d episode value ensures episodic retrieval has the same width as semantic retrieval before Memory Fusion.

---

# Block 18 — Bounded self update

The interaction can update the runtime self state:

```text
ThoughtVector t
+ ReasonedState h*
+ output_embedding
+ assessment
+ final_quality
        ↓
Experience Builder
        ↓
experience ∈ R^1536
```

Then:

```text
s_candidate = GRUCell(experience, s_old)
alpha = sigmoid(f_alpha(assessment))
s_new = (1 - alpha)s_old + alpha s_candidate
```

Initialize the alpha-head bias near `-3`:

```text
sigmoid(-3) ≈ 0.05
```

This keeps early updates small and prevents a single interaction from replacing the entire self state.

The self vector is bounded runtime state. It is not a replacement for semantic or episodic memory.

---

# Complete final graph

```text
Raw text / image / audio / video / document
        ↓
Frozen nvidia/omni-embed-nemotron-3b Multimodal Encoder
        ↓
Native embedding e ∈ R^2048
        ↓
Store native FP16 vector + metadata
        ↓
Input Adapter: 2048 → 1536
        ↓
Thought Transformer + learned latent thought tokens
        ↓
ThoughtVector t ∈ R^1536
        ↓
PersistentSelf s ∈ R^1536
new session: s = learned blank_self
        ↓
Query Head
q = normalize(f_q([t ; s]))
        ↓
Semantic Retrieval through trained FAISS IVF-PQ
m_sem ∈ R^1536

Episodic Retrieval through HNSW
m_epi ∈ R^1536
        ↓
Memory Fusion
m = f_m([m_sem ; m_epi]) ∈ R^1536
        ↓
Thought Assessment
a = [novelty, risk, confidence, importance, social]
        ↓
Workspace Builder
w0 = f_w([t ; m ; Project(a)])
        ↓
Specialist Gate
g = softmax(f_gate([w0 ; s]))
        ↓
Top-k learned specialists
p_i = Expert_i(w0)
        ↓
Cross-specialist attention + gate-weighted pooling
w1 ∈ R^1536
        ↓
ONE fixed-depth Reasoning Transformer pass
six distinct layers, no recurrence or halt loop
        ↓
ReasonedState h* ∈ R^1536
        ↓
Quality Head (diagnostic until trained)
        ↓
Output decoder + LM Head
        ↓
token logits → generated output
        ↓
output_embedding = pooled decoder hidden states ∈ R^1536
        ↓
Optional episodic write
key = q.detach()
value ∈ R^1536
        ↓
Bounded self update
s_new = (1 - alpha)s_old + alpha s_candidate
```

---

# Training dependencies that remain explicit

The blocks are architecturally defined, but these outputs require real learning signals:

```text
Query Head:
  contrastive retrieval alignment for semantic and episodic keys

Thought Assessment:
  auxiliary labels or defensible self-supervised proxies

Specialist Gate:
  task loss plus load-balancing loss

Quality Head:
  verified-answer, task-success, reward, or preference labels
```

Until those signals exist, the corresponding outputs must not be treated as trustworthy simply because the modules return numbers.
