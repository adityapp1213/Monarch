# Downstream Blocks After the ThoughtVector

Start here:

```text
ThoughtVector t
t = [2.5, 1.1, -0.6, ...]
meaning ≈ damaged bridge + repair needed + safety risk
```

The ThoughtVector is already in Monarch space:

```text
t ∈ R^1536
```

Everything below consumes this vector.

---

# Block 1 — Persistent Self

Draw:

```text
ThoughtVector t
[2.5, 1.1, -0.6, ...]

        +

PersistentSelf s
[0.3, -1.2, 0.8, ...]

        ↓

State Pair [t ; s]
```

## What this means

The model has two states:

```text
t = what is happening now
s = what the model currently carries about itself
```

The self vector is fixed-size:

```text
s ∈ R^1536
```

Internally it can be structured:

```text
s = [ capability slice | recent-context slice | social/context slice ]
```

Example:

```text
capability slice:
  "how good am I at engineering?"

recent-context slice:
  "what have we been talking about?"

social/context slice:
  "is this user-facing and safety-sensitive?"
```

The self vector is not an unbounded memory list. It is one learned runtime vector.

For a new user with no history, initialize it from a learned default:

```text
s0 = blank_self
blank_self ∈ R^1536
```

`blank_self` is trained across cold-start examples. At runtime, each new session receives a detached copy; the small initial self-update alpha then provides a warm-up period instead of allowing the first interaction to overwrite the state.

---

# Block 2 — Query Vector

Draw:

```text
[t ; s]
   ↓
Query Head
   ↓
q
```

Formula:

```text
q = f_q([t ; s])
```

Where:

```text
t ∈ R^1536
s ∈ R^1536
q ∈ R^1536
```

## What this means

The query vector is not exactly the ThoughtVector.

It is a transformed version of the ThoughtVector made for memory retrieval.

The ThoughtVector says:

```text
damaged bridge + repair needed
```

The query vector asks:

```text
what memories are useful for this?
```

Example:

```text
t = damaged-infrastructure-fix-needed

q = search for:
    load distribution
    structural failure
    concrete cracking
    bridge stabilization
```

## Normalization rule

For cosine retrieval, normalize the query:

```text
q_norm = q / ||q||
```

This is required because semantic and episodic memory keys are also normalized at write time.

---

# Block 3 — Memory Retrieval

Draw:

```text
q
│
├── Semantic Memory
│
└── Episodic Memory
```

Only two explicit memory sources exist:

```text
semantic memory = reusable concepts and procedures
episodic memory = past cases
```

No third "weight memory" block.

The transformer parameters still contain learned knowledge, but they are not queried like a database. They are the computation substrate.

---

## Block 3.1 — Semantic Memory

Semantic memory stores reusable concepts and procedures.

Example:

```text
key:   normalized vector for "load_distribution"
value: usable concept vector
meta:  {domain: physics/civil, confidence: 0.91}
```

Search is conceptually:

```text
score_i = cosine(q_norm, key_i_norm)
```

But implementation must not scan every key.

Actual implementation:

```text
q_norm
 ↓
FAISS IVF-PQ semantic index
 ↓
top-k IDs
 ↓
fetch values + metadata
```

Then combine values:

```text
m_sem = Σ softmax(score_i) × value_i
```

Simple meaning:

```text
Semantic memory gives general knowledge chunks.
```

For broken bridge:

```text
bridge repair
load bearing
concrete failure
stabilization
inspection
```

---

## Block 3.2 — Episodic Memory

Episodic memory stores past cases.

Each episode:

```text
episode = {
  key: normalized Query Head output from the old interaction,
  value: compressed past reasoning state in R^1536,
  metadata: time, task, quality, outcome, retrieval_count
}
```

Search is conceptually:

```text
score_i = cosine(q_norm, episode_key_i_norm)
```

The episode key and retrieval query therefore live in the same learned space:

```text
q = normalize(f_q([t ; s]))
episode_key = q.detach()
```

Do not store `normalize(t)` directly in this index. Query Head alignment is trained with positive/negative retrieval pairs and a contrastive loss. Semantic-memory keys must be produced by the same key encoder, using `blank_self` when no user state applies.

Actual implementation:

```text
q_norm
 ↓
HNSW episodic index
 ↓
top-k episode IDs
 ↓
fetch values + metadata
```

If similar case exists:

```text
retrieved:
"last bridge-like case required safety warning before repair advice"
```

If not:

```text
episodic retrieval = weak / empty
```

Semantic memory asks:

```text
what general concepts are relevant?
```

Episodic memory asks:

```text
have I handled a similar situation before?
```

---

## Block 3.3 — Memory Index

Do not scan every memory manually.

Use:

```text
Semantic Memory → FAISS IVF-PQ
Episodic Memory → HNSW
```

FAISS IVF-PQ is not usable immediately after construction. Before adding semantic records:

```text
1. collect a representative sample of normalized semantic keys
2. train IVF centroids and product-quantizer codebooks
3. verify index.is_trained
4. add the full semantic key set
5. persist the trained index and its key-encoder revision
```

If the key encoder or key distribution changes materially, retrain and rebuild the semantic index.

Draw:

```text
q_norm
↓
ANN Index
↓
Top-k memory IDs
↓
Fetch values + metadata
```

The ID is not the search algorithm.

The index is the search algorithm.

The ID is only a pointer returned after the index finds nearby vectors.

---

# Block 4 — Memory Fusion

Draw:

```text
m_sem
+
m_epi
  ↓
Memory Fusion MLP
  ↓
m
```

Formula:

```text
m = f_m([m_sem ; m_epi])
```

Dimension contract:

```text
m_sem ∈ R^1536
m_epi ∈ R^1536
[m_sem ; m_epi] ∈ R^3072
```

Episode compression must output `1536` dimensions. The current design does not store `768`-d episode values.

## What this means

You do not send two messy memory streams forward.

You compress both into one clean memory context:

```text
m = useful retrieved context
```

For broken bridge:

```text
m =
load failure
+ stabilization
+ concrete repair
+ possible past bridge case
```

---

# Block 5 — Thought Assessment

This replaces vague emotion.

Draw:

```text
t + s + m
   ↓
Shared Assessment Trunk
   ↓
Separate Scalar Heads
   ↓
a
```

Formula:

```text
z_a = f_trunk([t ; s ; m])
novelty    = f_novelty(z_a)
risk       = f_risk(z_a)
confidence = f_confidence(z_a)
importance = f_importance(z_a)
social     = f_social(z_a)
```

Where:

```text
a = {novelty, risk, confidence, importance, social}
```

## Why split into separate heads

A single `4608 → 5` MLP is too compressed.

Better:

```text
[t ; s ; m] ∈ R^4608
        ↓
shared trunk to 256 or 512 dims
        ↓
5 small heads
```

Each scalar has its own head.

That means the model does not have to learn five different meanings through one tiny bottleneck.

## Why memory comes before assessment

Novelty and risk depend on retrieval.

Novelty:

```text
If episodic memory finds close matches → low novelty
If no close matches → high novelty
```

Formula:

```text
novelty = 1 - max cosine(q_norm, episodic_keys_topk)
```

Risk:

```text
risk = learned score from t + semantic memory
```

Example:

```text
risk = high
because semantic memory retrieved:
structural failure
collapse risk
public safety
```

Confidence:

```text
confidence = high if retrieved support is strong
confidence = low if memories are weak or conflicting
```

---

# Block 6 — Workspace Formation

Draw:

```text
ThoughtVector t
+
Memory m
+
Assessment a
        ↓
Workspace w0
```

Formula:

```text
w0 = f_w([t ; m ; a_vec])
```

Where:

```text
a_vec = projection of the 5 assessment scalars into R^1536
```

## What this means

Workspace is the model's active working state.

It contains:

```text
current meaning
+ retrieved knowledge
+ control signals
```

For broken bridge:

```text
w0 =
damaged bridge
+ repair concepts
+ high risk
+ moderate confidence
+ safety-sensitive task
```

Workspace is not memory.

Workspace is the current reasoning table.

---

# Block 7 — Specialist Gate

Draw:

```text
w0 + s
  ↓
Specialist Gate
  ↓
specialist scores
```

Formula:

```text
g = softmax(W_g [w0 ; s])
```

Route on `[w0 ; s]`, not only `w0` and not raw `t`.

Why:

```text
w0 contains the current problem
s contains user/session/capability context
```

For user-adapted inference, the self vector matters.

Example:

```text
causal      0.91
planning    0.88
spatial     0.84
language    0.72
physics     0.62
math        0.20
```

Top-k:

```text
causal + planning + spatial
```

Important:

```text
train with task loss + load-balancing loss
```

So specialists do not collapse into one expert doing everything.

---

# Block 8 — Specialists Process Workspace

Draw:

```text
w0
├── causal specialist   → c
├── spatial specialist  → sp
└── planning specialist → p
```

Formula:

```text
c  = Expert_causal(w0)
sp = Expert_spatial(w0)
p  = Expert_planning(w0)
```

Meaning:

```text
causal:
  what failed?
  what follows from the failure?
  what intervention reduces risk?

spatial:
  where is the damage?
  what structure matters?
  what geometry matters?

planning:
  what happens first?
  inspect?
  stabilize?
  repair?
  verify?
```

They do not generate the final answer.

They reshape the workspace.

---

# Block 9 — Cross-Specialist Fusion

Draw:

```text
c + sp + p
    ↓
Cross-Attention
    ↓
Gate-weighted pooling
    ↓
merged specialist state w1
```

Make attention explicit:

```text
P = [c ; sp ; p]

Q = W_Q P
K = W_K P
V = W_V P

A = softmax(QKᵀ / sqrt(d))

P' = A V
```

Then pool using the gate probabilities:

```text
weights = topk_gate_probs
pooled = Σ weights_i × P'_i
w1 = MLP(pooled)
```

## Why weighted pooling

Do not use simple mean pooling.

If causal is high-signal and spatial is weak, mean pooling dilutes causal equally.

Gate-weighted pooling keeps stronger experts stronger.

Simple meaning:

```text
Each specialist looks at the others.
Then the gate decides how much each one contributes.
```

For broken bridge:

```text
w1 =
damage geometry
+ failure chain
+ repair sequence
```

---

# Block 10 — Reasoning Transformer

Current Monarch v2 decision:

```text
w1 → Reasoning Transformer → h*
```

This means one forward pass through a fixed six-layer transformer stack. It is not one physical layer, and it is not a recursive/recurrent loop. Each layer has its own parameters and runs once.

Explicit non-features:

```text
no repeated weight-tied backbone passes
no ACT/adaptive halt gate
no reasoning-time memory re-retrieval loop
no feeding h* back into the reasoning input
```

The reasoning transformer receives the merged workspace and produces the final reasoned state.

For broken bridge:

```text
input w1:
  damage geometry
  failure chain
  repair sequence
  high risk

output h*:
  safety warning
  inspection needed
  likely failure categories
  stabilization before repair
  repair after load analysis
  uncertainty boundaries
```

Formula:

```text
h* = ReasoningTransformer(w1)
```

This is easier to implement and train than recurrence and is the locked Monarch v2 design.

---

# Block 11 — Quality Head

Draw:

```text
h*
↓
Quality Head
↓
final_quality
```

Formula:

```text
final_quality = sigmoid(f_quality(h*))
```

Current role:

```text
confidence / quality estimator only
```

Do not rely on this for behavior unless a training signal exists.

Required future training signal:

```text
reward model
human/AI preference labels
answer verification labels
task success labels
```

If quality is low, the model can respond:

```text
I need more information.
```

But this only makes sense if quality has been trained.

---

# Block 12 — Output Head

Draw:

```text
h*
↓
LM Head
↓
token probabilities
↓
text answer
```

Formula:

```text
logits = LMHead(h*)
```

Then decoding produces text.

For broken bridge:

```text
1. Do not use the bridge.
2. Get a structural inspection.
3. Identify damage type.
4. Stabilize before repair.
5. Design repair using load calculations.
6. Reopen only after verification.
```

The model does not answer directly from `t`.

It answers from:

```text
h* = final reasoned state
```

---

# Block 13 — Episodic Write

After output:

```text
t + h* + output_embedding + final_quality + assessment
        ↓
Episode Writer
```

`output_embedding` has one precise meaning:

```text
output_embedding = normalized/pooled decoder hidden states
output_embedding ∈ R^1536
```

During teacher-forced training, pool the decoder hidden states over non-padding target tokens. During inference, pool the hidden states of generated tokens. Never use raw vocabulary logits as `output_embedding`.

Do not write every interaction.

Compute:

```text
importance = sigmoid(f_imp([t ; h* ; final_quality ; a]))
```

Deduplication must not scan all keys.

Use the top-k HNSW neighbors already returned by episodic retrieval:

```text
if max cosine(q_norm, topk_episode_keys) > dedup_threshold:
    update existing episode
else:
    write new episode
```

Store:

```text
episode = {
  key: q.detach(),
  value: f_episode([h* ; output_embedding ; assessment ; final_quality]),
  metadata: {
    importance,
    timestamp,
    final_quality,
    retrieval_count,
    domain
  }
}
```

Important:

```text
f_episode = learned projection MLP
```

Example:

```text
[h* ; output_embedding ; assessment ; final_quality] → 1536-d episode value
```

---

# Block 14 — Self Update

Draw:

```text
old self s
+
experience vector x_exp
        ↓
bounded GRU update
        ↓
new self s'
```

Experience vector is explicit:

```text
x_exp = f_exp([t ; h* ; output_embedding ; a ; final_quality])
```

Here `output_embedding ∈ R^1536`, so the experience builder receives `3 × 1536 + 5 + 1` input features and returns a `1536`-d experience vector.

Formula:

```text
s_candidate = GRUCell(x_exp, s)

α = sigmoid(Wα(a) + bα)

s' = (1 - α)s + αs_candidate
```

Initialization rule:

```text
initialize bα ≈ -3
```

Because:

```text
sigmoid(-3) ≈ 0.05
```

This prevents chaotic early self drift.

Routine interaction:

```text
α ≈ 0.02 to 0.05
```

Important interaction:

```text
α may rise higher after training
```

The self vector changes, but does not collapse into the latest interaction.

---

# Final cleaned downstream graph

```text
ThoughtVector t
        ↓
PersistentSelf s
        ↓
Query Head
q = normalize(f_q([t ; s]))
        ↓
Semantic Retrieval
m_sem = semantic_index.search(q)

Episodic Retrieval
m_epi = episodic_index.search(q)
        ↓
Memory Fusion
m = f_m([m_sem ; m_epi])
        ↓
Thought Assessment
z_a = f_trunk([t ; s ; m])
a = separate_scalar_heads(z_a)
        ↓
Workspace
w0 = f_w([t ; m ; a_vec])
        ↓
Specialist Gate
g = softmax(W_g [w0 ; s])
        ↓
Top-k Specialists
p_i = Expert_i(w0)
        ↓
Cross-Specialist Fusion
P' = Attention(P)
w1 = gate_weighted_pool(P', topk_probs)
        ↓
Reasoning Transformer
h* = ReasoningTransformer(w1)
        ↓
Quality Head
final_quality = f_quality(h*)
        ↓
Output Head
logits = LMHead(h*)
        ↓
Episodic Write
dedup via top-k HNSW neighbors
key = q.detach()
value = f_episode([h* ; output_embedding ; assessment ; final_quality])
        ↓
Bounded Self Update
x_exp = f_exp([t ; h* ; output_embedding ; a ; final_quality])
s' = (1 - α)s + αs_candidate
```
