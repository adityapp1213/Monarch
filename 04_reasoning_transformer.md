# Monarch Reasoning Transformer v2

The current Monarch v2 architecture uses a standard transformer for reasoning.

Decision lock:

```text
one forward pass
through one fixed-depth transformer stack
currently six distinct layers
```

“One transformer” does not mean one physical transformer layer. It means one standard transformer module, containing a fixed stack of layers, invoked once. There is no weight-tied recurrence, adaptive pass count, ACT halt gate, or reasoning-time re-retrieval loop.

Old recursive idea:

```text
h0 → h1 → h2 → h3 → ... → h*
```

Current Monarch v2 decision:

```text
w1 → Reasoning Transformer → h*
```

This is simpler, faster, easier to train, easier to debug, and more realistic for the first build.

---

# Where reasoning starts

The reasoning block starts here:

```text
w1 = merged workspace state
```

At this point, `w1` already contains:

```text
ThoughtVector
+ retrieved memory
+ risk / novelty / confidence scores
+ selected specialist outputs
```

For the broken bridge case:

```text
w1 ≈ damaged bridge
     + structural risk
     + repair concepts
     + planning frame
     + safety-first control signal
```

So the reasoning block does not start from raw image/text.

It starts from an already-prepared internal state.

---

# What goes in?

## Input 1 — Workspace state

```text
w1 ∈ R^1536
```

This is the main input.

It is the compressed active problem state:

```text
w1 =
"broken bridge + likely structural failure + repair needed + safety risk"
```

## Input 2 — Optional token context

If the model also needs token-level context for language generation, it can use:

```text
x_tokens = token embeddings
```

Example:

```text
"How do I fix this?"
```

The reasoning block can then use:

```text
workspace meaning + token sequence
```

For the initial implementation, use only `w1`.

## Input 3 — Assessment signals

From Thought Assessment:

```text
novelty
risk
confidence
importance
social
```

These can condition the workspace before reasoning or be passed to a quality/output-conditioning layer.

They do not need to control a recursive loop yet.

---

# What happens inside?

Locked implementation:

```text
h* = ReasoningTransformer(w1)
```

Expanded:

```text
w1 → layer 1 → layer 2 → layer 3 → layer 4 → layer 5 → layer 6 → h*
```

Every layer has its own parameters and executes once.

The Reasoning Transformer turns the active workspace into a final reasoned state.

For broken bridge:

```text
input w1:
  damaged bridge
  repair concepts
  safety risk
  planning frame

output h*:
  safety warning
  inspection required
  possible failure categories
  stabilization first
  repair after load analysis
  uncertainty boundaries
```

---

# What comes out?

The output is:

```text
h* ∈ R^1536
```

This is still a vector.

It is not final text.

It represents:

```text
the answer plan before language generation
```

Then:

```text
h* → LMHead → token logits → text answer
```

---

# Why this is not the same as the Thought Transformer

The Thought Transformer answers:

```text
What is this input fundamentally about?
```

The Reasoning Transformer answers:

```text
What follows from this active situation?
```

Example:

```text
Thought Transformer:
  broken bridge + repair task + safety risk

Reasoning Transformer:
  do not use bridge
  inspect structure
  stabilize before repair
  calculate loads
  reopen only after verification
```

The first forms meaning.

The second forms a solution state.

---

# Why recursion was originally considered

Recurrence gives adaptive compute.

Example:

```text
"What is 2 + 2?"
```

Maybe 1 to 2 passes.

```text
"How do I fix this broken bridge?"
```

Maybe 6 to 8 passes.

```text
"Design a safe city for blind people."
```

Maybe 10 to 12 passes.

So recurrence can let hard problems use more compute:

```text
easy problem → cheap
hard problem → deeper reasoning
```

---

# Why Monarch v2 does not use recursion

A normal transformer is better for the first build because it is:

```text
faster
simpler
more standard
more parallel
easier to train
easier to debug
less likely to become unstable
```

Recursive reasoning has costs:

```text
slower
harder to train
harder to debug
more moving parts
requires reliable halt/quality signals
can become unstable
```

Since the QualityHead training signal is not fully defined yet, recursion would add failure modes too early.

---

# Current implementation

```python
class ReasoningTransformer(nn.Module):
    def __init__(self, d_model=1536, n_layers=6, n_heads=12):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, w1):
        h = w1
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)
```

This produces:

```text
h* = final reasoned state
```

---

# Warm-start option

Do not necessarily train the Reasoning Transformer from random initialization.

You can initialize it from the Thought Transformer:

```python
reasoning_transformer.load_state_dict(
    thought_transformer.state_dict(),
    strict=False,
)
```

Then let it specialize.

Mental model:

```text
Thought Transformer:
  specializes in concept formation

Reasoning Transformer:
  specializes in solution formation
```

They can start similar, then diverge.

---

# Shared backbone option

A parameter-efficient version:

```text
Shared Transformer Backbone
        ↓
        ├── Thought Head → ThoughtVector
        └── Reasoning Head → ReasonedState
```

This saves parameters.

For implementation clarity, Monarch v2 can use two modules:

```text
ThoughtTransformer
ReasoningTransformer
```

Warm-start the reasoning module from the thought module if useful.

---

# Separate future research option (not part of Monarch v2)

Later, after the QualityHead is trained and reliable:

```text
w1
↓
Reasoning Transformer pass 1
↓
Quality check
↓
Reasoning Transformer pass 2 if needed
↓
Quality check
↓
h*
```

This is not part of the current Monarch build or training plan. It would require a separate future design decision after QualityHead has a validated training signal.

Recommended evolution:

```text
Phase 1:
  normal Reasoning Transformer

Phase 2:
  Reasoning Transformer + reliable QualityHead

Phase 3:
  optional recurrence / adaptive compute
```
