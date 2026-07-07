# Monarch Implementation Notes v2

This file contains corrected implementation-level details.

Main fixes included here:

- Actual indexed memory classes, not black-box retrieval only.
- Query vectors and memory keys are normalized for cosine retrieval.
- Episodic keys are normalized at write time.
- Episodic keys are Query Head outputs, so writes and lookups share one learned key space.
- Episodic values are always `d_model` wide at fusion time.
- `output_embedding` is a pooled decoder hidden state in Monarch space, never logits.
- FAISS IVF-PQ has an explicit train-before-add lifecycle.
- New users initialize from a learned blank-self vector.
- Episodic dedup checks top-k HNSW neighbors, not all keys.
- ThoughtAssessment uses shared trunk + per-scalar heads.
- SpecialistGate routes on `[w0 ; s]`.
- SpecialistFusion uses gate-weighted pooling.
- Self-update alpha is biased small at initialization.
- `experience_vector` is explicitly defined.
- QualityHead is marked as requiring a real training signal.

---

# Recommended dimensions

```python
d_model = 1536
encoder_dim = 2048  # example, depends on encoder
```

All Monarch-space vectors:

```text
ThoughtVector t      ∈ R^1536
SelfVector s         ∈ R^1536
QueryVector q        ∈ R^1536
Memory keys          ∈ R^1536
MemoryContext m      ∈ R^1536
Workspace w0, w1     ∈ R^1536
ReasonedState h*     ∈ R^1536
```

Store external encoder vectors in native dimension. Project during training/inference.

---

# Imports

```python
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
```

FAISS/HNSW imports depend on runtime:

```python
# import faiss
# import hnswlib
```

---

# Input Adapter

```python
class InputAdapter(nn.Module):
    def __init__(self, encoder_dim: int, d_model: int):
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

---

# Query Head

```python
class QueryHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t, s):
        q = self.net(torch.cat([t, s], dim=-1))
        return F.normalize(q, dim=-1)
```

`q` is normalized because retrieval uses cosine similarity.

Use this same head/key space for writes. An episodic record created by the current interaction stores `q.detach()` as its key, not `normalize(t)`. Train this space with contrastive retrieval supervision. For context-free semantic concepts, construct keys with the same head and a learned `blank_self`.

---

# Persistent Self initialization

```python
class PersistentSelf(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.blank_self = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.blank_self, mean=0.0, std=0.02)

    def new_user(self, batch_size: int, device=None):
        # Keep gradients while learning the shared cold-start state.
        # Runtime sessions receive a detached private copy.
        base = self.blank_self if self.training else self.blank_self.detach()
        s0 = base.to(device=device)
        return s0.unsqueeze(0).expand(batch_size, -1).clone()
```

The learned default is shared during training. A runtime session keeps its own detached copy and updates it with `BoundedSelfUpdate`; it must not mutate the global parameter.

---

# Memory record format

```python
class MemoryRecord:
    def __init__(self, key, value, metadata):
        # key must already be normalized and in Monarch space
        self.key = key
        self.value = value
        self.metadata = metadata
```

Rule:

```python
key = F.normalize(key, dim=-1)
```

Do this at write time for both semantic and episodic memory.

---

# Indexed semantic memory

Semantic memory is mostly static. Use FAISS IVF-PQ or another ANN backend.

IVF-PQ requires offline index training. Collect a representative sample of normalized semantic keys, call the backend's `train()` method, verify `is_trained`, and only then add records. Persist the trained index together with the Query Head/key-encoder revision. Rebuild it when that encoder or the semantic-key distribution changes materially.

Below is a backend-shaped implementation. The important point is that `search()` is indexed, not a Python loop.

```python
class SemanticMemoryIndex:
    def __init__(self, d_model: int, backend):
        self.d_model = d_model
        self.backend = backend          # e.g. FAISS IVF-PQ index
        self.records = {}               # id -> MemoryRecord
        self.next_id = 0

    def train(self, representative_keys):
        keys = F.normalize(representative_keys, dim=-1)
        self.backend.train(keys.detach().cpu().numpy())
        if not self.backend.is_trained:
            raise RuntimeError("IVF-PQ training did not complete")

    def add(self, key, value, metadata):
        if not self.backend.is_trained:
            raise RuntimeError("Train the IVF-PQ index before add()")
        key = F.normalize(key, dim=-1)
        idx = self.next_id
        self.next_id += 1

        self.records[idx] = MemoryRecord(
            key=key.detach().cpu(),
            value=value.detach().cpu(),
            metadata=metadata,
        )

        # backend.add expects normalized key vector and id
        self.backend.add(key.detach().cpu().numpy(), idx)
        return idx

    def search(self, q, top_k: int = 16):
        q = F.normalize(q, dim=-1)
        ids, scores = self.backend.search(q.detach().cpu().numpy(), top_k)
        results = []
        for idx, score in zip(ids, scores):
            if idx in self.records:
                results.append((idx, float(score), self.records[idx]))
        return results
```

---

# Indexed episodic memory

Episodic memory is dynamic. Use HNSW or a backend that supports fast insertion.

```python
class EpisodicMemoryIndex:
    def __init__(self, d_model: int, backend, capacity: int = 200_000):
        self.d_model = d_model
        self.backend = backend          # e.g. HNSW index
        self.capacity = capacity
        self.records = {}
        self.next_id = 0

    def search(self, q, top_k: int = 16):
        q = F.normalize(q, dim=-1)
        ids, scores = self.backend.search(q.detach().cpu().numpy(), top_k)
        results = []
        for idx, score in zip(ids, scores):
            if idx in self.records:
                results.append((idx, float(score), self.records[idx]))
        return results

    def add_or_update(self, key, value, metadata, dedup_threshold: float = 0.92, top_k: int = 16):
        key = F.normalize(key, dim=-1)

        # Dedup uses only top-k ANN neighbors, not a full scan.
        neighbors = self.search(key, top_k=top_k)
        if neighbors:
            best_id, best_score, best_record = max(neighbors, key=lambda x: x[1])
            if best_score > dedup_threshold:
                self.records[best_id].value = value.detach().cpu()
                self.records[best_id].metadata.update(metadata)
                self.records[best_id].metadata["retrieval_count"] = (
                    self.records[best_id].metadata.get("retrieval_count", 0) + 1
                )
                return best_id, "updated"

        if len(self.records) >= self.capacity:
            self.evict_one()

        idx = self.next_id
        self.next_id += 1
        self.records[idx] = MemoryRecord(
            key=key.detach().cpu(),
            value=value.detach().cpu(),
            metadata=metadata,
        )
        self.backend.add(key.detach().cpu().numpy(), idx)
        return idx, "added"

    def evict_one(self):
        # Simple version: evict low-importance, old, low-retrieval records.
        def eviction_score(item):
            idx, rec = item
            importance = rec.metadata.get("importance", 0.0)
            retrieval_count = rec.metadata.get("retrieval_count", 0)
            timestamp = rec.metadata.get("timestamp", 0.0)
            return (importance, retrieval_count, timestamp)

        idx_to_remove, _ = min(self.records.items(), key=eviction_score)
        del self.records[idx_to_remove]
        self.backend.remove(idx_to_remove)
```

---

# Memory API

The model calls this clean API, but the API uses real indexes internally.

```python
class MemoryAPI:
    def __init__(self, semantic_index, episodic_index, d_model: int):
        self.semantic = semantic_index
        self.episodic = episodic_index
        self.empty = torch.zeros(d_model)

    def _weighted_context(self, results):
        if not results:
            return self.empty

        scores = torch.tensor([r[1] for r in results], dtype=torch.float32)
        weights = torch.softmax(scores, dim=0)
        values = torch.stack([r[2].value.float() for r in results], dim=0)
        return (weights.unsqueeze(-1) * values).sum(dim=0)

    def retrieve_semantic(self, q, top_k=16):
        results = self.semantic.search(q, top_k=top_k)
        return self._weighted_context(results), results

    def retrieve_episodic(self, q, top_k=16):
        results = self.episodic.search(q, top_k=top_k)
        return self._weighted_context(results), results
```

---

# Memory Fusion

```python
class MemoryFusion(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, m_sem, m_epi):
        return self.net(torch.cat([m_sem, m_epi], dim=-1))
```

---

# Thought Assessment with separate heads

```python
class ThoughtAssessment(nn.Module):
    def __init__(self, d_model: int, hidden: int = 512):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.novelty = nn.Linear(hidden, 1)
        self.risk = nn.Linear(hidden, 1)
        self.confidence = nn.Linear(hidden, 1)
        self.importance = nn.Linear(hidden, 1)
        self.social = nn.Linear(hidden, 1)

    def forward(self, t, s, m):
        z = self.trunk(torch.cat([t, s, m], dim=-1))
        return torch.cat([
            torch.sigmoid(self.novelty(z)),
            torch.sigmoid(self.risk(z)),
            torch.sigmoid(self.confidence(z)),
            torch.sigmoid(self.importance(z)),
            torch.sigmoid(self.social(z)),
        ], dim=-1)
```

Order:

```text
[novelty, risk, confidence, importance, social]
```

---

# Workspace Builder

```python
class WorkspaceBuilder(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.assess_proj = nn.Linear(5, d_model)
        self.net = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, t, m, a):
        a_vec = self.assess_proj(a)
        return self.net(torch.cat([t, m, a_vec], dim=-1))
```

---

# Specialist Gate using `[w0 ; s]`

```python
class SpecialistGate(nn.Module):
    def __init__(self, d_model: int, n_experts: int = 16, top_k: int = 3):
        super().__init__()
        self.top_k = top_k
        self.proj = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_experts),
        )

    def forward(self, w0, s):
        scores = self.proj(torch.cat([w0, s], dim=-1))
        probs = torch.softmax(scores, dim=-1)
        topk_probs, topk_ids = torch.topk(probs, self.top_k, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return probs, topk_ids, topk_probs
```

---

# Specialist Fusion with gate-weighted pooling

```python
class SpecialistFusion(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            batch_first=True,
        )
        self.out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, specialist_outputs, topk_probs):
        # specialist_outputs: list of tensors [B, D]
        P = torch.stack(specialist_outputs, dim=1)  # [B, K, D]
        P2, _ = self.attn(P, P, P)
        weights = topk_probs.unsqueeze(-1)          # [B, K, 1]
        pooled = (P2 * weights).sum(dim=1)          # [B, D]
        return self.out(pooled)
```

---

# Reasoning Transformer

```python
class ReasoningTransformer(nn.Module):
    def __init__(self, d_model: int = 1536, n_layers: int = 6, n_heads: int = 12):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, w1):
        # One fixed-depth forward pass. Each layer is distinct and runs once.
        # No recurrence, adaptive halt loop, or reasoning-time re-retrieval.
        h = w1
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)
```

This is one forward pass through a fixed-depth stack in v1, not a recursive/recurrent loop. `n_layers=6` means six distinct layers, not six applications of shared weights.

---

# Quality Head

```python
class QualityHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )

    def forward(self, h_star):
        return torch.sigmoid(self.net(h_star))
```

Important:

```text
QualityHead requires a real training signal.
```

Acceptable training signals later:

```text
reward model labels
preference data
verified-answer labels
task success/failure labels
self-consistency checks
```

Until then, use it as a diagnostic estimate, not a trusted controller.

---

# Episode Compressor

```python
class EpisodeCompressor(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(2 * d_model + 5 + 1),
            nn.Linear(2 * d_model + 5 + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, h_star, output_embedding, assessment, final_quality):
        x = torch.cat([h_star, output_embedding, assessment, final_quality], dim=-1)
        return self.net(x)
```

The stored/retrieved episode value is always `d_model`. Therefore `m_epi` and `m_sem` have identical width at Memory Fusion.

---

# Output embedding

`output_embedding` is not `logits`. It is a pooled representation of decoder hidden states:

```python
class OutputStatePool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, decoder_hidden, token_mask):
        # decoder_hidden: [B, T, D], token_mask: [B, T]
        weights = token_mask.to(decoder_hidden.dtype).unsqueeze(-1)
        pooled = (decoder_hidden * weights).sum(dim=1)
        pooled = pooled / weights.sum(dim=1).clamp_min(1.0)
        return self.norm(pooled)  # [B, D]
```

Pool non-padding target-token states during teacher forcing and generated-token states during inference.

---

# Experience Vector

Explicit definition:

```python
class ExperienceBuilder(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(3 * d_model + 5 + 1),
            nn.Linear(3 * d_model + 5 + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, t, h_star, output_embedding, assessment, final_quality):
        return self.net(torch.cat([
            t, h_star, output_embedding, assessment, final_quality
        ], dim=-1))
```

This is the `experience_vector` used in self update.

---

# Bounded Self Update with safe alpha initialization

```python
class BoundedSelfUpdate(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.gru = nn.GRUCell(d_model, d_model)
        self.alpha_hidden = nn.Sequential(
            nn.Linear(5, d_model // 4),
            nn.GELU(),
        )
        self.alpha_out = nn.Linear(d_model // 4, 1)

        # Important: start with small updates.
        nn.init.constant_(self.alpha_out.bias, -3.0)

    def forward(self, experience, s_old, assessment):
        s_candidate = self.gru(experience, s_old)
        hidden = self.alpha_hidden(assessment)
        alpha = torch.sigmoid(self.alpha_out(hidden))
        s_new = (1 - alpha) * s_old + alpha * s_candidate
        return s_new, alpha
```

`sigmoid(-3) ≈ 0.05`, so the self vector does not drift chaotically during early training.

---

# Main model skeleton

```python
class Monarch(nn.Module):
    def __init__(self, encoder_dim=2048, d_model=1536, vocab_size=50000):
        super().__init__()

        self.adapter = InputAdapter(encoder_dim, d_model)
        self.persistent_self = PersistentSelf(d_model=d_model)
        self.thought_transformer = ThoughtTransformer(d_model=d_model)
        self.query_head = QueryHead(d_model=d_model)
        self.memory_fusion = MemoryFusion(d_model=d_model)
        self.assessment = ThoughtAssessment(d_model=d_model)
        self.workspace = WorkspaceBuilder(d_model=d_model)
        self.specialist_gate = SpecialistGate(d_model=d_model, n_experts=16)
        self.specialists = nn.ModuleList([
            Specialist(d_model=d_model)
            for _ in range(16)
        ])
        self.specialist_fusion = SpecialistFusion(d_model=d_model)
        self.reasoning_transformer = ReasoningTransformer(d_model=d_model)
        self.quality_head = QualityHead(d_model=d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.output_pool = OutputStatePool(d_model=d_model)
        self.experience_builder = ExperienceBuilder(d_model=d_model)
        self.episode_compressor = EpisodeCompressor(d_model=d_model)
        self.self_update = BoundedSelfUpdate(d_model=d_model)
```

---

# Corrected forward pass

```python
def forward(self, encoder_vec, self_vec, memory_api, decoder_hidden, token_mask):
    # 1. Adapter
    x = self.adapter(encoder_vec)

    # 2. Thought formation
    t = self.thought_transformer(x)

    # 3. Query
    q = self.query_head(t, self_vec)

    # 4. Indexed retrieval
    m_sem, semantic_hits = memory_api.retrieve_semantic(q)
    m_epi, episodic_hits = memory_api.retrieve_episodic(q)

    # 5. Memory fusion
    m = self.memory_fusion(m_sem, m_epi)

    # 6. Thought assessment
    a = self.assessment(t, self_vec, m)

    # 7. Workspace
    w0 = self.workspace(t, m, a)

    # 8. Specialist routing using [w0 ; self]
    gates, topk_ids, topk_probs = self.specialist_gate(w0, self_vec)

    # 9. Specialist processing
    specialist_outputs = []
    for k in range(topk_ids.shape[-1]):
        # This loop is conceptual; real batched routing should gather per batch.
        idx = topk_ids[..., k]
        expert_output = route_to_expert_batch(self.specialists, idx, w0)
        specialist_outputs.append(expert_output)

    # 10. Specialist fusion with weighted pooling
    w1 = self.specialist_fusion(specialist_outputs, topk_probs)

    # 11. Reasoning
    h_star = self.reasoning_transformer(w1)

    # 12. Quality estimate
    final_quality = self.quality_head(h_star)

    # 13. Output
    logits = self.lm_head(h_star)

    # 14. Pool decoder hidden states; never use logits as output_embedding.
    output_embedding = self.output_pool(decoder_hidden, token_mask)

    # 15. Experience vector
    experience = self.experience_builder(
        t, h_star, output_embedding, a, final_quality
    )

    # 16. Bounded self update
    s_new, alpha = self.self_update(experience, self_vec, a)

    # 17. Episode value for optional write; output width is d_model.
    episode_value = self.episode_compressor(
        h_star, output_embedding, a, final_quality
    )

    return {
        "thought": t,
        "query": q,
        "semantic_hits": semantic_hits,
        "episodic_hits": episodic_hits,
        "memory": m,
        "assessment": a,
        "workspace_initial": w0,
        "workspace_merged": w1,
        "gates": gates,
        "topk_ids": topk_ids,
        "topk_probs": topk_probs,
        "reasoned": h_star,
        "final_quality": final_quality,
        "logits": logits,
        "output_embedding": output_embedding,
        "experience": experience,
        "self_new": s_new,
        "self_alpha": alpha,
        "episode_value": episode_value,
    }
```

---

# Episodic write after forward

This is usually done outside the main differentiable forward pass.

```python
def maybe_write_episode(memory_api, q, episode_value, final_quality, assessment, metadata):
    importance = assessment[..., 3].item()  # index 3 = importance

    if importance < 0.5:
        return None, "skipped_low_importance"

    metadata = dict(metadata)
    metadata.update({
        "importance": importance,
        "final_quality": float(final_quality.item()),
        "timestamp": time.time(),
        "retrieval_count": 0,
    })

    idx, status = memory_api.episodic.add_or_update(
        # q is already normalized and lives in the retrieval-key space.
        key=q.detach(),
        value=episode_value.detach(),
        metadata=metadata,
        dedup_threshold=0.92,
        top_k=16,
    )

    return idx, status
```

This uses HNSW top-k neighbors for dedup, not a full scan.

---

# Known unsolved training dependencies

The architecture is now implementable, but these training signals still need to be defined before full training:

```text
QualityHead:
  requires reward/preference/verification labels

SpecialistGate:
  requires load-balancing loss and task pressure

ThoughtAssessment:
  requires auxiliary labels or self-supervised proxies

QueryHead:
  requires contrastive retrieval alignment for both semantic keys and episodic writes
```

Do not pretend these outputs are meaningful unless their losses exist.
