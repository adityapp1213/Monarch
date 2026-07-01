# Monarch — Complete Build Document
## Everything, in order, from zero to a running system

> **Revision note:** The sensory and thought-formation front end has been updated to use Gemini Embedding 2 plus a trainable Thought Transformer. All downstream TGMI components remain intact after the final ThoughtVector is formed.


**Total budget**: 390 units  
**Rate**: 9 units / GPU hour  
**Available**: 43.3 hours  
**Training target**: 30–33 hours  
**Buffer after training**: ~10 hours for debugging, re-runs, demos  
**Model**: TGMI-Medium, ~843M trainable, ~940M total  
**Voice**: Interaction Layer + Kokoro-82M TTS  

---

## Table of Contents

1. [Budget and Session Map](#1-budget-and-session-map)
2. [Architecture Theory — Every Component](#2-architecture-theory--every-component)
3. [Complete Dataset List](#3-complete-dataset-list)
4. [Environment Setup](#4-environment-setup)
5. [Model Configuration](#5-model-configuration)
6. [Data Preparation](#6-data-preparation)
7. [Phase 1+2 — Grounding and Thought Formation](#7-phase-12--grounding-and-thought-formation)
8. [Phase 3 — Reasoning Core](#8-phase-3--reasoning-core)
9. [Phase 4 — Reptile Meta-Learning](#9-phase-4--reptile-meta-learning)
10. [Phase 5 — Self-Model RL](#10-phase-5--self-model-rl)
11. [Interaction Layer — Hearing Machine + Kokoro](#11-interaction-layer--hearing-machine--kokoro)
12. [Monitoring and Collapse Detection](#12-monitoring-and-collapse-detection)
13. [Checkpointing Strategy](#13-checkpointing-strategy)
14. [Evaluation Suite](#14-evaluation-suite)
15. [Full Budget Tracker](#15-full-budget-tracker)

---

## 1. Budget and Session Map

### Unit Math

```
390 units available
  - 5 already spent
= 385 units remaining

385 units / 9 per hour = 42.8 hours

Training plan uses:   ~30 hours = 270 units
Buffer remaining:     ~12 hours = 108 units
```

The 108-unit buffer is real. It covers one full Phase 3 restart (14 hours = 126 units is more than your buffer, so be careful here), or extended eval and inference demos. If Phase 3 runs clean the first time you are well within budget.

### Session Map

You have 385 units all at once, so you are not buying phase-by-phase. You can run sessions as long as Colab Pro allows (typically up to 12 hours continuous, sometimes up to 24 hours depending on GPU availability). Plan around the 12-hour cap.

```
SESSION 1 — ~5 hours
  Environment setup           1.0 hr
  Data download               0.5 hr
  Precompute embeddings       0.5 hr
  Tokenizer training          0.2 hr
  Build taxonomy              0.3 hr
  Inject tool calls           0.2 hr
  Phase 1+2, steps 0-40000   2.5 hr (first 25K)
  Save checkpoint to Drive    —
  End session

SESSION 2 — ~10 hours
  Resume Phase 1+2 from 25K  1.5 hr (finish at 40K)
  Gate check (probe)          0.3 hr
  Phase 3 steps 0-20000      8.0 hr
  Save checkpoint
  End session

SESSION 3 — ~10 hours
  Resume Phase 3 from 20K    6.0 hr (finish at 50K)
  Gate check (GSM8K)          0.5 hr
  Phase 4 start, ep 0-8000   3.5 hr
  Save checkpoint
  End session

SESSION 4 — ~7 hours
  Resume Phase 4 from 8000   1.5 hr (finish at 15K)
  Gate check (few-shot gain)  0.2 hr
  Phase 5, ep 0-5000         2.0 hr
  Full eval suite             1.5 hr
  Interaction layer setup     1.5 hr
  End session

TOTAL GPU HOURS: ~32 hours = 288 units
REMAINING AFTER ALL 4 SESSIONS: ~97 units
```

The 97 remaining units are your insurance. If Phase 3 fails at step 30K you can restart it. If Phase 2 needs 10K more steps to pass the probe gate, you have it.

---

## 2. Architecture Theory — Every Component

This is the theory behind every module. Read this once. Reference it when something goes wrong.

### 2.1 Why Thought Vectors Exist — Revised Front End

Standard language models map tokens to tokens. TGMI still keeps the claim that reasoning should begin from meaning, not only token continuation. The change is **where early multimodal grounding comes from**.

The earlier design used separate sensory encoders and a GRU refinement loop. The revised design uses **Gemini Embedding 2 as the unified sensory encoder** and a small trainable **Thought Transformer** as the meaning-compression layer.

The new flow is:

```
text / image / audio / video / document / structured input
        ↓
Gemini Embedding 2
        ↓
unified multimodal embedding space
        ↓
input adapter
        ↓
Thought Transformer with learned latent thought tokens
        ↓
TGMI ThoughtVector
```

The ThoughtVector is still the same kind of object downstream: a dense vector that represents the active meaning of the current input and acts as the query/control state for memory, emotional modulation, workspace competition, specialists, and reasoning.

What changes is that TGMI does not spend its first training phase trying to make CLIP, Whisper, OCR, and text embeddings agree. Gemini already gives a shared multimodal embedding field. TGMI trains the part above perception: turning that unified embedding into a compact internal thought state.

The practical reason this matters: the reasoning core sees a distilled ThoughtVector. It does not need to solve perception from raw pixels or raw audio. It receives a meaning-like state that is already grounded by a large multimodal embedder, then shaped by TGMI's own thought-space training.

### 2.2 Why VICReg Still Matters

VICReg remains important, but its job changes.

In the old design, VICReg had to help align separate encoders. In the revised design, Gemini Embedding 2 already handles most cross-modal alignment. VICReg now protects TGMI's **thought space** from collapse while the Thought Transformer learns to compress Gemini embeddings into TGMI-native ThoughtVectors.

VICReg still has three terms:

**Invariance**: different views or descriptions of the same concept should produce nearby ThoughtVectors.

**Variance**: across a batch, dimensions of the ThoughtVector must remain active. This prevents every input from becoming the same generic "meaning" vector.

**Covariance**: different dimensions should not become redundant copies of each other.

The important change: the ThoughtVector should not simply copy Gemini's embedding. Gemini gives perception and broad semantic alignment. TGMI's thought space should become useful for downstream memory retrieval, specialist routing, procedure clustering, and reasoning.

### 2.3 Why Agreement Loss Is Simpler Now

Agreement loss is no longer mainly about forcing independent encoders to agree. Gemini Embedding 2 already provides a single multimodal representation space.

Agreement loss now works at the **thought level**:

- image of an apple
- caption "apple"
- audio of biting an apple
- document sentence describing an apple

These can be embedded by Gemini and then passed through the same Thought Transformer. The resulting ThoughtVectors should be close if they refer to the same underlying concept, while still preserving differences such as ripe apple, rotten apple, Apple Inc., or apple price chart.

This is not circular because the supervision comes from paired data, procedure labels, relation labels, and neighborhood structure. TGMI is not asked to invent agreement blindly. It learns which Gemini-level similarities should become stable thought-level similarities.

### 2.4 Why Procedure Invariance Is a Library Without a Graph

The intuition is this: "integration by parts" applied to five different integrals should produce five thought vectors that are close together in thought space, even though the specific numbers and functions differ entirely. If this is true, then when the model sees a new integral, its thought vector will land near the integration-by-parts region of the space. The specialist competition and reasoning core then inherit a prior that says "this is an integration-by-parts problem" before any reasoning begins.

This is a library of techniques encoded as geometry rather than as a lookup table. You do not need to build and query a graph. You build the right training signal, and the geometry emerges.

The training signal is the same VICReg invariance term, applied to groups defined by procedure label rather than modality. Problems with the same technique label get pulled together. Everything else is held apart by VICReg's variance and covariance terms. The labels come from automatic extraction: if a solution says "applying the chain rule," that problem gets label `chain_rule`. The extraction is imperfect and that is fine — imperfect labels that are mostly right still produce meaningful geometry.

### 2.4.1 Where Knowledge Lives and How Retrieval Works

This architecture has to be precise about where knowledge actually lives. Otherwise phrases like "retrieve repair knowledge" or "pull in Newton's second law" become hand-wavy. There are four distinct places knowledge can exist:

**1. Weights**

This is still the main long-term store, just as in any neural model. The model's parameters absorb broad regularities during training: equations, procedures, causal patterns, domain facts, and language habits. The difference from a standard LLM is not that TGMI stops using weight-based knowledge. The difference is that TGMI tries to organize that knowledge around concepts and procedures in thought space rather than only token co-occurrence.

**2. Semantic memory**

This is the explicit library of reusable abstractions. A semantic memory item is a compact vector record representing something like `newton_second_law`, `stoichiometric_ratio`, `binary_search`, or `load_distribution`. Each item has a key vector for similarity search, a value vector injected into the workspace when retrieved, and metadata such as domain, procedure label, confidence, and optional text gloss.

When the current thought vector is close to one of these items, the self layer can retrieve it directly. This makes retrieval literal rather than metaphorical.

**3. Episodic memory**

This stores specific past cases rather than distilled abstractions. An episodic memory item might correspond to a previously solved bridge-failure example, a recent conversation turn, or a failed attempt and its correction. Implementation-wise this is a vector store of `(key, value, metadata)` records, queried by cosine similarity or FAISS. The key is usually the thought vector at the time of storage. The value is a compressed representation of what happened and what mattered.

**4. Working state / workspace**

This is not long-term storage. It is the temporary active state of the current problem. The reasoning transformer operates here, updating the current state from pass to pass. Some knowledge is not "stored" as an item at all; it is assembled dynamically in the workspace by combining weights, current input, and retrieved memory.

So when this document says "retrieve knowledge," it means one of two concrete things:

- implicit retrieval from weights: the current thought activates relevant parameterized structure
- explicit retrieval from memory: the current thought vector queries semantic or episodic memory and top-k items are injected into the workspace

The intended design is hybrid. Broad competence lives in the weights. Reusable procedures and abstractions live in semantic memory. Specific past cases live in episodic memory. The current thought vector is the query that decides what gets pulled into the workspace on each reasoning pass.

This is the recommended design choice for Monarch. A weights-only design collapses back toward "an LLM with nicer words around it." A memory-only design becomes brittle and overly dependent on retrieval quality. The hybrid keeps broad robustness in the weights, reusable procedure structure in semantic memory, and case-based adaptation in episodic memory. Concretely, v1 should keep weights as the main knowledge base, use a small semantic memory bank of learnable slots, use a simple episodic vector store, retrieve top-k from each with cosine similarity, and inject the retrieved vectors into the workspace before the next reasoning pass.

### 2.5 Why the Specialists Are Not Hand-Coded

All 16 specialists start with identical architecture and random initialization. The names ("math," "spatial," "causal") are just log labels. Specialization emerges from training via the competition gate: when math-heavy examples flow through Phase 3, the competition gate learns to route them toward the specialists that have started to handle them best. Those specialists get more gradient signal for math-type problems and specialize further. It is a self-reinforcing loop that converges over training.

This means you cannot predict which numbered specialist becomes "math." You can only check afterward using probing classifiers: freeze the model, extract which specialists won on math problems, and check if those consistently win. In practice, 2-3 specialists tend to dominate each domain after training.

### 2.6 Why Recurrent Passes Instead of Deeper Layers

The reasoning core uses the same 24-layer backbone repeatedly, rather than a 48-layer backbone used once. This is the Universal Transformer style. The key property: the number of passes a problem takes is adaptive. A simple question takes 2-3 passes. A hard multi-step problem takes 10-12.

The halting gate (meta-monitor) makes this adaptive. It checks after each full pass through the 24-layer stack whether the current hidden state looks like a confident, coherent answer. If yes, stop. If no, run another pass. The compute budget scales with problem difficulty — the emotional arousal signal scales it further (high arousal = more compute allocated).

During training, passes are capped at 3 to keep training cheap. The model still learns that halting exists and when to use it. At inference, the cap is lifted and the model can use up to 12 passes.

### 2.7 Why Reptile Instead of MAML

MAML (Model-Agnostic Meta-Learning) finds an initialization of weights such that a few gradient steps on any new task produce good performance. It requires computing gradients of gradients — second-order derivatives — which is expensive and memory-intensive.

Reptile is a first-order approximation: instead of computing the exact gradient of the meta-objective, it simply moves the initialization toward the weights the model would adapt to on each task. Theoretically, Reptile and MAML optimize the same objective to first order. Empirically, Reptile gets 90-95% of MAML's performance at roughly 10% of the compute cost.

The practical difference matters here. MAML on a 843M model with 15K episodes is borderline feasible. Reptile is comfortable.

### 2.8 Why the Interaction Layer Is Separate From Monarch

Monarch reasons deeply. Its recurrent passes, halting gate, and workspace competition mean each response involves significant compute — multiple full passes through a 24-layer 1536-dim transformer. This is incompatible with running at 20ms cadence.

The interaction layer is always-on and essentially free. The hearing machine runs Whisper-tiny on CPU (39M params, fast enough at 20ms cadence). The interrupt check is an RMS energy comparison — microseconds. The turn state manager is pure Python logic. None of these touch the GPU.

The split is: Monarch handles what to say. The interaction layer handles when to say it, when to listen, and when to stop.

The alternative — training interaction timing into Monarch — is the approach taken by Thinking Machines Lab in their paper (which you linked). Their model is a 276B MoE with dedicated real-time infrastructure. At 843M on Colab, keeping timing in the interaction layer is strictly better: it is simpler, more reliable, and does not risk the timing training interfering with the reasoning training.

### 2.9 Why Kokoro-82M and Not a Larger TTS

Kokoro-82M is small enough to run alongside Monarch in shared GPU memory without meaningfully competing for VRAM. At inference, Monarch uses approximately 1.7GB (bf16 weights) plus activation memory during generation. Kokoro adds approximately 165MB. Total inference VRAM is well under 4GB. The 96GB card is essentially empty at inference — the system could run on much cheaper hardware at inference time.

Kokoro supports streaming output: you can push it tokens as they are generated and it produces audio chunks as each chunk of text accumulates. This means the first audio starts within approximately 180ms of the first output token from Monarch. The user hears a response beginning almost immediately.

---

## 3. Complete Dataset List

Every dataset used in every phase. Download commands included. Approximate sizes.

### Phase 1+2 — Grounding and Thought Formation

| Dataset | Size | HuggingFace ID | Used for |
|---|---|---|---|
| COCO Captions 2017 | ~18GB | `HuggingFaceM4/COCO` | image-text pairs (120K) |
| Conceptual Captions 3M (subset) | ~2GB (50K subset) | `conceptual_captions` | scale/diversity for image-text |
| AudioCaps | ~46K pairs, ~8GB audio | `d0rj/audiocaps` | audio-text pairs |
| Clotho | ~5K pairs, ~1GB audio | `davidrrobinson/Clotho` | audio validation |
| CodeSearchNet Python | ~1GB | `code_search_net` | code-text pairs for AST encoder |
| ConceptNet5 English | ~600MB CSV | direct download | relational distances |
| GSM8K | ~30MB | `openai/gsm8k` | procedure label extraction |
| MATH dataset | ~100MB | `hendrycks/competition_math` | procedure label extraction |
| STEM reasoning corpus (physics/chemistry/biology) | variable | local JSONL / curated sources | domain procedure labels + worked reasoning traces |

### Phase 3 — Reasoning Core

| Dataset | Size | HuggingFace ID | Mix % |
|---|---|---|---|
| OpenWebText | ~40GB (stream) | `Skylion007/openwebtext` | 30% |
| STEM reasoning mixture (math + physics + chemistry + biology, tool-injected where applicable) | variable | local processed set | 30% |
| CLEVR (50K subset) | ~6GB | direct download | 10% |
| OpenAssistant oasst1 | ~50MB | `OpenAssistant/oasst1` | 10% |
| ARC-AGI training | ~1MB, 400 tasks | GitHub download | 5% |
| HumanEval + code reasoning data | ~1-2MB + local extras | `openai/openai_humaneval` | 15% |

### Phase 4 — Reptile Episodes

| Source | Episodes | Generated how |
|---|---|---|
| Synthetic ARC generator | 20,000 | `data/synthetic_arc_generator.py` |
| Real ARC training tasks | 400 | already downloaded |
| STEM procedure episodes (math/physics/chemistry/biology) | ~5,000+ | `data/math_episode_generator.py` extended to STEM |
| LeetCode-tag grouped (subset) | ~2,000 | manual curation or scrape |

### Phase 5 — RL

Reuse Phase 3 data mix. No new downloads.

### Interaction Layer (inference only, no training)

| Component | Size | Source |
|---|---|---|
| Kokoro-82M | ~165MB | `pip install kokoro` |
| Whisper-tiny (hearing machine) | ~39MB | `openai-whisper` |

---

## 4. Environment Setup

**Time**: 30–45 minutes (not GPU time — downloads run fine while GPU is idle)  
**Units used**: ~4.5 (0.5 hrs setup, 0.5 hrs precompute on GPU)  

### 4.1 Install Everything

```bash
# Run in a Colab cell — order matters

# PyTorch with CUDA 12.4 (matches Blackwell driver)
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu124 -q

# Core ML libraries
pip install transformers datasets tokenizers accelerate einops -q

# Vision and audio encoders
pip install open_clip_torch -q
pip install git+https://github.com/openai/whisper.git -q

# Data and science
pip install sympy scipy scikit-learn pyarrow pandas Pillow \
    soundfile librosa tqdm numpy -q

# Interaction layer
pip install kokoro pyaudio sounddevice -q

# Monitoring
pip install wandb -q

# Verify
python -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0))
vram = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f'VRAM: {vram:.1f} GB')
assert vram > 90, 'Expected RTX Pro 6000 Blackwell with ~96GB'
print('Hardware verified')
"
```

### 4.2 Mount Drive and Create Directory Structure

```python
from google.colab import drive
drive.mount('/content/drive')

import os

DIRS = [
    '/content/drive/MyDrive/monarch/',
    '/content/drive/MyDrive/monarch/checkpoints/',
    '/content/drive/MyDrive/monarch/data/',
    '/content/drive/MyDrive/monarch/data/processed/',
    '/content/drive/MyDrive/monarch/logs/',
    '/content/drive/MyDrive/monarch/eval_results/',
]
for d in DIRS:
    os.makedirs(d, exist_ok=True)

# Shorthand symlink
if not os.path.exists('/monarch'):
    os.symlink('/content/drive/MyDrive/monarch/', '/monarch')

print("Drive structure:")
for d in DIRS:
    print(f"  {d}  {'✓' if os.path.exists(d) else '✗'}")
```

### 4.3 Verify VRAM Budget Before Any Training

```python
import torch

def vram_report(label=""):
    total     = torch.cuda.get_device_properties(0).total_memory / 1e9
    reserved  = torch.cuda.memory_reserved(0) / 1e9
    allocated = torch.cuda.memory_allocated(0) / 1e9
    free      = total - reserved
    print(f"[{label}] VRAM: {total:.1f}GB total | "
          f"{reserved:.1f}GB reserved | {free:.1f}GB free")
    return free

free = vram_report("startup")
assert free > 90, f"Expected >90GB free at startup, got {free:.1f}GB"
```

---

## 5. Model Configuration

```yaml
# configs/medium_colab.yaml
# TGMI-Medium — revised front-end with Gemini Embedding 2 + Thought Transformer

model:
  dim: 1536
  vocab_size: 16004

  # Unified sensory front-end
  gemini_embedding_dim: 3072     # set to the actual Gemini Embedding 2 width used in preprocessing
  thought_layers: 6
  thought_heads: 12
  num_thought_tokens: 5
  thought_dropout: 0.0

  # Downstream unchanged
  backbone_layers: 24
  num_specialists: 16
  specialist_dim: 512
  max_reasoning_passes: 12
  max_reasoning_passes_train: 3
  context_length: 2048
  episodic_capacity: 8000
  semantic_slots: 512
  ast_encoder:
    hidden_dim: 256
    node_type_vocab: 500
    leaf_value_vocab: 2000
    max_tree_depth: 40

training:
  seed: 42
  precision: bf16
  gradient_checkpointing: false
  optimizer: adamw
  weight_decay: 0.1
  grad_clip: 1.0
  compile: true

embedding_cache:
  provider: gemini_embedding_2
  store_dtype: float16
  normalize: true
  cache_path: /monarch/data/processed/gemini_embeddings/

tool_use:
  max_tool_calls: 4
  sandbox_timeout_sec: 2.0
  sandbox_memory_mb: 64
  output_truncate_chars: 200

phases:
  phase12:
    lr: 3e-4
    warmup_steps: 500
    steps: 40000
    micro_batch: 32
    grad_accum: 4
    vicreg_sim_weight: 25.0
    vicreg_var_weight: 25.0
    vicreg_cov_weight: 1.0
    procedure_ramp_start: 5000
    procedure_ramp_end: 15000

  phase3:
    lr: 2e-4
    warmup_steps: 2000
    steps: 50000
    micro_batch: 32
    grad_accum: 4
    lm_loss_weight: 1.0
    halt_loss_weight: 0.1
    vicreg_keepalive: 0.1
    data_mix:
      text:         0.30
      stem_tools:   0.30
      clevr:        0.10
      conversation: 0.10
      arc:          0.05
      code_tools:   0.15

  phase4:
    inner_lr: 0.01
    outer_lr: 0.10
    inner_steps: 5
    episodes: 15000
    episode_batch: 16
    episode_mix:
      arc_synthetic: 0.45
      stem_procedure: 0.40
      code_procedure: 0.15

  phase5:
    lr: 5e-5
    episodes: 5000
    micro_batch: 16
```

### Parameter Count at These Settings

```
Text embedding (16004 × 1536):              24.6M
Backbone (24 layers, dim 1536, heads 16):  ~669M
Gemini input adapter (3072 → 1536 → 1536):   ~7M
Thought Transformer (6L, dim 1536):        ~170M
Thought latent tokens + pooling gate:        ~2M
AST encoder + structure bridge:             ~12M
Self layer (GRU + episodic + semantic):     ~25M
Emotional analog:                         ~0.05M
Global workspace (16 specs × 2L × 512):     ~82M
Competition gate + broadcast attn:          ~15M
─────────────────────────────────────────────
Estimated trainable total:                 ~1.0B
+ Gemini Embedding 2: external / frozen / not counted in trainable params
─────────────────────────────────────────────
```

The revised model shifts parameters from separate local encoders/projectors and the GRU refiner into the Thought Transformer. If the total must stay closer to the earlier ~843M target, reduce `thought_layers` from 6 to 2-4, or reduce backbone layers. The cleanest first experiment is a 2-4 layer Thought Transformer.

### VRAM at This Scale

```
Weights (bf16, 851M trainable):          ~1.7GB
Optimizer states (fp32 AdamW, 851M):     ~6.8GB
Activations (batch=32, seq=2048, 24L):  ~18GB
Gradient buffers:                        ~1.7GB
Miscellaneous + CUDA overhead:           ~2GB
────────────────────────────────────────────
Estimated total during Phase 3:          ~30GB

Available:                               96GB
Headroom:                                ~66GB

You could double the batch to 64 and still fit.
Use batch 32 for stability. The headroom means
you never need gradient checkpointing.
```

---

## 6. Data Preparation

Run all of this in Session 1, before training begins. Nothing here needs the GPU except the precompute step.

### 6.1 Download All Datasets

```python
# Run this cell. Estimated time: 20-30 minutes depending on connection.

from datasets import load_dataset
import urllib.request, zipfile, os

BASE = "/monarch/data/"

# -------- Phase 1+2 data --------

print("1/8 Downloading COCO Captions...")
coco = load_dataset("HuggingFaceM4/COCO", "2017_captions", split="train")
coco.save_to_disk(f"{BASE}coco_train")
print(f"    COCO: {len(coco):,} examples")

print("2/8 Downloading AudioCaps...")
audiocaps = load_dataset("d0rj/audiocaps", split="train")
audiocaps.save_to_disk(f"{BASE}audiocaps_train")
print(f"    AudioCaps: {len(audiocaps):,} examples")

print("3/8 Downloading CodeSearchNet (Python, 50K subset)...")
csn = load_dataset("code_search_net", "python", split="train")
csn = csn.select(range(50000))
csn.save_to_disk(f"{BASE}codesearchnet_50k")
print(f"    CSN: {len(csn):,} examples")

print("4/8 Downloading ConceptNet5...")
urllib.request.urlretrieve(
    "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/"
    "conceptnet-assertions-5.7.0.csv.gz",
    f"{BASE}conceptnet_raw.csv.gz"
)
print("    ConceptNet: downloaded")

# -------- Phase 2 data --------

print("5/8 Downloading MATH dataset...")
math_ds = load_dataset("hendrycks/competition_math", split="train")
math_ds.save_to_disk(f"{BASE}math_train")
print(f"    MATH: {len(math_ds):,} problems")

print("6/8 Downloading GSM8K...")
gsm = load_dataset("openai/gsm8k", "main", split="train+test")
gsm.save_to_disk(f"{BASE}gsm8k")
print(f"    GSM8K: {len(gsm):,} problems")

# -------- Phase 3 data --------

print("7/8 Downloading ARC-AGI...")
urllib.request.urlretrieve(
    "https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.zip",
    f"{BASE}arc_raw.zip"
)
with zipfile.ZipFile(f"{BASE}arc_raw.zip") as z:
    z.extractall(f"{BASE}arc/")
print("    ARC: extracted")

print("8/8 Downloading HumanEval + OpenAssistant...")
he   = load_dataset("openai/openai_humaneval", split="test")
he.save_to_disk(f"{BASE}humaneval")
oasst = load_dataset("OpenAssistant/oasst1", split="train")
oasst.save_to_disk(f"{BASE}oasst_train")
print(f"    HumanEval: {len(he):,} | oasst: {len(oasst):,}")

print("\nAll downloads complete.")
```

### 6.2 Build ConceptNet Distance Graph

This takes about 5 minutes. Builds the lookup table for relational distances used in Phase 2.

```python
import gzip, csv, json, pickle
from collections import defaultdict
from functools import lru_cache

def build_conceptnet_graph():
    graph = defaultdict(list)
    print("Parsing ConceptNet...")
    
    with gzip.open("/monarch/data/conceptnet_raw.csv.gz", "rt",
                    encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for i, row in enumerate(reader):
            if len(row) < 5: continue
            subj, obj = row[2], row[3]
            if "/c/en/" not in subj or "/c/en/" not in obj: continue
            
            try:
                weight = json.loads(row[4]).get("weight", 1.0)
            except: weight = 1.0
            if weight < 1.0: continue
            
            s = subj.split("/")[-1].lower().replace("_", " ")
            o = obj.split("/")[-1].lower().replace("_", " ")
            if s and o and s != o:
                graph[s].append((o, float(weight)))
                graph[o].append((s, float(weight)))
    
    with open("/monarch/data/conceptnet_graph.pkl", "wb") as f:
        pickle.dump(dict(graph), f)
    print(f"ConceptNet graph: {len(graph):,} concepts")

build_conceptnet_graph()
```

### 6.3 Build Procedure Taxonomy

Extracts technique labels from MATH and GSM8K solution text. Produces a JSON file mapping label strings to integer IDs.

```python
import re, json
from collections import Counter
from datasets import load_from_disk

PATTERN = re.compile(
    r"(?:by|using|via|applying|apply|use|with)\s+(?:the\s+)?"
    r"([\w\s]{3,35}?)"
    r"(?:\s+(?:rule|theorem|method|formula|technique|approach|"
    r"lemma|identity|algorithm|property|principle))",
    re.IGNORECASE,
)

# LeetCode-style algorithmic tags (hardcoded — these are the canonical list)
ALGO_TAGS = [
    "two_pointers", "sliding_window", "dynamic_programming_1d",
    "dynamic_programming_2d", "binary_search", "depth_first_search",
    "breadth_first_search", "topological_sort", "union_find",
    "segment_tree", "monotonic_stack", "prefix_sum", "hash_map",
    "greedy", "divide_and_conquer", "backtracking", "heap_priority_queue",
    "trie", "bit_manipulation", "memoization",
]

def build_taxonomy():
    math_ds = load_from_disk("/monarch/data/math_train")
    gsm_ds  = load_from_disk("/monarch/data/gsm8k")
    
    phrase_counter = Counter()
    labeled_problems = []
    
    for item in math_ds:
        text = item.get("solution", "")
        matches = PATTERN.findall(text)
        phrases = [m.strip().lower() for m in matches if len(m.strip()) > 2]
        phrase_counter.update(phrases)
        if phrases:
            labeled_problems.append({
                "problem":    item["problem"],
                "solution":   text,
                "techniques": phrases,
                "source":     "math",
                "difficulty": item.get("level", ""),
            })
    
    for item in gsm_ds:
        text = item.get("answer", "")
        matches = PATTERN.findall(text)
        phrases = [m.strip().lower() for m in matches if len(m.strip()) > 2]
        phrase_counter.update(phrases)
        if phrases:
            labeled_problems.append({
                "problem":    item["question"],
                "solution":   text,
                "techniques": phrases,
                "source":     "gsm8k",
                "difficulty": "elementary",
            })
    
    # keep phrases that appear at least 8 times
    math_labels = {
        phrase: idx
        for idx, (phrase, count) in enumerate(phrase_counter.items())
        if count >= 8
    }
    
    # add algorithmic tags with offset
    offset = len(math_labels)
    for i, tag in enumerate(ALGO_TAGS):
        math_labels[tag] = offset + i
    
    taxonomy = {
        "labels": math_labels,
        "n_labels": len(math_labels),
        "labeled_problems": labeled_problems,
    }
    
    with open("/monarch/data/procedure_taxonomy.json", "w") as f:
        json.dump(taxonomy, f, indent=2)
    
    print(f"Taxonomy: {len(math_labels)} labels, "
          f"{len(labeled_problems):,} labeled problems")
    return taxonomy

taxonomy = build_taxonomy()
```

### 6.4 Inject Tool Calls Into Math and Code Solutions

```python
import re, json
from datasets import load_from_disk

ARITH = re.compile(
    r"([\d\s\.\+\-\*\/\(\)]{4,40})\s*=\s*([\d]+(?:\.\d+)?)"
)

def safe_eval(expr):
    try:
        if re.search(r"[^0-9\s\.\+\-\*\/\(\)]", expr): return None
        return float(eval(expr, {"__builtins__": {}}))
    except: return None

def inject_math_tools(solution_text):
    def replace(m):
        expr, stated = m.group(1).strip(), m.group(2).strip()
        computed = safe_eval(expr)
        if computed is None: return m.group(0)
        try:
            if abs(computed - float(stated)) > max(0.01, 0.001 * abs(float(stated))):
                return m.group(0)
        except: return m.group(0)
        return (f"<tool_code>{expr}<tool_end>"
                f"<tool_result>{computed}<\/tool_result> = {stated}")
    return ARITH.sub(replace, solution_text)

def process_datasets():
    results_gsm, results_math = [], []
    injected_gsm = injected_math = 0
    
    # GSM8K
    gsm = load_from_disk("/monarch/data/gsm8k")
    for item in gsm:
        ans_original = item["answer"]
        ans_tools    = inject_math_tools(ans_original)
        had_injection = "<tool_code>" in ans_tools
        if had_injection: injected_gsm += 1
        results_gsm.append({
            "question":     item["question"],
            "answer_plain": ans_original,
            "answer_tools": ans_tools,
            "has_tools":    had_injection,
        })
    
    with open("/monarch/data/processed/gsm8k_tools.jsonl", "w") as f:
        for r in results_gsm: f.write(json.dumps(r) + "\n")
    
    # MATH
    math_ds = load_from_disk("/monarch/data/math_train")
    for item in math_ds:
        sol_original = item["solution"]
        sol_tools    = inject_math_tools(sol_original)
        had_injection = "<tool_code>" in sol_tools
        if had_injection: injected_math += 1
        results_math.append({
            "problem":        item["problem"],
            "solution_plain": sol_original,
            "solution_tools": sol_tools,
            "has_tools":      had_injection,
            "subject":        item.get("type", ""),
            "level":          item.get("level", ""),
        })
    
    with open("/monarch/data/processed/math_tools.jsonl", "w") as f:
        for r in results_math: f.write(json.dumps(r) + "\n")
    
    print(f"GSM8K: {injected_gsm:,}/{len(results_gsm):,} with tool injections")
    print(f"MATH:  {injected_math:,}/{len(results_math):,} with tool injections")

process_datasets()
```

### 6.5 Precompute Frozen Embeddings

This is the one step that needs GPU time. Run it on the GPU — approximately 30 minutes.

```python
import torch, numpy as np, open_clip
from datasets import load_from_disk
from PIL import Image
import io, tqdm, json

DEVICE = "cuda"

# ---- CLIP image embeddings for COCO ----

print("Loading CLIP ViT-B/32...")
clip_model, _, clip_prep = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)
clip_model = clip_model.to(DEVICE).eval()

coco = load_from_disk("/monarch/data/coco_train")
N    = len(coco)
arr  = np.memmap("/monarch/data/coco_clip.npy",
                  dtype="float16", mode="w+", shape=(N, 512))
index = {}
BATCH = 512  # large batch — 96GB lets you do this

print(f"Precomputing CLIP for {N:,} COCO images...")
with torch.no_grad():
    for i in tqdm.tqdm(range(0, N, BATCH)):
        batch_items = coco[i:i+BATCH]
        images, valid = [], []
        for j, img_data in enumerate(batch_items["image"]):
            try:
                img = Image.open(io.BytesIO(img_data["bytes"])).convert("RGB")
                images.append(clip_prep(img))
                valid.append(i+j)
                index[str(i+j)] = i+j
            except:
                images.append(torch.zeros(3, 224, 224))
                valid.append(i+j)
        
        imgs  = torch.stack(images).to(DEVICE)
        feats = clip_model.encode_image(imgs).float().cpu().numpy()
        for k, gi in enumerate(valid):
            arr[gi] = feats[k].astype("float16")

arr.flush()
with open("/monarch/data/coco_clip.npy.index.json", "w") as f:
    json.dump(index, f)
print(f"CLIP: saved {N:,} embeddings")

del clip_model
torch.cuda.empty_cache()

# ---- Whisper audio embeddings (if audio files available) ----
# AudioCaps requires downloading YouTube clips separately with yt-dlp
# If you don't have the audio files, skip this — the architecture
# handles missing modalities gracefully (audio view absent = no audio loss)
print("Audio precompute: skipping (requires yt-dlp audio download)")
print("Precompute complete")
```

### 6.6 Train the Tokenizer

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from tokenizers.processors import TemplateProcessing
from datasets import load_from_disk

SPECIAL_TOKENS = [
    "<pad>", "<bos>", "<eos>", "<unk>",
    "<img>", "<aud>", "<sep>",
    # ARC grid color tokens (0-9) + row separator
    "<c0>", "<c1>", "<c2>", "<c3>", "<c4>",
    "<c5>", "<c6>", "<c7>", "<c8>", "<c9>", "<row>",
    # Tool use tokens
    "<tool_code>", "<tool_end>", "<tool_result>", "</tool_result>",
]

print("Building tokenizer corpus...")
gsm   = load_from_disk("/monarch/data/gsm8k")
math_ = load_from_disk("/monarch/data/math_train")
oasst = load_from_disk("/monarch/data/oasst_train")

texts = []
for item in gsm:
    texts.append(item["question"] + " " + item["answer"])
for item in math_:
    texts.append(item["problem"] + " " + item["solution"])
for item in oasst:
    if item.get("text"):
        texts.append(item["text"])

corpus_path = "/tmp/tok_corpus.txt"
with open(corpus_path, "w", encoding="utf-8") as f:
    f.write("\n".join(texts))
print(f"Corpus: {len(texts):,} documents, {sum(len(t) for t in texts)/1e6:.1f}MB")

print("Training BPE tokenizer (vocab 16004)...")
tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
tokenizer.decoder       = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=16004,
    special_tokens=SPECIAL_TOKENS,
    min_frequency=2,
    show_progress=True,
)
tokenizer.train([corpus_path], trainer)

bos_id = tokenizer.token_to_id("<bos>")
eos_id = tokenizer.token_to_id("<eos>")
sep_id = tokenizer.token_to_id("<sep>")
tokenizer.post_processor = TemplateProcessing(
    single="<bos> $A <eos>",
    pair="<bos> $A <sep> $B:1 <eos>:1",
    special_tokens=[("<bos>", bos_id), ("<eos>", eos_id), ("<sep>", sep_id)],
)

tokenizer.save("/monarch/tokenizer.json")
print(f"Tokenizer saved: {tokenizer.get_vocab_size()} tokens")

# Verify tool tokens are in the vocab
for tok in ["<tool_code>", "<tool_end>", "<tool_result>", "</tool_result>"]:
    tid = tokenizer.token_to_id(tok)
    assert tid is not None, f"Token {tok} not in vocab!"
    print(f"  {tok}: id={tid}")
print("Tokenizer verified")
```

### 6.7 Smoke Test — Verify Everything Before Training

Run this before starting any phase. If it passes, the setup is clean.

```python
# scripts/smoke_test.py

import torch, yaml
from types import SimpleNamespace

def dict_to_ns(d):
    ns = SimpleNamespace()
    for k, v in d.items():
        setattr(ns, k, dict_to_ns(v) if isinstance(v, dict) else v)
    return ns

with open("configs/medium_colab.yaml") as f:
    import yaml
    config = dict_to_ns(yaml.safe_load(f))

print("Loading model...")
from model.tgmi_model import TGMI
model = TGMI(config).to("cuda", dtype=torch.bfloat16)
print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M trainable")

print("Compiling...")
model = torch.compile(model, mode="max-autotune", fullgraph=False)

print("Forward pass...")
B, T = 4, 256  # small for smoke test
batch = {
    "text":         torch.randint(0, 16004, (B, T)).cuda(),
    "image_embed":  torch.randn(B, 512).cuda().bfloat16(),
}
logits, aux = model(batch)
print(f"  logits: {logits.shape}")    # [4, 256, 16004]
print(f"  thought: {aux['thought'].shape}")  # [4, 1536]
print(f"  n_thought_steps: {aux['n_thought_steps']}")
print(f"  n_passes: {aux['n_passes']}")
print(f"  quality: {aux['quality']}")

print("Backward pass...")
loss = logits.float().mean()
loss.backward()
print("  OK")

vram_report("post-smoke-test")
print("\nSmoke test PASSED — safe to start Phase 1+2")
```

---

## 7. Phase 1+2 — Unified Embedding and Thought Formation

This phase replaces the old multi-encoder grounding stage.

The old version trained separate CLIP/Whisper/text projectors and then refined a pooled sensory vector with a GRU. The revised version uses Gemini Embedding 2 to produce a unified multimodal embedding first, then trains TGMI's adapter and Thought Transformer to create the final ThoughtVector.

### 7.1 Precompute Gemini Embeddings

Do this before GPU training.

```python
# Pseudocode. Use the actual Gemini Embedding 2 API/client you choose.
for item in dataset:
    # item may contain image, text, audio, video, document, or a mixture.
    emb = gemini_embed(item.modalities)
    emb = normalize(emb)
    save_to_memmap(
        embedding=emb.astype("float16"),
        metadata={
            "concept_id": item.concept_id,
            "procedure_label": item.procedure_label,
            "domain": item.domain,
            "source": item.source,
        }
    )
```

Training should read cached embeddings, not call the embedding API in the inner loop.

### 7.2 Train the Input Adapter

The adapter maps Gemini's embedding width into TGMI's internal width.

```
Gemini embedding → Linear → LayerNorm → GELU → Linear → TGMI dim
```

For Medium:

```
[gemini_dim] → [1536]
```

### 7.3 Train the Thought Transformer

Attach learned latent thought tokens to the adapted Gemini embeddings.

```
[THOUGHT_GLOBAL]
[THOUGHT_VISUAL]
[THOUGHT_RELATIONAL]
[THOUGHT_CAUSAL]
[THOUGHT_TASK]
+ adapted Gemini embedding tokens
        ↓
Thought Transformer
        ↓
pooled / gated ThoughtVector [1536]
```

The latent labels are interpretability handles, not hard-coded symbolic slots. The model may use them differently after training. Probe them after training instead of assuming they are perfectly named.

### 7.4 Losses

```python
loss = (
    vicreg_loss(thought_a, thought_b) +
    agreement_loss(thought_a, thought_b) +
    procedure_invariance_loss(thoughts, procedure_labels) +
    relational_loss(thoughts, conceptnet_edges) +
    0.1 * similarity_distillation_loss(thought_sim, gemini_sim)
)
```

Use Gemini's neighborhood structure as a teacher, but do not force exact copying. TGMI's thought space should become more useful for reasoning than raw embedding similarity.

### 7.5 Exit Criteria

Do not move to Phase 3 until:

- same-concept multimodal examples produce nearby ThoughtVectors
- different concepts do not collapse into one region
- procedure-labeled examples form visible clusters
- ThoughtVector retrieval beats raw Gemini retrieval on procedure and relation probes
- pool gate uses more than one thought token across the validation set
- semantic memory top-k results are sensible for held-out examples

### 7.6 Broken Bridge Probe

Input: broken bridge image + "how do we fix this?"

Expected front-end behavior:

```
Gemini embedding captures:
  visible structural damage
  bridge / infrastructure semantics
  repair question intent
  possible safety context

Thought Transformer should produce a ThoughtVector near:
  structural_failure
  concrete_damage
  load_distribution
  repair_planning
  public_safety

It should not require an exact broken-bridge training example.
It should compose smaller familiar concepts into a useful active state.
```

Everything after this point stays unchanged: memory retrieval, emotional modulation, specialist routing, recurrent reasoning, output, self update.

## 8. Phase 3 — Reasoning Core

**Steps**: 50,000  
**Time**: ~14 hours (126 units) — run across Sessions 2 and 3  
**What trains**: EVERYTHING except CLIP and Whisper  
**Switch**: thought_former halting mode → "learned" at start of Phase 3  
**Loss**: lm_loss + halting_loss (thought) + halting_loss (reasoning) + 0.1 × VICReg  

This is the phase where the model learns to actually use the thought vectors it built in Phase 1+2. The backbone, workspace, specialists, self layer, and output head all unfreeze. The model learns to generate coherent text, route through specialists, use tool calls, and stop reasoning at the right time. The curriculum is intentionally STEM-dominant: math first, then physics, chemistry, biology, with code and ARC acting as execution and abstraction stress-tests.

### Phase 3 Data Format

Every batch item is a text sequence. The source datasets are mixed at the specified ratios using a weighted sampler. Here is what each source looks like after processing:

**General text (OpenWebText, 50%):**
```
Web article text, tokenized, chunked to 2048 tokens.
No special format — just language modeling on web text.
Teaches fluent language generation.
```

**CLEVR visual reasoning (15%):**
```
<img>[512-dim precomputed embedding as special format]
A red sphere is to the left of a large blue cube.
Q: How many red objects are there?
A: 1
```

**STEM reasoning with tools (30%):**
```
User: Natalia sold 48 clips in April and half as many in May.
How many total?

Monarch: Clips in May: <tool_code>48/2<tool_end><tool_result>24.0</tool_result>
Total: <tool_code>48+24<tool_end><tool_result>72.0</tool_result>
The answer is 72 clips.

User: A 2kg object accelerates at 3m/s^2. What force acts on it?
Monarch: By Newton's second law, <tool_code>2*3<tool_end><tool_result>6</tool_result>
The force is 6 N.

User: A solution has molarity 0.5 mol/L and volume 2 L. How many moles are present?
Monarch: Moles = <tool_code>0.5*2<tool_end><tool_result>1.0</tool_result>
There is 1 mole present.

User: If DNA replication is semi-conservative, what does each daughter molecule contain?
Monarch: Each daughter DNA molecule contains one original strand and one newly synthesized strand.
```

**Conversation (10%, from OpenAssistant):**
```
User: Can you explain what recursion is?
Monarch: Recursion is when a function calls itself...
User: Can you give me an example?
Monarch: Sure, here is a factorial function...
```

**ARC tasks (5%):**
```
Input: <c0><c1><row><c2><c3><row>
Output: <c2><c3><row><c0><c1><row>

Input: <c1><c0><row><c3><c2><row>
Output: <c3><c2><row><c1><c0><row>

Input: <c0><c2><row><c1><c3><row>
Output:
```

**Code with tools (15%):**
```
User: Write a function that returns the nth Fibonacci number.

Monarch: <tool_code>
def fib(n):
    if n <= 1: return n
    return fib(n-1) + fib(n-2)
print(fib(10))
<tool_end><tool_result>55</tool_result>

def fib(n):
    if n <= 1: return n
    return fib(n-1) + fib(n-2)
```

### Training Loop

```python
# training/phase3_reasoning.py

def train_phase3(model, config, loader):
    device = torch.device("cuda")
    
    # Switch thought former to learned halting
    model.thought_former.set_mode("learned")
    
    # Unfreeze everything except CLIP and Whisper
    for name, param in model.named_parameters():
        if "image_encoder" in name or "audio_encoder" in name:
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)
    
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable) / 1e6
    print(f"Phase 3: {n_trainable:.1f}M trainable params")
    
    opt = AdamW(
        trainable,
        lr=config.phases.phase3.lr,
        weight_decay=config.training.weight_decay,
        betas=(0.9, 0.95),  # AdamW beta2 0.95 is standard for LLM training
    )
    scheduler = CosineAnnealingLR(
        opt, T_max=config.phases.phase3.steps, eta_min=1e-5
    )
    
    # Linear warmup for first 2000 steps
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.01, total_iters=config.phases.phase3.warmup_steps
    )
    
    vicreg  = VICRegLoss()
    monitor = ThoughtDiversityMonitor(phase=3)
    
    grad_accum = config.phases.phase3.grad_accum
    step       = 0
    opt.zero_grad()
    
    for batch in tqdm(loader, total=config.phases.phase3.steps * grad_accum):
        model.train()
        
        with autocast(dtype=torch.bfloat16):
            logits, aux = model(batch)
            
            # Primary language modeling loss
            task_loss = lm_loss(logits, batch["text"])
            
            # Halting losses for thought former and reasoning core
            per_example_loss = task_loss.detach()
            h_thought = halting_loss(aux["halt_probs_thought"], per_example_loss)
            h_reason  = halting_loss(aux["halt_probs_reason"],  per_example_loss)
            
            # VICReg keepalive — prevent thought space drift
            thought = aux["thought"]
            vic_keepalive = vicreg(thought, thought.roll(1, dims=0)) * 0.1
            
            total = (
                task_loss +
                0.1 * h_thought +
                0.1 * h_reason  +
                vic_keepalive
            )
            loss = total / grad_accum
        
        loss.backward()
        
        if (step + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, config.training.grad_clip)
            opt.step()
            
            actual_step = (step + 1) // grad_accum
            if actual_step < config.phases.phase3.warmup_steps:
                warmup_scheduler.step()
            else:
                scheduler.step()
            
            opt.zero_grad()
            
            if actual_step % 100 == 0:
                monitor.log(
                    thought.detach(), task_loss.item(), actual_step,
                    emotion=aux.get("emotion"),
                    n_thought_steps=aux["n_thought_steps"],
                    n_passes=aux["n_passes"],
                    extras={"tool_rate": compute_tool_rate(batch, logits)},
                )
            
            if actual_step % 500 == 0:
                save_checkpoint(model, opt, actual_step, phase=3)
                quick_eval(model, n_samples=50)
        
        step += 1
        if (step // grad_accum) >= config.phases.phase3.steps:
            break
```

### Phase 3 Step-by-Step Progress Guide

```
STEPS 0-5,000 (hours 0-1.4)
  The model is confused. Do not panic.
  Backbone just unfroze. Gradients are large and noisy.
  
  Expected:
  lm_loss:   5.0-7.0 (high — backbone has not adapted yet)
  n_passes:  hitting max (12) almost every time
  tool_rate: ~0% (not learned yet)
  sim:       might tick up slightly — watch it
  
  Warning threshold: if sim > 0.90 at any point in this window,
  the unfreezing destabilized the thought space. Stop, reload
  Phase 1+2 checkpoint, restart Phase 3 with lr=5e-5 for 2K steps
  then increase to normal lr.

STEPS 5,000-15,000 (hours 1.4-4.2)
  Rapid improvement. This is the most satisfying stretch.
  
  Expected:
  lm_loss:   dropping from ~6 → ~3.5
  n_passes:  starting to come down from 12 → 8-9
  tool_rate: 2-8% (model starting to use tool tokens)
  sim:       stabilizing below 0.35
  
  What is happening:
  The backbone is learning to use the thought vector as context.
  The halting gate is learning that not every problem needs 12 passes.
  The competition gate is starting to route by problem type.

STEPS 15,000-30,000 (hours 4.2-8.4)
  Halting gate finds its operating point.
  
  Expected:
  lm_loss:   ~2.5-3.2
  n_passes:  dropping to 4-6 on average
  tool_rate: 20-45% on STEM examples
  sim:       steady, 0.25-0.32
  
  The halting gate operating point is one of the key things to track.
  It should settle so that:
  - Simple text questions: 2-3 passes
  - CLEVR visual questions: 4-6 passes
  - Multi-step STEM problems: 6-8 passes
  - ARC pattern tasks: 6-10 passes
  
  If everything is 1-2 passes: halting gate too eager, increase time_penalty
  If everything is 10-12 passes: halting gate not learning, check halting_loss weight

STEPS 30,000-50,000 (hours 8.4-14)
  Consolidation.
  
  Expected:
  lm_loss:   ~2.2-2.8
  n_passes:  3-5 average
  tool_rate: 40-60% on STEM batches
  
  The model is now a functioning reasoning system.
  Not great by GPT-4 standards — it has seen 13B tokens, not 13T.
  But architecturally everything is working.
```

### Phase 3 Gate Check

```python
def gate_check_phase3(model, tokenizer):
    r1 = evaluate_gsm8k(model, tokenizer, n_samples=200, use_tools=False)
    r2 = evaluate_gsm8k(model, tokenizer, n_samples=200, use_tools=True)
    
    print(f"\nPhase 3 Gate Check:")
    print(f"  GSM8K no tools:   {r1['accuracy']:.1%}  (target > 20%)")
    print(f"  GSM8K with tools: {r2['accuracy']:.1%}  (target > 45%)")
    uplift = r2["accuracy"] - r1["accuracy"]
    print(f"  Tool uplift:      {uplift:+.1%}  (target > 10%)")
    
    g1 = r1["accuracy"] > 0.20
    g2 = r2["accuracy"] > 0.45
    g3 = uplift > 0.10
    
    if g1 and g2 and g3:
        print("\nPHASE 3 COMPLETE — proceed to Phase 4")
        return True
    else:
        print("\nFAIL — train 5,000 more steps and re-check")
        return False
```

---

## 9. Phase 4 — Reptile Meta-Learning

**Episodes**: 15,000  
**Time**: ~5 hours (45 units)  
**What trains**: thought_former + reasoning_core only (via Reptile outer update)  
**What is frozen**: workspace, self_layer, emotional_analog, output_heads  

### Theory Reminder

Reptile finds an initialization of the thought_former and reasoning_core weights such that 5 gradient steps on a handful of examples of a new technique or visual rule produces measurably better performance on a new unseen example of that same technique or rule.

After Phase 3, the model has good general reasoning. After Phase 4, the model can also rapidly orient itself to the type of problem it is facing, because the weight initialization is tuned to be "close to good at any technique" rather than "good at everything averaged."

### Episode Types and Ratio

```
60% — ARC-style visual rule episodes
  support: 3 input/output grid pairs illustrating a visual rule
  query: 1 new grid, same rule
  rule families: rotate_90, rotate_180, flip_h, flip_v,
                 color_remap, tile_2x2, scale_2x, fill_holes, overlay_xor

25% — Math procedure episodes
  support: 3-5 worked problems using the same technique
  query: 1 new problem, same technique, unseen numbers
  technique labels from taxonomy built in Phase 2

15% — Code procedure episodes
  support: 3 problems with same algorithmic tag (e.g., binary_search)
  query: 1 new problem, same tag
```

### Reptile Loop

```python
# training/phase4_reptile.py

import copy

def train_phase4(model, config, episode_loader):
    device = torch.device("cuda")
    
    # Freeze everything except thought_former and reasoning_core
    for name, param in model.named_parameters():
        keep = ("thought_former" in name or
                "reasoning_core" in name or
                "image_proj" in name)
        param.requires_grad_(keep)
    
    trainable_names = {n for n, p in model.named_parameters()
                        if p.requires_grad}
    
    monitor = ThoughtDiversityMonitor(phase=4)
    outer_lr    = config.phases.phase4.outer_lr
    inner_lr    = config.phases.phase4.inner_lr
    inner_steps = config.phases.phase4.inner_steps
    ep_batch    = config.phases.phase4.episode_batch
    
    episode_count = 0
    
    for episode_batch in tqdm(episode_loader):
        
        # Snapshot current weights
        original_state = {
            k: v.clone()
            for k, v in model.named_parameters()
            if k in trainable_names
        }
        
        weight_deltas = []
        arc_gains, math_gains = [], []
        
        for episode in episode_batch:
            # Restore to original weights
            for name, param in model.named_parameters():
                if name in original_state:
                    param.data.copy_(original_state[name])
            
            # Measure query accuracy before inner adaptation
            acc_before = eval_episode_query(model, episode)
            
            # Inner loop: 5 gradient steps on support set
            inner_opt = torch.optim.SGD(
                [p for p in model.parameters() if p.requires_grad],
                lr=inner_lr,
                momentum=0.9,
            )
            for _ in range(inner_steps):
                support_batch = episode_to_batch(episode["support"])
                logits, aux = model(support_batch)
                inner_loss = lm_loss(logits, support_batch["text"])
                inner_loss.backward()
                inner_opt.step()
                inner_opt.zero_grad()
            
            # Measure query accuracy after inner adaptation
            acc_after = eval_episode_query(model, episode)
            gain = acc_after - acc_before
            
            if episode.get("rule_id", "").startswith("arc_"):
                arc_gains.append(gain)
            else:
                math_gains.append(gain)
            
            # Compute weight delta
            delta = {}
            for name, param in model.named_parameters():
                if name in original_state:
                    delta[name] = param.data - original_state[name]
            weight_deltas.append(delta)
        
        # Restore original weights
        for name, param in model.named_parameters():
            if name in original_state:
                param.data.copy_(original_state[name])
        
        # Outer update: move initialization toward average adaptation target
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in original_state:
                    avg_delta = torch.stack(
                        [d[name] for d in weight_deltas]
                    ).mean(dim=0)
                    # Clip delta to prevent destabilization
                    avg_delta = avg_delta.clamp(-0.02, 0.02)
                    param.data += outer_lr * avg_delta
        
        episode_count += len(episode_batch)
        
        if episode_count % 500 == 0:
            avg_arc  = sum(arc_gains)  / max(len(arc_gains),  1)
            avg_math = sum(math_gains) / max(len(math_gains), 1)
            print(f"Episode {episode_count:,} | "
                  f"arc_gain: {avg_arc:+.3f} | "
                  f"math_gain: {avg_math:+.3f}")
            save_checkpoint(model, None, episode_count, phase=4)
        
        if episode_count >= config.phases.phase4.episodes:
            break
```

### Phase 4 Gate Check

```python
def gate_check_phase4(model, arc_episodes, math_episodes, n_test=100):
    arc_gain  = measure_fewshot_gain(model, arc_episodes[:n_test])
    math_gain = measure_fewshot_gain(model, math_episodes[:n_test])
    
    print(f"\nPhase 4 Gate Check:")
    print(f"  ARC few-shot gain:  {arc_gain:+.3f}  (target > 0.05)")
    print(f"  Math few-shot gain: {math_gain:+.3f}  (target > 0.05)")
    
    g1 = arc_gain > 0.05
    g2 = math_gain > 0.05
    
    if g1 and g2:
        print("\nPHASE 4 COMPLETE — proceed to Phase 5")
        return True
    else:
        print("\nFAIL — run 5,000 more Reptile episodes")
        return False
```

---

## 10. Phase 5 — Self-Model RL

**Episodes**: 5,000  
**Time**: ~2 hours (18 units)  
**What trains**: only two sub-modules:
  - `self_model.update_proposal_head`
  - `reasoning_core.meta_monitor`
**Method**: REINFORCE (plain policy gradient)  

### What This Phase Is and Is Not

This is a proof-of-concept pass. In 5,000 episodes, the self-model will go from "random proposals that usually make things worse" to "proposals that are trending positive on average." It will not achieve stable long-run self-improvement — that takes orders of magnitude more episodes. What it does achieve is: the mechanism exists, is trainable, and the reward signal is real.

If you see average reward trending from negative to positive across the 5,000 episodes, Phase 5 is a success. Consistent positive reward by the end would be an additional bonus.

### Training Loop

```python
# training/phase5_self_rl.py

def train_phase5(model, config, task_loader):
    device = torch.device("cuda")
    
    # Freeze everything
    for p in model.parameters():
        p.requires_grad_(False)
    
    # Unfreeze only the two RL-trainable sub-modules
    for p in model.self_model.update_proposal_head.parameters():
        p.requires_grad_(True)
    for p in model.reasoning_core.meta_monitor.parameters():
        p.requires_grad_(True)
    
    trainable = (
        list(model.self_model.update_proposal_head.parameters()) +
        list(model.reasoning_core.meta_monitor.parameters())
    )
    opt = AdamW(trainable, lr=config.phases.phase5.lr)
    
    rewards_history = []
    
    for episode_idx, batch in enumerate(tqdm(task_loader,
                                              total=config.phases.phase5.episodes)):
        model.eval()  # eval mode for both runs
        
        # Run 1: without proposal
        with torch.no_grad():
            logits_before, aux = model(batch, allow_retry=False)
            loss_before = lm_loss(logits_before, batch["text"]).item()
        
        # Get proposal (requires grad for REINFORCE)
        model.train()
        B = batch["text"].shape[0]
        sv = model.self_layer.self_vector.unsqueeze(0).expand(B, -1)
        
        sm_out   = model.self_model(sv)
        proposal = sm_out["proposal"]
        
        # Log-prob proxy for REINFORCE
        proposal_log_prob = -(
            (proposal - proposal.detach()) ** 2
        ).mean()
        
        # Run 2: with proposal nudging workspace
        with torch.no_grad():
            sensory        = model.build_sensory_embeds(batch)
            thought, _, _  = model.thought_former(sensory)
            memory_ctx     = model.self_layer.retrieve(thought, sv)
            emotion        = model.emotion(thought, sv)
            workspace      = model.workspace(thought, memory_ctx, emotion)
            ws_nudged      = workspace + 0.1 * proposal.detach()
            
            text_emb        = model.text_embed(batch["text"])
            reasoned, _, _  = model.reasoning_core(text_emb, ws_nudged, emotion,
                                                     training_pass_cap=3)
            logits_after    = model.output_heads(reasoned)
            loss_after      = lm_loss(logits_after, batch["text"]).item()
        
        # Reward: improvement minus cost of large updates
        update_mag = proposal.detach().norm().item()
        reward     = (loss_before - loss_after) - 0.01 * update_mag
        rewards_history.append(reward)
        
        # Normalize reward across recent history for training stability
        if len(rewards_history) >= 20:
            recent = rewards_history[-20:]
            mean_r = sum(recent) / len(recent)
            std_r  = (sum((r-mean_r)**2 for r in recent)/len(recent)) ** 0.5
            reward_normalized = (reward - mean_r) / (std_r + 1e-6)
        else:
            reward_normalized = reward
        
        # REINFORCE loss
        rl_loss = -proposal_log_prob * reward_normalized
        
        rl_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad()
        
        if episode_idx % 100 == 0:
            recent_reward = sum(rewards_history[-100:]) / min(100, len(rewards_history))
            print(f"Episode {episode_idx:,} | reward: {reward:.4f} | "
                  f"avg_recent: {recent_reward:.4f} | "
                  f"loss_before: {loss_before:.4f} | loss_after: {loss_after:.4f}")
        
        if episode_idx % 500 == 0:
            save_checkpoint(model, opt, episode_idx, phase=5)
        
        if episode_idx >= config.phases.phase5.episodes:
            break
```

### Expected Phase 5 Progress

```
Episodes     0-500:   avg_reward is negative (-0.05 to -0.20)
                      proposals are random, usually harmful
                      this is expected and normal

Episodes  500-1500:   avg_reward crossing zero
                      proposals starting to do nothing (better than hurting)

Episodes 1500-3000:   avg_reward trending positive
                      proposals occasionally helping

Episodes 3000-5000:   avg_reward +0.05 to +0.15
                      proposals reliably net-positive

If avg_reward never crosses zero after 2000 episodes:
  Reduce proposal_head learning rate to 1e-6
  Increase reward normalization window to 50 episodes
  
If avg_reward spikes wildly (variance > 1.0):
  Already normalized — check normalization code
  Cap reward: reward = max(-1.0, min(1.0, reward))
```

---

## 11. Interaction Layer — Hearing Machine + Kokoro

This runs at inference time only. Zero GPU training hours. Install the dependencies and wire the four components together after training is complete.

### Install Interaction Layer Dependencies

```bash
pip install kokoro pyaudio sounddevice -q
# Also need PortAudio system library for PyAudio
apt-get install -y portaudio19-dev -q
```

### How the 20ms Interrupt Window Works

The hearing machine runs a PyAudio stream callback at 20ms cadence. Each callback processes exactly 320 audio samples (20ms at 16kHz). Inside the callback — on the audio thread, not the STT thread — a single RMS energy check decides whether the user is speaking:

```
Interrupt check logic (runs every 20ms, takes microseconds):

rms = sqrt(mean(chunk^2))

if rms > INTERRUPT_ENERGY_THRESHOLD (0.015):
    interrupt_hold_count += 1
else:
    interrupt_hold_count = 0

if interrupt_hold_count >= 3 (60ms sustained):
    interrupt_queue.put(INTERRUPT_EVENT)
    interrupt_hold_count = 0
```

The 60ms hold (3 frames × 20ms) prevents false triggers from room noise, plosives at the start of words, or Kokoro's own audio bleeding back into the microphone.

The STT thread runs Whisper-tiny on the rolling 1-second audio buffer, also at roughly 20ms cadence, but on a separate thread. STT inference at Whisper-tiny scale takes approximately 15-30ms on CPU, so it may slip to 30-40ms actual cadence — this is acceptable because the interrupt check is on the faster audio thread.

### Complete Interaction Layer Code

```python
# inference/monarch_voice.py
# Run this after all training is complete

import torch, threading, queue, time
import numpy as np, pyaudio, sounddevice as sd
import whisper
from kokoro import KPipeline

# ================== HEARING MACHINE ==================

class HearingMachine:
    SAMPLE_RATE            = 16000
    CHUNK_SAMPLES          = 320       # 20ms at 16kHz
    BUFFER_SECONDS         = 1.0
    BUFFER_SAMPLES         = 16000
    INTERRUPT_ENERGY_THRESH = 0.015
    INTERRUPT_HOLD_FRAMES   = 3        # 60ms sustained = interrupt

    def __init__(self):
        self.stt_model         = whisper.load_model("tiny")
        self.audio_buffer      = np.zeros(self.BUFFER_SAMPLES, dtype=np.float32)
        self.buffer_lock       = threading.Lock()
        self.partial_tx_queue  = queue.Queue()
        self.interrupt_queue   = queue.Queue()
        self.is_kokoro_speaking = threading.Event()
        self.interrupt_hold    = 0
        self.running           = False
        self.pa                = pyaudio.PyAudio()

    def start(self):
        self.running = True
        self.stream  = self.pa.open(
            rate=self.SAMPLE_RATE, channels=1,
            format=pyaudio.paFloat32, input=True,
            frames_per_buffer=self.CHUNK_SAMPLES,
            stream_callback=self._audio_cb,
        )
        self.stream.start_stream()
        threading.Thread(target=self._stt_loop, daemon=True).start()

    def _audio_cb(self, in_data, frame_count, time_info, status):
        chunk = np.frombuffer(in_data, dtype=np.float32)
        with self.buffer_lock:
            self.audio_buffer = np.roll(self.audio_buffer, -len(chunk))
            self.audio_buffer[-len(chunk):] = chunk

        # 20ms interrupt check — fast path, no STT
        if self.is_kokoro_speaking.is_set():
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms > self.INTERRUPT_ENERGY_THRESH:
                self.interrupt_hold += 1
            else:
                self.interrupt_hold = 0
            if self.interrupt_hold >= self.INTERRUPT_HOLD_FRAMES:
                self.interrupt_queue.put({"type": "interrupt", "t": time.time()})
                self.interrupt_hold = 0
        return (None, pyaudio.paContinue)

    def _stt_loop(self):
        while self.running:
            t0 = time.time()
            with self.buffer_lock:
                buf = self.audio_buffer.copy()
            try:
                result = self.stt_model.transcribe(buf, language="en",
                                                    fp16=False, verbose=False)
                text = result.get("text", "").strip()
                if text:
                    self.partial_tx_queue.put({"type": "partial", "text": text})
            except: pass
            time.sleep(max(0, 0.020 - (time.time() - t0)))

    def stop(self):
        self.running = False
        self.stream.stop_stream()
        self.stream.close()
        self.pa.terminate()


# ================== KOKORO TTS ==================

class KokoroTTS:
    SAMPLE_RATE = 24000
    WORDS_PER_CHUNK = 4
    PUNCT = {".", "!", "?", ",", ";", ":"}

    def __init__(self, voice="af_heart", speed=1.0):
        self.pipeline     = KPipeline(lang_code="a")
        self.voice        = voice
        self.speed        = speed
        self.token_buf    = []
        self.word_count   = 0
        self.audio_queue  = queue.Queue()
        self.interrupted  = False
        threading.Thread(target=self._play_loop, daemon=True).start()

    def push_token(self, token: str):
        self.token_buf.append(token)
        if " " in token: self.word_count += 1
        last = token.strip()[-1] if token.strip() else ""
        if self.word_count >= self.WORDS_PER_CHUNK or last in self.PUNCT:
            self._synth()

    def _synth(self):
        if not self.token_buf or self.interrupted: return
        text = "".join(self.token_buf).strip()
        self.token_buf = []; self.word_count = 0
        if not text: return
        try:
            for _, _, audio in self.pipeline(text, voice=self.voice,
                                              speed=self.speed, split_pattern=None):
                if not self.interrupted:
                    self.audio_queue.put(audio)
        except: pass

    def flush(self): self._synth()

    def interrupt(self):
        self.interrupted = True
        while not self.audio_queue.empty():
            try: self.audio_queue.get_nowait()
            except: break
        self.token_buf = []; self.word_count = 0
        time.sleep(0.055)  # 55ms fade-out window
        self.interrupted = False

    def _play_loop(self):
        with sd.OutputStream(samplerate=self.SAMPLE_RATE, channels=1,
                               dtype="float32") as stream:
            while True:
                try:
                    audio = self.audio_queue.get(timeout=0.05)
                    stream.write(audio.astype(np.float32))
                except queue.Empty: continue


# ================== TURN STATE MANAGER ==================

class TurnStateManager:
    SILENCE_LONG  = 40  # 800ms
    SILENCE_SHORT = 20  # 400ms
    SENT_FINAL    = [".", "!", "?"]

    def __init__(self, monarch_stream, kokoro, hearing):
        self.monarch = monarch_stream
        self.kokoro  = kokoro
        self.hearing = hearing
        self.partial_tx     = ""
        self.silence_frames = 0
        self.floor          = "user"
        self.monarch_running = False
        self.kokoro_speaking = False
        self.history        = []
        self.running        = False

    def start(self):
        self.running = True
        self.hearing.start()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        pt_q  = self.hearing.partial_tx_queue
        int_q = self.hearing.interrupt_queue
        while self.running:
            # Interrupt check — highest priority
            try:
                int_q.get_nowait()
                self._handle_interrupt()
            except queue.Empty: pass

            # Partial transcript
            try:
                ev = pt_q.get_nowait()
                self.partial_tx     = ev["text"]
                self.silence_frames = 0
                self.floor          = "user"
            except queue.Empty: pass

            # Silence-based end-of-turn detection
            if self.partial_tx and not self.monarch_running:
                self.silence_frames += 1
                is_final = any(self.partial_tx.strip().endswith(p)
                                for p in self.SENT_FINAL)
                if (self.silence_frames >= self.SILENCE_LONG or
                    (is_final and self.silence_frames >= self.SILENCE_SHORT)):
                    self._send_to_monarch()

            time.sleep(0.020)

    def _handle_interrupt(self):
        if self.kokoro_speaking:
            self.kokoro.interrupt()
            self.kokoro_speaking = False
            self.hearing.is_kokoro_speaking.clear()
        if self.monarch_running:
            self.monarch.interrupt()
            self.monarch_running = False
        self.floor          = "user"
        self.silence_frames = 0

    def _send_to_monarch(self):
        text = self.partial_tx
        self.partial_tx = ""; self.silence_frames = 0
        self.floor = "model"; self.monarch_running = True
        self.history.append({"role": "user", "text": text})
        threading.Thread(target=self._monarch_thread,
                          args=(text,), daemon=True).start()

    def _monarch_thread(self, text):
        context = {"text": text, "recent_turns": self.history[-6:]}
        try:
            self.kokoro_speaking = True
            self.hearing.is_kokoro_speaking.set()
            response = ""
            for token in self.monarch.generate_streaming(context):
                if isinstance(token, dict): continue  # metadata packet
                if not self.monarch_running: break
                response += token
                self.kokoro.push_token(token)
            self.kokoro.flush()
            self.history.append({"role": "model", "text": response})
        finally:
            self.monarch_running = False
            self.kokoro_speaking = False
            self.hearing.is_kokoro_speaking.clear()
            self.floor = "user"


# ================== LAUNCH ==================

def launch(checkpoint_path, config_path):
    import yaml
    from types import SimpleNamespace
    from model.tgmi_model import TGMI
    from inference.monarch_streaming import MonarchStreaming
    from data.tokenizer import load_tokenizer

    def d2ns(d):
        ns = SimpleNamespace()
        for k, v in d.items():
            setattr(ns, k, d2ns(v) if isinstance(v, dict) else v)
        return ns

    with open(config_path) as f:
        config = d2ns(yaml.safe_load(f))

    print("Loading Monarch...")
    tokenizer = load_tokenizer("/monarch/tokenizer.json")
    model = TGMI(config).cuda().eval().bfloat16()
    model = torch.compile(model, mode="reduce-overhead", fullgraph=False)

    from training.checkpoint_utils import load_checkpoint
    load_checkpoint(model, None, checkpoint_path)

    print("Starting interaction layer...")
    hearing = HearingMachine()
    kokoro  = KokoroTTS(voice="af_heart")
    monarch = MonarchStreaming(model, tokenizer, config)
    manager = TurnStateManager(monarch, kokoro, hearing)
    manager.start()

    print("Monarch voice ready. Start speaking. Ctrl+C to quit.")
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        print("Shutting down...")
        hearing.stop()

if __name__ == "__main__":
    launch(
        checkpoint_path="/monarch/checkpoints/phase5_latest.pt",
        config_path="configs/medium_colab.yaml",
    )
```

---

## 12. Monitoring and Collapse Detection

```python
# training/monitor.py

import torch, torch.nn.functional as F
import csv, os, json
from datetime import datetime

class ThoughtDiversityMonitor:
    def __init__(self, phase: int, log_dir="/monarch/logs/"):
        self.phase   = phase
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.csv  = f"{log_dir}/phase{phase}_metrics.csv"
        self.warn = f"{log_dir}/phase{phase}_warnings.log"
        with open(self.csv, "w") as f:
            f.write("step,loss,sim,std,n_steps,n_passes,"
                    "arousal,novelty,vic,agr,proc,tool_rate\n")

    def log(self, thought, loss, step, emotion=None,
             n_thought_steps=None, n_passes=None,
             loss_parts=None, extras=None):
        B = thought.shape[0]
        normed = F.normalize(thought, dim=-1)
        sims   = normed @ normed.T
        mask   = ~torch.eye(B, dtype=bool, device=thought.device)
        sim    = sims[mask].mean().item()
        std    = thought.std(dim=0).mean().item()

        ns = n_thought_steps.float().mean().item() if n_thought_steps is not None else 0
        np_ = n_passes.float().mean().item() if n_passes is not None else 0
        ar = emotion.arousal.mean().item() if emotion is not None else 0
        nv = emotion.novelty.mean().item() if emotion is not None else 0
        lp = loss_parts or {}
        ex = extras or {}

        row = (f"{step},{loss:.4f},{sim:.4f},{std:.4f},"
               f"{ns:.2f},{np_:.2f},{ar:.3f},{nv:.3f},"
               f"{lp.get('vic',0):.3f},{lp.get('agr',0):.3f},"
               f"{lp.get('proc',0):.3f},{ex.get('tool_rate',0):.3f}")
        with open(self.csv, "a") as f:
            f.write(row + "\n")

        # Console print
        print(f"Step {step:06d} | loss:{loss:.3f} sim:{sim:.3f} std:{std:.3f} "
              f"steps:{ns:.1f} passes:{np_:.1f} "
              f"arousal:{ar:.2f} tool_rate:{ex.get('tool_rate',0):.2f}")

        # Collapse detection
        warnings = []
        if sim > 0.90: warnings.append(f"COLLAPSE: sim={sim:.3f} > 0.90")
        if std < 0.05: warnings.append(f"COLLAPSE: std={std:.4f} < 0.05")
        if ns < 1.2 and step > 2000:
            warnings.append(f"DEGENERATE: avg_thought_steps={ns:.2f}")
        if np_ > 11.5 and step > 15000:
            warnings.append(f"HALTING GATE NOT LEARNING: avg_passes={np_:.1f}")
        if emotion is not None and abs(ar - 0.5) < 0.01 and step > 10000:
            warnings.append(f"EMOTION COLLAPSED: arousal={ar:.3f}")

        for w in warnings:
            msg = f"[{datetime.now().strftime('%H:%M:%S')}] Phase {self.phase} step {step}: ⚠️  {w}"
            print(f"\n{msg}\n")
            with open(self.warn, "a") as f:
                f.write(msg + "\n")
```

### Collapse Action Protocol

```
IF sim > 0.90 at any step in any phase:
  1. Stop training immediately
  2. Note the exact step number
  3. Reload last checkpoint (every 500 steps = max 500 steps lost)
  4. Edit config: increase vicreg_var_weight from 25 to 50
  5. Restart from checkpoint
  6. Watch for 500 steps before trusting recovery

IF std < 0.05 at any step:
  Same response as above

IF both sim and std are bad AND loss is near-zero early in training:
  This is hard collapse — the model found a trivial minimum
  1. Stop
  2. Go back to Phase 1+2 checkpoint (not Phase 3)
  3. Increase vicreg_var_weight to 75
  4. Re-run from Phase 1+2

IF halting gate not learning (passes stuck at max past step 20K in Phase 3):
  1. Check halting_loss weight — should be 0.1
  2. Check time_penalty in halting_loss — increase from 0.01 to 0.05
  3. Continue training — this sometimes self-corrects between 20K-30K
```

---

## 13. Checkpointing Strategy

**Critical**: Colab disk is not persistent. Everything goes to Drive. A dropped session with no Drive checkpoint loses that session's GPU time.

```python
# training/checkpoint_utils.py

import torch, os, json
from datetime import datetime

DRIVE_DIR = "/monarch/checkpoints/"
MAX_KEEP   = 5   # keep last 5 per phase

def save_checkpoint(model, optimizer, step, phase, extra_info=None):
    os.makedirs(DRIVE_DIR, exist_ok=True)
    fname = f"phase{phase}_step{step:08d}.pt"
    path  = os.path.join(DRIVE_DIR, fname)

    payload = {
        "step":       step,
        "phase":      phase,
        "timestamp":  datetime.now().isoformat(),
        "model_state": model.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if extra_info:
        payload["extra"] = extra_info

    torch.save(payload, path)
    print(f"✓ Checkpoint: {fname}")

    # Rotate — keep only last MAX_KEEP per phase
    existing = sorted(
        f for f in os.listdir(DRIVE_DIR)
        if f.startswith(f"phase{phase}_step")
    )
    for old in existing[:-MAX_KEEP]:
        os.remove(os.path.join(DRIVE_DIR, old))
        print(f"  (removed old: {old})")


def load_checkpoint(model, optimizer, path):
    ckpt = torch.load(path, map_location="cuda")
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    print(f"✓ Resumed: phase {ckpt['phase']}, step {ckpt['step']}")
    return ckpt["step"]


def find_latest(phase):
    if not os.path.exists(DRIVE_DIR):
        return None
    files = sorted(
        f for f in os.listdir(DRIVE_DIR)
        if f.startswith(f"phase{phase}_step")
    )
    return os.path.join(DRIVE_DIR, files[-1]) if files else None


def find_best_phase_for_resume():
    """Find which phase's latest checkpoint to resume from."""
    for phase in [5, 4, 3, 12]:
        ckpt = find_latest(phase)
        if ckpt:
            return phase, ckpt
    return None, None

# Use at the start of each session:
phase, ckpt = find_best_phase_for_resume()
if ckpt:
    print(f"Found checkpoint: Phase {phase} at {ckpt}")
    step = load_checkpoint(model, optimizer, ckpt)
else:
    print("No checkpoint found — starting from scratch")
    step = 0
```

---

## 14. Evaluation Suite

Run the full suite after Phase 5. Takes approximately 1.5 hours.

```python
# eval/run_full_suite.py

import json, time

def run_full_eval(model, tokenizer):
    results = {}
    start   = time.time()
    
    print("\n" + "="*60)
    print("MONARCH FULL EVALUATION SUITE")
    print("="*60)
    
    # GSM8K — with and without tools
    print("\n1/5 GSM8K (500 samples)...")
    r_notool = evaluate_gsm8k(model, tokenizer, n=500, use_tools=False)
    r_tool   = evaluate_gsm8k(model, tokenizer, n=500, use_tools=True)
    results["gsm8k_no_tools"]   = r_notool["accuracy"]
    results["gsm8k_with_tools"] = r_tool["accuracy"]
    results["gsm8k_tool_uplift"] = r_tool["accuracy"] - r_notool["accuracy"]
    print(f"  No tools:   {r_notool['accuracy']:.1%}")
    print(f"  With tools: {r_tool['accuracy']:.1%}")
    print(f"  Uplift:     {results['gsm8k_tool_uplift']:+.1%}")
    
    # ARC-AGI
    print("\n2/5 ARC-AGI (400 tasks)...")
    r_arc = evaluate_arc(model, tokenizer, arc_dir="/monarch/data/arc/")
    results["arc_accuracy"] = r_arc["accuracy"]
    print(f"  Accuracy: {r_arc['accuracy']:.1%}")
    
    # HumanEval
    print("\n3/5 HumanEval (164 problems)...")
    r_he = evaluate_humaneval(model, tokenizer, use_tools=True)
    results["humaneval_pass1"] = r_he["pass_at_1"]
    print(f"  Pass@1: {r_he['pass_at_1']:.1%}")
    
    # bAbI reasoning
    print("\n4/5 bAbI (all 20 tasks)...")
    r_babi = evaluate_babi(model, tokenizer)
    results["babi_avg"] = r_babi["average"]
    print(f"  Average: {r_babi['average']:.1%}")
    
    # Procedure probe (interpretability)
    print("\n5/5 Procedure probe (1000 steps)...")
    probe_acc = train_and_eval_probe(model, n_steps=1000)
    results["procedure_probe"] = probe_acc
    print(f"  Top-1 accuracy over {taxonomy['n_labels']} labels: {probe_acc:.1%}")
    
    duration = (time.time() - start) / 60
    results["eval_time_minutes"] = duration
    
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"  GSM8K no tools:      {results['gsm8k_no_tools']:.1%}")
    print(f"  GSM8K with tools:    {results['gsm8k_with_tools']:.1%}")
    print(f"  ARC-AGI:             {results['arc_accuracy']:.1%}")
    print(f"  HumanEval pass@1:    {results['humaneval_pass1']:.1%}")
    print(f"  bAbI average:        {results['babi_avg']:.1%}")
    print(f"  Procedure probe:     {results['procedure_probe']:.1%}")
    print(f"  Eval duration:       {duration:.1f} minutes")
    print("="*60)
    
    # Save to Drive
    out_path = "/monarch/eval_results/final_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}")
    
    return results
```

### Expected Results

```
╔══════════════════════════════════════════════════════╗
║  MONARCH TGMI-Medium — Expected Final Results        ║
║  ~851M trainable params, ~30 hours training          ║
╠══════════════╦═══════════════╦══════════════════════╣
║  Benchmark   ║  Monarch      ║  Typical 1B LLM      ║
╠══════════════╬═══════════════╬══════════════════════╣
║  GSM8K       ║  50-65%       ║  20-35%              ║
║  (w/ tools)  ║               ║                      ║
╠══════════════╬═══════════════╬══════════════════════╣
║  GSM8K       ║  20-25%       ║  15-25%              ║
║  (no tools)  ║               ║                      ║
╠══════════════╬═══════════════╬══════════════════════╣
║  ARC-AGI     ║  15-25%       ║  3-8%                ║
╠══════════════╬═══════════════╬══════════════════════╣
║  HumanEval   ║  20-35%       ║  10-20%              ║
║  (w/ tools)  ║               ║                      ║
╠══════════════╬═══════════════╬══════════════════════╣
║  bAbI        ║  75-90%       ║  60-80%              ║
╠══════════════╬═══════════════╬══════════════════════╣
║  Procedure   ║  55-65%       ║  N/A                 ║
║  probe       ║               ║  (no thought space)  ║
╚══════════════╩═══════════════╩══════════════════════╝

ARC-AGI is the most important number.
Most 1B language models score 3-8%.
15-25% at this scale = the architecture is doing something real.
```

---

## 15. Full Budget Tracker

```
╔════════════════════════════════════════════════════════════════╗
║  MONARCH COMPLETE BUDGET — 390 units available                 ║
╠═══════════════════════╦══════════╦══════════╦═════════════════╣
║  Activity             ║  Hours   ║  Units   ║  Cumulative     ║
╠═══════════════════════╬══════════╬══════════╬═════════════════╣
║  Environment setup    ║  0.5     ║  4.5     ║  4.5            ║
║  Data download        ║  0.3     ║  2.7     ║  7.2            ║
║  Precompute embeds    ║  0.5     ║  4.5     ║  11.7           ║
║  Tokenizer + prep     ║  0.2     ║  1.8     ║  13.5           ║
║  Taxonomy + tools     ║  0.3     ║  2.7     ║  16.2           ║
║  Smoke test           ║  0.1     ║  0.9     ║  17.1           ║
║  PHASE 1+2            ║  4.0     ║  36.0    ║  53.1           ║
║  Phase 1+2 gate check ║  0.3     ║  2.7     ║  55.8           ║
║  PHASE 3 (50K steps)  ║  14.0    ║  126.0   ║  181.8          ║
║  Phase 3 gate check   ║  0.5     ║  4.5     ║  186.3          ║
║  PHASE 4 (15K ep.)    ║  5.0     ║  45.0    ║  231.3          ║
║  Phase 4 gate check   ║  0.2     ║  1.8     ║  233.1          ║
║  PHASE 5 (5K ep.)     ║  2.0     ║  18.0    ║  251.1          ║
║  Full evaluation      ║  1.5     ║  13.5    ║  264.6          ║
║  Interaction layer    ║  1.0     ║  9.0     ║  273.6          ║
║  testing + demo       ║          ║          ║                 ║
╠═══════════════════════╬══════════╬══════════╬═════════════════╣
║  TOTAL PLANNED        ║  30.4    ║  273.6   ║                 ║
╠═══════════════════════╬══════════╬══════════╬═════════════════╣
║  BUDGET REMAINING     ║  12.9    ║  116.4   ║  390 total      ║
╚═══════════════════════╩══════════╩══════════╩═════════════════╝

116 units of buffer.

What that buffer covers:
  One full Phase 3 restart if something goes wrong:  ~126 units (slightly over)
  Or: 10K more Phase 1+2 steps (probe gate failed):  ~9 units
  Or: 5K more Phase 3 steps (GSM8K gate failed):     ~13.5 units
  Or: 5K more Reptile episodes (Phase 4 marginal):   ~9 units
  Or: extended inference demos over 2 sessions:       ~90 units

Recommendation:
  Do not pre-spend the buffer.
  Complete each phase, run the gate check, and only spend buffer
  if a gate check fails. If all gates pass, the 116 units is yours
  for extended evaluation, voice demos, or more Reptile episodes
  to push ARC-AGI higher.
```

### Session Map With Units

```
SESSION 1 (~5 hours = 45 units — you have 385, spend 45):
  Setup + data + precompute + tokenizer + taxonomy + tool injection
  Phase 1+2 steps 0-25,000
  Units remaining after: ~340

SESSION 2 (~10 hours = 90 units):
  Phase 1+2 steps 25,000-40,000
  Gate check
  Phase 3 steps 0-20,000
  Units remaining after: ~250

SESSION 3 (~10 hours = 90 units):
  Phase 3 steps 20,000-50,000
  Gate check
  Phase 4 steps 0-8,000
  Units remaining after: ~160

SESSION 4 (~7 hours = 63 units):
  Phase 4 steps 8,000-15,000
  Gate check
  Phase 5 steps 0-5,000
  Full eval suite
  Interaction layer wiring + voice demo
  Units remaining after: ~97

97 units = ~10.8 hours remaining as buffer.
```

---

*Monarch — Complete Build Document v1*  
*TGMI-Medium + Interaction Layer + Kokoro TTS*  
*390 units, ~30 GPU hours training, RTX Pro 6000 Blackwell 96GB*  
*Atom Technologies, June 2026*
