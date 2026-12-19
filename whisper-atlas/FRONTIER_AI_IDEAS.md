# Whisper Frontier AI Roadmap — Under-Explored Local AI Technologies

Saved for Kelly (2026-12-13) — 7 high-leverage AI technologies whose building blocks already exist on consumer GPUs, yet the mainstream cloud-centric AI community has resisted or ignored them:

## 1. "Sleep-Time" Personal Learning (Overnight LoRA Consolidation)
- **The Gap:** Every LLM wakes up with amnesia — cloud providers can't maintain personalized weights for 100M users.
- **Local Advantage:** On a personal PC, you only have *one* user. An overnight LoRA consolidation job trains a tiny ~50 MB personal adapter over the day's best answers and user corrections so the model genuinely grows with you over time.

## 2. Live Activation Steering ("Mood & Concept Sliders" Inside the Model)
- **The Gap:** Prompt engineering is fragile; models often ignore system prompts.
- **Local Advantage:** Inject mathematical steering vectors directly into middle transformer layers at inference time — live UI sliders for **Directness, Humor, Caution, Verbosity, Conciseness, or Creativity** without retraining weights.

## 3. Automatic Speculative Decoding (1.8×–2.5× Free Speedup)
- **The Gap:** Pairing draft + target models is fiddly, so almost no consumer inference runner enables it automatically.
- **Local Advantage:** A tiny draft model (e.g. `0.5B`) predicts 5–6 tokens in a few milliseconds while a giant target model (e.g. `27B`/`35B`) verifies all of them in a single forward pass — **mathematically identical output quality at ~2× speed** on the exact same GPUs.

## 4. Dynamic MoE Expert Pruning & "Hot-Splicing"
- **The Gap:** Everyone treats MoE weight files (Gemma-4 128-expert, Qwen4-35B) as immutable bricks.
- **Local Advantage:** Profile which experts actually fire for your workloads, prune dead experts (shrinking a 33 GB model to ~18 GB with minimal quality drop), or splice specialist experts together into custom hybrids.

## 5. Neuro-Symbolic Hybrids (LLM + Deterministic Math/Logic Solvers)
- **The Gap:** Forcing LLMs to do exact math, scheduling, and constraint logic in plain text causes hallucinations.
- **Local Advantage:** Pair a fast local 9B model with a deterministic solver (Z3 / Rust constraint engine / Whisper Lang) so the LLM translates the problem and the solver *proves* the answer with 100% accuracy.

## 6. Local "Council of Specialists" (Small Models Beating Giant Ones)
- **The Gap:** Everyone assumes you need one massive 70B–400B model.
- **Local Advantage:** Three fast local specialists (**Builder + Skeptic + Verifier**) running a 2-round structured critique consistently match single models 5× larger while fitting on consumer GPUs.

## 7. Time-Travel / Branching Agent Sandboxes
- **The Gap:** Most coding agents run linearly and break files when they guess wrong.
- **Local Advantage:** Snapshot the workspace, run 3 candidate approaches in parallel isolated sandboxes, execute real tests on all 3, and automatically merge only the verified winner.
