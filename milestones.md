# PyTorch Crash-Course Roadmap (Intermediate → Advanced)

Goal: Build real competence in PyTorch (autograd, training systems, performance, GPU, distributed).
Rule: Each milestone has a measurable pass/fail deliverable.

---

## Milestone 0: Setup + Baseline (0.5 day)
**Deliverables**
- Clean env (conda/venv), GPU working
- Sanity scripts:
  - `torch.cuda.is_available()` returns True (if you have NVIDIA GPU)
  - minimal forward/backward runs on GPU

**Pass criteria**
- You can run a tiny model on GPU without errors
- You can explain CPU vs GPU tensor placement and dtype

---

## Milestone 1: Autograd Mastery (1–2 evenings)
### 1.1 Micro Autograd Engine (micrograd-style)
**Deliverables**
- Implement reverse-mode autodiff for scalars or tiny tensors:
  - ops: add, mul, pow, relu (optional: matmul)
- `backward()` builds topo order and accumulates grads

**Pass criteria**
- Gradient checks match PyTorch on random tests within tolerance

### 1.2 Custom Backward in PyTorch
**Deliverables**
- Implement a custom op using `torch.autograd.Function`
  - Example: manual Linear layer or LayerNorm forward/backward

**Pass criteria**
- Outputs and grads match PyTorch’s reference implementation

---

## Milestone 2: Training Loop Fundamentals (2–4 evenings)
### 2.1 Minimal Training Framework (no Lightning)
**Deliverables**
- `train.py` supporting:
  - DataLoader
  - model, loss, optimizer
  - metrics logging (loss/acc)
  - reproducibility (seeds)
  - save/load checkpoint
  - resume training

**Pass criteria**
- Resume-from-checkpoint works and continues smoothly
- Training is stable and not wildly nondeterministic (within reason)

### 2.2 CIFAR-10 Baseline
**Deliverables**
- Train a simple CNN on CIFAR-10
- Record metrics and save best model

**Pass criteria**
- Hits a sane baseline accuracy (ex: 70%+ with a decent small CNN)
- GPU utilization isn’t pathetic (data pipeline not totally bottlenecked)

---

## Milestone 3: GPU + Numerics + AMP (Weekend)
### 3.1 Mixed Precision Training (AMP)
**Deliverables**
- Add AMP to training:
  - `torch.cuda.amp.autocast`
  - `GradScaler`
- Compare speed + memory vs FP32

**Pass criteria**
- Training remains stable (no NaNs)
- Measurable throughput improvement or reduced memory usage

### 3.2 Numerics Challenges (micro-tests)
**Deliverables**
- Implement:
  - numerically stable softmax
  - cross-entropy from logits (no `F.cross_entropy`)
- Write tests that demonstrate unstable versions fail

**Pass criteria**
- Stable versions pass tests, unstable versions fail under extreme inputs

---

## Milestone 4: Performance Engineering (2–5 days)
### 4.1 Benchmark Harness
**Deliverables**
- `benchmark.py` timing:
  - forward
  - backward
  - optimizer step
- Use CUDA events for accurate GPU timing
- Use `torch.utils.benchmark` if desired

**Pass criteria**
- Produces repeatable timing results and comparisons

### 4.2 Optimize a Hot Block (no custom CUDA yet)
Pick one:
- MLP block (Linear + GELU + Linear)
- Attention block (scaled dot-product attention)

**Deliverables**
- Baseline implementation + optimized attempt(s):
  - reduce Python overhead
  - try `torch.compile` (if available)
  - tune batch sizes, dtype, AMP
- Report speedup and correctness tolerance

**Pass criteria**
- Clear before/after benchmarks
- Correctness preserved (within tolerance for mixed precision)

---

## Milestone 5: “Advanced User” Systems Skills (1–2 weeks)
### 5.1 DDP Single-Machine Multi-GPU
**Deliverables**
- DDP training script:
  - `torch.distributed` init
  - `DistributedDataParallel`
  - `DistributedSampler` + `set_epoch`
  - AMP compatibility
  - checkpoint save/load (rank-safe)

**Pass criteria**
- Runs correctly on 2+ GPUs
- Scaling is meaningful (2 GPUs faster than 1 GPU)

### 5.2 Gradient Accumulation + Large Batch Equivalence
**Deliverables**
- Implement gradient accumulation
- Compare to true larger batch behavior (as close as possible)

**Pass criteria**
- Loss curves and gradients behave consistently across configurations

---

## Milestone 6: Research-Grade Mini Reproduction (2–3 weeks)
Pick ONE:
- LoRA fine-tuning on a small transformer
- diffusion toy model (MNIST/CIFAR)
- contrastive learning (SimCLR-ish) on CIFAR

**Deliverables**
- Train + evaluate
- 1–2 ablations (batch size, precision, augmentation, LR schedule)
- Write a short report: what changed, why, what broke

**Pass criteria**
- Reproduces the trend (not necessarily SOTA)
- You can explain failures and bottlenecks

---

# Daily “PyTorch LeetCode” Set (30–60 min/day)
Rotate through these micro-challenges:
1. Stable softmax + test vs unstable
2. Cross-entropy from logits
3. Custom op + gradcheck
4. Implement SGD+momentum, Adam
5. Gradient accumulation correctness test
6. Pin memory / num_workers tuning test
7. EMA weights + eval stability comparison
8. Scheduler implementation + LR plot
9. Top-k sampling + temperature (toy logits)
10. Profiling run + identify bottleneck

---

# Final Capstone (Best Single Proof of Skill)
**DDP CIFAR-10 + AMP + checkpoint-resume + benchmark suite**

**What you ship**
- `train.py` (single GPU and DDP)
- `benchmark.py`
- `gradcheck.py` (for any custom ops)
- README with exact commands + results

**Pass criteria**
- Clean reproducible runs
- Measured performance improvements
- No “it works on my machine” magic excuses
