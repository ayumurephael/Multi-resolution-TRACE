# Multi-resolution TRACE

A joint offline anomaly detector and root-variable ranker built on [TRACE](https://github.com/ayumurephael/TRACE/tree/aaf1f755388514304378f97e0ef1f16b42a48daf). The full training model has **47,044,495 parameters**. No benchmark results or weights from earlier models are attributed to this model.

[Method (中文)](docs/PAPER_METHOD.zh-CN.md) · [Implementation notes (中文)](docs/IMPLEMENTATION_APPENDIX.zh-CN.md) · [Configuration](docs/spec.json) · [Evaluation](BENCHMARKS.md)

## Computation

- The shared 32-to-256 corrected projection reads eight values, eight observation bits, eight row bits and eight statistics from the normalized native support. Each sensor contributes mean, population standard deviation, minimum, maximum, mean absolute first and second differences, median and IQR. Gaps break differences. Tail blocks retain real samples.
- Within a window, native and learned 8x and 32x views share eight SRSA layers. Two progressive fusion stages align each sensor separately. The temporal and relational streams use separate source distributions.
- Three independent point heads receive enhanced features. Their aligned logits yield mean Softplus evidence and one equivalent logit. The fine branch also conditions three rounds of ACER-GRU. Each root has a binary target. Reconstruction uses only masked native tokens.
- For TSB-AD-M, six fixed views of the entire input precede windowing. Every 2048/512 window runs the full model. Merge equivalent logits before interpolation and outer Softplus averaging.

## CPU example

```python
import torch
from shifted_attention import MultiResolutionConfig, SRSAACER

model = SRSAACER(MultiResolutionConfig()).eval()
x = torch.randn(1, 257, 4)
clock = torch.arange(257, dtype=torch.float64)[None]
with torch.inference_mode():
    out = model(x, torch.isfinite(x), clock, torch.ones(1, 4, dtype=torch.bool))
    point_scores = torch.nn.functional.softplus(out["anomaly_logits"])
    roots = out["root_logits"].sigmoid()
```

The example uses random weights. For real inputs retain the returned validity masks. Check [model tests](tests/test_mr_model.py), [training tests](tests/test_mr_training.py) and [benchmark tests](tests/test_mr_evaluation.py).

## Six H100s, one node

Install PyTorch with CUDA, the matching Triton runtime and the project test dependencies. The launcher expects an authenticated local `replacement-2016k-v2` corpus with verified manifests, a writable reader cache and an environment script. Set the environment paths for the target installation. No data, secrets or personal credentials are included.

```bash
export EXPECTED_SHA="$(git rev-parse HEAD)"
test "$EXPECTED_SHA" = "$(git ls-remote origin refs/heads/main | cut -f1)"
export ARTIFACTS="/data1/$USER/mr-trace/$EXPECTED_SHA"
bash launch_trace/mr_node.sh qualify
bash launch_trace/mr_node.sh train
```

Qualification checks the CUDA kernels, DDP gradient and replay parity, all seven channel widths, long windows, the 720,000-window placement, 8 warmup and 96 measured dual-view updates, then estimates validation and checkpoint costs. Training fails admission above 72 hours including the time reserve. Use `resume` for an interrupted admitted run with the same SHA and artifact directory.

Production starts from scratch with seed 17, 30,000 steps, global batch 24, 3,000-step warmup and cosine decay. Each global window contributes a clean and a masked view. Recovery checkpoints are taken every 1,000 steps. Joint selection uses synthetic validation at 8k, 16k, 24k and 30k. The test benchmark is outside the selection loop.
