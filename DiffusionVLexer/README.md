# DiffusionVLexer

This directory is the local workspace for DiffusionVL-Qwen2.5VL-7B related
work in this project.

Planned contents:

- model download notes and local path checks
- inference wrappers for DiffusionVL
- MIMIC-CXR report-generation data adapters
- visual-dependency token scoring
- trajectory-aware masking and fine-tuning scripts
- matched-TPF evaluation utilities

Keep new DiffusionVL-specific code here unless it must patch an upstream
external dependency.

## Current Utilities

### Environment

Do not run DiffusionVL with the old `lladamedv` environment unless its
dependencies match DiffusionVL. The released DiffusionVL custom processor
requires newer Transformers APIs such as `transformers.video_utils`.

Recommended:

```bash
conda create -n diffusionvl python=3.10 -y
conda activate diffusionvl
pip install -r DiffusionVLexer/requirements_diffusionvl.txt
```

### Inference smoke test

Run in a Python environment with `torch` and `transformers` installed:

```bash
python DiffusionVLexer/inference_smoke_test.py \
  --model-path .models/DiffusionVL-Qwen2.5VL-7B \
  --image /path/to/test_image.jpg \
  --prompt "Describe this image briefly." \
  --gen-length 32 \
  --steps 4
```

To test only processor/input construction without loading the 7B model:

```bash
python DiffusionVLexer/inference_smoke_test.py \
  --model-path .models/DiffusionVL-Qwen2.5VL-7B \
  --dry-run-inputs
```

If `--image` is omitted, the script uses a small synthetic RGB image.

### Mask hook notes

See `mask_hook_notes.md` for the current map of the official training and
inference hook points for BD3LM masking and token commitment.

### Method-code scaffolds

Create deterministic pipeline-validation splits:

```bash
python DiffusionVLexer/make_mimic_split.py
```

Build block-local pseudo-trajectories from token score JSONL:

```bash
python DiffusionVLexer/build_block_local_trajectory.py \
  --scores path/to/token_scores.jsonl \
  --out path/to/block_local_trajectory.jsonl \
  --policy visual_delay
```

Run rank-based exposure diagnostics:

```bash
python DiffusionVLexer/rank_exposure_diagnostic.py \
  --trajectory visual_delay=path/to/block_local_trajectory.jsonl
```

### Phase 1 block-local PTD infrastructure

The Phase 1 offline infrastructure follows
`codex_block_local_ptd_execution_brief.md` and does not load the 7B model,
train, or modify `external/DiffusionVL`.

Core files:

- `trajectory_schema.py`: schema version `block_local_ptd.v1`, validation,
  JSONL helpers, legacy adapter, and diagnostics summaries.
- `span_to_token_mapping.py`: manual char-span and word-span fallback mapping
  into semantic spans, local fragments, token roles, and block-local units.
- `block_local_parallelism.py`: separate `paper_constant_topk_schedule` and
  `official_transfer_schedule` implementations.
- `build_block_local_ptd_demo.py`: synthetic MIMIC-style demo generator.
- `diagnose_block_local_trajectory.py`: schema diagnostics and D=8/D=16
  cross-block span-rate comparison.

Generate the synthetic demo:

```bash
PYTHONDONTWRITEBYTECODE=1 python DiffusionVLexer/build_block_local_ptd_demo.py
```

Run diagnostics:

```bash
PYTHONDONTWRITEBYTECODE=1 python DiffusionVLexer/diagnose_block_local_trajectory.py \
  --trajectory diagnostics/diffusionvlexer/block_local_ptd_demo.trajectory.jsonl \
  --out-json diagnostics/diffusionvlexer/block_local_ptd_demo.diagnostic.json
```

Run tests:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_*.py'
```
