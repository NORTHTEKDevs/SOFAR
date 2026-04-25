# SOFAR benchmark sweep — gpt2-medium

**Run config**: 32 calibration examples × 1 epoch(s), rank=8, top-k directions=4, lr=0.0005, context lengths=[256, 512], samples per cell=4, seed=42

**Model**: gpt2-medium (354.8M params)

## Training

- Steps: 32
- Loss: 0.7589 → 0.0001 (delta +0.7588, best 0.0001)
- Wall-clock: 30.7s

## Results

| Suite | Ctx | Baseline | SOFAR (untrained) | SOFAR (trained) | Δ untrained | Δ trained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fidelity |   256 |   0.062 |   0.062 |   0.072 | +0.000 | +0.010 |
| fidelity |   512 |   0.029 |   0.029 |   0.026 | +0.000 | -0.003 |
| needle   |   256 |   0.000 |   0.000 |   1.000 | +0.000 | +1.000 |
| needle   |   512 |   0.000 |   0.000 |   0.917 | +0.000 | +0.917 |

## Methodology

Three back-to-back benchmark runs against the same model: (1) baseline (no SOFAR), (2) SOFAR-patched with adapter at identity-at-init, (3) SOFAR-patched with adapter trained on a synthetic long-context calibration corpus (magic-number recall, color tracking, name-location). Identical seeds and tokeniser configuration across all three. Adapter LoRA + beam_gate are the only trainable parameters; host model weights are frozen.

## Reproduce

```bash
pip install -e .
python examples/run_demo.py --model gpt2-medium
```

Sample sizes here are tuned for fast iteration. For publishable claims raise `--bench-samples` to 32+ and `--corpus-size` to 256+ and report standard errors.