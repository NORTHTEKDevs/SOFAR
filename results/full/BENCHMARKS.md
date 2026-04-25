# SOFAR benchmark sweep — gpt2

**Run config**: 48 calibration examples × 2 epoch(s), rank=8, top-k directions=4, lr=0.0005, context lengths=[256, 512, 768], samples per cell=6, seed=42

**Model**: gpt2 (124.4M params)

## Training

- Steps: 96
- Loss: 1.8224 → 0.0001 (delta +1.8223, best 0.0000)
- Wall-clock: 29.4s

## Results

| Suite | Ctx | Baseline | SOFAR (untrained) | SOFAR (trained) | Δ untrained | Δ trained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fidelity |   256 |   0.027 |   0.027 |   0.054 | +0.000 | +0.028 |
| fidelity |   512 |   0.007 |   0.007 |   0.016 | +0.000 | +0.010 |
| fidelity |   768 |   0.014 |   0.014 |   0.019 | +0.000 | +0.006 |
| needle   |   256 |   0.000 |   0.000 |   0.333 | +0.000 | +0.333 |
| needle   |   512 |   0.000 |   0.000 |   0.278 | +0.000 | +0.278 |
| needle   |   768 |   0.000 |   0.000 |   0.444 | +0.000 | +0.444 |

## Methodology

Three back-to-back benchmark runs against the same model: (1) baseline (no SOFAR), (2) SOFAR-patched with adapter at identity-at-init, (3) SOFAR-patched with adapter trained on a synthetic long-context calibration corpus (magic-number recall, color tracking, name-location). Identical seeds and tokeniser configuration across all three. Adapter LoRA + beam_gate are the only trainable parameters; host model weights are frozen.

## Reproduce

```bash
pip install -e .
python examples/run_demo.py --model gpt2
```

Sample sizes here are tuned for fast iteration. For publishable claims raise `--bench-samples` to 32+ and `--corpus-size` to 256+ and report standard errors.