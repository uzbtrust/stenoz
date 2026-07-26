# Models

The trained weights (`.pt`) are too large for this repo, so they're hosted
on Hugging Face Hub instead:

**https://huggingface.co/uzbtrust/stenoz-coronary-stenosis-unet**

Download:

```bash
python scripts/download_models.py
```

This places both files in this folder:

| File | Task | Test result |
|---|---|---|
| `unet_stenosis.pt` | Direct stenosis detection | F1 0.645 · sensitivity 95.7% |
| `unet_vessel.pt` | Vessel segmentation | Dice 0.702 |

Model architecture: `src/unet.py`. Metrics: `metrics.json`,
`metrics_stenosis.json` (in this folder, tracked in git).

The app also works without the weights — the sidebar automatically falls
back to the classical (Frangi) method (via the `available()` check in
`src/dlseg.py` and `src/dlstenosis.py`).
