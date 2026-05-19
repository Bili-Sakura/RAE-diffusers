RAE Diffusers integration
=========================

This repository provides Diffusers-style components for Representation Autoencoders (RAE)
and DiT-DH latent diffusion under `src/diffusers`:

- `models/autoencoders/autoencoder_rae.py` — `RAEAutoencoder` (`ModelMixin` / `ConfigMixin`)
- `models/transformers/transformer_rae_ddt.py` — `RAEDDTTransformer2DModel`
- `schedulers/scheduling_flow_match_rae.py` — `RAEFlowMatchScheduler` (ODE/SDE, time-dist shift)
- `pipelines/rae/pipeline_rae.py` — `RAEPipeline` for class-conditional generation

Install locally:

```bash
pip install -e .
```

Convert checkpoints
---------------------

```bash
python scripts/convert_rae_to_diffusers.py \
  --transformer-checkpoint models/DiTs/.../stage2_model.pt \
  --stats-path models/stats/.../stat.pt \
  --autoencoder-config configs/autoencoder/dinov2_b.json \
  --output rae-ditdh-xl-diffusers \
  --model-size ditdh-xl \
  --time-dist-shift 6.93
```

Sample:

```bash
PYTHONPATH=src python scripts/sample_rae.py \
  --model rae-ditdh-xl-diffusers \
  --class-label 207 \
  --guidance-scale 2.0 \
  --num-inference-steps 50
```

For upstreaming to `huggingface/diffusers`, copy `src/diffusers` into the corresponding
package paths and register classes in lazy import tables.
