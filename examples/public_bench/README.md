# `zaudit` Public Checkpoint Calibration Suite

Standalone, isolated benchmarks verifying `zaudit` against ungated public Hugging Face checkpoints without adding any ML-framework dependencies to `zaudit` core.

## Reproduce (1 Command)

From the repository root:

```bash
uv run --isolated --with . --with-requirements examples/public_bench/requirements.txt \
  python examples/public_bench/run_all.py
```

Optional: pass `--dinov3` if `HF_TOKEN` is authorized for `facebook/dinov3-vits16-pretrain-lvd1689m`.

## Individual Benchmarks

- `bench_static_vision.py`: `facebook/dinov2-small` (+ optional DINOv3-Small) & `openai/clip-vit-base-patch32` + controlled degraded DINOv2 on `N=1024` streamed real RGB images.
- `bench_sadl_jepa.py`: `DavidSunok/SADL` (`lewm`, `intact`, and `JEPA-Training/J` glyph-shaped projector) on streamed `lerobot/pusht_image` frames, extracting both backbone `H` and projector `Z`.
- `bench_lewm_pusht.py`: `quentinll/lewm-pusht` official 18M PushT world model on `E=32` streamed `lerobot/pusht_image` episodes (clean rollout vs. action-shuffled/copy baseline via `Z_pred_base`).

## Cache Cleanup

All downloaded checkpoints and temporary caches live under `examples/public_bench/.cache/` (gitignored). Remove them anytime with:

```bash
rm -rf examples/public_bench/.cache
```
