# Magik Empty Latent

Extract this folder into ComfyUI/custom_nodes/, restart ComfyUI, then refresh the browser.
Find the nodes under **Magik/Image/Latent**.

Two random-orientation latent generators for image models.
**Magik Random Latent 3** picks square, portrait, or landscape with equal
probability (1/3); **Magik Random Latent 5** picks among five outcomes
(square, portrait A, portrait B, landscape A, landscape B) with equal
probability (1/5). The node outputs the chosen WIDTH/HEIGHT, an ORIENTATION
string (Square / Portrait / Landscape), and a zero-filled LATENT you can feed
straight into a sampler in place of an Empty Latent node. Set the seed widget
to "randomize" to get a different orientation each generation; the same seed
always yields the same outcome.

- Random Latent 3 widgets: `narrow_side` (512), `wide_side` (768), `square`
  (512), `batch_size` (1–99, default 1).
- Random Latent 5 widgets: `narrow_side_A`/`wide_side_A` (512/768),
  `narrow_side_B`/`wide_side_B` (512/896), `square` (512), `batch_size`.
- Dimension widgets accept values ≥ 1.
- `latent_shape` combo (both nodes): selects the latent tensor spec — channel
  count and spatial downscale — of the target model family:

  | Option (default first) | Channels | Downscale |
  |---|---|---|
  | **Anima** | 16 | 8 |
  | SD1.5 | 4 | 8 |
  | SDXL | 4 | 8 |
  | SD3 | 16 | 8 |
  | Flux | 16 | 8 |
  | Flux2 | 128 | 16 |
  | Qwen-Image | 16 | 8 |
  | Hunyuan-Image | 64 | 32 |

  The LATENT output is shaped `[batch, channels, height // downscale, width // downscale]`.
  Specs are verified against ComfyUI 0.48.2's latent registry
  (`comfy/latent_formats.py`). Only 2D image-latent families are offered:
  video families (Wan, Hunyuan-Video, Cosmos, ...) need 3D/5D latents and are
  not covered by this node. The default (Anima) reproduces the shape the node
  always used, so existing workflows are unaffected.
- `presets` combo (custom / 1MP / 1.5MP / 2MP / 4MP): a non-custom preset
  overrides the dimension widgets at execution time, so it works even via the
  API without the frontend.
- Included JS frontend greys out the dimension widgets while a preset is
  active and draws the effective preset values over them; your manually
  entered numbers stay intact underneath and are restored when you switch
  back to "custom". The overlay is purely visual.
- Dimensions that are not multiples of the downscale are floored by integer
  division (e.g. 515 → 64 latent pixels at 8x).

No extra dependencies.

## Tests

Unit tests live in `tests/` and use the real `comfy_api` + `torch` from an
isolated ComfyUI checkout — never production. Run from the pack folder:

```
python -m unittest discover -s tests -v
```

`COMFYUI_ROOT` can point at any ComfyUI checkout; when unset the suite falls
back to the workspace dev environment (`.dev-comfyui/ComfyUI`, see
`DEV_ENVIRONMENT.md`). Use a Python environment that has torch installed
(e.g. `.dev-comfyui/dev-venv/bin/python`).