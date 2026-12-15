# Latent tensor specs for the model families offered by the latent_shape
# combo on the Magik random-latent nodes: name -> (channels, spatial downscale).
#
# Each spec is verified against ComfyUI 0.48.2's canonical latent registry
# (comfy/latent_formats.py, with the family -> latent_format mapping in
# comfy/supported_models.py):
#   Anima         -> Wan21 format:         16 channels,  8x spatial
#   SD1.5         -> SD15:                  4 channels,  8x spatial
#   SDXL          -> SDXL:                  4 channels,  8x spatial
#   SD3 / Flux    -> SD3 / Flux:           16 channels,  8x spatial
#   Flux2         -> Flux2:               128 channels, 16x spatial
#   Qwen-Image    -> Wan21 format:         16 channels,  8x spatial
#   Hunyuan-Image -> HunyuanImage21 (the only Hunyuan image family in the
#                    registry):            64 channels, 32x spatial
#
# Only 2D image-latent families are listed: these nodes emit 4D
# [batch, channels, height // downscale, width // downscale] latents. Video
# families (Wan, Hunyuan-Video, Cosmos, LTXV, ...) use 3D/5D latents and are
# deliberately not offered here.
LATENT_SHAPES = {
    "Anima": (16, 8),
    "SD1.5": (4, 8),
    "SDXL": (4, 8),
    "SD3": (16, 8),
    "Flux": (16, 8),
    "Flux2": (128, 16),
    "Qwen-Image": (16, 8),
    "Hunyuan-Image": (64, 32),
}