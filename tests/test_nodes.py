"""Tests for the Magik random-latent nodes (Magik.RandomLatent3 / Magik.RandomLatent5).

Run from the pack folder, inside an isolated dev environment (never against
production ComfyUI — see DEV_ENVIRONMENT.md):

    python -m unittest discover -s tests -v

The suite uses the real comfy_api + torch from a ComfyUI checkout, found via
COMFYUI_ROOT or the workspace dev environment (.dev-comfyui/ComfyUI). The
pack is loaded as a package through spec_from_file_location with
submodule_search_locations, mirroring ComfyUI's custom-node loader, so the
pack's relative imports resolve.
"""

import importlib.util
import os
import re
import sys
import unittest


PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_DIR = os.path.dirname(PKG_DIR)


def _find_comfyui_root():
    candidates = [
        os.environ.get("COMFYUI_ROOT", ""),
        os.path.join(WORKSPACE_DIR, ".dev-comfyui", "ComfyUI"),
        os.path.join(os.path.dirname(WORKSPACE_DIR), "comfyui"),
        os.path.join(os.path.dirname(WORKSPACE_DIR), "ComfyUI"),
    ]
    for cand in candidates:
        if cand and os.path.exists(os.path.join(cand, "folder_paths.py")):
            return os.path.abspath(cand)
    raise RuntimeError("No ComfyUI checkout found for the test suite; set COMFYUI_ROOT.")


COMFYUI_ROOT = _find_comfyui_root()
if COMFYUI_ROOT not in sys.path:
    sys.path.insert(0, COMFYUI_ROOT)

# CPU-only hosts: comfy.model_management resolves its device at import time
# from cli_args; make it take the --cpu path before anything imports it
# (same bootstrap as comfyui-magik-timeline's tests).
try:
    import comfy.cli_args as _cli_args
    if getattr(_cli_args, "args", None) is None:
        _cli_args.args = _cli_args.parser.parse_args(["--cpu"])
except Exception:
    pass

_spec = importlib.util.spec_from_file_location(
    "comfyui_magik_empty_latent",
    os.path.join(PKG_DIR, "__init__.py"),
    submodule_search_locations=[PKG_DIR],
)
pkg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pkg
_spec.loader.exec_module(pkg)

import torch  # noqa: E402  (after the sys.path bootstrap above)

MagikRandomLatent3 = pkg.MagikRandomLatent3
MagikRandomLatent5 = pkg.MagikRandomLatent5
LATENT_SHAPES = pkg.magik_latent_shapes.LATENT_SHAPES


# --- Independent copies of the pack's tables: an accidental edit to the pack
# --- fails here instead of silently shipping wrong values.

EXPECTED_PRESETS_3 = {
    "1MP": {"narrow_side": 832, "wide_side": 1216, "square": 1024},
    "1.5MP": {"narrow_side": 1024, "wide_side": 1472, "square": 1280},
    "2MP": {"narrow_side": 1216, "wide_side": 1664, "square": 1408},
    "4MP": {"narrow_side": 1664, "wide_side": 2432, "square": 2048},
}

EXPECTED_PRESETS_5 = {
    "1MP": {"narrow_side_A": 832, "wide_side_A": 1216,
            "narrow_side_B": 896, "wide_side_B": 1152, "square": 1024},
    "1.5MP": {"narrow_side_A": 1024, "wide_side_A": 1472,
              "narrow_side_B": 1152, "wide_side_B": 1344, "square": 1280},
    "2MP": {"narrow_side_A": 1216, "wide_side_A": 1664,
            "narrow_side_B": 1280, "wide_side_B": 1536, "square": 1408},
    "4MP": {"narrow_side_A": 1664, "wide_side_A": 2432,
            "narrow_side_B": 1728, "wide_side_B": 2304, "square": 2048},
}

# Verified 2026-12-15 against ComfyUI 0.48.2: specs from comfy/latent_formats.py
# plus the family -> latent_format mapping in comfy/supported_models.py
# (Anima and Qwen-Image -> Wan21: 16ch/8x; SD15 and SDXL: 4ch/8x; SD3 and
# Flux: 16ch/8x; Flux2: 128ch/16x; HunyuanImage21: 64ch/32x).
EXPECTED_SHAPES = {
    "Anima": (16, 8),
    "SD1.5": (4, 8),
    "SDXL": (4, 8),
    "SD3": (16, 8),
    "Flux": (16, 8),
    "Flux2": (128, 16),
    "Qwen-Image": (16, 8),
    "Hunyuan-Image": (64, 32),
}


def run3(**kwargs):
    """Run MagikRandomLatent3.execute with defaults; returns (w, h, orientation, payload)."""
    params = dict(seed=0, presets="custom", narrow_side=512, square=512,
                  wide_side=768, batch_size=1, latent_shape="Anima")
    params.update(kwargs)
    out = MagikRandomLatent3.execute(**params)
    return out.args[0], out.args[1], out.args[2], out.args[3]


def run5(**kwargs):
    """Run MagikRandomLatent5.execute with test defaults (A=512x768, B=640x960,
    square=480 — every outcome maps to a unique (orientation, w, h) tuple)."""
    params = dict(seed=0, presets="custom", narrow_side_A=512, wide_side_A=768,
                  narrow_side_B=640, wide_side_B=960, square=480, batch_size=1,
                  latent_shape="Anima")
    params.update(kwargs)
    out = MagikRandomLatent5.execute(**params)
    return out.args[0], out.args[1], out.args[2], out.args[3]


class EntrypointTests(unittest.IsolatedAsyncioTestCase):
    async def test_comfy_entrypoint_returns_extension_with_both_nodes(self):
        from comfy_api.latest import ComfyExtension
        ext = await pkg.comfy_entrypoint()
        self.assertIsInstance(ext, ComfyExtension)
        nodes = await ext.get_node_list()
        self.assertEqual(nodes, [MagikRandomLatent3, MagikRandomLatent5])

    def test_web_directory_declared(self):
        self.assertEqual(pkg.WEB_DIRECTORY, "./js")


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.s3 = MagikRandomLatent3.GET_SCHEMA()
        self.s5 = MagikRandomLatent5.GET_SCHEMA()

    def _input(self, schema, name):
        for inp in schema.inputs:
            if inp.id == name:
                return inp
        self.fail(f"input {name!r} not found in {schema.node_id}")

    def test_node_ids_display_names_and_category(self):
        self.assertEqual(self.s3.node_id, "Magik.RandomLatent3")
        self.assertEqual(self.s3.display_name, "Magik Random Latent 3")
        self.assertEqual(self.s5.node_id, "Magik.RandomLatent5")
        self.assertEqual(self.s5.display_name, "Magik Random Latent 5")
        self.assertEqual(self.s3.category, "Magik/Image/Latent")
        self.assertEqual(self.s5.category, "Magik/Image/Latent")

    def test_input_order(self):
        self.assertEqual(
            [i.id for i in self.s3.inputs],
            ["seed", "presets", "narrow_side", "square", "wide_side", "batch_size", "latent_shape"])
        self.assertEqual(
            [i.id for i in self.s5.inputs],
            ["seed", "presets", "narrow_side_A", "wide_side_A", "narrow_side_B", "wide_side_B",
             "square", "batch_size", "latent_shape"])

    def test_output_ids(self):
        self.assertEqual([o.id for o in self.s3.outputs], ["WIDTH", "HEIGHT", "ORIENTATION", "LATENT"])
        self.assertEqual([o.id for o in self.s5.outputs], ["OUTPUT_W", "OUTPUT_H", "ORIENTATION", "LATENT"])

    def test_input_defaults(self):
        for schema in (self.s3, self.s5):
            self.assertEqual(self._input(schema, "seed").default, 0)
            self.assertEqual(self._input(schema, "presets").default, "custom")
            self.assertEqual(self._input(schema, "batch_size").default, 1)
            self.assertEqual(self._input(schema, "batch_size").min, 1)
            self.assertEqual(self._input(schema, "batch_size").max, 99)

    def test_preset_combo_options(self):
        for schema in (self.s3, self.s5):
            self.assertEqual(
                self._input(schema, "presets").options,
                ["custom", "1MP", "1.5MP", "2MP", "4MP"])

    def test_seed_allows_zero(self):
        for schema in (self.s3, self.s5):
            self.assertEqual(self._input(schema, "seed").min, 0)

    def test_dimension_inputs_min_one(self):
        # Regression guard (fix 1): dimension widgets must not allow 0, which
        # would produce an empty latent. Random Latent 5 always had min=1.
        for schema, names in (
            (self.s3, ["narrow_side", "square", "wide_side"]),
            (self.s5, ["narrow_side_A", "wide_side_A", "narrow_side_B", "wide_side_B", "square"]),
        ):
            for name in names:
                inp = self._input(schema, name)
                self.assertEqual(inp.min, 1, f"{schema.node_id}.{name}.min")
                self.assertGreater(inp.max, 0)

    def test_latent_shape_input(self):
        for schema in (self.s3, self.s5):
            inp = self._input(schema, "latent_shape")
            self.assertEqual(inp.default, "Anima")
            self.assertEqual(inp.options, list(EXPECTED_SHAPES))


class PresetTableTests(unittest.TestCase):
    def test_python_tables_match_expected(self):
        self.assertEqual(pkg.magik_latent_3.PRESETS_3, EXPECTED_PRESETS_3)
        self.assertEqual(pkg.magik_latent_5.PRESETS_5, EXPECTED_PRESETS_5)

    def test_js_tables_mirror_python_tables(self):
        with open(os.path.join(PKG_DIR, "js", "magik_latent_presets.js"), encoding="utf-8") as fh:
            js = fh.read()

        def parse_table(name):
            block = re.search(r"const " + name + r"\s*=\s*\{(.*?)\n\};", js, re.S)
            self.assertIsNotNone(block, f"table {name} not found in the JS file")
            table = {}
            for entry in re.finditer(r'"([^"]+)":\s*\{([^}]*)\}', block.group(1)):
                fields = {k: int(v) for k, v in re.findall(r"(\w+):\s*(\d+)", entry.group(2))}
                table[entry.group(1)] = fields
            return table

        self.assertEqual(parse_table("PRESETS_3"), EXPECTED_PRESETS_3)
        self.assertEqual(parse_table("PRESETS_5"), EXPECTED_PRESETS_5)

    def test_preset_dimensions_are_multiples_of_8(self):
        for table in (EXPECTED_PRESETS_3, EXPECTED_PRESETS_5):
            for preset in table.values():
                for value in preset.values():
                    self.assertEqual(value % 8, 0)


class RandomLatent3ExecutionTests(unittest.TestCase):
    def test_same_seed_is_deterministic(self):
        first = run3(seed=1234)
        second = run3(seed=1234)
        self.assertEqual(first[:3], second[:3])
        self.assertTrue(torch.equal(first[3]["samples"], second[3]["samples"]))

    def test_three_orientations_reachable_with_correct_mapping(self):
        seen = {}
        for seed in range(500):
            w, h, o, _ = run3(seed=seed)
            seen.setdefault(o, (w, h))
            if len(seen) == 3:
                break
        self.assertEqual(set(seen), {"Square", "Portrait", "Landscape"})
        self.assertEqual(seen["Square"], (512, 512))
        self.assertEqual(seen["Portrait"], (512, 768))
        self.assertEqual(seen["Landscape"], (768, 512))

    def test_non_custom_preset_overrides_widget_values(self):
        # API path: widgets carry junk values, the preset must win (the
        # behavior promised by the node's execute comment and README).
        for preset, expected in EXPECTED_PRESETS_3.items():
            w, h, o, payload = run3(seed=7, presets=preset, narrow_side=3, square=5, wide_side=11)
            if o == "Square":
                self.assertEqual((w, h), (expected["square"], expected["square"]))
            elif o == "Portrait":
                self.assertEqual((w, h), (expected["narrow_side"], expected["wide_side"]))
            else:
                self.assertEqual((w, h), (expected["wide_side"], expected["narrow_side"]))
            self.assertEqual(tuple(payload["samples"].shape[2:]), (h // 8, w // 8))

    def test_custom_preset_uses_widget_values(self):
        w, h, o, _ = run3(seed=1, presets="custom", narrow_side=640, square=480, wide_side=960)
        if o == "Square":
            self.assertEqual((w, h), (480, 480))
        elif o == "Portrait":
            self.assertEqual((w, h), (640, 960))
        else:
            self.assertEqual((w, h), (960, 640))

    def test_latent_is_zero_filled_float32_with_samples_key(self):
        w, h, _, payload = run3(seed=2, batch_size=3)
        self.assertIsInstance(payload, dict)
        self.assertEqual(list(payload), ["samples"])
        t = payload["samples"]
        self.assertEqual(t.dtype, torch.float32)
        self.assertTrue(torch.all(t == 0).item())
        self.assertEqual(tuple(t.shape), (3, 16, h // 8, w // 8))

    def test_dimensions_are_floored_not_rounded(self):
        # All three widgets equal, so the outcome does not matter.
        w, h, _, payload = run3(seed=0, narrow_side=515, square=515, wide_side=515)
        self.assertEqual((w, h), (515, 515))
        self.assertEqual(tuple(payload["samples"].shape[2:]), (64, 64))  # 515 // 8, not 65


class RandomLatent5ExecutionTests(unittest.TestCase):
    def test_same_seed_is_deterministic(self):
        first = run5(seed=4321)
        second = run5(seed=4321)
        self.assertEqual(first[:3], second[:3])
        self.assertTrue(torch.equal(first[3]["samples"], second[3]["samples"]))

    def test_five_outcomes_reachable_with_correct_mapping(self):
        seen = set()
        for seed in range(1000):
            w, h, o, _ = run5(seed=seed)
            seen.add((o, w, h))
            if len(seen) == 5:
                break
        self.assertEqual(seen, {
            ("Square", 480, 480),
            ("Portrait", 512, 768),
            ("Portrait", 640, 960),
            ("Landscape", 768, 512),
            ("Landscape", 960, 640),
        })

    def test_non_custom_preset_overrides_widget_values(self):
        for preset, expected in EXPECTED_PRESETS_5.items():
            w, h, o, payload = run5(
                seed=7, presets=preset,
                narrow_side_A=3, wide_side_A=5, narrow_side_B=11, wide_side_B=13, square=17)
            if o == "Square":
                self.assertEqual((w, h), (expected["square"], expected["square"]))
            elif o == "Portrait":
                self.assertIn((w, h), (
                    (expected["narrow_side_A"], expected["wide_side_A"]),
                    (expected["narrow_side_B"], expected["wide_side_B"])))
            else:
                self.assertIn((w, h), (
                    (expected["wide_side_A"], expected["narrow_side_A"]),
                    (expected["wide_side_B"], expected["narrow_side_B"])))
            self.assertEqual(tuple(payload["samples"].shape[2:]), (h // 8, w // 8))

    def test_latent_is_zero_filled_float32_with_samples_key(self):
        w, h, _, payload = run5(seed=2, batch_size=2)
        self.assertIsInstance(payload, dict)
        self.assertEqual(list(payload), ["samples"])
        t = payload["samples"]
        self.assertEqual(t.dtype, torch.float32)
        self.assertTrue(torch.all(t == 0).item())
        self.assertEqual(tuple(t.shape), (2, 16, h // 8, w // 8))


class LatentShapeTests(unittest.TestCase):
    def test_table_matches_expected(self):
        self.assertEqual(LATENT_SHAPES, EXPECTED_SHAPES)

    def test_default_shape_reproduces_legacy_tensor(self):
        # Backward compatibility (fix 5): the default latent_shape must
        # produce exactly the pre-combo shape [batch, 16, h//8, w//8].
        for runner in (run3, run5):
            w, h, _, payload = runner(seed=11)
            self.assertEqual(tuple(payload["samples"].shape), (1, 16, h // 8, w // 8))

    def test_each_shape_applied(self):
        for name, (channels, downscale) in EXPECTED_SHAPES.items():
            for runner in (run3, run5):
                w, h, _, payload = runner(seed=5, latent_shape=name)
                t = payload["samples"]
                self.assertEqual(t.shape[1], channels, name)
                self.assertEqual(t.shape[2], h // downscale, name)
                self.assertEqual(t.shape[3], w // downscale, name)

    def test_unknown_shape_raises_key_error(self):
        with self.assertRaises(KeyError):
            run3(seed=0, latent_shape="NotAModel")


if __name__ == "__main__":
    unittest.main()