"""CPU-only unit tests for Helium-20 Round-2 ComfyUI optimizations."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from unittest import mock

import torch

from comfy.cli_args import args as cli_args

cli_args.cpu = True

import comfy.ldm.krea2.model as krea2_mod  # noqa: E402
import comfy.ldm.moss_image.model as moss_mod  # noqa: E402
import comfy.ldm.wan.model as wan_mod  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import comfy.sd as sd_mod  # noqa: E402
import comfy_extras.nodes_lora_stack as lora_stack_mod  # noqa: E402
import comfy_extras.nodes_moss_image as moss_nodes  # noqa: E402
import comfy_extras.nodes_upscale_model as up_mod  # noqa: E402


def test_lora_body_slider_round2_presets_and_krea2_non_body():
    krea2_loaded = {
        "diffusion_model.txtfusion.layerwise_blocks.0.attn.wq.weight": 1,
        "diffusion_model.first.weight": 2,
        "diffusion_model.tmlp.0.weight": 3,
        "diffusion_model.tproj.1.weight": 4,
        "diffusion_model.last.linear.weight": 5,
        "diffusion_model.blocks.0.attn.wq.weight": 6,
        "diffusion_model.blocks.13.mlp.gate.weight": 7,
        "diffusion_model.blocks.14.attn.wq.weight": 8,
        "diffusion_model.blocks.21.attn.wo.weight": 9,
        "diffusion_model.blocks.22.attn.wq.weight": 10,
        "diffusion_model.blocks.27.attn.wo.weight": 11,
    }
    f_auto = lora_stack_mod.filter_lora_loaded_keys(krea2_loaded, preset="auto_body_face_lock")
    assert set(f_auto.values()) == {8, 9, 10}

    f_face = lora_stack_mod.filter_lora_loaded_keys(krea2_loaded, preset="krea2_face_only_0_13")
    assert set(f_face.values()) == {1, 6, 7}  # txtfusion allowed, non-body (.first/.tmlp/.tproj/.last.linear) blocked

    f_outer = lora_stack_mod.filter_lora_loaded_keys(krea2_loaded, preset="krea2_outer_no_body")
    assert set(f_outer.values()) == {6, 7, 10, 11}  # excludes txtfusion, non-body, and 14..21

    moss_loaded = {
        "diffusion_model.text_embedder.proj.weight": 1,
        "diffusion_model.layers.5.proj.q.weight": 2,
        "diffusion_model.layers.14.proj.q.weight": 3,
        "diffusion_model.layers.35.proj.q.weight": 4,
        "diffusion_model.layers.38.proj.q.weight": 5,
    }
    f_moss_outer = lora_stack_mod.filter_lora_loaded_keys(moss_loaded, preset="moss_style_outer_no_body")
    assert set(f_moss_outer.values()) == {2, 5}


def test_resolve_upscale_dtype_and_installed_upscalers_cpu_finite():
    class _Stub:
        def __init__(self, sh, sb, tags=()):
            self.supports_half = sh
            self.supports_bfloat16 = sb
            self.tags = tags

    assert up_mod.resolve_upscale_dtype(_Stub(True, True), "auto") == torch.float16
    assert up_mod.resolve_upscale_dtype(_Stub(False, True), "auto") == torch.bfloat16
    assert up_mod.resolve_upscale_dtype(_Stub(False, True, ("DySample",)), "auto") == torch.float32
    assert up_mod.resolve_upscale_dtype(_Stub(False, True), "fp16") == torch.bfloat16  # prevents DAT NaN
    assert up_mod.resolve_upscale_dtype(_Stub(False, True, ("DySample",)), "fp16") == torch.float32

    up_dir = Path("/home/dongseop/AI/ComfyUI/models/upscale_models")
    expected = {
        "2xLexicaRRDBNet.safetensors": torch.float16,
        "4xFaceUpDAT.safetensors": torch.bfloat16,
        "4xNomos2_realplksr_dysample.safetensors": torch.float32,
    }
    ModelLoader, _ = up_mod._get_spandrel()
    for fname, exp_dtype in expected.items():
        path = up_dir / fname
        if not path.is_file():
            continue
        import comfy.utils
        sd = comfy.utils.load_torch_file(str(path), safe_load=True)
        model = ModelLoader().load_from_state_dict(sd).eval()
        got = up_mod.resolve_upscale_dtype(model, "auto")
        assert got == exp_dtype, f"{fname}: got {got}, expected {exp_dtype}"
        # 16x16 CPU smoke check (skip slow CPU FP16 DAT which we never select)
        x = torch.rand(1, 3, 16, 16, dtype=got)
        model.to(got)
        with torch.no_grad():
            y = model(x)
        assert torch.isfinite(y).all(), f"{fname} produced non-finite output in {got}"


def test_vae_decode_3d_overlap_none_and_encode_tiled_bounded():
    seen = {}

    class _FakeVAE:
        latent_dim = 3
        extra_1d_channel = None
        handles_tiling = False
        disable_offload = False
        not_video = True
        device = torch.device("cpu")
        vae_dtype = torch.float32
        patcher = object()
        format_encoded = None
        upscale_ratio = (lambda x: x, 8, 8)
        downscale_ratio = (lambda x: x, 8, 8)

        _tile_bounded_shape = sd_mod.VAE._tile_bounded_shape

        def throw_exception_if_invalid(self):
            pass

        def vae_encode_crop_pixels(self, px):
            return px

        def memory_used_decode(self, shape, dtype):
            seen["decode_shape"] = shape
            return 1024

        def memory_used_encode(self, shape, dtype):
            seen["encode_shape"] = shape
            return 1024

        def decode_tiled_3d(self, samples, **kwargs):
            seen["decode_kwargs"] = kwargs
            return torch.zeros(1, 3, 1, 16, 16)

        def encode_tiled_3d(self, px, **kwargs):
            seen["encode_kwargs"] = kwargs
            return torch.zeros(1, 4, 1, 8, 8)

    fake = _FakeVAE()
    with mock.patch.object(mm, "load_models_gpu", lambda *a, **kw: None):
        sd_mod.VAE.decode_tiled(fake, torch.zeros(1, 16, 1, 32, 32), overlap=None)
        assert seen["decode_kwargs"]["overlap"] == (1, 8, 8)

        sd_mod.VAE.encode_tiled(fake, torch.zeros(1, 2048, 2048, 3))
        assert seen["encode_shape"] == (1, 3, 1, 256, 256)

    fake.latent_dim = 2
    fake.encode_tiled_ = lambda px, **kw: torch.zeros(1, 4, 8, 8)
    with mock.patch.object(mm, "load_models_gpu", lambda *a, **kw: None):
        sd_mod.VAE.encode_tiled(fake, torch.zeros(1, 2048, 2048, 3))
        assert seen["encode_shape"] == (1, 3, 512, 512)


def test_reset_cast_buffers_empty_fast_path_and_get_cast_buffer_rounding():
    mm.STREAM_CAST_BUFFERS.clear()
    mm.STREAM_AIMDO_CAST_BUFFERS.clear()
    mm.DIRTY_MMAPS.clear()
    mm.CROSS_STEP_STATE.clear()
    with mock.patch.object(mm, "current_loaded_models", []), \
         mock.patch.object(mm, "synchronize", side_effect=AssertionError("should not sync when empty")):
        mm.reset_cast_buffers()

    ref = object()
    buf = mm.get_cast_buffer(None, torch.device("cpu"), 52 * 1024 * 1024, ref)
    assert buf is not None and buf.numel() == 64 * 1024 * 1024
    mm.STREAM_CAST_BUFFERS.clear()


def test_moss_control_skip_and_edit_early_visual_error_and_numeric_sort():
    class _ExplodeVAE:
        def encode(self, x):
            raise AssertionError("VAE.encode should not run when strength == 0")

    pos, neg = [("p", {})], [("n", {})]
    out_p, out_n = moss_nodes.MOSSImageControl.execute(pos, neg, _ExplodeVAE(), color_map=torch.zeros(1, 8, 8, 3), strength=0.0)
    assert out_p is pos and out_n is neg

    class _NoVisualClip:
        cond_stage_model = types.SimpleNamespace(
            qwen35_9b=types.SimpleNamespace(transformer=types.SimpleNamespace(visual=None))
        )

    try:
        moss_nodes.TextEncodeMOSSImageEdit.execute(
            _NoVisualClip(), "edit", "ai-toolkit", {"image_1": torch.zeros(1, 16, 16, 3)}
        )
        raise AssertionError("Expected RuntimeError for disabled vision tower")
    except RuntimeError as exc:
        assert "COMFY_MOSS_KEEP_VISUAL=1" in str(exc)

    order = []
    class _OkClip:
        cond_stage_model = types.SimpleNamespace(
            qwen35_9b=types.SimpleNamespace(transformer=types.SimpleNamespace(visual=object()))
        )
        def tokenize(self, prompt, images=None):
            order.extend([int(round(im[0, 0, 0, 0].item())) for im in images])
            return {"k": [[(0, 1.0)]]}
        def encode_from_tokens_scheduled(self, tokens):
            return [("c", {})]

    imgs = {
        "image_10": torch.full((1, 8, 8, 3), 10.0),
        "image_2": torch.full((1, 8, 8, 3), 2.0),
    }
    moss_nodes.TextEncodeMOSSImageEdit.execute(_OkClip(), "edit", "ai-toolkit", imgs)
    assert order == [2, 10]


def test_sam3_bf16_roi_align_guard_and_prism_vram_guard_import():
    import comfy.ldm.sam3.detector as sam_det
    src = Path(sam_det.__file__).read_text(encoding="utf-8")
    assert "img_feat_2d.dtype == torch.bfloat16" in src

    guard_path = Path("/home/dongseop/AI/ComfyUI/custom_nodes/prism_vram_guard/__init__.py")
    if guard_path.is_file():
        spec = importlib.util.spec_from_file_location("prism_vram_guard_test", guard_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        val, report = mod.PrismVRAMGuard.execute(
            torch.tensor([1.0]), unload_text_encoders=False, min_free_vram_mb=0, min_free_ram_mb=0
        )
        assert val.item() == 1.0 and "vram_free=" in report


def test_krea2_and_wan_rope_cache_init():
    assert hasattr(krea2_mod.SingleStreamDiT, "clear_text_embedder_cache")
    src_k = Path(krea2_mod.__file__).read_text(encoding="utf-8")
    assert "self._rope_cache = []" in src_k
    assert "COMFY_KREA2_TEXT_CACHE_SIZE" in src_k
    src_w = Path(wan_mod.__file__).read_text(encoding="utf-8")
    assert "self._rope_cache = []" in src_w
    assert "apply_rope1_" in src_w
    assert os.path.isfile("/home/dongseop/AI/ComfyUI/custom_nodes/ComfyUI-GGUF/dequant.py")


def test_rife_ifnet_resconv_aligns_beta_dtype_and_warp_grid_device():
    from comfy_extras.frame_interpolation_models.ifnet import IFNet, ResConv

    block = ResConv(4, dtype=torch.float32)
    block.conv.to(dtype=torch.float16)
    x = torch.randn(1, 4, 8, 8, dtype=torch.float16)
    out = block(x)
    assert out.shape == x.shape and out.dtype == x.dtype

    net = IFNet()
    net._build_warp_grids(8, 8, torch.device("cpu"))
    assert net._warp_grids[(8, 8)][0].device == torch.device("cpu")
    net._build_warp_grids(8, 8, torch.device("cpu"))
    assert (8, 8) in net._warp_grids
