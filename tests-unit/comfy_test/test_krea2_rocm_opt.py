from types import SimpleNamespace
import pytest
import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ldm.krea2.model as krea2_model  # noqa: E402
import comfy.ldm.modules.attention as comfy_attention  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import comfy.model_patcher as mp  # noqa: E402
import comfy.ops  # noqa: E402
from comfy_extras import nodes_easycache  # noqa: E402


def _make_tiny_krea2(device="cpu", dtype=torch.float32):
    torch.manual_seed(1234)
    model = krea2_model.SingleStreamDiT(
        features=256,
        tdim=64,
        txtdim=64,
        heads=4,
        kvheads=2,
        multiplier=2,
        layers=2,
        patch=2,
        channels=4,
        bias=False,
        theta=1e3,
        txtlayers=2,
        txtheads=2,
        txtkvheads=2,
        device=device,
        dtype=dtype,
        operations=comfy.ops.disable_weight_init,
    ).to(device=device, dtype=dtype)
    for name, p in model.named_parameters():
        if "scale" in name or "lin" in name:
            nn.init.normal_(p, std=0.05)
        else:
            nn.init.normal_(p, std=0.02)
    return model


def test_non_dynamic_load_priority_deprioritizes_krea2_text_adapters():
    dummy_model = nn.Linear(4, 4)
    patcher = mp.ModelPatcher(dummy_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    lin = nn.Linear(4, 4)

    for low_prio_name in (
        "diffusion_model.txtfusion.layerwise_blocks.0.attn.wq",
        "diffusion_model.txtfusion.projector",
        "diffusion_model.txtmlp.1",
        "txtfusion.refiner_blocks.1.mlp.down",
        "txtmlp.3",
        "diffusion_model.text_embedder.proj",
        "transformer.visual.blocks.0",
    ):
        assert patcher._non_dynamic_load_priority(low_prio_name, lin, 1024) == 0, low_prio_name

    for high_prio_name in (
        "diffusion_model.blocks.0.attn.wq",
        "diffusion_model.blocks.27.mlp.down",
        "diffusion_model.first",
        "diffusion_model.last.linear",
        "diffusion_model.tproj.1",
    ):
        assert patcher._non_dynamic_load_priority(high_prio_name, lin, 1024) == 1, high_prio_name


@torch.inference_mode()
def test_krea2_text_fusion_cache_hits_lru_and_guards(monkeypatch):
    model = _make_tiny_krea2(device="cpu", dtype=torch.float32)
    calls = {"txtfusion": 0}
    orig_forward = model.txtfusion.forward

    def counted_forward(*args, **kwargs):
        calls["txtfusion"] += 1
        return orig_forward(*args, **kwargs)

    # Wrap via monkeypatch on class/type without putting "forward" in instance __dict__
    monkeypatch.setattr(krea2_model.TextFusionTransformer, "forward", lambda self, *a, **kw: counted_forward(*a, **kw))

    x = torch.randn(1, 4, 4, 4)
    t1 = torch.tensor([0.8])
    t2 = torch.tensor([0.3])
    ctx_cond = torch.randn(1, 6, 2 * 64)
    ctx_uncond = torch.randn(1, 6, 2 * 64)

    out1 = model(x, t1, ctx_cond)
    assert calls["txtfusion"] == 1
    assert len(model._text_embed_cache) == 1

    # Same conditioning at a new timestep -> cache hit
    _ = model(x, t2, ctx_cond)
    assert calls["txtfusion"] == 1

    # Second conditioning (uncond) -> miss, fills 2-entry LRU
    _ = model(x, t1, ctx_uncond)
    assert calls["txtfusion"] == 2
    assert len(model._text_embed_cache) == 2

    # Both cond and uncond stay cached
    _ = model(x, t2, ctx_cond)
    _ = model(x, t2, ctx_uncond)
    assert calls["txtfusion"] == 2

    # Exact equality against uncached execution
    monkeypatch.setenv("COMFY_DISABLE_KREA2_TEXT_CACHE", "1")
    out1_uncached = model(x, t1, ctx_cond)
    assert calls["txtfusion"] == 3
    assert torch.equal(out1, out1_uncached)
    monkeypatch.delenv("COMFY_DISABLE_KREA2_TEXT_CACHE")

    # Patches bypass cache
    _ = model(x, t1, ctx_cond, transformer_options={"patches": {"post_input": []}})
    assert calls["txtfusion"] == 4

    # Submodule weight_function bypasses cache
    model.txtmlp[1].weight_function = [lambda w: w]
    _ = model(x, t1, ctx_cond)
    assert calls["txtfusion"] == 5
    model.txtmlp[1].weight_function = []

    # ModelPatcher._clear_resident_modules clears the Krea2 cache via clear_text_embedder_cache
    wrapper = nn.Module()
    wrapper.diffusion_model = model
    patcher = mp.ModelPatcher(wrapper, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    patcher._clear_resident_modules(untile=False, clear_caches=True)
    assert len(model._text_embed_cache) == 0


def test_krea2_training_backward_preserves_gradients(monkeypatch):
    model = _make_tiny_krea2(device="cpu", dtype=torch.float32)
    x = torch.randn(1, 4, 4, 4)
    ref = torch.randn(1, 4, 4, 4)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 6, 2 * 64)

    # Grad enabled even with mm.in_training == False still bypasses inference cache
    monkeypatch.setattr(mm, "in_training", False)
    _ = model(x, t, ctx)
    assert len(model._text_embed_cache) == 0

    # Training mode preserves differentiable path and gradients for both standard and ref_latents
    monkeypatch.setattr(mm, "in_training", True)
    out = model(x, t, ctx)
    out.square().mean().backward()
    assert model.blocks[0].attn.wq.weight.grad is not None
    assert model.txtfusion.projector.weight.grad is not None
    assert len(model._text_embed_cache) == 0

    model.zero_grad()
    out_ref = model(x, t, ctx, ref_latents=[ref], ref_latents_method="index_timestep_zero")
    out_ref.square().mean().backward()
    assert model.blocks[0].attn.wq.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
@torch.inference_mode()
def test_krea2_fused_ops_match_unfused_on_gpu(monkeypatch):
    monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    device = torch.device("cuda:0")
    model = _make_tiny_krea2(device=device, dtype=torch.bfloat16)

    x = torch.randn(1, 4, 8, 8, device=device, dtype=torch.bfloat16)
    ref = torch.randn(1, 4, 8, 8, device=device, dtype=torch.bfloat16)
    t = torch.tensor([0.6], device=device, dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 2 * 64, device=device, dtype=torch.bfloat16)

    monkeypatch.setenv("COMFY_DISABLE_KREA2_FUSED_OPS", "1")
    out_ref_std = model(x, t, ctx)
    out_ref_img = model(x, t, ctx, ref_latents=[ref], ref_latents_method="index_timestep_zero")

    monkeypatch.setenv("COMFY_DISABLE_KREA2_FUSED_OPS", "0")
    out_fused_std = model(x, t, ctx)
    out_fused_img = model(x, t, ctx, ref_latents=[ref], ref_latents_method="index_timestep_zero")

    assert torch.allclose(out_fused_std, out_ref_std, atol=5e-2, rtol=5e-2), (
        f"std max diff={(out_fused_std - out_ref_std).abs().max().item()}"
    )
    assert torch.allclose(out_fused_img, out_ref_img, atol=5e-2, rtol=5e-2), (
        f"ref max diff={(out_fused_img - out_ref_img).abs().max().item()}"
    )


def test_attention_comfy_kitchen_sol_expands_gqa(monkeypatch):
    captured = {}

    def fake_sol_attn(q, k, v, **kwargs):
        captured["q"] = q.shape
        captured["k"] = k.shape
        captured["v"] = v.shape
        return torch.zeros_like(q)

    monkeypatch.setattr(comfy_attention.comfy_kitchen, "sol_attn", fake_sol_attn)
    q = torch.randn(1, 4, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    v = torch.randn(1, 2, 8, 16)
    out = comfy_attention.attention_comfy_kitchen_sol(q, k, v, heads=4, skip_reshape=True, enable_gqa=True)
    assert captured["q"] == (1, 8, 4, 16)
    assert captured["k"] == (1, 8, 4, 16)
    assert captured["v"] == (1, 8, 4, 16)
    assert out.shape == (1, 8, 64)


@torch.inference_mode()
def test_conv3d_causal_zero_single_frame_uses_conv2d_after_kitchen_conv(monkeypatch):
    conv = comfy.ops.disable_weight_init.Conv3d(4, 6, kernel_size=(3, 3, 3), padding=(0, 1, 1))
    nn.init.normal_(conv.weight, std=0.1)
    nn.init.normal_(conv.bias, std=0.1)
    x = torch.randn(1, 4, 1, 8, 8)

    # Expected 3D causal_zero result
    expected = torch.nn.functional.conv3d(x, conv.weight[:, :, -1:, :, :], conv.bias, stride=conv.stride, padding=conv.padding)

    called = {"conv2d": 0, "kitchen": 0}
    orig_conv2d = torch.nn.functional.conv2d

    def spy_conv2d(*args, **kwargs):
        called["conv2d"] += 1
        return orig_conv2d(*args, **kwargs)

    def spy_kitchen_none(*args, **kwargs):
        called["kitchen"] += 1
        return None

    monkeypatch.setattr(comfy.ops, "kitchen_conv", spy_kitchen_none)
    monkeypatch.setattr(torch.nn.functional, "conv2d", spy_conv2d)

    out = conv._conv_forward(x, conv.weight, conv.bias, autopad="causal_zero")
    assert called["kitchen"] == 1
    assert called["conv2d"] == 1
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)

    # When kitchen_conv handles a large ROCm conv, it must still take precedence over conv2d
    sentinel = torch.zeros_like(expected)
    monkeypatch.setattr(comfy.ops, "kitchen_conv", lambda *a, **kw: sentinel)
    out_kitchen = conv._conv_forward(x, conv.weight, conv.bias, autopad="causal_zero")
    assert out_kitchen is sentinel
    assert called["conv2d"] == 1


def test_forecast_cache_node_registered():
    assert hasattr(nodes_easycache, "ForecastCacheNode")
    schema = nodes_easycache.ForecastCacheNode.define_schema()
    assert schema.node_id == "ForecastCache"
