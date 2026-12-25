import dataclasses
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
import comfy.quant_ops  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.text_encoders.krea2 as krea2_te  # noqa: E402
import comfy.text_encoders.qwen3vl as qwen3vl_te  # noqa: E402
from comfy.quant_ops import QuantizedTensor, TensorCoreConvRotW4A4Layout, TensorWiseINT8Layout  # noqa: E402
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


def _make_w4a4_linear(mp_ops, in_f, out_f, device, dtype=torch.bfloat16, quant_format="convrot_w4a4"):
    lin = mp_ops.Linear(in_f, out_f, bias=False, device=device, dtype=dtype)
    lin.quant_format = quant_format
    lin.comfy_cast_weights = False
    q = torch.randint(-128, 127, (out_f, in_f // 2), device=device, dtype=torch.int8)
    s = torch.randn(out_f, device=device, dtype=torch.float32).abs() * 0.02 + 1e-4
    params = TensorCoreConvRotW4A4Layout.Params(
        scale=s, orig_dtype=dtype, orig_shape=(out_f, in_f),
        convrot_groupsize=256, quant_group_size=64, linear_dtype="int4",
    )
    lin.weight = nn.Parameter(QuantizedTensor(q, "TensorCoreConvRotW4A4Layout", params), requires_grad=False)
    return lin


def _make_int8_linear(mp_ops, in_f, out_f, device, dtype=torch.bfloat16, convrot=True):
    lin = mp_ops.Linear(in_f, out_f, bias=False, device=device, dtype=dtype)
    lin.quant_format = "int8_tensorwise"
    lin.comfy_cast_weights = False
    q = torch.randint(-128, 127, (out_f, in_f), device=device, dtype=torch.int8)
    s = torch.randn(out_f, 1, device=device, dtype=torch.float32).abs() * 0.02 + 1e-4
    params = TensorWiseINT8Layout.Params(
        scale=s, orig_dtype=dtype, orig_shape=(out_f, in_f),
        convrot=convrot, convrot_groupsize=256, tiled=False,
    )
    lin.weight = nn.Parameter(QuantizedTensor(q, "TensorWiseINT8Layout", params), requires_grad=False)
    return lin


@pytest.mark.skipif(not (torch.cuda.is_available() and mm.is_amd()), reason="AMD ROCm GPU required")
@torch.inference_mode()
def test_combined_linear_resident_w4a4_int8_and_lora_unprepare(monkeypatch):
    monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    monkeypatch.delenv("COMFY_DISABLE_RESIDENT_COMBINED_LINEAR", raising=False)
    device = torch.device("cuda:0")
    torch.manual_seed(99)
    mp_ops = comfy.ops.mixed_precision_ops({}, compute_dtype=torch.bfloat16)

    # 1) Krea2 4-way Attention + 2-way SwiGLU on TensorCoreConvRotW4A4Layout
    class TinyW4A4Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = _make_w4a4_linear(mp_ops, 256, 256, device)
            self.wk = _make_w4a4_linear(mp_ops, 256, 128, device)
            self.wv = _make_w4a4_linear(mp_ops, 256, 128, device)
            self.gate = _make_w4a4_linear(mp_ops, 256, 256, device)
            self.combined_qkvg = comfy.ops.CombinedLinear((self.wq, self.wk, self.wv, self.gate))
            self.g = _make_w4a4_linear(mp_ops, 256, 128, device)
            self.u = _make_w4a4_linear(mp_ops, 256, 128, device)
            self.combined_gu = comfy.ops.CombinedLinear((self.g, self.u))

    blk = TinyW4A4Block()
    x = torch.randn(1, 32, 256, device=device, dtype=torch.bfloat16)

    ref_qkvg = [blk.wq(x), blk.wk(x), blk.wv(x), blk.gate(x)]
    ref_gu = [blk.g(x), blk.u(x)]

    wrapper = nn.Module()
    wrapper.diffusion_model = blk
    patcher = mp.ModelPatcher(wrapper, load_device=device, offload_device=torch.device("cpu"))
    patcher._optimize_resident_modules(device)

    assert blk.combined_qkvg._resident_weight is not None
    assert blk.combined_gu._resident_weight is not None

    # All 4 slices must share the exact same underlying storage pointer
    q_ptrs = {m.weight._qdata.untyped_storage().data_ptr() for m in blk.combined_qkvg.linears}
    s_ptrs = {m.weight._params.scale.untyped_storage().data_ptr() for m in blk.combined_qkvg.linears}
    assert q_ptrs == {blk.combined_qkvg._resident_weight._qdata.untyped_storage().data_ptr()}
    assert s_ptrs == {blk.combined_qkvg._resident_weight._params.scale.untyped_storage().data_ptr()}

    fused_qkvg = blk.combined_qkvg.forward(x).split((256, 128, 128, 256), dim=-1)
    for r, f in zip(ref_qkvg, fused_qkvg):
        assert torch.equal(r, f), f"w4a4 qkvg diff={(r - f).abs().max().item()}"

    fused_gu = blk.combined_gu.forward(x).split((128, 128), dim=-1)
    for r, f in zip(ref_gu, fused_gu):
        assert torch.equal(r, f), f"w4a4 gu diff={(r - f).abs().max().item()}"

    # Single-member patch via patch_weight_to_device must unprepare and clone slices cleanly
    wk_ref = blk.wk.weight.dequantize().clone()
    shared_ptr_before = blk.combined_qkvg._resident_weight._qdata.untyped_storage().data_ptr()
    patcher.patches["diffusion_model.wq.weight"] = [(0.0, (torch.zeros(256, 256, device=device, dtype=torch.bfloat16),), 1.0, None, None)]
    patcher.patch_weight_to_device("diffusion_model.wq.weight", device_to=device)

    assert blk.combined_qkvg._resident_weight is None
    assert isinstance(blk.wk.weight, QuantizedTensor)
    for m in blk.combined_qkvg.linears:
        if isinstance(m.weight, QuantizedTensor):
            assert m.weight._qdata.untyped_storage().size() == m.weight._qdata.numel() * m.weight._qdata.element_size()
            assert m.weight._params.scale.untyped_storage().size() == m.weight._params.scale.numel() * m.weight._params.scale.element_size()
    assert blk.wk.weight._qdata.untyped_storage().data_ptr() != shared_ptr_before
    assert torch.equal(blk.wk.weight.dequantize(), wk_ref)

    # Restore backup, clear patches, and re-pack via _optimize_resident_modules
    blk.wq.weight = nn.Parameter(patcher.backup["diffusion_model.wq.weight"].weight.to(device=device), requires_grad=False)
    patcher.patches.clear()
    patcher.backup.clear()
    patcher._optimize_resident_modules(device)
    assert blk.combined_qkvg._resident_weight is not None

    # _clear_resident_modules(untile=True) unpacks cleanly
    patcher._clear_resident_modules(untile=True, clear_caches=False)
    assert blk.combined_qkvg._resident_weight is None

    # 2) Per-row TensorWiseINT8Layout (Qwen3-VL style) with rms_norm + swiglu linear_input_act
    class TinyINT8MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = _make_int8_linear(mp_ops, 256, 128, device, convrot=True)
            self.up_proj = _make_int8_linear(mp_ops, 256, 128, device, convrot=True)
            self.combined_gate_up = comfy.ops.CombinedLinear((self.gate_proj, self.up_proj))

    mlp = TinyINT8MLP()
    norm_w = torch.randn(256, device=device, dtype=torch.bfloat16) * 0.1 + 1.0
    x_norm = comfy.ldm.common_dit.rms_norm(x, norm_w, 1e-6)
    ref_g = mlp.gate_proj.weight.linear_input_act(x_norm, None)
    ref_u = mlp.up_proj.weight.linear_input_act(x_norm, None)

    mlp_patcher = mp.ModelPatcher(mlp, load_device=device, offload_device=torch.device("cpu"))
    mlp_patcher._optimize_resident_modules(device)
    assert mlp.combined_gate_up._resident_weight is not None

    combined_plain = comfy.ops.linear_input_act(mlp.combined_gate_up, x_norm, None)
    assert combined_plain is not NotImplemented
    pg, pu = combined_plain.chunk(2, dim=-1)
    assert torch.equal(ref_g, pg), f"int8 plain gate diff={(ref_g - pg).abs().max().item()}"
    assert torch.equal(ref_u, pu), f"int8 plain up diff={(ref_u - pu).abs().max().item()}"

    combined_out = comfy.ops.linear_input_act(mlp.combined_gate_up, x, "rms_norm", norm_w, 1e-6)
    assert combined_out is not NotImplemented
    fg, fu = combined_out.chunk(2, dim=-1)
    # Fused rms_norm+int8 quant differs from separate bf16 rms_norm+int8 quant only by rounding.
    assert torch.allclose(ref_g, fg, atol=2e-2 * ref_g.abs().max().item(), rtol=2e-2), (
        f"int8 rms_norm gate diff={(ref_g - fg).abs().max().item()}"
    )
    assert torch.allclose(ref_u, fu, atol=2e-2 * ref_u.abs().max().item(), rtol=2e-2), (
        f"int8 rms_norm up diff={(ref_u - fu).abs().max().item()}"
    )

    mlp_patcher._clear_resident_modules(untile=True, clear_caches=False)
    assert mlp.combined_gate_up._resident_weight is None


def test_wan21_vae_still_decode_memory_estimate(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(torch.backends.cudnn, "enabled", False)
    monkeypatch.setattr(comfy.quant_ops, "ck", SimpleNamespace(fp16_conv3d=object()))
    monkeypatch.delenv("COMFY_DISABLE_WAN_VAE_STILL_ESTIMATE", raising=False)

    sd = {
        "decoder.middle.0.residual.0.gamma": torch.ones(64, 1, 1, 1),
        "decoder.head.0.gamma": torch.ones(16, 1, 1, 1),
        "encoder.conv1.weight": torch.zeros(16, 3, 3, 3, 3),
        "decoder.head.2.weight": torch.zeros(3, 16, 3, 3, 3),
    }
    vae = comfy.sd.VAE(sd=sd, device=torch.device("cpu"), dtype=torch.bfloat16)

    est_still = vae.memory_used_decode((1, 16, 1, 168, 112), torch.bfloat16)
    est_multi = vae.memory_used_decode((1, 16, 4, 168, 112), torch.bfloat16)
    stock_2200 = 2200 * 168 * 112 * 64 * 2

    assert est_still < 2.1 * (1024 ** 3), f"still estimate too high: {est_still / (1024 ** 3):.2f} GiB"
    assert est_multi == stock_2200

    monkeypatch.setenv("COMFY_DISABLE_WAN_VAE_STILL_ESTIMATE", "1")
    assert vae.memory_used_decode((1, 16, 1, 168, 112), torch.bfloat16) == stock_2200


def test_krea2_te_visual_tower_optional(monkeypatch):
    cfg_no_vis = qwen3vl_te._make_qwen3vl_model("qwen3vl_4b", qwen3vl_te.Qwen3VL, visual=False)
    m_no_vis = cfg_no_vis({"num_hidden_layers": 1}, dtype=torch.bfloat16, device=torch.device("meta"), operations=comfy.ops.disable_weight_init)
    assert m_no_vis.visual is None
    try:
        m_no_vis.preprocess_embed({"type": "image", "data": None}, torch.device("cpu"))
        raise AssertionError("Expected RuntimeError when visual tower is disabled")
    except RuntimeError:
        pass

    cfg_vis = qwen3vl_te._make_qwen3vl_model("qwen3vl_4b", qwen3vl_te.Qwen3VL, visual=True)
    m_vis = cfg_vis({"num_hidden_layers": 1}, dtype=torch.bfloat16, device=torch.device("meta"), operations=comfy.ops.disable_weight_init)
    assert m_vis.visual is not None

    def _fake_init(self, *a, **kw):
        nn.Module.__init__(self)
        self.num_layers = 36
    monkeypatch.setattr(qwen3vl_te.Qwen3VL, "__init__", _fake_init)
    clip_default = krea2_te.Krea2Qwen3VLClipModel(device="cpu", dtype=torch.bfloat16)
    assert clip_default.transformer.has_visual is False
    clip_keep = krea2_te.Krea2Qwen3VLClipModel(device="cpu", dtype=torch.bfloat16, visual=True)
    assert clip_keep.transformer.has_visual is True
