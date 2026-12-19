"""CPU-only checks for the ROCm INT8 LoRA key path, kitchen conv fast path, host trim and flux2 VAE guard."""
import dataclasses
import importlib.util
import json
import logging
import pathlib
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.lora  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.supported_models  # noqa: E402
from comfy.quant_ops import QuantizedTensor, TensorWiseINT8Layout  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Tiled INT8 helpers


def _tile(qdata):
    """The HIP big-tile B order written by TensorWiseINT8Layout.optimize_for_gemm."""
    n, k = qdata.shape
    rows = qdata.view(n // 256, 256, k // 64, 64)
    return rows.transpose(1, 2).contiguous().view(n, k)


def _tiled_int8_linear(ops, linear):
    """A MixedPrecisionOps.Linear loaded from linear's weights, then tiled like a resident HIP weight."""
    out_features, in_features = linear.weight.shape
    has_bias = linear.bias is not None
    module = ops.Linear(in_features, out_features, bias=has_bias)
    # The tiny model is built with disable_weight_init (uninitialized memory, possibly NaN): use real values.
    qt = QuantizedTensor.from_float(torch.randn(out_features, in_features), "TensorWiseINT8Layout", per_channel=True)
    sd = {
        "weight": qt._qdata.clone(),
        "weight_scale": qt._params.scale.clone(),
        "comfy_quant": torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8),
    }
    if has_bias:
        sd["bias"] = torch.randn(out_features)
    module.load_state_dict(sd, strict=False)
    plain = module.weight
    tiled = QuantizedTensor(_tile(plain._qdata), plain._layout_cls, dataclasses.replace(plain._params, tiled=True))
    module.weight = torch.nn.Parameter(tiled, requires_grad=False)
    return module, plain


def _tileable(module):
    return (isinstance(module, torch.nn.Linear) and module.weight is not None
            and module.weight.shape[0] % 256 == 0 and module.weight.shape[1] % 128 == 0)


def _tiny_moss_with_tiled_int8():
    config = comfy.supported_models.MOSSImage({"image_model": "moss_image", "dim": 256, "ffn_dim": 512, "num_heads": 2,
                                               "num_layers": 2, "text_dim": 32, "latent_channels": 16, "fused_qkv": True})
    config.set_inference_dtype(torch.float32, None)
    model = config.get_model({})
    torch.manual_seed(0)
    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
    plains = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if _tileable(child):
                tiled, plain = _tiled_int8_linear(ops, child)
                setattr(module, child_name, tiled)
                plains[f"{name}.{child_name}" if name else child_name] = plain
    assert len(plains) >= 4, "the tiny model must contain several tiled INT8 layers"
    return model, plains


@pytest.fixture
def copy_counter(monkeypatch):
    """Counts host copies: Tensor.cpu() calls and untiles of resident INT8 weights."""
    counts = {"cpu": 0, "untile": 0}
    original_cpu = torch.Tensor.cpu
    original_untile = comfy.ops._untile_int8_weight

    def counting_cpu(self, *args, **kwargs):
        counts["cpu"] += 1
        return original_cpu(self, *args, **kwargs)

    def counting_untile(weight):
        counts["untile"] += 1
        return original_untile(weight)

    monkeypatch.setattr(torch.Tensor, "cpu", counting_cpu)
    monkeypatch.setattr(comfy.ops, "_untile_int8_weight", counting_untile)
    return counts


def _legacy_state_dict_mode(monkeypatch):
    """Pre-change behaviour: every key lookup went through a full state_dict()."""
    monkeypatch.setattr(comfy.ops, "state_dict_keys_only", __import__("contextlib").nullcontext)
    monkeypatch.setattr(comfy.ops, "state_dict_keys", lambda module: list(module.state_dict().keys()))


# ---------------------------------------------------------------------------
# (a) keys-only lookups: identical keys, no host copy


def test_state_dict_keys_match_full_state_dict_without_copies(copy_counter):
    model, plains = _tiny_moss_with_tiled_int8()
    full = model.state_dict()
    full_keys = list(full.keys())
    assert copy_counter["untile"] == len(plains)

    for counter in copy_counter:
        copy_counter[counter] = 0
    keys = comfy.ops.state_dict_keys(model)
    assert keys == full_keys  # same keys, same order
    assert copy_counter == {"cpu": 0, "untile": 0}

    with comfy.ops.state_dict_keys_only():
        light = model.state_dict()
    assert copy_counter == {"cpu": 0, "untile": 0}
    assert list(light.keys()) == full_keys
    # shapes (read by model_lora_keys_unet for q/k/v and gate_up splits) and nbytes (module_size) agree
    for k in full_keys:
        assert light[k].shape == full[k].shape, k
        assert light[k].nbytes == full[k].nbytes, k
    for prefix in plains:
        for suffix in ("weight", "weight_scale", "comfy_quant"):
            assert f"{prefix}.{suffix}" in keys
    assert not comfy.ops.state_dict_keys_only_active()


def test_lora_key_map_and_patches_unchanged_without_copies(monkeypatch, copy_counter):
    model, plains = _tiny_moss_with_tiled_int8()
    key_map = comfy.lora.model_lora_keys_unet(model, {})
    clip_like_keys = comfy.lora.model_lora_keys_clip(model.diffusion_model, {})
    assert copy_counter == {"cpu": 0, "untile": 0}

    # A LoRA touching every quantized layer, in two naming schemes plus split q/k/v.
    lora = {}
    for name, plain in plains.items():
        n, k = plain._params.orig_shape
        base = name[len("diffusion_model."):]
        if base.endswith(".qkv"):
            for proj in ("q", "k", "v"):
                lora[f"transformer.{base[:-len('.qkv')]}.{proj}.lora_A.weight"] = torch.zeros(4, k)
                lora[f"transformer.{base[:-len('.qkv')]}.{proj}.lora_B.weight"] = torch.zeros(n // 3, 4)
        else:
            lora[f"lora_unet_{base.replace('.', '_')}.lora_down.weight"] = torch.zeros(4, k)
            lora[f"lora_unet_{base.replace('.', '_')}.lora_up.weight"] = torch.zeros(n, 4)
    patches = comfy.lora.load_lora(lora, key_map)
    assert len(patches) >= len(plains)

    patcher = comfy.model_patcher.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    applied = sorted(map(str, patcher.add_patches(patches, 1.0)))
    patch_keys = patcher.get_key_patches("diffusion_model.")
    assert copy_counter == {"cpu": 0, "untile": 0}
    assert len(applied) == len(patches)

    # Pre-change behaviour gives exactly the same key map, patches and applied set.
    _legacy_state_dict_mode(monkeypatch)
    legacy_map = comfy.lora.model_lora_keys_unet(model, {})
    assert legacy_map == key_map
    assert comfy.lora.model_lora_keys_clip(model.diffusion_model, {}) == clip_like_keys
    legacy_patches = comfy.lora.load_lora(lora, legacy_map)
    assert list(legacy_patches) == list(patches)
    legacy_patcher = comfy.model_patcher.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    assert sorted(map(str, legacy_patcher.add_patches(legacy_patches, 1.0))) == applied
    assert list(legacy_patcher.get_key_patches("diffusion_model.")) == list(patch_keys)


def test_module_size_counts_tiled_weights_without_copies(copy_counter):
    model, _ = _tiny_moss_with_tiled_int8()
    expected = sum(t.nbytes for t in model.state_dict().values())
    for counter in copy_counter:
        copy_counter[counter] = 0
    assert comfy.model_management.module_size(model) == expected
    assert copy_counter == {"cpu": 0, "untile": 0}


# ---------------------------------------------------------------------------
# (b) saving still untiles, through comfy_kitchen's own rule


def test_full_state_dict_untiles_to_original_row_major():
    model, plains = _tiny_moss_with_tiled_int8()
    sd = model.state_dict()
    for name, plain in plains.items():
        assert torch.equal(sd[f"{name}.weight"], plain._qdata), name
        assert torch.equal(sd[f"{name}.weight_scale"], plain._params.scale), name
        assert json.loads(sd[f"{name}.comfy_quant"].numpy().tobytes())["format"] == "int8_tensorwise"


def test_saved_tiled_state_dict_reloads_identically():
    model, plains = _tiny_moss_with_tiled_int8()
    sd = model.state_dict()
    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
    for name, plain in plains.items():
        n, k = plain._params.orig_shape
        layer = ops.Linear(k, n, bias=f"{name}.bias" in sd)
        layer_sd = {s: sd[f"{name}.{s}"] for s in ("weight", "weight_scale", "comfy_quant", "bias") if f"{name}.{s}" in sd}
        layer.load_state_dict(layer_sd, strict=False)
        x = torch.randn(3, k, dtype=torch.bfloat16)
        assert torch.equal(layer.weight.dequantize(), plain.dequantize()), name
        assert torch.equal(layer.weight._qdata, plain._qdata)
        assert layer(x).shape == (3, n)


class FakeCudaInt8(torch.Tensor):
    """CPU tensor posing as CUDA-resident; counts host copies."""
    cpu_calls = 0

    @property
    def is_cuda(self):
        return True

    def cpu(self, *args, **kwargs):
        FakeCudaInt8.cpu_calls += 1
        return self.as_subclass(torch.Tensor).clone()


@pytest.mark.parametrize("n,k", [(256, 64), (512, 128), (768, 256)])
def test_untile_matches_comfy_kitchen_roundtrip(n, k):
    qdata = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    scale = torch.rand(n, 1)
    params = TensorWiseINT8Layout.Params(scale=scale, orig_dtype=torch.bfloat16, orig_shape=(n, k), tiled=True)
    tiled = QuantizedTensor(_tile(qdata), "TensorWiseINT8Layout", params)

    official_q, official_s = TensorWiseINT8Layout.get_plain_tensors(tiled)
    host_q, host_s = comfy.ops._untile_int8_weight(tiled)
    assert torch.equal(official_q, qdata) and torch.equal(host_q, qdata)
    assert torch.equal(host_s, scale) and torch.equal(official_s, scale)

    # CUDA-resident branch: one host copy of the tiled bytes, then the same official untile.
    FakeCudaInt8.cpu_calls = 0
    resident = SimpleNamespace(_qdata=_tile(qdata).as_subclass(FakeCudaInt8), _params=params, _layout_cls="TensorWiseINT8Layout")
    cuda_q, cuda_s = comfy.ops._untile_int8_weight(resident)
    assert FakeCudaInt8.cpu_calls == 1
    assert type(cuda_q) is torch.Tensor and torch.equal(cuda_q, qdata)
    assert torch.equal(cuda_s, scale)


# ---------------------------------------------------------------------------
# (d) kitchen conv fast path


class KitchenStub:
    def __init__(self):
        self.outputs = []
        constraints = SimpleNamespace(params={"x": SimpleNamespace(dtypes={torch.bfloat16})})
        self.registry = SimpleNamespace(get_constraints=lambda backend, name: constraints)

    def group_norm_silu_pad3d(self, x, weight, bias, groups, eps, pad, silu, zero_pad):
        left, right, top, bottom, front = pad
        return torch.nn.functional.pad(x.as_subclass(torch.Tensor), (left, right, top, bottom, front, 0))

    def fp16_conv3d(self, x, weight, bias, residual, stride):
        assert weight.shape[0] % 8 == 0
        out = torch.nn.functional.conv3d(x, weight, bias, stride=stride)
        self.outputs.append(out)
        return out


class HipInput(torch.Tensor):
    is_cuda = True


@pytest.fixture
def kitchen(monkeypatch):
    stub = KitchenStub()
    monkeypatch.setattr(comfy.ops.quant_ops, "ck", stub, raising=False)
    monkeypatch.setattr(torch.version, "hip", "10.4")
    monkeypatch.setattr(torch.backends.cudnn, "enabled", False)
    monkeypatch.setattr(comfy.ops, "KITCHEN_CONV_MIN_COLUMN_BUFFER", 4096)
    return stub


@pytest.mark.parametrize("out_channels,dims", [(16, 2), (8, 3), (12, 2), (3, 3)])
@torch.inference_mode()
def test_kitchen_conv_fast_path(kitchen, out_channels, dims):
    ops = comfy.ops.disable_weight_init
    if dims == 2:
        conv, shape, ref = ops.Conv2d(8, out_channels, 3, padding=1), (2, 8, 20, 24), torch.nn.functional.conv2d
    else:
        conv, shape, ref = ops.Conv3d(8, out_channels, 3, padding=1), (1, 8, 4, 12, 14), torch.nn.functional.conv3d
    torch.nn.init.normal_(conv.weight)
    torch.nn.init.normal_(conv.bias)
    x = torch.randn(shape, dtype=torch.bfloat16)
    weight, bias = conv.weight.to(x.dtype), conv.bias.to(x.dtype)

    out = comfy.ops.kitchen_conv(conv, x.as_subclass(HipInput), weight, bias)
    assert out is not None
    expected = ref(x, weight, bias, padding=1)
    assert out.shape == expected.shape and out.is_contiguous()
    torch.testing.assert_close(out.as_subclass(torch.Tensor), expected, atol=0, rtol=0)
    kernel_out = kitchen.outputs[-1]
    if out_channels % 8 == 0:
        # aligned and already in the caller's layout: no slice, no copy
        assert out.data_ptr() == kernel_out.data_ptr()
    elif shape[0] > 1:
        # padded channels sliced off a batched NC... output: one compacting copy is required
        assert out.data_ptr() != kernel_out.data_ptr()
    else:
        # batch 1: the leading-channel slice is itself contiguous, so it is returned as a view
        assert out.data_ptr() == kernel_out.data_ptr()


# ---------------------------------------------------------------------------
# host trim after gc


def test_trim_runs_after_gc_only_when_requested(monkeypatch):
    calls = []
    monkeypatch.setattr(comfy.model_management, "_trim_host_memory", lambda: calls.append(1))
    monkeypatch.setattr(comfy.model_management, "_HOST_TRIM_PENDING", False)
    assert comfy.model_management.trim_host_memory_after_gc() is False and calls == []
    comfy.model_management.request_host_memory_trim()
    assert comfy.model_management.trim_host_memory_after_gc() is True and calls == [1]
    assert comfy.model_management.trim_host_memory_after_gc() is False and calls == [1]
    assert comfy.model_management.trim_host_memory_after_gc(force=True) is True and calls == [1, 1]


def test_main_loop_trims_right_after_gc_collect():
    source = (REPO / "main.py").read_text()
    block = source[source.index("gc.collect()\n                        comfy.model_management.soft_empty_cache()"):]
    block = block[:block.index("last_gc_collect = current_time")]
    assert "trim_host_memory_after_gc(force=trim_after_gc)" in block
    free_block = source[source.index('if flags.get("unload_models", free_memory):'):source.index("if need_gc:")]
    assert free_block.count("trim_after_gc = True") == 2


# ---------------------------------------------------------------------------
# (c) flux2 VAE ratio guard


@pytest.fixture
def ratio_node(monkeypatch):
    before = comfy.sd.VAE.__init__
    path = REPO / "custom_nodes" / "moss_flux2_vae_ratio" / "__init__.py"
    if not path.exists():
        pytest.skip("moss_flux2_vae_ratio custom node not installed")
    spec = importlib.util.spec_from_file_location("moss_flux2_vae_ratio_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    comfy.sd.VAE.__init__ = before
    served = {"value": True}
    monkeypatch.setattr(module._mm, "is_amd", lambda: True)
    monkeypatch.setattr(module._dm, "fused_norm_served", lambda device, dtype: served["value"])
    monkeypatch.setenv("COMFY_FLUX2_VAE_RATIO", "1.0")
    monkeypatch.delenv("COMFY_FLUX2_VAE_RATIO_ENCODE", raising=False)
    module.served = served
    return module


def _fake_flux2_vae(served, ratio=2.73):
    """Same estimates comfy/sd.py builds for a flux2 (bn.running_mean) AutoencoderKL."""
    dsize = comfy.model_management.dtype_size
    base_decode = lambda shape, dtype: (2178 * shape[2] * shape[3] * 64) * dsize(dtype) * ratio  # noqa: E731
    encode = lambda shape, dtype: (1767 * shape[2] * shape[3]) * dsize(dtype) * ratio  # noqa: E731
    decode = lambda shape, dtype: base_decode(shape, dtype) * (1.0 if served["value"] else 4.0)  # noqa: E731
    return SimpleNamespace(first_stage_model=object(), device=torch.device("cpu"), latent_channels=128,
                           memory_used_decode=decode, memory_used_encode=encode)


def test_ratio_patches_decode_only_by_default(ratio_node):
    vae = _fake_flux2_vae(ratio_node.served)
    orig_decode, orig_encode = vae.memory_used_decode, vae.memory_used_encode
    assert ratio_node.apply_ratio(vae, True) == ("decode",)
    shape = (1, 128, 64, 64)
    assert vae.memory_used_decode(shape, torch.float16) == pytest.approx(orig_decode(shape, torch.float16) / 2.73)
    assert vae.memory_used_encode is orig_encode
    ratio_node.served["value"] = False
    assert vae.memory_used_decode(shape, torch.float16) == orig_decode(shape, torch.float16)


def test_ratio_measured_when_fused_norm_not_served_at_init(ratio_node):
    ratio_node.served["value"] = False
    vae = _fake_flux2_vae(ratio_node.served)
    assert ratio_node.apply_ratio(vae, True) == ("decode",)


def test_ratio_encode_requires_opt_in(ratio_node, monkeypatch):
    monkeypatch.setenv("COMFY_FLUX2_VAE_RATIO_ENCODE", "1")
    vae = _fake_flux2_vae(ratio_node.served)
    orig_encode = vae.memory_used_encode
    assert ratio_node.apply_ratio(vae, True) == ("decode", "encode")
    shape = (1, 3, 512, 512)
    assert vae.memory_used_encode(shape, torch.float16) == pytest.approx(orig_encode(shape, torch.float16) / 2.73)


@pytest.mark.parametrize("upstream_ratio", [1.0, 2.0, 2.5, 3.0])
def test_ratio_guard_keeps_original_when_upstream_constant_changed(ratio_node, monkeypatch, caplog, upstream_ratio):
    monkeypatch.setenv("COMFY_FLUX2_VAE_RATIO_ENCODE", "1")
    vae = _fake_flux2_vae(ratio_node.served, ratio=upstream_ratio)
    orig_decode, orig_encode = vae.memory_used_decode, vae.memory_used_encode
    with caplog.at_level(logging.WARNING):
        assert ratio_node.apply_ratio(vae, True) == ()
    assert vae.memory_used_decode is orig_decode and vae.memory_used_encode is orig_encode
    assert "upstream changed" in caplog.text


def test_ratio_guard_accepts_band_edges(ratio_node):
    for upstream_ratio in (2.61, 2.84):
        assert ratio_node.apply_ratio(_fake_flux2_vae(ratio_node.served, ratio=upstream_ratio), True) == ("decode",)


def test_ratio_guard_keeps_original_when_formula_changed(ratio_node, caplog):
    vae = _fake_flux2_vae(ratio_node.served)
    vae.memory_used_decode = lambda shape, dtype, extra: 0  # upstream signature changed
    original = vae.memory_used_decode
    with caplog.at_level(logging.WARNING):
        assert ratio_node.apply_ratio(vae, True) == ()
    assert vae.memory_used_decode is original


def test_ratio_untouched_when_disabled(ratio_node, monkeypatch):
    vae = _fake_flux2_vae(ratio_node.served)
    assert ratio_node.apply_ratio(vae, False) == ()  # not flux2
    monkeypatch.setenv("COMFY_FLUX2_VAE_RATIO", "2.73")
    assert ratio_node.apply_ratio(vae, True) == ()
    monkeypatch.setenv("COMFY_FLUX2_VAE_RATIO", "")
    assert ratio_node.apply_ratio(vae, True) == ()
    monkeypatch.setenv("COMFY_FLUX2_VAE_RATIO", "1.0")
    monkeypatch.setattr(ratio_node._mm, "is_amd", lambda: False)
    assert ratio_node.apply_ratio(vae, True) == ()
