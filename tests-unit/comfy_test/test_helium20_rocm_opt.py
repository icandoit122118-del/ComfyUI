import sys
import types
import torch

from comfy.cli_args import args as cli_args

cli_args.cpu = True

import comfy.ldm.moss_image.model as moss_mod  # noqa: E402
import comfy.model_patcher as mp_mod  # noqa: E402
import comfy.ops as comfy_ops  # noqa: E402
import comfy.text_encoders.qwen35 as qwen35_mod  # noqa: E402
import comfy.text_encoders.tokenizer as tok_mod  # noqa: E402
from comfy_extras.nodes_easycache import easycache_forward_wrapper, lazycache_predict_noise_wrapper  # noqa: E402
from comfy_extras.nodes_lora_stack import filter_lora_loaded_keys  # noqa: E402


def test_partially_unload_calls_unprepare_resident():
    called = []

    class _FakeCombined:
        _resident_weight = object()

        def unprepare_resident(self, clone_slices=True):
            called.append(clone_slices)
            self._resident_weight = None

    class _Leaf(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
            self.bias = None
            self.comfy_cast_weights = True
            self.comfy_patched_weights = True
            self.weight_function = []
            self.bias_function = []
            self._combined_linear = _FakeCombined()

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = _Leaf()
            self.model_loaded_weight_memory = 1024
            self.model_offload_buffer_memory = 0
            self.lowvram_patch_counter = 0
            self.model_lowvram = False

    model = _Model()
    patcher = mp_mod.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    patcher.partially_unload(torch.device("cpu"), memory_to_free=1024)
    assert called == [True]
    assert model.lin._combined_linear._resident_weight is None


def test_body_slider_filter_krea2_and_moss():
    krea2_loaded = {
        "diffusion_model.txtfusion.layerwise_blocks.0.attn.wq.weight": 1,
        "diffusion_model.txtmlp.proj.weight": 2,
        "diffusion_model.blocks.0.attn.wq.weight": 3,
        "diffusion_model.blocks.13.mlp.gate.weight": 4,
        "diffusion_model.blocks.14.attn.wq.weight": 5,
        "diffusion_model.blocks.18.mlp.up.weight": 6,
        "diffusion_model.blocks.21.attn.wo.weight": 7,
        "diffusion_model.blocks.24.attn.wq.weight": 8,
        "diffusion_model.blocks.27.attn.wo.weight": 9,
        "diffusion_model.final_layer.linear.weight": 10,
    }
    f_auto = filter_lora_loaded_keys(krea2_loaded, preset="auto_body_face_lock")
    assert set(f_auto.values()) == {5, 6, 7, 8}

    f_mid = filter_lora_loaded_keys(krea2_loaded, preset="krea2_mid_body_14_21")
    assert set(f_mid.values()) == {5, 6, 7}

    f_tf = filter_lora_loaded_keys(krea2_loaded, preset="drop_text_fusion_only")
    assert 1 not in f_tf.values() and 2 not in f_tf.values()
    assert 3 in f_tf.values() and 9 in f_tf.values() and 10 in f_tf.values()

    moss_loaded = {
        "diffusion_model.text_embedder.proj.weight": 1,
        "diffusion_model.layers.5.proj.q.weight": 2,
        ("diffusion_model.layers.14.proj.qkv.weight", (0, 0, 3072)): 3,
        ("diffusion_model.layers.35.proj.qkv.weight", (0, 3072, 3072)): 4,
        "diffusion_model.layers.40.proj.ffn_down.weight": 5,
    }
    f_moss = filter_lora_loaded_keys(moss_loaded, preset="auto_body_face_lock")
    assert set(f_moss.values()) == {3, 4}


def test_moss_combined_qkv_and_rope_cache():
    block = moss_mod.Block(dim=64, ffn_dim=128, num_heads=4, fused_qkv=False, operations=comfy_ops.disable_weight_init)
    assert isinstance(block.combined_qkv, comfy_ops.CombinedLinear)
    assert len(block.combined_qkv.linears) == 3

    block_fused = moss_mod.Block(dim=64, ffn_dim=128, num_heads=4, fused_qkv=True, operations=comfy_ops.disable_weight_init)
    assert block_fused.combined_qkv is None

    m = moss_mod.MOSSImage(dim=64, ffn_dim=128, num_heads=4, num_layers=1, text_dim=64, latent_channels=16, operations=comfy_ops.disable_weight_init)
    with torch.no_grad():
        pe1 = m.rope(4, 4, 8, torch.device("cpu"))
        pe2 = m.rope(4, 4, 8, torch.device("cpu"))
        assert pe1 is pe2
        assert len(m._rope_cache) == 1
        pe3 = m.rope(6, 4, 8, torch.device("cpu"))
        assert pe3 is not pe1
        assert len(m._rope_cache) == 2
        pe4 = m.rope(8, 4, 8, torch.device("cpu"))
        assert pe4 is not pe1 and len(m._rope_cache) == 2
        m.clear_text_embedder_cache()
        assert len(m._rope_cache) == 0


def test_qwen35_conditioning_mode_no_visual_no_gemv_embed_last():
    cfg = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "conv_kernel_size": 4,
        "layer_types": ["linear_attention", "full_attention"],
        "lm_head": False,
        "mtp": False,
    }

    class _Qwen35Cond(qwen35_mod.Qwen35):
        model_type = "qwen35_9b"
        has_visual = False

    model = _Qwen35Cond(cfg, dtype=torch.bfloat16, device=torch.device("cpu"), operations=comfy_ops.disable_weight_init)
    assert model.visual is None
    for m in model.model.layers.modules():
        if isinstance(m, comfy_ops.MixedPrecisionOp):
            assert not getattr(m, "comfy_gemv_optimized", False)
    units, last_units = model.get_dynamic_vram__units()
    assert model.model.embed_tokens in last_units
    assert model.model.embed_tokens not in units
    try:
        model.preprocess_embed({"type": "image", "data": None}, torch.device("cpu"))
        raise AssertionError("Expected RuntimeError when vision tower disabled")
    except RuntimeError as exc:
        assert "COMFY_MOSS_KEEP_VISUAL" in str(exc)


def test_tokenizer_add_special_tokens_kwarg():
    seen = {}

    class _FakeInner:
        encode_special_tokens = False

        def encode(self, text, add_special_tokens=True):
            seen["text"] = text
            seen["add_special_tokens"] = add_special_tokens
            return types.SimpleNamespace(ids=[1, 2, 3])

    wrap = tok_mod.FastTokenizer(_FakeInner())
    out = wrap("hello", add_special_tokens=False)
    assert out == {"input_ids": [1, 2, 3]}
    assert seen == {"text": "hello", "add_special_tokens": False}


def test_easycache_and_lazycache_zero_input_change_no_nan():
    x = torch.ones((1, 2, 8, 8), dtype=torch.float32)

    class _Holder:
        output_channels = 2
        verbose = False
        initial_step = False
        relative_transformation_rate = 1.0
        output_prev_norm = torch.tensor(1.0)
        x_prev_subsampled = x
        output_prev_subsampled = x
        skip_current_step = False
        cumulative_change_rate = 0.0
        reuse_threshold = 0.0
        approx_output_change_rates = []

        def is_past_end_timestep(self, t):
            return False

        def should_do_easycache(self, t):
            return True

        def check_metadata(self, t):
            pass

        def can_apply_cache_diff(self, uuids):
            return False

        def has_first_cond_uuid(self, uuids):
            return True

        def has_x_prev_subsampled(self):
            return True

        def has_output_prev_norm(self):
            return True

        def has_relative_transformation_rate(self):
            return True

        def subsample(self, t, uuids=None, clone=True):
            return t.clone() if clone else t

        def update_cache_diff(self, out, prev, uuids=None, is_audio=False):
            pass

        def apply_cache_diff(self, t, uuids=None):
            return t

    h1 = _Holder()
    easycache_forward_wrapper(
        lambda *a, **kw: x,
        x,
        {"easycache": h1, "sigmas": torch.tensor([0.5]), "uuids": [0]},
    )
    assert h1.relative_transformation_rate == 1.0

    h2 = _Holder()
    lazycache_predict_noise_wrapper(
        lambda *a, **kw: x,
        x,
        torch.tensor([0.5]),
        {"transformer_options": {"easycache": h2}},
    )
    assert h2.relative_transformation_rate == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS: {name}")
