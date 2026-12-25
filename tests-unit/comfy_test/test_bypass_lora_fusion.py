import torch

from comfy.cli_args import args as cli_args

cli_args.cpu = True

import comfy.lora  # noqa: E402
import comfy.weight_adapter.bypass as bypass_mod  # noqa: E402
from comfy.weight_adapter.bypass import BypassInjectionManager  # noqa: E402
from comfy.weight_adapter.loha import LoHaAdapter  # noqa: E402
from comfy.weight_adapter.lora import LoRAAdapter  # noqa: E402

DIM = 16
RANK_SEQ = (2, 4, 3, 2)
KEY = "qkv.weight"
SLICES = {name: (0, i * DIM, DIM) for i, name in enumerate("qkv")}


class FusedQKV(torch.nn.Module):
    def __init__(self, in_dim=DIM, out_dim=3 * DIM, dtype=torch.float32):
        super().__init__()
        self.qkv = torch.nn.Linear(in_dim, out_dim, bias=False, dtype=dtype)


class QuantizedLikeLinear(torch.nn.Module):
    """Simulates a quantized layer whose .weight dtype is uint8 (so inject passes dtype=None)."""

    def __init__(self, ref_linear: torch.nn.Linear):
        super().__init__()
        self.in_features = ref_linear.in_features
        self.out_features = ref_linear.out_features
        self.register_buffer("weight", torch.zeros((1,), dtype=torch.uint8))
        self._ref = ref_linear

    def forward(self, x):
        return torch.nn.functional.linear(x, self._ref.weight.to(dtype=x.dtype))


def make_lora(in_dim, out_dim, rank, gen, alpha=None):
    sd = {
        "a.lora_up.weight": torch.randn(out_dim, rank, generator=gen) * 0.2,
        "a.lora_down.weight": torch.randn(rank, in_dim, generator=gen) * 0.2,
    }
    return LoRAAdapter.load(
        "a", sd, alpha=float(rank) if alpha is None else alpha, dora_scale=None
    )


def make_loha(in_dim, out_dim, rank, gen):
    sd = {
        "a.hada_w1_a": torch.randn(out_dim, rank, generator=gen) * 0.2,
        "a.hada_w1_b": torch.randn(rank, in_dim, generator=gen) * 0.2,
        "a.hada_w2_a": torch.randn(out_dim, rank, generator=gen) * 0.2,
        "a.hada_w2_b": torch.randn(rank, in_dim, generator=gen) * 0.2,
    }
    return LoHaAdapter.load("a", sd, alpha=float(rank), dora_scale=None)


def merged_ref(weight, patches, x):
    patch_list = [
        (strength, adapter, 1.0, offset, None) for adapter, strength, offset in patches
    ]
    w_merged = comfy.lora.calculate_weight(patch_list, weight.detach().float().clone(), KEY)
    return torch.nn.functional.linear(x.float(), w_merged).to(dtype=x.dtype)


def inject_patches(model, patches):
    manager = BypassInjectionManager()
    for adapter, strength, offset in patches:
        manager.add_adapter(KEY, adapter, strength=strength, offset=offset)
    (injection,) = manager.create_injections(model)
    injection.inject(None)
    return injection


def test_multi_lora_full_output_matches_merge():
    for dtype, atol, rtol in (
        (torch.float32, 1e-4, 1e-4),
        (torch.bfloat16, 2e-2, 2e-2),
    ):
        for grad_mode in (False, True):
            gen = torch.Generator().manual_seed(10)
            model = FusedQKV(DIM, DIM, dtype=dtype)
            with torch.no_grad():
                model.qkv.weight.copy_(torch.randn(DIM, DIM, generator=gen).to(dtype))
            x = torch.randn(2, 5, DIM, generator=gen, dtype=dtype, requires_grad=grad_mode)
            patches = [
                (make_lora(DIM, DIM, r, gen, alpha=float(r) * 1.5), 0.3 + 0.15 * i, None)
                for i, r in enumerate(RANK_SEQ)
            ]
            expected = merged_ref(model.qkv.weight, patches, x)
            injection = inject_patches(model, patches)
            with torch.set_grad_enabled(grad_mode):
                out = model.qkv(x)
                if grad_mode:
                    out.sum().backward()
                    assert x.grad is not None and torch.isfinite(x.grad).all()
            injection.eject(None)
            torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)


def test_multi_lora_fused_qkv_slices_match_merge():
    for grad_mode in (False, True):
        gen = torch.Generator().manual_seed(20)
        model = FusedQKV(DIM, 3 * DIM, dtype=torch.float32)
        with torch.no_grad():
            model.qkv.weight.copy_(torch.randn(3 * DIM, DIM, generator=gen))
        x = torch.randn(2, 4, DIM, generator=gen, requires_grad=grad_mode)
        patches = []
        for s_idx, s in enumerate("qkv"):
            for i in range(3):
                patches.append(
                    (make_lora(DIM, DIM, 2 + i, gen), 0.25 * (i + 1) + 0.1 * s_idx, SLICES[s])
                )
        expected = merged_ref(model.qkv.weight, patches, x)
        injection = inject_patches(model, patches)
        with torch.set_grad_enabled(grad_mode):
            out = model.qkv(x)
            if grad_mode:
                out.sum().backward()
                assert x.grad is not None and torch.isfinite(x.grad).all()
        hook = model.qkv.forward.__self__
        assert hook._fused_lora_cache is not None
        injection.eject(None)
        assert hook._fused_lora_cache is None
        torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


def test_quantized_like_lazy_cache_reuse_and_eject():
    gen = torch.Generator().manual_seed(30)
    ref = torch.nn.Linear(DIM, DIM, bias=False, dtype=torch.float32)
    with torch.no_grad():
        ref.weight.copy_(torch.randn(DIM, DIM, generator=gen))
    model = torch.nn.Module()
    model.qkv = QuantizedLikeLinear(ref)
    x = torch.randn(2, 6, DIM, generator=gen, dtype=torch.bfloat16)
    patches = [
        (make_lora(DIM, DIM, r, gen), 0.6 - 0.1 * i, None)
        for i, r in enumerate((2, 4, 2))
    ]
    injection = inject_patches(model, patches)
    hook = model.qkv.forward.__self__
    assert isinstance(hook, bypass_mod.BypassForwardHook)
    assert hook._fused_lora_cache is None

    with torch.no_grad():
        out1 = model.qkv(x)
        cache1 = hook._fused_lora_cache
        assert cache1 is not None
        down1, slices1 = cache1[1]
        assert down1.dtype == torch.bfloat16
        assert slices1[0][3].dtype == torch.bfloat16

        out2 = model.qkv(x)
        cache2 = hook._fused_lora_cache
        assert cache2 is cache1
        assert cache2[1][0] is down1
        assert cache2[1][1][0][3] is slices1[0][3]

    expected = merged_ref(ref.weight, patches, x)
    torch.testing.assert_close(out1, expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out2, out1, atol=0.0, rtol=0.0)

    injection.eject(None)
    assert hook._fused_lora_cache is None


def test_dynamic_multiplier_invalidation_and_zero_skip():
    gen = torch.Generator().manual_seed(40)
    model = FusedQKV(DIM, DIM, dtype=torch.float32)
    with torch.no_grad():
        model.qkv.weight.copy_(torch.randn(DIM, DIM, generator=gen))
    x = torch.randn(2, 3, DIM, generator=gen)
    base = model.qkv(x)
    a1 = make_lora(DIM, DIM, 2, gen)
    a2 = make_lora(DIM, DIM, 3, gen)
    injection = inject_patches(model, [(a1, 0.5, None), (a2, 0.8, None)])
    hook = model.qkv.forward.__self__

    with torch.no_grad():
        out_a = model.qkv(x)
        expected_a = merged_ref(model.qkv.weight, [(a1, 0.5, None), (a2, 0.8, None)], x)
        torch.testing.assert_close(out_a, expected_a, atol=1e-4, rtol=1e-4)
        old_cache = hook._fused_lora_cache

        a1.multiplier = 0.0
        a2.multiplier = 0.0
        out_zero = model.qkv(x)
        assert hook._fused_lora_cache is not old_cache
        assert hook._fused_lora_cache[1][0] is None
        torch.testing.assert_close(out_zero, base, atol=1e-6, rtol=1e-6)

        a2.multiplier = 1.2
        out_b = model.qkv(x)
        expected_b = merged_ref(model.qkv.weight, [(a2, 1.2, None)], x)
        torch.testing.assert_close(out_b, expected_b, atol=1e-4, rtol=1e-4)

    injection.eject(None)


def test_mixed_lora_and_loha_falls_back_cleanly():
    gen = torch.Generator().manual_seed(50)
    model = FusedQKV(DIM, DIM, dtype=torch.float32)
    with torch.no_grad():
        model.qkv.weight.copy_(torch.randn(DIM, DIM, generator=gen))
    x = torch.randn(2, 4, DIM, generator=gen)
    patches = [
        (make_lora(DIM, DIM, 2, gen), 0.7, None),
        (make_loha(DIM, DIM, 2, gen), 0.5, None),
    ]
    expected = merged_ref(model.qkv.weight, patches, x)
    injection = inject_patches(model, patches)
    hook = model.qkv.forward.__self__
    with torch.no_grad():
        out = model.qkv(x)
    assert hook._fused_lora_cache is None
    injection.eject(None)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


def test_chained_bypass_hooks_coalesce_and_eject():
    gen = torch.Generator().manual_seed(60)
    model = FusedQKV(DIM, 3 * DIM, dtype=torch.float32)
    with torch.no_grad():
        model.qkv.weight.copy_(torch.randn(3 * DIM, DIM, generator=gen))
    x = torch.randn(2, 4, DIM, generator=gen)
    orig_forward = model.qkv.forward

    patches = [
        (make_lora(DIM, DIM, 2 + (i % 3), gen), 0.2 + 0.1 * i, SLICES["qkv"[i % 3]])
        for i in range(5)
    ]
    expected_all = merged_ref(model.qkv.weight, patches, x)
    expected_first = merged_ref(model.qkv.weight, [patches[0]], x)

    injections = []
    for adapter, strength, offset in patches:
        inj = inject_patches(model, [(adapter, strength, offset)])
        injections.append(inj)

    root_hook = model.qkv._comfy_bypass_hook
    assert isinstance(root_hook, bypass_mod.BypassForwardHook)
    assert model.qkv.forward.__self__ is root_hook
    assert len(root_hook.entries) == 5

    with torch.no_grad():
        out_all = model.qkv(x)
    assert root_hook._fused_lora_cache is not None
    torch.testing.assert_close(out_all, expected_all, atol=1e-4, rtol=1e-4)

    # Eject the 4 coalesced hooks in reverse order; root remains intact.
    for inj in reversed(injections[1:]):
        inj.eject(None)
    assert len(root_hook.entries) == 1
    with torch.no_grad():
        out_first = model.qkv(x)
    torch.testing.assert_close(out_first, expected_first, atol=1e-4, rtol=1e-4)

    injections[0].eject(None)
    assert model.qkv._comfy_bypass_hook is None
    assert model.qkv.forward == orig_forward
    assert not model.qkv.comfy_force_forward


def test_combined_linear_cross_member_bypass_fusion():
    import comfy.ops as comfy_ops
    from comfy.quant_ops import QuantizedTensor

    gen = torch.Generator().manual_seed(70)
    members = []
    for _ in range(4):
        lin = comfy_ops.disable_weight_init.Linear(DIM, DIM, bias=False, dtype=torch.float32)
        lin.in_features = DIM
        lin.out_features = DIM
        lin.comfy_force_forward = False
        lin._full_precision_mm = False
        lin.weight_function = []
        lin.bias_function = []
        w_f = torch.randn(DIM, DIM, generator=gen, dtype=torch.float32)
        # Mock lightweight QuantizedTensor-compatible storage on CPU to verify bypass fusion contract.
        class _FakeParams:
            def __init__(self, shape, scale):
                self.orig_shape = shape
                self.scale = scale
                self.orig_dtype = torch.float32
        class _FakeQT:
            def __init__(self, w):
                self._qdata = w
                self._params = _FakeParams(tuple(w.shape), torch.ones(w.shape[0]))
                self.dtype = torch.float32
            def to(self, dtype=None):
                return self
            def dequantize(self):
                return self._qdata
        qt = _FakeQT(w_f)
        lin._ref_w = w_f
        lin._v_weight = qt
        lin.weight = torch.nn.Parameter(w_f, requires_grad=False)
        lin._prefetch = {"resident": True}
        members.append(lin)

    combined = comfy_ops.CombinedLinear(tuple(members))
    w_cat = torch.cat([m._ref_w for m in members], dim=0)
    class _FakeCatQT:
        def __init__(self, w):
            self._qdata = w
            self._params = type("P", (), {"orig_shape": tuple(w.shape), "scale": torch.ones(w.shape[0]), "orig_dtype": torch.float32})()
            self.dtype = torch.float32
        def to(self, dtype=None):
            return self
        def dequantize(self):
            return self._qdata
    combined._v_weight = _FakeCatQT(w_cat)
    combined._full_precision_override = False
    orig_mm = combined._full_precision_mm
    _ = orig_mm

    # Attach 1 bypass LoRA per member (4 total).
    member_patches = [(make_lora(DIM, DIM, 2 + (i % 2), gen), 0.3 + 0.1 * i) for i in range(4)]
    injs = []
    for i, (adapter, strength) in enumerate(member_patches):
        mgr = BypassInjectionManager()
        mgr.add_adapter("w.weight", adapter, strength=strength, offset=None)
        holder = torch.nn.Module()
        holder.w = members[i]
        (inj,) = mgr.create_injections(holder)
        inj.inject(None)
        injs.append(inj)

    for m in members:
        assert comfy_ops._bypass_allows_combined(m) is True

    # Test _full_precision_mm path on CPU (uses combined._v_weight once + fused cross-member LoRA).
    for m in members:
        m._full_precision_mm = True
    x = torch.randn(2, 5, DIM, generator=gen, dtype=torch.float32)
    with torch.no_grad():
        out = combined.forward(x)
    assert combined._bypass_plan_cache is not None
    expected_parts = []
    for i, (adapter, strength) in enumerate(member_patches):
        expected_parts.append(merged_ref(members[i]._ref_w, [(adapter, strength, None)], x))
    expected = torch.cat(expected_parts, dim=-1)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)

    for inj in reversed(injs):
        inj.eject(None)
    assert combined._bypass_plan_cache is None
    _ = QuantizedTensor


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS: {name}")
