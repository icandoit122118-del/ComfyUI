import re
from typing_extensions import override

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io
from comfy_api.latest._io import _DynamicGroup

_BLOCK_INDEX_RE = re.compile(
    r"(?:^|\.)(?:blocks|layers|transformer_blocks|single_blocks|double_blocks)\.(\d+)\."
)
_TEXT_FUSION_PARTS = (".txtfusion.", ".txtmlp.", ".text_embedder.")
_NON_BODY_PARTS = (
    ".x_embedder.",
    ".video_embedder.",
    ".final_layer.",
    ".final_linear_video.",
    ".time_embedding.",
    ".shared_block_modulation.",
    ".video_head_modulation.",
    ".first.",
    ".tmlp.",
    ".tproj.",
    ".last.linear.",
)
BODY_SLIDER_PRESETS = (
    "auto_body_face_lock",
    "krea2_mid_body_14_21",
    "moss_body_14_35",
    "krea2_face_only_0_13",
    "krea2_outer_no_body",
    "moss_style_outer_no_body",
    "drop_text_fusion_only",
    "custom_range",
)


def _patch_key_name(key) -> str:
    return key if isinstance(key, str) else key[0]


def filter_lora_loaded_keys(
    loaded: dict,
    preset: str = "auto_body_face_lock",
    start_block: int = 14,
    end_block: int = 21,
    drop_text_fusion: bool = True,
) -> dict:
    """Filter mapped LoRA keys so body sliders do not touch text fusion or face/structure blocks."""
    skip_range = None
    if preset == "auto_body_face_lock":
        max_layer_idx = -1
        has_layers = False
        for k in loaded:
            kn = _patch_key_name(k)
            if ".layers." in kn:
                has_layers = True
            m = _BLOCK_INDEX_RE.search(kn)
            if m:
                max_layer_idx = max(max_layer_idx, int(m.group(1)))
        if has_layers and max_layer_idx >= 30:
            lo, hi = 14, 35
        else:
            lo, hi = 14, 25
        drop_tf, drop_non_body, filter_blocks = True, True, True
    elif preset == "krea2_mid_body_14_21":
        lo, hi, drop_tf, drop_non_body, filter_blocks = 14, 21, True, True, True
    elif preset == "moss_body_14_35":
        lo, hi, drop_tf, drop_non_body, filter_blocks = 14, 35, True, True, True
    elif preset == "krea2_face_only_0_13":
        lo, hi, drop_tf, drop_non_body, filter_blocks = 0, 13, False, True, True
    elif preset == "krea2_outer_no_body":
        lo, hi, drop_tf, drop_non_body, filter_blocks = 0, 10**6, True, True, True
        skip_range = (14, 21)
    elif preset == "moss_style_outer_no_body":
        lo, hi, drop_tf, drop_non_body, filter_blocks = 0, 10**6, True, True, True
        skip_range = (14, 35)
    elif preset == "drop_text_fusion_only":
        lo, hi, drop_tf, drop_non_body, filter_blocks = 0, 10**6, True, False, False
    elif preset == "custom_range":
        lo, hi = min(start_block, end_block), max(start_block, end_block)
        drop_tf, drop_non_body, filter_blocks = bool(drop_text_fusion), False, True
    else:
        raise ValueError(f"Unknown body slider preset: {preset}")

    filtered = {}
    for k, v in loaded.items():
        kn = _patch_key_name(k)
        if drop_tf and any(p in kn for p in _TEXT_FUSION_PARTS):
            continue
        if drop_non_body and any(p in kn for p in _NON_BODY_PARTS):
            continue
        if filter_blocks:
            m = _BLOCK_INDEX_RE.search(kn)
            if m is None:
                if not drop_tf and any(p in kn for p in _TEXT_FUSION_PARTS):
                    pass
                else:
                    continue
            else:
                idx = int(m.group(1))
                if idx < lo or idx > hi:
                    continue
                if skip_range is not None and skip_range[0] <= idx <= skip_range[1]:
                    continue
        filtered[k] = v
    return filtered


def _load_lora_file(lora_name: str):
    lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
    return comfy.utils.load_torch_file(lora_path, safe_load=True, return_metadata=True)


def _lora_template() -> list[io.Input]:
    return [
        io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras"),
                       tooltip="The name of the LoRA file to apply."),
        io.Float.Input("strength", default=1.0, min=-100.0, max=100.0, step=0.01,
                       tooltip="How strongly to apply this LoRA. 0 = off, negative inverts the effect."),
        io.Boolean.Input("enabled", default=True,
                         tooltip="Turn off to skip this LoRA without changing its file or strength."),
    ]


class LoadLoraModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LoadLoraModel",
            display_name="Load LoRA (Model)",
            search_aliases=["lora", "load lora", "apply lora", "lora model", "lora stack"],
            category="model/loaders",
            description="Apply a stack of LoRAs to a diffusion model. Add one row per LoRA; "
                        "each row picks a LoRA file and its strength.",
            inputs=[
                io.Model.Input("model", tooltip="The diffusion model the LoRAs will be applied to."),
                _DynamicGroup.Input(
                    "loras",
                    template=_lora_template(),
                    min=1,
                    max=20,
                    tooltip="Each row applies one LoRA to the model.",
                    group_name="LoRA",
                ),
                io.Boolean.Input(
                    "bypass",
                    default=False,
                    optional=True,
                    tooltip="Run LoRAs in fused bypass mode without modifying or requantizing base weights (best for INT4/INT8 models and multi-slider stacks).",
                ),
            ],
            outputs=[io.Model.Output(tooltip="The modified diffusion model.")],
        )

    @classmethod
    def execute(cls, model, loras: list[dict], bypass: bool = False) -> io.NodeOutput:
        for row in loras:
            lora_name = row.get("lora_name")
            strength = row["strength"]
            if not lora_name or not row["enabled"] or strength == 0:
                continue
            lora, metadata = _load_lora_file(lora_name)
            if bypass:
                model, _ = comfy.sd.load_bypass_lora_for_models(model, None, lora, strength, 0)
            else:
                model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0, lora_metadata=metadata)
        return io.NodeOutput(model)


class LoadLoraTextEncoder(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LoadLoraTextEncoder",
            display_name="Load LoRA (Text Encoder)",
            search_aliases=["lora", "load lora", "apply lora", "clip lora", "lora stack"],
            category="model/loaders",
            description="Apply a stack of LoRAs to a CLIP text encoder. Add one row per LoRA; "
                        "each row picks a LoRA file and its strength.",
            inputs=[
                io.Clip.Input("clip", tooltip="The CLIP text encoder the LoRAs will be applied to."),
                _DynamicGroup.Input(
                    "loras",
                    template=_lora_template(),
                    min=1,
                    max=20,
                    tooltip="Each row applies one LoRA to the text encoder.",
                    group_name="LoRA",
                ),
            ],
            outputs=[io.Clip.Output(tooltip="The modified CLIP text encoder.")],
        )

    @classmethod
    def execute(cls, clip, loras: list[dict]) -> io.NodeOutput:
        for row in loras:
            lora_name = row.get("lora_name")
            strength = row["strength"]
            if not lora_name or not row["enabled"] or strength == 0:
                continue
            lora, metadata = _load_lora_file(lora_name)
            _, clip = comfy.sd.load_lora_for_models(None, clip, lora, 0, strength, lora_metadata=metadata)
        return io.NodeOutput(clip)


class LoadLoraBodySlider(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LoadLoraBodySlider",
            display_name="Load LoRA (Body Slider / Face Lock)",
            search_aliases=["body slider", "face lock", "lora block weight", "krea2 slider", "moss slider"],
            category="model/loaders",
            description="Apply body-slider LoRAs while masking txtfusion and early/late face-structure blocks "
                        "so high-strength breast/waist/hip/thigh sliders keep the draft face intact.",
            inputs=[
                io.Model.Input("model", tooltip="The diffusion model (Krea 2 / MOSS Image / DiT)."),
                _DynamicGroup.Input(
                    "loras",
                    template=_lora_template(),
                    min=1,
                    max=20,
                    tooltip="Each row applies one body-slider LoRA with the block filter below.",
                    group_name="LoRA",
                ),
                io.Combo.Input(
                    "preset",
                    options=list(BODY_SLIDER_PRESETS),
                    default="auto_body_face_lock",
                    tooltip="auto_body_face_lock: strips txtfusion/embed/final and keeps blocks 14..25 (Krea 2) or layers 14..35 (MOSS).",
                ),
                io.Int.Input("start_block", default=14, min=0, max=128, optional=True, tooltip="Used only when preset=custom_range."),
                io.Int.Input("end_block", default=21, min=0, max=128, optional=True, tooltip="Used only when preset=custom_range."),
                io.Boolean.Input("drop_text_fusion", default=True, optional=True, tooltip="Used only when preset=custom_range."),
                io.Boolean.Input(
                    "bypass",
                    default=True,
                    optional=True,
                    tooltip="Apply sliders in fused bypass mode (zero weight requantization; instant sweeps on INT4/INT8 models).",
                ),
            ],
            outputs=[io.Model.Output(tooltip="The modified diffusion model with face-locked body sliders.")],
        )

    @classmethod
    def execute(
        cls,
        model,
        loras: list[dict],
        preset: str = "auto_body_face_lock",
        start_block: int = 14,
        end_block: int = 21,
        drop_text_fusion: bool = True,
        bypass: bool = True,
    ) -> io.NodeOutput:
        import comfy.lora
        import comfy.lora_convert

        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        for row in loras:
            lora_name = row.get("lora_name")
            strength = row["strength"]
            if not lora_name or not row["enabled"] or strength == 0:
                continue
            lora, metadata = _load_lora_file(lora_name)
            converted = comfy.lora_convert.convert_lora(lora)
            loaded = comfy.lora.load_lora(converted, key_map)
            filtered = filter_lora_loaded_keys(
                loaded,
                preset=preset,
                start_block=start_block,
                end_block=end_block,
                drop_text_fusion=drop_text_fusion,
            )
            if not filtered:
                continue
            if bypass:
                new_model = model.clone()
                bypass_patches = {}
                regular_patches = {}
                for k, v in filtered.items():
                    if isinstance(v, comfy.weight_adapter.WeightAdapterBase):
                        bypass_patches[k] = v
                    else:
                        regular_patches[k] = v
                k_set = set()
                if regular_patches:
                    k_set.update(new_model.add_patches(regular_patches, strength))
                manager = comfy.weight_adapter.BypassInjectionManager()
                model_sd_keys = set(comfy.ops.state_dict_keys(new_model.model))
                comfy.sd._add_bypass_adapters(manager, bypass_patches, model_sd_keys, strength, k_set)
                injections = manager.create_injections(new_model.model)
                if manager.get_hook_count() > 0:
                    new_model.set_injections(comfy.sd._bypass_injection_name(new_model), injections)
                model = new_model
            else:
                new_model = model.clone()
                new_model.add_patches(filtered, strength)
                if metadata:
                    new_model.set_attachments("lora_metadata", metadata)
                model = new_model
        return io.NodeOutput(model)


class LoraStackExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            LoadLoraModel,
            LoadLoraTextEncoder,
            LoadLoraBodySlider,
        ]


async def comfy_entrypoint() -> LoraStackExtension:
    return LoraStackExtension()
