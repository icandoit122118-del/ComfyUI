import logging
from comfy import model_management
import torch
import comfy.utils
import folder_paths
from typing_extensions import override
from comfy_api.latest import ComfyExtension, io
import comfy.model_management
import comfy.model_patcher
import comfy.storage

_SPANDREL_INITIALIZED = False

def _get_spandrel():
    global _SPANDREL_INITIALIZED
    from spandrel import ModelLoader, ImageModelDescriptor
    if not _SPANDREL_INITIALIZED:
        _SPANDREL_INITIALIZED = True
        try:
            from spandrel_extra_arches import EXTRA_REGISTRY
            from spandrel import MAIN_REGISTRY
            MAIN_REGISTRY.add(*EXTRA_REGISTRY)
            logging.info("Successfully imported spandrel_extra_arches: support for non commercial upscale models.")
        except:
            pass
    return ModelLoader, ImageModelDescriptor

class UpscaleModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UpscaleModelLoader",
            display_name="Load Upscale Model",
            category="model/loaders",
            inputs=[
                io.Combo.Input("model_name", options=folder_paths.get_filename_list("upscale_models")),
            ],
            outputs=[
                io.UpscaleModel.Output(),
            ],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        ModelLoader, ImageModelDescriptor = _get_spandrel()
        model_path = folder_paths.get_full_path_or_raise("upscale_models", model_name)
        sd = comfy.utils.load_torch_file(model_path, safe_load=True)
        if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
            sd = comfy.utils.state_dict_prefix_replace(sd, {"module.":""})
        out = ModelLoader().load_from_state_dict(sd).eval()

        if not isinstance(out, ImageModelDescriptor):
            raise Exception("Upscale model must be a single-image model.")

        out.patcher = comfy.model_patcher.CoreModelPatcher(out.model, load_device=model_management.get_torch_device(), offload_device=model_management.unet_offload_device(), fast_disk=comfy.storage.state_dict_fast_disk(sd))
        return io.NodeOutput(out)

    load_model = execute  # TODO: remove


def resolve_upscale_dtype(upscale_model, precision: str = "auto") -> torch.dtype:
    """Choose a safe inference dtype for spandrel upscalers (avoids DAT FP16 NaN & DySample BF16 drift)."""
    supports_half = bool(getattr(upscale_model, "supports_half", False))
    supports_bf16 = bool(getattr(upscale_model, "supports_bfloat16", False))
    has_dysample = "DySample" in getattr(upscale_model, "tags", ())
    if precision == "fp32":
        return torch.float32
    if precision == "bf16":
        if supports_bf16:
            return torch.bfloat16
        logging.warning("Upscale model does not advertise bf16 support; falling back to fp32.")
        return torch.float32
    if precision == "fp16":
        if supports_half:
            return torch.float16
        if supports_bf16 and not has_dysample:
            logging.warning("Upscale model does not support fp16 (NaN risk on DAT); falling back to bf16.")
            return torch.bfloat16
        logging.warning("Upscale model does not support fp16; falling back to fp32.")
        return torch.float32
    # auto
    if supports_half:
        return torch.float16
    if supports_bf16 and not has_dysample:
        return torch.bfloat16
    return torch.float32


class ImageUpscaleWithModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageUpscaleWithModel",
            display_name="Upscale Image (using Model)",
            category="image/upscaling",
            search_aliases=["upscale", "upscaler", "upsc", "enlarge image", "super resolution", "hires", "superres", "increase resolution"],
            inputs=[
                io.UpscaleModel.Input("upscale_model"),
                io.Image.Input("image"),
                io.Combo.Input(
                    "precision",
                    options=["auto", "fp16", "bf16", "fp32"],
                    default="auto",
                    optional=True,
                    tooltip="auto: RRDBNet->fp16, DAT->bf16, RealPLKSR+DySample->fp32 (avoids DAT FP16 NaN and DySample BF16 coord drift).",
                ),
            ],
            outputs=[
                io.Image.Output(),
            ],
        )

    @classmethod
    def execute(cls, upscale_model, image, precision="auto") -> io.NodeOutput:
        device = upscale_model.patcher.load_device

        alpha = None
        if image.shape[-1] == 4:
            alpha = image[..., 3:4]
            image = image[..., :3]

        run_dtype = resolve_upscale_dtype(upscale_model, precision)
        dtype_bytes = torch.empty((), dtype=run_dtype).element_size()
        memory_required = (512 * 512 * 3) * dtype_bytes * max(upscale_model.scale, 1.0) * 384.0 #The 384.0 is an estimate of how much some of these models take, TODO: make it more accurate
        memory_required += image.nelement() * dtype_bytes
        model_management.load_models_gpu([upscale_model.patcher], memory_required=memory_required, force_full_load=True)

        in_img = image.movedim(-1,-3).to(device)

        tile = 512
        overlap = 32

        output_device = comfy.model_management.intermediate_device()

        orig_dtype = next(upscale_model.model.parameters(), None)
        orig_dtype = orig_dtype.dtype if orig_dtype is not None else torch.float32
        cast_needed = orig_dtype != run_dtype
        if cast_needed:
            upscale_model.to(run_dtype)
        try:
            oom = True
            while oom:
                try:
                    steps = in_img.shape[0] * comfy.utils.get_tiled_scale_steps(in_img.shape[3], in_img.shape[2], tile_x=tile, tile_y=tile, overlap=overlap)
                    pbar = comfy.utils.ProgressBar(steps)
                    s = comfy.utils.tiled_scale(in_img, lambda a: upscale_model(a.to(run_dtype)), tile_x=tile, tile_y=tile, overlap=overlap, upscale_amount=upscale_model.scale, pbar=pbar, output_device=output_device)
                    oom = False
                except Exception as e:
                    model_management.raise_non_oom(e)
                    tile //= 2
                    if tile < 128:
                        raise e
        finally:
            if cast_needed:
                upscale_model.to(orig_dtype)

        s = torch.clamp(s.movedim(-3,-1), min=0, max=1.0).to(comfy.model_management.intermediate_dtype())

        if alpha is not None:
            alpha = comfy.utils.common_upscale(alpha.movedim(-1, -3).to(s), s.shape[2], s.shape[1], "bilinear", "disabled")
            s = torch.cat((s, alpha.movedim(-3, -1)), dim=-1)

        return io.NodeOutput(s)

    upscale = execute  # TODO: remove


class UpscaleModelExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            UpscaleModelLoader,
            ImageUpscaleWithModel,
        ]


async def comfy_entrypoint() -> UpscaleModelExtension:
    return UpscaleModelExtension()
