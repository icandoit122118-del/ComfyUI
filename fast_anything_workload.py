"""Representative ComfyUI CPU hot-path workload for fast-anything profiling & benchmarking.

Placed at the ComfyUI repository root so fast-anything imports and accelerates real
ComfyUI modules directly (comfy.model_detection, comfy.sd1_clip, comfy.utils,
comfy_execution.graph_utils, comfy_execution.validation, folder_paths, utils.json_util).
"""

from __future__ import annotations

import json
import os
import struct
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_NORM = os.path.normcase(os.path.realpath(REPO_ROOT))
sys.path[:] = [
    REPO_ROOT,
    *[
        p
        for p in sys.path
        if os.path.normcase(os.path.realpath(p)) != REPO_NORM
        and not os.path.normcase(p).endswith(
            os.path.normcase(os.path.join("ComfyUI_windows_portable", "ComfyUI"))
        )
    ],
]

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("OCL_SET_SVM_SIZE", "4194304")

import comfy.model_detection as model_detection
import comfy.sd1_clip as sd1_clip
import comfy.utils as comfy_utils
import comfy_execution.graph_utils as graph_utils
import comfy_execution.validation as exec_validation
import folder_paths
import utils.json_util as json_util


def load_real_safetensors_keys() -> list[str]:
    """Read real tensor key names from a local safetensors header (zero weight loading)."""
    candidates = [
        r"D:\AI\ComfyUI_windows_portable\ComfyUI\models\checkpoints\waiIllustriousSDXL_v170_fp8_e4m3.safetensors",
        r"D:\AI\ComfyUI_windows_portable\ComfyUI\models\checkpoints\WAI-Nsfw-Illustrious-17.safetensors",
    ]
    for path in candidates:
        if os.path.isfile(path):
            with open(path, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len).decode("utf-8"))
            keys = [k for k in header.keys() if k != "__metadata__"]
            if keys:
                return keys
    keys = []
    for i in range(12):
        for j in range(10):
            keys.append(f"model.diffusion_model.input_blocks.{i}.1.transformer_blocks.{j}.attn1.to_q.weight")
            keys.append(f"model.diffusion_model.output_blocks.{i}.1.transformer_blocks.{j}.attn2.to_k.weight")
    for i in range(38):
        keys.append(f"model.diffusion_model.double_blocks.{i}.img_attn.qkv.weight")
    return keys


def build_realistic_prompts() -> list[str]:
    return [
        (
            "((masterpiece:1.25), (best quality:1.15), (ultra detailed:1.1)), "
            "(dark fantasy anime heroine:1.2), 7.3 head proportion, "
            "(black eyebrows:1.3), \\(high ponytail\\), charcoal steel pauldrons, "
            "((two-handed greatsword:1.15) strapped diagonally on back:1.05), "
            "emerald meadow with yellow dandelions, (moonlit ancient stone ruins:1.1), "
            "(한글 프롬프트 테스트:1.12), cinematic volumetric rim lighting"
        ),
        (
            "(worst quality:1.4), (low quality:1.4), (golden eyes:1.5), "
            "((bad anatomy, extra fingers:1.3)), blurry, watermark, text, "
            "\\(deformed\\), (oversaturated neon foliage:1.2)"
        ),
        (
            "((((nested emphasis)))), (a:0.85), (b:1.35), (colon:in:text:1.1), "
            "(invalid:weight), plain segment, (unicode_한글_日本語_✨:1.05)"
        ),
        "simple prompt without any parentheses at all, clean lighting, sharp focus",
    ]


def build_realistic_workflow(node_count: int = 120) -> tuple[dict, list, dict[str, set[str]]]:
    graph: dict[str, dict] = {}
    edges: dict[str, set[str]] = {}
    for i in range(node_count):
        nid = str(i)
        edges[nid] = set()
        inputs: dict[str, object] = {
            "seed": 100000 + i,
            "steps": 28,
            "cfg": 6.5,
            "sampler_name": "dpmpp_2m_sde",
            "scheduler": "karras",
            "text": f"stage_{i}_prompt",
        }
        if i > 0:
            prev = str(i - 1)
            inputs["latent_image"] = [prev, 0]
            edges[prev].add(nid)
        if i >= 3:
            skip = str(i - 3)
            inputs["conditioning"] = [skip, 1]
            edges[skip].add(nid)
        if i >= 7 and i % 4 == 0:
            branch = str(i - 7)
            inputs["mask"] = [branch, 2]
            edges[branch].add(nid)
        graph[nid] = {"class_type": "KSampler" if i % 3 == 0 else "CLIPTextEncode", "inputs": inputs}
    outputs = [[str(node_count - 1), 0], [str(node_count - 2), 1], "constant_tag"]
    return graph, outputs, edges


def build_model_filenames(count: int = 1500) -> list[str]:
    exts = [".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".png", ".txt", ".json", ".yaml", ".sft"]
    dirs = ["checkpoints", "loras/character", "loras/style", "vae", "controlnet", "upscale", "misc"]
    return [f"{dirs[i % len(dirs)]}/model_asset_{i:04d}{exts[i % len(exts)]}" for i in range(count)]


if __name__ == "__main__":
    real_keys = load_real_safetensors_keys()
    prompts = build_realistic_prompts()
    workflow, outputs, edges = build_realistic_workflow(120)
    filenames = build_model_filenames(1500)
    supported_exts = {".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft"}

    sdxl_config = {
        "use_checkpoint": False,
        "image_size": 32,
        "out_channels": 4,
        "use_spatial_transformer": True,
        "legacy": False,
        "num_classes": "sequential",
        "adm_in_channels": 2816,
        "dtype": "float16",
        "in_channels": 4,
        "model_channels": 320,
        "num_res_blocks": [2, 2, 2],
        "transformer_depth": [0, 0, 2, 2, 10, 10],
        "transformer_depth_output": [0, 0, 0, 2, 2, 2, 10, 10, 10],
        "channel_mult": [1, 2, 4],
        "transformer_depth_middle": 10,
        "use_linear_in_transformer": True,
        "context_dim": 2048,
        "num_head_channels": 64,
    }

    base_settings = {
        "ui": {"theme": "dark", "grid": {"snap": True, "size": 16}, "shortcuts": ["ctrl+enter", "ctrl+s"]},
        "execution": {"cache": {"mode": "lru", "limit": 64}, "preview": {"method": "auto", "max_size": 512}},
        "models": {"paths": ["checkpoints", "loras"], "fp8": True},
    }
    override_settings = {
        "ui": {"grid": {"size": 24, "visible": True}, "shortcuts": ["ctrl+shift+enter"]},
        "execution": {"cache": {"limit": 128}, "preview": {"method": "taesd"}},
        "models": {"paths": ["vae", "text_encoders"]},
    }

    checksum = 0

    # 1. Model architecture block detection (real safetensors keys)
    prefixes = [
        "model.diffusion_model.input_blocks.{}.",
        "model.diffusion_model.output_blocks.{}.",
        "model.diffusion_model.input_blocks.4.1.transformer_blocks.{}.",
        "model.diffusion_model.input_blocks.7.1.transformer_blocks.{}.",
        "model.diffusion_model.middle_block.1.transformer_blocks.{}.",
        "model.diffusion_model.output_blocks.0.1.transformer_blocks.{}.",
        "conditioner.embedders.{}.",
    ]
    for _ in range(30):
        for pref in prefixes:
            checksum += model_detection.count_blocks(real_keys, pref)

    # 2. Prompt parentheses & token weight parsing
    for _ in range(900):
        for p in prompts:
            escaped = sd1_clip.escape_important(p)
            weighted = sd1_clip.token_weights(escaped, 1.0)
            for seg, w in weighted:
                unescaped = sd1_clip.unescape_important(seg)
                checksum += len(unescaped) + int(round(w * 100))

    # 3. Execution graph traversal & loop boundary walking
    stop_set = {"35", "70", "105"}
    for _ in range(900):
        visited = exec_validation._walk_graph(["0", "1", "2"], edges, stop_set, False)
        stops = exec_validation._walk_graph(["0"], edges, stop_set, True)
        checksum += len(visited) + len(stops)

    # 4. Dynamic subgraph prefixing
    for i in range(350):
        prefixed_graph, prefixed_out = graph_utils.add_graph_prefix(workflow, outputs, f"sub.{i}.")
        checksum += len(prefixed_graph) + len(prefixed_out)

    # 5. UNet -> Diffusers key mapping
    for _ in range(250):
        mapping = comfy_utils.unet_to_diffusers(sdxl_config)
        checksum += len(mapping)

    # 6. Model file extension filtering
    for _ in range(180):
        filtered = folder_paths.filter_files_extensions(filenames, supported_exts)
        checksum += len(filtered)

    # 7. Recursive JSON merge + CRC32 seed hashing
    for i in range(1600):
        merged = json_util.merge_json_recursive(base_settings, override_settings)
        checksum += len(merged)
        checksum += comfy_utils.string_to_seed(prompts[i % len(prompts)]) & 0xFFFF

    print(f"workload_ok checksum={checksum}")
