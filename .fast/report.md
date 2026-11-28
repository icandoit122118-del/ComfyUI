# ⚡ ComfyUI-FastRust: 1.4× faster

`D:\AI\ComfyUI_windows_portable\python_embeded\python.exe -s fast_anything_workload.py` went from **17.55s** to **12.96s** (median of 1 runs each, original and Rust interleaved).

![fast-anything report](report.svg)

| function | per call | checked against |
|---|---|---|
| `comfy.sd1_clip.token_weights` | **13×** (5.0µs → 389ns) | 420/420 recorded real calls |
| `comfy.utils.string_to_seed` | **313×** (149.1µs → 476ns) | 270/270 recorded real calls |
| `comfy.utils.unet_to_diffusers` | **3.3×** (1.1ms → 335.5µs) | 50/50 recorded real calls |
| `comfy_execution.graph_utils.add_graph_prefix` | **2.4×** (247.8µs → 104.6µs) | 330/330 recorded real calls |

The original code stays in place: set `FAST_ANYTHING_DISABLE=1` to run it, or `fast-anything disable <id>` to remove the switch.

<sub>Made with [fast-anything](https://github.com/EL4CTEO/fast-anything)</sub>
