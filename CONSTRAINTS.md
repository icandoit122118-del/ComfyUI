# CONSTRAINTS — ComfyUI-FastRust (fast-anything Rust Acceleration)

## Numeric Acceptance Gates
1. Every enabled Rust port MUST pass `fast-anything verify <id>` with `failed == 0` (100% match across recorded calls, held-out calls, derived slices, and edge cases).
2. Every enabled Rust port MUST be faster than original Python (`micro.speedup > 1.0`).
3. Original Python functions MUST NOT be deleted or rewritten inline; only reversible `fast-anything` marked shim blocks are appended (`FAST_ANYTHING_DISABLE=1` / `fast-anything disable <id>` restores 100% original Python).
4. Zero quality downgrade: model precision, resolution, sampling steps, and GPU ROCm backend remain untouched.
5. Original portable installation (`D:\AI\ComfyUI_windows_portable`) MUST remain unmodified (0 modified files, 0 duplicated models).
6. Live server verification: `main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch` boots cleanly on AMD Radeon RX 9060 XT ROCm, serves HTTP 200 on `/`, `/system_stats`, `/object_info`, `/api/extensions`, loads active `.fast/lib/*.pyd` Rust extensions at runtime, and terminates with 0 residual processes on stop.
