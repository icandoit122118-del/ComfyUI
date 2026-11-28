# Port `comfy.utils.unet_to_diffusers` to Rust

You're in a Rust crate fast-anything generated for this: `D:\Projects\ComfyUI-FastRust\.fast\ports\comfy.utils.unet_to_diffusers`.
Write `unet_to_diffusers` in `src/lib.rs` so it behaves **exactly** like the Python below, and runs fast.
Only edit files in this folder. Don't touch the Python project.

## The original (comfy/utils.py:407)

```python
def unet_to_diffusers(unet_config):
    if "num_res_blocks" not in unet_config:
        return {}
    num_res_blocks = unet_config["num_res_blocks"]
    channel_mult = unet_config["channel_mult"]
    transformer_depth = unet_config["transformer_depth"][:]
    transformer_depth_output = unet_config["transformer_depth_output"][:]
    num_blocks = len(channel_mult)

    transformers_mid = unet_config.get("transformer_depth_middle", None)

    diffusers_unet_map = {}
    for x in range(num_blocks):
        n = 1 + (num_res_blocks[x] + 1) * x
        for i in range(num_res_blocks[x]):
            for b in UNET_MAP_RESNET:
                diffusers_unet_map["down_blocks.{}.resnets.{}.{}".format(x, i, UNET_MAP_RESNET[b])] = "input_blocks.{}.0.{}".format(n, b)
            num_transformers = transformer_depth.pop(0)
            if num_transformers > 0:
                for b in UNET_MAP_ATTENTIONS:
                    diffusers_unet_map["down_blocks.{}.attentions.{}.{}".format(x, i, b)] = "input_blocks.{}.1.{}".format(n, b)
                for t in range(num_transformers):
                    for b in TRANSFORMER_BLOCKS:
                        diffusers_unet_map["down_blocks.{}.attentions.{}.transformer_blocks.{}.{}".format(x, i, t, b)] = "input_blocks.{}.1.transformer_blocks.{}.{}".format(n, t, b)
            n += 1
        for k in ["weight", "bias"]:
            diffusers_unet_map["down_blocks.{}.downsamplers.0.conv.{}".format(x, k)] = "input_blocks.{}.0.op.{}".format(n, k)

    i = 0
    for b in UNET_MAP_ATTENTIONS:
        diffusers_unet_map["mid_block.attentions.{}.{}".format(i, b)] = "middle_block.1.{}".format(b)
    for t in range(transformers_mid):
        for b in TRANSFORMER_BLOCKS:
            diffusers_unet_map["mid_block.attentions.{}.transformer_blocks.{}.{}".format(i, t, b)] = "middle_block.1.transformer_blocks.{}.{}".format(t, b)

    for i, n in enumerate([0, 2]):
        for b in UNET_MAP_RESNET:
            diffusers_unet_map["mid_block.resnets.{}.{}".format(i, UNET_MAP_RESNET[b])] = "middle_block.{}.{}".format(n, b)

    num_res_blocks = list(reversed(num_res_blocks))
    for x in range(num_blocks):
        n = (num_res_blocks[x] + 1) * x
        l = num_res_blocks[x] + 1
        for i in range(l):
            c = 0
            for b in UNET_MAP_RESNET:
                diffusers_unet_map["up_blocks.{}.resnets.{}.{}".format(x, i, UNET_MAP_RESNET[b])] = "output_blocks.{}.0.{}".format(n, b)
            c += 1
            num_transformers = transformer_depth_output.pop()
            if num_transformers > 0:
                c += 1
                for b in UNET_MAP_ATTENTIONS:
                    diffusers_unet_map["up_blocks.{}.attentions.{}.{}".format(x, i, b)] = "output_blocks.{}.1.{}".format(n, b)
                for t in range(num_transformers):
                    for b in TRANSFORMER_BLOCKS:
                        diffusers_unet_map["up_blocks.{}.attentions.{}.transformer_blocks.{}.{}".format(x, i, t, b)] = "output_blocks.{}.1.transformer_blocks.{}.{}".format(n, t, b)
            if i == l - 1:
                for k in ["weight", "bias"]:
                    diffusers_unet_map["up_blocks.{}.upsamplers.0.conv.{}".format(x, k)] = "output_blocks.{}.{}.conv.{}".format(n, c, k)
            n += 1

    for k in UNET_MAP_BASIC:
        diffusers_unet_map[k[1]] = k[0]

    return diffusers_unet_map
```

## Real calls

fast-anything recorded 50 real calls (out of 250 while the app ran). A few:

```
unet_to_diffusers({"use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": T…  ->  {"down_blocks.0.resnets.0.conv1.weight": "input_blocks.1.0.…
unet_to_diffusers({"use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": T…  ->  {"down_blocks.0.resnets.0.conv1.weight": "input_blocks.1.0.…
unet_to_diffusers({"use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": T…  ->  {"down_blocks.0.resnets.0.conv1.weight": "input_blocks.1.0.…
unet_to_diffusers({"use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": T…  ->  {"down_blocks.0.resnets.0.conv1.weight": "input_blocks.1.0.…
unet_to_diffusers({"use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": T…  ->  {"down_blocks.0.resnets.0.conv1.weight": "input_blocks.1.0.…
unet_to_diffusers({"use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": T…  ->  {"down_blocks.0.resnets.0.conv1.weight": "input_blocks.1.0.…
unet_to_diffusers({"use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": T…  ->  {"down_blocks.0.resnets.0.conv1.weight": "input_blocks.1.0.…
unet_to_diffusers({"use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": T…  ->  {"down_blocks.0.resnets.0.conv1.weight": "input_blocks.1.0.…
```

## Rules

- Same result for every input, edge cases included: empty input, zero, negatives, NaN and infinity, non-ASCII text, very long input. verify tests these too.
- Python `str` indexes by Unicode code point: use `.chars()` (or bytes only after checking `is_ascii()`).
- Python ints don't overflow. `i64` is fine unless the recorded values are bigger.
- Float results are compared with a relative tolerance of 1e-9. Keep the same order of operations.
- Where Python raises, raise too (`PyValueError::new_err(...)`, `PyKeyError`, ...).
- Make it fast: no needless allocation or cloning, borrow inputs, `with_capacity`, fast paths for common cases.
- std only, unless a crate clearly pays off. Keep the function and module names as they are.
- Note: missing type hints, types are inferred from recorded calls.

## Check

Run `cargo check` here. Then fast-anything builds the crate in release mode and replays all 50 recorded calls against it
(`fast-anything verify comfy.utils.unet_to_diffusers`).
