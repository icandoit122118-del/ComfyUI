# Port `comfy.model_detection.count_blocks` to Rust

You're in a Rust crate fast-anything generated for this: `D:\Projects\ComfyUI-FastRust\.fast\ports\comfy.model_detection.count_blocks`.
Write `count_blocks` in `src/lib.rs` so it behaves **exactly** like the Python below, and runs fast.
Only edit files in this folder. Don't touch the Python project.

## The original (comfy/model_detection.py:10)

```python
def count_blocks(state_dict_keys, prefix_string):
    count = 0
    while True:
        c = False
        for k in state_dict_keys:
            if k.startswith(prefix_string.format(count)):
                c = True
                break
        if c == False:
            break
        count += 1
    return count
```

## Real calls

fast-anything recorded 25 real calls (out of 210 while the app ran). A few:

```
count_blocks(["conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight", "conditi…  ->  2
count_blocks(["conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight", "conditi…  ->  10
count_blocks(["conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight", "conditi…  ->  2
count_blocks(["conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight", "conditi…  ->  10
count_blocks(["conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight", "conditi…  ->  10
count_blocks(["conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight", "conditi…  ->  10
count_blocks(["conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight", "conditi…  ->  10
count_blocks(["conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight", "conditi…  ->  2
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

Run `cargo check` here. Then fast-anything builds the crate in release mode and replays all 25 recorded calls against it
(`fast-anything verify comfy.model_detection.count_blocks`).
