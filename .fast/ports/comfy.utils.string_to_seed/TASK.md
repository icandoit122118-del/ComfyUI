# Port `comfy.utils.string_to_seed` to Rust

You're in a Rust crate fast-anything generated for this: `D:\Projects\ComfyUI-FastRust\.fast\ports\comfy.utils.string_to_seed`.
Write `string_to_seed` in `src/lib.rs` so it behaves **exactly** like the Python below, and runs fast.
Only edit files in this folder. Don't touch the Python project.

## The original (comfy/utils.py:1534)

```python
def string_to_seed(data):
    crc = 0xFFFFFFFF
    for byte in data:
        if isinstance(byte, str):
            byte = ord(byte)
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xEDB88320
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF
```

## Real calls

fast-anything recorded 50 real calls (out of 1,600 while the app ran). A few:

```
string_to_seed("(worst quality:1.4), (low quality:1.4), (golden eyes:1.5), ((bad anatomy, extra fingers:1.3))…  ->  4068247737
string_to_seed("((((nested emphasis)))), (a:0.85), (b:1.35), (colon:in:text:1.1), (invalid:weight), plain seg…  ->  4118734632
string_to_seed("((masterpiece:1.25), (best quality:1.15), (ultra detailed:1.1)), (dark fantasy anime heroine:…  ->  395291703
string_to_seed("simple prompt without any parentheses at all, clean lighting, sharp focus")  ->  4276913539
string_to_seed("simple prompt without any parentheses at all, clean lighting, sharp focus")  ->  4276913539
string_to_seed("((masterpiece:1.25), (best quality:1.15), (ultra detailed:1.1)), (dark fantasy anime heroine:…  ->  395291703
string_to_seed("((((nested emphasis)))), (a:0.85), (b:1.35), (colon:in:text:1.1), (invalid:weight), plain seg…  ->  4118734632
string_to_seed("((((nested emphasis)))), (a:0.85), (b:1.35), (colon:in:text:1.1), (invalid:weight), plain seg…  ->  4118734632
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
(`fast-anything verify comfy.utils.string_to_seed`).
