# Port `comfy.sd1_clip.token_weights` to Rust

You're in a Rust crate fast-anything generated for this: `D:\Projects\ComfyUI-FastRust\.fast\ports\comfy.sd1_clip.token_weights`.
Write `token_weights` in `src/lib.rs` so it behaves **exactly** like the Python below, and runs fast.
Only edit files in this folder. Don't touch the Python project.

## The original (comfy/sd1_clip.py:349)

```python
def token_weights(string, current_weight):
    a = parse_parentheses(string)
    out = []
    for x in a:
        weight = current_weight
        if len(x) >= 2 and x[-1] == ')' and x[0] == '(':
            x = x[1:-1]
            xx = x.rfind(":")
            weight *= 1.1
            if xx > 0:
                try:
                    weight = float(x[xx+1:])
                    x = x[:xx]
                except:
                    pass
            out += token_weights(x, weight)
        else:
            out += [(x, current_weight)]
    return out
```

## Helpers it calls

Port these as private Rust functions in the same crate (they stay in Python for everyone else).

- `parse_parentheses`: read it in comfy/sd1_clip.py
## Real calls

fast-anything recorded 120 real calls (out of 26,100 while the app ran). A few:

```
token_weights("(nested emphasis)", 1.3310000000000004)  ->  [("nested emphasis", 1.4641000000000006)]
token_weights("simple prompt without any parentheses at all, clean lighting, sharp focus", 1.0)  ->  [("simple prompt without any parentheses at all, clean ligh…
token_weights("dark fantasy anime heroine", 1.2)  ->  [("dark fantasy anime heroine", 1.2)]
token_weights("(bad anatomy, extra fingers:1.3)", 1.1)  ->  [("bad anatomy, extra fingers", 1.3)]
token_weights("dark fantasy anime heroine", 1.2)  ->  [("dark fantasy anime heroine", 1.2)]
token_weights("masterpiece", 1.25)  ->  [("masterpiece", 1.25)]
token_weights("unicode_한글_日本語_✨", 1.05)  ->  [("unicode_한글_日本語_✨", 1.05)]
token_weights("low quality", 1.4)  ->  [("low quality", 1.4)]
```

## Rules

- Same result for every input, edge cases included: empty input, zero, negatives, NaN and infinity, non-ASCII text, very long input. verify tests these too.
- Python `str` indexes by Unicode code point: use `.chars()` (or bytes only after checking `is_ascii()`).
- Python ints don't overflow. `i64` is fine unless the recorded values are bigger.
- Float results are compared with a relative tolerance of 1e-9. Keep the same order of operations.
- Where Python raises, raise too (`PyValueError::new_err(...)`, `PyKeyError`, ...).
- Make it fast: no needless allocation or cloning, borrow inputs, `with_capacity`, fast paths for common cases.
- std only, unless a crate clearly pays off. Keep the function and module names as they are.
- Note: calls parse_parentheses, they get ported together with it.
- Note: missing type hints, types are inferred from recorded calls.

## Check

Run `cargo check` here. Then fast-anything builds the crate in release mode and replays all 120 recorded calls against it
(`fast-anything verify comfy.sd1_clip.token_weights`).
