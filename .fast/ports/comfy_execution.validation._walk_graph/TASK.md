# Port `comfy_execution.validation._walk_graph` to Rust

You're in a Rust crate fast-anything generated for this: `D:\Projects\ComfyUI-FastRust\.fast\ports\comfy_execution.validation._walk_graph`.
Write `_walk_graph` in `src/lib.rs` so it behaves **exactly** like the Python below, and runs fast.
Only edit files in this folder. Don't touch the Python project.

## The original (comfy_execution/validation.py:21)

```python
def _walk_graph(start_ids, edges, stop_at=(), return_stops=False):
    found = set()
    stops = set()
    pending = list(start_ids)
    while pending:
        node_id = pending.pop()
        if node_id in found:
            continue
        found.add(node_id)
        if node_id in stop_at:
            stops.add(node_id)
        else:
            pending.extend(edges[node_id])
    return stops if return_stops else found
```

## Real calls

fast-anything recorded 60 real calls (out of 1,800 while the app ran). A few:

```
_walk_graph(["0", "1", "2"], {"0": {"3", "1"}, "1": {"2", "4", "8"}, "2": {"3", "5"}, "3": {"6", "4"}, "4": {…  ->  {"34", "50", "22", "55", "83", "112", "29", "2", "89", "6",…
_walk_graph(["0", "1", "2"], {"0": {"3", "1"}, "1": {"2", "4", "8"}, "2": {"3", "5"}, "3": {"6", "4"}, "4": {…  ->  {"34", "50", "22", "55", "83", "112", "29", "2", "89", "6",…
_walk_graph(["0", "1", "2"], {"0": {"3", "1"}, "1": {"2", "4", "8"}, "2": {"3", "5"}, "3": {"6", "4"}, "4": {…  ->  {"34", "50", "22", "55", "83", "112", "29", "2", "89", "6",…
_walk_graph(["0"], {"0": {"3", "1"}, "1": {"2", "4", "8"}, "2": {"3", "5"}, "3": {"6", "4"}, "4": {"7", "5"},…  ->  {"70", "35", "105"}
_walk_graph(["0"], {"0": {"3", "1"}, "1": {"2", "4", "8"}, "2": {"3", "5"}, "3": {"6", "4"}, "4": {"7", "5"},…  ->  {"70", "35", "105"}
_walk_graph(["0", "1", "2"], {"0": {"3", "1"}, "1": {"2", "4", "8"}, "2": {"3", "5"}, "3": {"6", "4"}, "4": {…  ->  {"34", "50", "22", "55", "83", "112", "29", "2", "89", "6",…
_walk_graph(["0"], {"0": {"3", "1"}, "1": {"2", "4", "8"}, "2": {"3", "5"}, "3": {"6", "4"}, "4": {"7", "5"},…  ->  {"70", "35", "105"}
_walk_graph(["0", "1", "2"], {"0": {"3", "1"}, "1": {"2", "4", "8"}, "2": {"3", "5"}, "3": {"6", "4"}, "4": {…  ->  {"34", "50", "22", "55", "83", "112", "29", "2", "89", "6",…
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
- Note: `stop_at` defaults to `()` in Python; the Rust signature takes `None` for it, use that default then.

## Check

Run `cargo check` here. Then fast-anything builds the crate in release mode and replays all 60 recorded calls against it
(`fast-anything verify comfy_execution.validation._walk_graph`).
