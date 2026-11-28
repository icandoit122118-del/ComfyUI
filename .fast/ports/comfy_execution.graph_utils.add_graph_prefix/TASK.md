# Port `comfy_execution.graph_utils.add_graph_prefix` to Rust

You're in a Rust crate fast-anything generated for this: `D:\Projects\ComfyUI-FastRust\.fast\ports\comfy_execution.graph_utils.add_graph_prefix`.
Write `add_graph_prefix` in `src/lib.rs` so it behaves **exactly** like the Python below, and runs fast.
Only edit files in this folder. Don't touch the Python project.

## The original (comfy_execution/graph_utils.py:115)

```python
def add_graph_prefix(graph, outputs, prefix):
    # Change the node IDs and any internal links
    new_graph = {}
    for node_id, node_info in graph.items():
        # Make sure the added nodes have unique IDs
        new_node_id = prefix + node_id
        new_node = { "class_type": node_info["class_type"], "inputs": {} }
        for input_name, input_value in node_info.get("inputs", {}).items():
            if is_link(input_value):
                new_node["inputs"][input_name] = [prefix + input_value[0], input_value[1]]
            else:
                new_node["inputs"][input_name] = input_value
        new_graph[new_node_id] = new_node

    # Change the node IDs in the outputs
    new_outputs = []
    for n in range(len(outputs)):
        output = outputs[n]
        if is_link(output):
            new_outputs.append([prefix + output[0], output[1]])
        else:
            new_outputs.append(output)

    return new_graph, tuple(new_outputs)
```

## Helpers it calls

Port these as private Rust functions in the same crate (they stay in Python for everyone else).

```python
def is_link(obj):
    if not isinstance(obj, list):
        return False
    if len(obj) != 2:
        return False
    if not isinstance(obj[0], str):
        return False
    if not isinstance(obj[1], int) and not isinstance(obj[1], float):
        return False
    return True
```

## Real calls

fast-anything recorded 30 real calls (out of 350 while the app ran). A few:

```
add_graph_prefix({"0": {"class_type": "KSampler", "inputs": {"seed": 100000, "steps": 28, "cfg": 6.5, "sample…  ->  ({"sub.223.0": {"class_type": "KSampler", "inputs": {"seed"…
add_graph_prefix({"0": {"class_type": "KSampler", "inputs": {"seed": 100000, "steps": 28, "cfg": 6.5, "sample…  ->  ({"sub.245.0": {"class_type": "KSampler", "inputs": {"seed"…
add_graph_prefix({"0": {"class_type": "KSampler", "inputs": {"seed": 100000, "steps": 28, "cfg": 6.5, "sample…  ->  ({"sub.227.0": {"class_type": "KSampler", "inputs": {"seed"…
add_graph_prefix({"0": {"class_type": "KSampler", "inputs": {"seed": 100000, "steps": 28, "cfg": 6.5, "sample…  ->  ({"sub.232.0": {"class_type": "KSampler", "inputs": {"seed"…
add_graph_prefix({"0": {"class_type": "KSampler", "inputs": {"seed": 100000, "steps": 28, "cfg": 6.5, "sample…  ->  ({"sub.4.0": {"class_type": "KSampler", "inputs": {"seed": …
add_graph_prefix({"0": {"class_type": "KSampler", "inputs": {"seed": 100000, "steps": 28, "cfg": 6.5, "sample…  ->  ({"sub.308.0": {"class_type": "KSampler", "inputs": {"seed"…
add_graph_prefix({"0": {"class_type": "KSampler", "inputs": {"seed": 100000, "steps": 28, "cfg": 6.5, "sample…  ->  ({"sub.79.0": {"class_type": "KSampler", "inputs": {"seed":…
add_graph_prefix({"0": {"class_type": "KSampler", "inputs": {"seed": 100000, "steps": 28, "cfg": 6.5, "sample…  ->  ({"sub.44.0": {"class_type": "KSampler", "inputs": {"seed":…
```

## Rules

- Same result for every input, edge cases included: empty input, zero, negatives, NaN and infinity, non-ASCII text, very long input. verify tests these too.
- Python `str` indexes by Unicode code point: use `.chars()` (or bytes only after checking `is_ascii()`).
- Python ints don't overflow. `i64` is fine unless the recorded values are bigger.
- Float results are compared with a relative tolerance of 1e-9. Keep the same order of operations.
- Where Python raises, raise too (`PyValueError::new_err(...)`, `PyKeyError`, ...).
- Make it fast: no needless allocation or cloning, borrow inputs, `with_capacity`, fast paths for common cases.
- std only, unless a crate clearly pays off. Keep the function and module names as they are.
- Note: calls is_link, they get ported together with it.
- Note: missing type hints, types are inferred from recorded calls.

## Check

Run `cargo check` here. Then fast-anything builds the crate in release mode and replays all 30 recorded calls against it
(`fast-anything verify comfy_execution.graph_utils.add_graph_prefix`).
