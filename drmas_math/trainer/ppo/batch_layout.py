"""Strict offline replay of a saved controller batch layout (global cache indices)."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def replay_layout(config, step):
    if not config or "batch_layout" not in config:
        return None
    if not (config.get("enable") and config.get("action") == "cache"
            and step in config.get("steps", [])):
        raise ValueError(f"Layout replay requires an enabled cache at step {step}")
    blob = Path(config["batch_layout"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != config["batch_layout_sha256"]:
        raise ValueError("Unexpected replay layout SHA-256")
    layout = json.loads(blob)
    divisor = layout["divisor"]
    if ((layout["version"], layout["index_base"], layout["dp_size"]) != (1, 0, 4)
            or type(divisor) is not int or divisor not in (4, 16)):
        raise ValueError("Expected a zero-based four-rank H200 layout")
    entry = layout["steps"].get(str(step))
    if not entry or entry["global_step"] != step or entry["index_base"] != 0:
        raise ValueError(f"No matching layout at step {step}")
    if entry.get("divisor", divisor) != divisor:
        raise ValueError("Step divisor conflicts with layout header")
    return dict(entry, divisor=divisor)


def check_cache(path, entry):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != entry["cache_sha256"]:
        raise ValueError(f"Rollout SHA-256 mismatch: {path}")


def select_layout(batch, entry, wg_ids, world_size):
    """Gather all tensor and row-aligned metadata fields once, including duplicates."""
    # Legacy entries have the divisor only in the file header (16 for 1214).
    divisor = entry.get("divisor", 16)
    if type(divisor) is not int or divisor not in (4, 16):
        raise ValueError("Unsupported layout divisor")
    agents = entry["agents"]
    wg = batch.non_tensor_batch["wg_id"]
    if world_size != 4 or list(agents) != list(wg_ids) or set(wg) != set(agents):
        raise ValueError(f"Layout rank or role mismatch: {world_size}, {wg_ids}")
    groups = {}
    for name, role in agents.items():
        raw = np.flatnonzero(wg == name).tolist()
        final = role["final_source_indices"]
        n, m = len(raw), len(final)
        counts = Counter(final)
        if (not n or raw != role["original_source_indices"] or n != role["original_batch_size"]
                or m != role["adjusted_batch_size"] or m != n + (-n % divisor)
                or any(type(k) is not int for k in final)
                or set(counts) != set(raw) or max(counts.values()) > 2
                or role["rank_offsets"] != [r * (m // world_size) for r in range(world_size + 1)]):
            raise ValueError(f"Invalid {name} layout at step {entry['global_step']}")
        groups[name] = batch.select_idxs(np.asarray(final, dtype=np.int64))
    print(f"Applied H200 final_source_indices at step {entry['global_step']}: "
          f"{[(name, len(group)) for name, group in groups.items()]}", flush=True)
    return groups

