"""Write and verify ordered DrMAS batch snapshots."""
import os
import tempfile
from pathlib import Path

import numpy as np
import torch


def _verify(expected, actual, path):
    if type(expected) is not type(actual):
        raise ValueError(f"{path}: type changed")
    if isinstance(expected, torch.Tensor):
        # Compare bits, including NaNs, signed zeros and low-precision floats.
        if expected.dtype != actual.dtype or expected.shape != actual.shape:
            raise ValueError(f"{path}: tensor dtype or shape changed")
        lhs = expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        rhs = actual.contiguous().reshape(-1).view(torch.uint8)
        if not torch.equal(lhs, rhs):
            raise ValueError(f"{path}: tensor contents changed")
    elif isinstance(expected, dict):
        if list(expected) != list(actual):
            raise ValueError(f"{path}: keys or ordering changed")
        for key, value in expected.items():
            _verify(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, np.ndarray):
        if expected.dtype != actual.dtype or expected.shape != actual.shape:
            raise ValueError(f"{path}: array dtype or shape changed")
        if expected.dtype.hasobject:
            for i, (a, b) in enumerate(zip(expected.flat, actual.flat)):
                _verify(a, b, f"{path}[{i}]")
        else:
            np.testing.assert_array_equal(expected, actual, err_msg=path)
    elif isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            raise ValueError(f"{path}: length changed")
        for i, (a, b) in enumerate(zip(expected, actual)):
            _verify(a, b, f"{path}[{i}]")
    else:
        np.testing.assert_equal(expected, actual, err_msg=path)


def write_rollout_cache(config, step, batches):
    if not config or not config.get("enable") or step not in config.get("steps", []):
        return
    if config.get("action") != "cache":
        return
    path = Path(config.dump_dir).expanduser() / str(step) / "drmas_actor_batch.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = {}
    for group, batch in batches.items():
        groups[group] = {
            "batch_size": tuple(batch.batch.batch_size),
            "tensors": dict(batch.batch.items()),
            "non_tensor_batch": batch.non_tensor_batch,
            "meta_info": batch.meta_info,
        }
    payload = {"format_version": 1, "global_step": step, "groups": groups}
    _save_verified(payload, path)
    print(f"Verified DrMAS actor batch cache for step {step}: {path}", flush=True)


def cached_rollout(config, step, generate, **kwargs):
    """Generate on a miss, or restore the complete same-step collector result."""
    from drmas_math.trainer.ppo.batch_layout import replay_layout, check_cache
    layout = replay_layout(config, step)
    if (not config or not config.get("enable") or step not in config.get("steps", [])
            or config.get("action") != "cache"):
        return generate(**kwargs)

    from tensordict import TensorDict
    from verl import DataProto

    path = Path(config.dump_dir).expanduser() / str(step) / "drmas_rollout_batch.pt"
    if layout is not None:
        check_cache(path, layout)  # Never generate on a missing or changed replay file.
    if layout is not None or path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if (payload["format_version"], payload["stage"], payload["global_step"]) != (1, "post_rollout", step):
            raise ValueError(f"Incompatible DrMAS rollout cache: {path}")
        batch = DataProto(
            batch=TensorDict(payload["tensors"], batch_size=payload["batch_size"]),
            non_tensor_batch=payload["non_tensor_batch"],
            meta_info=payload["meta_info"],
        )
        print(f"Loaded DrMAS rollout cache for step {step}: {path}", flush=True)
        return batch

    batch = generate(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "stage": "post_rollout",
        "global_step": step,
        "batch_size": tuple(batch.batch.batch_size),
        "tensors": dict(batch.batch.items()),
        "non_tensor_batch": batch.non_tensor_batch,
        "meta_info": batch.meta_info,
    }
    _save_verified(payload, path)
    print(f"Verified DrMAS rollout cache for step {step}: {path}", flush=True)
    return batch


def _save_verified(payload, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(payload, tmp_path)
        restored = torch.load(tmp_path, map_location="cpu", weights_only=False)
        _verify(payload, restored, "cache")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def mark_layout(config, step, batch, world_size):
    """Carry cache row numbers through the actual selection, padding and balancing."""
    if (not config or not config.get("enable") or config.get("action") != "cache"
            or step not in config.get("steps", []) or "batch_layout" in config or world_size != 4):
        return False
    if "_layout_source" in batch.non_tensor_batch:
        raise ValueError("Reserved rollout field _layout_source already present")
    batch.non_tensor_batch["_layout_source"] = np.arange(len(batch), dtype=np.int64)
    return True


def save_layout(config, step, batch, groups, layout_divisors):
    """Record four-rank DrMAS layouts alongside rollout_cache, including repeated rows."""
    import hashlib
    import json
    from collections import Counter

    if set(layout_divisors) != set(groups) or len(set(layout_divisors.values())) != 1:
        raise ValueError(f"Expected a common padding divisor for all roles: {layout_divisors}")
    divisor = next(iter(layout_divisors.values()))
    if divisor not in (4, 16):
        raise ValueError(f"Unsupported padding divisor: {divisor}")
    batch.non_tensor_batch.pop("_layout_source")
    wg = batch.non_tensor_batch["wg_id"]
    root = Path(config.dump_dir).expanduser()
    path = root.parent / "batch_layout.json"
    with (root / str(step) / "drmas_rollout_batch.pt").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    agents = {}
    for name, group in groups.items():
        raw = np.flatnonzero(wg == name).tolist()
        final = group.non_tensor_batch.pop("_layout_source").tolist()
        agents[name] = dict(original_batch_size=len(raw), adjusted_batch_size=len(group),
                            original_source_indices=raw, final_source_indices=final,
                            rank_offsets=[r * (len(group) // 4) for r in range(5)])
    entry = dict(global_step=step, index_base=0, cache_sha256=digest, agents=agents)
    header = dict(version=1, index_base=0, dp_size=4, divisor=divisor)
    doc = json.loads(path.read_bytes()) if path.exists() else dict(header, steps={})
    if any(doc.get(k) != v for k, v in header.items()):
        raise ValueError(f"Incompatible batch layout: {path}")
    old = doc["steps"].get(str(step))
    if old is not None and old != entry:
        raise ValueError(f"Conflicting layout for step {step} in {path}. Use a fresh run ID.")
    doc["steps"][str(step)] = entry
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(doc, stream, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        restored = json.loads(tmp.read_bytes())
        if restored != doc:
            raise ValueError(f"Layout readback mismatch: {tmp}")
        roles = restored["steps"][str(step)]["agents"]
        if list(roles) != list(groups) or set(wg) != set(roles):
            raise ValueError("Layout roles do not match rollout")
        for name, role in roles.items():
            n, m = role["original_batch_size"], role["adjusted_batch_size"]
            counts = Counter(role["final_source_indices"])
            if (not n or m != n + (-n % divisor) or sum(counts.values()) != m
                    or set(counts) != set(role["original_source_indices"]) or max(counts.values()) > 2):
                raise ValueError(f"Invalid four-rank layout for {name} at step {step}")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(f"Verified DrMAS batch layout for step {step}: {path}", flush=True)
