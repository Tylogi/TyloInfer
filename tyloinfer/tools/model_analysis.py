"""Read numerical checkpoint metadata without starting a server or decoding weights."""
from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

from tyloinfer.architectures.tensor_schema import graph_spec_for_source_names, map_source_tensor_name
from tyloinfer.formats.assets import MODEL_CONFIG_ASSET, MODEL_GRAPH_ASSET, is_asset_record
from tyloinfer.formats.inspection import inspect_tensor
from tyloinfer.formats.io import open_mmap

_LAYER = re.compile(r"^model\.block\.(\d+)\.")
_EXPERT = re.compile(r"\.experts\.(?:(\d+)\.)?(gate_up|gate|up|down)(?:_proj)?(?:\.weight)?$")
_INTEGER = {"I32", "I64", "U32", "U64", "U8", "I8", "BOOL"}


def _labels(name: str) -> tuple[str, str, int | None]:
    match = _LAYER.match(name)
    layer = int(match[1]) if match else None
    suffix = name[match.end():] if match else name
    if name.startswith("predictor."):
        category = "predictor"
    elif not name.startswith("model."):
        category = name.split(".", 1)[0]
    elif ".mlp.experts." in name:
        category = "routed_experts"
    elif ".mlp.shared_expert." in name:
        category = "shared_expert"
    elif ".linear_attention." in name:
        category = "gdn"
    elif ".attention." in name:
        category = "attention"
    elif any(part in name for part in (".position_embedding.", ".associative_memory.", ".engram.")):
        category = "ple"
    elif ".mlp.router." in name:
        category = "router"
    elif ".mlp." in name:
        category = "ffn"
    elif "embedding" in suffix or "embed_tokens" in suffix:
        category = "embedding"
    elif "output.weight" in suffix or "lm_head" in suffix:
        category = "output"
    else:
        category = "other"
    expert = _EXPERT.search(name)
    projection = expert[2] if category == "routed_experts" and expert else suffix.removesuffix(".weight").removesuffix(".bias")
    for prefix in ("linear_attention.", "attention.", "mlp.shared_expert.", "mlp.", "model."):
        if projection.startswith(prefix):
            projection = projection[len(prefix):]
            break
    return category, projection, layer


def _experts(source: str, tensor: dict, row_bytes=None, granularity="tensor") -> list[dict]:
    match = _EXPERT.search(tensor["canonicalName"])
    shape = tensor["shape"]
    if tensor["category"] != "routed_experts" or tensor["layer"] is None or not match:
        return []
    if match[1] is not None and len(shape) == 2:
        ids, outputs, width = [int(match[1])], *shape
    elif match[1] is None and len(shape) == 3:
        ids, outputs, width = list(range(shape[0])), *shape[1:]
    else:
        return []
    parts = [(tensor["projection"], 0, outputs)]
    if tensor["projection"] == "gate_up":
        if outputs % 2:
            raise ValueError("Fused Gate/Up has an odd output size")
        parts = [("gate", 0, outputs // 2), ("up", outputs // 2, outputs)]
    if row_bytes is not None:
        row_bytes = row_bytes.reshape(len(ids), outputs)
    result = []
    for index, expert in enumerate(ids):
        for projection, begin, end in parts:
            size = float(row_bytes[index, begin:end].sum()) if row_bytes is not None else tensor["nbytes"] * (end - begin) / (len(ids) * outputs)
            parameters = (end - begin) * width
            result.append({"tensor": source, "layer": tensor["layer"], "expert": expert,
                "projection": projection, "parameters": parameters, "storedBytes": size,
                "bitsPerWeight": 8 * size / parameters, "granularity": granularity})
    return result


def _metadata(source: str, record: dict, config: dict) -> dict:
    mapping = map_source_tensor_name(source, config)
    name = mapping.canonical_name if mapping else source
    category, projection, layer = _labels(name)
    shape = record.get("shape", [])
    valid = isinstance(shape, (list, tuple)) and shape and all(type(axis) is int and axis > 0 for axis in shape)
    parameters = math.prod(shape) if valid and record.get("dtype") not in _INTEGER else 0
    return {**record, "shape": list(shape) if valid else [], "canonicalName": name, "category": category, "layer": layer,
        "projection": projection, "parameters": parameters,
        "bitsPerWeight": 8 * record["nbytes"] / parameters if parameters else None,
        "family": record.get("family", record.get("dtype", "unknown"))}


def analysis(model: dict, inspection: dict) -> dict:
    config = inspection.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Model configuration must be an object")
    tensors, experts, warnings, graph = {}, [], [], {}
    path = Path(model["path"])
    if model.get("format") == "tq":
        with open_mmap(path) as store:
            def asset(name):
                record = store.records.get(name)
                if record is None:
                    return {}
                if record.nbytes > 4 * 1024 * 1024:
                    raise ValueError("Analysis JSON asset exceeds 4 MiB")
                value = json.loads(store.read_blob(name))
                return value if isinstance(value, dict) else {}
            config = asset(MODEL_CONFIG_ASSET) or config
            graph = asset(MODEL_GRAPH_ASSET)
            for source, record in store.records.items():
                if is_asset_record(source) or record.dtype in _INTEGER:
                    continue
                item = _metadata(source, {"dtype": record.dtype, "nbytes": record.nbytes}, config)
                blob = store.blob_view(record)
                try:
                    logical = None
                    if record.dtype == "TQ":
                        for key in ("tq_shapes", "tensor_shapes"):
                            shapes = store.header.extra.get(key, {})
                            if isinstance(shapes, str):
                                shapes = json.loads(shapes)
                            if not isinstance(shapes, dict):
                                raise ValueError(f"{key} must be a shape map")
                            logical = shapes.get(source)
                            if logical is not None:
                                break
                    if isinstance(logical, str):
                        logical = json.loads(logical)
                    if logical is not None and not isinstance(logical, (list, tuple)):
                        raise ValueError("Logical tensor shape must be an array")
                    info = inspect_tensor(record.dtype, blob, rows=item["category"] == "routed_experts", logical_shape=tuple(logical) if logical else None)
                    item = _metadata(source, {"dtype": record.dtype, "nbytes": record.nbytes, "shape": list(info.shape), "family": info.family}, config)
                    experts.extend(_experts(source, item, info.row_bytes, info.granularity))
                except (ValueError, TypeError, struct.error, UnicodeError) as error:
                    warnings.append(f"{source}: {error}")
                finally:
                    blob.release()
                tensors[source] = item
    else:
        for source, record in inspection.get("tensors", {}).items():
            if record.get("dtype") in _INTEGER:
                warnings.append(f"{source}: integer storage is not a logical parameter shape")
            item = _metadata(source, record, config)
            tensors[source] = item
            try:
                if item["parameters"]:
                    experts.extend(_experts(source, item))
            except ValueError as error:
                warnings.append(f"{source}: {error}")
    if not graph:
        try:
            spec = graph_spec_for_source_names(config, tensors.keys())
            graph = spec.as_dict() if spec else {}
        except (ValueError, KeyError, TypeError) as error:
            warnings.append(f"Graph: {error}")
    return {**inspection, "config": config, "tensors": tensors, "graph": graph, "experts": experts, "warnings": warnings}
