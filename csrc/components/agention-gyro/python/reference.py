#!/usr/bin/env python3
"""NumPy reader and decoder for the Gyro trellis tensor formats
(TQ2_T, TQK4..TQK7, TQP5..TQP7), the Gyro block-Hadamard rotation, and a minimal GGUF reader.

Copyright 2026 AgentionAI (Laurent Zuijdwijk). Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
Tensor format: trellis-coded quantization with Hadamard rotation, in the family of
QTIP (Tseng et al., 2024). Format, encoder and kernels: AgentionAI.

The decode is bit-exact with the C reference (src/tq_ref.c); see SPEC.md.

"""
from tyloinfer import _gyro_fit
import struct

import numpy as np

QK = 128            # weights per block
STEPS = 32          # trellis steps per block (TQ2_T, TQK; TQP has 64)
STATE_MASK = 0x7FFF # 15 state bits reach the codebook

# type id -> (name, K new bits per step)
TYPES = {
    144: ("TQ2_T", 8),
    145: ("TQK6", 6),
    146: ("TQK7", 7),
    147: ("TQP5", 5),
    148: ("TQP6", 6),
    149: ("TQP7", 7),
    150: ("TQK5", 5),
    151: ("TQK4", 4),
}
PAIR_TYPES = {147, 148, 149}  # TQP: 64 steps of 2 weights
TYPE_IDS = {name: tid for tid, (name, _) in TYPES.items()}


def steps(type_id):
    return 64 if type_id in PAIR_TYPES else 32


def block_bytes(type_id):
    return 2 + steps(type_id) * TYPES[type_id][1] // 8


# The normative 2048-point codebook: 4096 little-endian binary16 values,
# point i = (CODEBOOK[2i], CODEBOOK[2i+1]).
CODEBOOK_F16 = np.frombuffer(_gyro_fit.codebook(), dtype="<u2").copy()
CODEBOOK = CODEBOOK_F16.view("<f2").astype(np.float32).reshape(2048, 2)


def codebook_index(s, p):
    """Codebook index (0..2047) of pair p of state(s) s."""
    x = ((np.asarray(s, dtype=np.uint64) & STATE_MASK) * 0x9E3779B1) & 0xFFFFFFFF
    return (x >> 10) & 2047 if p else x >> 21


def states(qs, k, nsteps=STEPS):
    """16-bit states, shape (nblocks, nsteps), of qs bytes shaped (nblocks, nsteps*k/8)."""
    qs = np.asarray(qs, dtype=np.uint8)
    if k == 8:  # TQ2_T: state of step t = qs[t-1] << 8 | qs[t], circular
        return (np.roll(qs, 1, axis=1).astype(np.uint32) << 8) | qs
    nbits = nsteps * k
    bits = np.unpackbits(qs, axis=1, bitorder="little").astype(np.uint32)  # stream bit i
    off = (nsteps - 1 - np.arange(nsteps))[:, None] * k                     # window starts
    idx = (off + np.arange(16)[None, :]) % nbits                            # (nsteps, 16)
    return (bits[:, idx] << np.arange(16, dtype=np.uint32)).sum(axis=2, dtype=np.uint32)


def dequantize(type_id, data, n=None):
    """Decode raw block bytes of a TQ type to float32 (length n, default: all blocks)."""
    if isinstance(type_id, str):
        type_id = TYPE_IDS[type_id]
    k = TYPES[type_id][1]
    bs = block_bytes(type_id)
    raw = np.frombuffer(data, dtype=np.uint8)
    nb = raw.size // bs if n is None else n // QK
    raw = raw[: nb * bs].reshape(nb, bs)
    d = raw[:, :2].copy().view("<f2").astype(np.float32)        # (nb, 1)
    if type_id in PAIR_TYPES:                                   # weight 2t+j: first pair of s_t
        s = states(raw[:, 2:], k, 64)                           # (nb, 64)
        vals = CODEBOOK[codebook_index(s, 0)].reshape(nb, QK)
        return (d * vals).astype(np.float32).reshape(-1)
    s = states(raw[:, 2:], k)                                   # (nb, 32)
    c0 = CODEBOOK[codebook_index(s, 0)]                         # (nb, 32, 2)
    c1 = CODEBOOK[codebook_index(s, 1)]
    vals = np.concatenate([c0, c1], axis=2).reshape(nb, QK)     # weight 4t+j
    return (d * vals).astype(np.float32).reshape(-1)


# ------------------------------------------------------ block-Hadamard rotation

def _fwht(v, block):
    """Normalised Walsh-Hadamard transform H_b of each block-wide slice of the last axis
    (same butterfly order and float32 arithmetic as src/tq_ref.c)."""
    v = np.array(v, dtype=np.float32)
    n = v.shape[-1]
    if block < 1 or block & (block - 1) or n % block:
        raise ValueError("block must be a power of two dividing the last dimension")
    x = v.reshape(-1, n // block, block)
    length = 1
    while length < block:
        y = x.reshape(x.shape[0], x.shape[1], block // (2 * length), 2, length)
        a, b = y[:, :, :, 0, :], y[:, :, :, 1, :]
        x = np.stack([a + b, a - b], axis=3).reshape(x.shape)
        length *= 2
    scale = np.float32(1.0) / np.sqrt(np.float32(block))
    return (x * scale).reshape(v.shape)


def hadamard_rotate(v, block, signs=None):
    """T v = H_b (s * v) along the last axis: how rotated weight rows are stored, and what a
    runtime applies to the input of a matmul with a rotated weight."""
    v = np.asarray(v, dtype=np.float32)
    if signs is not None:
        v = v * np.asarray(signs, dtype=np.float32)
    return _fwht(v, block)


def hadamard_unrotate(v, block, signs=None):
    """T^-1 v = s * (H_b v) along the last axis (H_b is symmetric and its own inverse)."""
    out = _fwht(v, block)
    if signs is not None:
        out = out * np.asarray(signs, dtype=np.float32)
    return out


class HadamardInfo:
    """The prism.hadamard.* metadata of a GGUF (SPEC.md section 8)."""

    def __init__(self, meta):
        self.version = int(meta["prism.hadamard.version"])
        if self.version not in (1, 2):
            raise ValueError("unsupported prism.hadamard.version %d" % self.version)
        self.block_size = int(meta["prism.hadamard.block_size"])
        if self.block_size < 1 or self.block_size & (self.block_size - 1):
            raise ValueError("prism.hadamard.block_size must be a power of two")
        if meta.get("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard":
            raise ValueError("unsupported prism.hadamard.transform")
        if meta.get("prism.hadamard.axis") != "input-last-dimension":
            raise ValueError("unsupported prism.hadamard.axis")
        self.sign_mode = meta.get("prism.hadamard.sign_mode")
        if self.sign_mode not in ("identity", "explicit"):
            raise ValueError("unsupported prism.hadamard.sign_mode")
        self.signs = {}
        if self.sign_mode == "explicit":
            widths = [int(w) for w in meta.get("prism.hadamard.sign_widths", [])]
            values = np.asarray(meta.get("prism.hadamard.sign_values", []), dtype=np.int32)
            if not widths or sum(widths) != values.size or len(set(widths)) != len(widths):
                raise ValueError("bad prism.hadamard.sign_widths / sign_values")
            off = 0
            for w in widths:
                if w % self.block_size:
                    raise ValueError("sign width %d is not a multiple of the block size" % w)
                vec = values[off:off + w]
                if not np.all(np.abs(vec) == 1):
                    raise ValueError("prism.hadamard sign values must be +1/-1")
                self.signs[w] = vec.astype(np.int8)
                off += w
        self.weight_names = set(meta.get("prism.hadamard.weight_names", []))
        self.inverse_weight_names = set(meta.get("prism.hadamard.inverse_weight_names", []))
        self.tied_output = bool(meta.get("prism.hadamard.tied_output", False))
        self.gdn_v_grouped = bool(meta.get("prism.hadamard.gdn_v_grouped", False))

    def signs_for(self, width):
        if self.sign_mode == "identity":
            return None
        if width not in self.signs:
            raise ValueError("prism.hadamard has no sign vector for width %d" % width)
        return self.signs[width]

    def is_rotated(self, name):
        return name in self.weight_names or name in self.inverse_weight_names


# ----------------------------------------------------------------- GGUF reader

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# ggml types this reader can return besides the TQ family: id -> (numpy dtype, bytes per element)
_PLAIN = {0: (np.float32, 4), 1: (np.float16, 2), 30: (None, 2)}  # 30 = BF16


class GGUF:
    """Minimal GGUF v2/v3 reader: metadata, tensor table, and tensor decode."""

    def __init__(self, path):
        self.path = path
        self._mm = np.memmap(path, np.uint8, "r")
        self._pos = 0
        if self._take(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        if self._u(4) < 2:
            raise ValueError("GGUF v1 is not supported")
        n_tensors, n_kv = self._u(8), self._u(8)
        self.metadata, self.metadata_types = {}, {}
        for _ in range(n_kv):
            key = self._str()
            vt = self._u(4)
            if vt == 9:
                et, cnt = self._u(4), self._u(8)
                self.metadata[key] = [self._value(et) for _ in range(cnt)]
                self.metadata_types[key] = (9, et)
            else:
                self.metadata[key] = self._value(vt)
                self.metadata_types[key] = (vt, None)
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            ne = [self._u(8) for _ in range(self._u(4))]
            ttype, offset = self._u(4), self._u(8)
            self.tensors[name] = (ne, ttype, offset)
        align = int(self.metadata.get("general.alignment", 32))
        self.data_offset = (self._pos + align - 1) // align * align
        self.hadamard = HadamardInfo(self.metadata) if "prism.hadamard.version" in self.metadata else None

    # -- low-level parsing
    def _take(self, n):
        if self._pos + n > self._mm.size:
            raise ValueError("truncated GGUF file")
        out = self._mm[self._pos:self._pos + n].tobytes()
        self._pos += n
        return out

    def _u(self, n):
        return int.from_bytes(self._take(n), "little")

    def _str(self):
        return self._take(self._u(8)).decode("utf-8", errors="replace")

    def _value(self, vt):
        if vt == 8:
            return self._str()
        if vt == 9:
            et, cnt = self._u(4), self._u(8)
            return [self._value(et) for _ in range(cnt)]
        fmt = _SCALAR[vt]
        return struct.unpack(fmt, self._take(struct.calcsize(fmt)))[0]

    # -- tensors
    def tensor_type_name(self, name):
        t = self.tensors[name][1]
        return TYPES[t][0] if t in TYPES else {0: "F32", 1: "F16", 30: "BF16"}.get(t, "type%d" % t)

    def read(self, name, unrotate=False):
        """Decode a tensor to float32 with numpy shape (ne[n-1], ..., ne[0]).
        unrotate=True undoes the prism.hadamard rotation of a listed tensor, giving the
        weights in the model's original basis (a runtime instead rotates the matmul input).
        A gdn_v_grouped ssm_out tensor additionally has a feature permutation (SPEC.md 8.4)
        that this reader does not undo."""
        ne, t, off = self.tensors[name]
        n = int(np.prod(ne, dtype=np.int64))
        start = self.data_offset + off
        if t in TYPES:
            nbytes = n // QK * block_bytes(t)
            out = dequantize(t, self._mm[start:start + nbytes].tobytes(), n)
        elif t in _PLAIN:
            dt, size = _PLAIN[t]
            raw = np.array(self._mm[start:start + n * size])
            if t == 30:
                out = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
            else:
                out = raw.view(dt).astype(np.float32)
        else:
            raise NotImplementedError("tensor type %d is not handled by this reader" % t)
        out = out.reshape(list(reversed(ne)))
        if unrotate and self.hadamard is not None and self.hadamard.is_rotated(name):
            h = self.hadamard
            if h.gdn_v_grouped and ".ssm_out." in name:
                raise NotImplementedError("unrotating a gdn_v_grouped ssm_out tensor is not implemented")
            out = hadamard_unrotate(out, h.block_size, h.signs_for(ne[0]))
        return out
