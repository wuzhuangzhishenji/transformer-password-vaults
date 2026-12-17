"""Experimental conditional interval codec for synthetic vaults. No encryption."""
from bisect import bisect_right
import math
import secrets
import struct

import torch

SEP = 96                      # printable ASCII 32..126 maps to tokens 1..95
MAX_CHARS = 25
MAX_COUNT = 10
SPACE = 1 << 32
WORD = struct.Struct(">I")
BLOCK = MAX_CHARS * WORD.size  # separator at the length limit is implicit


def validate(vault):
    if not isinstance(vault, (list, tuple)) or not 1 <= len(vault) <= MAX_COUNT:
        raise ValueError("Expected 1..10 synthetic strings")
    for item in vault:
        if not isinstance(item, str) or not 1 <= len(item) <= MAX_CHARS or not all(
                32 <= ord(c) <= 126 for c in item):
            raise ValueError("Expected 1..25 printable ASCII characters per item")


def boundaries(logits, length):
    """Half-open intervals. Token t owns [edges[t-1], edges[t])."""
    # No empty entry. At maximum length the caller forces a separator.
    n = SEP - 1 if length == 0 else SEP
    scores = logits[1:n + 1]
    if len(scores) != n or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid next-token scores")
    peak = max(scores)
    weights = [math.exp(x - peak) for x in scores]
    total = sum(weights)
    # Reserve one point for every legal token, even under softmax underflow.
    edges, partial = [0], 0.
    for i, weight in enumerate(weights[:-1], 1):
        partial += weight
        edges.append(i + round((SPACE - n) * (partial / total)))
    edges.append(SPACE)
    return edges


class VaultDTE:
    """Use identical frozen weights, device and inference settings on both sides."""

    def __init__(self, model):
        self.model = model.eval()
        self.device = next(model.parameters()).device

    def encode(self, vault):
        validate(vault)
        # Unused words after a separator remain uniformly random.
        buf = bytearray(secrets.token_bytes(len(vault) * BLOCK))
        self._walk(buf, vault)
        return bytes(buf)

    def decode(self, seed):
        if (not isinstance(seed, bytes) or not BLOCK <= len(seed) <= MAX_COUNT * BLOCK
                or len(seed) % BLOCK):
            raise ValueError(f"Expected 1..{MAX_COUNT} blocks of {BLOCK} bytes")
        return self._walk(seed, None)

    @torch.no_grad()
    def _walk(self, buf, source):
        # Always follow the same incremental forward path. A batched forward
        # may round differently and move interval boundaries during decoding.
        count = len(buf) // BLOCK
        cache = self.model.transformer_encoder.create_kv_cache(
            1, count * (MAX_CHARS + 1), torch.float32, self.device)
        pos, last, result = 0, SEP, []
        for i in range(count):
            chars = []
            for j in range(MAX_CHARS + 1):
                token = torch.tensor([[last]], device=self.device)
                scores = self.model.cached_logits(token, cache, pos)[0, -1]
                pos += 1
                if j == MAX_CHARS:
                    # Process the last character into the cache before moving on.
                    last = SEP
                    break
                edges = boundaries(scores.tolist(), j)
                offset = i * BLOCK + j * WORD.size
                if source is None:
                    point = WORD.unpack_from(buf, offset)[0]
                    last = bisect_right(edges, point)
                else:
                    last = SEP if j == len(source[i]) else ord(source[i][j]) - 31
                    low, high = edges[last - 1:last + 1]
                    WORD.pack_into(buf, offset, low + secrets.randbelow(high - low))
                if last == SEP:
                    break
                chars.append(chr(last + 31))
            result.append("".join(chars))
        return result
