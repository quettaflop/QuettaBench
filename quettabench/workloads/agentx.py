"""AgentX traces: Claude Code sessions recorded as 64-token hash blocks, replayed as token-id prompts."""

import hashlib

import numpy as np

from .live import TOKEN_ID_HIGH, TOKEN_ID_LOW, fill_tail

# Tokens per hash block in the AgentX corpus (its rows say block_size 64).
BLOCK_TOKENS = 64

# splitmix64's constants: its finalizer turns a (scope, hash id) pair into a block seed.
MIX_1 = np.uint64(0xBF58476D1CE4E5B9)
MIX_2 = np.uint64(0x94D049BB133111EB)
# Golden-ratio steps put each position of a block on its own point of the seed's sequence.
POSITION_STEPS = np.arange(1, BLOCK_TOKENS + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)


def mix64(values):
    """splitmix64's finalizer over a uint64 array."""
    values = (values ^ (values >> np.uint64(30))) * MIX_1
    values = (values ^ (values >> np.uint64(27))) * MIX_2
    return values ^ (values >> np.uint64(31))


def scope_seed(scope: str) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.sha256(scope.encode()).digest()[:8], "little"))


def block_tokens(scope: str, ids_bytes: bytes, prompt_len: int) -> np.ndarray:
    """The prompt a request's hash blocks stand for: one hash id gives the same 64 tokens wherever it appears in its
    scope, and another scope gives other tokens. Past the last block the prompt is filled by fill_tail's rule, seeded
    by the scope and the block count; short of it, the last block is cut."""
    ids = np.frombuffer(ids_bytes, np.int32).astype(np.uint64)
    seeds = mix64(ids ^ scope_seed(scope))
    # One xorshift-multiply round per position, not a full mix: three times faster, and a cold 100K-token turn
    # must expand well inside the client loop's 5 ms.
    grid = seeds[:, None] + POSITION_STEPS
    grid = (grid ^ (grid >> np.uint64(29))) * MIX_1
    tokens = (np.uint64(TOKEN_ID_LOW) + (grid >> np.uint64(32)) % np.uint64(TOKEN_ID_HIGH - TOKEN_ID_LOW)).ravel()
    tokens = tokens.astype(np.int32)[:prompt_len]
    if prompt_len > tokens.size:
        tail = fill_tail(len(ids), prompt_len - tokens.size, scope)
        tokens = np.concatenate([tokens, np.asarray(tail, np.int32)])
    return tokens
