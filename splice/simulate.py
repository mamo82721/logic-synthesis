"""步驟 1：用模擬找候選等價節點。

每個節點對同一批測試輸入算出一串輸出，壓成一個「特徵」。
特徵相同（或剛好全部相反）的節點，視為候選等價節點。
"""
import numba as nb
import numpy as np

U = np.uint64


def test_patterns(n_inputs, words, rng, extra=None):
    """產生測試輸入，每個 word 是 64 組。一半是均勻隨機，一半偏 0 或偏 1，extra 是反例。"""
    pi = rng.integers(0, 2**64, (n_inputs, words), dtype=np.uint64)
    q = words // 4
    for block, repeat in ((1, 2), (2, 4)):  # 1 的機率變成 1/8、1/32，奇數欄再取反
        s = slice(block * q, (block + 1) * q)
        for _ in range(repeat):
            pi[:, s] &= rng.integers(0, 2**64, (n_inputs, q), dtype=np.uint64)
        pi[:, s] ^= np.where(np.arange(q) % 2, ~U(0), U(0))[None, :].astype(np.uint64)
    return pi if extra is None else np.concatenate([pi, extra], 1)


@nb.njit(cache=True)
def simulate(n_inputs, gates, pi):
    """回傳每個節點的特徵與相位（相位 1 表示取反後才拿來比較）。"""
    words = pi.shape[1]
    n = 1 + n_inputs + len(gates)
    ones = ~U(0)
    value = np.zeros((n, words), np.uint64)
    value[1 : 1 + n_inputs] = pi
    for a in range(len(gates)):
        x, y = gates[a, 0], gates[a, 1]
        flip_x = ones if x & 1 else U(0)
        flip_y = ones if y & 1 else U(0)
        for w in range(words):
            value[1 + n_inputs + a, w] = (value[x >> 1, w] ^ flip_x) & (value[y >> 1, w] ^ flip_y)

    signature = np.zeros((n, 2), np.uint64)
    phase = np.zeros(n, np.int64)
    for u in range(n):
        first_bit = value[u, 0] & U(1)
        phase[u] = int(first_bit)
        flip = ones if first_bit else U(0)
        h1, h2 = U(1469598103934665603), U(88172645463325252)
        for w in range(words):
            x = value[u, w] ^ flip
            h1 = (h1 ^ x) * U(1099511628211)
            h1 ^= h1 >> U(29)
            h2 = (h2 + x) * U(0x9E3779B97F4A7C15)
            h2 ^= h2 >> U(32)
        signature[u, 0], signature[u, 1] = h1, h2
    return signature, phase


def group_equivalent(signatures):
    """特徵相同的節點給同一個組別編號。"""
    key = np.concatenate(signatures).view([("a", np.uint64), ("b", np.uint64)]).ravel()
    return np.unique(key, return_inverse=True)[1].ravel()
