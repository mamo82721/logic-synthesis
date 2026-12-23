"""讀寫 AIGER 檔（AIG 的標準檔案格式）。

節點編號：0 是常數，1..I 是輸入，之後是 AND 節點。
一條邊 = 2 * 節點編號 + 是否反相。"""

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _decode(b, p, I, A):
    f = np.zeros((A, 2), np.int64)
    for a in range(A):
        l = 2 * (I + a + 1)
        for k in range(2):
            x = 0
            s = 0
            while True:
                c = int(b[p])
                p += 1
                x |= (c & 127) << s
                s += 7
                if c < 128:
                    break
            l -= x
            f[a, k] = l
    return f


@nb.njit(cache=True)
def _encode(I, f):
    b = np.zeros(12 * len(f) + 8, np.uint8)
    p = 0
    for a in range(len(f)):
        l = 2 * (I + a + 1)
        x = max(f[a, 0], f[a, 1])
        y = min(f[a, 0], f[a, 1])
        for d in (l - x, x - y):
            while d > 127:
                b[p] = (d & 127) | 128
                p += 1
                d >>= 7
            b[p] = d
            p += 1
    return b[:p]


def read(path_or_bytes):
    b = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    i = b.index(b"\n")
    M, I, L, O, A = map(int, b[:i].split()[1:6])
    i += 1
    assert L == 0, "sequential AIGs are not supported"
    outs = []
    for _ in range(O):
        j = b.index(b"\n", i)
        outs.append(int(b[i:j]))
        i = j + 1
    return I, _decode(np.frombuffer(b, np.uint8), i, I, A), np.array(outs, np.int64)


def to_bytes(I, gates, outs):
    """把 AND 節點與輸出寫成二進位 AIGER。"""
    head = f"aig {I + len(gates)} {I} 0 {len(outs)} {len(gates)}\n"
    return head.encode() + "".join(f"{x}\n" for x in outs).encode() + _encode(I, gates).tobytes()
