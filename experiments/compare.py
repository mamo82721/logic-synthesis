"""主要實驗：同樣 8 次 &deepsyn，比較四種用法。

best8     ：8 次獨立合成，取最小
best8_rc  ：同樣 8 個結果，再拼接
best_cont ：4 次 → 取最小 → 從它再跑 4 次 → 取最小
rc_cont   ：4 次 → 拼接 → 從它再跑 4 次 → 全部再拼接（完整方法）

用法：python experiments/compare.py output.csv [電路名稱 ...]
"""
import os
import sys
import tempfile
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from main import synthesize
from splice.abc_tool import check_equivalent, size_and_depth
from splice.splice import splice_circuits
from splice.verify import splice_all

SEED, JOBS = 50, 2


def compare(original, W, d):
    def timed(files, name):
        t = time.perf_counter()
        _, result = splice_all(original, files, d, name)
        return result, time.perf_counter() - t

    def smallest(files):
        return min(files, key=size_and_depth)

    runs = synthesize(original, W, range(SEED, SEED + 8), d, "run", JOBS)
    first = runs[:4]
    best4 = smallest(first)
    splice4, t1 = timed(first, "s4_")
    from_best = synthesize(best4, W, range(SEED + 4, SEED + 8), d, "from_best", JOBS)
    from_splice = synthesize(splice4, W, range(SEED + 4, SEED + 8), d, "from_splice", JOBS)
    splice8, t2 = timed(runs, "s8_")
    final, t3 = timed([splice4] + first + from_splice, "final_")
    return dict(
        best8=(smallest(runs), 0),
        best8_rc=(splice8, t2),
        best_cont=(smallest([best4] + from_best), 0),
        rc_cont=(final, t1 + t3),
    )


if __name__ == "__main__":
    out, names = sys.argv[1], sys.argv[2:]
    budget = pd.read_csv(f"{ROOT}/circuits/time_budget.csv").set_index("circuit").seconds
    splice_circuits([f"{ROOT}/circuits/mcnc_duke2.aig"] * 2)  # 先編譯 numba，不算進時間
    rows = []
    for c in names or budget.index:
        original, W = f"{ROOT}/circuits/{c}.aig", int(budget[c])
        depth0 = size_and_depth(original)[1]
        with tempfile.TemporaryDirectory() as d:
            for method, (f, extra) in compare(original, W, d).items():
                n, depth = size_and_depth(f)
                rows.append(dict(c=c, W=W, m=method, a=n, lev=depth, lev0=depth0, extra_s=extra,
                                 extra_pct=extra / (8 * W) * 100, cec=check_equivalent(original, f)[0]))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(c, {r["m"]: r["a"] for r in rows[-4:]}, flush=True)
