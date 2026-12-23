"""補充實驗：把全部時間 8W 給單次 &deepsyn。用法：python experiments/long_run.py output.csv [電路名稱 ...]"""
import os
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from splice.abc_tool import check_equivalent, deepsyn, size_and_depth

if __name__ == "__main__":
    out, names = sys.argv[1], sys.argv[2:]
    budget = pd.read_csv(f"{ROOT}/circuits/time_budget.csv").set_index("circuit").seconds
    rows = []
    for c in names or budget.index:
        original, W = f"{ROOT}/circuits/{c}.aig", int(budget[c])
        with tempfile.TemporaryDirectory() as d:
            f = deepsyn(original, 8 * W, 50, f"{d}/long.aig")
            n, depth = size_and_depth(f)
            rows.append(dict(c=c, W=W, a=n, lev=depth, cec=check_equivalent(original, f)[0]))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(rows[-1], flush=True)
