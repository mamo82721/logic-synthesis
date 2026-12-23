"""由 results/ 的 CSV 算出改善率、勝／平／負、95% 信賴區間與 Wilcoxon 檢定。"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
main = pd.read_csv(f"{RES}/main.csv")
size = main.pivot(index="c", columns="m", values="a")
size["long_run"] = pd.read_csv(f"{RES}/long_run.csv").set_index("c").a
print(f"{len(size)} 個電路，主要實驗 {int(main.cec.sum())}/{len(main)} 個輸出通過 CEC\n")

PAIRS = [("rc_cont", "best8"), ("best_cont", "best8"), ("best8_rc", "best8"), ("rc_cont", "best_cont"),
         ("best8", "long_run"), ("best8_rc", "long_run"), ("best_cont", "long_run"), ("rc_cont", "long_run")]
rng = np.random.default_rng(0)
rows = []
for method, baseline in PAIRS:
    x = ((1 - size[method] / size[baseline]) * 100).values  # 正的代表 AND 變少
    boot = x[rng.integers(0, len(x), (20000, len(x)))].mean(1)
    rows.append(dict(method=method, baseline=baseline, reduction=round(x.mean(), 2),
                     ci=[round(float(np.quantile(boot, q)), 2) for q in (0.025, 0.975)],
                     win=(x > 0).sum(), tie=(x == 0).sum(), lose=(x < 0).sum(), p=f"{wilcoxon(x).pvalue:.2g}"))
print(pd.DataFrame(rows).to_string(index=False))
