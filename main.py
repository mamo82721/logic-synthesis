"""兩階段合成與拼接（完整方法）。

用法：python main.py circuits/mcnc_duke2.aig --seconds 3 --out result.aig

第一階段：4 個種子的 &deepsyn → 拼接
第二階段：從拼好的電路再跑 4 個種子的 &deepsyn → 和第一階段的結果一起再拼接
"""
import argparse
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor

from splice.abc_tool import check_equivalent, deepsyn, size_and_depth
from splice.verify import splice_all


def synthesize(source, seconds, seeds, workdir, name, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(lambda s: deepsyn(source, seconds, s, f"{workdir}/{name}{s}.aig"), seeds))


def two_stage(original, seconds, seed, workdir, jobs=2, log=print):
    log(f"原始電路：{size_and_depth(original)[0]} 個 AND")
    first = synthesize(original, seconds, range(seed, seed + 4), workdir, "first", jobs)
    log(f"第一階段合成：{[size_and_depth(f)[0] for f in first]}")
    _, stage1 = splice_all(original, first, workdir, "stage1_", log)
    second = synthesize(stage1, seconds, range(seed + 4, seed + 8), workdir, "second", jobs)
    log(f"第二階段合成：{[size_and_depth(f)[0] for f in second]}")
    _, final = splice_all(original, [stage1] + first + second, workdir, "stage2_", log)
    return final


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("circuit")
    p.add_argument("--seconds", type=int, default=3, help="每次 &deepsyn 的秒數")
    p.add_argument("--seed", type=int, default=50)
    p.add_argument("--jobs", type=int, default=2, help="同時執行幾個 &deepsyn")
    p.add_argument("--out", default="result.aig")
    a = p.parse_args()
    original = os.path.abspath(a.circuit)
    with tempfile.TemporaryDirectory() as workdir:
        final = two_stage(original, a.seconds, a.seed, workdir, a.jobs)
        print(f"最後結果：{size_and_depth(final)[0]} 個 AND")
        print("CEC 驗證：" + ("通過" if check_equivalent(original, final)[0] else "未通過"))
        shutil.copy(final, a.out)
