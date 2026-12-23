"""步驟 3：CEC 驗證與反例回饋。"""
import os
import re

import numpy as np

from .abc_tool import check_equivalent, size_and_depth
from .aig import read, to_bytes
from .splice import splice_circuits

U = np.uint64


class Splicer:
    """拼接後用 cec 和原始電路比較。不等價就把反例加進測試輸入，重新分組、重新拼接。"""

    def __init__(self, original, workdir, retries=12, keep_words=512, seed=0):
        self.workdir, self.retries, self.keep_words, self.seed = workdir, retries, keep_words, seed
        self.n_inputs, gates, outs = read(original)
        self.original = f"{workdir}/original.aig"  # 去掉訊號名稱，反例會統一印成 piNNN
        with open(self.original, "wb") as f:
            f.write(to_bytes(self.n_inputs, gates, outs))
        self.rng = np.random.default_rng(seed + 991)
        self.extra = None

    def learn(self, cec_output):
        """把反例和它附近的輸入（隨機翻轉少數位元）加入測試輸入。"""
        found = re.findall(r"pi(\d+) = 1'h([01])", cec_output.split("INPUT:")[-1].split("OUTPUT")[0])
        if "INPUT:" not in cec_output or not found:
            return False
        value = np.zeros(self.n_inputs, bool)
        for i, bit in found:
            value[int(i)] = bit == "1"
        words = np.where(value[:, None], ~U(0), U(0)) * np.ones((1, 2), U)

        def random_words(shape):
            return self.rng.integers(0, 2**64, shape, dtype=np.uint64)

        flip = np.full((self.n_inputs, 2), ~U(0))
        for _ in range(5):  # 每個位元有 1/32 的機率翻轉
            flip &= random_words(flip.shape)
        flip[:, 1] |= random_words(self.n_inputs) & random_words(self.n_inputs) & random_words(self.n_inputs)
        flip[:, 0] &= ~U(1)  # 第一組保留反例本身
        words = words ^ flip
        self.extra = words if self.extra is None else np.concatenate([self.extra, words], 1)[:, -self.keep_words :]
        return True

    def try_splice(self, current, library):
        """成功時回傳（通過驗證的電路, AND 數），沒有變小或驗證不過就回傳 None。"""
        result = f"{self.workdir}/candidate.aig"
        for _ in range(self.retries):
            self.seed += 1
            data, before, after = splice_circuits([current] + library, seed=self.seed, extra=self.extra)
            if after >= before:
                return None
            with open(result, "wb") as f:
                f.write(data)
            equivalent, output = check_equivalent(self.original, result)
            if equivalent:
                size = size_and_depth(result)[0]
                return (result, size) if size < before else None
            if not self.learn(output):
                return None
        return None


def splice_all(original, files, workdir, name, log=None):
    """以最小的電路為基礎，輪流和其他電路拼接，直到不能再變小。回傳（拼接前最小的電路, 拼接後的電路）。"""
    ranked = sorted(files, key=lambda f: size_and_depth(f))
    current, others = ranked[0], ranked[1:]
    splicer = Splicer(original, workdir)
    failed = step = 0
    while failed < len(others) + 1 and step < 60:
        # 先一次用一個電路；全部都沒有幫助時，再把所有電路一起用
        library = others if failed == len(others) else [others[step % len(others)]]
        found = splicer.try_splice(current, library)
        step += 1
        if found:
            failed = 0
            current = f"{workdir}/{name}{step}.aig"
            os.replace(found[0], current)
            if log:
                log(f"  拼接成功，剩 {found[1]} 個 AND")
        else:
            failed += 1
    return ranked[0], current
