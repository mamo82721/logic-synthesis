"""呼叫 Berkeley ABC。環境變數 ABC 指向編譯好的執行檔。"""
import os
import re
import subprocess

ABC = os.environ.get("ABC", "abc")


def run_abc(commands, cwd="."):
    r = subprocess.run([ABC, "-c", "; ".join(commands)], capture_output=True, text=True, errors="replace", cwd=cwd)
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", r.stdout)


def deepsyn(source, seconds, seed, target):
    """從 source 開始執行一次 &deepsyn，結果寫到 target。"""
    run_abc([f"read_aiger {source}", "strash", "&get -n", f"&deepsyn -T {seconds} -S {seed}", "&put", "strash",
             f"write_aiger {target}"], os.path.dirname(target))
    return target


def size_and_depth(path):
    out = run_abc([f"read_aiger {path}", "strash", "print_stats"])
    n, depth = re.findall(r"and\s*=\s*(\d+)\s+lev\s*=\s*(\d+)", out)[-1]
    return int(n), int(depth)


def check_equivalent(a, b):
    """回傳（是否等價, ABC 的輸出）。不等價時輸出裡會有反例。"""
    out = run_abc([f"cec {a} {b}"])
    return "are equivalent" in out, out
