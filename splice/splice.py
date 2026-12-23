"""步驟 2：局部結構拼接。

每個等價組可以有好幾種「做法」（來自不同電路的 AND 節點），choice[組] 記錄目前採用哪一種。
從最小的電路開始，一組一組試著換成別的做法：整張圖的 AND 變少、而且沒有循環，才換。

fanin[做法, 0..1]  這個做法的兩個輸入邊（2 * 組別 + 是否反相）
fanout[組]         這一組目前被幾個地方使用，0 表示不在電路裡
is_input[組]       這一組是電路輸入或常數，不需要 AND 節點
"""
import numba as nb
import numpy as np

from .aig import read, to_bytes
from .simulate import group_equivalent, simulate, test_patterns


@nb.njit(cache=True)
def remove_cone(root, fanin, choice, is_input, fanout, stack, removed):
    """拆掉 root 的結構，回傳可移除的 AND 數。還有別人使用的節點會留下來。"""
    n = 0
    stack[0], top = root, 1
    while top:
        top -= 1
        u = stack[top]
        if is_input[u]:
            continue
        removed[n] = u
        n += 1
        for k in range(2):
            child = fanin[choice[u], k] >> 1
            fanout[child] -= 1
            if fanout[child] == 0:  # 沒有人用了，才能一起移除
                stack[top] = child
                top += 1
    return n


@nb.njit(cache=True)
def add_cone(root, fanin, choice, is_input, fanout, stack):
    """建立 root 的結構，回傳需新增的 AND 數。電路裡已經有的節點直接共用，不重複計算。"""
    n = 0
    stack[0], top = root, 1
    while top:
        top -= 1
        u = stack[top]
        if is_input[u]:
            continue
        n += 1
        for k in range(2):
            child = fanin[choice[u], k] >> 1
            fanout[child] += 1
            if fanout[child] == 1:  # 原本不在電路裡，需要新增
                stack[top] = child
                top += 1
    return n


@nb.njit(cache=True)
def has_cycle(root, fanin, choice, is_input, visited, stamp, stack):
    """從 root 沿著輸入邊往回走，如果又走到 root，就是循環。"""
    stack[0], top = root, 1
    while top:
        top -= 1
        u = stack[top]
        if is_input[u]:
            continue
        for k in range(2):
            child = fanin[choice[u], k] >> 1
            if child == root:
                return True
            if visited[child] != stamp:
                visited[child] = stamp
                stack[top] = child
                top += 1
    return False


@nb.njit(cache=True)
def improve(n_groups, fanin, source, start, options, first_of, is_input, choice, outputs, passes, seed):
    """反覆嘗試替換，直接修改 choice。回傳（原本的 AND 數, 拼接後的 AND 數）。"""
    np.random.seed(seed)
    fanout = np.zeros(n_groups, np.int64)
    stack = np.zeros(4 * n_groups + 16, np.int64)
    removed = np.zeros(n_groups + 1, np.int64)
    removed_at = np.zeros(n_groups, np.int64)
    visited = np.zeros(n_groups, np.int64)
    changed = np.zeros(n_groups + 8, np.int64)
    old_choice = np.zeros(n_groups + 8, np.int64)
    trial = stamp = size = 0
    for o in outputs:
        fanout[o] += 1
        if fanout[o] == 1:
            size += add_cone(o, fanin, choice, is_input, fanout, stack)
    size_before = size

    for round_ in range(passes):
        gained = 0
        for g in np.random.permutation(n_groups):
            if fanout[g] == 0 or is_input[g]:
                continue
            for q in range(start[g], start[g + 1]):
                new = options[q]
                # mode 0：新結構底下的節點也用新電路的做法；mode 1：盡量沿用剛拆下來的節點
                for mode in range(2):
                    if new == choice[g]:
                        break
                    # 1. 拆掉舊結構
                    n_removed = remove_cone(g, fanin, choice, is_input, fanout, stack, removed)
                    trial += 1
                    for t in range(n_removed):
                        removed_at[removed[t]] = trial
                    # 2. 換成新結構，已存在的節點直接共用
                    changed[0], old_choice[0], n_changed = g, choice[g], 1
                    choice[g] = new
                    n_added = 0
                    stack[0], top = g, 1
                    while top:
                        top -= 1
                        u = stack[top]
                        if is_input[u]:
                            continue
                        n_added += 1
                        for k in range(2):
                            child = fanin[choice[u], k] >> 1
                            fanout[child] += 1
                            if fanout[child] == 1:
                                reuse = mode == 1 and removed_at[child] == trial
                                if not is_input[child] and child != g and not reuse:
                                    changed[n_changed] = child
                                    old_choice[n_changed] = choice[child]
                                    n_changed += 1
                                    choice[child] = first_of[source[new], child]
                                stack[top] = child
                                top += 1
                    # 3. 變少就接受；一樣多時有一半機率接受
                    ok = n_added < n_removed or (n_added == n_removed and np.random.random() < 0.5)
                    # 4. 換過的節點都不能形成循環
                    if ok:
                        for t in range(n_changed):
                            stamp += 1
                            if has_cycle(changed[t], fanin, choice, is_input, visited, stamp, stack):
                                ok = False
                                break
                    if ok:
                        size += n_added - n_removed
                        gained += n_removed - n_added
                        break
                    # 5. 不接受就還原
                    remove_cone(g, fanin, choice, is_input, fanout, stack, removed)
                    for t in range(n_changed - 1, -1, -1):
                        choice[changed[t]] = old_choice[t]
                    add_cone(g, fanin, choice, is_input, fanout, stack)
        if gained == 0 and round_ > 0:
            break
    return size_before, size


@nb.njit(cache=True)
def build_circuit(n_inputs, n_groups, fanin, inverted, choice, is_input, input_edge, outputs, out_phase):
    """依照 choice 把最後的電路寫成 AND 節點表（輸入排在前面）。"""
    edge = np.where(is_input, input_edge, -1)
    gates = np.zeros((n_groups, 2), np.int64)
    stack = np.zeros(4 * n_groups + 16, np.int64)
    step = np.zeros(4 * n_groups + 16, np.int64)
    m = 0
    for o in outputs:
        stack[0], step[0], top = o, 0, 1
        while top:
            top -= 1
            u, k = stack[top], step[top]
            if edge[u] >= 0:
                continue
            if k < 2:  # 先完成兩個輸入
                stack[top], step[top] = u, k + 1
                stack[top + 1], step[top + 1] = fanin[choice[u], k] >> 1, 0
                top += 2
            else:
                j = choice[u]
                for q in range(2):
                    gates[m, q] = edge[fanin[j, q] >> 1] ^ (fanin[j, q] & 1)
                edge[u] = (2 * (1 + n_inputs + m)) ^ inverted[j]
                m += 1
    out = np.zeros(len(outputs), np.int64)
    for i in range(len(outputs)):
        out[i] = edge[outputs[i]] ^ out_phase[i]
    return gates[:m], out


def splice_circuits(files, words=256, passes=4, seed=0, extra=None):
    """files[0] 是目前最小的電路，其他是候選來源。回傳（拼接後的檔案內容, 原本 AND 數, 新 AND 數）。

    等價只由模擬判斷，所以結果必須再用 cec 驗證（見 verify.py）。"""
    circuits = [read(f) for f in files]
    n_inputs = circuits[0][0]
    pi = test_patterns(n_inputs, words, np.random.default_rng(seed), extra)
    signatures, phases = zip(*(simulate(n_inputs, gates, pi) for _, gates, _ in circuits))
    group = group_equivalent(signatures)
    n_groups = int(group.max()) + 1

    is_input = np.zeros(n_groups, bool)
    input_edge = np.zeros(n_groups, np.int64)
    for u in range(n_inputs, -1, -1):
        is_input[group[u]] = True
        input_edge[group[u]] = 2 * u + phases[0][u]

    # 把每個電路的每個 AND 節點，都登記成所屬等價組的一種做法
    fanin, inverted, source, owner = [], [], [], []
    first_of = np.full((len(circuits), n_groups), -1, np.int64)
    base = offset = 0
    for s, (_, gates, _) in enumerate(circuits):
        g = group[offset : offset + len(phases[s])]
        offset += len(g)
        child = gates >> 1
        fanin.append(2 * g[child] + (phases[s][child] ^ (gates & 1)))
        inverted.append(phases[s][1 + n_inputs :])
        source.append(np.full(len(gates), s))
        owner.append(g[1 + n_inputs :])
        first_of[s, owner[s][::-1]] = base + np.arange(len(gates))[::-1]
        base += len(gates)
    fanin, inverted, source, owner = map(np.concatenate, (fanin, inverted, source, owner))

    # 去掉重複的做法，再依等價組排好：第 g 組的做法是 options[start[g]:start[g + 1]]
    keep = np.nonzero(~is_input[owner])[0]
    rows = np.column_stack([owner, np.sort(fanin, 1)])[keep]
    keep = keep[np.sort(np.unique(rows, axis=0, return_index=True)[1])]
    options = keep[np.argsort(owner[keep], kind="stable")]
    start = np.concatenate([[0], np.cumsum(np.bincount(owner[options], minlength=n_groups))])

    choice = first_of[0].copy()
    outs = circuits[0][2]
    outputs, out_phase = group[outs >> 1], phases[0][outs >> 1] ^ (outs & 1)
    before, after = improve(
        n_groups, fanin, source, start, options, first_of, is_input, choice, outputs, passes, seed
    )
    gates, out = build_circuit(
        n_inputs, n_groups, fanin, inverted, choice, is_input, input_edge, outputs, out_phase
    )
    return to_bytes(n_inputs, gates, out), before, after
