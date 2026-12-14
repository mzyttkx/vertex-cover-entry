import sys
sys.setrecursionlimit(10000)

def min_cover(n, adj):
    # adj: list of neighbor bitmasks. Exact branch-and-bound.
    full = 0
    for i in range(n):
        if adj[i]:
            full |= 1 << i
    if not full:
        return 0
    # greedy upper bound: repeatedly take max-degree vertex
    m = full; ub = 0
    while m:
        bv = -1; bd = -1; mm = m
        while mm:
            lsb = mm & -mm; v = lsb.bit_length() - 1; mm ^= lsb
            d = bin(adj[v] & m).count('1')
            if d > bd: bd = d; bv = v
        if bd <= 0: break
        ub += 1; m &= ~(1 << bv)
    best = [ub]
    seen = {}
    def rec(mask, chosen):
        # strip isolated vertices
        mm = mask; keep = 0
        while mm:
            lsb = mm & -mm; v = lsb.bit_length() - 1; mm ^= lsb
            if adj[v] & mask: keep |= lsb
        mask = keep
        if not mask:
            if chosen < best[0]: best[0] = chosen
            return
        if chosen + 1 >= best[0]:
            # still need check: one more vertex might finish
            if chosen + 1 > best[0]:
                return
        prev = seen.get(mask)
        if prev is not None and prev <= chosen:
            return
        seen[mask] = chosen
        # maximal matching lower bound + pick max-degree vertex
        used = 0; lb = 0; bv = -1; bd = -1
        mm = mask
        while mm:
            lsb = mm & -mm; v = lsb.bit_length() - 1; mm ^= lsb
            nb = adj[v] & mask
            d = bin(nb).count('1')
            if d > bd: bd = d; bv = v
            if not (used >> v) & 1:
                cand = nb & ~used
                if cand:
                    u = (cand & -cand).bit_length() - 1
                    used |= (1 << v) | (1 << u); lb += 1
        if chosen + lb >= best[0]:
            return
        v = bv
        # branch 1: take v
        rec(mask & ~(1 << v), chosen + 1)
        # branch 2: exclude v -> take all its neighbors
        nb = adj[v] & mask
        rec(mask & ~nb & ~(1 << v), chosen + bin(nb).count('1'))
    rec(full, 0)
    return best[0]

def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        try: n = next(it); m = next(it)
        except StopIteration: break
        adj = [0] * n
        for _ in range(m):
            u = next(it); v = next(it)
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(min_cover(n, adj)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))

if __name__ == "__main__":
    main()
