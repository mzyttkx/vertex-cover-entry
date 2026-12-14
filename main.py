"""Exact minimum vertex cover via bitmask branch-and-bound.

Input: T test cases; each gives N M followed by M undirected edges (0-indexed).
Output: the size of a minimum vertex cover, one per line.

Method: a greedy max-degree cover seeds the upper bound. The search branches on
a maximum-degree vertex v: either v is in the cover, or v is out and every
neighbor of v must be in. A maximal-matching lower bound and memoization on the
remaining vertex mask prune the tree, and isolated vertices are stripped at
every node since they never need covering. N <= 40 fits comfortably in a
Python int used as a bitmask, so all set operations are single instructions.
"""

import sys

sys.setrecursionlimit(10000)  # depth is bounded by N, this is only headroom


def greedy_upper_bound(adj, alive):
    """Cover size from repeatedly taking the highest-degree remaining vertex."""
    mask = alive
    taken = 0
    while mask:
        best_vertex = -1
        best_degree = 0
        rest = mask
        while rest:
            lsb = rest & -rest
            vertex = lsb.bit_length() - 1
            rest ^= lsb
            degree = (adj[vertex] & mask).bit_count()
            if degree > best_degree:
                best_degree = degree
                best_vertex = vertex
        if best_vertex < 0:
            break
        taken += 1
        mask &= ~(1 << best_vertex)
    return taken


def strip_isolated(adj, mask):
    """Drop vertices with no edge inside the mask; they need no cover."""
    keep = 0
    rest = mask
    while rest:
        lsb = rest & -rest
        vertex = lsb.bit_length() - 1
        rest ^= lsb
        if adj[vertex] & mask:
            keep |= lsb
    return keep


def matching_lower_bound(adj, mask):
    """Size of a greedy maximal matching, plus a max-degree vertex to branch on.

    Every matched edge needs a distinct cover vertex, so the matching size is a
    valid lower bound for any cover of the remaining graph.
    """
    used = 0
    bound = 0
    branch_vertex = -1
    branch_degree = -1
    rest = mask
    while rest:
        lsb = rest & -rest
        vertex = lsb.bit_length() - 1
        rest ^= lsb
        neighbors = adj[vertex] & mask
        degree = neighbors.bit_count()
        if degree > branch_degree:
            branch_degree = degree
            branch_vertex = vertex
        if not (used >> vertex) & 1:
            partners = neighbors & ~used
            if partners:
                partner = (partners & -partners).bit_length() - 1
                used |= (1 << vertex) | (1 << partner)
                bound += 1
    return bound, branch_vertex


def min_cover(adj):
    alive = 0
    for vertex, neighbors in enumerate(adj):
        if neighbors:
            alive |= 1 << vertex
    if not alive:
        return 0

    best = [greedy_upper_bound(adj, alive)]
    seen = {}

    def search(mask, chosen):
        mask = strip_isolated(adj, mask)
        if not mask:
            if chosen < best[0]:
                best[0] = chosen
            return
        if chosen + 1 > best[0]:
            return
        previous = seen.get(mask)
        if previous is not None and previous <= chosen:
            return
        seen[mask] = chosen

        bound, vertex = matching_lower_bound(adj, mask)
        if chosen + bound >= best[0]:
            return
        # Branch 1: vertex joins the cover.
        search(mask & ~(1 << vertex), chosen + 1)
        # Branch 2: vertex stays out, so all of its neighbors must join.
        neighbors = adj[vertex] & mask
        search(mask & ~neighbors & ~(1 << vertex), chosen + neighbors.bit_count())

    search(alive, 0)
    return best[0]


def solve() -> None:
    numbers = list(map(int, sys.stdin.buffer.read().split()))
    if not numbers:
        return
    pos = 0
    cases = numbers[pos]
    pos += 1
    answers = []
    for _ in range(cases):
        if pos + 1 >= len(numbers):
            break
        n, m = numbers[pos], numbers[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            if pos + 1 >= len(numbers):
                break
            u, v = numbers[pos], numbers[pos + 1]
            pos += 2
            if u != v and 0 <= u < n and 0 <= v < n:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(min_cover(adj)))
    if answers:
        sys.stdout.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    solve()
