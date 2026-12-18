"""Fastest Futoshiki solver: bitmask domains with queue propagation.

Reads the single batch file from MAKEFUN_INPUT_DIR (fallback /input) and
writes the solved grids to the same stem in MAKEFUN_OUTPUT_DIR (fallback
/output).  Input: T puzzles; each 'N K', N rows of givens (0 = empty),
then K lines 'r1 c1 r2 c2' meaning grid[r1][c1] < grid[r2][c2].
Every row and column must hold 1..N once; each puzzle is unique.

Method: each cell keeps a bitmask of candidate values.  A work queue
propagates every shrinkage: a singleton value leaves its row and
column, and each inequality trims the smaller cell below the larger
cell's maximum and the larger cell above the smaller cell's minimum,
so bounds travel through chains of empty cells.  When the queue
drains, rows and columns are scanned for hidden singles (a value
that fits in only one cell of the unit) and naked pairs.  Search
branches on the cell with the fewest candidates (ties: highest
inequality degree), copying the small domain list per branch.
Initial domains also take the longest inequality chain through each
cell as a lower/upper bound.
"""

import os

# LT[m]: values < m as a bitmask (bit v-1 for value v); GT[m]: values > m.
LT = [0, 0, 1, 3, 7, 15, 31, 63, 127, 255]
GT = [511, 510, 508, 504, 496, 480, 448, 384, 256, 0]

# Candidate counts for every domain mask (domains fit in 8 bits).
POP = [bin(i).count("1") for i in range(256)]

# Per-size caches: peers (row+column mates), units (rows then
# columns), and each cell's (row unit, column unit) indices.
_PEERS = {}
_UNITS = {}
_CELL_UNITS = {}


def _layout(n):
    peers = _PEERS.get(n)
    if peers is None:
        peers = []
        for r in range(n):
            for c in range(n):
                peers.append(
                    [r * n + cc for cc in range(n) if cc != c]
                    + [rr * n + c for rr in range(n) if rr != r]
                )
        units = [[r * n + c for c in range(n)] for r in range(n)]
        units += [[r * n + c for r in range(n)] for c in range(n)]
        _PEERS[n] = peers
        _UNITS[n] = units
        _CELL_UNITS[n] = [(r, n + c) for r in range(n) for c in range(n)]
    return peers, _UNITS[n]


def _propagate(dom, stack, peers, adj, units, full):
    """Propagate domain shrinkage to a fixed point; False on conflict.

    stack holds cells whose domain just shrank (initially every cell
    that starts restricted).  adj[a] lists (other, a_is_smaller).
    """
    inq = bytearray(len(dom))
    # Only units containing a changed cell need rescanning for
    # hidden singles / naked pairs; the rest are already at the
    # fixed point this state was branched from.
    cell_units = _CELL_UNITS[len(units) // 2]
    dirty = bytearray(len(units))
    for a in stack:
        inq[a] = 1
        r, c = cell_units[a]
        dirty[r] = 1
        dirty[c] = 1
    lt = LT
    gt = GT
    while True:
        while stack:
            a = stack.pop()
            inq[a] = 0
            d = dom[a]
            if d == 0:
                return False
            if d & (d - 1) == 0:
                nd = ~d
                for p in peers[a]:
                    if dom[p] & d:
                        v = dom[p] & nd
                        if v == 0:
                            return False
                        dom[p] = v
                        r, c = cell_units[p]
                        dirty[r] = 1
                        dirty[c] = 1
                        if not inq[p]:
                            inq[p] = 1
                            stack.append(p)
            lo = (d & -d).bit_length()  # smallest candidate value
            hi = d.bit_length()  # largest candidate value
            for b, smaller in adj[a]:
                db = dom[b]
                if smaller:  # a < b: b above lo, a below max(b)
                    v = db & gt[lo]
                    if v != db:
                        if v == 0:
                            return False
                        dom[b] = v
                        r, c = cell_units[b]
                        dirty[r] = 1
                        dirty[c] = 1
                        if not inq[b]:
                            inq[b] = 1
                            stack.append(b)
                        db = v
                    v = dom[a] & lt[db.bit_length()]
                else:  # b < a: b below hi, a above min(b)
                    v = db & lt[hi]
                    if v != db:
                        if v == 0:
                            return False
                        dom[b] = v
                        r, c = cell_units[b]
                        dirty[r] = 1
                        dirty[c] = 1
                        if not inq[b]:
                            inq[b] = 1
                            stack.append(b)
                        db = v
                    v = dom[a] & gt[(db & -db).bit_length()]
                if v != dom[a]:
                    if v == 0:
                        return False
                    dom[a] = v
                    r, c = cell_units[a]
                    dirty[r] = 1
                    dirty[c] = 1
                    d = v
                    lo = (d & -d).bit_length()
                    hi = d.bit_length()
                    if d & (d - 1) == 0 and not inq[a]:
                        inq[a] = 1
                        stack.append(a)
        # Queue drained: scan dirty units for hidden singles / pairs.
        changed = False
        pop = POP
        for ui, unit in enumerate(units):
            if not dirty[ui]:
                continue
            dirty[ui] = 0
            seen = 0
            twice = 0
            twos = []
            for a in unit:
                d = dom[a]
                twice |= seen & d
                seen |= d
                if pop[d] == 2:
                    twos.append(d)
            if seen != full:
                return False  # some value fits nowhere in this unit
            hidden = seen & ~twice
            if hidden:
                for a in unit:
                    d = dom[a]
                    h = d & hidden
                    if h and h != d:
                        if h & (h - 1):
                            return False  # two values forced into one cell
                        dom[a] = h
                        r, c = cell_units[a]
                        dirty[r] = 1
                        dirty[c] = 1
                        stack.append(a)
                        inq[a] = 1
                        changed = True
                    elif h and pop[h] > 1:
                        return False  # two values fit only in this cell
            # Naked pairs: two cells sharing the same two candidates
            # remove those values from the rest of the unit.
            pair = 0
            for x in range(len(twos)):
                for y in range(x):
                    if twos[x] == twos[y]:
                        pair |= twos[x]
                        break
            if pair:
                for a in unit:
                    d = dom[a]
                    if pop[d] > 2 and d & pair:
                        v = d & ~pair
                        if v == 0:
                            return False
                        dom[a] = v
                        r, c = cell_units[a]
                        dirty[r] = 1
                        dirty[c] = 1
                        if not inq[a]:
                            inq[a] = 1
                            stack.append(a)
                        changed = True
        if not changed:
            return True


def _search(dom, peers, adj, units, full, degree):
    """Branch on the fewest-candidate cell; dom is already propagated."""
    best = -1
    best_key = 99
    pop = POP
    for a, d in enumerate(dom):
        c = pop[d]
        if c > 1:
            key = c * 16 - degree[a]
            if key < best_key:
                best_key = key
                best = a
                if c == 2 and degree[a] >= 4:
                    break
    if best < 0:
        return dom
    d = dom[best]
    # Try values nearest the middle of the remaining range first:
    # inequality chains push true values toward the middle far more
    # often than to an end, so this cuts wrong subtrees early.
    lo = (d & -d).bit_length()
    hi = d.bit_length()
    bits = []
    while d:
        bit = d & -d
        d ^= bit
        bits.append(bit)
    bits.sort(key=lambda bit: abs(2 * bit.bit_length() - lo - hi))
    for bit in bits:
        child = dom[:]
        child[best] = bit
        if _propagate(child, [best], peers, adj, units, full):
            solved = _search(child, peers, adj, units, full, degree)
            if solved is not None:
                return solved
    return None


def _solve_one(n, givens, edges):
    """givens: flat list of n*n ints; edges: (smaller, larger) cell pairs."""
    m = n * n
    full = (1 << n) - 1
    peers, units = _layout(n)
    adj = [[] for _ in range(m)]
    degree = [0] * m
    for a, b in edges:
        adj[a].append((b, True))
        adj[b].append((a, False))
        degree[a] += 1
        degree[b] += 1
    # Longest inequality chain below/above each cell bounds its value:
    # a cell with L cells forced below it is at least L+1, and so on.
    # Edges join neighbouring cells; relax until stable (chains are
    # short: at most n-1 useful steps in a consistent puzzle).
    low = [1] * m
    high = [n] * m
    for _ in range(n):
        moved = False
        for a, b in edges:
            if low[b] <= low[a]:
                low[b] = low[a] + 1
                moved = True
            if high[a] >= high[b]:
                high[a] = high[b] - 1
                moved = True
        if not moved:
            break
    dom = [0] * m
    stack = []
    for a in range(m):
        g = givens[a]
        if g:
            dom[a] = 1 << (g - 1)
        else:
            dom[a] = full & GT[low[a] - 1] & LT[high[a] + 1]
        stack.append(a)
    if not _propagate(dom, stack, peers, adj, units, full):
        return None
    return _search(dom, peers, adj, units, full, degree)


def solve(data):
    nums = list(map(int, data.split()))
    i = 1
    out = []
    append = out.append
    for _ in range(nums[0]):
        n = nums[i]
        k = nums[i + 1]
        i += 2
        givens = nums[i:i + n * n]
        i += n * n
        edges = []
        for _ in range(k):
            edges.append((nums[i] * n + nums[i + 1],
                          nums[i + 2] * n + nums[i + 3]))
            i += 4
        dom = _solve_one(n, givens, edges)
        # dom cells are singletons; bit_length gives the value.
        vals = [d.bit_length() for d in dom]
        for r in range(n):
            append(" ".join(map(str, vals[r * n:(r + 1) * n])))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write(solve(data))


if __name__ == "__main__":
    main()
