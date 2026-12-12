import argparse
import time

import numpy as np

MASK16 = np.uint32(0xFFFF)
Z0 = np.array([1,1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0,1,
               1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0],
              dtype=np.uint32)

def rol16(x, n):
    return ((x << np.uint32(n)) | (x >> np.uint32(16 - n))) & MASK16

def ror16(x, n):
    return ((x >> np.uint32(n)) | (x << np.uint32(16 - n))) & MASK16

def speck_enc(x, y, kw, rounds):
    k = kw[0].copy()
    l = [kw[1].copy(), kw[2].copy(), kw[3].copy()]
    for i in range(rounds):
        x = ((ror16(x, 7) + y) & MASK16) ^ k
        y = rol16(y, 2) ^ x
        if i + 1 < rounds:
            new_l = ((ror16(l[i], 7) + k) & MASK16) ^ np.uint32(i)
            l.append(new_l)
            k = rol16(k, 2) ^ new_l
    return x & MASK16, y & MASK16

def simon_enc(x, y, kw, rounds):
    c = np.uint32(0xFFFC)
    rk = [kw[0].copy(), kw[1].copy(), kw[2].copy(), kw[3].copy()]
    for i in range(4, rounds):
        tmp = ror16(rk[i - 1], 3) ^ rk[i - 3]
        tmp = tmp ^ ror16(tmp, 1)
        rk.append((c ^ Z0[(i - 4) % 62] ^ rk[i - 4] ^ tmp) & MASK16)
    for i in range(rounds):
        t = x
        x = (y ^ ((rol16(x, 1) & rol16(x, 8)) ^ rol16(x, 2)) ^ rk[i]) & MASK16
        y = t
    return x & MASK16, y & MASK16

ENC = {"speck": speck_enc, "simon": simon_enc}

def rand_words(n, rng):
    return [rng.integers(0, 65536, size=n, dtype=np.uint32) for _ in range(4)]

def delta32(x1, y1, x2, y2):
    return ((x1 ^ x2).astype(np.int64) << 16) | (y1 ^ y2).astype(np.int64)

def run_round(cipher, rounds, diff, n_train, n_test, rng):
    enc = ENC[cipher]
    dx, dy = np.uint32((diff >> 16) & 0xFFFF), np.uint32(diff & 0xFFFF)

    kw = rand_words(n_train, rng)
    px = rng.integers(0, 65536, size=n_train, dtype=np.uint32)
    py = rng.integers(0, 65536, size=n_train, dtype=np.uint32)
    ax, ay = enc(px.copy(), py.copy(), kw, rounds)
    bx, by = enc((px ^ dx) & MASK16, (py ^ dy) & MASK16, kw, rounds)
    train_delta = delta32(ax, ay, bx, by)
    support = np.unique(train_delta)

    half = n_test // 2
    kw = rand_words(half, rng)
    px = rng.integers(0, 65536, size=half, dtype=np.uint32)
    py = rng.integers(0, 65536, size=half, dtype=np.uint32)
    ax, ay = enc(px.copy(), py.copy(), kw, rounds)
    bx, by = enc((px ^ dx) & MASK16, (py ^ dy) & MASK16, kw, rounds)
    pos_delta = delta32(ax, ay, bx, by)

    kw = rand_words(half, rng)
    px = rng.integers(0, 65536, size=half, dtype=np.uint32)
    py = rng.integers(0, 65536, size=half, dtype=np.uint32)
    qx = rng.integers(0, 65536, size=half, dtype=np.uint32)
    qy = rng.integers(0, 65536, size=half, dtype=np.uint32)
    ax, ay = enc(px.copy(), py.copy(), kw, rounds)
    bx, by = enc(qx.copy(), qy.copy(), kw, rounds)
    neg_delta = delta32(ax, ay, bx, by)

    idx = np.searchsorted(support, pos_delta)
    pos_hit = (idx < support.size) & (support[np.clip(idx, 0, support.size - 1)] == pos_delta)
    idx = np.searchsorted(support, neg_delta)
    neg_hit = (idx < support.size) & (support[np.clip(idx, 0, support.size - 1)] == neg_delta)

    tpr = pos_hit.mean()
    fpr = neg_hit.mean()
    acc = 0.5 * (tpr + (1.0 - fpr))
    return acc, tpr, fpr, support.size

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cipher", choices=("speck", "simon"), default="speck")
    ap.add_argument("--rounds", nargs="+", type=int, default=[3, 4, 5, 6, 7])
    ap.add_argument("--diff", type=lambda s: int(s, 16), default=0x00400000)
    ap.add_argument("--train", type=int, default=4_000_000)
    ap.add_argument("--test", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    print(f"empirical DDT distinguisher  cipher={args.cipher}  diff={args.diff:08x}  "
          f"train={args.train}  test={args.test}")
    print(f"{'rounds':>6} {'DDT acc':>9} {'tpr':>7} {'fpr':>7} {'support':>10}")
    print("-" * 44)
    for r in args.rounds:
        t0 = time.perf_counter()
        acc, tpr, fpr, supp = run_round(args.cipher, r, args.diff, args.train,
                                        args.test, rng)
        print(f"{r:>6} {acc*100:>8.4f}% {tpr*100:>6.2f}% {fpr*100:>6.2f}% "
              f"{supp:>10} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
