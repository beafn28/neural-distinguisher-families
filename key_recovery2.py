import argparse
import time

import torch

from ciphers import get_cipher, word_to_bits, _speck_core, _simon_core
from key_recovery import SCHEDULES, PEELERS, load_distinguisher

MASK16 = 0xFFFF

def pair_bits(ax, ay, bx, by, kc, peel):

    C = kc.shape[0]
    a_x, a_y = peel(ax.unsqueeze(0), ay.unsqueeze(0), kc)
    b_x, b_y = peel(bx.unsqueeze(0), by.unsqueeze(0), kc)
    N = ax.shape[0]
    flat = lambda w: w.expand(C, N).reshape(C * N)
    bits = torch.cat([word_to_bits(flat(a_y), 16), word_to_bits(flat(a_x), 16),
                      word_to_bits(flat(b_y), 16), word_to_bits(flat(b_x), 16)], dim=1).float()
    return bits, C, N

@torch.no_grad()
def rank_subkey(model, ax, ay, bx, by, peel, device, chunk):
    scores = torch.empty(65536, device=device)
    cand = torch.arange(65536, device=device)
    for s in range(0, 65536, chunk):
        kc = cand[s:s + chunk].unsqueeze(1)
        bits, C, N = pair_bits(ax, ay, bx, by, kc, peel)
        scores[s:s + C] = model(bits).reshape(C, N).sum(dim=1)
    return scores

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cipher", choices=("speck", "simon"), default="speck")
    ap.add_argument("--checkpoint", required=True, help="r-round distinguisher (stage 1)")
    ap.add_argument("--checkpoint2", required=True, help="(r-1)-round distinguisher (stage 2)")
    ap.add_argument("--dist-rounds", type=int, required=True, help="r (attack targets r+1)")
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--topk", type=int, default=2, help="stage-1 candidates kept for stage 2")
    ap.add_argument("--diff", type=lambda s: int(s, 16), default=0x00400000)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    cipher = get_cipher(args.cipher)
    attack_rounds = args.dist_rounds + 1
    model1, _ = load_distinguisher(args.checkpoint, device)
    model2, _ = load_distinguisher(args.checkpoint2, device)
    peel = PEELERS[args.cipher]
    core = _speck_core if cipher.family == "speck" else _simon_core

    g = torch.Generator().manual_seed(args.seed)
    key_words = [torch.randint(0, 65536, (1,), generator=g) for _ in range(4)]
    true_last = int(SCHEDULES[args.cipher](list(key_words), attack_rounds)[-1].item())

    dx, dy = (args.diff >> 16) & MASK16, args.diff & MASK16
    px = torch.randint(0, 65536, (args.pairs,), generator=g)
    py = torch.randint(0, 65536, (args.pairs,), generator=g)
    kw = [k.expand(args.pairs) for k in key_words]
    ax, ay = core(px.clone(), py.clone(), kw, attack_rounds, cipher._P)
    bx, by = core((px ^ dx).clone(), (py ^ dy).clone(), kw, attack_rounds, cipher._P)
    ax, ay, bx, by = (t.to(device) for t in (ax, ay, bx, by))

    started = time.perf_counter()
    stage1 = rank_subkey(model1, ax, ay, bx, by, peel, device, args.chunk)
    top = torch.argsort(stage1, descending=True)[:args.topk].tolist()

    stage2 = {}
    for k1 in top:
        kk = torch.tensor([[k1]], device=device)
        a_x, a_y = peel(ax.unsqueeze(0), ay.unsqueeze(0), kk)
        b_x, b_y = peel(bx.unsqueeze(0), by.unsqueeze(0), kk)
        a_x, a_y, b_x, b_y = (t.squeeze(0) for t in (a_x, a_y, b_x, b_y))
        s2 = rank_subkey(model2, a_x, a_y, b_x, b_y, peel, device, args.chunk)
        stage2[k1] = float(s2.max())
    elapsed = time.perf_counter() - started

    best = max(stage2, key=stage2.get)
    s1_rank = int((torch.argsort(stage1, descending=True) == true_last).nonzero().item())
    print(f"[=^..^=] two-stage {args.cipher}: dist {args.dist_rounds}r + {args.dist_rounds-1}r, "
          f"attacking {attack_rounds}r, {args.pairs} pairs, top-{args.topk}, {elapsed:.1f}s")
    print(f"  true last subkey      : 0x{true_last:04x}")
    print(f"  stage-1 rank of true  : {s1_rank}  (localises to low 15 bits)")
    print(f"  stage-1 candidates    : {', '.join('0x%04x' % k for k in top)}")
    print(f"  stage-2 scores        : " +
          ", ".join(f"0x{k:04x}={stage2[k]:.1f}" for k in top))
    print(f"  stage-2 pick          : 0x{best:04x}  "
          f"{'<-- CORRECT (MSB resolved)' if best == true_last else '(wrong)'}")

if __name__ == "__main__":
    main()
