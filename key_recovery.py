import argparse
import time

import torch

from ciphers import (get_cipher, word_to_bits, rol16, ror16, _Z0,
                     _speck_core, _simon_core)

MASK16 = 0xFFFF

def speck_round_keys(key_words, rounds):
    k = key_words[0].clone()
    l = [key_words[1].clone(), key_words[2].clone(), key_words[3].clone()]
    rk = [k.clone()]
    for i in range(rounds - 1):
        new_l = ((ror16(l[i], 7) + k) & MASK16) ^ i
        l.append(new_l)
        k = rol16(k, 2) ^ new_l
        rk.append(k.clone())
    return rk

def simon_round_keys(key_words, rounds):
    c = 0xFFFC
    rk = [key_words[0].clone(), key_words[1].clone(),
          key_words[2].clone(), key_words[3].clone()]
    for i in range(4, rounds):
        tmp = ror16(rk[i - 1], 3) ^ rk[i - 3]
        tmp = tmp ^ ror16(tmp, 1)
        rk.append((c ^ _Z0[(i - 4) % 62] ^ rk[i - 4] ^ tmp) & MASK16)
    return rk[:rounds]

def speck_peel(x2, y2, k):

    y = ror16(y2 ^ x2, 2)
    x = rol16(((x2 ^ k) - y) & MASK16, 7)
    return x & MASK16, y & MASK16

def simon_f(x):
    return ((rol16(x, 1) & rol16(x, 8)) ^ rol16(x, 2)) & MASK16

def simon_peel(x2, y2, k):

    x = y2
    y = (x2 ^ simon_f(y2) ^ k) & MASK16
    return x & MASK16, y & MASK16

SCHEDULES = {"speck": speck_round_keys, "simon": simon_round_keys}
PEELERS = {"speck": speck_peel, "simon": simon_peel}

class TinyNet(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(width, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))

    def forward(self, x):
        return self.layers(x).squeeze(1)

def load_distinguisher(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TinyNet(ckpt["input_width"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cipher", choices=("speck", "simon"), default="speck")
    ap.add_argument("--checkpoint", required=True, help="distinguisher .pt from train.py")
    ap.add_argument("--dist-rounds", type=int, required=True,
                    help="rounds the distinguisher was trained on (attack targets +1)")
    ap.add_argument("--pairs", type=int, default=2000, help="chosen-plaintext pairs")
    ap.add_argument("--diff", type=lambda s: int(s, 16), default=0x00400000)
    ap.add_argument("--chunk", type=int, default=512, help="candidate keys per batch")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    gen = torch.device("cpu") if device.type == "mps" else device
    cipher = get_cipher(args.cipher)
    attack_rounds = args.dist_rounds + 1
    model, ckpt = load_distinguisher(args.checkpoint, device)
    if ckpt.get("features") != "pair":
        raise SystemExit("this attack expects a --features pair distinguisher")
    peel = PEELERS[args.cipher]

    g = torch.Generator().manual_seed(args.seed)

    key_words = [torch.randint(0, 65536, (1,), generator=g) for _ in range(4)]
    true_rk = SCHEDULES[args.cipher]([k for k in key_words], attack_rounds)
    true_last = int(true_rk[-1].item())

    dx = (args.diff >> 16) & MASK16
    dy = args.diff & MASK16
    px = torch.randint(0, 65536, (args.pairs,), generator=g)
    py = torch.randint(0, 65536, (args.pairs,), generator=g)
    qx, qy = px ^ dx, py ^ dy
    kw = [k.expand(args.pairs) for k in key_words]
    core = _speck_core if cipher.family == "speck" else _simon_core
    ax, ay = core(px.clone(), py.clone(), kw, attack_rounds, cipher._P)
    bx, by = core(qx.clone(), qy.clone(), kw, attack_rounds, cipher._P)
    ax, ay, bx, by = (t.to(device) for t in (ax, ay, bx, by))

    started = time.perf_counter()
    scores = torch.empty(65536, device=device)
    cand = torch.arange(65536, device=device)
    for s in range(0, 65536, args.chunk):
        kc = cand[s:s + args.chunk].unsqueeze(1)
        a_x, a_y = peel(ax.unsqueeze(0), ay.unsqueeze(0), kc)
        b_x, b_y = peel(bx.unsqueeze(0), by.unsqueeze(0), kc)
        C = kc.shape[0]
        flat = lambda w: w.expand(C, args.pairs).reshape(C * args.pairs)
        bits = torch.cat([word_to_bits(flat(a_y), 16), word_to_bits(flat(a_x), 16),
                          word_to_bits(flat(b_y), 16), word_to_bits(flat(b_x), 16)], dim=1).float()
        with torch.no_grad():
            logit = model(bits).reshape(C, args.pairs)
        scores[s:s + C] = logit.sum(dim=1)
    elapsed = time.perf_counter() - started

    ranking = torch.argsort(scores, descending=True)
    rank_of_true = int((ranking == true_last).nonzero().item())
    top = ranking[:5].tolist()
    print(f"[=^..^=] {args.cipher}: distinguisher {args.dist_rounds}r -> attacking "
          f"{attack_rounds}r, {args.pairs} pairs, {elapsed:.1f}s")
    print(f"  true last subkey : 0x{true_last:04x}")
    print(f"  recovered (top-1): 0x{top[0]:04x}  {'<-- CORRECT' if top[0]==true_last else '(wrong)'}")
    print(f"  rank of true key : {rank_of_true}  (0 = best of 65536)")
    print(f"  top-5 candidates : {', '.join('0x%04x' % k for k in top)}")
    print(f"  score(true)={scores[true_last]:.1f}  "
          f"max={scores.max():.1f}  mean={scores.mean():.1f}")

if __name__ == "__main__":
    main()
