import argparse
import math

import numpy as np
import torch

from ciphers import get_cipher, word_to_bits, bits_to_pyint, int_to_bits

ALPHABET = 16

def make_payload(nbytes, rng):
    vals = rng.integers(0, ALPHABET, size=nbytes, dtype=np.uint8)
    return (vals * (256 // ALPHABET)).astype(np.uint8)

def bytes_to_block_bits(data, block_bits, device):

    bpb = block_bits // 8
    n = (len(data) // bpb) * bpb
    blocks = data[:n].reshape(-1, bpb)
    bits = np.unpackbits(blocks, axis=1, bitorder="little")
    return torch.from_numpy(bits.astype(np.int64)).to(device)

def block_bits_to_bytes(bits):
    arr = bits.detach().to("cpu").numpy().astype(np.uint8)
    return np.packbits(arr, axis=1, bitorder="little").reshape(-1)

def encrypt_blob(cipher, data, key_int, rounds, device):
    pb = bytes_to_block_bits(data, cipher.block_bits, device)
    kb = int_to_bits(key_int, cipher.key_bits, device).expand(pb.shape[0], cipher.key_bits)
    cb = cipher.encrypt(pb, kb, rounds)
    return block_bits_to_bytes(cb)

def entropy(data):
    counts = np.bincount(data, minlength=256).astype(np.float64)
    p = counts / counts.sum()
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())

def chi_square(data):
    counts = np.bincount(data, minlength=256).astype(np.float64)
    expected = counts.sum() / 256.0
    return float(((counts - expected) ** 2 / expected).sum())

def histogram(data):
    c = np.bincount(data, minlength=256).astype(np.float64)
    return c / max(1.0, c.sum())

def detectability(pos_hists, neg_hists, device):

    x = torch.tensor(np.vstack([pos_hists, neg_hists]), dtype=torch.float32, device=device)
    y = torch.tensor([1.0] * len(pos_hists) + [0.0] * len(neg_hists), device=device)
    g = torch.Generator(device="cpu").manual_seed(0)
    perm = torch.randperm(len(y), generator=g).to(device)
    x, y = x[perm], y[perm]
    cut = int(0.7 * len(y))
    xtr, ytr, xte, yte = x[:cut], y[:cut], x[cut:], y[cut:]
    model = torch.nn.Linear(256, 1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(300):
        opt.zero_grad()
        loss = loss_fn(model(xtr).squeeze(1), ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (model(xte).squeeze(1) >= 0).float()
        return (pred == yte).float().mean().item()

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cipher", default="present",
                    choices=("speck", "simon", "speck64", "simon64", "present"))
    ap.add_argument("--rounds", nargs="+", type=int, default=None)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--blob-bytes", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    args = ap.parse_args()

    cipher = get_cipher(args.cipher)
    gen_device = torch.device("cpu") if args.device == "mps" else torch.device(args.device)
    clf_device = torch.device(args.device)
    if args.rounds is None:
        low = [r for r in (1, 2, 3, 4, 5, 6) if r < cipher.full_rounds]
        args.rounds = low + [cipher.full_rounds]
    rng = np.random.default_rng(args.seed)

    raw = make_payload(args.blob_bytes, rng)
    rand = rng.integers(0, 256, size=args.blob_bytes, dtype=np.uint8)
    print(f"cipher={cipher.name}  payload~{entropy(raw):.3f} bits/byte  "
          f"random~{entropy(rand):.3f} bits/byte  ({args.samples} samples each)\n")
    print(f"{'rounds':>6} {'entropy':>9} {'chi2':>12} {'detectability':>14}")
    print("-" * 44)

    neg = np.vstack([histogram(rng.integers(0, 256, size=args.blob_bytes, dtype=np.uint8))
                     for _ in range(args.samples)])

    for rounds in args.rounds:
        hists, ents, chis = [], [], []
        for _ in range(args.samples):
            payload = make_payload(args.blob_bytes, rng)
            key = rng.integers(0, 1 << min(63, cipher.key_bits))
            key = int(key) & ((1 << cipher.key_bits) - 1)
            out = encrypt_blob(cipher, payload, key, rounds, gen_device)
            hists.append(histogram(out))
            ents.append(entropy(out))
            chis.append(chi_square(out))
        det = detectability(np.vstack(hists), neg, clf_device)
        print(f"{rounds:>6} {np.mean(ents):>9.4f} {np.mean(chis):>12.1f} "
              f"{det:>13.3f}{'  <- fingerprint' if det > 0.60 else ''}")

    print("\nReading: entropy -> 8.0 and detectability -> 0.5 means the output is "
          "indistinguishable\nfrom random by byte statistics. A detectability above "
          "~0.5 at low rounds is the\nfingerprint of incomplete diffusion; it "
          "vanishes once the cipher mixes enough,\nwhich is exactly where entropy-"
          "threshold detection stops working.")

if __name__ == "__main__":
    main()
