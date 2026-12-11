import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import torch
from torch import nn

from ciphers import get_cipher, int_to_bits

def raw_splits(cipher, sizes, seed):

    g = torch.Generator().manual_seed(seed)
    total = sum(sizes)
    bb, kb = cipher.block_bits, cipher.key_bits
    while True:
        keys = (torch.rand(total, kb, generator=g) < 0.5).to(torch.int64)

        chunks = []
        for start in range(0, kb, 32):
            sl = keys[:, start:start + 32]
            w = (sl * (1 << torch.arange(sl.shape[1], dtype=torch.int64))).sum(1)
            chunks.append(w)
        packed = torch.stack(chunks, dim=1)
        if torch.unique(packed, dim=0).shape[0] == total:
            break
    p = (torch.rand(total, bb, generator=g) < 0.5).to(torch.int64)
    independent = (torch.rand(total, bb, generator=g) < 0.5).to(torch.int64)
    splits, start = [], 0
    for size in sizes:
        labels = torch.cat((torch.zeros(size // 2), torch.ones(size // 2)))
        labels = labels[torch.randperm(size, generator=g)]
        sl = slice(start, start + size)
        splits.append((keys[sl], p[sl], independent[sl], labels))
        start += size
    return splits

def make_data(cipher, raw, rounds, gen_device, train_device, diff_int):

    key_bits, p, independent, labels = (v.to(gen_device) for v in raw)
    diff_bits = int_to_bits(diff_int, cipher.block_bits, gen_device).squeeze(0)
    pos = labels.bool().unsqueeze(1)
    q = torch.where(pos, p ^ diff_bits, independent)
    a = cipher.encrypt(p, key_bits, rounds)
    c = cipher.encrypt(q, key_bits, rounds)
    pair = torch.cat((a, c), dim=1).float()
    difference = (a ^ c).float()
    return (pair.to(train_device), difference.to(train_device), labels.to(train_device))

def fit_bit_baseline(difference, labels):
    p = []
    for value in (0, 1):
        subset = difference[labels == value]
        p.append((subset.sum(0) + 1) / (subset.shape[0] + 2))
    p0, p1 = p
    w = torch.log(p1 / p0) - torch.log((1 - p1) / (1 - p0))
    b = torch.log((1 - p1) / (1 - p0)).sum()
    return w, b

class TinyNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 128), nn.ReLU(),
                                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.layers(x).squeeze(1)

@torch.no_grad()
def predict(model, data, batch):
    model.eval()
    return torch.cat([model(x) for x in data.split(batch)])

def measure(logits, labels):
    predicted = logits >= 0
    truth = labels.bool()
    n = labels.numel()
    acc = (predicted == truth).float().mean().item()
    z = 1.959963984540054
    den = 1 + z * z / n
    center = (acc + z * z / (2 * n)) / den
    half = z * math.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / den
    return dict(accuracy=acc, ci_low=center - half, ci_high=center + half,
                tpr=predicted[truth].float().mean().item(),
                fpr=predicted[~truth].float().mean().item())

def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()

def run_round(args, cipher, raw, rounds, gen_device, train_device):
    synchronize(train_device)
    started = time.perf_counter()
    train, valid, test = [make_data(cipher, r, rounds, gen_device, train_device, args.diff)
                          for r in raw]
    synchronize(train_device)
    generation_seconds = time.perf_counter() - started
    torch.manual_seed(args.seed + rounds)
    if args.shuffle_labels:
        train, valid, test = [
            (pair, diff, labels[torch.randperm(labels.numel(), device=train_device)])
            for pair, diff, labels in (train, valid, test)]
    index = 0 if args.features == "pair" else 1
    x, y = train[index], train[2]

    w, b = fit_bit_baseline(train[1], y)
    baseline = measure(test[1] @ w + b, test[2])
    model = TinyNet(x.shape[1]).to(train_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss, best_state, best_epoch, best_acc = math.inf, None, 0, 0.0
    synchronize(train_device)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(y.numel(), device=train_device)
        total_loss = torch.zeros((), device=train_device)
        for ids in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * ids.numel()
        scores = predict(model, valid[index], args.batch_size)
        val_loss = loss_fn(scores, valid[2]).item()
        val_acc = measure(scores, valid[2])["accuracy"]
        if val_loss < best_loss:
            best_loss, best_epoch, best_acc = val_loss, epoch, val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[{cipher.name}] rounds={rounds:2d} epoch={epoch:2d} "
              f"loss={total_loss.item()/y.numel():.5f} val_loss={val_loss:.5f} "
              f"val_acc={val_acc:.4f}", flush=True)
    synchronize(train_device)
    training_seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    neural = measure(predict(model, test[index], args.batch_size), test[2])
    checkpoint = dict(state_dict=best_state, cipher=cipher.name, rounds=rounds,
                      features=args.features, input_width=x.shape[1], diff=args.diff,
                      seed=args.seed, best_epoch=best_epoch,
                      shuffle_labels=args.shuffle_labels,
                      baseline_w=w.detach().cpu(), baseline_b=b.detach().cpu())
    torch.save(checkpoint, args.out / f"{cipher.name}-rounds-{rounds}.pt")
    common = dict(cipher=cipher.name, rounds=rounds, seed=args.seed,
                  n_test=test[2].numel(), shuffled_labels=args.shuffle_labels,
                  generation_seconds=generation_seconds)
    rows = [dict(common, method="bit_baseline", features="xor", **baseline,
                 validation_accuracy="", best_epoch="",
                 parameters=cipher.block_bits + 1, training_seconds=""),
            dict(common, method="tiny_mlp", features=args.features, **neural,
                 validation_accuracy=best_acc, best_epoch=best_epoch,
                 parameters=sum(p.numel() for p in model.parameters()),
                 training_seconds=training_seconds)]
    print(f"[=^..^=] {cipher.name} rounds={rounds}: baseline={baseline['accuracy']:.4f}; "
          f"MLP={neural['accuracy']:.4f}; test keys={test[2].numel()}", flush=True)
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cipher",
                        choices=("speck", "simon", "speck64", "simon64", "present", "gift64"),
                        default="simon")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--reference", help="path to the matching compiled C binary")
    parser.add_argument("--rounds", nargs="+", type=int, default=None)
    parser.add_argument("--diff", type=lambda s: int(s, 16), default=None,
                        help="plaintext XOR difference as hex (default: per-cipher)")
    parser.add_argument("--features", choices=("pair", "xor"), default="pair")
    parser.add_argument("--shuffle-labels", action="store_true")
    parser.add_argument("--train-size", type=int, default=1048576)
    parser.add_argument("--val-size", type=int, default=65536)
    parser.add_argument("--test-size", type=int, default=262144)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    cipher = get_cipher(args.cipher)
    if args.diff is None:
        args.diff = cipher.default_diff
    if args.rounds is None:
        low = [r for r in (2, 3, 4, 5, 6, 7) if r < cipher.full_rounds]
        args.rounds = low + [cipher.full_rounds]
    sizes = [args.train_size, args.val_size, args.test_size]
    if any(n < 128 or n % 2 for n in sizes):
        parser.error("split sizes must be even and at least 128")
    if any(r < 1 or r > cipher.full_rounds for r in args.rounds) or \
            len(set(args.rounds)) != len(args.rounds):
        parser.error(f"round counts must be distinct integers in 1..{cipher.full_rounds}")
    if not (0 <= args.diff < (1 << cipher.block_bits)):
        parser.error(f"--diff must fit in {cipher.block_bits} bits")
    if min(args.epochs, args.batch_size, args.cpu_threads) < 1 or not 0 < args.lr < 1:
        parser.error("epochs, batch size and threads must be positive; 0 < lr < 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable: install a CUDA PyTorch wheel, or use --device cpu")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable: needs an Apple-silicon Mac and a recent PyTorch; "
                     "use --device cpu")
    torch.set_num_threads(args.cpu_threads)
    train_device = torch.device(args.device)

    gen_device = torch.device("cpu") if train_device.type == "mps" else train_device
    cipher.selftest(gen_device, args.reference)
    if args.self_test:
        return

    args.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(arguments={k: str(v) if isinstance(v, Path) else v
                               for k, v in vars(args).items()},
                    cipher=cipher.name, diff=f"{args.diff:x}",
                    python=platform.python_version(), torch=torch.__version__,
                    cuda=torch.version.cuda, platform=platform.platform(),
                    device=(torch.cuda.get_device_name(0) if train_device.type == "cuda"
                            else "Apple GPU (MPS)" if train_device.type == "mps" else "CPU"),
                    status="running", command=sys.argv,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    metadata_path = args.out / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[=^..^=] cipher={cipher.name} device={metadata['device']} "
          f"diff={args.diff:x}; preparing disjoint keys", flush=True)
    raw = raw_splits(cipher, sizes, args.seed)
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        writer = None
        for rounds in args.rounds:
            rows = run_round(args, cipher, raw, rounds, gen_device, train_device)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
    metadata["status"] = "complete"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[=^..^=] saved results to {args.out}", flush=True)

if __name__ == "__main__":
    main()
