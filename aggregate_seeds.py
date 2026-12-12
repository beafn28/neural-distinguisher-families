import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--markdown", type=Path)
    args = ap.parse_args()

    acc = defaultdict(list)
    for path in args.csv:
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                key = (r["cipher"], int(r["rounds"]), r["method"])
                acc[key].append(float(r["accuracy"]))

    rows = []
    for (cipher, rounds, method), vals in sorted(acc.items()):
        n = len(vals)
        mean = sum(vals) / n
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / n) if n > 1 else 0.0
        rows.append((cipher, rounds, method, mean, std, n))

    header = f"{'cipher':<9} {'rounds':>6} {'method':<13} {'mean%':>9} {'std%':>7} {'seeds':>6}"
    print(header)
    print("-" * len(header))
    for cipher, rounds, method, mean, std, n in rows:
        print(f"{cipher:<9} {rounds:>6} {method:<13} {mean*100:>8.4f}% "
              f"{std*100:>6.4f}% {n:>6}")

    if args.markdown:
        lines = ["| cipher | rounds | method | mean % | std % | seeds |",
                 "|---|---:|---|---:|---:|---:|"]
        for cipher, rounds, method, mean, std, n in rows:
            lines.append(f"| {cipher} | {rounds} | {method} | {mean*100:.4f} | "
                         f"{std*100:.4f} | {n} |")
        args.markdown.write_text("\n".join(lines) + "\n")
        print(f"\n[=^..^=] wrote {args.markdown}")

if __name__ == "__main__":
    main()
