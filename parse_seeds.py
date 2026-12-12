import re, statistics, json
txt = open('/mnt/user-data/uploads/d3046b54-attachment.txt', encoding='utf-8', errors='replace').read()
pat = re.compile(r'\]\s*(\w+) rounds=\s*(\d+): baseline=([\d.]+); MLP=([\d.]+)')
data = {}  # (cipher,round) -> {'base':[], 'mlp':[]}
for m in pat.finditer(txt):
    c, r, b, mlp = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))
    d = data.setdefault((c, r), {'base': [], 'mlp': []})
    d['base'].append(b); d['mlp'].append(mlp)
order = ['speck','speck64','simon','simon64','present','gift64']
full = {'speck':22,'speck64':27,'simon':32,'simon64':44,'present':31,'gift64':28}
out = {}
for c in order:
    rounds = sorted({r for (cc,r) in data if cc==c})
    out[c] = {}
    for r in rounds:
        d = data[(c,r)]
        n=len(d['mlp'])
        mm=statistics.mean(d['mlp'])*100
        ms=(statistics.stdev(d['mlp'])*100 if n>1 else 0)
        bm=statistics.mean(d['base'])*100
        bs=(statistics.stdev(d['base'])*100 if n>1 else 0)
        out[c][r]={'n':n,'mlp_mean':mm,'mlp_std':ms,'base_mean':bm,'base_std':bs}
json.dump(out, open('seed_summary.json','w'), indent=0)
# print a readable table for rounds 3-7 and full
print("cipher        n  " + "  ".join(f"r{r}" for r in [3,4,5,6,7]) + "   full")
for c in order:
    row=[f"{c:<12}"]
    n = out[c][3]['n']
    row.append(str(n))
    for r in [3,4,5,6,7]:
        e=out[c][r]; row.append(f"{e['mlp_mean']:.1f}±{e['mlp_std']:.1f}")
    fr=full[c]; e=out[c][fr]; row.append(f"{e['mlp_mean']:.1f}[{fr}]")
    print("  ".join(row))
print("\n== baseline (per-bit) mean across seeds, same rounds ==")
for c in order:
    row=[f"{c:<12}"]
    for r in [3,4,5,6,7]:
        e=out[c][r]; row.append(f"{e['base_mean']:.1f}")
    print("  ".join(row))
