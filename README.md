# Neural distinguishers across cipher design families: ARX, AND-RX and SPN

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25094279.svg)](https://doi.org/10.5281/zenodo.25094279)

A reproducible cryptanalysis and machine-learning study. I train a small neural
network to distinguish round-reduced block ciphers, following Aron Gohr's method
(*Improving Attacks on Round-Reduced Speck32/64 Using Deep Learning*, CRYPTO 2019):
a classifier learns to tell apart ciphertext pairs whose plaintexts differ by a
fixed value from pairs of independent random plaintexts, on a cipher reduced to a
few rounds.

I keep that methodology fixed and vary the design family of the primitive, so the
experiment measures how the nonlinear engine of the cipher (modular addition,
bitwise AND, or an S-box) changes how much round-reduced differential structure a
learner can read, and down to how many rounds.

| cipher        | block | key | rounds | family  | nonlinear source                 |
|---------------|-------|-----|--------|---------|----------------------------------|
| Speck32/64    | 32    | 64  | 22     | ARX     | modular addition (carry chain)   |
| Simon32/64    | 32    | 64  | 32     | AND-RX  | bitwise AND                      |
| Speck64/128   | 64    | 128 | 27     | ARX     | modular addition (carry chain)   |
| Simon64/128   | 64    | 128 | 44     | AND-RX  | bitwise AND                      |
| PRESENT-80    | 64    | 80  | 31     | SPN     | 4-bit S-box + bit permutation    |
| GIFT-64-128   | 64    | 128 | 28     | SPN     | 4-bit S-box + bit permutation    |

`--cipher` accepts `speck simon speck64 simon64 present gift64`. The research
program and its results are written up in `paper.md`; `key-recovery.md` covers the
attack.

Same chosen-difference setup, same per-bit baseline, same MLP, same controls:
three different ways of building confusion and diffusion.

> This is cryptanalysis of round-reduced ciphers on synthetic chosen-plaintext
> data. It does not encrypt or execute any payload, and distinguishing a
> round-reduced block cipher is **not** key recovery, decryption, malware
> detection, or an AV/EDR evaluation. See *Limits* below.

---

## The three round functions

Let `S^j` be left rotation by `j` on a 16-bit word, `+` addition mod 2^16,
`&` bitwise AND.

**Speck32/64**: words `(x, y)`, round key `k_i`, rotations `(7, 2)`:

```
x <- (S^-7 x  +  y) ^ k_i
y <-  S^2 y        ^ x
```

**Simon32/64**: words `(x, y)`, round key `k_i`,
`f(x) = (S^1 x & S^8 x) ^ S^2 x`:

```
(x, y) <- (y ^ f(x) ^ k_i,  x)
```

The *only* structural change from Speck is where nonlinearity comes from: an
AND of two rotations instead of the carry propagation of modular addition.
That is exactly the variable the comparison isolates.

**PRESENT-80**: 64-bit state, 31 rounds + post-whitening:

```
for i in 1..r:   state <- pLayer( sBox( state ^ K_i ) )
state <- state ^ K_{r+1}
```

A completely different world: a 4-bit S-box provides local nonlinearity and a
fixed bit permutation provides diffusion. No arithmetic at all.

All three are implemented twice, a C reference and a vectorized PyTorch
version, and both are checked against published test vectors and against each
other before any training data is generated.

## The distinguisher

Pick a fixed input difference `δ`. For each sample draw a fresh key and build
one of two classes:

- **class 1 (positive):** plaintext pair `(P, P ^ δ)`
- **class 0 (negative):** plaintext pair `(P, P')` with `P'` independent uniform

Encrypt both blocks of a pair under the *same* key for `r` rounds. The model
only ever sees the two ciphertexts (default) or their XOR (`--features xor`);
never the plaintext, the key, or the label. Splits are key-disjoint, so test
keys never appear in training.

Default differences (configurable with `--diff <hex>`):

- Speck / Simon: `δ = 0x00400000`  (single active bit, i.e. word pair `(0x0040, 0x0000)`)
- PRESENT:       `δ = 0x0000000000000007`  (one active S-box)

## The baseline I can understand

Before the network, estimate for each output-difference bit how often it is set
in each class (with add-one smoothing), treat the bits as independent Bernoulli
variables, and form a log-likelihood ratio. With equal priors, predict class 1
when the score is positive. This captures *independent per-bit* bias only; its
job is to tell whether the MLP learns anything beyond simple bit biases.

## The model

A plain MLP: `width -> 128 -ReLU-> 64 -ReLU-> 1 logit`, trained with
`BCEWithLogitsLoss`. Input width is `2 * block_bits` for the full pair, or
`block_bits` for `--features xor`. Model selection uses the lowest validation
loss; the test split is touched once, at the end.

## Controls (these are what make a result mean something)

- `--features xor` gives the MLP the *same* difference bits the baseline sees,
  isolating "nonlinear combinations" from "more information".
- `--shuffle-labels` permutes labels independently in all three splits *after*
  encryption. Chance-level accuracy here is the expected, healthy outcome;
  anything high signals leakage or a bug.
- `--seed 43 44 ...` repeats the whole experiment; report the spread, not a
  single lucky run.
- The full-round run (22 / 32 / 31) is itself a control: a score near 0.5 means
  this data + model + budget did not distinguish that setting. It is **not** a
  proof of security.

---

## Files

| file            | what it is                                             |
|-----------------|--------------------------------------------------------|
| `speck.c` `simon.c` | Speck32/64 and Simon32/64 references, with `selftest` |
| `speck64.c` `simon64.c` | Speck64/128 and Simon64/128 references            |
| `present.c` `gift64.c` | PRESENT-80 and GIFT-64-128 references (SPN)         |
| `ciphers.py`    | vectorized PyTorch ciphers + published-vector checks   |
| `train.py`      | cipher-agnostic distinguisher lab (`--cipher ...`)     |
| `plot.py`       | accuracy-vs-rounds figure (overlays several ciphers)   |
| `summarize.py`  | prints the ARX vs AND-RX vs SPN comparison table       |
| `key_recovery.py` | Gohr-style last-subkey recovery (Speck/Simon32/64)   |
| `key_recovery2.py` | two-stage recovery that resolves the MSB            |
| `ddt_baseline.py` | strong baseline: empirical DDT distinguisher (32-bit) |
| `aggregate_seeds.py` | mean ± std of accuracy across several seed runs      |
| `parse_seeds.py` | aggregates a multi-seed sweep log into `seed_summary.json` |
| `plot_seeds.py`  | the mean ± std figure with error bars (Figure 1)       |
| `entropy_analysis.py` | defensive: byte-statistical fingerprint vs rounds  |
| `controls.sh`   | runs the xor / shuffle / seed controls for one cipher  |
| `paper.md`      | the write-up (methods, results, key recovery, defence) |
| `key-recovery.md` | method and result for the key-recovery attack        |
| `explain.py`    | optional local-LLM (Ollama) commentary on the results  |
| `verify_np.py`  | numpy mirror that checks the vectorized logic vs C     |
| `run_all.sh`    | build + verify + train every cipher + figure + table   |
| `Makefile`      | builds the six C binaries                              |

## Requirements

Python **3.8+** (f-strings and the `@` matmul operator are used). On macOS the
bare `python` is often Python 2.7, so use `python3`, and build the venv with it.
Everything below assumes `python3`.

**Devices.** `--device cpu` works anywhere. `--device cuda` needs an NVIDIA GPU.
`--device mps` uses an Apple-silicon Mac's own GPU (M1/M2/M3…): the cipher and
its integer/bitwise ops stay on CPU (MPS lacks some int64 ops) and only the
network trains on the GPU. Example on a Mac:

```
python3 train.py --cipher simon --device mps --out run-simon
```

## Build and verify (no GPU needed)

```
make                      # builds the six C references (speck, simon, speck64, simon64, present, gift64)
./simon selftest          # Simon32/64: 65656877 -> c69be9bb
./present selftest        # PRESENT-80: 4/4 known-answer vectors
python3 verify_np.py       # vectorized logic == C, many rounds (numpy only)
```

## Run the experiment (GPU box)

Install a CUDA PyTorch wheel matching the machine's driver (example for CUDA
12.6; use the official selector for yours):

```
python3 -m venv .venv && . .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Re-confirm the vectorized cipher equals C on the box, then train each cipher:

```
python train.py --cipher simon   --device cuda --self-test --reference ./simon
python train.py --cipher speck   --device cuda --out results-speck
python train.py --cipher simon   --device cuda --out results-simon
python train.py --cipher present --device cuda --out results-present
```

A quick CPU smoke run (tiny, just checks the whole path):

```
python train.py --cipher simon --device cpu --rounds 2 32 \
  --train-size 8192 --val-size 1024 --test-size 2048 --epochs 3 \
  --batch-size 512 --out results-smoke
```

Then overlay the three ciphers on one figure and print the comparison table:

```
python plot.py results-speck/metrics.csv results-simon/metrics.csv \
  results-present/metrics.csv --out accuracy.png
python summarize.py results-speck/metrics.csv results-simon/metrics.csv \
  results-present/metrics.csv --markdown comparison.md
```

Or do the whole thing (build, self-tests, torch==C, all three ciphers, figure,
table) with one script, `cuda` on the GPU box, `mps` on Apple Silicon, `cpu` on a
plain laptop:

```
./run_all.sh mps            # or cuda / cpu; add train.py flags after it, e.g. ./run_all.sh mps --seed 42
```

Optional: a local LLM reads the numbers (needs Ollama running):

```
ollama pull qwen2.5-coder:7b
python explain.py results-simon
```

Each run writes `metadata.json` (arguments, versions, device, source digest),
`metrics.csv` (both methods, every round count), and one checkpoint per round
count. The output directory must be new, so a rerun can't silently overwrite.

## How to read it

For each cipher you get accuracy vs rounds for the baseline and the MLP. The
interesting reading is comparative:

- At how few rounds does each design fall to chance?
- Where does the MLP beat the per-bit baseline (i.e. there is *joint*-bit
  structure a linear bit model misses)? The hypothesis worth testing is that
  the AND of Simon and the S-box of PRESENT leave different amounts of such
  structure than Speck's carry chain, at matched rounds.
- Do the `--features xor` and `--shuffle-labels` controls behave (MLP ≈ baseline
  on equal inputs; both ≈ 0.5 on shuffled labels)?

## Limits (kept visible on purpose)

- Round-reduced only. Full-round scores near 0.5 describe this classifier and
  budget, not the security of the cipher.
- Keys are sampled per pair, so this does not describe an attack that collects
  many observations under one fixed target key.
- It never identifies an unknown cipher, recovers a key, or infers rounds from
  an arbitrary blob; it assumes chosen plaintext pairs.
- A tiny MLP; it does not reproduce the residual networks of the research paper.
- Block sizes differ (32 vs 64 bits), so cross-cipher accuracy is read per
  design, not as a single leaderboard number.

## References

- A. Gohr, *Improving Attacks on Round-Reduced Speck32/64 Using Deep Learning*, CRYPTO 2019 (IACR ePrint 2019/037).
- R. Beaulieu, D. Shors, J. Smith, S. Treatman-Clark, B. Weeks, L. Wingers, *The SIMON and SPECK Families of Lightweight Block Ciphers*, IACR ePrint 2013/404.
- A. Bogdanov et al., *PRESENT: An Ultra-Lightweight Block Cipher*, CHES 2007, LNCS 4727, pp. 450-466.

The full reference list, including prior neural-distinguisher work on Simon, PRESENT
and GIFT, is in `paper.md`. The experiment was inspired by a cocomelonc blog post
reproducing Gohr's distinguisher on Speck.

## Citation

If you use this code or the accompanying write-up, please cite it via its DOI:

```bibtex
@software{fresno_naumova_2026,
  author    = {Fresno Naumova, Beatriz},
  title     = {Neural distinguishers across cipher design families: {ARX}, {AND-RX} and {SPN}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25094279},
  url       = {https://doi.org/10.5281/zenodo.25094279}
}
```

For educational and research purposes.
