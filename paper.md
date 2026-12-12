# Learned distinguishers across cipher design families: ARX, AND-RX and SPN

## Abstract

I reproduce the round-reduced neural distinguisher of Gohr [1] and hold its
methodology fixed while varying the design family of the primitive, across two
block sizes: Speck (ARX) and Simon (AND-RX) at 32 and 64 bits, and PRESENT and
GIFT (SPN) at 64 bits. For each primitive I measure, as a function of the round
count, how well a per-output-bit Bernoulli baseline and a small multilayer
perceptron separate chosen-difference ciphertext pairs from an independent-input
control, on keys unseen in training. Under an equal-information comparison, with
the network restricted to the same output-difference bits as the baseline, the
network extracts substantial joint-bit structure the linear model misses in every
family (gains of 10 to 21 points in the mid-round regime), so the higher-order
differential structure a learner exploits is a general property of these
round-reduced primitives rather than specific to a design. Against the stronger
empirical differential-distribution (DDT) baseline, feasible at 32-bit block size,
the same small network also wins from four rounds onward at a matched or smaller
data budget, by generalizing where the table memorizes. The family instead governs
per-round diffusion, with AND-RX the slowest. I then use the trained distinguisher
as an oracle to recover the last round key of an additional round of Speck32/64,
including the second stage that fixes the most-significant bit a one-round peel
leaves open, and I measure the byte-level statistical fingerprint each primitive
leaves on a low-entropy payload as a function of diffusion. All cipher
implementations are verified against published test vectors, and the vectorized
implementations used for the experiments are checked against independent C
references before use.

## Contributions

- A single verified, dependency-light codebase that runs one neural-distinguisher
  pipeline across six ciphers in three design families (ARX, AND-RX, SPN) and two
  block sizes, on commodity hardware; every cipher is checked against published
  test vectors and the vectorized path against an independent C reference.
- An equal-information comparison, with the network and the baseline restricted to
  the same output-difference bits, showing the learned distinguisher extracts
  joint-bit structure the linear per-bit model misses, uniformly across families.
- A matched-data-budget empirical-DDT baseline at 32-bit block size: the small
  network beats the optimal difference-only table from four rounds on, by
  generalizing where the table memorizes.
- A two-stage key recovery that resolves the most-significant-bit ambiguity a
  one-round peel leaves open for ARX ciphers.
- A defensive reading that ties round-reduced diffusion to the failure of
  byte-entropy detection of encrypted payloads.

This is a reproduction and systematization, not a new attack; see Section 7.

The code and this write-up are available at
<https://github.com/beafn28/neural-distinguisher-families>.

## 1. Experimental setup

### 1.1 Distinguisher

Fix an input difference `δ`. Each sample draws a fresh key and forms one of two
classes: a positive pair `(P, P ⊕ δ)`, or a negative pair `(P, P')` with `P'`
independent and uniform. Both blocks of a pair are encrypted under the same key
for `r` rounds. The classifier observes only the two ciphertexts (feature set
`pair`) or their XOR (`xor`); it never sees the plaintext, the key or the label.
Train, validation and test splits are disjoint in the key, so no test key is seen
during training. Classes are balanced, so accuracy equals balanced accuracy.

### 1.2 Baseline

For each output-difference bit I estimate its set-probability in each class with
add-one smoothing, treat the bits as independent Bernoulli variables, and form the
log-likelihood ratio. With equal priors this is a linear score on the difference
bits. The baseline captures only independent per-bit bias; its role is to isolate
how much a nonlinear model adds beyond simple bit statistics.

### 1.3 Model

A multilayer perceptron, `width → 128 → 64 → 1` with ReLU activations, trained
under binary cross-entropy. The input width is `2·block` for the full pair or
`block` for XOR features. Model selection uses the epoch of lowest validation
loss; the test split is evaluated once.

### 1.4 Controls

Three controls support the claims. First, restricting the MLP to the difference
bits (`xor` features) matches its inputs to the baseline, so any remaining gain is
attributable to joint-bit structure rather than extra information. Second,
permuting labels independently in all three splits after encryption must drive
both methods to chance; a departure indicates leakage. Third, repeating with
independent seeds reports run-to-run spread, which a single model's confidence
interval does not describe. The full-round configuration is itself a control: a
score at chance means this data, model and budget did not distinguish that
setting, which is not a security proof.

## 2. Primitives

| cipher      | block | key | rounds | family  | nonlinearity              | test vector |
|-------------|------:|----:|-------:|---------|---------------------------|-------------|
| Speck32/64  | 32    | 64  | 22     | ARX     | modular addition          | verified    |
| Simon32/64  | 32    | 64  | 32     | AND-RX  | bitwise AND               | verified    |
| Speck64/128 | 64    | 128 | 27     | ARX     | modular addition          | verified    |
| Simon64/128 | 64    | 128 | 44     | AND-RX  | bitwise AND               | verified    |
| PRESENT-80  | 64    | 80  | 31     | SPN     | 4-bit S-box + bit perm.   | verified    |
| GIFT-64-128 | 64    | 128 | 28     | SPN     | 4-bit S-box + bit perm.   | verified    |

Each cipher is implemented as a C reference checked against its published
known-answer vector, and as a vectorized implementation checked against the C
reference over random keys and inputs at several round counts. The 32-bit Speck
and Simon use rotation offsets `(7,2)` and `(1,8,2)`; the 64-bit variants use
`(8,3)` and `(1,8,2)` with sequence `z3`. PRESENT is the standard 31-round SPN
with a post-whitening key addition.

## 3. Distinguishing results

Measured on an Apple M1 GPU over three seeds (42, 43, 44), 2^20 training and 2^18
held-out pairs per round count, 15 epochs; the table reports the mean and standard
deviation across the three seeds. I report the equal-information setting: the MLP and the
per-bit baseline see the same output-difference bits (`--features xor`), so any gap
between them isolates nonlinear, joint-bit structure rather than a difference in
inputs. Giving the MLP the full ciphertext pair instead is strictly weaker, since
the network does not reliably reconstruct the difference from the raw pair
(PRESENT at 5 rounds reaches 81.2% on the difference bits but only 69.7% on the
pair), so the difference is the right representation and the right basis for
comparison against the baseline.

MLP held-out accuracy (%) by rounds, equal-information features, mean ± standard
deviation over seeds 42 to 44; full round count in brackets. Entries near 50 are
chance.

| cipher | 3 | 4 | 5 | 6 | 7 | full |
|--------|---:|---:|---:|---:|---:|---:|
| Speck32/64  (ARX)    | 100.0 ± 0.0 | 97.5 ± 0.0 | 87.7 ± 0.0 | 69.8 ± 0.3 | 53.3 ± 0.1 | 50.0 [22] |
| Speck64/128 (ARX)    | 100.0 ± 0.0 | 97.8 ± 0.0 | 82.7 ± 0.1 | 58.2 ± 0.2 | 49.9 ± 0.0 | 50.0 [27] |
| Simon32/64  (AND-RX) | 100.0 ± 0.0 | 100.0 ± 0.0 | 97.4 ± 0.1 | 79.4 ± 0.1 | 63.1 ± 0.2 | 50.0 [32] |
| Simon64/128 (AND-RX) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.8 ± 0.0 | 50.0 [44] |
| PRESENT-80  (SPN)    | 100.0 ± 0.0 | 97.1 ± 0.1 | 81.2 ± 0.2 | 64.2 ± 0.1 | 53.5 ± 0.1 | 50.0 [31] |
| GIFT-64-128 (SPN)    | 100.0 ± 0.0 | 95.1 ± 0.1 | 72.0 ± 0.2 | 54.9 ± 0.1 | 50.0 ± 0.1 | 50.0 [28] |

![Learned distinguisher accuracy by cipher family](accuracy.png)

**Figure 1.** Held-out accuracy of the tiny MLP (solid, with error bars) and the
per-bit baseline (dashed) versus rounds, grouped by family (ARX in blue, AND-RX in
green, SPN in orange and red), on a logarithmic round axis; the dotted line is
balanced chance. Both curves use the same equal-information (xor) features as Table
2, averaged over seeds 42 to 44, so the figure and the table report the identical
quantity; the error bars are the standard deviation over the three seeds and are at
most 0.3 points, so they are barely visible. Every family reaches chance at full
rounds; AND-RX (Simon) is the slowest to diffuse, with Simon64/128 still near
perfect at 7 of its 44 rounds. The MLP margin over the baseline is visible for all
three families.

Three findings. First, every primitive reaches chance at full rounds, a clean
negative control for all six.

Second, at matched block size the design family governs per-round diffusion, and
AND-RX diffuses the slowest. Block size, total round count and family all differ
across the six primitives, so round counts are compared only within a fixed block
size, never across. The four 64-bit ciphers share a block size and are therefore
directly comparable: Simon64/128 (AND-RX) is still at 99.8% after 7 rounds, whereas
Speck64/128 (ARX), PRESENT and GIFT (SPN) reach or approach chance by 6 to 7 rounds.
The two 32-bit ciphers corroborate the ARX-versus-AND-RX ordering, with Simon32/64
distinguishable at 7 rounds (63.1%) where Speck32/64 is near chance (53.3%). That
Simon64/128 survives 7 of its 44 rounds is not by itself a cross-family statement,
since its larger block and longer key schedule are confounds; the family claim is
the within-block-size comparison, not the raw round count.

Third, a small nonlinear network reads substantial joint-bit structure that the
linear per-bit baseline misses, and this holds across all three families. Wherever
the baseline sits between roughly 60% and 95%, that is, enough rounds that per-bit
bias has weakened but the difference is not yet random, the MLP gains 10 to 21
points over it on the same bits: Speck64/128 +21.0 at 5 rounds, GIFT-64 +14.9 at
4, Speck32/64 +13.1 at 5, Simon32/64 +13.3 at 6, PRESENT +11.2 at 5. The gain
disappears only by saturation (the baseline is already near 100%, as for
Simon64/128 through 7 rounds) or by exhaustion (the baseline is at chance, at full
rounds). The SPN ciphers are not an exception: PRESENT and GIFT both show large
mid-round gains, so the higher-order structure a learner exploits beyond
independent bit statistics is a general property of these round-reduced
primitives, not specific to ARX. An earlier comparison that fed the MLP the full
pair while the baseline saw only the difference understated this effect; matching
the inputs is what makes the gain a statement about nonlinearity.

Controls. Shuffling labels independently in all three splits drives both methods to
chance (Simon at 2 and 5 rounds within 0.002 of 0.50), ruling out leakage. The full
round count is itself a negative control: all six ciphers sit at chance in the last
column of Table 2. Because the table reports the mean and standard deviation over
three seeds, the stability is visible directly: the standard deviation is at most
0.3 points at every round, so the ranking and the mid-round gains are properties of
the ciphers, not single-run artifacts.

### 3.1 A strong baseline: the empirical differential distribution

The per-bit baseline is deliberately weak. The principled strong baseline, and the
optimal distinguisher that uses only the output difference, is the full difference
distribution. I estimate the key-averaged r-round output-difference distribution
for the input difference and apply the plug-in Neyman-Pearson test against the
uniform (random-pair) alternative: a pair is called positive if and only if its
output difference lies in the estimated support. This is feasible at 32-bit block
size; the 64-bit ciphers have a 2^64 difference space and are out of reach for a
dense estimate.

At a matched data budget, with the DDT estimated from the same 2^20 ≈ 1.05·10^6
pairs the network trains on, the small MLP beats this strong baseline from four
rounds onward, and the gap widens with rounds:

| cipher | method | 4 | 5 | 6 | 7 |
|--------|--------|---:|---:|---:|---:|
| Speck32/64 | empirical DDT (2^20) | 88.3 | 61.4 | 50.4 | 50.0 |
| Speck32/64 | MLP (xor, 2^20)      | 97.5 | 87.7 | 69.8 | 53.3 |
| Simon32/64 | empirical DDT (2^20) | 97.1 | 62.4 | 51.0 | 50.0 |
| Simon32/64 | MLP (xor, 2^20)      | 100.0 | 97.4 | 79.4 | 63.1 |

The margin is large and grows: at 5 rounds the MLP leads the DDT by 26 points on
Speck (87.7 vs 61.4) and 35 on Simon (97.4 vs 62.4). Giving the DDT four times the
data (4·10^6 pairs) narrows but does not close the gap; it reaches only 68.4%
(Speck) and 71.7% (Simon) at 5 rounds, still far behind the network trained on a
quarter of that.

The reason is generalization. The empirical DDT is a lookup table: a positive test
pair whose exact output difference was not seen in training is missed, and as the
distribution spreads with rounds the support saturates at essentially the training
size (Speck: 3.2·10^5 distinct differences at 4 rounds, 1.04·10^6, that is almost
every training pair unique, by 6 rounds), so the true-positive rate of the table
collapses (Speck 22.9% at 5 rounds, 0.8% at 6) while its false-positive rate stays
near zero. The network instead learns which differences are probable and
classifies unseen ones correctly. This reproduces the observation of Gohr [1],
that a learned distinguisher exceeds the difference-distribution table, now across
the ARX and AND-RX families and against the optimal difference-only baseline rather
than the weak per-bit one.

An infinite-sample DDT is the information-theoretic optimum for a difference-only
distinguisher, but it is unestimable once the distribution approaches uniform,
which is exactly the regime where the generalization of the network carries the
signal. The matched-budget comparison is therefore the fair and operationally
meaningful one: given the same data, the learner wins.

## 4. Key recovery

A distinguisher trained on `r` rounds is used as an oracle to recover the last
round key of an `(r+1)`-round encryption. For a fixed key, `N` chosen-plaintext
pairs with difference `δ` are encrypted for `r+1` rounds. For each of the 2^16
candidate last subkeys, the final round of both ciphertexts is inverted and the
distinguisher scores the result; the candidate score is the summed logit over the
pair set. The correct subkey undoes the final round, placing the pairs in the
positive class, and maximises the score.

With a 4-round Speck32/64 distinguisher attacking 5 rounds and `N = 2000` pairs,
the true subkey `0xac3d` is ranked second of 65536; the top candidate differs from
it only in bit 15, and the five highest-scoring candidates lie within two bits of
the true key, with scores an order of magnitude above the mean. The residual
ambiguity is the most significant bit: modular addition produces no carry out of
its top bit, so a single-round peel cannot constrain it.

A second stage resolves that bit. The top stage-1 candidates are the real key and
its MSB-flipped twin; for each, I peel the final round and rank the second-last
subkey with an `(r-1)`-round distinguisher, keeping its best score. Only the
correct candidate turns the data back into genuine `r`-round pairs, so a
high-scoring second-last subkey exists only under it, and the MSB is fixed by the
stage-2 score. The round of Simon is AND, rotation and XOR, and has no such
ambiguity.

## 5. Defensive fingerprint

A crypter hides a low-entropy payload by encrypting it; entropy-threshold detection
assumes the result is indistinguishable from uniform random bytes. I test this
against diffusion. A structured payload (about 4.0 bits/byte) is encrypted in ECB
under random keys for `r` rounds, and I measure the output entropy and whether a
linear classifier separates the output from true random bytes using the 256-bin
byte histogram alone.

For PRESENT (about 2048-byte blobs, 200 samples): at 1 round the output is 6.58
bits/byte with detectability 0.73; at 2 rounds, 7.81 bits/byte and 0.73; at 3
rounds, 0.59; at 4 rounds, 0.51; at full rounds, 0.48. The fingerprint of
incomplete diffusion is strong at low rounds and gone by roughly four rounds, after
which byte-statistical detection is at chance. The defensive consequence is direct:
against a fully diffused cipher an entropy threshold carries no signal, and
detection must rely on structural or behavioural features rather than byte
statistics.

## 6. Limitations

Each cipher uses one fixed, low-weight input difference, not an optimised one;
dedicated input differences are known to raise accuracy and to extend the number of
distinguishable rounds (Lu et al. [3]; the DBitNet pipeline of Bellini, Gérault et
al. [9] automates the search), so the per-cipher numbers here are lower bounds on
what a tuned difference would give, and the code exposes `--diff` to test
sensitivity. Searching for optimised input differences and the neutral-bit sets
that would push the distinguishers to more rounds is left as future work; the sweep
already exposes the hooks for it. Keys are sampled per pair, so the setup does not describe an attack
that fixes one target key across many observations. Block sizes differ (32 versus
64 bits), so accuracies are read within a design, not as a single ranking. The
classifier is a small MLP and does not reproduce the residual networks of the
original work. The key-recovery step is the single-round core plus one
MSB-resolving stage, without the neutral-bit search needed to reach many more
rounds. The SPN family is covered by PRESENT and GIFT, both verified against
published vectors. Ascon is left as future work: it is a sponge permutation rather
than a keyed block cipher, so it does not fit the per-pair-key chosen-plaintext
framework used here and needs a keyless permutation-distinguisher setup instead.

## 7. Related work and positioning

Neural differential cryptanalysis began with Gohr [1], who trained a residual
network to distinguish round-reduced Speck32/64, showed it surpasses the
differential-distribution-table (DDT) distinguisher, and used it inside an 11- to
12-round key recovery. The approach has since been applied widely, and the present
work overlaps substantially with that literature; I state my scope honestly.

Interpretation and the net-versus-DDT question. Benamira, Gérault, Peyrin and Tan
[2] showed the distinguisher of Gohr essentially learns the differential
distribution of the last rounds and built a pure, non-neural distinguisher of
comparable accuracy; Băcuieți, Batina and Picek [8] studied smaller architectures.
My equal-information comparison and matched-budget empirical-DDT baseline are in
this vein. I do not claim to be first to observe that a learned distinguisher can
exceed a plug-in DDT; that is the original point of Gohr [1], refined by Benamira
et al. [2].

Simon and Simeck. Lu, Liu, Sun, Li and Liu [3] and Hou, Ren and Chen [4] built
(related-key and SAT-guided) neural distinguishers for Simon and Simeck, including
input-difference selection; Bao et al. [5] gave Simon32/64 distinguishers with
classical comparisons. Neural distinguishers for Simon are established.

PRESENT and other SPN and lightweight ciphers. Jain, Kohli and Mishra [6] built MLP
differential distinguishers for PRESENT and Simeck; Zhang and Wang [7] improved
distinguishers for DES, Chaskey and PRESENT; further work covers PRINCE, HIGHT,
TWINE and integral neural distinguishers for PRESENT. SPN neural distinguishers are
established.

Cipher-agnostic pipelines and input differences. Bellini, Gérault et al. [9]
(DBitNet) gave a cipher-structure-agnostic distinguisher and an automated search
for good input differences across many primitives, which largely subsumes a
hand-run cross-family comparison and an un-optimised fixed input difference.

Positioning. In light of the above, this work is a reproduction and
systematization, not a new attack. Its contributions are (i) a single, verified,
from-scratch codebase that runs the same pipeline across six ciphers in three
design families and two block sizes on commodity hardware (an Apple M1); (ii) an
explicit equal-information comparison and a matched-data-budget empirical-DDT
baseline, reported with controls (label shuffling, multiple seeds); and (iii) a
defensive reading that ties round-reduced diffusion to the failure of byte-entropy
detection of encrypted payloads. I do not advance the best known rounds or attack
complexity for any cipher, and the per-cipher distinguishers reproduce results
already in the literature. The value is reproducibility, cross-family uniformity of
method, and the defensive connection, not novelty of technique.

## References

[1] A. Gohr, Improving Attacks on Round-Reduced Speck32/64 Using Deep Learning,
CRYPTO 2019, LNCS 11693, pp. 150-179 (IACR ePrint 2019/037).

[2] A. Benamira, D. Gérault, T. Peyrin, Q. Q. Tan, A Deeper Look at Machine
Learning-Based Cryptanalysis, EUROCRYPT 2021 (IACR ePrint 2021/287).

[3] J. Lu, G. Liu, B. Sun, C. Li, L. Liu, Improved (Related-key) Differential-based
Neural Distinguishers for SIMON and SIMECK Block Ciphers, The Computer Journal,
2024 (IACR ePrint 2022/030).

[4] Z. Hou, J. Ren, S. Chen, Improve Neural Distinguisher for Cryptanalysis, IACR
ePrint 2021/1017.

[5] Z. Bao, J. Guo, M. Liu, L. Ma, Y. Tu, Enhancing Differential-Neural
Cryptanalysis, ASIACRYPT 2022.

[6] A. Jain, V. Kohli, G. Mishra, Deep Learning based Differential Distinguisher
for Lightweight Cipher PRESENT, IACR ePrint 2020/846 (extended version, arXiv
2112.05061).

[7] L. Zhang, Z. Wang, Improving Differential-Neural Distinguisher Model for DES,
Chaskey and PRESENT, arXiv 2204.06341.

[8] N.-N. Băcuieți, L. Batina, S. Picek, Deep Neural Networks Aiding Cryptanalysis:
A Case Study of the Speck Distinguisher, ACNS 2022 (IACR ePrint 2022/341).

[9] E. Bellini, D. Gérault, A. Hambitzer, M. Rossi, A Cipher-Agnostic Neural
Training Pipeline with Automated Finding of Good Input Differences (DBitNet), IACR
Transactions on Symmetric Cryptology, 2023(3), pp. 184-212 (IACR ePrint 2022/1467).

[10] R. Beaulieu, D. Shors, J. Smith, S. Treatman-Clark, B. Weeks, L. Wingers, The
SIMON and SPECK Families of Lightweight Block Ciphers, IACR ePrint 2013/404.

[11] A. Bogdanov, L. R. Knudsen, G. Leander, C. Paar, A. Poschmann, M. J. B.
Robshaw, Y. Seurin, C. Vikkelsoe, PRESENT: An Ultra-Lightweight Block Cipher, CHES
2007, LNCS 4727, pp. 450-466.
