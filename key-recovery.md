# Last-subkey recovery on reduced-round Speck32/64

## Method

A distinguisher `D` is trained to separate two classes of ciphertext pairs after
`r` rounds: pairs whose plaintexts differ by a fixed input difference `δ`, and
pairs of independent plaintexts. We use `D` as an oracle to recover the final
round key of an `(r+1)`-round encryption under a fixed, unknown key.

Fix the secret key and collect `N` chosen-plaintext pairs `(P, P ⊕ δ)`. Encrypt
both blocks of each pair for `r+1` rounds. For every candidate 16-bit last
subkey `k ∈ {0, …, 2¹⁶−1}`, invert the final round of both ciphertexts of every
pair with `k`, and evaluate `D` on the `r`-round pair that results. The score of
`k` is the sum of the distinguisher logits over the pair set:

    score(k) = Σ_pairs  D( peel_k(c₁), peel_k(c₂) )

For the correct subkey the peeled pairs are the genuine `r`-round encryptions of
difference-`δ` plaintexts, so they fall in the positive class and the score is
maximised. For a wrong subkey the final round is not undone and the peeled pairs
are effectively random, giving a score near the midpoint. This is the single-
round key-recovery step of Gohr (CRYPTO 2019), without the neutral-bit and
multi-stage search used to push the attack to more rounds.

## Result

Distinguisher trained on 4 rounds (held-out accuracy ≈ 0.88), target 5 rounds,
`N = 2000` pairs, full `2¹⁶` candidate search:

| quantity              | value   |
|-----------------------|---------|
| true last subkey      | `0xac3d` |
| highest-scoring key   | `0x2c3d` |
| rank of true subkey   | 2nd of 65536 |
| top-5 candidates      | `0x2c3d, 0xac3d, 0x283d, 0x2c3f, 0x2c3c` |
| score(true) / max / mean | 3326 / 3348 / 516 |

The search localises the subkey to a two-bit neighbourhood: every one of the
five highest-scoring candidates lies within two bits of the true key, and their
scores stand an order of magnitude above the mean over all candidates. The
true key and the top candidate differ only in bit 15.

That residual ambiguity is expected. The subkey is combined through modular
addition, whose most significant bit produces no outgoing carry, so flipping the
top bit of the subkey leaves the lower 15 bits of the round output unchanged and
a single-round peel cannot constrain it. The bit is resolved either by a second
ranking stage against an `(r−1)`-round distinguisher, or by extending the peel
to two rounds. Recovering the subkey up to its most significant bit from a
4-round distinguisher is the expected outcome for a one-round ARX peel.

## Reproduce

    python3 train.py --cipher speck --device mps --rounds 4 \
        --train-size 100000 --epochs 6 --out run-kr
    python3 key_recovery.py --cipher speck --checkpoint run-kr/speck-rounds-4.pt \
        --dist-rounds 4 --pairs 2000 --device cpu

`--cipher simon` runs the same attack against Simon32/64 (the Simon round is
AND–rotation–XOR, so the peel is exact and the most-significant-bit ambiguity of
modular addition does not arise).

## Second stage: resolving the MSB

`key_recovery2.py` adds the stage that fixes the open bit. Stage 1 keeps the top
candidates (the real key and its MSB-flipped twin). For each, it peels the final
round and ranks the second-last subkey with an `(r-1)`-round distinguisher,
keeping the best score; only the correct candidate turns the data back into
genuine `r`-round pairs, so only under it does a high-scoring second-last subkey
exist.

Measured (3-round and 2-round Speck distinguishers, attacking 4 rounds, 1000
pairs, top-2):

    true last subkey   : 0xc6f5
    stage-1 candidates : 0x46f5, 0xc6f5          (differ only in bit 15)
    stage-2 scores     : 0x46f5 = 4857.7, 0xc6f5 = 5061.8
    stage-2 pick       : 0xc6f5   (correct; MSB resolved)

The full 16-bit last subkey is recovered.

    python3 key_recovery2.py --cipher speck \
        --checkpoint  run/speck-rounds-3.pt --dist-rounds 3 \
        --checkpoint2 run/speck-rounds-2.pt --pairs 1000 --topk 2 --device cpu
