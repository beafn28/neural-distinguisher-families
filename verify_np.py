import random
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MASK16 = np.uint32(0xFFFF)

def rol16(x, n):
    return ((x << np.uint32(n)) | (x >> np.uint32(16 - n))) & MASK16

def ror16(x, n):
    return ((x >> np.uint32(n)) | (x << np.uint32(16 - n))) & MASK16

def speck_encrypt(x, y, kwords, rounds):

    k = kwords[0].copy()
    l = [kwords[1].copy(), kwords[2].copy(), kwords[3].copy()]
    for i in range(rounds):
        x = ((ror16(x, 7) + y) & MASK16) ^ k
        y = rol16(y, 2) ^ x
        if i + 1 < rounds:
            new_l = ((ror16(l[i], 7) + k) & MASK16) ^ np.uint32(i)
            l.append(new_l)
            k = rol16(k, 2) ^ new_l
    return x & MASK16, y & MASK16

Z0 = np.array([
    1,1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0,1,
    1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0
], dtype=np.uint32)

def simon_key_schedule(kwords, rounds):
    rk = [kwords[0].copy(), kwords[1].copy(), kwords[2].copy(), kwords[3].copy()]
    c = np.uint32(0xFFFC)
    for i in range(4, rounds):
        tmp = ror16(rk[i - 1], 3) ^ rk[i - 3]
        tmp = tmp ^ ror16(tmp, 1)
        rk.append((c ^ Z0[(i - 4) % 62] ^ rk[i - 4] ^ tmp) & MASK16)
    return rk

def simon_encrypt(x, y, kwords, rounds):
    rk = simon_key_schedule(kwords, rounds)
    for i in range(rounds):
        t = x
        x = (y ^ ((rol16(x, 1) & rol16(x, 8)) ^ rol16(x, 2)) ^ rk[i]) & MASK16
        y = t
    return x & MASK16, y & MASK16

SBOX = np.array([0xC,0x5,0x6,0xB,0x9,0x0,0xA,0xD,0x3,0xE,0xF,0x8,0x4,0x7,0x1,0x2],
                dtype=np.uint8)
PPOS = np.array([63 if i == 63 else (i * 16) % 63 for i in range(64)])

def present_round_keys(key_bits, rounds):

    K = key_bits.copy()
    out = []
    for i in range(1, rounds + 2):
        out.append(K[:, 16:80].copy())
        if i == rounds + 1:
            break

        idx = (np.arange(80) + 61) % 80
        newK = np.empty_like(K)
        newK[:, idx] = K
        K = newK

        nib = (K[:, 76].astype(np.uint8) | (K[:, 77] << 1) | (K[:, 78] << 2) | (K[:, 79] << 3))
        s = SBOX[nib]
        K[:, 76] = s & 1
        K[:, 77] = (s >> 1) & 1
        K[:, 78] = (s >> 2) & 1
        K[:, 79] = (s >> 3) & 1

        cnt = i
        for b in range(5):
            K[:, 15 + b] ^= np.uint8((cnt >> b) & 1)
    return out

def present_sbox_layer(state):
    out = state.copy()
    for n in range(16):
        base = 4 * n
        val = (state[:, base] | (state[:, base + 1] << 1) |
               (state[:, base + 2] << 2) | (state[:, base + 3] << 3))
        s = SBOX[val]
        out[:, base] = s & 1
        out[:, base + 1] = (s >> 1) & 1
        out[:, base + 2] = (s >> 2) & 1
        out[:, base + 3] = (s >> 3) & 1
    return out

def present_player(state):
    out = np.empty_like(state)
    out[:, PPOS] = state
    return out

def present_encrypt(state_bits, key_bits, rounds):
    rk = present_round_keys(key_bits, rounds)
    s = state_bits.copy()
    for i in range(rounds):
        s = s ^ rk[i]
        s = present_sbox_layer(s)
        s = present_player(s)
    s = s ^ rk[rounds]
    return s

def int_to_bits(values, nbits):

    out = np.zeros((len(values), nbits), dtype=np.uint8)
    for r, v in enumerate(values):
        for c in range(nbits):
            out[r, c] = (v >> c) & 1
    return out

def bits_to_int(bits):
    n, w = bits.shape
    out = []
    for r in range(n):
        v = 0
        for c in range(w):
            v |= int(bits[r, c]) << c
        out.append(v)
    return out

def words_from_key64(k):
    return [np.uint32(k & 0xFFFF), np.uint32((k >> 16) & 0xFFFF),
            np.uint32((k >> 32) & 0xFFFF), np.uint32((k >> 48) & 0xFFFF)]

def c_run(binary, mode, rounds, key_hex, block_hex):
    out = subprocess.check_output([str(HERE / binary), mode, str(rounds), key_hex, block_hex],
                                  text=True)
    return int(out.strip(), 16)

def check_arx(name, binary, encrypt_fn, rng, rounds_list, trials=6):
    bad = 0
    for rounds in rounds_list:
        ks = [rng.getrandbits(64) for _ in range(trials)]
        ps = [rng.getrandbits(32) for _ in range(trials)]
        kw = [np.array([(k >> (16 * j)) & 0xFFFF for k in ks], dtype=np.uint32) for j in range(4)]
        x = np.array([p >> 16 for p in ps], dtype=np.uint32)
        y = np.array([p & 0xFFFF for p in ps], dtype=np.uint32)
        cx, cy = encrypt_fn(x, y, kw, rounds)
        for t in range(trials):
            got = (int(cx[t]) << 16) | int(cy[t])
            ref = c_run(binary, "enc", rounds, f"{ks[t]:016x}", f"{ps[t]:08x}")
            if got != ref:
                bad += 1
                print(f"  [{name}] MISMATCH r={rounds} key={ks[t]:016x} pt={ps[t]:08x} "
                      f"got={got:08x} ref={ref:08x}")
    print(f"[{name}] {'OK' if bad == 0 else f'{bad} MISMATCHES'} "
          f"over rounds {rounds_list}")
    return bad == 0

def check_present(rng, rounds_list, trials=6):
    bad = 0
    for rounds in rounds_list:
        ks = [rng.getrandbits(80) for _ in range(trials)]
        ps = [rng.getrandbits(64) for _ in range(trials)]
        key_bits = int_to_bits(ks, 80)
        state = int_to_bits(ps, 64)
        ct = present_encrypt(state, key_bits, rounds)
        got_ints = bits_to_int(ct)
        for t in range(trials):
            ref = c_run("present", "enc", rounds, f"{ks[t]:020x}", f"{ps[t]:016x}")
            if got_ints[t] != ref:
                bad += 1
                print(f"  [present] MISMATCH r={rounds} key={ks[t]:020x} pt={ps[t]:016x} "
                      f"got={got_ints[t]:016x} ref={ref:016x}")
    print(f"[present] {'OK' if bad == 0 else f'{bad} MISMATCHES'} over rounds {rounds_list}")
    return bad == 0

def main():
    rng = random.Random(20261209)
    ok = True
    ok &= check_arx("speck", "speck", speck_encrypt, rng, [1, 2, 3, 5, 7, 22])
    ok &= check_arx("simon", "simon", simon_encrypt, rng, [1, 2, 3, 5, 8, 32])
    ok &= check_present(rng, [1, 2, 3, 5, 7, 31])
    print("\nALL VECTORIZED CIPHERS MATCH C" if ok else "\nVERIFICATION FAILED")
    raise SystemExit(0 if ok else 1)

if __name__ == "__main__":
    main()
