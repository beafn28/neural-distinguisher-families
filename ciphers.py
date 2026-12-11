import subprocess
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent

def bits_to_word(bits):
    w = bits.shape[1]
    pw = (1 << torch.arange(w, device=bits.device, dtype=torch.int64))
    return (bits * pw).sum(dim=1)

def word_to_bits(word, nbits):
    shifts = torch.arange(nbits, device=word.device, dtype=torch.int64)
    return (word.unsqueeze(1) >> shifts) & 1

def int_to_bits(value, nbits, device):

    cols = [(value >> c) & 1 for c in range(nbits)]
    return torch.tensor([cols], device=device, dtype=torch.int64)

def bits_to_pyint(bits):

    out = []
    for row in bits.detach().to("cpu").tolist():
        v = 0
        for c, b in enumerate(row):
            if b:
                v |= (1 << c)
        out.append(v)
    return out

def _block_to_words(bits, nwords, wbits):
    return [bits_to_word(bits[:, j * wbits:(j + 1) * wbits]) for j in range(nwords)]

def _rol(x, n, wbits, mask):
    return ((x << n) | (x >> (wbits - n))) & mask

def _ror(x, n, wbits, mask):
    return ((x >> n) | (x << (wbits - n))) & mask

def rol16(x, n):
    return _rol(x, n, 16, 0xFFFF)

def ror16(x, n):
    return _ror(x, n, 16, 0xFFFF)

def _speck_core(x, y, kw, rounds, P):
    wbits, mask, a, b = P["wbits"], P["mask"], P["alpha"], P["beta"]
    k = kw[0].clone()
    l = [w.clone() for w in kw[1:]]
    for i in range(rounds):
        x = ((_ror(x, a, wbits, mask) + y) & mask) ^ k
        y = _rol(y, b, wbits, mask) ^ x
        if i + 1 < rounds:
            new_l = ((_ror(l[i], a, wbits, mask) + k) & mask) ^ i
            l.append(new_l)
            k = _rol(k, b, wbits, mask) ^ new_l
    return x & mask, y & mask

_Z = {
 "z0": [1,1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0,1,
        1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0],
 "z3": [1,1,0,1,1,0,1,1,1,0,1,0,1,1,0,0,0,1,1,0,0,1,0,1,1,1,1,0,0,0,0,0,
        0,1,0,0,1,0,0,0,1,0,1,0,0,1,1,1,0,0,1,1,0,1,0,0,0,0,1,1,1,1],
}
_Z0 = _Z["z0"]

def _simon_core(x, y, kw, rounds, P):
    wbits, mask = P["wbits"], P["mask"]
    c = mask - 3
    z = _Z[P["z"]]
    rk = [w.clone() for w in kw]
    for i in range(4, rounds):
        tmp = _ror(rk[i - 1], 3, wbits, mask) ^ rk[i - 3]
        tmp = tmp ^ _ror(tmp, 1, wbits, mask)
        rk.append((c ^ z[(i - 4) % 62] ^ rk[i - 4] ^ tmp) & mask)
    for i in range(rounds):
        t = x
        fx = (_rol(x, 1, wbits, mask) & _rol(x, 8, wbits, mask)) ^ _rol(x, 2, wbits, mask)
        x = (y ^ fx ^ rk[i]) & mask
        y = t
    return x & mask, y & mask

_SBOX = [0xC,0x5,0x6,0xB,0x9,0x0,0xA,0xD,0x3,0xE,0xF,0x8,0x4,0x7,0x1,0x2]
_PPOS = [63 if i == 63 else (i * 16) % 63 for i in range(64)]

def _present_round_keys(key_bits, rounds):
    device = key_bits.device
    sbox = torch.tensor(_SBOX, device=device, dtype=torch.int64)
    rot = (torch.arange(80, device=device) + 61) % 80
    K = key_bits.clone()
    out = []
    for i in range(1, rounds + 2):
        out.append(K[:, 16:80].clone())
        if i == rounds + 1:
            break
        newK = torch.empty_like(K)
        newK[:, rot] = K
        K = newK
        nib = K[:, 76] | (K[:, 77] << 1) | (K[:, 78] << 2) | (K[:, 79] << 3)
        s = sbox[nib]
        K[:, 76] = s & 1
        K[:, 77] = (s >> 1) & 1
        K[:, 78] = (s >> 2) & 1
        K[:, 79] = (s >> 3) & 1
        for b in range(5):
            K[:, 15 + b] = K[:, 15 + b] ^ ((i >> b) & 1)
    return out

def _present_sbox_layer(state, sbox):
    v = state.view(state.shape[0], 16, 4)
    idx = v[:, :, 0] | (v[:, :, 1] << 1) | (v[:, :, 2] << 2) | (v[:, :, 3] << 3)
    s = sbox[idx]
    out = torch.stack([s & 1, (s >> 1) & 1, (s >> 2) & 1, (s >> 3) & 1], dim=2)
    return out.reshape(state.shape[0], 64)

def _present_encrypt_bits(state, key_bits, rounds):
    device = state.device
    sbox = torch.tensor(_SBOX, device=device, dtype=torch.int64)
    ppos = torch.tensor(_PPOS, device=device)
    rk = _present_round_keys(key_bits, rounds)
    s = state.clone()
    for i in range(rounds):
        s = s ^ rk[i]
        s = _present_sbox_layer(s, sbox)
        perm = torch.empty_like(s)
        perm[:, ppos] = s
        s = perm
    s = s ^ rk[rounds]
    return s

_GS = [0x1,0xa,0x4,0xc,0x6,0xf,0x3,0x9,0x2,0xd,0xb,0x7,0x5,0x0,0x8,0xe]
_P64 = [0,17,34,51,48,1,18,35,32,49,2,19,16,33,50,3,
        4,21,38,55,52,5,22,39,36,53,6,23,20,37,54,7,
        8,25,42,59,56,9,26,43,40,57,10,27,24,41,58,11,
        12,29,46,63,60,13,30,47,44,61,14,31,28,45,62,15]

def _gift_round_constants(rounds):
    c, out = 0, []
    for _ in range(rounds):
        c = ((c << 1) | (((c >> 5) & 1) ^ ((c >> 4) & 1) ^ 1)) & 0x3f
        out.append(c)
    return out

def _gift_round_keys(key_bits, rounds):

    k = [bits_to_word(key_bits[:, 16 * w:16 * w + 16]) for w in range(8)]

    def rotr16(x, n):
        return ((x >> n) | (x << (16 - n))) & 0xFFFF

    U, V = [], []
    for _ in range(rounds):
        U.append(word_to_bits(k[1], 16))
        V.append(word_to_bits(k[0], 16))
        nk7, nk6 = rotr16(k[1], 2), rotr16(k[0], 12)
        k = [k[2], k[3], k[4], k[5], k[6], k[7], nk6, nk7]
    return U, V

def _gift_encrypt_bits(state, key_bits, rounds):
    device = state.device
    gs = torch.tensor(_GS, device=device, dtype=torch.int64)
    p64 = torch.tensor(_P64, device=device)
    vcols = torch.arange(0, 64, 4, device=device)
    ucols = torch.arange(1, 64, 4, device=device)
    ccols = torch.tensor([3, 7, 11, 15, 19, 23], device=device)
    U, V = _gift_round_keys(key_bits, rounds)
    rc = _gift_round_constants(rounds)
    s = state.clone()
    for r in range(rounds):

        v = s.view(s.shape[0], 16, 4)
        idx = v[:, :, 0] | (v[:, :, 1] << 1) | (v[:, :, 2] << 2) | (v[:, :, 3] << 3)
        g = gs[idx]
        s = torch.stack([g & 1, (g >> 1) & 1, (g >> 2) & 1, (g >> 3) & 1],
                        dim=2).reshape(s.shape[0], 64)

        perm = torch.empty_like(s)
        perm[:, p64] = s
        s = perm

        s[:, vcols] = s[:, vcols] ^ V[r]
        s[:, ucols] = s[:, ucols] ^ U[r]
        s[:, 63] = s[:, 63] ^ 1
        cbits = torch.tensor([(rc[r] >> b) & 1 for b in range(6)], device=device)
        s[:, ccols] = s[:, ccols] ^ cbits
    return s

def _check_reference(cipher, device, reference, rounds_list):
    import random
    exe = str(Path(reference).resolve(strict=True))
    rng = random.Random(20261209)
    kb, bb = cipher.key_bits, cipher.block_bits
    khex, bhex = (kb + 3) // 4, (bb + 3) // 4
    for rounds in rounds_list:
        for _ in range(4):
            k = rng.getrandbits(kb)
            p = rng.getrandbits(bb)
            got = bits_to_pyint(cipher.encrypt(int_to_bits(p, bb, device),
                                               int_to_bits(k, kb, device), rounds))[0]
            ref = int(subprocess.check_output(
                [exe, "enc", str(rounds), f"{k:0{khex}x}", f"{p:0{bhex}x}"],
                text=True).strip(), 16)
            if got != ref:
                raise RuntimeError(f"{cipher.name}: torch/C disagree at {rounds} rounds "
                                   f"(got {got:x}, ref {ref:x})")

class _ArxCipher:
    def __init__(self, name, family, wbits, full_rounds, published, default_diff,
                 alpha=0, beta=0, z=None):
        self.name = name
        self.family = family
        self.wbits = wbits
        self.block_bits = 2 * wbits
        self.key_bits = 4 * wbits
        self.key_words = 4
        self.full_rounds = full_rounds
        self._published = published
        self.default_diff = default_diff
        self._P = dict(wbits=wbits, mask=(1 << wbits) - 1, alpha=alpha, beta=beta, z=z)

    def encrypt(self, plain_bits, key_bits, rounds):
        w = self.wbits
        x = bits_to_word(plain_bits[:, w:2 * w])
        y = bits_to_word(plain_bits[:, 0:w])
        kw = _block_to_words(key_bits, self.key_words, w)
        core = _speck_core if self.family == "speck" else _simon_core
        cx, cy = core(x, y, kw, rounds, self._P)
        return torch.cat([word_to_bits(cy, w), word_to_bits(cx, w)], dim=1)

    def selftest(self, device, reference=None):
        key_int, pt_int, ct_int = self._published
        got = bits_to_pyint(self.encrypt(int_to_bits(pt_int, self.block_bits, device),
                                         int_to_bits(key_int, self.key_bits, device),
                                         self.full_rounds))[0]
        if got != ct_int:
            raise RuntimeError(f"{self.name} published vector failed: {got:x} != {ct_int:x}")
        if reference:
            lo = [r for r in (1, 2, 3, 5) if r < self.full_rounds]
            _check_reference(self, device, reference, lo + [self.full_rounds])
        print(f"[=^..^=] {self.name} checks passed on {device}", flush=True)

class _PresentCipher:
    block_bits = 64
    key_bits = 80
    full_rounds = 31
    name = "present"
    family = "spn"
    default_diff = 0x0000000000000007

    def encrypt(self, plain_bits, key_bits, rounds):
        return _present_encrypt_bits(plain_bits, key_bits, rounds)

    def selftest(self, device, reference=None):
        kat = [(0x00000000000000000000, 0x0000000000000000, 0x5579c1387b228445),
               (0xffffffffffffffffffff, 0x0000000000000000, 0xe72c46c0f5945049)]
        for key_int, pt_int, ct_int in kat:
            got = bits_to_pyint(self.encrypt(int_to_bits(pt_int, 64, device),
                                             int_to_bits(key_int, 80, device),
                                             self.full_rounds))[0]
            if got != ct_int:
                raise RuntimeError(f"present published vector failed: {got:016x} != {ct_int:016x}")
        if reference:
            _check_reference(self, device, reference, (1, 2, 3, 5, 7, 31))
        print(f"[=^..^=] present checks passed on {device}", flush=True)

_SPECK = _ArxCipher("speck", "speck", 16, 22,
                    (0x1918111009080100, 0x6574694c, 0xa86842f2),
                    default_diff=0x0040 << 16, alpha=7, beta=2)
_SIMON = _ArxCipher("simon", "simon", 16, 32,
                    (0x1918111009080100, 0x65656877, 0xc69be9bb),
                    default_diff=0x0040 << 16, z="z0")
_SPECK64 = _ArxCipher("speck64", "speck", 32, 27,
                      (0x1b1a1918131211100b0a090803020100, 0x3b7265747475432d,
                       0x8c6fa548454e028b),
                      default_diff=0x0000000000400000, alpha=8, beta=3)
_SIMON64 = _ArxCipher("simon64", "simon", 32, 44,
                      (0x1b1a1918131211100b0a090803020100, 0x656b696c20646e75,
                       0x44c8fc20b9dfa07a),
                      default_diff=0x0000000000400000, z="z3")
class _GiftCipher:
    block_bits = 64
    key_bits = 128
    full_rounds = 28
    name = "gift64"
    family = "spn"
    default_diff = 0x0000000000000007

    def encrypt(self, plain_bits, key_bits, rounds):
        return _gift_encrypt_bits(plain_bits, key_bits, rounds)

    def selftest(self, device, reference=None):
        kat = [(0x0, 0x0000000000000000, 0xf62bc3ef34f775ac),
               (0xfedcba9876543210fedcba9876543210, 0xfedcba9876543210, 0xc1b71f66160ff587)]
        for key_int, pt_int, ct_int in kat:
            got = bits_to_pyint(self.encrypt(int_to_bits(pt_int, 64, device),
                                             int_to_bits(key_int, 128, device),
                                             self.full_rounds))[0]
            if got != ct_int:
                raise RuntimeError(f"gift64 published vector failed: {got:016x} != {ct_int:016x}")
        if reference:
            _check_reference(self, device, reference, (1, 2, 3, 5, 7, 28))
        print(f"[=^..^=] gift64 checks passed on {device}", flush=True)

_PRESENT = _PresentCipher()
_GIFT = _GiftCipher()

_TABLE = {c.name: c for c in (_SPECK, _SIMON, _SPECK64, _SIMON64, _PRESENT, _GIFT)}

def get_cipher(name):
    if name not in _TABLE:
        raise ValueError(f"unknown cipher {name!r}; choose from {sorted(_TABLE)}")
    return _TABLE[name]
