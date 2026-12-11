#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FULL_ROUNDS 31u
#define ROUND_KEYS 32u

static const uint8_t SBOX[16] = {
  0xc,0x5,0x6,0xb,0x9,0x0,0xa,0xd,0x3,0xe,0xf,0x8,0x4,0x7,0x1,0x2
};
static uint8_t SBOX_INV[16];

static void build_sbox_inv(void) {
  for (unsigned i = 0; i < 16; ++i) SBOX_INV[SBOX[i]] = (uint8_t)i;
}

static uint64_t sbox_layer(uint64_t state) {
  uint64_t out = 0;
  for (unsigned i = 0; i < 16; ++i)
    out |= (uint64_t)SBOX[(state >> (4 * i)) & 0xf] << (4 * i);
  return out;
}

static uint64_t sbox_layer_inv(uint64_t state) {
  uint64_t out = 0;
  for (unsigned i = 0; i < 16; ++i)
    out |= (uint64_t)SBOX_INV[(state >> (4 * i)) & 0xf] << (4 * i);
  return out;
}

static unsigned p_pos(unsigned i) {
  return i == 63 ? 63 : (i * 16) % 63;
}

static uint64_t p_layer(uint64_t state) {
  uint64_t out = 0;
  for (unsigned i = 0; i < 64; ++i)
    if ((state >> i) & 1u) out |= (uint64_t)1 << p_pos(i);
  return out;
}

static uint64_t p_layer_inv(uint64_t state) {

  uint64_t out = 0;
  for (unsigned i = 0; i < 64; ++i)
    out |= (uint64_t)((state >> p_pos(i)) & 1u) << i;
  return out;
}

static void expand_key(uint64_t key_hi16, uint64_t key_lo64, uint64_t rk[ROUND_KEYS + 1]) {
  __uint128_t K = ((__uint128_t)(key_hi16 & 0xffff) << 64) | key_lo64;
  const __uint128_t MASK80 = (((__uint128_t)1) << 80) - 1;
  for (unsigned i = 1; i <= ROUND_KEYS; ++i) {
    rk[i] = (uint64_t)(K >> 16);
    if (i == ROUND_KEYS) break;

    K = ((K << 61) | (K >> 19)) & MASK80;

    unsigned top = (unsigned)((K >> 76) & 0xf);
    K = (K & ~(((__uint128_t)0xf) << 76)) | ((__uint128_t)SBOX[top] << 76);

    K ^= ((__uint128_t)i) << 15;
  }
}

static uint64_t encrypt(uint64_t state, const uint64_t rk[ROUND_KEYS + 1], unsigned rounds) {
  for (unsigned i = 1; i <= rounds; ++i) {
    state ^= rk[i];
    state = sbox_layer(state);
    state = p_layer(state);
  }
  state ^= rk[rounds + 1];
  return state;
}

static uint64_t decrypt(uint64_t state, const uint64_t rk[ROUND_KEYS + 1], unsigned rounds) {
  state ^= rk[rounds + 1];
  for (unsigned i = rounds; i >= 1; --i) {
    state = p_layer_inv(state);
    state = sbox_layer_inv(state);
    state ^= rk[i];
  }
  return state;
}

static int read_number(const char *s, int base, uint64_t max, uint64_t *out) {
  char *end;
  if (!s[0] || s[0] == '-' || s[0] == '+' || s[0] == ' ')
    return 0;
  errno = 0;
  uintmax_t value = strtoumax(s, &end, base);
  if (errno || end == s || *end || value > max)
    return 0;
  *out = (uint64_t)value;
  return 1;
}

static int read_key80(const char *s, uint64_t *hi16, uint64_t *lo64) {
  size_t len = strlen(s);
  if (len == 0 || len > 20) return 0;
  for (size_t i = 0; i < len; ++i) {
    char ch = s[i];
    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F')))
      return 0;
  }
  char buf[21];
  memset(buf, '0', 20);
  buf[20] = 0;
  memcpy(buf + (20 - len), s, len);
  char hi[5], lo[17];
  memcpy(hi, buf, 4); hi[4] = 0;
  memcpy(lo, buf + 4, 16); lo[16] = 0;
  *hi16 = strtoull(hi, NULL, 16);
  *lo64 = strtoull(lo, NULL, 16);
  return 1;
}

int main(int argc, char **argv) {
  build_sbox_inv();
  uint64_t rk[ROUND_KEYS + 2];

  if (argc == 1 || (argc == 2 && strcmp(argv[1], "selftest") == 0)) {
    struct { uint64_t hi, lo, pt, ct; } kat[] = {
      {0x0000, 0x0000000000000000, 0x0000000000000000, 0x5579c1387b228445},
      {0x0000, 0x0000000000000000, 0xffffffffffffffff, 0xa112ffc72f68417b},
      {0xffff, 0xffffffffffffffff, 0x0000000000000000, 0xe72c46c0f5945049},
      {0xffff, 0xffffffffffffffff, 0xffffffffffffffff, 0x3333dcd3213210d2},
    };
    for (unsigned t = 0; t < 4; ++t) {
      expand_key(kat[t].hi, kat[t].lo, rk);
      uint64_t c = encrypt(kat[t].pt, rk, FULL_ROUNDS);
      uint64_t back = decrypt(c, rk, FULL_ROUNDS);
      if (c != kat[t].ct || back != kat[t].pt) {
        fprintf(stderr, "[=^..^=] PRESENT-80 vector %u FAILED (got %016" PRIx64 ")\n", t, c);
        return 1;
      }
    }
    printf("[=^..^=] PRESENT-80: 4/4 known-answer vectors OK (enc+dec)\n");
    return 0;
  }

  uint64_t rounds, block, hi16, lo64;
  if (argc != 5 || (strcmp(argv[1], "enc") && strcmp(argv[1], "dec")) ||
      !read_number(argv[2], 10, FULL_ROUNDS, &rounds) || rounds == 0 ||
      !read_key80(argv[3], &hi16, &lo64) ||
      !read_number(argv[4], 16, UINT64_MAX, &block)) {
    fprintf(stderr, "usage: %s [selftest | enc|dec rounds key_hex(<=20) block_hex(<=16)]\n", argv[0]);
    return 2;
  }
  expand_key(hi16, lo64, rk);
  uint64_t result = strcmp(argv[1], "enc") == 0
      ? encrypt(block, rk, (unsigned)rounds)
      : decrypt(block, rk, (unsigned)rounds);
  printf("%016" PRIx64 "\n", result);
  return 0;
}
