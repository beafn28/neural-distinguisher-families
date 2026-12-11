#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FULL_ROUNDS 28u

static const uint8_t GS[16] =
  {0x1,0xa,0x4,0xc,0x6,0xf,0x3,0x9,0x2,0xd,0xb,0x7,0x5,0x0,0x8,0xe};
static uint8_t GS_INV[16];

static const uint8_t P64[64] = {
  0,17,34,51,48,1,18,35,32,49,2,19,16,33,50,3,
  4,21,38,55,52,5,22,39,36,53,6,23,20,37,54,7,
  8,25,42,59,56,9,26,43,40,57,10,27,24,41,58,11,
  12,29,46,63,60,13,30,47,44,61,14,31,28,45,62,15
};
static uint8_t P64_INV[64];

static void build_tables(void) {
  for (unsigned i = 0; i < 16; ++i) GS_INV[GS[i]] = (uint8_t)i;
  for (unsigned i = 0; i < 64; ++i) P64_INV[P64[i]] = (uint8_t)i;
}

static uint16_t rotr16(uint16_t x, unsigned n) {
  return (uint16_t)((x >> n) | (x << (16 - n)));
}

static uint64_t sub_cells(uint64_t s, const uint8_t *box) {
  uint64_t o = 0;
  for (unsigned i = 0; i < 16; ++i)
    o |= (uint64_t)box[(s >> (4 * i)) & 0xf] << (4 * i);
  return o;
}

static uint64_t perm_bits(uint64_t s, const uint8_t *perm) {
  uint64_t o = 0;
  for (unsigned i = 0; i < 64; ++i)
    if ((s >> i) & 1u) o |= (uint64_t)1 << perm[i];
  return o;
}

static void key_schedule(const uint16_t master[8], uint16_t U[FULL_ROUNDS],
                         uint16_t V[FULL_ROUNDS], uint8_t rc[FULL_ROUNDS]) {
  uint16_t k[8];
  memcpy(k, master, sizeof k);
  uint8_t c = 0;
  for (unsigned r = 0; r < FULL_ROUNDS; ++r) {
    U[r] = k[1];
    V[r] = k[0];
    c = (uint8_t)(((c << 1) | (((c >> 5) & 1) ^ ((c >> 4) & 1) ^ 1)) & 0x3f);
    rc[r] = c;
    uint16_t nk7 = rotr16(k[1], 2), nk6 = rotr16(k[0], 12);
    k[1] = k[3]; k[0] = k[2];
    k[3] = k[5]; k[2] = k[4];
    k[5] = k[7]; k[4] = k[6];
    k[7] = nk7; k[6] = nk6;
  }
}

static uint64_t add_round_key(uint64_t s, uint16_t U, uint16_t V, uint8_t c) {
  for (unsigned i = 0; i < 16; ++i) {
    s ^= (uint64_t)((V >> i) & 1u) << (4 * i);
    s ^= (uint64_t)((U >> i) & 1u) << (4 * i + 1);
  }
  s ^= (uint64_t)1 << 63;
  s ^= (uint64_t)((c >> 0) & 1) << 3;
  s ^= (uint64_t)((c >> 1) & 1) << 7;
  s ^= (uint64_t)((c >> 2) & 1) << 11;
  s ^= (uint64_t)((c >> 3) & 1) << 15;
  s ^= (uint64_t)((c >> 4) & 1) << 19;
  s ^= (uint64_t)((c >> 5) & 1) << 23;
  return s;
}

static uint64_t encrypt(uint64_t s, const uint16_t master[8], unsigned rounds) {
  uint16_t U[FULL_ROUNDS], V[FULL_ROUNDS];
  uint8_t rc[FULL_ROUNDS];
  key_schedule(master, U, V, rc);
  for (unsigned r = 0; r < rounds; ++r) {
    s = sub_cells(s, GS);
    s = perm_bits(s, P64);
    s = add_round_key(s, U[r], V[r], rc[r]);
  }
  return s;
}

static uint64_t decrypt(uint64_t s, const uint16_t master[8], unsigned rounds) {
  uint16_t U[FULL_ROUNDS], V[FULL_ROUNDS];
  uint8_t rc[FULL_ROUNDS];
  key_schedule(master, U, V, rc);
  for (unsigned r = rounds; r > 0; --r) {
    s = add_round_key(s, U[r - 1], V[r - 1], rc[r - 1]);
    s = perm_bits(s, P64_INV);
    s = sub_cells(s, GS_INV);
  }
  return s;
}

static int read_u64(const char *s, int base, uint64_t max, uint64_t *out) {
  char *end;
  if (!s[0] || s[0] == '-' || s[0] == '+' || s[0] == ' ') return 0;
  errno = 0;
  uintmax_t v = strtoumax(s, &end, base);
  if (errno || end == s || *end || v > max) return 0;
  *out = (uint64_t)v;
  return 1;
}

static int read_key128(const char *s, uint16_t master[8]) {
  size_t len = strlen(s);
  if (len == 0 || len > 32) return 0;
  for (size_t i = 0; i < len; ++i) {
    char ch = s[i];
    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F')))
      return 0;
  }
  char buf[33];
  memset(buf, '0', 32);
  buf[32] = 0;
  memcpy(buf + (32 - len), s, len);
  for (unsigned w = 0; w < 8; ++w) {
    char word[5];
    memcpy(word, buf + (7 - w) * 4, 4);
    word[4] = 0;
    master[w] = (uint16_t)strtoul(word, NULL, 16);
  }
  return 1;
}

int main(int argc, char **argv) {
  build_tables();
  if (argc == 1 || (argc == 2 && strcmp(argv[1], "selftest") == 0)) {
    struct { const char *k; uint64_t pt, ct; } kat[] = {
      {"00000000000000000000000000000000", 0x0000000000000000, 0xf62bc3ef34f775ac},
      {"fedcba9876543210fedcba9876543210", 0xfedcba9876543210, 0xc1b71f66160ff587},
      {"bd91731eb6bc2713a1f9f6ffc75044e7", 0xc450c7727a9b8a7d, 0xe3272885fa94ba8b},
    };
    for (unsigned t = 0; t < 3; ++t) {
      uint16_t master[8];
      read_key128(kat[t].k, master);
      uint64_t c = encrypt(kat[t].pt, master, FULL_ROUNDS);
      uint64_t back = decrypt(c, master, FULL_ROUNDS);
      if (c != kat[t].ct || back != kat[t].pt) {
        fprintf(stderr, "[=^..^=] GIFT-64 vector %u FAILED (got %016" PRIx64 ")\n", t, c);
        return 1;
      }
    }
    printf("[=^..^=] GIFT-64-128: 3/3 known-answer vectors OK (enc+dec)\n");
    return 0;
  }

  uint64_t rounds, block;
  uint16_t master[8];
  if (argc != 5 || (strcmp(argv[1], "enc") && strcmp(argv[1], "dec")) ||
      !read_u64(argv[2], 10, FULL_ROUNDS, &rounds) || rounds == 0 ||
      !read_key128(argv[3], master) ||
      !read_u64(argv[4], 16, UINT64_MAX, &block)) {
    fprintf(stderr, "usage: %s [selftest | enc|dec rounds key_hex(<=32) block_hex(<=16)]\n", argv[0]);
    return 2;
  }
  uint64_t result = strcmp(argv[1], "enc") == 0
      ? encrypt(block, master, (unsigned)rounds)
      : decrypt(block, master, (unsigned)rounds);
  printf("%016" PRIx64 "\n", result);
  return 0;
}
