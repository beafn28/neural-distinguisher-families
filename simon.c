#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FULL_ROUNDS 32
#define WORDS 4u

static const uint8_t Z0[62] = {
  1,1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0,1,
  1,1,1,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,0,0,0,0,1,1,1,0,0,1,1,0
};

static uint16_t rol16(uint16_t x, unsigned n) {
  return (uint16_t)(((uint32_t)x << n) | ((uint32_t)x >> (16 - n)));
}

static uint16_t ror16(uint16_t x, unsigned n) {
  return (uint16_t)(((uint32_t)x >> n) | ((uint32_t)x << (16 - n)));
}

static uint16_t simon_f(uint16_t x) {
  return (uint16_t)((rol16(x, 1) & rol16(x, 8)) ^ rol16(x, 2));
}

static void expand_key(uint64_t key, uint16_t rk[FULL_ROUNDS]) {

  rk[0] = (uint16_t)key;
  rk[1] = (uint16_t)(key >> 16);
  rk[2] = (uint16_t)(key >> 32);
  rk[3] = (uint16_t)(key >> 48);
  const uint16_t c = 0xfffc;
  for (unsigned i = WORDS; i < FULL_ROUNDS; ++i) {
    uint16_t tmp = ror16(rk[i - 1], 3);
    tmp ^= rk[i - 3];
    tmp ^= ror16(tmp, 1);
    rk[i] = (uint16_t)(c ^ Z0[(i - WORDS) % 62] ^ rk[i - 4] ^ tmp);
  }
}

static uint32_t encrypt(uint32_t p, const uint16_t *rk, unsigned rounds) {
  uint16_t x = (uint16_t)(p >> 16), y = (uint16_t)p;
  for (unsigned i = 0; i < rounds; ++i) {
    uint16_t t = x;
    x = (uint16_t)(y ^ simon_f(x) ^ rk[i]);
    y = t;
  }
  return ((uint32_t)x << 16) | y;
}

static uint32_t decrypt(uint32_t c, const uint16_t *rk, unsigned rounds) {
  uint16_t x = (uint16_t)(c >> 16), y = (uint16_t)c;
  for (unsigned i = rounds; i > 0; --i) {
    uint16_t t = y;
    y = (uint16_t)(x ^ simon_f(y) ^ rk[i - 1]);
    x = t;
  }
  return ((uint32_t)x << 16) | y;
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

int main(int argc, char **argv) {
  uint16_t rk[FULL_ROUNDS];
  if (argc == 1 || (argc == 2 && strcmp(argv[1], "selftest") == 0)) {
    expand_key(UINT64_C(0x1918111009080100), rk);
    uint32_t c = encrypt(UINT32_C(0x65656877), rk, FULL_ROUNDS);
    if (c != UINT32_C(0xc69be9bb) ||
        decrypt(c, rk, FULL_ROUNDS) != UINT32_C(0x65656877)) {
      fprintf(stderr, "[=^..^=] Simon32/64 vector FAILED (got %08" PRIx32 ")\n", c);
      return 1;
    }
    printf("[=^..^=] Simon32/64: 65656877 -> %08" PRIx32 " -> 65656877\n", c);
    return 0;
  }

  uint64_t rounds, key, block;
  if (argc != 5 || (strcmp(argv[1], "enc") && strcmp(argv[1], "dec")) ||
      !read_number(argv[2], 10, FULL_ROUNDS, &rounds) || rounds == 0 ||
      !read_number(argv[3], 16, UINT64_MAX, &key) ||
      !read_number(argv[4], 16, UINT32_MAX, &block)) {
    fprintf(stderr, "usage: %s [selftest | enc|dec rounds key_hex block_hex]\n", argv[0]);
    return 2;
  }
  expand_key(key, rk);
  uint32_t result = strcmp(argv[1], "enc") == 0
      ? encrypt((uint32_t)block, rk, (unsigned)rounds)
      : decrypt((uint32_t)block, rk, (unsigned)rounds);
  printf("%08" PRIx32 "\n", result);
  return 0;
}
