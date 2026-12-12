#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FULL_ROUNDS 44u
#define KEY_WORDS 4u

static const uint8_t Z3[62] = {
  1,1,0,1,1,0,1,1,1,0,1,0,1,1,0,0,0,1,1,0,0,1,0,1,1,1,1,0,0,0,0,0,
  0,1,0,0,1,0,0,0,1,0,1,0,0,1,1,1,0,0,1,1,0,1,0,0,0,0,1,1,1,1
};

static uint32_t rol32(uint32_t x, unsigned n) { return (x << n) | (x >> (32 - n)); }
static uint32_t ror32(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }
static uint32_t simon_f(uint32_t x) { return (rol32(x, 1) & rol32(x, 8)) ^ rol32(x, 2); }

static void expand_key(const uint32_t key[KEY_WORDS], uint32_t rk[FULL_ROUNDS]) {
  for (unsigned i = 0; i < KEY_WORDS; ++i) rk[i] = key[i];
  const uint32_t c = 0xfffffffc;
  for (unsigned i = KEY_WORDS; i < FULL_ROUNDS; ++i) {
    uint32_t tmp = ror32(rk[i - 1], 3);
    tmp ^= rk[i - 3];
    tmp ^= ror32(tmp, 1);
    rk[i] = c ^ Z3[(i - KEY_WORDS) % 62] ^ rk[i - 4] ^ tmp;
  }
}

static uint64_t encrypt(uint64_t p, const uint32_t *rk, unsigned rounds) {
  uint32_t x = (uint32_t)(p >> 32), y = (uint32_t)p;
  for (unsigned i = 0; i < rounds; ++i) {
    uint32_t t = x;
    x = y ^ simon_f(x) ^ rk[i];
    y = t;
  }
  return ((uint64_t)x << 32) | y;
}

static uint64_t decrypt(uint64_t c, const uint32_t *rk, unsigned rounds) {
  uint32_t x = (uint32_t)(c >> 32), y = (uint32_t)c;
  for (unsigned i = rounds; i > 0; --i) {
    uint32_t t = y;
    y = x ^ simon_f(y) ^ rk[i - 1];
    x = t;
  }
  return ((uint64_t)x << 32) | y;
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

static int read_key128(const char *s, uint32_t key[KEY_WORDS]) {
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
  for (unsigned w = 0; w < KEY_WORDS; ++w) {
    char word[9];
    memcpy(word, buf + (KEY_WORDS - 1 - w) * 8, 8);
    word[8] = 0;
    key[w] = (uint32_t)strtoul(word, NULL, 16);
  }
  return 1;
}

int main(int argc, char **argv) {
  uint32_t rk[FULL_ROUNDS];
  if (argc == 1 || (argc == 2 && strcmp(argv[1], "selftest") == 0)) {
    uint32_t key[4];
    read_key128("1b1a1918131211100b0a090803020100", key);
    expand_key(key, rk);
    uint64_t c = encrypt(UINT64_C(0x656b696c20646e75), rk, FULL_ROUNDS);
    if (c != UINT64_C(0x44c8fc20b9dfa07a) ||
        decrypt(c, rk, FULL_ROUNDS) != UINT64_C(0x656b696c20646e75)) {
      fprintf(stderr, "[=^..^=] Simon64/128 vector FAILED (got %016" PRIx64 ")\n", c);
      return 1;
    }
    printf("[=^..^=] Simon64/128: 656b696c20646e75 -> %016" PRIx64 "\n", c);
    return 0;
  }

  uint64_t rounds, block;
  uint32_t key[4];
  if (argc != 5 || (strcmp(argv[1], "enc") && strcmp(argv[1], "dec")) ||
      !read_u64(argv[2], 10, FULL_ROUNDS, &rounds) || rounds == 0 ||
      !read_key128(argv[3], key) ||
      !read_u64(argv[4], 16, UINT64_MAX, &block)) {
    fprintf(stderr, "usage: %s [selftest | enc|dec rounds key_hex(<=32) block_hex(<=16)]\n", argv[0]);
    return 2;
  }
  expand_key(key, rk);
  uint64_t result = strcmp(argv[1], "enc") == 0
      ? encrypt(block, rk, (unsigned)rounds)
      : decrypt(block, rk, (unsigned)rounds);
  printf("%016" PRIx64 "\n", result);
  return 0;
}
