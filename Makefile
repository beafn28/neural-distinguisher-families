CC      ?= gcc
CFLAGS  ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
BINARIES = speck simon speck64 simon64 present gift64

all: $(BINARIES)

speck: speck.c
	$(CC) $(CFLAGS) $< -o $@
simon: simon.c
	$(CC) $(CFLAGS) $< -o $@
speck64: speck64.c
	$(CC) $(CFLAGS) $< -o $@
simon64: simon64.c
	$(CC) $(CFLAGS) $< -o $@
present: present.c
	$(CC) $(CFLAGS) $< -o $@
gift64: gift64.c
	$(CC) $(CFLAGS) $< -o $@

selftest: $(BINARIES)
	./speck selftest
	./simon selftest
	./speck64 selftest
	./simon64 selftest
	./present selftest
	./gift64 selftest

clean:
	rm -f $(BINARIES)

.PHONY: all selftest clean
