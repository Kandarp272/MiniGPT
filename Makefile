CC = gcc
CFLAGS = -O2 -Wall -Wextra -Wno-unused-parameter
FAST_CFLAGS = -O3 -march=native -ffast-math -Wall -Wextra -Wno-unused-parameter
LDFLAGS = -lm

all: minigpt

minigpt: minigpt.c
	$(CC) $(CFLAGS) -o minigpt minigpt.c $(LDFLAGS)

fast: minigpt.c
	$(CC) $(FAST_CFLAGS) -o minigpt minigpt.c $(LDFLAGS)

ifeq ($(OS),Windows_NT)
EXEEXT = .exe
TEST_RUN = ./test_minigpt.exe
clean:
	-del /Q /F minigpt.exe minigpt test_minigpt.exe test_minigpt 2>NUL
else
EXEEXT =
TEST_RUN = ./test_minigpt
clean:
	rm -f minigpt minigpt.exe test_minigpt test_minigpt.exe
endif

test_minigpt$(EXEEXT): test_minigpt.c minigpt.c
	$(CC) $(CFLAGS) -o test_minigpt$(EXEEXT) test_minigpt.c $(LDFLAGS)

test: test_minigpt$(EXEEXT)
	$(TEST_RUN)

.PHONY: all clean fast test
