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
clean:
	-del /Q /F minigpt.exe minigpt 2>NUL
else
clean:
	rm -f minigpt minigpt.exe
endif

.PHONY: all clean fast
