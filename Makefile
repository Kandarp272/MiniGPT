CC = gcc
CFLAGS = -O2 -Wall -Wextra -Wno-unused-parameter
LDFLAGS = -lm

all: minigpt

minigpt: minigpt.c
	$(CC) $(CFLAGS) -o minigpt minigpt.c $(LDFLAGS)

clean:
	del /Q minigpt.exe 2>NUL || true

.PHONY: all clean
