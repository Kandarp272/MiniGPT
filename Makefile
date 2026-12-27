CC = gcc
CFLAGS = -O2 -Wall -Wextra -Wno-unused-parameter
LDFLAGS = -lm

all: minigpt

minigpt: minigpt.c
	$(CC) $(CFLAGS) -o minigpt minigpt.c $(LDFLAGS)

ifeq ($(OS),Windows_NT)
clean:
	-del /Q /F minigpt.exe minigpt 2>NUL
else
clean:
	rm -f minigpt minigpt.exe
endif

.PHONY: all clean
