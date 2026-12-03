# Build bridge_ai.c into libSkirmishAI.so.
# Usage: make (the engine headers are in include/, see include/README.md)
# Called automatically by installation.build_bridge_ai().

INTERFACE_DIR  = include
CC             = gcc
CFLAGS         = -fPIC -shared -O2 -std=c99 -lm \
                 -DBUILDING_AI -DBUILDING_SKIRMISH_AI \
                 -I$(INTERFACE_DIR)
TARGET         = libSkirmishAI.so

$(TARGET): bridge_ai.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGET)

.PHONY: clean
