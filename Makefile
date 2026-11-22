CC ?= gcc
CFLAGS ?= -O3 -mavx2 -mfma -std=c11 -Wall -Wextra -Werror
LDFLAGS ?= -lm

BIN := native/c/cernibundus_o1_s4
SRC := native/c/cernibundus_o1_s4.c
HEADERS := native/c/command_attention.inc.c native/c/capture_telemetry.inc.c
PREFIX ?= $(HOME)/.local

.PHONY: all check install clean

all: $(BIN)

$(BIN): $(SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

check:
	./scripts/check.sh

install: all
	mkdir -p $(PREFIX)/bin $(PREFIX)/share/cerno/models
	install -m 755 $(BIN) $(PREFIX)/bin/cerno
	ln -sf cerno $(PREFIX)/bin/cerno-monitor-guard
	ln -sf cerno $(PREFIX)/bin/cerno-post-hook
	ln -sf cerno $(PREFIX)/bin/cerno-acp-harness
	install -m 755 code/cerno_telemetry.py $(PREFIX)/share/cerno/cerno_telemetry.py
	install -m 644 code/cerno_telemetry_patterns.py code/cerno_telemetry_scrub.py \
		code/cerno_telemetry_upload.py code/cerno_telemetry_pull.py \
		code/cerno_mcp.py $(PREFIX)/share/cerno/
	ln -sf ../share/cerno/cerno_telemetry.py $(PREFIX)/bin/cerno-telemetry
	@if [ -f models/cernibundus_ssm.int8.cerno ]; then \
		install -m 644 models/cernibundus_ssm.int8.cerno $(PREFIX)/share/cerno/models/cernibundus_ssm.int8.cerno; \
	elif [ -f runs/s4_preeos_v4/ssm/cernibundus_ssm.int8.cerno ]; then \
		install -m 644 runs/s4_preeos_v4/ssm/cernibundus_ssm.int8.cerno $(PREFIX)/share/cerno/models/cernibundus_ssm.int8.cerno; \
	fi

clean:
	rm -f $(BIN)
