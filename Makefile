CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Werror
LDFLAGS ?= -lm

BIN := native/c/cernibundus_o1_s4
SRC := native/c/cernibundus_o1_s4.c
HEADERS := $(wildcard native/c/*.inc.c)
PREFIX ?= $(HOME)/.local

.PHONY: all check install clean

all: $(BIN)

$(BIN): $(SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

check:
	./scripts/check.sh

install: all
	@set -eu; \
	umask 022; \
	mkdir -p "$(PREFIX)/bin" "$(PREFIX)/share/cerno/models"; \
	for d in "$(PREFIX)" "$(PREFIX)/bin" "$(PREFIX)/share" "$(PREFIX)/share/cerno" "$(PREFIX)/share/cerno/models"; do \
		[ -O "$$d" ] && chmod go-w "$$d" || true; \
	done; \
	run_install() { \
		tmp_cur=""; \
		trap '[ -n "$$tmp_cur" ] && rm -f "$$tmp_cur" || true' EXIT INT TERM; \
		atomic_file() { \
			mode="$$1"; src="$$2"; dst="$$3"; \
			if [ -d "$$dst" ] && [ ! -L "$$dst" ]; then \
				echo "Refusing to overwrite directory: $$dst" >&2; exit 1; \
			fi; \
			dir="$${dst%/*}"; base="$${dst##*/}"; \
			tmp_cur="$$dir/.$$base.tmp.$$$$"; \
			install -m "$$mode" "$$src" "$$tmp_cur"; \
			mv -Tf "$$tmp_cur" "$$dst"; \
			tmp_cur=""; \
		}; \
		atomic_link() { \
			target="$$1"; dst="$$2"; \
			if [ -d "$$dst" ] && [ ! -L "$$dst" ]; then \
				echo "Refusing to overwrite directory: $$dst" >&2; exit 1; \
			fi; \
			dir="$${dst%/*}"; base="$${dst##*/}"; \
			tmp_cur="$$dir/.$$base.lnk.$$$$"; \
			rm -f "$$tmp_cur"; \
			ln -s "$$target" "$$tmp_cur"; \
			mv -Tf "$$tmp_cur" "$$dst"; \
			tmp_cur=""; \
		}; \
		rm -f "$(PREFIX)/share/cerno/install_manifest.json"; \
		atomic_file 755 "$(BIN)" "$(PREFIX)/bin/cerno"; \
		for lnk in cerno-monitor-guard cerno-post-hook cerno-acp-harness cerno-exec cerno-bash-delegate; do \
			atomic_link cerno "$(PREFIX)/bin/$$lnk"; \
		done; \
		atomic_file 755 code/cerno_telemetry.py "$(PREFIX)/share/cerno/cerno_telemetry.py"; \
		for f in cerno_telemetry_patterns.py cerno_telemetry_scrub.py \
			cerno_telemetry_upload.py cerno_telemetry_pull.py cerno_mcp.py; do \
			atomic_file 644 "code/$$f" "$(PREFIX)/share/cerno/$$f"; \
		done; \
		atomic_link ../share/cerno/cerno_telemetry.py "$(PREFIX)/bin/cerno-telemetry"; \
		src_model=""; \
		if [ -f models/cernibundus_ssm.int8.cerno ]; then \
			src_model="models/cernibundus_ssm.int8.cerno"; \
		elif [ -f runs/s4_preeos_v4/ssm/cernibundus_ssm.int8.cerno ]; then \
			src_model="runs/s4_preeos_v4/ssm/cernibundus_ssm.int8.cerno"; \
		fi; \
		if [ -n "$$src_model" ]; then \
			if [ -f "$$src_model.cutoffs" ]; then \
				atomic_file 644 "$$src_model.cutoffs" "$(PREFIX)/share/cerno/models/cernibundus_ssm.int8.cerno.cutoffs"; \
			else \
				rm -f "$(PREFIX)/share/cerno/models/cernibundus_ssm.int8.cerno.cutoffs"; \
			fi; \
			atomic_file 644 "$$src_model" "$(PREFIX)/share/cerno/models/cernibundus_ssm.int8.cerno"; \
		fi; \
		trap - EXIT INT TERM; \
	}; \
	if command -v flock >/dev/null 2>&1; then \
		( flock -x 9; run_install ) 9>>"$(PREFIX)/share/cerno/.install.lock"; \
	else \
		run_install; \
	fi

clean:
	rm -f $(BIN)
