# make test      everything that can run on a laptop
# make validate  regenerate validation/report.md; MIT-BIH rows are kept unless MITDB_DIR=<dir> [MITDB_RECORDS="100 101"] is given
.PHONY: build test validate sync clean

CXXFLAGS = -std=c++11 -O2 -Wall -Wextra
PY ?= uv run python

build:
	cargo build --release -p biosig-cli
	g++ $(CXXFLAGS) -o cpp/rig_cli_cpp cpp/rig_cli.cpp
	g++ $(CXXFLAGS) -o cpp/selftest cpp/selftest.cpp

sync:
	./scripts/sync_header.sh

test: build
	cargo test -p biosig-core
	cargo build -p biosig-core --no-default-features   # proves the library itself uses no std
	./cpp/selftest
	cd python && $(PY) -m pytest -q tests

validate: build
	cd python && $(PY) -m biosig_rig.validate --out ../validation $(if $(MITDB_DIR),--mitdb-dir $(abspath $(MITDB_DIR)) $(if $(MITDB_RECORDS),--records $(MITDB_RECORDS)))

clean:
	cargo clean
	rm -f cpp/rig_cli_cpp cpp/selftest
