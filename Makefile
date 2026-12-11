# make test      everything that can run on a laptop
# make validate  regenerate validation/report.md
.PHONY: build test validate sync clean

CXXFLAGS = -std=c++11 -O2 -Wall -Wextra
PY ?= python3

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
	cd python && $(PY) -m biosig_rig.validate --out ../validation

clean:
	cargo clean
	rm -f cpp/rig_cli_cpp cpp/selftest
