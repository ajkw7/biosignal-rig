#!/bin/sh
# cpp/biosig.hpp is the single source of truth; the Arduino sketch folder needs its own copy
# (the Arduino IDE only sees files inside the sketch directory). Run after editing the header.
set -e
cd "$(dirname "$0")/.."
cp cpp/biosig.hpp firmware/arduino/biosig_rig/biosig.hpp
echo "synced cpp/biosig.hpp -> firmware/arduino/biosig_rig/biosig.hpp"
