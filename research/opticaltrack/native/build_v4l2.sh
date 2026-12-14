#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../.local-models/native
cc -std=gnu11 -O2 -Wall -Wextra -Werror -fPIC -shared v4l2_capture.c -o ../.local-models/native/libotv4l2.so.tmp
mv ../.local-models/native/libotv4l2.so.tmp ../.local-models/native/libotv4l2.so
