#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ -e /etc/NIXOS ]]; then
    zlib=$(ldd "$(.venv/bin/python -c 'import zlib; print(zlib.__file__)')" | awk '/libz.so.1 =>/ {print $3}')
    export LD_LIBRARY_PATH="$(dirname "$zlib"):$(dirname "$(gcc -print-file-name=libstdc++.so.6)")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec bash ../run.sh .venv/bin/python "${1:-adapter.py}"
