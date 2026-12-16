#!/usr/bin/env bash
# macOS: double-click to start QuGEN and share it with everyone on the same Wi-Fi.
# The Terminal window shows the address to give out, e.g. http://192.168.1.23:5050
# If macOS asks whether Python may accept incoming connections, click Allow.
cd "$(dirname "$0")"
bash ./run.sh --lan "$@"
status=$?
if [ $status -ne 0 ]; then echo; read -n 1 -s -r -p "Something went wrong (see above). Press any key to close."; fi
