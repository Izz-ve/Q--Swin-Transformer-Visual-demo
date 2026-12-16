#!/usr/bin/env bash
# macOS: double-click this file in Finder to start QuGEN (it opens a Terminal window).
# If macOS says it can't be opened, right-click it > Open > Open (needed once).
cd "$(dirname "$0")"
bash ./run.sh "$@"
status=$?
if [ $status -ne 0 ]; then echo; read -n 1 -s -r -p "Something went wrong (see above). Press any key to close."; fi
