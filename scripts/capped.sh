#!/bin/sh
# Runs a command with at most 10 GB of RAM (or $MEM, such as MEM=6G) and no swap, so that a memory
# mistake ends the command and not the terminal session. Usage: scripts/capped.sh COMMAND...
exec systemd-run --user --scope -q -p MemoryMax="${MEM:-10G}" -p MemorySwapMax=0 "$@"
