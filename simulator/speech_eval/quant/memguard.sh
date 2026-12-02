#!/bin/sh
# usage: speech_eval/quant/memguard.sh <need_GiB> <cmd...>  -- run cmd only if MemAvailable >= 8 GiB + need (TEAM.md memory rule)
need=$1; shift
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt $((8 + need)) ]; then echo "memguard: MemAvailable ${avail} GiB < 8+${need}, skipping: $*" >&2; exit 75; fi
exec "$@"
