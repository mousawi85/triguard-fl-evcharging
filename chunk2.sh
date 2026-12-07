#!/bin/bash
# usage: chunk2.sh block:seeds [block:seeds ...] ; resumes from cache; stops at cutoff
cd /home/claude/work
export CUTOFF_MIN=80; export CHUNK_T0=$(date +%s)
for bs in "$@"; do
  b=${bs%%:*}; s=${bs#*:}
  python3 run_exp.py $b $s >> logs/$b.log 2>&1; rc=$?
  if [ $rc -eq 3 ]; then echo "CHUNK_CUTOFF $b" >> logs/streams.log; exit 0; fi
  if [ $rc -ne 0 ]; then echo "CHUNK_ERROR $b rc=$rc" >> logs/streams.log; exit 1; fi
  echo "BLOCK_DONE $b" >> logs/streams.log
done
