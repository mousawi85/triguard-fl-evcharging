#!/bin/bash
# usage: chunk.sh <block> [<block> ...] ; each block resumes from cache; stops at cutoff
cd /home/claude/work
export CUTOFF_MIN=80; export CHUNK_T0=$(date +%s)
for b in "$@"; do
  python3 run_exp.py $b >> logs/$b.log 2>&1; rc=$?
  if [ $rc -eq 3 ]; then echo "CHUNK_CUTOFF $b" >> logs/streams.log; exit 0; fi
  if [ $rc -ne 0 ]; then echo "CHUNK_ERROR $b rc=$rc" >> logs/streams.log; exit 1; fi
  echo "BLOCK_DONE $b" >> logs/streams.log
done
