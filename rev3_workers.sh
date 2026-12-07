#!/bin/bash
cd /home/claude/work
export CUTOFF_MIN=100000 CHUNK_T0=$(date +%s)
( python3 run_exp.py noisesweep 0,1,2 >> logs/noisesweep.log 2>&1; echo "DONE A noisesweep" >> logs/r3.log
  python3 run_exp.py dpattacker 0,1,2 >> logs/dpattacker.log 2>&1; echo "DONE A dpattacker" >> logs/r3.log ) &
( python3 run_exp.py dpattacker 0,1,2 >> logs/dpattacker.log 2>&1; echo "DONE B dpattacker" >> logs/r3.log
  for v in r30e1+ft+bs256 r40e2+ft+bs256 r40e2lr1+ft+bs256 r60e3lr1+ft+bs256; do python3 tune.py $v >> logs/tune256.log 2>&1; done; echo "DONE B tune" >> logs/r3.log
  python3 run_exp.py noisesweep 2,1,0 >> logs/noisesweep.log 2>&1; echo "DONE B noisesweep" >> logs/r3.log ) &
wait; echo "ALL_DONE $(date)" >> logs/r3.log
