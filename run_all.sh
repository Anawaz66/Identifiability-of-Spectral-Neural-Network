#!/bin/sh
# Runs every check of the paper and stops at the first failure.   Usage: sh run_all.sh
set -e
python3 verify.py            > verify_output.txt
python3 independent_check.py > independent_output.txt
python3 depth4_proof.py      > depth4_output.txt
python3 pruning.py           > pruning_output.txt
gcc -O3 enumerate.c -o enumerate
: > enumerate_output.txt
./enumerate 4 4 100             >> enumerate_output.txt
./enumerate 5 5 50              >> enumerate_output.txt
./enumerate 6 6 36              >> enumerate_output.txt
./enumerate 7 7 30              >> enumerate_output.txt
./enumerate 8 8 27 pairs8.txt   >> enumerate_output.txt
./enumerate 9 9 25 pairs9.txt   >> enumerate_output.txt
python3 confirm_pairs.py pairs8.txt pairs9.txt > confirm_output.txt
cat confirm_output.txt
echo "ALL CHECKS PASSED"
