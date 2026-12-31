#!/bin/bash
# run_job.sh <job file> <line> <tag>: one line of a job file, optional VAR=value prefix; log and exit status under logs/r5
l=$(sed -n "${2}p" "$1"); pre=""; case "$l" in [A-Z_]*=*) pre="${l%% *}"; l="${l#* }";; esac
eval "$pre python $l" > logs/r5/$3_$2.log 2>&1; echo "$2 exit $? $l" >> logs/r5/$3_status.txt
