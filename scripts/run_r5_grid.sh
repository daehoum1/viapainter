#!/bin/bash
# one job of jobs_r5_grid.txt; log named after the line number
n=$1; l=$(sed -n "${n}p" jobs_r5_grid.txt); eval "python $l" > logs/r5/grid_$n.log 2>&1; echo "$n exit $? $l" >> logs/r5/grid_status.txt
