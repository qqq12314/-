#!/bin/bash

echo "===== Lab4 MPI Gaussian Elimination full test ====="
date
hostname

MPICXX=/usr/local/bin/mpicxx
MPIRUN=/usr/local/bin/mpirun

echo "MPICXX=$MPICXX"
echo "MPIRUN=$MPIRUN"

$MPICXX -O3 -std=c++17 -fopenmp main.cc -o main

for n in 512 1024 2048
do
  for p in 1 2 4 8
  do
    for mode in block cyclic
    do
      echo "----- n=$n p=$p mode=$mode -----"
      export OMP_NUM_THREADS=1
      $MPIRUN -np $p ./main $n $mode 3 1
    done
  done
done

date
