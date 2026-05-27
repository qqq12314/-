#!/bin/bash

echo "===== Lab4 MPI + OpenMP + SIMD hybrid test ====="
date
hostname

MPICXX=/usr/local/bin/mpicxx
MPIRUN=/usr/local/bin/mpirun

$MPICXX -O3 -std=c++17 -fopenmp main.cc -o main

for n in 1024 2048
do
  for mode in block cyclic
  do
    for cfg in "1 8" "2 4" "4 2" "8 1"
    do
      set -- $cfg
      p=$1
      t=$2
      echo "----- n=$n mode=$mode mpi_proc=$p omp_threads=$t -----"
      export OMP_NUM_THREADS=$t
      $MPIRUN -np $p ./main $n $mode 3 $t
    done
  done
done

date
