#!/bin/bash
#PBS -N lab4_gauss_full
#PBS -l nodes=master_ubss3:ppn=8
#PBS -j oe

cd /home/s2411102/gauss
export OMP_NUM_THREADS=1
bash test_full.sh
