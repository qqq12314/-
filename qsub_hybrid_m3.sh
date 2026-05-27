#!/bin/bash
#PBS -N lab4_gauss_hybrid
#PBS -l nodes=master_ubss3:ppn=8
#PBS -j oe

cd /home/s2411102/gauss
bash test_hybrid.sh
