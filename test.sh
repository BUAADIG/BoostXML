#!/bin/bash
#SBATCH -J test
#SBATCH -p gpu-low
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH -o log/infofile.txt
#SBATCH -e log/errfile.txt

python main.py --data-cnf configure/datasets/EUR-Lex.yaml --model-cnf configure/models/BoostXML-EUR-Lex.yaml --mode eval -t 0
