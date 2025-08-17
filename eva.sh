#!/bin/bash
#SBATCH -J eva
#SBATCH -p cpu-low
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o log/evaluation.txt

python evaluation.py --results results/BoostXML-Wiki10-31K-Tree-1-labels.npy --targets ../data/Wiki10-31K/test_labels.npy --train-labels ../data/Wiki10-31K/train_labels.npy

python ensemble.py -p BoostXML-Wiki10-31K -t 3

python evaluation.py --results results/BoostXML-Wiki10-31K-Ensemble-labels.npy --targets ../data/Wiki10-31K/test_labels.npy --train-labels ../data/Wiki10-31K/train_labels.npy >> results/BoostXML-Wiki10-31K-Ensemble-evaluation.txt