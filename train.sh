for i in 0 1
do
    python main.py --data-cnf configure/datasets/Wiki10-31K.yaml --model-cnf configure/models/BoostXML-Wiki10-31K.yaml -t $i
done