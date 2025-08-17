# BoostXML
* [BoostXML: Gradient Boosting for Extreme Multilabel Text Classification With Tail Labels](https://ieeexplore.ieee.org/document/10161991)
* This project is developed based on [AttentionXML](https://github.com/yourh/AttentionXML) and we would like to thank the authors for their support.


## Requirements
* python==3.12.11
* click==8.1.8
* numpy==2.3.1
* nltk==3.9.1
* logzero==1.7.0
* scikit-learn==1.7.1
* gensim==4.3.3
* ruamel.yaml==0.18.10
* torch==2.7.1


## Datasets

The dataset used in the paper is consistent with AttentionXML, so the dataset links here are from it.
* [EUR-Lex](https://drive.google.com/open?id=1iPGbr5-z2LogtMFG1rwwekV_aTubvAb2)
* [Wiki10-31K](https://drive.google.com/open?id=1Tv4MHQzDWTUC9hRFihRhG8_jt1h0VhnR)
* [AmazonCat-13K](https://drive.google.com/open?id=1VwHAbri6y6oh8lkpZ6sSY_b1FRNnCLFL)
* [Wiki-500K](https://drive.google.com/open?id=1bGEcCagh8zaDV0ZNGsgF0QtwjcAm0Afk)
* [Amazon-3M](https://drive.google.com/open?id=187vt5vAkGI2mS2WOMZ2Qv48YKSjNbQv4)

Download the GloVe embedding (840B,300d) and convert it to gensim format (which can be loaded by **gensim.models.KeyedVectors.load**).

We also provide a converted GloVe embedding at [here](https://drive.google.com/file/d/10w_HuLklGc8GA_FtUSdnHT8Yo1mxYziP/view?usp=sharing). 

After downloading the data, unzip them and place them in the **data** directory on the same level as **boostxml** and **attentionxml**.


## Preprocess
The data preprocessing process is consistent with AttentionXML, so you only need to run it once.

Required files:
```bash
train_raw_texts.txt
train_labels.txt
test_raw_texts.txt
test_labels.txt
```

Run preprocss.py including tokenizing the raw texts by NLTK as follows:
```bash
cd attentionxml

python preprocess.py \
--text-path ../data/Wiki10-31K/train_raw_texts.txt \
--tokenized-path ../data/Wiki10-31K/train_texts.txt \
--label-path ../data/Wiki10-31K/train_labels.txt \
--vocab-path ../data/Wiki10-31K/vocab.npy \
--emb-path ../data/Wiki10-31K/emb_init.npy \
--w2v-model ../data/glove.840B.300d.gensim

python preprocess.py \
--text-path ../data/Wiki10-31K/test_raw_texts.txt \
--tokenized-path ../data/Wiki10-31K/test_texts.txt \
--label-path ../data/Wiki10-31K/test_labels.txt \
--vocab-path ../data/Wiki10-31K/vocab.npy 
```


## Pretrain:
```bash
cd attentionxml

python main.py --data-cnf configure/datasets/EUR-Lex.yaml --model-cnf configure/models/AttentionXML-EUR-Lex.yaml -t 0
python main.py --data-cnf configure/datasets/EUR-Lex.yaml --model-cnf configure/models/AttentionXML-EUR-Lex.yaml -t 1
python main.py --data-cnf configure/datasets/EUR-Lex.yaml --model-cnf configure/models/AttentionXML-EUR-Lex.yaml -t 2
```

For the other datasets, you will need to modify the corresponding dataset and model configuration files.

For larger datasets (e.g. Wiki-500K and Amazon-3M), the model name is changed to FastAttentionXML.


## Train and Predict

Train and predict with an ensemble:
```bash
cd boostxml

python main.py --data-cnf configure/datasets/EUR-Lex.yaml --model-cnf configure/models/BoostXML-EUR-Lex.yaml -t 0
python main.py --data-cnf configure/datasets/EUR-Lex.yaml --model-cnf configure/models/BoostXML-EUR-Lex.yaml -t 1
python main.py --data-cnf configure/datasets/EUR-Lex.yaml --model-cnf configure/models/BoostXML-EUR-Lex.yaml -t 2
python ensemble.py -p BoostXML-EUR-Lex -t 3
```

Or do prediction only with option "--mode eval".


## Evaluation

```bash
python evaluation.py --results results/BoostXML-EUR-Lex-Ensemble-labels.npy --targets ../data/EUR-Lex/test_labels.npy --train-labels ../data/EUR-Lex/train_labels.npy
```


## Note
On some datasets, such as Wiki10-31K, training may occasionally be unstable, if you encounter poor results, try changing the random seed and running again.


## Pleace feel free to cite:
```
@article{li2023boostxml,
  title={Boostxml: gradient boosting for extreme multilabel text classification with tail labels},
  author={Li, Fengzhi and Zuo, Yuan and Lin, Hao and Wu, Junjie},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  volume={35},
  number={11},
  pages={15292--15305},
  year={2023},
  publisher={IEEE}
}
```