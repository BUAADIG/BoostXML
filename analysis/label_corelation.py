import os
import re
import sys
import torch
import numpy as np
from sklearn.manifold import TSNE

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils import get_mlb, get_tail_labels

def global_label_corelation(dataset):
    bin_path = "../data/{}/labels_binarizer".format(dataset)
    mlb = get_mlb(bin_path)
    tail_labels = get_tail_labels(dataset)

    model = torch.load("../models/AttentionXML-{}".format(dataset), map_location=torch.device("cpu"))
    attention_weight = model["attention.attention.weight"]
    if not os.path.exists("label_corelation/"):
        os.makedirs("label_corelation/")
    f =  open("label_corelation/global_label_corelation.txt", "w")
    for index in range(attention_weight.shape[0]):
        label_name = mlb.classes_[index]
        if mlb.classes_[index] in tail_labels:
            f.write(label_name + '  tail\n')
        else:
            f.write(label_name + '  head\n')

        label_emb = attention_weight[index]
        score = torch.matmul(label_emb, attention_weight.T)
        top10_score, top10_index = torch.topk(score, 11)
        for top_index, label_cor_index in enumerate(top10_index):
            if top_index == 0:
                continue
            label_cor_name = mlb.classes_[int(label_cor_index)]
            f.write("\t{}  {}\n".format(label_cor_name, top10_score[top_index]))
        f.write("="*30 + '\n')

        if index % 1000 == 0:
            print(index)
    f.close()

def label_tsne(dataset):
    bin_path = "../data/{}/labels_binarizer".format(dataset)
    mlb = get_mlb(bin_path)
    tail_labels = get_tail_labels(dataset)

    model = torch.load("../models/AttentionXML-{}".format(dataset), map_location=torch.device("cpu"))
    attention_weight = model["attention.attention.weight"]

    if not os.path.exists("label_corelation/"):
        os.makedirs("label_corelation/")
    if not os.path.exists("label_corelation/attention_weight_tsne.npy"):
        tsne = TSNE(n_jobs=-1, perplexity=50, init='pca')
        attention_weight_tsne = tsne.fit_transform(attention_weight.numpy())
        np.save("label_corelation/attention_weight_tsne.npy", attention_weight_tsne)
    else:
        attention_weight_tsne = np.load("label_corelation/attention_weight_tsne.npy")

    head_attention = []
    tail_attention = []
    head_meaning = []
    tail_meaning = []

    for index, attention in enumerate(attention_weight_tsne):
        label_trans = mlb.classes_[index]

        # 去除难以画出的字符，只保留英文
        label_name = label_trans
        label_name_re = re.sub('[^a-zA-Z]','',label_name)
        if label_name != label_name_re:
            label_name = str(label_trans) + " " + label_name_re

        if label_trans in tail_labels:
            tail_attention.append(attention)
            tail_meaning.append(label_name)
        else:
            head_attention.append(attention)
            head_meaning.append(label_name)

    head_attention = np.array(head_attention)
    tail_attention = np.array(tail_attention)
    print(head_attention.shape, tail_attention.shape)

    plt.figure(figsize=(24, 16))

    plt.scatter(tail_attention[:,0],tail_attention[:,1], c="g", cmap='brg', s=20, alpha=0.5, marker='8', linewidth=0)
    for index in range(len(tail_attention)):
        label_name = tail_meaning[index]
        plt.annotate(label_name, (tail_attention[:,0][index],tail_attention[:,1][index]), fontsize=1)

    plt.scatter(head_attention[:,0],head_attention[:,1], c="r", cmap='brg', s=20, alpha=0.5, marker='8', linewidth=0)
    for index in range(len(head_attention)):
        label_name = head_meaning[index]
        plt.annotate(label_name, (head_attention[:,0][index],head_attention[:,1][index]), fontsize=1)

    plt.savefig("label_corelation/label_attention_tsne.pdf")