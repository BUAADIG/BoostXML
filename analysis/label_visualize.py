import os
import math
import pickle
import random
import joblib
import numpy as np
from pathlib import Path
from ruamel.yaml import YAML
from sklearn.manifold import TSNE
from sklearn.preprocessing import MultiLabelBinarizer

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils import get_mlb, get_right_labels

# 读取在预测过程中存储的模型中间结果
def get_embeddings(index):
    attn_out = np.load("drawing_data/attn_out/{}.npy".format(index))
    if os.path.exists("drawing_data/linear_out/0_{}.npy".format(index)):
        linear_out = np.load("drawing_data/linear_out/0_{}.npy".format(index))
    else:
        linear_out = None
    rnn_out = np.load("drawing_data/rnn_out/{}.npy".format(index))
    return attn_out, linear_out, rnn_out

# 读取最后两个batch的结果并画图
def tsne_batch(dataset):
    bin_path = "../data/{}/labels_binarizer".format(dataset)
    mlb = get_mlb(bin_path)
    train_labels_raw = np.load("../data/{}/train_labels.npy".format(dataset), allow_pickle=True)
    train_labels = mlb.transform(train_labels_raw).A
    right_labels_raw = get_right_labels(dataset)
    right_labels = mlb.transform(right_labels_raw).A

    label_batch = []
    attn_out_batch = []
    linear_out_batch = []
    index_batch = []

    yaml = YAML(typ='safe')
    data_cnf = yaml.load(Path("../configure/datasets/{}.yaml".format(dataset)))
    model_cnf = yaml.load(Path("../configure/models/AttentionXML-{}.yaml".format(dataset)))
    batch_size = model_cnf["predict"]["batch_size"]
    batch_all = math.ceil(len(train_labels_raw) / batch_size)
    batch_index_choice = range(batch_all - 2, batch_all)

    # 分别画原始标签，预测正确的标签和随机采样的300个负样本标签
    for batch_index in batch_index_choice:
        for b_index in range(batch_size):
            index = batch_index * batch_size + b_index
            try:
                attn_out, linear_out, rnn_out = get_embeddings(index)
            except:
                break

            real_label = [int(i) for i in train_labels[index]]
            right_label = [int(i) for i in right_labels[index]]
            for i, label in enumerate(real_label):
                if label:
                    insert = True
                else:
                    if random.random() <= 300 / len(mlb.classes_):
                        insert = True
                    else:
                        insert = False

                if insert:
                    if right_label[i]:
                        label = 2
                    label_batch.append(label)
                    attn_out_batch.append(attn_out[i])
                    index_batch.append(index)
                    if linear_out is not None:
                        linear_out_batch.append(linear_out[i])

    attn_out_batch = np.array(attn_out_batch)
    linear_out_batch = np.array(linear_out_batch)

    print(len(label_batch))
    print(attn_out_batch.shape)
    if len(linear_out_batch):
        print(linear_out_batch.shape)

    if not os.path.exists("images/"):
        os.makedirs("images/")

    if len(linear_out_batch) == 0:
        fig1 = plt.figure(figsize=(24, 16))
        tsne = TSNE(n_jobs=-1, perplexity=50, init='pca')
        attn_out_batch_tsne = tsne.fit_transform(attn_out_batch)
        visualize_batch(attn_out_batch_tsne, label_batch, index_batch)
    else:
        fig1 = plt.figure(figsize=(48, 16))
        plt.subplot(1,2,1)
        tsne = TSNE(n_jobs=-1, perplexity=50, init='pca')
        attn_out_batch_tsne = tsne.fit_transform(attn_out_batch)
        visualize_batch(attn_out_batch_tsne, label_batch, index_batch)
        
        plt.subplot(1,2,2)
        tsne = TSNE(n_jobs=-1, perplexity=50, init='pca')
        linear_out_batch_tsne = tsne.fit_transform(linear_out_batch)
        visualize_batch(linear_out_batch_tsne, label_batch, index_batch)

    plt.savefig("images/train_final_batch.pdf")

def visualize_batch(embedding, labels_raw, index_list):
    labels = [int(i) for i in labels_raw]
    right_embedding = []
    real_embedding = []
    negative_embedding = []
    right_index_list = []

    for index, label in enumerate(labels):
        if label == 1:
            real_embedding.append(embedding[index])
        elif label == 2:
            right_embedding.append(embedding[index])
            right_index_list.append(index_list[index])
        else:
            negative_embedding.append(embedding[index])

    right_embedding = np.array(right_embedding)
    real_embedding = np.array(real_embedding)
    negative_embedding = np.array(negative_embedding)

    plt.scatter(negative_embedding[:,0],negative_embedding[:,1], c="g", cmap='brg', s=10, alpha=0.2, marker='8', linewidth=0)
    if len(real_embedding):
        plt.scatter(real_embedding[:,0],real_embedding[:,1], c="purple", cmap='brg', s=20, alpha=0.5, marker='8', linewidth=0)
    if len(right_embedding):
        plt.scatter(right_embedding[:,0],right_embedding[:,1], c="r", cmap='brg', s=20, alpha=0.5, marker='8', linewidth=0)
    
    for i in range(len(embedding)):
        index = index_list[i]
        plt.annotate(str(index),(embedding[:,0][i],embedding[:,1][i]), fontsize=1)

# 对于每一个样本，画出其attention的上层输出与每个label的表征的分布图
def tsne_word(dataset):
    bin_path = "../data/{}/labels_binarizer".format(dataset)
    mlb = get_mlb(bin_path)
    train_labels_raw = np.load("../data/{}/train_labels.npy".format(dataset), allow_pickle=True)
    train_labels = mlb.transform(train_labels_raw).A
    right_labels_raw = get_right_labels(dataset)
    right_labels = mlb.transform(right_labels_raw).A

    yaml = YAML(typ='safe')
    data_cnf = yaml.load(Path("../configure/datasets/{}.yaml".format(dataset)))
    model_cnf = yaml.load(Path("../configure/models/AttentionXML-{}.yaml".format(dataset)))
    batch_size = model_cnf["predict"]["batch_size"]
    batch_all = math.ceil(len(train_labels_raw) / batch_size)
    batch_index_choice = range(batch_all - 2, batch_all)

    for batch_index in batch_index_choice:
        for b_index in range(batch_size):
            index = batch_index * batch_size + b_index

            label_batch = []
            label_batch_att = []
            attn_out_batch = []
            linear_out_batch = []
            real_label_name_batch = []
            right_label_name_batch = []

            try:
                attn_out, linear_out, rnn_out = get_embeddings(index)
            except:
                break

            real_label = [int(i) for i in train_labels[index]]
            right_label = [int(i) for i in right_labels[index]]
            real_label_name = []
            right_label_name = []
            for i, label in enumerate(real_label):
                if label:
                    insert = True
                else:
                    if random.random() <= 300 / len(mlb.classes_):
                        insert = True
                    else:
                        insert = False

                if insert:
                    if right_label[i]:
                        label = 2
                        right_label_name.append(mlb.classes_[i])
                    else:
                        real_label_name.append(mlb.classes_[i])
                    label_batch.append(label)
                    label_batch_att.append(label)
                    attn_out_batch.append(attn_out[i])
                    # linear_out_batch.append(linear_out[i])

            real_label_name_batch.append(real_label_name)
            right_label_name_batch.append(right_label_name)

            for rnn_out_i in rnn_out:
                attn_out_batch.append(rnn_out_i)
                label_batch_att.append(3)

            attn_out_batch = np.array(attn_out_batch)
            # linear_out_batch = np.array(linear_out_batch)

            print(len(label_batch))
            print(len(label_batch_att))
            print(attn_out_batch.shape)
            # print(linear_out_batch.shape)

            if not os.path.exists("images/"):
                os.makedirs("images/")

            fig1 = plt.figure(figsize=(12, 8))

            tsne = TSNE(n_jobs=-1, perplexity=50, init='pca')
            attn_out_batch_tsne = tsne.fit_transform(attn_out_batch)
            visualize_word(dataset, attn_out_batch_tsne, label_batch_att, index, real_label_name_batch, right_label_name_batch)
        
            if not os.path.exists("images/word_see/"):
                os.makedirs("images/word_see/")
            plt.savefig("images/word_see/{}.pdf".format(index))

def visualize_word(dataset, embedding, labels_raw, index=None, real_label_name_batch=None, right_label_name_batch=None):
    labels = [int(i) for i in labels_raw]
    feature_embedding = []
    right_embedding = []
    real_embedding = []
    negative_embedding = []

    for index, label in enumerate(labels):
        if label == 1:
            real_embedding.append(embedding[index])
        elif label == 2:
            right_embedding.append(embedding[index])
        elif label == 3:
            feature_embedding.append(embedding[index])
        else:
            negative_embedding.append(embedding[index])

    right_embedding = np.array(right_embedding)
    real_embedding = np.array(real_embedding)
    negative_embedding = np.array(negative_embedding)

    plt.scatter(negative_embedding[:,0],negative_embedding[:,1], c="g", cmap='brg', s=10, alpha=0.2, marker='8', linewidth=0)

    if len(real_embedding):
        plt.scatter(real_embedding[:,0],real_embedding[:,1], c="purple", cmap='brg', s=20, alpha=0.5, marker='8', linewidth=0)
        if real_label_name_batch is not None:
            for i,index in enumerate(range(len(real_embedding))):
                label = real_label_name_batch[0][index]
                plt.annotate(label,(real_embedding[:,0][i],real_embedding[:,1][i]), fontsize=1)

    if len(right_embedding):
        plt.scatter(right_embedding[:,0],right_embedding[:,1], c="r", cmap='brg', s=20, alpha=0.5, marker='8', linewidth=0)
        if right_label_name_batch is not None:
            for i,index in enumerate(range(len(right_embedding))):
                label = right_label_name_batch[0][index]
                plt.annotate(label,(right_embedding[:,0][i],right_embedding[:,1][i]), fontsize=1)

    if feature_embedding:
        feature_embedding = np.array(feature_embedding)
        plt.scatter(feature_embedding[:,0],feature_embedding[:,1], c="black", cmap='brg', s=10, alpha=0.5, marker='8', linewidth=0)

        train_x = np.load("../data/{}/train_texts.npy".format(dataset))
        train_x_instance = train_x[index]
        vocab_path = "../data/{}/vocab.npy".format(dataset)
        vocab_transfer = np.load(vocab_path)
        for i,index in enumerate(range(len(feature_embedding))):
            word = vocab_transfer[train_x_instance[index]]
            plt.annotate(word,(feature_embedding[:,0][i],feature_embedding[:,1][i]), fontsize=1)

if __name__ == "__main__":
    tsne_batch()