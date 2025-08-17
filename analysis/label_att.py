import os
import sys
import math
import pickle
import joblib
import random
import numpy as np
from pathlib import Path
from ruamel.yaml import YAML
from sklearn.preprocessing import MultiLabelBinarizer

from utils import get_mlb, get_right_labels, get_tail_labels

# 获取原始训练集原始标签转换之后的结果
def get_train_label_transfer(dataset):
    bin_path = "../data/{}/labels_binarizer".format(dataset)
    mlb = get_mlb(bin_path)
    labels_num = len(mlb.classes_)
    label_trans_dic = {item: i for i, item in enumerate(mlb.classes_)}
    train_labels_raw = np.load("../data/{}/train_labels.npy".format(dataset), allow_pickle=True)

    train_labels = []
    neg_labels = []
    for index, item in enumerate(train_labels_raw):
        train_label = []
        for label in item:
            if label in label_trans_dic:
                train_label.append(label_trans_dic[label])
        train_label_set = set(train_label)
        neg_label_all = [i for i in range(labels_num) if i not in train_label_set]
        neg_label_sample = random.sample(neg_label_all, 10)
        train_labels.append(train_label)
        neg_labels.append(neg_label_sample)

    if not os.path.exists("att_data/"):
        os.makedirs("att_data/")
    pickle.dump(train_labels, open("att_data/train_labels_t.pkl", "wb"))
    pickle.dump(neg_labels, open("att_data/neg_labels_t.pkl", "wb"))

# 获取预测正确的原始标签转换之后的结果
def get_right_label_transfer(dataset):
    bin_path = "../data/{}/labels_binarizer".format(dataset)
    mlb = get_mlb(bin_path)
    label_trans_dic = {item: i for i, item in enumerate(mlb.classes_)}
    right_labels_raw = get_right_labels(dataset)

    right_labels = []
    for item in right_labels_raw:
        labels = []
        for label in item:
            if label in label_trans_dic:
                labels.append(label_trans_dic[label])
        right_labels.append(labels)

    if not os.path.exists("att_data/"):
        os.makedirs("att_data/")
    pickle.dump(right_labels, open("att_data/right_labels_t.pkl", "wb"))

# 获取单个文件和全局的attention的结果
def get_att(dataset, save_all=False):
    bin_path = "../data/{}/labels_binarizer".format(dataset)
    mlb = get_mlb(bin_path)
    label_trans_dic = {item: i for i, item in enumerate(mlb.classes_)}
    train_labels_t = pickle.load(open("att_data/train_labels_t.pkl", "rb"))
    neg_labels_t = pickle.load(open("att_data/neg_labels_t.pkl", "rb"))
    right_labels_t = pickle.load(open("att_data/right_labels_t.pkl", "rb"))
    tail_labels_raw = get_tail_labels(dataset)

    vocab_path = "../data/{}/vocab.npy".format(dataset)
    vocab_transfer = np.load(vocab_path)

    train_x = np.load("../data/{}/train_texts.npy".format(dataset))
    yaml = YAML(typ='safe')
    data_cnf = yaml.load(Path("../configure/datasets/{}.yaml".format(dataset)))
    model_cnf = yaml.load(Path("../configure/models/AttentionXML-{}.yaml".format(dataset)))
    batch_size = model_cnf["predict"]["batch_size"]

    global_att = {}

    if not os.path.exists("att_data/att_results_tail/"):
        os.makedirs("att_data/att_results_tail/")
    if not os.path.exists("att_data/att_results_pos_neg_label/"):
        os.makedirs("att_data/att_results_pos_neg_label/")

    # 不选择全存，只存最后两个batch的
    batch_all = math.ceil(len(train_x) / batch_size)
    if save_all:
        batch_index_choice = set(list(range(batch_all)))
    else:
        batch_index_choice = set(list(range(batch_all - 2, batch_all)))

    # 统计存储每个样本及全局的attention结果
    for batch_index in range(batch_all):
        print(batch_index)
        ground_att = np.load("att_data/ground_att/{}.npy".format(batch_index), allow_pickle=True)
        neg_ground_att = np.load("att_data/ground_att/{}_neg.npy".format(batch_index), allow_pickle=True)
        for b_index in range(len(ground_att)):
            index = batch_index * batch_size + b_index
            if batch_index in batch_index_choice:
                f = open("att_data/att_results_tail/{}.txt".format(index), "w")
                f_pn = open("att_data/att_results_pos_neg_label/{}.txt".format(index), "w")

            # 从读取的当前batch存储数据中取出的对应每条样本的结果
            ground_att_instance = ground_att[b_index]
            neg_ground_att_instance = neg_ground_att[b_index]
            train_x_instance = train_x[index]
            train_labels_t_instance = train_labels_t[index]
            neg_labels_t_instance = neg_labels_t[index]
            right_labels_t_instance = right_labels_t[index]

            # 对于每条样本，只存储了正标签对应的attention矩阵，在打印词的时候也需要做词的转换
            for label_index in range(len(train_labels_t_instance)):
                transfer_label_index = train_labels_t_instance[label_index]
                raw_label_index = mlb.classes_[int(train_labels_t_instance[label_index])]
                label_name = mlb.classes_[int(train_labels_t_instance[label_index])]
                if transfer_label_index in right_labels_t_instance:
                    ifright = "√"
                else:
                    ifright = "×"
                if raw_label_index in tail_labels_raw:
                    iftail = "长"
                else:
                    iftail = "短"

                # 写入对应的首行信息
                if batch_index in batch_index_choice:
                    w_line = "{} {} {} {} {}\n".format(transfer_label_index, raw_label_index, label_name, ifright, iftail)
                    f.write(w_line)
                    w_line = "{} {} {} {} {} {}\n".format(transfer_label_index, raw_label_index, label_name, ifright, iftail, "pos")
                    f_pn.write(w_line)
                
                # 只存储大于等于0.01的attention的结果，并用于计算全体attention
                ground_label_att_feature = {}
                att_pos = np.where(ground_att_instance[label_index] >= 0.01)[0]
                for feature_index in att_pos:
                    raw_word_index = train_x_instance[feature_index]
                    word = vocab_transfer[raw_word_index]
                    ground_label_att_feature[word] = ground_att_instance[label_index][feature_index]

                if batch_index in batch_index_choice:
                    w_line = "{}\n".format(sorted(ground_label_att_feature.items(), key=lambda x:x[1], reverse=True))
                    f.write(w_line)
                    f.write("=" * 30 + '\n')

                # 存储正标签的全体词的attention结果
                if batch_index in batch_index_choice:
                    word_list = []
                    att_list = []
                    for feature_index in range(len(ground_att_instance[label_index])):
                        raw_word_index = train_x_instance[feature_index]
                        word = vocab_transfer[raw_word_index]
                        word_list.append(word)
                        att_list.append(ground_att_instance[label_index][feature_index])
                    word_len = max([len(w) for w in word_list])

                    # 同时存储按词序和按照attention大小排序的结果
                    raw_list = [(w, s) for w, s in zip(word_list, att_list)]
                    sorted_list = sorted(raw_list, key=lambda x:x[1], reverse=True)
                    
                    for raw_item, sorted_item in zip(raw_list, sorted_list):
                        f_pn.write("{{:<{}s}}\t{:.4f}\t{{:<{}s}}\t{:.4f}\n".format(word_len, raw_item[1] * 100, word_len, sorted_item[1] * 100).format(raw_item[0], sorted_item[0]))
                    f_pn.write("=" * 60 + '\n')

                # 统计全局attention
                if label_name not in global_att:
                    global_att[label_name] = {}
                    for word in ground_label_att_feature:
                        if word not in global_att[label_name]:
                            global_att[label_name][word] = {
                                'att_score': ground_label_att_feature[word],
                                'count': 1
                            }
                        else:
                            global_att[label_name][word]['att_score'] += ground_label_att_feature[word]
                            global_att[label_name][word]['count'] += 1
                else:
                    for word in ground_label_att_feature:
                        if word not in global_att[label_name]:
                            global_att[label_name][word] = {
                                'att_score': ground_label_att_feature[word],
                                'count': 1
                            }
                        else:
                            global_att[label_name][word]['att_score'] += ground_label_att_feature[word]
                            global_att[label_name][word]['count'] += 1

            # 对于需要存储的样本，存储对应的采样出的负标签的全体词的attention结果
            if batch_index in batch_index_choice:
                for label_index in range(len(neg_labels_t_instance)):
                    transfer_label_index = neg_labels_t_instance[label_index]
                    raw_label_index = mlb.classes_[int(neg_labels_t_instance[label_index])]
                    label_name = mlb.classes_[int(neg_labels_t_instance[label_index])]
                    if transfer_label_index in right_labels_t_instance:
                        ifright = "√"
                    else:
                        ifright = "×"
                    if raw_label_index in tail_labels_raw:
                        iftail = "长"
                    else:
                        iftail = "短"

                    if batch_index in batch_index_choice:
                        w_line = "{} {} {} {} {} {}\n".format(transfer_label_index, raw_label_index, label_name, ifright, iftail, "neg")
                        f_pn.write(w_line)
                    
                    word_list = []
                    att_list = []
                    for feature_index in range(len(neg_ground_att_instance[label_index])):
                        raw_word_index = train_x_instance[feature_index]
                        word = vocab_transfer[raw_word_index]
                        word_list.append(word)
                        att_list.append(neg_ground_att_instance[label_index][feature_index])
                    word_len = max([len(w) for w in word_list])

                    raw_list = [(w, s) for w, s in zip(word_list, att_list)]
                    sorted_list = sorted(raw_list, key=lambda x:x[1], reverse=True)
                    
                    for raw_item, sorted_item in zip(raw_list, sorted_list):
                        f_pn.write("{{:<{}s}}\t{:.4f}\t{{:<{}s}}\t{:.4f}\n".format(word_len, raw_item[1] * 100, word_len, sorted_item[1] * 100).format(raw_item[0], sorted_item[0]))
                    f_pn.write("=" * 60 + '\n')

                f.close()
                f_pn.close()

    # 存储整体的attention结果
    f = open("att_data/global_att.txt", "w")
    for label in global_att:
        f.write(label + '\n')
        if len(global_att[label]) == 0:
            f.write("\tNone\n")
        else:   # 同时存储按统计数量和attention综合排序的结果，只保存前10个
            sorted_att_count = sorted(global_att[label].items(), key=lambda x:x[1]["count"], reverse=True)
            sorted_att_score = sorted(global_att[label].items(), key=lambda x:x[1]["att_score"], reverse=True)
            print_att_count = sorted_att_count[:10]
            print_att_score = sorted_att_score[:10]
            count_w_len = max([len(i[0]) for i in print_att_count])
            score_w_len = max([len(i[0]) for i in print_att_score])
            for count_item, score_item in zip(print_att_count, print_att_score):
                f.write("\t{{:<{}s}}\t{:.4f}\t{}\t{{:<{}s}}\t{:.4f}\t{}\n".format(count_w_len, count_item[1]["att_score"], count_item[1]["count"], score_w_len, score_item[1]["att_score"], score_item[1]["count"]).format(count_item[0], score_item[0]))
        f.write("=" * 60 + '\n')
    f.close()

if __name__ == "__main__":
    # get_train_label_transfer()

    get_right_label_transfer()
    get_att()