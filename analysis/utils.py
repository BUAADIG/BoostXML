import os
import shutil
import joblib
import pickle
import numpy as np
from collections import Counter
from sklearn.preprocessing import MultiLabelBinarizer

# 加载原始代码中生成的标签转换函数
def get_mlb(mlb_path, labels=None) -> MultiLabelBinarizer:
    if os.path.exists(mlb_path):
        return joblib.load(mlb_path)
    mlb = MultiLabelBinarizer(sparse_output=True)
    mlb.fit(labels)
    joblib.dump(mlb, mlb_path)
    return mlb

# 获取数据集原始训练标签中的长尾标签
def get_tail_labels(dataset, tail_label_threshold=2):
    with open("../data/{}/train_labels.txt".format(dataset)) as f:
        data = f.readlines()
    count = Counter()
    for line in data:
        line = line.strip().split()
        count.update(line)

    tail_list = []
    for label in count:
        if count[label] <= tail_label_threshold:
            tail_list.append(label)

    return set(tail_list)

# 获取测试集标签
def get_test_labels(dataset):
    with open("../data/{}/test_labels.txt".format(dataset)) as f:
        data = f.readlines()
    test_labels = []
    for line in data:
        line = line.strip().split()
        test_labels.append(line)
    return test_labels

# 获取训练集标签
def get_train_labels(dataset):
    with open("../data/{}/train_labels.txt".format(dataset)) as f:
        data = f.readlines()
    train_labels = []
    for line in data:
        line = line.strip().split()
        train_labels.append(line)
    return train_labels

# 获取在topk预测下的训练集中正确的样本
def get_right_labels(dataset, topk=50):
    train_labels = get_train_labels(dataset)
    predicted_labels = np.load("../results/train_AttentionXML-{}-labels.npy".format(dataset), allow_pickle=True)

    right_label_list = []
    for index, (pre_labels, real_labels) in enumerate(zip(predicted_labels, train_labels)):
        pre_labels = pre_labels[:topk]
        right_labels = set(pre_labels) & set(real_labels)
        right_label_list.append(list(right_labels))

    return right_label_list

# 查看tail label所占的比例
def check_predict_tail_fraction(dataset):
    tail_list_set = get_tail_labels(dataset)
    train_labels = get_train_labels(dataset)
    test_labels = get_test_labels(dataset)
    predicted_labels = np.load("../results/AttentionXML-{}-labels.npy".format(dataset), allow_pickle=True)

    right_tail_num = 0
    have_tail_num = 0
    right_label_list = []
    for index, (pre_labels, real_labels) in enumerate(zip(predicted_labels, test_labels)):

        pre_labels = pre_labels[:5]
        right_labels = set(pre_labels) & set(real_labels)
        right_tail_labels = right_labels & tail_list_set
        real_tail_labels = set(real_labels) & tail_list_set
        if len(real_tail_labels):
            have_tail_num += 1
        if len(right_tail_labels):
            right_tail_num += 1
    print(have_tail_num, right_tail_num)

def tail_label_count(dataset, topk):
    test_labels = get_test_labels(dataset)
    predicted_labels = np.load("../results/AttentionXML-{}-labels.npy".format(dataset), allow_pickle=True)
    tail_list = []
    for threshold in range(2, 11):
        tail_list_set = get_tail_labels(dataset, threshold)

        right_tail_label_num = 0
        for index, (pre_labels, real_labels) in enumerate(zip(predicted_labels, test_labels)):
            pre_labels = pre_labels[:topk]
            right_labels = set(pre_labels) & set(real_labels)
            right_tail_labels = right_labels & tail_list_set
            right_tail_label_num += len(right_tail_labels)
        tail_list.append(right_tail_label_num)

    tail_list_new = []
    for i in range(8, -1, -1):
        tail_list_new.append(tail_list[i])
    print(tail_list_new)

def clean_files():
    if os.path.exists("drawing_data"):
        shutil.rmtree("drawing_data")
    if os.path.exists("att_data/train_labels_t.pkl"):
        os.remove("att_data/train_labels_t.pkl")
    if os.path.exists("att_data/neg_labels_t.pkl"):
        os.remove("att_data/neg_labels_t.pkl")
    if os.path.exists("att_data/right_labels_t.pkl"):
        os.remove("att_data/right_labels_t.pkl")
    if os.path.exists("att_data/ground_att"):
        shutil.rmtree("att_data/ground_att")

if __name__ == "__main__":
    # bin_path = "../data/{}/labels_binarizer".format("EUR-Lex")
    # print(len(get_mlb(bin_path).classes_))
    tail_label_count("EUR-Lex", 5)