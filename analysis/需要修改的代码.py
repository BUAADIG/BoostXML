"因为需要查看训练集情况，所以预测阶段针对训练集，修改configure/datasets/Wiki10-31K.yaml中的test.texts为train"


"修改deepxml/networks.py中的AttentionRNN类的forward函数，把#号内部的部分拷贝至新函数"
"目标：输出attention层前的词的表征和label的表征"

放置于attn_out前
###########################
import numpy as np
import os

if not os.path.exists("analysis/drawing_data/rnn_out/"):
    os.makedirs("analysis/drawing_data/rnn_out/")
batch_index = int(os.environ.get('batch_index'))
batch_size = int(os.environ.get('batch_size'))
batch_all = int(os.environ.get('batch_all'))
batch_index_choice = set(list(range(batch_all - 2, batch_all)))

if batch_index in batch_index_choice:
    for b_index in range(len(rnn_out)):
        index = batch_index * batch_size + b_index
        rnn_out_save = rnn_out[b_index].cpu().detach().numpy()
        np.save("analysis/drawing_data/rnn_out/{}.npy".format(index), rnn_out_save)
###########################

放置于attn_out后
###########################
import numpy as np
import os

if not os.path.exists("analysis/drawing_data/attn_out/"):
    os.makedirs("analysis/drawing_data/attn_out/")
batch_index = int(os.environ.get('batch_index'))
batch_size = int(os.environ.get('batch_size'))
batch_all = int(os.environ.get('batch_all'))
batch_index_choice = set(list(range(batch_all - 2, batch_all)))

if batch_index in batch_index_choice:
    for b_index in range(len(attn_out)):
        index = batch_index * batch_size + b_index
        attn_out_save = attn_out[b_index].cpu().detach().numpy()
        np.save("analysis/drawing_data/attn_out/{}.npy".format(index), attn_out_save)
###########################

"修改deepxml/modules.py中的MLAttention类的forward函数，把#号内部的部分拷贝至新函数"
"目标：输出attention的结果，以查看与词之间的权重关系"

放置于attention之后
#################################
import os
import pickle

if not os.path.exists("analysis/att_data/ground_att/"):
    os.makedirs("analysis/att_data/ground_att/")
batch_index = int(os.environ.get('batch_index'))
batch_size = int(os.environ.get('batch_size'))
train_labels_t = pickle.load(open("analysis/att_data/train_labels_t.pkl", "rb"))
neg_labels_t = pickle.load(open("analysis/att_data/neg_labels_t.pkl", "rb"))

attention_save = attention.cpu().detach().numpy()
ground_att = []
neg_att = []
for b_index in range(len(attention_save)):
    index = batch_index * batch_size + b_index

    ground_labels_att = []
    for feature_index in train_labels_t[index]:
        ground_labels_att.append(attention_save[b_index][feature_index])
    ground_labels_att = np.array(ground_labels_att)
    ground_att.append(ground_labels_att)

    neg_ground_labels_att = []
    for feature_index in neg_labels_t[index]:
        neg_ground_labels_att.append(attention_save[b_index][feature_index])
    neg_ground_labels_att = np.array(neg_ground_labels_att)
    neg_att.append(neg_ground_labels_att)

ground_att = np.asarray(ground_att, dtype=object)
np.save("analysis/att_data/ground_att/{}.npy".format(batch_index), ground_att)
neg_att = np.asarray(neg_att, dtype=object)
np.save("analysis/att_data/ground_att/{}_neg.npy".format(batch_index), neg_att)
#################################


"修改deepxml/modules.py中的MLLinear类的forward函数，把#号内部的部分拷贝至新函数"
"目标：输出二分类器中间层的结果，以查看二分类器内部的分类情况"

若需要输出：把原文中的
for linear in self.linear:
    linear_out = F.relu(linear(linear_out))
替换为如下代码：

###########################
import numpy as np
import os

if not os.path.exists("analysis/drawing_data/linear_out/"):
    os.makedirs("analysis/drawing_data/linear_out/")
batch_index = int(os.environ.get('batch_index'))
batch_size = int(os.environ.get('batch_size'))
batch_all = int(os.environ.get('batch_all'))
batch_index_choice = set(list(range(batch_all - 2, batch_all)))

for layer_index, linear in enumerate(self.linear):
    linear_out = F.relu(linear(linear_out))

    if batch_index in batch_index_choice:
        for b_index in range(len(linear_out)):
            index = batch_index * batch_size + b_index
            linear_out_save = linear_out[b_index].cpu().detach().numpy()
            np.save("analysis/drawing_data/linear_out/{}_{}.npy".format(layer_index, index), linear_out_save)
###########################


"修改deepxml/models.py中的Model类的predict函数，整体拷贝"
"目标：为模型中间输出提供参数"

注释原predict函数，替换为新的predict函数
########################## 全部修改
def predict(self, data_loader: DataLoader, k=100, desc='Predict', **kwargs):
    import math
    self.load_model()
    scores_list = []
    labels_list = []
    os.environ['batch_all'] = str(math.ceil(len(data_loader.dataset) / data_loader.batch_size))
    for i, data_x in enumerate(tqdm(data_loader, desc=desc, leave=False)):
        os.environ['batch_index'] = str(i)
        os.environ['batch_size'] = str(data_loader.batch_size)
        scores, labels = self.predict_step(data_x, k)
        scores_list.append(scores)
        labels_list.append(labels)
    return np.concatenate(scores_list), np.concatenate(labels_list)