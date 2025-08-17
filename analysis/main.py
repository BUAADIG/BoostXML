import fire
import traceback

from label_att import get_train_label_transfer, get_right_label_transfer, get_att
from label_visualize import tsne_batch, tsne_word
from label_corelation import global_label_corelation, label_tsne
from utils import clean_files, check_predict_tail_fraction

dataset = "EUR-Lex"

def get_train_label_transfer_api():
    try:
        get_train_label_transfer(dataset)
    except Exception as e:
        print("训练标签转换错误")
        traceback.print_exc()

def get_label_att_api():
    try:
        get_right_label_transfer(dataset)
        get_att(dataset)
    except Exception as e:
        print("attention结果计算错误")
        traceback.print_exc()

def tsne_batch_api():
    try:
        tsne_batch(dataset)
    except Exception as e:
        print("tsne batch图绘制错误")
        traceback.print_exc()

def tsne_word_api():
    try:
        tsne_word(dataset)
    except Exception as e:
        print("tsne word图绘制错误")
        traceback.print_exc()

def tsne_label_corelation():
    try:
        global_label_corelation(dataset)
        label_tsne(dataset)
    except Exception as e:
        print("暂不执行")
        traceback.print_exc()

def clean_files_api():
    try:
        clean_files()
    except Exception as e:
        print("无用文件清理错误")
        traceback.print_exc()

def check_predict_tail_fraction_api():
    try:
        check_predict_tail_fraction(dataset)
    except Exception as e:
        print("查看长尾标签情况错误")
        traceback.print_exc()

if __name__ == "__main__":
    fire.Fire()
