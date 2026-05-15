import torch

def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable

import argparse
import pickle
import time
import numpy as np
from utils import split_validation, Data
from preprocess import *
from model import *
from sklearn.utils import class_weight
import random
import warnings
import os
import datetime
import logging
import shutil

warnings.filterwarnings('ignore')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 全局时间戳
global_time = datetime.datetime.now().strftime("%Y%m%d%H%M%S")

# 日志
log_folder = "log"
os.makedirs(log_folder, exist_ok=True)
log_file = os.path.join(log_folder, f"log_{global_time}.txt")
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(), logging.FileHandler(log_file)])

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='1', help='dataset name')
parser.add_argument('--batchSize', type=int, default=8, help='input batch size')
parser.add_argument('--hiddenSize', type=int, default=100, help='hidden state size')
parser.add_argument('--initialFeatureSize', type=int, default=300, help='initial size')
parser.add_argument('--epoch', type=int, default=100, help='the number of epochs to train for')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.3, help='dropout rate')
parser.add_argument('--lr_dc', type=float, default=0.1, help='learning rate decay rate')
parser.add_argument('--lr_dc_step', type=int, default=3, help='the number of steps after which the learning rate decay')
parser.add_argument('--l2', type=float, default=1e-6, help='l2 penalty')
parser.add_argument('--valid_portion', type=float, default=0.1, help='split the portion of training set as validation set')
parser.add_argument('--rand', type=int, default=1234, help='rand_seed')
parser.add_argument('--normalization', action='store_true', help='add a normalization layer to the end')
parser.add_argument('--use_LDA', action='store_true', help='use LDA to construct semantic hyperedge')
parser.add_argument('--syntax', default=False, action='store_true', help='construct syntax hyperedge')
parser.add_argument('--syntax_direct', default=False, action='store_true', help='construct syntax direct edge')
parser.add_argument('--topic_route', type=int, default=0, help='how many times to route the topic information')
parser.add_argument('--route_gate', action='store_true', help='if using gate to control the routing')
parser.add_argument('--sigmoid_gate', action='store_true', help='if using Sigmoid gate to control the routing')
parser.add_argument('--bert_emb', action='store_true', help='if using BERT Embedding')
parser.add_argument('--n_clusters', type=int, default=4, help='参考答案条数')

args = parser.parse_args()
logging.info(args)

n_runs = 10
all_test_acc = []

def main():
    # ===================== 关键修改：不再清空 model 文件夹 =====================
    # 注释掉清空代码，模型会一直保留
    # if os.path.exists("model"):
    #     shutil.rmtree("model")

    os.makedirs("model", exist_ok=True)

    for run in range(n_runs):
        logging.info(f"\n===== Run {run + 1}/{n_runs} =====")
        SEED = args.rand + run
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        np.random.seed(SEED)
        random.seed(SEED)

        doc_content_list, doc_train_list, doc_test_list, doc_answer_list, vocab_dic, labels_dic, max_num_sentence, keywords_dic, class_weights = read_file(
            args.dataset, args.use_LDA, args.syntax, args.syntax_direct, args.n_clusters)

        pre_trained_weight = []
        if args.dataset == 'MR':
            gloveFile = 'data/glove.6B.300d.txt'
            if not os.path.exists(gloveFile):
                print('Please download GloVe')
                return
            pre_trained_weight = loadGloveModel(gloveFile, vocab_dic, len(vocab_dic) + 1)

        train_data, valid_data = split_validation(doc_train_list, args.valid_portion, SEED)
        test_data = split_validation(doc_test_list, 0.0, SEED)
        answer_data = split_validation(doc_answer_list, 0.0, SEED)
        labels_dic = dict(zip(labels_dic.values(), labels_dic.keys()))
        num_categories = len(labels_dic)

        train_data = Data(train_data, answer_data, max_num_sentence, keywords_dic, num_categories, args.use_LDA)
        valid_data = Data(valid_data, answer_data, max_num_sentence, keywords_dic, num_categories, args.use_LDA)
        test_data = Data(test_data, answer_data, max_num_sentence, keywords_dic, num_categories, args.use_LDA)

        model = trans_to_cuda(DocumentGraph(args, pre_trained_weight, class_weights, len(vocab_dic) + 1, len(labels_dic)))

        best_valid_acc = 0.0
        no_improvement = 0
        max_no_improvement = 5
        best_model_file = os.path.join('model', f'best_{global_time}_run{run}.pth')

        # 训练前先保存，确保文件一定存在
        torch.save(model.state_dict(), best_model_file)

        for epoch in range(args.epoch):
            logging.info(f'Run {run+1} | Epoch {epoch}')
            train_model(model, train_data, args)

            valid_detail, valid_acc, valid_qwk, _, _ = test_model(model, valid_data, args, False)
            details, acc, qwk, test_pred, test_labels = test_model(model, test_data, args, False)
            logging.info(f'Valid acc: {valid_acc:.4f} | Test acc: {acc:.4f}')

            if valid_acc > best_valid_acc:
                best_valid_acc = valid_acc
                no_improvement = 0
                torch.save(model.state_dict(), best_model_file)
                logging.info(f'-> Best valid acc updated: {best_valid_acc:.4f}')
            else:
                no_improvement += 1

            if no_improvement >= max_no_improvement:
                logging.info(f'-> Early stop at epoch {epoch}')
                break

        # 加载最优模型
        model.load_state_dict(torch.load(best_model_file))
        _, final_acc, _, _, _ = test_model(model, test_data, args, False)
        all_test_acc.append(final_acc)
        logging.info(f'Run {run+1} Final Test Acc: {final_acc:.4f}')

    arr = np.array(all_test_acc)
    mean = arr.mean()
    std = arr.std()
    logging.info("\n===== 10 Runs Result =====")
    logging.info(f"Mean ± Std: {mean:.4f} ± {std:.4f}")
    print(f"\nFinal: {mean:.4f} ± {std:.4f}")

if __name__ == '__main__':
    main()