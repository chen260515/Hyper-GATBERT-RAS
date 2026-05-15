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
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix

warnings.filterwarnings('ignore')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# 创建日志文件夹
log_folder = "log"
os.makedirs(log_folder, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='R8', help='dataset name')
parser.add_argument('--batchSize', type=int, default=8, help='input batch size')
parser.add_argument('--hiddenSize', type=int, default=100, help='hidden state size')
parser.add_argument('--initialFeatureSize', type=int, default=300, help='initial size')
parser.add_argument('--epoch', type=int, default=20, help='the number of epochs to train for')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.3, help='dropout rate')
parser.add_argument('--lr_dc', type=float, default=0.1, help='learning rate decay rate')
parser.add_argument('--lr_dc_step', type=int, default=3, help='the number of steps after which the learning rate decay')
parser.add_argument('--l2', type=float, default=1e-6, help='l2 penalty')
parser.add_argument('--valid_portion', type=float, default=0.1, help='split the portion of training set as validation set')
parser.add_argument('--rand', type=int, default=660, help='rand_seed')
parser.add_argument('--normalization', action='store_true', help='add a normalization layer to the end')
parser.add_argument('--use_LDA', action='store_true', help='use LDA to construct semantic hyperedge')

parser.add_argument('--syntax', default=False, action='store_true', help='construct syntax hyperedge')
parser.add_argument('--syntax_direct',  default=False, action='store_true', help='construct syntax direct edge')
# new tech
parser.add_argument('--topic_route', type=int, default=0, help='how many times to route the topic information')
parser.add_argument('--route_gate', action='store_true', help='if using gate to control the routing')
parser.add_argument('--sigmoid_gate', action='store_true', help='if using Sigmoid gate to control the routing')
parser.add_argument('--bert_emb', action='store_true', help='if using BERT Embedding to control the routing')

parser.add_argument('--model_path', default='model/LDA_syntax_YJ1.pth', help='Path to the model file')

args = parser.parse_args()

# 日志文件名：useLDA/noLDA + useBERT/noBERT + 时间戳
lda_flag = "useLDA" if args.use_LDA else "noLDA"
bert_flag = "useBERT" if args.bert_emb else "noBERT"
current_time = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
log_file = os.path.join(log_folder, f"log_{lda_flag}_{bert_flag}_{current_time}.txt")

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.StreamHandler(),
                        logging.FileHandler(log_file)
                    ])
logging.info(args)

SEED = args.rand
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


def main():
    doc_content_list, doc_train_list, doc_test_list, vocab_dic, labels_dic, max_num_sentence, keywords_dic, class_weights = read_file(
        args.dataset, args.use_LDA, args.syntax, args.syntax_direct
    )

    pre_trained_weight = []
    if args.dataset == 'MR':
        gloveFile = 'data/glove.6B.300d.txt'
        if not os.path.exists(gloveFile):
            print('Please download the pretained Glove Embedding from https://nlp.stanford.edu/projects/glove/')
            return
        pre_trained_weight = loadGloveModel(gloveFile, vocab_dic, len(vocab_dic) + 1)

    test_data = split_validation(doc_test_list, 0.0, SEED)
    labels_dic = dict(zip(labels_dic.values(), labels_dic.keys()))
    num_categories = len(labels_dic)
    test_data = Data(test_data, max_num_sentence, keywords_dic, num_categories, args.use_LDA)

    # 加载模型测试
    model_path = args.model_path
    model = trans_to_cuda(DocumentGraph(args, pre_trained_weight, class_weights, len(vocab_dic) + 1, len(labels_dic)))
    model.load_state_dict(torch.load(model_path))
    details, acc, test_pred, test_labels, _ = test_model(model, test_data, args)

    # 计算评价指标
    precision = precision_score(test_labels, test_pred, average='weighted')
    recall = recall_score(test_labels, test_pred, average='weighted')
    f1 = f1_score(test_labels, test_pred, average='weighted')
    confusion = confusion_matrix(test_labels, test_pred)

    # 打印混淆矩阵
    print("Confusion Matrix:")
    print(confusion)

    # 日志记录指标
    logging.info('Test Accuracy:\t%.4f' % acc)
    logging.info('Precision:\t%.4f' % precision)
    logging.info('Recall:\t%.4f' % recall)
    logging.info('F1 Score:\t%.4f' % f1)


if __name__ == '__main__':
    main()