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
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import torch
import shutil

warnings.filterwarnings('ignore')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable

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
parser.add_argument('--dataset', default='R', help='dataset name')
parser.add_argument('--batchSize', type=int, default=8, help='input batch size')
parser.add_argument('--hiddenSize', type=int, default=100, help='hidden state size')
parser.add_argument('--initialFeatureSize', type=int, default=300, help='initial size')
parser.add_argument('--epoch', type=int, default=100, help='the number of epochs')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.3, help='dropout rate')
parser.add_argument('--lr_dc', type=float, default=0.1, help='learning rate decay rate')
parser.add_argument('--lr_dc_step', type=int, default=3, help='learning rate decay step')
parser.add_argument('--l2', type=float, default=1e-6, help='l2 penalty')
parser.add_argument('--valid_portion', type=float, default=0.1, help='validation split')
parser.add_argument('--rand', type=int, default=1234, help='rand_seed')
parser.add_argument('--normalization', action='store_true', help='add normalization')
parser.add_argument('--use_LDA', action='store_true', help='use LDA')
parser.add_argument('--syntax', default=False, action='store_true', help='syntax hyperedge')
parser.add_argument('--syntax_direct', default=False, action='store_true', help='syntax direct edge')
parser.add_argument('--topic_route', type=int, default=0, help='topic route times')
parser.add_argument('--route_gate', action='store_true', help='route gate')
parser.add_argument('--sigmoid_gate', action='store_true', help='sigmoid gate')
parser.add_argument('--bert_emb', action='store_true', help='bert embedding')

args = parser.parse_args()
logging.info(args)

n_runs = 10
all_final_acc = []

def main():
    os.makedirs("model", exist_ok=True)

    for run in range(n_runs):
        logging.info("\n================================================================")
        logging.info(f"Run {run+1}/{n_runs}")

        SEED = args.rand + run
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        np.random.seed(SEED)
        random.seed(SEED)

        doc_content_list, doc_train_list, doc_test_list, vocab_dic, labels_dic, max_num_sentence, keywords_dic, class_weights = read_file(
            args.dataset, args.use_LDA, args.syntax, args.syntax_direct
        )

        pre_trained_weight = []
        if args.dataset == 'MR':
            gloveFile = 'data/glove.6B.300d.txt'
            if not os.path.exists(gloveFile):
                print('Please download GloVe')
                return
            pre_trained_weight = loadGloveModel(gloveFile, vocab_dic, len(vocab_dic) + 1)

        train_data, valid_data = split_validation(doc_train_list, args.valid_portion, SEED)
        test_data = split_validation(doc_test_list, 0.0, SEED)
        labels_dic = dict(zip(labels_dic.values(), labels_dic.keys()))
        num_categories = len(labels_dic)

        train_data = Data(train_data, max_num_sentence, keywords_dic, num_categories, args.use_LDA)
        valid_data = Data(valid_data, max_num_sentence, keywords_dic, num_categories, args.use_LDA)
        test_data = Data(test_data, max_num_sentence, keywords_dic, num_categories, args.use_LDA)

        model = trans_to_cuda(DocumentGraph(args, pre_trained_weight, class_weights, len(vocab_dic) + 1, len(labels_dic)))

        best_valid_acc = 0.0
        no_improvement = 0
        max_no_improvement = 5
        best_model_file = os.path.join("model", f"best_{global_time}_run{run}.pth")

        tsne_folder = "tsne_visualizations"
        os.makedirs(tsne_folder, exist_ok=True)

        for epoch in range(args.epoch):
            logging.info('-------------------------------------------------------')
            logging.info(f'Epoch: {epoch}')

            train_model(model, train_data, args)
            valid_detail, valid_acc, _, _, _ = test_model(model, valid_data, args)
            details, acc, test_pred, test_labels, embeddings = test_model(model, test_data, args)

            test_embeddings = [embeddings]
            test_embeddings = np.concatenate(test_embeddings, axis=0)
            tsne = TSNE(n_components=2, perplexity=30, learning_rate=200)
            embedded = tsne.fit_transform(test_embeddings)
            plt.scatter(embedded[:, 0], embedded[:, 1], c=test_labels, cmap='viridis')
            plt.title(f't-SNE Run {run} Epoch {epoch}')
            plt.colorbar()
            fname = os.path.join(tsne_folder, f"tsne_run{run}_epoch{epoch}.png")
            plt.savefig(fname, dpi=300, bbox_inches='tight')
            plt.close()

            logging.info(f'Valid acc: {valid_acc:.4f} | Test acc: {acc:.4f}')

            if valid_acc > best_valid_acc:
                best_valid_acc = valid_acc
                no_improvement = 0
                torch.save(model.state_dict(), best_model_file)
                logging.info(f'New best model saved: {best_model_file}')
            else:
                no_improvement += 1

            if no_improvement >= max_no_improvement:
                logging.info(f'Early stop at epoch {epoch}')
                break

        model.load_state_dict(torch.load(best_model_file))
        _, final_acc, _, _, _ = test_model(model, test_data, args)
        all_final_acc.append(final_acc)
        logging.info(f'Run {run+1} Final Test Acc: {final_acc:.4f}')

    arr = np.array(all_final_acc)
    mean_acc = arr.mean()
    std_acc = arr.std()

    logging.info("\n================================================================")
    logging.info(f"10 Runs Finished")
    logging.info(f"Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    logging.info("================================================================")

    print("\n================================================================")
    print(f"Final: {mean_acc:.4f} ± {std_acc:.4f}")
    print("================================================================")

if __name__ == '__main__':
    main()