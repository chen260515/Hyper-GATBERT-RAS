import numpy as np
import pickle as pkl
import networkx as nx
import scipy.sparse as sp
from nltk.corpus import stopwords
import nltk
from nltk.wsd import lesk
from nltk.corpus import wordnet as wn
from scipy.sparse.linalg import eigsh
import sys
import re
import collections
from collections import Counter
import numpy as np
from multiprocessing import Process, Queue
import os
import random
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from gensim.utils import *
import logging


def clean_str(string):
    """
    Tokenization/string cleaning for all datasets except for SST.
    Original taken from https://github.com/yoonkim/CNN_sentence/blob/master/process_data.py
    """
    string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)
    string = re.sub(r"\'s", " \'s", string)
    string = re.sub(r"\'ve", " \'ve", string)
    string = re.sub(r"n\'t", " n\'t", string)
    string = re.sub(r"\'re", " \'re", string)
    string = re.sub(r"\'d", " \'d", string)
    string = re.sub(r"\'ll", " \'ll", string)
    string = re.sub(r",", " , ", string)
    string = re.sub(r"!", " ! ", string)
    string = re.sub(r"\(", " \( ", string)
    string = re.sub(r"\)", " \) ", string)
    string = re.sub(r"\?", " \? ", string)
    string = re.sub(r"\s{2,}", " ", string)
    return string.strip().lower()


def clean_str_simple_version(string, dataset):

    string = re.sub(r"\\", "", string)
    string = re.sub(r"\'", "", string)
    string = re.sub(r"\"", "", string)
    return string.strip().lower()

# 用于分析文本数据集中句子的长度和数量分布情况，以及计算平均值和总体统计信息。
def show_statisctic(clean_docs):
    min_len = 10000
    aver_len = 0
    max_len = 0
    num_sentence = sum([len(i) for i in clean_docs])
    ave_num_sentence = num_sentence*1.0/len(clean_docs)

    for doc in clean_docs:
        for sentence in doc:
            temp = sentence
            aver_len = aver_len + len(temp)

            if len(temp) < min_len:
                min_len = len(temp)
            if len(temp) > max_len:
                max_len = len(temp)

    aver_len = 1.0 * aver_len / num_sentence

    logging.info('min_len_of_sentence : ' + str(min_len))
    logging.info('max_len_of_sentence : ' + str(max_len))
    logging.info('min_num_of_sentence : ' + str(min([len(i) for i in clean_docs])))
    logging.info('max_num_of_sentence : ' + str(max([len(i) for i in clean_docs])))
    logging.info('average_len_of_sentence: ' + str(aver_len))
    logging.info('average_num_of_sentence: ' + str(ave_num_sentence))
    logging.info('Total_num_of_sentence : ' + str(num_sentence))

    return max([len(i) for i in clean_docs])


# 对文本数据进行分词、清洗和预处理操作，包括去除停用词、词形还原和词频过滤
def clean_document(doc_sentence_list, dataset):

    stop_words = stopwords.words('english')
    stop_words = set(stop_words)
    stemmer = WordNetLemmatizer()

    word_freq = Counter()

    for doc_sentences in doc_sentence_list:
        for sentence in doc_sentences:
            # 分词
            temp = word_tokenize(clean_str(sentence))
            # 词形归并 相同语义词根的不同拼写形式
            temp = ' '.join([stemmer.lemmatize(word) for word in temp])

            words = temp.split()
            for word in words:
                word_freq[word] += 1

    highbar = word_freq.most_common(10)[-1][1]
    clean_docs = []
    for doc_sentences in doc_sentence_list:
        clean_doc = []
        count_num = 0
        for sentence in doc_sentences:
            if len(sentence) < 1:
                continue
            temp = word_tokenize(clean_str(sentence))
            temp = ' '.join([stemmer.lemmatize(word) for word in temp])

            words = temp.split()
            doc_words = []
            for word in words:
                if dataset == 'MR':
                    if not word in stop_words:
                        doc_words.append(word)
                elif (word not in stop_words) and (word_freq[word] >= 5) and (word_freq[word] < highbar):
                    doc_words.append(word)

            if len(doc_words) > 0:
                clean_doc.append(doc_words)
            count_num += len(doc_words)

            if dataset == '20ng' and count_num > 2000:
                break
        clean_docs.append(clean_doc)

    return clean_docs


def split_validation(train_set, valid_portion, SEED):
    np.random.seed(SEED)
    train_set, train_set_text = train_set
    train_set_x = [i for i, _, _, _ in train_set]
    train_set_y = [j for _, j, _, _ in train_set]
    train_set_syntax = [k for _, _, k, _ in train_set]
    train_set_syntax_direct = [s for _, _, _, s in train_set]
    if valid_portion == 0.0:
        return (train_set_x, train_set_y, train_set_syntax, train_set_syntax_direct,train_set_text)
    n_samples = len(train_set_x)
    sidx = np.arange(n_samples, dtype='int32')
    np.random.shuffle(sidx)
    n_train = int(np.round(n_samples * (1. - valid_portion)))
    valid_set_x = [train_set_x[s] for s in sidx[n_train:]]
    valid_set_y = [train_set_y[s] for s in sidx[n_train:]]
    valid_set_syntax = [train_set_syntax[s] for s in sidx[n_train:]]
    valid_set_syntax_direct = [train_set_syntax_direct[s] for s in sidx[n_train:]]
    valid_text_set_x = [train_set_text[s] for s in sidx[n_train:]]

    train_set_x = [train_set_x[s] for s in sidx[:n_train]]
    train_set_y = [train_set_y[s] for s in sidx[:n_train]]
    train_set_syntax = [train_set_syntax[s] for s in sidx[:n_train]]
    train_set_syntax_direct = [train_set_syntax_direct[s] for s in sidx[:n_train]]
    train_text_set_x = [train_set_text[s] for s in sidx[:n_train]]
    return (train_set_x, train_set_y, train_set_syntax, train_set_syntax_direct,train_text_set_x), \
        (valid_set_x, valid_set_y, valid_set_syntax, valid_set_syntax_direct,valid_text_set_x)


class Data():
    def __init__(self, data,data_answer, max_num_sentence, keywords_dic, num_categories, LDA = False, syntax=False):
        self.inputs = np.asarray(data[0])
        self.targets = np.asarray(data[1])
        self.syntax_inputs = np.asarray(data[2])
        self.syntax_direct_inputs = np.asarray(data[3])
        self.text = np.asarray(data[4])

        self.inputs_answer = np.asarray(data_answer[0])
        self.syntax_inputs_answer = np.asarray(data_answer[2])
        self.syntax_direct_inputs_answer = np.asarray(data_answer[3])
        self.text_answer = np.asarray(data_answer[4])

        self.length = len(self.inputs)
        self.keywords_dic = keywords_dic
        self.LDA = LDA
        self.syntax = syntax
        self.num_categories = num_categories

    def generate_batch(self, batch_size, shuffle = False):
        if shuffle:
            shuffled_arg = np.arange(self.length)
            np.random.shuffle(shuffled_arg)
            self.inputs = self.inputs[shuffled_arg]
            self.targets = self.targets[shuffled_arg]
            self.syntax_inputs = self.syntax_inputs[shuffled_arg]
            self.syntax_direct_inputs = self.syntax_direct_inputs[shuffled_arg]
            self.text = self.text[shuffled_arg]
        n_batch = int(self.length / batch_size)
        if self.length % batch_size != 0:
            n_batch += 1
        slices = np.split(np.arange(n_batch * batch_size), n_batch)
        slices[-1] = slices[-1][:(self.length - batch_size * (n_batch - 1))]
        return slices

    def get_slice(self, index_list):
        inputs, targets, input_text = self.inputs[index_list], self.targets[index_list],self.text[index_list]
        # print(inputs.shape)
        # print(self.inputs_answer.shape)
        inputs=np.concatenate((inputs, self.inputs_answer))
        #print(inputs.shape)
        #input_text=np.concatenate((input_text, self.text_answer))
        syntax_inputs = self.syntax_inputs[index_list]
        syntax_inputs=np.concatenate((syntax_inputs, self.syntax_inputs_answer))
        syntax_direct_inputs = self.syntax_direct_inputs[index_list]
        syntax_direct_inputs=np.concatenate((syntax_direct_inputs, self.syntax_direct_inputs_answer))
        items, n_node, HT, adj, node_masks, node_dict_list = [], [], [], [], [], []
        text_inputs = []

        for u_input in input_text:
            temp_s = []
            for s in u_input:
                single_s = ' '.join(s) + ' [SEP]'
                temp_s.append(single_s)
            temp_s = ' '.join(temp_s)
            # generate origin text
            text_inputs.append(temp_s)

        for doc_index_list in inputs:
            # 该doc下所有word id的list
            temp_s = []
            for sentence_index_list in doc_index_list:
                temp_s += sentence_index_list
            # 该doc下word id的set
            temp_l = list(set(temp_s))
            # 该doc中, word id to node id, 每个doc是一个graph, 有自己的node id
            temp_dic = {temp_l[i]: i for i in range(len(temp_l))}
            n_node.append(temp_l)
            node_dict_list.append(temp_dic)

        # 所有doc中最多的节点数
        max_n_node = np.max([len(node_list) for node_list in n_node])
        num_edge = [len(inputs[i]) + len(syntax_inputs[i]) for i in range(len(inputs))]

        if self.LDA:
            num_edge = [i + self.num_categories for i in num_edge]

        # 所有doc中最多的边数
        max_n_edge = max(num_edge)

        # max_se_len = max([len(i) for i in alias_inputs])

        for idx in range(len(inputs)):
            sentence_list = inputs[idx]
            syntax_sentence_list = syntax_inputs[idx]
            syntax_edge_list = syntax_direct_inputs[idx]
            # 该doc下word id的set
            node = n_node[idx]
            items.append(node + (max_n_node - len(node)) * [0])

            rows, cols, vals = [], [], []
            #有点没搞懂这是啥,形状如何
            for index in range(len(sentence_list)):
                for i in range(len(sentence_list[index])):
                    node_id = node_dict_list[idx][sentence_list[index][i]]
                    rows.append(node_id)
                    cols.append(index)
                    vals.append(1.0)

            for index in range(len(syntax_sentence_list)):
                for i in range(len(syntax_sentence_list[index])):
                    node_id = node_dict_list[idx][syntax_sentence_list[index][i]]
                    rows.append(node_id)
                    cols.append(index + len(sentence_list))
                    vals.append(1.0)

            if len(cols) == 0:
                s = 0
            else:
                s = max(cols) + 1

            if self.LDA:
                for word_id in node:
                    if word_id in self.keywords_dic:
                        temp = self.keywords_dic[word_id]

                        rows += [node_dict_list[idx][word_id]] * len(temp)
                        cols += [topic_id + s for topic_id in temp]
                        vals += [1.0] * len(temp)

            syntax_rows, syntax_cols, syntax_vals = [], [], []
            for edge in syntax_edge_list:
                syntax_rows.append(node_dict_list[idx][edge[0]])
                syntax_cols.append(node_dict_list[idx][edge[1]])
                syntax_vals.append(1.0)
            #本来的研究2删了，我先留着试试
            for index in range(len(syntax_sentence_list)):
                for i in range(len(syntax_sentence_list[index])):
                    node_id = node_dict_list[idx][syntax_sentence_list[index][i]]
                    rows.append(node_id)
                    cols.append(index + len(sentence_list))
                    vals.append(1.0)

            u_H = sp.coo_matrix((vals, (rows, cols)), shape=(max_n_node, max_n_edge))
            HT.append(np.asarray(u_H.T.todense()))

            u_adj = sp.coo_matrix((syntax_vals, (syntax_rows, syntax_cols)), shape=(max_n_node, max_n_node))
            adj.append(np.asarray(u_adj.todense()))

            node_masks.append([1 for j in node] + (max_n_node - len(node)) * [0])

        # HT [A_1.T, A_2.T, ...]
        # items [[doc中所有word id, 0, 0], ...] 补零
        # node_masks [[1, ,1, 1, ..., 1, 0], ] 补零
        # 第二次和第一次返回的顺序是不一样的，现在是按照第一个返回的，加上第二次独特的text_inputs
        return HT, adj, items, targets, node_masks, text_inputs