from nltk.corpus import stopwords
import nltk
from nltk.wsd import lesk
from nltk.corpus import wordnet as wn
from nltk.parse import CoreNLPDependencyParser
from nltk import tokenize
from utils import clean_str, show_statisctic, clean_document, clean_str_simple_version
import collections
from collections import Counter
import random
import numpy as np
import pickle
import json
from sklearn.utils import class_weight
import networkx as nx
import logging
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import torch
from transformers import BertTokenizer, BertModel
from sklearn.metrics import silhouette_score

tokenizer = BertTokenizer.from_pretrained('./bert-base-uncased')
model = BertModel.from_pretrained('./bert-base-uncased')

def read_file(dataset, LDA, syntax, syntax_direct, n_clusters):
    doc_content_list = []
    doc_sentence_list = []
    f = open('data/' + dataset + '_corpus.txt', 'rb')

    for line in f.readlines():
        doc_content_list.append(line.strip().decode('latin1'))
        # doc_sentence_list[0]: [sentenceA, sentenceB, ...]
        doc_sentence_list.append(tokenize.sent_tokenize(clean_str_simple_version(doc_content_list[-1], dataset)))
    f.close()

    # doc_content_list[0] = [[wordAA, wordAB, ...], [wordBA, wordBB, ...],...]
    doc_content_list = clean_document(doc_sentence_list, dataset)

    max_num_sentence = show_statisctic(doc_content_list)

    doc_train_list_original = []
    doc_test_list_original = []
    labels_dic = {}
    label_count = Counter()

    # 答案集
    doc_answer_list_original = []

    i = 0
    f = open('data/' + dataset + '_labels.txt', 'r')
    lines = f.readlines()
    for line in lines:
        temp = line.strip().split("\t")
        if temp[1].find('test') != -1:
            doc_test_list_original.append((doc_content_list[i], temp[2]))
        elif temp[1].find('train') != -1:
            doc_train_list_original.append((doc_content_list[i], temp[2]))
        if not temp[2] in labels_dic:
            labels_dic[temp[2]] = len(labels_dic)
        label_count[temp[2]] += 1
        # if int(temp[2]) == 2:
        if int(temp[2]) == 3:
            doc_answer_list_original.append(doc_content_list[i])
        i += 1

    doc_answer_list_original = get_cluster_answer(doc_answer_list_original, n_clusters=n_clusters)
    for i in range(len(doc_answer_list_original)):
        # doc_answer_list_original[i] = (doc_answer_list_original[i], '2')
        doc_answer_list_original[i] = (doc_answer_list_original[i], '3')
    f.close()
    logging.info(label_count)

    # word_freq = Counter()
    word_set = set()
    for doc_words in doc_content_list:
        for words in doc_words:
            for word in words:
                word_set.add(word)
                # word_freq[word] += 1

    vocab = sorted(list(word_set))

    vocab_dic = {}
    for word in vocab:
        vocab_dic[word] = len(vocab_dic) + 1

    logging.info('Total_number_of_words: ' + str(len(vocab)))
    logging.info('Total_number_of_categories: ' + str(len(labels_dic)))

    # doc_train_list[i]: ([[wordAA_id, wordAB_id, ...], [wordBA_id, wordBB_id, ...], ...], label_id)
    doc_train_list,doc_train_text_list= process_doc_list(doc_train_list_original, vocab_dic, labels_dic, syntax, syntax_direct,dataset,'train')
    doc_test_list,doc_test_text_list = process_doc_list(doc_test_list_original, vocab_dic, labels_dic, syntax, syntax_direct,dataset,'test')
    doc_answer_list,doc_answer_text_list = process_doc_list(doc_answer_list_original, vocab_dic, labels_dic, syntax, syntax_direct,dataset,'answer')

    keywords_dic = {}
    if LDA:
        # word: 该word属于的topic id list 例如: soccer: [0, 1, 4]
        keywords_dic_original = pickle.load(open('data/' + dataset + '_LDA.p', "rb"))

        for keyword in keywords_dic_original.keys():
            if keyword in vocab_dic and keyword not in keywords_dic:
                keywords_dic[vocab_dic[keyword]] = keywords_dic_original[keyword]

    train_set_y = [j for _, j, _, _ in doc_train_list]

    class_weights = class_weight.compute_class_weight(class_weight='balanced',classes=np.unique(train_set_y),y=train_set_y)

    return doc_content_list, (doc_train_list, doc_train_text_list), (doc_test_list, doc_test_text_list),(doc_answer_list, doc_answer_text_list), vocab_dic, labels_dic, max_num_sentence, keywords_dic, class_weights


def process_doc_list(doc_list_original, vocab_dic, labels_dic, syntax, syntax_direct, dataset, name):
    doc_result_list = []
    doc_result_text_list = []

    # 如果需要语法处理，处理整个doc_list_original
    if syntax or syntax_direct:
        all_syntax_docs, all_syntax_edge_lists = get_syntax_sentence(vocab_dic, doc_list_original, syntax,
                                                                     syntax_direct, dataset, name)
    else:
        all_syntax_docs = [[] for _ in doc_list_original]
        all_syntax_edge_lists = [[] for _ in doc_list_original]

    for (doc, label), syntax_doc, syntax_edge_list in zip(doc_list_original, all_syntax_docs, all_syntax_edge_lists):
        temp_doc = []
        temp_text_doc = []
        for sentence in doc:
            if len(sentence) < 1:
                continue
            temp = []
            temp_text = []
            for word in sentence:
                temp.append(vocab_dic[word])
                temp_text.append(word)
            temp_doc.append(temp)
            temp_text_doc.append(temp_text)

        if len(temp_doc) < 1:
            continue
        doc_result_list.append((temp_doc, labels_dic[label], syntax_doc, syntax_edge_list))
        doc_result_text_list.append(temp_text_doc)

    return doc_result_list, doc_result_text_list


def get_syntax_sentence(vocab_dic, doc_list_original, syntax, syntax_direct, dataset, name):
    path = f'syntax/{dataset}_{name}.pth'
    all_syntax_docs = []
    all_syntax_edge_lists = []

    # 检查文件是否存在
    if os.path.exists(path):
        # 如果文件存在，则从文件中加载数据
        loaded_data = torch.load(path)
        # print('加载完毕')
        all_syntax_docs = loaded_data['all_syntax_docs']
        all_syntax_edge_lists = loaded_data['all_syntax_edge_lists']
    else:
        # 文件不存在时，使用corenlp服务
        dep_parser = CoreNLPDependencyParser(url='http://localhost:6006')

        for doc, _ in doc_list_original:
            syntax_doc = []
            syntax_edge_list = []
            for sentence in doc:
                # 获取语法超边
                parse = dep_parser.parse(sent=sentence)
                dg = parse.__next__()
                word_digraph = dg.nx_graph()
                # node id to word
                label_dict = dg.nx_labels
                if syntax:
                    edges = word_digraph.edges()
                    for edge in edges:
                        if label_dict[edge[0]] in sentence and label_dict[edge[1]] in sentence:
                            syntax_doc.append([vocab_dic[label_dict[edge[0]]], vocab_dic[label_dict[edge[1]]]])

                if syntax_direct:
                    longest_path = nx.dag_longest_path(word_digraph)
                    syntax_sentence = set()
                    for node_id in longest_path:
                        if label_dict[node_id] in sentence:
                            syntax_sentence.add(vocab_dic[label_dict[node_id]])
                        else:
                            continue
                    syntax_doc.append(list(syntax_sentence))
            all_syntax_docs.append(syntax_doc)
            all_syntax_edge_lists.append(syntax_edge_list)

        data_to_save = {
            'all_syntax_docs': all_syntax_docs,
            'all_syntax_edge_lists': all_syntax_edge_lists
        }
        torch.save(data_to_save, path)
    # print(len(all_syntax_docs))
    # print(len(all_syntax_edge_lists))
    return all_syntax_docs, all_syntax_edge_lists

def loadGloveModel(gloveFile, vocab_dic, matrix_len):
    logging.info("Loading Glove Model")
    f = open(gloveFile, 'r', encoding='utf-8')
    gloveModel = {}
    glove_embedding_dimension = 0
    for line in f:
        splitLine = line.split()
        word = splitLine[0]
        glove_embedding_dimension = len(splitLine[1:])
        embedding = np.array([float(val) for val in splitLine[1:]])
        gloveModel[word] = embedding

    words_found = 0
    weights_matrix = np.zeros((matrix_len, glove_embedding_dimension))
    weights_matrix[0] = np.zeros((glove_embedding_dimension,))

    for word in vocab_dic:
        if word in gloveModel:
            weights_matrix[vocab_dic[word]] = gloveModel[word]
            words_found += 1
        else:
            weights_matrix[vocab_dic[word]] = np.full_like(gloveModel['the'], 0)

    # logging.info("Total ", len(vocab_dic), " words")
    logging.info("Total %s words", len(vocab_dic))
    # logging.info("Done.", words_found, " words loaded from", gloveFile)
    logging.info(f"Done. {words_found} words loaded from {gloveFile}")
    return weights_matrix


def get_bert_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    outputs = model(**inputs)
    # 使用CLS标记的输出作为文本的向量表示
    return outputs.last_hidden_state[:,0,:].squeeze().detach().numpy()

def get_cluster_answer(doc_content_list, n_clusters):
    doc_as_str = []
    for doc in doc_content_list:
        sentence_as_str = []
        for sentence in doc:
            sentence_as_str.append(' '.join(sentence))
        doc_as_str.append(' '.join(sentence_as_str))

    doc_embeddings = [get_bert_embedding(doc) for doc in doc_as_str]

    # 使用BERT向量化的输出进行聚类
    kmeans = KMeans(n_clusters=n_clusters)
    labels = kmeans.fit_predict(doc_embeddings)

    doc_cluster_dict = dict()
    doc_cluster_dict_original = dict()
    for i in range(n_clusters):
        doc_cluster_dict[i] = []
        doc_cluster_dict_original[i] = []

    for i in range(len(labels)):
        doc_cluster_dict[labels[i]].append(doc_as_str[i])
        doc_cluster_dict_original[labels[i]].append(doc_content_list[i])

    doc_answer_list = []
    for doc_cluster_key in doc_cluster_dict.keys():
        # 为每个聚类创建一个嵌入向量的子集
        doc_embeddings_cluster = [doc_embeddings[i] for i in range(len(labels)) if labels[i] == doc_cluster_key]
        # 使用子集计算相似性
        answer_index = compute_sim(doc_embeddings_cluster)
        doc_answer_list.append(doc_cluster_dict_original[doc_cluster_key][answer_index])

    return doc_answer_list



def compute_sim(doc_embeddings):
    # 使用余弦相似性计算相似性矩阵
    sim_matrix = cosine_similarity(doc_embeddings)
    # 返回最相似的文档的索引
    return sim_matrix.sum(axis=1).argsort()[-1]