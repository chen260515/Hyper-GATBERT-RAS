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
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


tokenizer = BertTokenizer.from_pretrained('./bert-base-uncased')
model = BertModel.from_pretrained('./bert-base-uncased')

def machining_text(dataset):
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
        if int(temp[2]) == 3:
            doc_answer_list_original.append(doc_content_list[i])
        i += 1

    doc_answer_list_original = get_cluster_answer(doc_answer_list_original, n_clusters=n_clusters)
    return doc_answer_list_original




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
    return doc_embeddings








# 定义要尝试的不同簇数
cluster_range = [2, 3, 4, 5, 6]
# 存储每个簇数对应的轮廓系数
silhouette_scores = []
doc_embeddings=machining_text(dataset='5')
# 循环尝试不同的簇数
for n_clusters in cluster_range:
    # 使用BERT向量化的输出进行聚类
    kmeans = KMeans(n_clusters=n_clusters)
    labels = kmeans.fit_predict(doc_embeddings)

    # 计算轮廓系数
    silhouette_avg = silhouette_score(doc_embeddings, labels)
    print(f"Number of clusters: {n_clusters}, Average Silhouette Score: {silhouette_avg}")

    # 将轮廓系数存储到列表中
    silhouette_scores.append(silhouette_avg)

# 找到具有最高轮廓系数的簇数
best_cluster_index = silhouette_scores.index(max(silhouette_scores))
best_cluster = cluster_range[best_cluster_index]
best_silhouette_score = silhouette_scores[best_cluster_index]
print(f"Best number of clusters: {best_cluster}, Best Average Silhouette Score: {best_silhouette_score}")