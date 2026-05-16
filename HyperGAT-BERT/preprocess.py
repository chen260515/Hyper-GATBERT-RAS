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
import os
import torch
import matplotlib.pyplot as plt
import time



def read_file(dataset, LDA, syntax, syntax_direct):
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
        i += 1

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
    
   

    keywords_dic = {}
    if LDA:
        # word: 该word属于的topic id list 例如: soccer: [0, 1, 4]
        keywords_dic_original = pickle.load(open('data/' + dataset + '_LDA.p', "rb"))

        for keyword in keywords_dic_original.keys():
            if keyword in vocab_dic and keyword not in keywords_dic:
                keywords_dic[vocab_dic[keyword]] = keywords_dic_original[keyword]

    train_set_y = [j for _, j, _, _ in doc_train_list]

    class_weights = class_weight.compute_class_weight(class_weight='balanced',classes=np.unique(train_set_y),y=train_set_y)

    return doc_content_list, (doc_train_list, doc_train_text_list), (doc_test_list, doc_test_text_list), vocab_dic, labels_dic, max_num_sentence, keywords_dic, class_weights

def process_doc_list(doc_list_original, vocab_dic, labels_dic, syntax, syntax_direct,dataset,name):
    doc_result_list = []
    doc_result_text_list = []

    # 如果需要语法处理，处理整个doc_list_original
    if syntax or syntax_direct:
        all_syntax_docs, all_syntax_edge_lists = get_syntax_sentence(vocab_dic, doc_list_original, syntax, syntax_direct,dataset,name)
    else:
        all_syntax_docs = [ [] for _ in doc_list_original]
        all_syntax_edge_lists = [ [] for _ in doc_list_original]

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

#######新增
def extract_main_subtree(word_digraph, label_dict, sentence):
    # Find the root node
    root = [node for node, out_degree in word_digraph.out_degree() if out_degree == 0][0]
    
    # Use BFS to extract nodes and edges related to the root
    visited = set()
    queue = [root]
    subtree_nodes = set()
    subtree_edges = []
    
    while queue:
        node = queue.pop(0)
        if node not in visited:
            visited.add(node)
            if label_dict[node] in sentence:
                subtree_nodes.add(node)
            for neighbor in word_digraph.successors(node):
                subtree_edges.append((node, neighbor))
                queue.append(neighbor)
    
    return subtree_nodes, subtree_edges

######################


# def visualize_dependency_graph(word_digraph, label_dict, output_folder):
#     G = nx.DiGraph()

#     # 添加节点和边
#     G.add_nodes_from(label_dict.items())
#     G.add_edges_from(word_digraph.edges())

#     # 绘制图形
#     pos = nx.spring_layout(G)

#     # 创建新的图形
#     plt.figure(figsize=(10, 6))
#     ax = plt.gca()

#     # 逐个单词绘制节点和边
#     for node in G.nodes:
#         if node in label_dict.values():
#             words = [word for word, index in label_dict.items() if index == node]
#             if words:
#                 word = words[0]
#                 ax.text(pos[node][0], pos[node][1], word, bbox=dict(facecolor='red', alpha=0.5))

#     for edge in G.edges:
#         start_node, end_node = edge
#         start_words = [word for word, index in label_dict.items() if index == start_node]
#         end_words = [word for word, index in label_dict.items() if index == end_node]
#         if start_words and end_words:
#             start_word, end_word = start_words[0], end_words[0]
#             ax.annotate("", xy=pos[end_node], xytext=pos[start_node], arrowprops=dict(arrowstyle="->"))

#     # 保存图形到文件夹中
#     output_path = os.path.join(output_folder, 'dependency_graph.png') 
#     plt.savefig(output_path)





def get_syntax_sentence(vocab_dic, doc_list_original, syntax, syntax_direct,dataset,name):
    path = f'syntax/{dataset}_{name}.pth'
    all_syntax_docs = []
    all_syntax_edge_lists = []

    # 检查文件是否存在
    if os.path.exists(path):
        # 如果文件存在，则从文件中加载数据
        loaded_data = torch.load(path)
        #print('加载完毕')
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
                #visualize_dependency_graph(word_digraph, label_dict, output_folder)
                               
                if syntax:
                    edges = word_digraph.edges()
                    for edge in edges:
                        if label_dict[edge[0]] in sentence and label_dict[edge[1]] in sentence:
                            syntax_doc.append([vocab_dic[label_dict[edge[0]]], vocab_dic[label_dict[edge[1]]]])

                if syntax_direct:  # Rename this to something like "syntax_subtree"
                    subtree_nodes, subtree_edges = extract_main_subtree(word_digraph, label_dict, sentence)
                    syntax_sentence = set()
                    for node_id in subtree_nodes:
                        if label_dict[node_id] in sentence:
                            syntax_sentence.add(vocab_dic[label_dict[node_id]])
                    syntax_doc.append(list(syntax_sentence))
                
                #if syntax_direct:
                    #longest_path = nx.dag_longest_path(word_digraph)
                    #syntax_sentence = set()
                    #for node_id in longest_path:
                        #if label_dict[node_id] in sentence:
                            #syntax_sentence.add(vocab_dic[label_dict[node_id]])
                        #else:
                            #continue
                    #syntax_doc.append(list(syntax_sentence))
            all_syntax_docs.append(syntax_doc)
            all_syntax_edge_lists.append(syntax_edge_list)

        data_to_save = {
            'all_syntax_docs': all_syntax_docs,
            'all_syntax_edge_lists': all_syntax_edge_lists
        }
        torch.save(data_to_save, path)
    #print(len(all_syntax_docs))
    #print(len(all_syntax_edge_lists))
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