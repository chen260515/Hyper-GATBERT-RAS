import datetime
import math
import numpy as np
import torch
from torch import nn
from torch.nn import Module, Parameter
import torch.nn.functional as F
from sklearn.metrics import accuracy_score,cohen_kappa_score,classification_report,precision_recall_fscore_support
from layers import *
from tqdm import tqdm
import logging
from transformers import BertTokenizer, BertModel


def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable

def trans_to_cpu(variable):
    if torch.cuda.is_available():
        return variable.cpu()
    else:
        return variable


class HGNN_ATT(nn.Module):
    def __init__(self, input_size, n_hid, output_size, dropout=0.3):
        super(HGNN_ATT, self).__init__()
        self.dropout = dropout
        self.gat1 = HyperGraphAttentionLayerSparse(input_size, n_hid, dropout=self.dropout, alpha=0.2, transfer=False,
                                                   concat=True)
        self.gat2 = HyperGraphAttentionLayerSparse(n_hid, output_size, dropout=self.dropout, alpha=0.2, transfer=True,
                                                   concat=False)

    def forward(self, x, H):
        x = self.gat1(x, H)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gat2(x, H)

        return x


class DocumentGraph(Module):
    def __init__(self, opt, pre_trained_weight, class_weights, n_vocabulary, n_categories):
        super(DocumentGraph, self).__init__()
        self.hidden_size = opt.hiddenSize
        self.n_vocabulary = n_vocabulary
        self.n_clusters = opt.n_clusters
        self.n_categories = n_categories
        self.batch_size = opt.batchSize
        self.dropout = opt.dropout
        self.initial_feature = opt.initialFeatureSize
        self.normalization = opt.normalization
        self.dataset = opt.dataset

        self.topic_route = opt.topic_route
        self.route_gate = opt.route_gate
        self.sigmoid_gate = opt.sigmoid_gate
        self.bert_emb = opt.bert_emb
        self.bert_dim = 768
        #self.bert_out = 16
        self.bert_out = 768
        #bert的权重，目前很小，基本没影响，可以加大一点试试，如果0.1
        #self.lam = 1e-9
        self.lam =1

        self.syntax_direct = opt.syntax_direct

        self.embedding = nn.Embedding(self.n_vocabulary + 1, self.initial_feature, padding_idx=0)
        if self.bert_emb:
            self.bert_model = BertModel.from_pretrained('./bert-base-uncased').cuda()
            self.bert_tokenizer = BertTokenizer.from_pretrained('./bert-base-uncased')
            self.bert_layer = nn.Linear(self.bert_dim, self.bert_out, bias=True)

        self.layer_normH = nn.LayerNorm(self.hidden_size, eps=1e-6)
        if self.normalization:
            self.layer_normC = nn.LayerNorm(self.n_categories, eps=1e-6)
        #和研究1比多了一个相似度，所以+1
        if self.topic_route>0:
            if self.bert_emb:
                self.prediction_transform = nn.ModuleList([nn.Linear(self.hidden_size+self.bert_out+1, self.n_categories, bias=True) for i in range(self.topic_route)])
            else:
                self.prediction_transform = nn.ModuleList([nn.Linear(self.hidden_size+1, self.n_categories, bias=True) for i in range(self.topic_route)])
        else:
            if self.bert_emb:
                self.prediction_transform = nn.Linear(self.hidden_size+self.bert_out+1, self.n_categories, bias=True)
            else:
                self.prediction_transform = nn.Linear(self.hidden_size+1, self.n_categories, bias=True)
        #为每个主题赋予权重
        if self.route_gate:
            self.gate = nn.Linear(self.hidden_size, self.topic_route, bias=True)
        self.reset_parameters()
        # pre_trained_weight
        if opt.dataset == 'MR':
            pre_trained_weight = torch.FloatTensor(pre_trained_weight)
            self.embedding = nn.Embedding.from_pretrained(pre_trained_weight, freeze=False, padding_idx=0)

        self.hgnn = HGNN_ATT(self.initial_feature, self.initial_feature, self.hidden_size, dropout=self.dropout)
        self.gat = GraphAttentionLayer(self.initial_feature, self.hidden_size, dropout=0, alpha=0.2)
        self.concat_linear = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.sim = nn.CosineSimilarity(dim=-1, eps=1e-6)

        self.class_weights = class_weights
        self.loss_function = nn.CrossEntropyLoss(weight=trans_to_cuda(torch.Tensor(self.class_weights).float())).cuda()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=opt.lr, weight_decay=opt.l2)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=opt.lr_dc_step, gamma=opt.lr_dc)

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def compute_scores(self, inputs, node_masks, text_inputs=None):
        # hidden: (batch_size, N, hidden_size)
        hidden = inputs * node_masks.view(node_masks.shape[0], -1, 1).float()
        # graph_emb:  (batch_size, hidden_size)
        graph_emb = torch.sum(hidden, 1) / torch.sum(node_masks, -1).repeat(hidden.shape[2], 1).permute(1, 0)
        #b形状为batch_size, hidden_size
        b = self.layer_normH(graph_emb)
        #学生作答的文本
        b0=b[: -self.n_clusters]
        #计算相似性，然后1-类别，太多信息没有啦，我改改
        emb_text = b[: -self.n_clusters].unsqueeze(1).repeat(1, self.n_clusters, 1)
        emb_answer = b[-self.n_clusters:].unsqueeze(0).repeat(emb_text.shape[0], 1, 1)
        # batch_size行，n_clusters列
        sim_matrix = self.sim(emb_text, emb_answer)
        sim_vec=torch.max(sim_matrix, dim=1, keepdim=True)[0]
        #将文本特征b0与相似度sim_vec合并
        b = torch.cat([b0*0.2, sim_vec*0.8], dim=1)
        # b = torch.cat([b0*0.3, sim_vec*0.7], dim=1)
        # b = torch.cat([b0*0.001, sim_vec], dim=1)

        if self.bert_emb:
            tokens_tensor = self.bert_tokenizer(text_inputs, padding='max_length', max_length=512, truncation=True,
                                                return_tensors="pt")
            for key in tokens_tensor:
                tokens_tensor[key] = tokens_tensor[key].cuda()
            with torch.no_grad():
                outputs = self.bert_model(**tokens_tensor)
                text_emb = outputs.last_hidden_state[:, 0, :]
            text_emb = self.bert_layer(text_emb)
            
            b = torch.cat((b, text_emb * self.lam), dim=1)

        if self.topic_route > 0:
            b_list = []
            for i in range(self.topic_route):
                b_list.append(self.prediction_transform[i](b))
            if self.route_gate:
                if self.sigmoid_gate:
                    gate = torch.sigmoid(self.gate(b))
                else:
                    gate = torch.nn.functional.softmax(self.gate(b), dim=1)
                b = torch.stack(b_list, dim=1)
                b = torch.matmul(gate.unsqueeze(1), b).squeeze(1)
            else:
                b = sum(b_list) / self.topic_route
        else:
            b = self.prediction_transform(b)

        pred = b
        # print(pred)

        if self.normalization:
            pred = self.layer_normC(b)

        return pred

    def forward(self, inputs, HT, adj):
        hidden = self.embedding(inputs)
        nodes = self.hgnn(hidden, HT)
        #if self.syntax_direct:
            #nodes_syntax = self.gat(hidden, adj)
            #nodes = self.concat_linear(torch.concat([nodes, nodes_syntax], dim=-1))
        return nodes


def forward(model, HT, adj, items,targets,node_masks, text_inputs=None):
    items = trans_to_cuda(torch.Tensor(items).long())
    HT = trans_to_cuda(torch.Tensor(HT).float())
    adj = trans_to_cuda(torch.Tensor(adj).long())
    node_masks = trans_to_cuda(torch.Tensor(node_masks).float())
    seq_hidden = model.forward(items, HT, adj)
    if text_inputs is not None:
        score_out = model.compute_scores(seq_hidden, node_masks, text_inputs)
    else:
        score_out = model.compute_scores(seq_hidden, node_masks)
    return targets, score_out


def confusion_matrix(actuals, preds):  
    num_classes = len(np.unique(actuals))  
    cm = np.zeros((num_classes, num_classes), dtype=int)  
      
    for a, p in zip(actuals, preds):  
        cm[int(a)][int(p)] += 1  
      
    return cm  
  
def quadratic_weighted_kappa(actuals, preds):  
    cm = confusion_matrix(actuals, preds)  
    num_classes = cm.shape[0]
     #print("Confusion Matrix:",cm)
  
    # 计算实际和预测类别的分布  
    actuals_hist = np.sum(cm, axis=1)  
    preds_hist = np.sum(cm, axis=0)  
    total_texts = np.sum(actuals_hist)
    
    # 打印 num_classes、actuals_hist 和 preds_hist
     #print("Number of Classes:", num_classes)
     # #print("Actuals Histogram:", actuals_hist)
    # print("Predictions Histogram:", preds_hist)
  
    # 计算实际和预测类别的期望矩阵  
    expected_matrix = np.outer(actuals_hist, preds_hist)
    #期望矩阵gui'yi'hua
    normalized_expected_matrix = expected_matrix / total_texts
    # 打印 expected_matrix
    # # print("Expected Matrix:")
   #  print(expected_matrix)
  
    # 计算加权矩阵  
    weighted_matrix = np.zeros((num_classes, num_classes))  
    for i in range(num_classes):  
        for j in range(num_classes):  
            weighted_matrix[i, j] = (i - j) ** 2  
     # 打印 weighted_matrix
    # print("Weighted Matrix:")
   #  print(weighted_matrix)

  
    # 计算分子和分母  
    num = np.sum(weighted_matrix * cm)  
    den = np.sum(weighted_matrix * normalized_expected_matrix) 
    
    # 打印 num 和 den
    # print("Numerator:", num)
   #  print("Denominator:", den)
  
    return 1 - num / den  


def train_model(model, train_data, opt):
    model.scheduler.step()
    logging.info('start training: %s', datetime.datetime.now())
    model.train()
    total_loss = 0.0
    slices = train_data.generate_batch(opt.batchSize, True)
    for step in tqdm(range(len(slices)), total=len(slices), ncols=70, leave=False,unit='b'):
        index_list = slices[step]
        HT, adj, items, targets, node_masks, text_inputs = train_data.get_slice(index_list)
        model.optimizer.zero_grad()
        if opt.bert_emb == False:
            targets, scores = forward(model, HT, adj, items, targets, node_masks)
        else:
            targets, scores = forward(model, HT, adj, items, targets, node_masks, text_inputs)
        # print("targets:", targets)
        # print("scores:", scores)
        targets = trans_to_cuda(torch.Tensor(targets).long())
        loss = model.loss_function(scores, targets)
        
        loss.backward()
        model.optimizer.step()
        total_loss += loss

    logging.info('\tLoss:\t%.4f' % (total_loss))

def test_model(model, test_data, opt, verbose=True):
    model.eval()
    test_pred = []
    test_labels = []
    slices = test_data.generate_batch(10, False)
    for step in tqdm(range(len(slices)), total=len(slices), ncols=70,leave=False, unit='b'):
        index_list = slices[step]
        HT, adj, items, targets, node_masks, text_inputs = test_data.get_slice(index_list)
        if opt.bert_emb == False:
            targets, scores = forward(model, HT,adj, items, targets, node_masks)
        else:
            targets, scores = forward(model, HT,adj, items, targets, node_masks, text_inputs)
        pre_indices = scores.topk(1)[1]
        test_labels += list(targets)
        test_pred += list(trans_to_cpu(pre_indices).detach().numpy())

    details = classification_report(test_labels, test_pred, digits=4)
     #print(test_labels, test_pred)
    acc = accuracy_score(test_labels, test_pred)
    ccmm=confusion_matrix(test_labels, test_pred)
    qwk=quadratic_weighted_kappa(test_labels, test_pred)
    #print(ccmm)

    if verbose:
        logging.info("Test Precision, Recall and F1-Score...")
        logging.info(classification_report(test_labels, test_pred, digits=4))
        logging.info("Macro average Test Precision, Recall and F1-Score...")
        logging.info(precision_recall_fscore_support(test_labels, test_pred, average='macro'))
        logging.info("Micro average Test Precision, Recall and F1-Score...")
        logging.info(precision_recall_fscore_support(test_labels, test_pred, average='micro'))

    return details, acc,qwk, test_pred, test_labels