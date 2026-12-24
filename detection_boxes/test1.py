# import pickle
# import json
#
# pickle_path = r"D:\work\LAVIS\detection_boxes\gt\boxes_rank_2.pkl"
# with open(pickle_path, 'rb') as f1:
#     result = pickle.load(f1)
#
# for i in result:
#     data = result[i]
#     sorted_i = sorted(data, reverse=True)
#     if sorted_i[0] > 1:
#         print('max', sorted_i[0])
#         print('min', sorted_i[-1])
#         print('******')
# print(len(result))
# for i in result:
#     #print(i)
#     print(i['pred_instances']['labels'])
# pickle_path = r"D:\work\LAVIS\detection_boxes\results_top9.pkl"
# with open(pickle_path, 'rb') as f1:
#     result = pickle.load(f1)
# print(result[50]['labels'])


# json_path = r"D:\work\LAVIS\detection_boxes\img_id_to_qa_id.json"
# with open(json_path, 'r') as f2:
#     result = json.load(f2)
# print(result)
# comb1_path = r"D:\work\LAVIS\detection_boxes\combination\combination_1.pkl"
# comb2_path = r"D:\work\LAVIS\detection_boxes\combination\combination_2.pkl"
# comb3_path = r"D:\work\LAVIS\detection_boxes\combination\combination_3.pkl"
# with open(comb1_path, 'rb') as f1:
#     comb1 = pickle.load(f1)
# with open(comb2_path, 'rb') as f2:
#     comb2 = pickle.load(f2)
# with open(comb3_path, 'rb') as f3:
#     comb3 = pickle.load(f3)
#
# print(comb3)
import torch
import torch.nn as nn
import numpy as np
w = torch.tensor([[0.2, 0.9],[0.8, 0.3]])
loss_f1 = nn.CrossEntropyLoss()
# #loss_f2 = nn.CrossEntropyLoss(weight=w)
# predict = torch.tensor([0.3, 0.5, 0.4]).unsqueeze(dim=0)
# # gt = torch.tensor([0.1, 0.6, 0.3])
gt = torch.tensor([1, 0])
print(w.size())
print(gt.size())
loss1 = loss_f1(w, gt)
# #loss2 = loss_f2(predict, gt)
print(loss1)
#print(loss2)
# import torch
# import torch.nn.functional as F
#
#
#
# def softmax_cross_entropy_with_softtarget(input, target, reduction='mean'):
#     """
#     :param input: (batch, *)
#     :param target: (batch, *) same shape as input, each item must be a valid distribution: target[i, :].sum() == 1.
#     """
#     logprobs = torch.nn.functional.log_softmax(input.view(input.shape[0], -1), dim=1)
#     batchloss = - torch.sum(target.view(target.shape[0], -1) * logprobs, dim=1)
#     if reduction == 'none':
#         return batchloss
#     elif reduction == 'mean':
#         return torch.mean(batchloss)
#     elif reduction == 'sum':
#         return torch.sum(batchloss)
#     else:
#         raise NotImplementedError('Unsupported reduction mode.')
# # 假设模型的输出是一个概率分布，labels 是对应的软标签
# logits = torch.tensor([[1.2, 2.3, 2.7], [0.9, -1.2, 3.1]])  # 模型的输出
# #print('input shape', logits.size())
# labels = torch.tensor([[0.6, 0.2, 0.2], [0.5,0.8,1.1]]).softmax(dim=1)  # 对应的软标签
# #print('label shape', labels.size())
# #print(labels)
# # 使用 soft cross entropy 损失
# soft_ce_loss = softmax_cross_entropy_with_softtarget(logits, labels)
#
# #print("Soft Cross Entropy Loss:", soft_ce_loss)
#
# #loss1 = loss_f1(logits, labels)
# #print(loss1)
#
# loss = nn.CrossEntropyLoss()
# input = torch.randn(3, 5)
# target = torch.empty(3, dtype=torch.long).random_(5)
# output1 = loss(input, target)
# print('output1', output1)
#
# # Example of target with class probabilities
# input = torch.randn(3, 5)
# target = torch.randn(3, 5).softmax(dim=1)
# output2 = loss(input, target)
# print('output2', output2)