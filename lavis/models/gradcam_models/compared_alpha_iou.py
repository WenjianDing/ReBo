import logging
import string
import random
import copy
import time
import cv2
import os

import numpy as np
from skimage import transform as skimage_transform
from scipy.ndimage import filters
from matplotlib import pyplot as plt
from itertools import groupby, count


import torch
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from transformers import T5TokenizerFast
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from lavis.models.med import BertConfig, BertModel
from lavis.models.vit import VisionTransformer
from lavis.models.gradcam_models.gradcam_loss_functions import UoT_Loss, IoU_Loss, Compared_Alpha_IoU_Loss, Alpha_IoU_Loss
from functools import partial
from transformers import BertTokenizer
import warnings


#compared alpha iou
class GradCam_Compared_Alpha_IoU:
    def __init__(self,
                 max_txt_len=128,
                 albef_text_encoder="/root/autodl-tmp/LAVIS/downloads/albef/bert-base-uncased",
                 albef_model_path="/root/autodl-tmp/LAVIS/downloads/albef/vqa.pth",
                 albef_bert_config_path="/root/autodl-tmp/LAVIS/downloads/albef/config_bert.json",
                 ):
        super().__init__()
        #self.iou_loss = IoU_Loss()
        #self.uot_loss = UoT_Loss()
        self.compared_iou_loss = Compared_Alpha_IoU_Loss()
        #self.alpha_iou_loss = Alpha_IoU_Loss()
        #print('111111111')
        self.max_txt_len = max_txt_len
        self.albef_text_encoder = albef_text_encoder
        self.albef_bert_config_path = albef_bert_config_path
        self.albef_model_path = albef_model_path
        self.albef_tokenizer = BertTokenizer.from_pretrained(self.albef_text_encoder)
        self.albef_model = VL_Transformer_ITM(text_encoder=self.albef_text_encoder,
                                   config_bert=self.albef_bert_config_path)
        checkpoint = torch.load(self.albef_model_path)
        msg = self.albef_model.load_state_dict(checkpoint, strict=False)
        self.albef_model.eval()
        block_num = 8
        self.albef_model.text_encoder.base_model.base_model.encoder.layer[block_num].crossattention.self.save_attention = True
        #print('2222222222222222222')
    def forward(self, iou_data, iou_data_gt, albef_image, count, rgb_image_permute):
        total_intersection_loss = 0
        total_union_loss = 0
        total_compared_iou_loss = 0
        total_zero_ratio = 0
        device = albef_image.device
        self.albef_model.to(device)
        #print('device', device)
        #print('count', count)
        total_count = sum(count)

        text_gradcam = self.albef_tokenizer(
            iou_data,
            padding='longest',
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(device)
        text_gradcam_gt = self.albef_tokenizer(
            iou_data_gt,
            padding='longest',
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(device)


        vl_output = self.albef_model(albef_image, text_gradcam)
        loss_gradcam = vl_output[:, 1].sum()
        self.albef_model.zero_grad()
        loss_gradcam.backward()
        #print('loss gradcam', loss_gradcam)
        with torch.no_grad():
            grads = self.albef_model.text_encoder.base_model.base_model.encoder.layer[
                8].crossattention.self.get_attn_gradients()
            cams = self.albef_model.text_encoder.base_model.base_model.encoder.layer[8].crossattention.self.get_attention_map()
            s1 = cams.size()[2]
            s2 = grads.size()[2]
            mask_cams = torch.ones([total_count, 1, s1, 1, 1], dtype=torch.long).to(device)
            mask_grads = torch.ones([total_count, 1, s2, 1, 1], dtype=torch.long).to(device)
            cams = cams[:, :, :, 1:].reshape(total_count, 12, -1, 24, 24)
            cams = cams * mask_cams
            grads = grads[:, :, :, 1:].clamp(0).reshape(total_count, 12, -1, 24, 24) * mask_grads
            gradcam = cams * grads
            gradcam = gradcam.mean(1).cpu().detach().numpy()
            gramcam_average = gradcam.mean(1)



        vl_output_gt = self.albef_model(albef_image, text_gradcam_gt)
        loss_gradcam_gt = vl_output_gt[:, 1].sum()
        self.albef_model.zero_grad()
        loss_gradcam_gt.backward()
        with torch.no_grad():
            grads_gt = self.albef_model.text_encoder.base_model.base_model.encoder.layer[
                8].crossattention.self.get_attn_gradients()
            cams_gt = self.albef_model.text_encoder.base_model.base_model.encoder.layer[8].crossattention.self.get_attention_map()
            s1_gt = cams_gt.size()[2]
            s2_gt = grads_gt.size()[2]
            mask_cams_gt = torch.ones([total_count, 1, s1_gt, 1, 1], dtype=torch.long).to(device)
            mask_grads_gt = torch.ones([total_count, 1, s2_gt, 1, 1], dtype=torch.long).to(device)
            cams_gt = cams_gt[:, :, :, 1:].reshape(total_count, 12, -1, 24, 24)
            cams_gt = cams_gt * mask_cams_gt
            grads_gt = grads_gt[:, :, :, 1:].clamp(0).reshape(total_count, 12, -1, 24, 24) * mask_grads_gt
            gradcam_gt = cams_gt * grads_gt
            gradcam_gt = gradcam_gt.mean(1).cpu().detach().numpy()
            gramcam_average_gt = gradcam_gt.mean(1)


        attmap_list = []
        attmap_list_gt = []
        for i in range(total_count):
            gradcam_image_each, attmap_each = self.getAttMap(rgb_image_permute[i:(i+1), :, :, :], gramcam_average[i:(i+1), :, :])
            attmap_list.append(attmap_each)
            gradcam_image_each_gt, attmap_each_gt = self.getAttMap(rgb_image_permute[i:(i+1), :, :, :], gramcam_average_gt[i:(i+1), :, :])
            attmap_list_gt.append(attmap_each_gt)


        attmap = torch.cat(attmap_list, dim=0)
        attmap_gt = torch.cat(attmap_list_gt, dim=0)
        #print('attmap list', attmap_list)
        #gradcam_image_total, attmap_total = self.getAttMap(rgb_image_permute, gramcam_average)
        #print('attmap2', attmap_total.size())
        #print(attmap==attmap_total)
        zb_list = []
        zb_list_gt = []
        c, height, width, n = attmap.size()
        #这里将beta调小，可以使得IOU整体变大，优化会变得更简单。
        beta = 0.6
        #hw_list_image = []
        for k in range(c):
            condition_indices = torch.where(attmap[k, :, :, 0] > beta)
            x_list = list(set(condition_indices[0].tolist()))
            y_list = list(set(condition_indices[1].tolist()))
            x_list = sorted(x_list)
            y_list = sorted(y_list)

            condition_indices_gt = torch.where(attmap_gt[k, :, :, 0] > beta)
            x_list_gt = list(set(condition_indices_gt[0].tolist()))
            y_list_gt = list(set(condition_indices_gt[1].tolist()))
            x_list_gt = sorted(x_list_gt)
            y_list_gt = sorted(y_list_gt)
            try:
                x_continue = self.find_continue(x_list)
                y_continue = self.find_continue(y_list)
                x_min = x_continue[0]
                x_max = x_continue[-1]
                y_min = y_continue[0]
                y_max = y_continue[-1]

                x_continue_gt = self.find_continue(x_list_gt)
                y_continue_gt = self.find_continue(y_list_gt)
                x_min_gt = x_continue_gt[0]
                x_max_gt = x_continue_gt[-1]
                y_min_gt = y_continue_gt[0]
                y_max_gt = y_continue_gt[-1]
            except:
                x_min = 0
                x_max = 0
                y_min = 0
                y_max = 0

                x_min_gt = 0
                x_max_gt = 0
                y_min_gt = 0
                y_max_gt = 0
            zb_list.append((x_min, x_max, y_min, y_max))
            zb_list_gt.append((x_min_gt, x_max_gt, y_min_gt, y_max_gt))


        zb_list_image = []
        zb_list_image_gt = []
        start_idx = 0
        for length in count:
            sublist = zb_list[start_idx: start_idx + length]
            sublist_gt = zb_list_gt[start_idx: start_idx + length]
            zb_list_image.append(sublist)
            zb_list_image_gt.append(sublist_gt)
            start_idx += length
        # l1 = len(zb_list_image)
        # l2 = len(hw_list_image)
        # print(zb_list_image)
        # print(hw_list_image)
        # print(l1==l2)
        for zb_each, zb_each_gt in zip(zb_list_image, zb_list_image_gt):
            #intersection loss and union loss
            #average_intersection = self.calculate_intersection_loss(each)
            #average_union = self.calculate_union_loss(each, height, width)
            #average_union = self.solution(each)
            #average_union = Solution(each).rectangleArea()
            each_iou, zero_ratio = self.compared_iou_loss(zb_each, zb_each_gt)
            total_compared_iou_loss += (1-each_iou)
            total_zero_ratio += zero_ratio
            #each_iou_loss = self.iou_loss(each)
            #each_union_loss = self.uot_loss(each, height, width)
            #total_intersection_loss += each_iou_loss
            #total_union_loss += each_union_loss
        # print('iou', total_intersection_loss)
        # print('uot', total_union_loss)
        total_compared_iou_loss = torch.tensor(total_compared_iou_loss, device=device, requires_grad=True, dtype=torch.float)
        #total_intersection_loss = torch.tensor(total_intersection_loss, device=device, requires_grad=True, dtype=torch.float)
        #total_union_loss = torch.tensor(total_union_loss, device=device, requires_grad=True, dtype=torch.float)
        #total_intersection_loss = torch.tensor(total_intersection_loss)
        #total_union_loss = torch.tensor(total_union_loss)
        return total_compared_iou_loss, total_zero_ratio


    def getAttMap(self, img, attMap, blur=True, overlap=True):
        # print('img size', img.shape)
        # [20,224,224,3]
        # print('attMap1 shape', attMap.shape)
        # [20,16,16]
        attMap -= attMap.min()
        if attMap.max() > 0:
            attMap /= attMap.max()
            # [20,16,16]
        # t1 = time.time()
        # attMap = skimage_transform.resize(attMap, (img.shape[:3]), order=3, mode='constant')
        # [bz, 384, 384]
        # print('attMap2', attMap1.shape)
        # t2 = time.time()
        # print('skimage', (t2 - t1)*100)

        # t3 = time.time()
        target_size = img.shape[1:3]
        attMap_tensor = torch.from_numpy(attMap)
        attMap_tensor = torch.unsqueeze(attMap_tensor, dim=0)
        # [1,1,24,24]
        # print('attMap_tensor1', attMap_tensor.size())
        resized_attMap = F.interpolate(attMap_tensor, size=target_size, mode='bilinear', align_corners=False)
        # [1,1,384,384]
        # print('attMap_tensor2', resized_attMap.size())
        resized_attMap = torch.squeeze(resized_attMap, dim=0)
        attMap = resized_attMap.numpy()
        # print('attMap_tensor3', attMap.shape)
        # t4 = time.time()
        # print('tensor', (t4 - t3)*100)

        # t3 = time.time()
        # print('torch', t3 - t2)
        # print('attMap_numpy', attMap.shape)
        # [20,224,224]
        if blur:
            attMap = filters.gaussian_filter(attMap, 0.02 * max(img.shape[:3]))
            attMap -= attMap.min()
            attMap /= attMap.max()
        # print('attMap3', attMap.shape)
        # [20,224,224]
        # 更改为数值越大，颜色越红
        cmap = plt.get_cmap('jet')
        attMapV = cmap(attMap)
        # print('attMapV shape1', attMapV.shape)
        # [20,224,224,4]
        # attMapV = np.delete(attMapV, 3, 2)
        # print('attMapV 1', attMapV)
        attMapV = np.delete(attMapV, 1, 3)
        # print('attMapV shape2', attMapV.shape)
        # print('attMapV 2', attMapV)
        # [20,224,224,3]
        # attMap = torch.tensor(attMap, dtype=torch.float32).to(img.device)
        # attMapV = torch.tensor(attMapV, dtype=torch.float32).to(img.device)
        attMap = torch.tensor(attMap).to(img.device)
        attMapV = torch.tensor(attMapV).to(img.device)
        if overlap:
            attMap = 1 * (1 - attMap ** 0.7).reshape(attMap.shape + (1,)) * img + (attMap ** 0.7).reshape(
                attMap.shape + (1,)) * attMapV
        # print('attMap final', attMap.shape)
        # print('attMapV final', attMapV.shape)
        attMap /= attMap.max()
        return attMap, attMapV

    def find_continue(self, list_input):
        # print('list input', list_input)
        c = count()
        val = max((list(g) for _, g in groupby(list_input, lambda x: x - next(c))), key=len)
        return val

    # def area(self, rect):
    #     x1, x2, y1, y2 = rect
    #     return (x2 - x1) * (y2 - y1)
    #
    # def intersection(self, rect1, rect2):
    #     x1, x2, y1, y2 = rect1
    #     x3, x4, y3, y4 = rect2
    #     x5 = max(x1, x3)
    #     y5 = max(y1, y3)
    #     x6 = min(x2, x4)
    #     y6 = min(y2, y4)
    #     if x5 < x6 and y5 < y6:
    #         # return (x5, y5, x6, y6)
    #         return (x5, x6, y5, y6)
    #     else:
    #         return None

    # def calculate_iou(self, rect1, rect2):
    #     x1_1, x2_1, y1_1, y2_1 = rect1
    #     x1_2, x2_2, y1_2, y2_2 = rect2
    #
    #     intersection_area = max(0, min(x2_1, x2_2) - max(x1_1, x1_2)) * max(0, min(y2_1, y2_2) - max(y1_1, y1_2))
    #     rect1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    #     rect2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    #     try:
    #         iou = intersection_area / float(rect1_area + rect2_area - intersection_area)
    #     # 如果两个矩形框没有交，那么iou为0
    #     except:
    #         iou = 0
    #     return iou
    #
    # # 计算矩形框之间的交除以矩形框的并
    # def calculate_intersection_loss(self, zb_list):
    #     total_intersection_loss = 0
    #     total_count = 0
    #     # 1,2; 1,3; 2,3分别计算loss
    #     for i in range(len(zb_list)):
    #         for j in range(i + 1, len(zb_list)):
    #             rect1 = zb_list[i]
    #             rect2 = zb_list[j]
    #             total_count += 1
    #             intersection_loss = self.calculate_iou(rect1, rect2)
    #             total_intersection_loss += intersection_loss
    #     if total_intersection_loss == 0:
    #         # 任意2个rect都不相交的话，loss=0
    #         avg_iou = 0
    #     else:
    #         avg_iou = total_intersection_loss / total_count
    #     return avg_iou
    #
    # # 计算矩形框之间的交除以矩形框的并（conditional）
    # def calculate_conditional_intersection_loss(self, zb_list):
    #     total_intersection_loss = 0
    #     total_count = 0
    #     # 1,2; 1,3; 2,3分别计算loss
    #     for i in range(len(zb_list)):
    #         for j in range(i + 1, len(zb_list)):
    #             rect1 = zb_list[i]
    #             rect2 = zb_list[j]
    #             total_count += 1
    #             intersection_loss = self.calculate_iou(rect1, rect2)
    #             total_intersection_loss += intersection_loss
    #     if total_intersection_loss == 0:
    #         # 任意2个rect都不相交的话，loss=0
    #         avg_iou = 0
    #     else:
    #         avg_iou = total_intersection_loss / total_count
    #     return avg_iou
    #
    # # 计算矩形框的并集除以图片的面积
    # def calculate_union_loss(self, rectangles, height, width):
    #     # print('rectangles', rectangles)
    #     total_area = 0
    #     intersections = []
    #     for i in range(len(rectangles)):
    #         total_area += self.area(rectangles[i])
    #         current_intersection = rectangles[i]
    #
    #         for j in range(i + 1, len(rectangles)):
    #             current_intersection = self.intersection(current_intersection, rectangles[j])
    #             if current_intersection is None:
    #                 break
    #
    #         if current_intersection is not None:
    #             intersections.append(current_intersection)
    #
    #     for inter in intersections:
    #         total_area -= self.area(inter)
    #     union_ratio = total_area / (height * width)
    #     union_loss = 1 - union_ratio
    #     # print('union_loss each', union_loss)
    #     return union_loss
    #
    # def calculate_compared_loss(self, zb_each, zb_each_gt):
    #     total_iou = 0
    #     total_count = 0
    #     l = len(zb_each)
    #     for i in range(l):
    #         rect1 = zb_each[i]
    #         rect2 = zb_each_gt[i]
    #         total_count += 1
    #         iou = self.calculate_iou(rect1, rect2)
    #         total_iou += iou
    #     if total_iou == 0:
    #         # 任意2个rect都不相交
    #         avg_iou = 0
    #     else:
    #         avg_iou = total_iou / total_count
    #     return avg_iou

    # def select_qa_from_predict(self, output_texts):
    #     num = len(output_texts)
    #     predict_qas = []
    #     for i in range(num):
    #         predict_each = output_texts[i]
    #         try:
    #             parts = predict_each.split(';')
    #             for part in parts:
    #                 if part.strip().startswith("question:"):
    #                     question = part.strip().replace("question:", "Q:")
    #                 elif part.strip().startswith("answer:"):
    #                     answer = part.strip().replace("answer:", "A:")
    #             selected = question + ' ' + answer
    #             predict_qas.append(selected)
    #         except:
    #             half = predict_each[:len(predict_each) // 2]
    #             predict_qas.append(half)
    #     return predict_qas



class VL_Transformer_ITM(nn.Module):
    def __init__(self,
                 text_encoder=None,
                 config_bert=''
                 ):
        super().__init__()

        bert_config = BertConfig.from_json_file(config_bert)
        # self.visual_encoder = VisionTransformer(
        #     img_size=384, patch_size=16, embed_dim=768, depth=12, num_heads=12,
        #     mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
        self.visual_encoder = VisionTransformer(
            img_size=384, patch_size=16, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
        self.text_encoder = BertModel.from_pretrained(text_encoder, config=bert_config, add_pooling_layer=False)
        self.itm_head = nn.Linear(768, 2)


    def forward(self, image, text):
        image_embeds = self.visual_encoder(image)
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)
        output = self.text_encoder(text.input_ids,
                                   attention_mask=text.attention_mask,
                                   encoder_hidden_states=image_embeds,
                                   encoder_attention_mask=image_atts,
                                   return_dict=True,
                                   )
        vl_embeddings = output.last_hidden_state[:, 0, :]
        vl_output = self.itm_head(vl_embeddings)
        return vl_output


# class Node:
#     def __init__(self):
#         self.l = self.r = 0
#         self.cnt = self.length = 0
#
#
# class SegmentTree:
#     def __init__(self, nums):
#         n = len(nums) - 1
#         self.nums = nums
#         self.tr = [Node() for _ in range(n << 2)]
#         self.build(1, 0, n - 1)
#
#     def build(self, u, l, r):
#         self.tr[u].l, self.tr[u].r = l, r
#         if l != r:
#             mid = (l + r) >> 1
#             self.build(u << 1, l, mid)
#             self.build(u << 1 | 1, mid + 1, r)
#
#     def modify(self, u, l, r, k):
#         if self.tr[u].l >= l and self.tr[u].r <= r:
#             self.tr[u].cnt += k
#         else:
#             mid = (self.tr[u].l + self.tr[u].r) >> 1
#             if l <= mid:
#                 self.modify(u << 1, l, r, k)
#             if r > mid:
#                 self.modify(u << 1 | 1, l, r, k)
#         self.pushup(u)
#
#     def pushup(self, u):
#         if self.tr[u].cnt:
#             self.tr[u].length = self.nums[self.tr[u].r + 1] - \
#                 self.nums[self.tr[u].l]
#         elif self.tr[u].l == self.tr[u].r:
#             self.tr[u].length = 0
#         else:
#             self.tr[u].length = self.tr[u << 1].length + \
#                 self.tr[u << 1 | 1].length
#
#     @property
#     def length(self):
#         return self.tr[1].length
#
#
# class Solution:
#     def __init__(self, rectangles):
#         self.rectangles = rectangles
#
#     def rectangleArea(self):
#         segs = []
#         alls = set()
#         for x1, x2, y1, y2 in self.rectangles:
#             #print(x1, y1, x2, y2)
#             # 矩形左侧线段
#             segs.append((x1, y1, y2, 1))
#             # 矩形右侧线段
#             segs.append((x2, y1, y2, -1))
#             # 存储所有出现过的 Y 坐标
#             alls.update([y1, y2])
#
#         segs.sort()
#
#         # Y 坐标排序，离散化
#         alls = sorted(alls)
#         tree = SegmentTree(alls)
#         m = {v: i for i, v in enumerate(alls)}
#         ans = 0
#         for i, (x, y1, y2, k) in enumerate(segs):
#             if i:
#                 # Y 坐标被覆盖的长度 乘以 相邻横坐标之差
#                 ans += tree.length * (x - segs[i - 1][0])
#             tree.modify(1, m[y1], m[y2] - 1, k)
#         return ans