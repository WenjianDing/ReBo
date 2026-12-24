import numpy as np
from scipy.ndimage import filters
from matplotlib import pyplot as plt
from itertools import groupby, count
import torch
import torch.nn as nn
import torch.nn.functional as F
from lavis.models.med import BertConfig, BertModel
from lavis.models.vit import VisionTransformer
from lavis.models.gradcam_models.gradcam_loss_functions import UoT_Loss, IoU_Loss, Compared_Alpha_IoU_Loss, Alpha_IoU_Loss
from functools import partial
from transformers import BertTokenizer


#total:
    #GradCam_IoU_UoT,
    #GradCam_Alpha_IoU
    #GradCam_Compared_Alpha_IoU


#IoU+UoT
class GradCam_Alpha_IoU_UoT:
    def __init__(self,
                 max_txt_len=128,
                 albef_text_encoder="/root/autodl-tmp/LAVIS/downloads/albef/bert-base-uncased",
                 albef_model_path="/root/autodl-tmp/LAVIS/downloads/albef/vqa.pth",
                 albef_bert_config_path="/root/autodl-tmp/LAVIS/downloads/albef/config_bert.json",
                 ):
        super().__init__()
        #self.iou_loss = IoU_Loss()
        self.uot_loss = UoT_Loss()
        #self.compared_alpha_iou_loss = Compared_Alpha_IoU_Loss()
        self.alpha_iou_loss = Alpha_IoU_Loss()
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
    def forward(self, iou_data, albef_image, count, rgb_image_permute):
        total_intersection_loss = 0
        total_union_loss = 0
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
        #print('albef_image', albef_image)
        #print('text_gradcam', text_gradcam)
        vl_output = self.albef_model(albef_image, text_gradcam)
        loss_gradcam = vl_output[:, 1].sum()
        self.albef_model.zero_grad()
        loss_gradcam.backward()
        # print('loss gradcam', loss_gradcam)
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


        attmap_list = []
        for i in range(total_count):
            gradcam_image_each, attmap_each = self.getAttMap(rgb_image_permute[i:(i+1), :, :, :], gramcam_average[i:(i+1), :, :])
            attmap_list.append(attmap_each)

        attmap = torch.cat(attmap_list, dim=0)
        #print('attmap list', attmap_list)
        #gradcam_image_total, attmap_total = self.getAttMap(rgb_image_permute, gramcam_average)
        #print('attmap2', attmap_total.size())
        #print(attmap==attmap_total)
        zb_list = []
        c, height, width, n = attmap.size()
        #这里将beta调小，可以使得IOU整体变大，优化会变得更简单。
        beta = 0.8
        #hw_list_image = []
        for k in range(c):
            #hw_list_image.append([height, width])
            #tmp = attmap[k, :, :, 0]
            #print('tmp', tmp.size())
            condition_indices = torch.where(attmap[k, :, :, 1] > beta)
            x_list = list(set(condition_indices[0].tolist()))
            y_list = list(set(condition_indices[1].tolist()))
            x_list = sorted(x_list)
            y_list = sorted(y_list)
            try:
                #print('x_list', x_list)
                #print('y_list', y_list)
                x_continue = self.find_continue(x_list)
                y_continue = self.find_continue(y_list)
                #print('x_continue', x_continue)
                #print('y_continue', y_continue)
                x_min = x_continue[0]
                x_max = x_continue[-1]
                y_min = y_continue[0]
                y_max = y_continue[-1]
                #print(x_min, x_max, y_min, y_max)
            except:
                x_min = 0
                x_max = 0
                y_min = 0
                y_max = 0
            zb_list.append((x_min, x_max, y_min, y_max))


        zb_list_image = []
        start_idx = 0
        for length in count:
            sublist = zb_list[start_idx: start_idx + length]
            zb_list_image.append(sublist)
            start_idx += length
        # l1 = len(zb_list_image)
        # l2 = len(hw_list_image)
        # print(zb_list_image)
        # print(hw_list_image)
        # print(l1==l2)
        for each in zb_list_image:
            #intersection loss and union loss
            #average_intersection = self.calculate_intersection_loss(each)
            #average_union = self.calculate_union_loss(each, height, width)
            #average_union = self.solution(each)
            #average_union = Solution(each).rectangleArea()
            each_iou_loss = self.alpha_iou_loss(each)
            each_union_loss = self.uot_loss(each, height, width)
            total_intersection_loss += each_iou_loss
            total_union_loss += each_union_loss
        # print('alpha iou', total_intersection_loss)
        # print('uot', total_union_loss)
        total_intersection_loss = torch.tensor(total_intersection_loss, device=device, requires_grad=True, dtype=torch.float)
        total_union_loss = torch.tensor(total_union_loss, device=device, requires_grad=True, dtype=torch.float)
        #total_intersection_loss = torch.tensor(total_intersection_loss)
        #total_union_loss = torch.tensor(total_union_loss)
        return total_intersection_loss, total_union_loss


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