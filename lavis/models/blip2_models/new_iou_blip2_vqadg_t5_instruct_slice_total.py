"""
 Copyright (c) 2023, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""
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

from lavis.common.registry import registry
from lavis.models.blip2_models.blip2 import Blip2Base, disabled_train
from lavis.models.blip2_models.modeling_t5 import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

#ALBEF
from PIL import Image
from torchvision import transforms
from lavis.models.med import BertConfig, BertModel
from lavis.models.vit import VisionTransformer
from functools import partial
from transformers import BertTokenizer
import warnings



#use compared loss and iou loss
class VL_Transformer_ITM(nn.Module):
    def __init__(self,
                 text_encoder=None,
                 config_bert=''
                 ):
        super().__init__()

        bert_config = BertConfig.from_json_file(config_bert)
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





@registry.register_model("new_iou_blip2_vqadg_t5_instruct_slice")
class New_IOU_Blip2_VQADG_T5Instruct_Slice(Blip2Base):


    PRETRAINED_MODEL_CONFIG_DICT = {
        "flant5xl": "configs/models/blip2/new_iou_blip2_vqadg_instruct_flant5xl_slice.yaml",
    }

    def __init__(
        self,
        vit_model="eva_clip_g",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        num_query_token=32,
        t5_model="google/flan-t5-xl",
        prompt="",
        max_txt_len=128,
        max_output_txt_len=256,
        apply_lemmatizer=False,
        num_few_shot_examples=0,
        few_shot_prob=0,
        qformer_text_input=True,
        albef_text_encoder="/root/autodl-tmp/LAVIS/downloads/albef/bert-base-uncased",
        albef_model_path="/root/autodl-tmp/LAVIS/downloads/albef/vqa.pth",
        albef_bert_config_path="/root/autodl-tmp/LAVIS/downloads/albef/config_bert.json",
    ):
        """
        apply_lemmatizer: when set to True, postprocess predict_answers() result with lemmas.
        """
        super().__init__()
        self.tokenizer = self.init_tokenizer(truncation_side="left")

        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            vit_model, img_size, drop_path_rate, use_grad_checkpoint, vit_precision
        )
        if freeze_vit:
            for name, param in self.visual_encoder.named_parameters():
                param.requires_grad = False
            self.visual_encoder = self.visual_encoder.eval()
            self.visual_encoder.train = disabled_train
            logging.info("freeze vision encoder")
        else:
            logging.info("vision encoder will be trained")

        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token, self.visual_encoder.num_features
        )

        if not qformer_text_input:
            self.Qformer.bert.embeddings.word_embeddings = None
            self.Qformer.bert.embeddings.position_embeddings = None
            for layer in self.Qformer.bert.encoder.layer:
                layer.output = None
                layer.intermediate = None
        else:
            self.Qformer.resize_token_embeddings(len(self.tokenizer))
        self.Qformer.cls = None

        self.t5_tokenizer = T5TokenizerFast.from_pretrained(t5_model, truncation_side='left')
        self.t5_output_tokenizer = T5TokenizerFast.from_pretrained(t5_model, truncation_side='right')

        t5_config = T5Config.from_pretrained(t5_model)
        t5_config.dense_act_fn = "gelu"
        self.t5_model = T5ForConditionalGeneration.from_pretrained(
            t5_model, config=t5_config
        )

        for name, param in self.t5_model.named_parameters():
            param.requires_grad = False
            param.data = param.data.bfloat16()

        self.t5_proj = nn.Linear(
            self.Qformer.config.hidden_size, self.t5_model.config.hidden_size
        )

        self.max_txt_len = max_txt_len
        self.max_output_txt_len = max_output_txt_len
        self.prompt = prompt

        self._apply_lemmatizer = apply_lemmatizer
        self._lemmatizer = None

        self.num_few_shot_examples = num_few_shot_examples
        self.few_shot_prob = few_shot_prob

        self.qformer_text_input = qformer_text_input



        #albef
        self.albef_text_encoder = albef_text_encoder
        self.albef_bert_config_path = albef_bert_config_path
        self.albef_model_path = albef_model_path
        self.albef_tokenizer = BertTokenizer.from_pretrained(self.albef_text_encoder)
        self.albef_model = VL_Transformer_ITM(text_encoder=self.albef_text_encoder,
                                   config_bert=self.albef_bert_config_path)

        # token_type_embeddings_weight = self.albef_model.text_encoder.embeddings.token_type_embeddings.weight
        # token_type_embeddings_weight.requires_grad = True

        checkpoint = torch.load(self.albef_model_path)
        msg = self.albef_model.load_state_dict(checkpoint, strict=False)
        self.albef_model.eval()
        block_num = 8
        self.albef_model.text_encoder.base_model.base_model.encoder.layer[block_num].crossattention.self.save_attention = True


    def getAttMap(self, img, attMap, blur=True, overlap=True):
        #print('img size', img.shape)
        #[20,224,224,3]
        #print('attMap1 shape', attMap.shape)
        #[20,16,16]
        attMap -= attMap.min()
        if attMap.max() > 0:
            attMap /= attMap.max()
            #[20,16,16]
        #t1 = time.time()
        #attMap = skimage_transform.resize(attMap, (img.shape[:3]), order=3, mode='constant')
        #[bz, 384, 384]
        #print('attMap2', attMap1.shape)
        #t2 = time.time()
        #print('skimage', (t2 - t1)*100)

        #t3 = time.time()
        target_size = img.shape[1:3]
        attMap_tensor = torch.from_numpy(attMap)
        attMap_tensor = torch.unsqueeze(attMap_tensor, dim=0)
        #[1,1,24,24]
        #print('attMap_tensor1', attMap_tensor.size())
        resized_attMap = F.interpolate(attMap_tensor, size=target_size, mode='bilinear', align_corners=False)
        #[1,1,384,384]
        #print('attMap_tensor2', resized_attMap.size())
        resized_attMap = torch.squeeze(resized_attMap, dim=0)
        attMap = resized_attMap.numpy()
        #print('attMap_tensor3', attMap.shape)
        #t4 = time.time()
        #print('tensor', (t4 - t3)*100)



        #t3 = time.time()
        #print('torch', t3 - t2)
        #print('attMap_numpy', attMap.shape)
        #[20,224,224]
        if blur:
            attMap = filters.gaussian_filter(attMap, 0.02 * max(img.shape[:3]))
            attMap -= attMap.min()
            attMap /= attMap.max()
        #print('attMap3', attMap.shape)
        #[20,224,224]
        # 更改为数值越大，颜色越红
        cmap = plt.get_cmap('jet')
        attMapV = cmap(attMap)
        #print('attMapV shape1', attMapV.shape)
        #[20,224,224,4]
        # attMapV = np.delete(attMapV, 3, 2)
        #print('attMapV 1', attMapV)
        attMapV = np.delete(attMapV, 1, 3)
        #print('attMapV shape2', attMapV.shape)
        #print('attMapV 2', attMapV)
        #[20,224,224,3]
        # attMap = torch.tensor(attMap, dtype=torch.float32).to(img.device)
        # attMapV = torch.tensor(attMapV, dtype=torch.float32).to(img.device)
        attMap = torch.tensor(attMap).to(img.device)
        attMapV = torch.tensor(attMapV).to(img.device)
        if overlap:
            attMap = 1 * (1 - attMap ** 0.7).reshape(attMap.shape + (1,)) * img + (attMap ** 0.7).reshape(
                attMap.shape + (1,)) * attMapV
        #print('attMap final', attMap.shape)
        #print('attMapV final', attMapV.shape)
        attMap /= attMap.max()
        return attMap, attMapV

    def find_continue(self, list_input):
        #print('list input', list_input)
        c = count()
        val = max((list(g) for _, g in groupby(list_input, lambda x: x - next(c))), key=len)
        return val


    def calculate_iou(self, rect1, rect2):
        x1_1, x2_1, y1_1, y2_1 = rect1
        x1_2, x2_2, y1_2, y2_2 = rect2

        intersection_area = max(0, min(x2_1, x2_2) - max(x1_1, x1_2)) * max(0, min(y2_1, y2_2) - max(y1_1, y1_2))
        rect1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        rect2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        try:
            iou = intersection_area / float(rect1_area + rect2_area - intersection_area)
        except:
            iou = 1
        return iou


    def calculate_iou_loss(self, zb_list):
        total_iou = 0
        total_count = 0
        for i in range(len(zb_list)):
            for j in range(i + 1, len(zb_list)):
                rect1 = zb_list[i]
                rect2 = zb_list[j]
                total_count += 1
                iou = self.calculate_iou(rect1, rect2)
                total_iou += iou
        if total_iou == 0:
            #任意2个rect都不相交
            avg_iou = 0
        else:
            avg_iou = total_iou / total_count
        return avg_iou


    def calculate_compared_loss(self, zb_each, zb_each_gt):
        total_iou = 0
        total_count = 0
        l = len(zb_each)
        for i in range(l):
            rect1 = zb_each[i]
            rect2 = zb_each_gt[i]
            total_count += 1
            iou = self.calculate_iou(rect1, rect2)
            total_iou += iou
        if total_iou == 0:
            #任意2个rect都不相交
            avg_iou = 0
        else:
            avg_iou = total_iou / total_count
        return avg_iou



    def select_qa_from_predict(self, output_texts):
        num = len(output_texts)
        predict_qas = []
        for i in range(num):
            predict_each = output_texts[i]
            try:
                parts = predict_each.split(';')
                for part in parts:
                    if part.strip().startswith("question:"):
                        question = part.strip().replace("question:", "Q:")
                    elif part.strip().startswith("answer:"):
                        answer = part.strip().replace("answer:", "A:")
                selected = question + ' ' + answer
                predict_qas.append(selected)
            except:
                half = predict_each[:len(predict_each) // 2]
                predict_qas.append(half)
        return predict_qas




    def forward(self, samples):
        image = samples["image"]
        #[batch,3,224,224]
        #print('image shape 111111', image.size())
        albef_image_batch = samples["image_albef"]
        #print('albef_image_batch shape 222222222', albef_image_batch.size())
        rgb_image = samples["rgb_image"]
        #print('rgb_image shape 333333333', rgb_image.size())
        #[batch,3,224,224]
        count = samples['count']
        count_max = max(count)
        n_answers = samples['target']
        n_qas = samples['qas']
        #print('qas', n_qas)
        #print('targets', n_answers)
        bsz = samples["image"].size(0)
        iou_dict = {}
        iou_dict_gt = {}
        for i in range(bsz):
            iou_dict[i] = [0] * count[i]
            iou_dict_gt[i] = [0] * count[i]
        total_batch_data = []
        total_batch_qa = []
        total_index_data = []
        total_lm_loss = 0
        total_iou_loss = 0
        total_compared_loss = 0
        for i in range(count_max):
            batch_data = []
            batch_qa = []
            index_data = []
            for j in range(bsz):
                try:
                    qads = n_answers[j][i]
                    qas = n_qas[j][i]
                    batch_data.append(qads)
                    batch_qa.append(qas)
                    index_data.append(j)
                except:
                    batch_data.append('0')
                    batch_qa.append('0')
            total_batch_data.append(batch_data)
            total_batch_qa.append(batch_qa)
            total_index_data.append(index_data)

        with self.maybe_autocast():
            image_embeds = self.ln_vision(self.visual_encoder(image))
            #[4,267,1408]
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)
        #[4,257]
        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        #[4,32,768]
        for i in range(count_max):
            prefix = samples["text_input"]
            indice = total_index_data[i]
            tmp_image_embeds = image_embeds[indice]
            tmp_image_atts = image_atts[indice]
            tmp_query_tokens = query_tokens[indice]
            #[4,267,1408]
            #[4,257]
            #[4,32,768]
            answers_text = [total_batch_data[i][j] for j in indice]
            qas_text = [total_batch_qa[i][j] for j in indice]
            new_bsz = len(indice)
            actual_prefix = [prefix[k] for k in indice]
            if i == 0:
                actual_input = actual_prefix
            if i == 1:
                actual_qads_0 = [total_batch_data[0][k] for k in indice]
                actual_input = [x + y for x, y in zip(actual_prefix, actual_qads_0)]
            if i == 2:
                actual_qads_0 = [total_batch_data[0][k] for k in indice]
                actual_qads_1 = [total_batch_data[1][k] for k in indice]
                actual_input = [x + y + z for x, y, z in zip(actual_prefix, actual_qads_0, actual_qads_1)]
            if i == 3:
                actual_qads_0 = [total_batch_data[0][k] for k in indice]
                actual_qads_1 = [total_batch_data[1][k] for k in indice]
                actual_qads_2 = [total_batch_data[2][k] for k in indice]
                actual_input = [x + y + z + w for x, y, z, w in zip(actual_prefix, actual_qads_0, actual_qads_1, actual_qads_2)]
            if i == 4:
                actual_qads_0 = [total_batch_data[0][k] for k in indice]
                actual_qads_1 = [total_batch_data[1][k] for k in indice]
                actual_qads_2 = [total_batch_data[2][k] for k in indice]
                actual_qads_3 = [total_batch_data[3][k] for k in indice]
                actual_input = [x + y + z + w + q for x, y, z, w, q in zip(actual_prefix, actual_qads_0, actual_qads_1, actual_qads_2, actual_qads_3)]


            if self.qformer_text_input:
                #print('actual input', actual_input)
                text_Qformer = self.tokenizer(
                    actual_input,
                    padding='longest',
                    truncation=True,
                    max_length=self.max_txt_len,
                    return_tensors="pt",
                ).to(image.device)
                #[4,36]
                #print('text_Qformer', text_Qformer.input_ids.size())
                tmp_query_atts = torch.ones(tmp_query_tokens.size()[:-1], dtype=torch.long).to(image.device)
                #[4,32]
                Qformer_atts = torch.cat([tmp_query_atts,text_Qformer.attention_mask],dim=1)
                #[4,68]
                query_output = self.Qformer.bert(
                    text_Qformer.input_ids,
                    attention_mask=Qformer_atts,
                    query_embeds=tmp_query_tokens,
                    encoder_hidden_states=tmp_image_embeds,
                    encoder_attention_mask=tmp_image_atts,
                    return_dict=True,
                )
                #[4,68,768]
            else:
                query_output = self.Qformer.bert(
                    query_embeds=tmp_query_tokens,
                    encoder_hidden_states=tmp_image_embeds,
                    encoder_attention_mask=tmp_image_atts,
                    return_dict=True,
                )

            inputs_t5 = self.t5_proj(query_output.last_hidden_state[:,:tmp_query_tokens.size(1),:])
            atts_t5 = torch.ones(inputs_t5.size()[:-1], dtype=torch.long).to(image.device)

            fs_embeds, fs_atts = None, None
            if self.few_shot_prob > 0 and "few_shot_samples" in samples.keys():
                fs_embeds, fs_atts = self.prepare_few_shot_embeds(samples['few_shot_samples'])

            with self.maybe_autocast(dtype=torch.bfloat16):
                input_tokens = self.t5_tokenizer(
                    actual_input,
                    padding="longest",
                    truncation=True,
                    max_length=self.max_txt_len,
                    return_tensors="pt",
                ).to(image.device)

                output_tokens = self.t5_output_tokenizer(
                    answers_text,
                    padding="longest",
                    truncation=True,
                    max_length=self.max_output_txt_len,
                    return_tensors="pt",
                ).to(image.device)
                #print('output_tokens', output_tokens.input_ids.size())
                batch_input_tokens_input_ids = []
                batch_input_tokens_atts = []
                batch_atts_t5 = []
                batch_inputs_t5 = []
                n_list = [1] * new_bsz

                for b, n in enumerate(n_list):
                    batch_input_tokens_input_ids += [input_tokens.input_ids[b]] * n
                    batch_input_tokens_atts += [input_tokens.attention_mask[b]] * n
                    batch_atts_t5 += [atts_t5[b]] * n
                    batch_inputs_t5 += [inputs_t5[b]] * n
                batch_input_tokens_input_ids = torch.stack(batch_input_tokens_input_ids, dim=0)
                batch_input_tokens_atts = torch.stack(batch_input_tokens_atts, dim=0)
                batch_atts_t5 = torch.stack(batch_atts_t5, dim=0)
                batch_inputs_t5 = torch.stack(batch_inputs_t5, dim=0)

                encoder_atts = torch.cat([batch_atts_t5, batch_input_tokens_atts], dim=1)

                targets = output_tokens.input_ids.masked_fill(
                    output_tokens.input_ids == self.t5_tokenizer.pad_token_id, -100
                )

                inputs_embeds = self.t5_model.encoder.embed_tokens(batch_input_tokens_input_ids)
                inputs_embeds = torch.cat([batch_inputs_t5, inputs_embeds], dim=1)

                if fs_embeds is not None:
                    inputs_embeds = torch.cat([fs_embeds, inputs_embeds], dim=1)
                    encoder_atts = torch.cat([fs_atts, encoder_atts], dim=1)

                outputs = self.t5_model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=encoder_atts,
                    decoder_attention_mask=output_tokens.attention_mask,
                    return_dict=True,
                    labels=targets,
                )
                #predict qads,select qa, or the first half if can not select qa
                preds_tokens = F.softmax(outputs.logits, dim=-1).argmax(dim=-1)
                output_texts = self.t5_tokenizer.batch_decode(
                    preds_tokens, skip_special_tokens=True
                )
                predict_qas = self.select_qa_from_predict(output_texts)
                #print('predict output', output_texts)
                #print('predict qas', predict_qas)
                lm_loss = outputs.loss
                lm_loss = lm_loss.sum() / new_bsz
            total_lm_loss += lm_loss

            #print('indice', indice)
            #print('new_bsz', range(new_bsz))
            for j, k in zip(indice, range(new_bsz)):
                # iou_dict[j][i] = output_texts[k]
                iou_dict[j][i] = predict_qas[k]
                iou_dict_gt[j][i] = qas_text[k]
            #print('answers_text', answers_text)
            #print('output_texts', output_texts)
            #print('tmp iou_dict', iou_dict)
        #print('iou_dict total', iou_dict)
        #print('rgb_image size', rgb_image.size())
        #[6,3,224,224]
        #print(iou_dict)
        iou_data = []
        iou_data_gt = []
        #将所有的图片复制，达到每张图片对应一个qad
        albef_image_list = []
        rgb_image_list = []
        image_embeds_iou_list = []
        image_atts_iou_list = []
        total_count = sum(count)
        for l in range(bsz):
            albef_image_each = albef_image_batch[l].repeat(count[l], 1, 1, 1)
            rgb_image_each = rgb_image[l].repeat(count[l], 1, 1, 1)
            image_embeds_iou_each = image_embeds[l:(l + 1), :, :].repeat(count[l], 1, 1)
            #[n,257,2408]
            image_atts_iou_each = image_atts[l:(l + 1), :].repeat(count[l], 1)
            # [n,257]
            albef_image_list.append(albef_image_each)
            rgb_image_list.append(rgb_image_each)
            image_embeds_iou_list.append(image_embeds_iou_each)
            image_atts_iou_list.append(image_atts_iou_each)
            iou_data_single = iou_dict[l]
            iou_data_single_gt = iou_dict_gt[l]
            for m in range(len(iou_data_single)):
                iou_data.append(iou_data_single[m])
                iou_data_gt.append(iou_data_single_gt[m])
        rgb_image = torch.cat(rgb_image_list, dim=0)
        albef_image = torch.cat(albef_image_list, dim=0)
        #[3, 3, 384, 384]
        #print('rgb_image', rgb_image.size())
        rgb_image_permute = rgb_image.permute(0, 2, 3, 1)
        #([3, 384, 384, 3])
        #print('rgb_image_permute', rgb_image_permute.size())
        #image_embeds_iou = torch.cat(image_embeds_iou_list, dim=0)
        #image_atts_iou = torch.cat(image_atts_iou_list,  dim=0)



        text_gradcam = self.albef_tokenizer(
            iou_data,
            padding='longest',
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image.device)
        text_gradcam = text_gradcam.to(image.device)
        # print('image', image.size())
        # # [1, 3, 384, 384])
        # print('albef image', albef_image.size())
        # # [n, 3, 384, 384])
        # print('text iou', text_gradcam.input_ids.size())
        # # [n, 17]
        text_gradcam_gt = self.albef_tokenizer(
            iou_data_gt,
            padding='longest',
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image.device)
        text_gradcam_gt = text_gradcam_gt.to(image.device)



        vl_output = self.albef_model(albef_image, text_gradcam)
        loss_gradcam = vl_output[:, 1].sum()
        self.albef_model.zero_grad()
        loss_gradcam.backward(retain_graph=True)
        #loss_gradcam.backward()
        #print('loss grad cam', loss_gradcam)

        with torch.no_grad():
            grads = self.albef_model.text_encoder.base_model.base_model.encoder.layer[
                8].crossattention.self.get_attn_gradients()
            cams = self.albef_model.text_encoder.base_model.base_model.encoder.layer[8].crossattention.self.get_attention_map()
            s1 = cams.size()[2]
            s2 = grads.size()[2]
            mask_cams = torch.ones([total_count, 1, s1, 1, 1], dtype=torch.long).to(image.device)
            mask_grads = torch.ones([total_count, 1, s2, 1, 1], dtype=torch.long).to(image.device)
            # cams = cams[:, :, :, 1:].reshape(total_count, 12, -1, 16, 16)
            cams = cams[:, :, :, 1:].reshape(total_count, 12, -1, 24, 24)
            cams = cams * mask_cams
            # grads = grads[:, :, :, 1:].clamp(0).reshape(total_count, 12, -1, 16, 16) * mask_grads
            grads = grads[:, :, :, 1:].clamp(0).reshape(total_count, 12, -1, 24, 24) * mask_grads
            gradcam = cams * grads
            gradcam = gradcam.mean(1).cpu().detach().numpy()
            gramcam_average = gradcam.mean(1)


        vl_output_gt = self.albef_model(albef_image, text_gradcam_gt)
        loss_gradcam_gt = vl_output_gt[:, 1].sum()
        self.albef_model.zero_grad()
        loss_gradcam_gt.backward(retain_graph=True)
        with torch.no_grad():
            grads_gt = self.albef_model.text_encoder.base_model.base_model.encoder.layer[
                8].crossattention.self.get_attn_gradients()
            cams_gt = self.albef_model.text_encoder.base_model.base_model.encoder.layer[8].crossattention.self.get_attention_map()
            s1_gt = cams_gt.size()[2]
            s2_gt = grads_gt.size()[2]
            mask_cams_gt = torch.ones([total_count, 1, s1_gt, 1, 1], dtype=torch.long).to(image.device)
            mask_grads_gt = torch.ones([total_count, 1, s2_gt, 1, 1], dtype=torch.long).to(image.device)
            cams_gt = cams_gt[:, :, :, 1:].reshape(total_count, 12, -1, 24, 24)
            cams_gt = cams_gt * mask_cams_gt
            grads_gt = grads_gt[:, :, :, 1:].clamp(0).reshape(total_count, 12, -1, 24, 24) * mask_grads_gt
            gradcam_gt = cams_gt * grads_gt
            gradcam_gt = gradcam_gt.mean(1).cpu().detach().numpy()
            gramcam_average_gt = gradcam_gt.mean(1)




        # random_integer = np.random.randint(100000)
        # folder_name = "/root/autodl-tmp/LAVIS/grad_cam/" + str(random_integer)
        # if not os.path.exists(folder_name):
        #     # 如果文件夹不存在，创建它
        #     os.mkdir(folder_name)
        # gt_path = folder_name + '/gt.txt'
        # with open(gt_path, "w") as file:
        #     file.write(str(n_answers))
        # print('rgb_image_permute', rgb_image_permute.size())
        # print('gramcam_average', gramcam_average.shape)

        attmap_list = []
        attmap_list_gt = []
        for i in range(total_count):
            gradcam_image_each, attmap_each = self.getAttMap(rgb_image_permute[i:(i+1), :, :, :], gramcam_average[i:(i+1), :, :])
            attmap_list.append(attmap_each)
            gradcam_image_each_gt, attmap_each_gt = self.getAttMap(rgb_image_permute[i:(i+1), :, :, :], gramcam_average_gt[i:(i+1), :, :])
            attmap_list_gt.append(attmap_each_gt)

        attmap = torch.cat(attmap_list, dim=0)
        attmap_gt = torch.cat(attmap_list_gt, dim=0)
        #print('attmap1', attmap.size())
        #gradcam_image_total, attmap_total = self.getAttMap(rgb_image_permute, gramcam_average)
        #print('attmap2', attmap_total.size())
        #print(attmap==attmap_total)
        zb_list = []
        zb_list_gt = []
        c, h, w, n = attmap.size()
        beta = 0.9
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


        #print('zb_list', zb_list)
        # zb_path = folder_name + '/zb.txt'
        # with open(zb_path, "w") as file:
        #     file.write(str(zb_list))
        zb_list_image = []
        zb_list_image_gt = []
        start_idx = 0
        for length in count:
            sublist = zb_list[start_idx: start_idx + length]
            sublist_gt = zb_list_gt[start_idx: start_idx + length]
            zb_list_image.append(sublist)
            zb_list_image_gt.append(sublist_gt)
            start_idx += length
        for each in zb_list_image:
            #iou loss
            average_iou = self.calculate_iou_loss(each)
            total_iou_loss += average_iou
        for zb_each, zb_each_gt in zip(zb_list_image, zb_list_image_gt):
            #iou compared loss with gt
            compared_loss = self.calculate_compared_loss(zb_each, zb_each_gt)
            total_compared_loss += compared_loss
        total_lm_loss = total_lm_loss / count_max
        total_iou_loss = total_iou_loss / bsz
        total_iou_loss = torch.tensor(total_iou_loss, device=image.device, requires_grad=True)
        #print('total_iou_loss', total_iou_loss)
        total_compared_loss = total_compared_loss / bsz
        total_compared_loss = torch.tensor(total_compared_loss, device=image.device, requires_grad=True)
        #print('total_compared_loss', total_compared_loss)
        total_loss = total_lm_loss + 0.0000001 * loss_gradcam + 0.0000001 * loss_gradcam_gt + total_iou_loss + total_compared_loss





        #total_loss = total_lm_loss + total_iou_loss
        #print('total_lm_loss', total_lm_loss)
        #print('loss gradcam', loss_gradcam)
        # print('total_lm_loss type', type(total_lm_loss))
        #print('total_iou_loss', total_iou_loss)
        # print('total_iou_loss type', type(total_iou_loss))
        #print('total_loss', total_loss)
        # print('total_loss type', type(total_loss))
        return {"loss": total_loss}


    def prepare_few_shot_embeds(self, samples):
        this_n_fs = random.choices(
            list(range(self.num_few_shot_examples + 1)),
            weights=[1 - self.few_shot_prob] + [self.few_shot_prob / self.num_few_shot_examples] * self.num_few_shot_examples
        )[0]

        if this_n_fs == 0:
            return None, None

        images = []
        text_input = []
        for sample in samples:
            for n in range(this_n_fs):
                images.append(sample['image'][n])
                text_input.append(sample['text_input'][n])
        images = torch.stack(images, dim=0)

        image = images

        with self.maybe_autocast():
            image_embeds = self.ln_vision(self.visual_encoder(image))
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        if self.qformer_text_input:
            text_Qformer = self.tokenizer(
                text_input,
                padding='longest',
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(image.device)
            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(image.device)
            Qformer_atts = torch.cat([query_atts,text_Qformer.attention_mask],dim=1)
            query_output = self.Qformer.bert(
                text_Qformer.input_ids,
                attention_mask = Qformer_atts,
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
        else:
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )

        inputs_t5 = self.t5_proj(query_output.last_hidden_state[:,:query_tokens.size(1),:])
        atts_t5 = torch.ones(inputs_t5.size()[:-1], dtype=torch.long).to(image.device)

        with self.maybe_autocast(dtype=torch.bfloat16):
            input_tokens = self.t5_tokenizer(
                text_input,
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(image.device)

            encoder_atts = torch.cat([atts_t5, input_tokens.attention_mask], dim=1)

            inputs_embeds = self.t5_model.encoder.embed_tokens(input_tokens.input_ids)
            inputs_embeds = torch.cat([inputs_t5, inputs_embeds], dim=1)

        if this_n_fs > 1:
            encoder_atts = encoder_atts.reshape(encoder_atts.size(0) // this_n_fs, encoder_atts.size(1) * this_n_fs)
            inputs_embeds = inputs_embeds.reshape(inputs_embeds.size(0) // this_n_fs, inputs_embeds.size(1) * this_n_fs, inputs_embeds.size(2))

        return inputs_embeds, encoder_atts

    @torch.no_grad()
    def generate(
        self,
        samples,
        use_nucleus_sampling=False,
        num_beams=5,
        max_length=256,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.5,
        length_penalty=1.0,
        num_captions=1,
        temperature=1,
    ):

        prompt = samples["prompt"]

        image = samples["image"]


        bs = image.size(0)

        if isinstance(prompt, str):
            prompt = [prompt] * bs
        else:
            assert len(prompt) == bs, "The number of prompts must be equal to the batch size."

        # For TextCaps
        if "ocr_tokens" in samples.keys() and "{}" in prompt[0]:
            prompt = [p.format(', '.join(samples['ocr_tokens'][i][:30])) for i, p in enumerate(prompt)]
        #print('query_tokens1', self.query_tokens.size())
        query_tokens = self.query_tokens.expand(bs, -1, -1)
        #print('query_tokens2', query_tokens.size())
        if self.qformer_text_input:
            # remove ocr tokens in q_former (for eval textvqa)
            # qformer_prompt = prompt
            # qformer_prompt = ['Question: ' + qp.split(' Question: ')[1] for qp in qformer_prompt]
            text_Qformer = self.tokenizer(
                prompt,
                padding='longest',
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(image.device)
            #print('text_Qformer', text_Qformer.input_ids.size())
            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(image.device)
            #print(('quert atts'), query_atts.size())
            Qformer_atts = torch.cat([query_atts,text_Qformer.attention_mask],dim=1)
            #print(('Qformer_atts'), Qformer_atts.size())


        # For video data
        if image.dim() == 5:
            inputs_t5, atts_t5 = [], []
            for j in range(image.size(2)):
                this_frame = image[:,:,j,:,:]
                with self.maybe_autocast():
                    frame_embeds = self.ln_vision(self.visual_encoder(this_frame))
                    frame_atts = torch.ones(frame_embeds.size()[:-1], dtype=torch.long).to(image.device)

                if self.qformer_text_input:
                    frame_query_output = self.Qformer.bert(
                        text_Qformer.input_ids,
                        attention_mask = Qformer_atts,
                        query_embeds=query_tokens,
                        encoder_hidden_states=frame_embeds,
                        encoder_attention_mask=frame_atts,
                        return_dict=True,
                    )
                else:
                    frame_query_output = self.Qformer.bert(
                        query_embeds=query_tokens,
                        encoder_hidden_states=frame_embeds,
                        encoder_attention_mask=frame_atts,
                        return_dict=True,
                    )

                frame_inputs_t5 = self.t5_proj(frame_query_output.last_hidden_state[:,:query_tokens.size(1),:])
                frame_atts_t5 = torch.ones(frame_inputs_t5.size()[:-1], dtype=torch.long).to(image.device)
                inputs_t5.append(frame_inputs_t5)
                atts_t5.append(frame_atts_t5)
            inputs_t5 = torch.cat(inputs_t5, dim=1)
            atts_t5 = torch.cat(atts_t5, dim=1)
        else:
            with self.maybe_autocast():
                image_embeds = self.ln_vision(self.visual_encoder(image))
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)
            if self.qformer_text_input:
                query_output = self.Qformer.bert(
                    text_Qformer.input_ids,
                    attention_mask=Qformer_atts,
                    query_embeds=query_tokens,
                    encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_atts,
                    return_dict=True,
                )
            else:
                query_output = self.Qformer.bert(
                    query_embeds=query_tokens,
                    encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_atts,
                    return_dict=True,
                )
            inputs_t5 = self.t5_proj(query_output.last_hidden_state[:,:query_tokens.size(1),:])
            atts_t5 = torch.ones(inputs_t5.size()[:-1], dtype=torch.long).to(image.device)
        input_tokens = self.t5_tokenizer(
            prompt,
            padding="longest",
            return_tensors="pt"
        ).to(image.device)

        encoder_atts = torch.cat([atts_t5, input_tokens.attention_mask], dim=1)
        with self.maybe_autocast(dtype=torch.bfloat16):
            inputs_embeds = self.t5_model.encoder.embed_tokens(input_tokens.input_ids)
            inputs_embeds = torch.cat([inputs_t5, inputs_embeds], dim=1)
            outputs = self.t5_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=encoder_atts,
                do_sample=use_nucleus_sampling,
                top_p=top_p,
                temperature=temperature,
                num_beams=num_beams,
                max_new_tokens=max_length,
                min_length=min_length,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                num_return_sequences=num_captions,
            )
            output_text = self.t5_tokenizer.batch_decode(
                outputs, skip_special_tokens=True
            )

        return output_text

    def predict_answers(
        self,
        samples,
        num_beams=5,
        inference_method="generate",
        max_len=10,
        min_len=1,
        num_ans_candidates=128,
        answer_list=None,
        prompt="",
        length_penalty=-1,
        **kwargs
    ):

        count_list = samples['count']
        count_max = max(count_list)
        bsz = samples["image"].size(0)
        n_answers = samples['target']
        #print('count', count_list)
        total_index_data = []
        total_batch_data = []
        for i in range(count_max):
            index_data = []
            batch_data = []
            for j in range(bsz):
                try:
                    qads = n_answers[j][i]
                    batch_data.append(qads)
                    index_data.append(j)
                except:
                    batch_data.append('0')
                    continue
            total_index_data.append(index_data)
            total_batch_data.append(batch_data)
        #print('total index data', total_index_data)
        tmp_output_text_1 = ['0'] * bsz
        tmp_output_text_2 = ['0'] * bsz
        tmp_output_text_3 = ['0'] * bsz
        tmp_output_text_4 = ['0'] * bsz
        tmp_output_text_5 = ['0'] * bsz
        for i in range(count_max):
            prefix = samples["text_input"]
            indice = total_index_data[i]
            actual_prefix = [prefix[k] for k in indice]
            if i == 0:
                samples["prompt"] = actual_prefix
                samples["image"] = samples["image"][indice]
                output_text1 = self.generate(
                    samples,
                    num_beams=num_beams,
                    max_length=max_len,
                    min_length=min_len,
                    length_penalty=length_penalty
                )
                if self._apply_lemmatizer or ("apply_lemmatizer" in samples.keys() and samples["apply_lemmatizer"]):
                    output_text1 = self._lemmatize(output_text1)
                for j in range(len(indice)):
                    tmp_output_text_1[indice[j]] = output_text1[j]
                #print('output_text1', output_text1)
            if i == 1:
                output_text1_1 = [tmp_output_text_1[k] for k in indice]
                samples["prompt"] = [x + ' ' + y for x, y in zip(actual_prefix, output_text1_1)]
                samples["image"] = samples["image"][indice]
                output_text2 = self.generate(
                    samples,
                    num_beams=num_beams,
                    max_length=max_len,
                    min_length=min_len,
                    length_penalty=length_penalty
                )

                if self._apply_lemmatizer or ("apply_lemmatizer" in samples.keys() and samples["apply_lemmatizer"]):
                    output_text2 = self._lemmatize(output_text2)
                for j in range(len(indice)):
                    tmp_output_text_2[indice[j]] = output_text2[j]
                #print('output_text2', output_text2)
            if i == 2:
                output_text1_2 = [tmp_output_text_1[k] for k in indice]
                output_text2_2 = [tmp_output_text_2[k] for k in indice]
                samples["prompt"] = [x + ' ' + y + ' ' + z for x, y, z in zip(actual_prefix, output_text1_2, output_text2_2)]
                samples["image"] = samples["image"][indice]
                #print('prompt', samples['prompt'])
                output_text3 = self.generate(
                    samples,
                    num_beams=num_beams,
                    max_length=max_len,
                    min_length=min_len,
                    length_penalty=length_penalty
                )
                if self._apply_lemmatizer or ("apply_lemmatizer" in samples.keys() and samples["apply_lemmatizer"]):
                    output_text3 = self._lemmatize(output_text3)
                for j in range(len(indice)):
                    tmp_output_text_3[indice[j]] = output_text3[j]
                #print('output_text3', output_text3)
                #print('tmp_output_text_3', tmp_output_text_3)
            if i == 3:
                output_text1_3 = [tmp_output_text_1[k] for k in indice]
                output_text2_3 = [tmp_output_text_2[k] for k in indice]
                output_text3_3 = [tmp_output_text_3[k] for k in indice]
                samples["prompt"] = [x + ' ' + y + ' ' + z + ' ' + w for x, y, z, w in zip(actual_prefix, output_text1_3, output_text2_3, output_text3_3)]
                samples["image"] = samples["image"][indice]
                output_text4 = self.generate(
                    samples,
                    num_beams=num_beams,
                    max_length=max_len,
                    min_length=min_len,
                    length_penalty=length_penalty
                )

                if self._apply_lemmatizer or ("apply_lemmatizer" in samples.keys() and samples["apply_lemmatizer"]):
                    output_text4 = self._lemmatize(output_text4)
                for j in range(len(indice)):
                    tmp_output_text_4[indice[j]] = output_text4[j]
                #print('output_text4', output_text4)
                #print('tmp_output_text_4', tmp_output_text_4)
            if i == 4:
                #print(indice)
                output_text1_4 = [tmp_output_text_1[k] for k in indice]
                output_text2_4 = [tmp_output_text_2[k] for k in indice]
                output_text3_4 = [tmp_output_text_3[k] for k in indice]
                output_text4_4 = [tmp_output_text_4[k] for k in indice]
                samples["prompt"] = [x + ' ' + y + ' ' + z + ' ' + w + ' ' + q for x, y, z, w, q in zip(actual_prefix, output_text1_4, output_text2_4, output_text3_4, output_text4_4)]
                #print('prmt', samples["prompt"])
                samples["image"] = samples["image"][indice]
                output_text5 = self.generate(
                    samples,
                    num_beams=num_beams,
                    max_length=max_len,
                    min_length=min_len,
                    length_penalty=length_penalty
                )
                #print('output1_text5', output_text5)
                if self._apply_lemmatizer or ("apply_lemmatizer" in samples.keys() and samples["apply_lemmatizer"]):
                    output_text5 = self._lemmatize(output_text5)
                for j in range(len(indice)):
                    tmp_output_text_5[indice[j]] = output_text5[j]
                #print('output2_text5', output_text5)
                #print('tmp_output_text_5', tmp_output_text_5)




        if count_max == 1:
            total_output_text = [tmp_output_text_1]
        if count_max == 2:
            total_output_text = [tmp_output_text_1, tmp_output_text_2]
        if count_max == 3:
            total_output_text = [tmp_output_text_1, tmp_output_text_2, tmp_output_text_3]
        if count_max == 4:
            total_output_text = [tmp_output_text_1, tmp_output_text_2, tmp_output_text_3, tmp_output_text_4]
        if count_max == 5:
            total_output_text = [tmp_output_text_1, tmp_output_text_2, tmp_output_text_3, tmp_output_text_4, tmp_output_text_5]
        #print('total_output_text', total_output_text)
        output_text = []
        for i in range(bsz):
            each_output = []
            count = count_list[i]
            for j in range(count):
                each_output.append(total_output_text[j][i])
            output_text.append(each_output)
        return output_text

    def predict_class(
        self,
        samples,
        candidates,
        n_segments=1,
    ):
        # If candidates is a list of lists, each sample has its candidates, then we need to iterate one by one
        if type(candidates[0]) == list:
            results = []

            for i in range(samples["image"].size(0)):
                this_sample = {
                    "image": samples["image"][i].unsqueeze(0),
                    "prompt": samples["prompt"],
                }

                if "text_input" in samples.keys():
                    this_sample["text_input"] = [samples["text_input"][i]]

                if 'context' in samples.keys():
                    this_sample['context'] = [samples["context"][i]]

                if 'history' in samples.keys():
                    this_sample['history'] = [samples["history"][i]]

                if 'caption' in samples.keys():
                    this_sample['caption'] = [samples["caption"][i]]

                this_result = self._predict_class(this_sample, candidates[i], n_segments)
                results.append(this_result)

            try:
                results = torch.cat(results, dim=0)
            except:
                results = [res.tolist()[0] for res in results]

            return results

        return self._predict_class(samples, candidates, n_segments)

    def _predict_class(
        self,
        samples,
        candidates,
        n_segments=1,
    ):
        """
        Args:
            samples (dict): A dictionary containing the following keys:
                - image (torch.Tensor): A tensor of shape (batch_size, 3, H, W)
                - prompt: the instruction
            candidates:
                (list): A list of candidate class names;
            n_segments:
                (int): Split the candidates into n_segments and predict one by one. This is useful when the number of candidates is too large.
        Returns:
            output_class: predicted class index
        """

        image = samples["image"]
        prompt = samples["prompt"]

        bs = image.size(0)

        if isinstance(prompt, str):
            prompt = [prompt] * bs
        else:
            assert len(prompt) == bs, "The number of prompts must be equal to the batch size."

        if "text_input" in samples.keys():
            if type(samples["text_input"][0]) == list:
                prompt = [prompt[i].format(*samples["text_input"][i]) for i in range(len(prompt))]
            else:
                prompt = [prompt[i].format(samples["text_input"][i]) for i in range(len(prompt))]

        # scienceqa
        if 'context' in samples.keys() and samples['context'] != '':
            prompt = [f'context: {samples["context"][i]}. {prompt[i]}' for i in range(len(prompt))]

        # visual dialog
        if 'history' in samples.keys() and samples['history'][0] != '':
            prompt = [f'dialog history: {samples["history"][i]}\n{prompt[i]}' for i in range(len(prompt))]

        if 'caption' in samples.keys() and samples['caption'][0] != '':
            prompt = [f'This image has the caption "{samples["caption"][i]}". {prompt[i]}' for i in range(len(prompt))]

        query_tokens = self.query_tokens.expand(bs, -1, -1)
        if self.qformer_text_input:
            text_Qformer = self.tokenizer(
                prompt,
                padding='longest',
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt"
            ).to(image.device)
            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(image.device)
            Qformer_atts = torch.cat([query_atts,text_Qformer.attention_mask], dim=1)

        if image.dim() == 5:
            inputs_t5, atts_t5 = [], []
            for j in range(image.size(2)):
                this_frame = image[:,:,j,:,:]
                with self.maybe_autocast():
                    frame_embeds = self.ln_vision(self.visual_encoder(this_frame))
                    frame_atts = torch.ones(frame_embeds.size()[:-1], dtype=torch.long).to(image.device)

                if self.qformer_text_input:
                    frame_query_output = self.Qformer.bert(
                        text_Qformer.input_ids,
                        attention_mask=Qformer_atts,
                        query_embeds=query_tokens,
                        encoder_hidden_states=frame_embeds,
                        encoder_attention_mask=frame_atts,
                        return_dict=True,
                    )
                else:
                    frame_query_output = self.Qformer.bert(
                        query_embeds=query_tokens,
                        encoder_hidden_states=frame_embeds,
                        encoder_attention_mask=frame_atts,
                        return_dict=True,
                    )

                frame_inputs_t5 = self.t5_proj(frame_query_output.last_hidden_state[:,:query_tokens.size(1),:])
                frame_atts_t5 = torch.ones(frame_inputs_t5.size()[:-1], dtype=torch.long).to(image.device)
                inputs_t5.append(frame_inputs_t5)
                atts_t5.append(frame_atts_t5)
            inputs_t5 = torch.cat(inputs_t5, dim=1)
            atts_t5 = torch.cat(atts_t5, dim=1)
        else:
            with self.maybe_autocast():
                image_embeds = self.ln_vision(self.visual_encoder(image))
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)

            if self.qformer_text_input:
                query_output = self.Qformer.bert(
                    text_Qformer.input_ids,
                    attention_mask=Qformer_atts,
                    query_embeds=query_tokens,
                    encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_atts,
                    return_dict=True,
                )
            else:
                query_output = self.Qformer.bert(
                    query_embeds=query_tokens,
                    encoder_hidden_states=image_embeds,
                    encoder_attention_mask=image_atts,
                    return_dict=True,
                )

            inputs_t5 = self.t5_proj(query_output.last_hidden_state[:,:query_tokens.size(1),:])
            atts_t5 = torch.ones(inputs_t5.size()[:-1], dtype=torch.long).to(image.device)

        input_tokens = self.t5_tokenizer(
            prompt, padding="longest", return_tensors="pt"
        ).to(image.device)
        output_tokens = self.t5_tokenizer(
            candidates, padding="longest", return_tensors="pt"
        ).to(image.device)

        encoder_atts = torch.cat([atts_t5, input_tokens.attention_mask], dim=1)

        n_cands = len(candidates)

        with self.maybe_autocast(dtype=torch.bfloat16):
            inputs_embeds = self.t5_model.encoder.embed_tokens(input_tokens.input_ids)
            inputs_embeds = torch.cat([inputs_t5, inputs_embeds], dim=1)

            encoder_outputs = self.t5_model.encoder(
                inputs_embeds=inputs_embeds,
                attention_mask=encoder_atts,
            )

            all_losses = []
            for n in range(n_segments):
                seg_len = n_cands // n_segments
                if n == (n_segments - 1):
                    seg_len = n_cands - seg_len * (n_segments - 1)

                # this_encoder_outputs = copy.deepcopy(encoder_outputs)
                this_encoder_outputs = BaseModelOutput(
                    last_hidden_state=encoder_outputs[0].clone(),
                )

                this_encoder_outputs['last_hidden_state'] = this_encoder_outputs[0].repeat_interleave(seg_len, dim=0)
                this_encoder_atts = encoder_atts.repeat_interleave(seg_len, dim=0)

                start_i = n * (n_cands // n_segments)
                end_i = start_i + seg_len
                this_output_tokens_ids = output_tokens.input_ids[start_i:end_i].repeat(bs, 1)
                this_output_tokens_atts = output_tokens.attention_mask[start_i:end_i].repeat(bs, 1)

                this_targets = this_output_tokens_ids.masked_fill(this_output_tokens_ids == self.t5_tokenizer.pad_token_id, -100)

                outputs = self.t5_model(
                    encoder_outputs=this_encoder_outputs,
                    attention_mask=this_encoder_atts,
                    decoder_attention_mask=this_output_tokens_atts,
                    return_dict=True,
                    labels=this_targets,
                    reduction="none",
                )
                loss = outputs.loss

                loss = loss.reshape(bs, seg_len)
                # output_class_ranks = torch.argsort(loss, dim=-1)
                all_losses.append(loss)

            all_losses = torch.cat(all_losses, dim=-1)
            output_class_ranks = torch.argsort(all_losses, dim=-1)

            # encoder_outputs['last_hidden_state'] = encoder_outputs[0].repeat_interleave(n_cands, dim=0)
            # encoder_atts = encoder_atts.repeat_interleave(n_cands, dim=0)
            # output_tokens.input_ids = output_tokens.input_ids.repeat(bs, 1)
            # output_tokens.attention_mask = output_tokens.attention_mask.repeat(bs, 1)

            # # compute the LM loss for each candidate (sum logprob across all tokens) and select the highest
            # targets = output_tokens.input_ids.masked_fill(output_tokens.input_ids == self.t5_tokenizer.pad_token_id, -100)

            # outputs = self.t5_model(
            #     encoder_outputs=encoder_outputs,
            #     attention_mask=encoder_atts,
            #     decoder_attention_mask=output_tokens.attention_mask,
            #     return_dict=True,
            #     labels=targets,
            #     reduction="none",
            # )
            # loss = outputs.loss

            # loss = loss.reshape(bs, n_cands)
            # output_class_ranks = torch.argsort(loss, dim=-1) # (bs, num_candidates)

        return output_class_ranks

    def _lemmatize(self, answers):
        def apply(answer):
            doc = self.lemmatizer(answer)

            words = []
            for token in doc:
                if token.pos_ in ["NOUN", "VERB"]:
                    words.append(token.lemma_)
                else:
                    words.append(token.text)
            answer = " ".join(words)

            return answer

        return [apply(answer) for answer in answers]

    @property
    def lemmatizer(self):
        if self._lemmatizer is None:
            try:
                import spacy

                self._lemmatizer = spacy.load("en_core_web_sm")
            except ImportError:
                logging.error(
                    """
                    Please install spacy and en_core_web_sm model to apply lemmatization.
                    python -m spacy download en_core_web_sm
                    OR
                    import spacy.cli
                    spacy.cli.download("en_core_web_sm")
                    """
                )
                exit(1)

        return self._lemmatizer

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        num_query_token = cfg.get("num_query_token")
        t5_model = cfg.get("t5_model")

        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)

        prompt = cfg.get("prompt", "")
        max_txt_len = cfg.get("max_txt_len", 400)
        max_output_txt_len = cfg.get("max_output_txt_len", 256)

        apply_lemmatizer = cfg.get("apply_lemmatizer", False)

        num_few_shot_examples = cfg.get("num_few_shot_examples", 0)
        few_shot_prob = cfg.get("few_shot_prob", 0.0)

        qformer_text_input = cfg.get("qformer_text_input", True)


        # albef_text_encoder="downloads/bert-base-uncased",
        # albef_model_path="downloads/vqa.pth",
        # albef_bert_config_path="configs/config_bert.json",

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            num_query_token=num_query_token,
            t5_model=t5_model,
            prompt=prompt,
            max_txt_len=max_txt_len,
            max_output_txt_len=max_output_txt_len,
            apply_lemmatizer=apply_lemmatizer,
            num_few_shot_examples=num_few_shot_examples,
            few_shot_prob=few_shot_prob,
            qformer_text_input=qformer_text_input,
        )

        # if qformer_text_input:
        #     # Hard-coded to load from BLIP-2 stage-1 pre-trained model (not ideal)
        #     model.load_from_pretrained(
        #         url_or_filename="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained.pth"
        #     )

        model.load_checkpoint_from_config(cfg)

        return model
