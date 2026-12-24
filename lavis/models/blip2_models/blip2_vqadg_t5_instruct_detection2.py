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
import pickle

import torch
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from transformers import T5TokenizerFast
from itertools import product
from lavis.common.registry import registry
from lavis.models.blip2_models.blip2 import Blip2Base, disabled_train
from lavis.models.blip2_models.modeling_t5_detection2 import T5Config, T5ForConditionalGeneration_Det
from transformers.modeling_outputs import BaseModelOutput


@registry.register_model("new_iou_blip2_vqadg_t5_instruct_det")
class New_IOU_Blip2_VQADG_T5Instruct_Det(Blip2Base):
    """
    BLIP2 T5 model.
    Supported model types:
        - flant5xl
        - flant5xxl
    Usage:
        >>> from lavis.models import load_model
        >>> model = load_model("blip2_t5_instruct", "flant5xl")
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "flant5xl": "configs/models/blip2/new_iou_blip2_vqadg_instruct_flant5xl_det.yaml",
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
        scores_path='/root/autodl-tmp/LAVIS/tmp/scores2.pkl',
        prompt="",
        max_txt_len=128,
        max_output_txt_len=256,
        apply_lemmatizer=False,
        num_few_shot_examples=0,
        few_shot_prob=0,
        qformer_text_input=True,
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
        self.t5_model = T5ForConditionalGeneration_Det.from_pretrained(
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
        with open(scores_path, 'rb') as f1:
            self.scores_data = pickle.load(f1)
        # 原始列表
        #self.original_list1 = [0, 1]
        #self.original_list2 = [0, 1, 2]

        # # 生成所有可能的组合
        #self.combinations_list1 = list(product(self.original_list1, repeat=len(self.original_list1)))
        #self.comb2 = [list(i) for i in self.combinations_list1]
        #self.combinations_list2 = list(product(self.original_list2, repeat=len(self.original_list2)))
        #self.comb3 = [list(i) for i in self.combinations_list2]
        #self.comb2 = [[0, 0], [0, 1], [1, 1]]
        #self.comb2 = [[0, 1], [1, 1], [0, 0], [1, 0]]
        self.comb2 = [[0, 0], [0, 1], [1, 0], [1, 1]]
        self.comb3 = [[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 0, 1], [0, 1, 1], [0, 2, 1], [0, 0, 2], [0, 1, 2], [0, 2, 2], [1, 0, 0]
             , [1, 1, 0], [1, 2, 0], [1, 0, 1], [1, 1, 1], [1, 2, 1], [1, 0, 2], [1, 1, 2], [1, 2, 2], [2, 0, 0], [2, 1, 0]
             , [2, 2, 0], [2, 0, 1], [2, 1, 1], [2, 2, 1], [2, 0, 2], [2, 1, 2], [2, 2, 2]]
        self.comb = [self.comb2, self.comb3]
        # self.lm_w1 = nn.Parameter(torch.tensor(1.0))
        # self.lm_w2 = nn.Parameter(torch.tensor(1.0))
        # self.lm_w3 = nn.Parameter(torch.tensor(1.0))
        # self.lm_w = [self.lm_w1, self.lm_w2, self.lm_w3]

    def forward(self, samples):
        #print('samples', samples)
        image = samples["image"]
        count = samples['count']
        count_max = max(count)
        prefix = samples["text_input"]
        #print('prefix', prefix)
        n_answers = samples['target']
        img_ids = samples['img_ids']
        qa_ids = samples['qa_ids']
        bsz = samples["image"].size(0)
        #print('img_ids', img_ids)
        #print('qa_ids', qa_ids)
        det_dict = {}
        ans_dict = {}
        total_batch_data = []
        total_index_data = []
        for i in range(bsz):
            det_dict[i] = [0] * count[i]
            ans_dict[i] = [0] * count[i]
        for i in range(count_max):
            batch_data = []
            index_data = []
            for j in range(bsz):
                try:
                    qads = n_answers[j][i]
                    batch_data.append(qads)
                    index_data.append(j)
                except:
                    batch_data.append('0')
            total_batch_data.append(batch_data)
            total_index_data.append(index_data)
        #print('total_batch_data', total_batch_data)
        #print('total_index_data', total_index_data)

        with self.maybe_autocast():
            image_embeds = self.ln_vision(self.visual_encoder(image))
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)


        image_embeds_list = []
        image_atts_list = []
        query_tokens_list = []
        answers_text_list = []
        actual_input_list = []
        new_bsz_list = []




        #print('start calculate each ')
        for i in range(count_max):
            indice = total_index_data[i]
            tmp_image_embeds = image_embeds[indice]
            image_embeds_list.append(tmp_image_embeds)
            #print('tmp_image_embeds', tmp_image_embeds.size())
            tmp_image_atts = image_atts[indice]
            image_atts_list.append(tmp_image_atts)
            #print('tmp_image_atts', tmp_image_atts.size())
            tmp_query_tokens = query_tokens[indice]
            query_tokens_list.append(tmp_query_tokens)
            #print('tmp_query_tokens', tmp_query_tokens.size())
            answers_text = [total_batch_data[i][j] for j in indice]
            answers_text_list.append(answers_text)
            #print('actual answers_text', answers_text)
            new_bsz = len(indice)
            new_bsz_list.append(new_bsz)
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
            #print(i)
            #print('actual input', actual_input)
            actual_input_list.append(actual_input)


        #print('start concat')
        concat_image_embeds = torch.cat(image_embeds_list, dim=0)
        concat_image_atts = torch.cat(image_atts_list, dim=0)
        concat_query_tokens = torch.cat(query_tokens_list, dim=0)
        concat_answers_text = [answer for sublist in answers_text_list for answer in sublist]
        concat_actual_input = [input for sublist in actual_input_list for input in sublist]
        new_bsz_total_count = sum(new_bsz_list)
        # print('concat_image_embeds', concat_image_embeds.size())
        # print('concat_image_atts', concat_image_atts.size())
        # print('concat_query_tokens', concat_query_tokens.size())
        # print('concat_answers_text', concat_answers_text)
        # print('concat_actual_input', concat_actual_input)
        # print('new_bsz_list', new_bsz_list)
        # print('new_bsz_total_count', new_bsz_total_count)

        if self.qformer_text_input:
            text_Qformer = self.tokenizer(
                concat_actual_input,
                padding='longest',
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(image.device)
            #[4,36]
            #print('text_Qformer', text_Qformer.input_ids.size())
            tmp_query_atts = torch.ones(concat_query_tokens.size()[:-1], dtype=torch.long).to(image.device)
            #[4,32]
            #print('tmp_query_atts', tmp_query_atts.size())

            Qformer_atts = torch.cat([tmp_query_atts,text_Qformer.attention_mask],dim=1)
            #[4,68]
            #print('Qformer_atts', Qformer_atts.size())

            query_output = self.Qformer.bert(
                text_Qformer.input_ids,
                attention_mask=Qformer_atts,
                query_embeds=concat_query_tokens,
                encoder_hidden_states=concat_image_embeds,
                encoder_attention_mask=concat_image_atts,
                return_dict=True,
            )
            #[4,68,768]
        else:
            query_output = self.Qformer.bert(
                query_embeds=concat_query_tokens,
                encoder_hidden_states=concat_image_embeds,
                encoder_attention_mask=concat_image_atts,
                return_dict=True,
            )


        #包含了图片信息
        inputs_t5 = self.t5_proj(query_output.last_hidden_state[:,:concat_query_tokens.size(1),:])
        atts_t5 = torch.ones(inputs_t5.size()[:-1], dtype=torch.long).to(image.device)
        #print('inputs_t5', inputs_t5.size())
        #print('atts_t5', atts_t5.size())

        fs_embeds, fs_atts = None, None
        if self.few_shot_prob > 0 and "few_shot_samples" in samples.keys():
            fs_embeds, fs_atts = self.prepare_few_shot_embeds(samples['few_shot_samples'])

        with self.maybe_autocast(dtype=torch.bfloat16):
            input_tokens = self.t5_tokenizer(
                concat_actual_input,
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(image.device)
            #print('input tokens for t5', input_tokens.input_ids)
            #print('input tokens for t5', input_tokens.input_ids.size())
            output_tokens = self.t5_output_tokenizer(
                concat_answers_text,
                padding="longest",
                truncation=True,
                max_length=self.max_output_txt_len,
                return_tensors="pt",
            ).to(image.device)
            #print('output tokens for t5', output_tokens.input_ids.size())

            output_embeddings_tmp = self.t5_model.decoder.embed_tokens(output_tokens.input_ids)
            output_embeddings_mean = torch.mean(output_embeddings_tmp, dim=1)
            output_embeddings = torch.squeeze(output_embeddings_mean, dim=1)
            #print('output_embeddings', output_embeddings.size())
            batch_input_tokens_input_ids = []
            batch_input_tokens_atts = []
            batch_atts_t5 = []
            batch_inputs_t5 = []
            n_list = [1] * new_bsz_total_count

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

            # print('inputs_embeds', inputs_embeds.size())
            # print('encoder_atts', encoder_atts.size())
            # print('output_tokens', output_tokens.attention_mask.size())
            # print('targets', targets.size())





        outputs = self.t5_model(
            inputs_embeds=inputs_embeds,
            attention_mask=encoder_atts,
            decoder_attention_mask=output_tokens.attention_mask,
            return_dict=True,
            labels=targets,
            total_index_data=total_index_data,
            det_dict=det_dict,
            ans_dict=ans_dict,
            output_embeddings=output_embeddings,
            qa_ids=qa_ids,
            comb=self.comb,
            scores_data=self.scores_data,
            new_bsz_list=new_bsz_list,
            train_flag=True,
            #lm_w=self.lm_w,
        )
        total_loss = outputs.loss
        lm_loss = outputs.lm_loss
        det_loss = outputs.det_loss
        #print('language model loss', lm_loss)
        #return {"loss": total_loss}
        return {"loss": total_loss, "lm_loss": lm_loss, "det_loss": det_loss}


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
            #print('inputs_embeds', inputs_embeds.size())
            inputs_embeds_list = [inputs_embeds]
            encoder_atts_list = [encoder_atts]
            #print('1111111122222222222')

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
            #print('output_text', output_text)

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
        max_txt_len = cfg.get("max_txt_len", 100)
        max_output_txt_len = cfg.get("max_output_txt_len", 256)

        apply_lemmatizer = cfg.get("apply_lemmatizer", False)

        num_few_shot_examples = cfg.get("num_few_shot_examples", 0)
        few_shot_prob = cfg.get("few_shot_prob", 0.0)

        qformer_text_input = cfg.get("qformer_text_input", True)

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
