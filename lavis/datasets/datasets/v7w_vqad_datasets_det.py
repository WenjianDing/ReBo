"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""
#used for slice model and slice+detection model
import os
import cv2
import numpy as np
import torch
from torchvision import transforms

from PIL import Image

from lavis.datasets.datasets.new_vqad_datasets import New_VQAD_Dataset, New_VQAD_EvalDataset


class V7W_VQAD_Dataset_Det(New_VQAD_Dataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_id = ann['img_id']
        image_name = 'v7w_' + str(image_id) + '.jpg'
        image_path = os.path.join(self.vis_root, image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)
        types = ann['types']
        counts = ann['count']
        qads = ann['qads']
        #qas = ann['qas']
        qa_ids = ann['qa_ids']
        #true_gt = ann['true_gt']
        #labels_count = ann['labels_count']
        #candidate_labels = ann['candidate_labels']
        #prefix = 'give ' + str(counts) + ' different questions starting with ' + str(types) + 'separately, and give the answer and distractors for each different question.'
        prefix = 'give ' + str(counts) + ' different questions starting with ' + str(types) + 'separately according to the image, and give the answer and three distractors for each question.'

        target = qads
        #这里只对prefix进行了text processor处理，没有对target处理
        prefix = self.text_processor(prefix)


        return {
            "image": image,
            "img_id": image_id,
            "qa_ids": qa_ids,
            #"true_gt": true_gt,
            "count": counts,
            "text_input": prefix,
            "target": target,
            #"labels_count": labels_count,
            #"candidate_labels": candidate_labels,
        }


class V7W_VQAD_EvalDataset_Det(New_VQAD_EvalDataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_id = ann['img_id']
        types = ann['types']
        counts = ann['count']
        qads = ann['qads']
        #qas = ann['qas']


        image_name = 'v7w_' + str(image_id) + '.jpg'
        image_path = os.path.join(self.vis_root, image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)


        #prefix = 'give ' + str(counts) + ' different questions starting with ' + str(types) + 'separately, and give the answer and distractors for each different question.'
        prefix = 'give ' + str(counts) + ' different questions starting with ' + str(types) + 'separately according to the image, and give the answer and three distractors for each question.'

        ground_truth = qads
        #这里只对prefix进行了text processor处理，没有对target处理
        prefix = self.text_processor(prefix)


        return {
            "image": image,
            "count": counts,
            "image_id": image_id,
            "text_input": prefix,
            "target": ground_truth,
        }
