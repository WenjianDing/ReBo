"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""
#used for slice model and slice+det model
import os
import cv2
import numpy as np
import torch
from torchvision import transforms

from PIL import Image

from lavis.datasets.datasets.new_vqad_datasets import New_VQAD_Dataset, New_VQAD_EvalDataset


class New_VQAV2_VQAD_Dataset(New_VQAD_Dataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_name = ann['img_name'] + '.jpg'
        qz = image_name.split('_')[1]
        new_image_name = str(qz)+'/'+image_name
        image_path = os.path.join(self.vis_root, new_image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)
        types = ann['types']
        counts = ann['count']
        qads = ann['qads']
        prefix = 'give ' + str(counts) + ' different questions starting with ' + str(types) + ' separately according to the image, and give the answer and three distractors for each question.'
        target = qads

        #这里只对prefix进行了text processor处理，没有对target处理
        prefix = self.text_processor(prefix)


        return {
            "image": image,
            "count": counts,
            "text_input": prefix,
            "target": target,
        }


class New_VQAV2_VQAD_EvalDataset(New_VQAD_EvalDataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_id = ann['img_id']
        types = ann['types']
        counts = ann['count']
        qads = ann['qads']
        #print('image_id', image_id)
        #print('types', types)
        #print('counts', counts)
        #print('qads', qads)

        image_name = ann['img_name'] + '.jpg'
        qz = image_name.split('_')[1]
        new_image_name = str(qz)+'/'+image_name
        image_path = os.path.join(self.vis_root, new_image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)


        prefix = 'give ' + str(counts) + ' different questions starting with ' + str(types) + ' separately according to the image, and give the answer and three distractors for each question.'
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
