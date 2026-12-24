"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import os
import cv2
import numpy as np
import torch

from PIL import Image

from lavis.datasets.datasets.new_vqad_datasets import New_VQAD_Dataset, New_VQAD_EvalDataset


class New_V7W_VQAD_Dataset_Rec(New_VQAD_Dataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_id = ann['img_id']
        types = ann['types']
        counts = ann['count']
        qads = ann['qads']
        image_name = 'v7w_' + str(image_id) + '.jpg'
        image_path = os.path.join(self.vis_root, image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)
        rgb_image = cv2.imread(image_path)[:, :, ::-1]
        rgb_image = cv2.resize(rgb_image, (224, 224))
        rgb_image = rgb_image / 255
        rgb_image = np.transpose(rgb_image, (2, 0, 1))
        #[3,224,224]
        rgb_image = torch.tensor(rgb_image)
        target = qads
        prefixs = []
        for type in types:
            prefix = 'give a question starting with ' + type + ' according to the image, and give the answer and three distractors.'
            #这里只对prefix进行了text processor处理，没有对target处理
            prefix = self.text_processor(prefix)
            prefixs.append(prefix)
        #print('prefixs', prefixs)


        return {
            "image": image,
            "rgb_image": rgb_image,
            "count": counts,
            "text_input": prefixs,
            "target": target,
        }


class New_V7W_VQAD_EvalDataset_Rec(New_VQAD_EvalDataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_id = ann['img_id']
        types = ann['types']
        counts = ann['count']
        qads = ann['qads']
        image_name = 'v7w_' + str(image_id) + '.jpg'
        image_path = os.path.join(self.vis_root, image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)
        rgb_image = cv2.imread(image_path)[:, :, ::-1]
        rgb_image = rgb_image / 255
        ground_truth = qads
        prefixs = []
        for type in types:
            prefix = 'give a question starting with ' + type + ' according to the image, and give the answer and three distractors.'
            #这里只对prefix进行了text processor处理，没有对target处理
            prefix = self.text_processor(prefix)
            prefixs.append(prefix)


        return {
            "image": image,
            "rgb_image": rgb_image,
            "count": counts,
            "image_id": image_id,
            "text_input": prefixs,
            "target": ground_truth,
        }
