"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""
#used for slice model and slice+iou model
import os
import cv2
import numpy as np
import torch
from torchvision import transforms

from PIL import Image

from lavis.datasets.datasets.new_vqad_datasets import New_VQAD_Dataset, New_VQAD_EvalDataset


class New_V7W_VQAD_Dataset(New_VQAD_Dataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_id = ann['img_id']
        types = ann['types']
        counts = ann['count']
        qads = ann['qads']
        qas = ann['qas']
        #qas = '123'

        normalize = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        transform = transforms.Compose([
            transforms.Resize((384, 384), interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            normalize,
        ])

        image_name = 'v7w_' + str(image_id) + '.jpg'
        image_path = os.path.join(self.vis_root, image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)
        #rgb_image在self.getAttMap中被用到

        image_pil = Image.open(image_path).convert('RGB')
        image_albef = transform(image_pil)


        rgb_image = cv2.imread(image_path)[:, :, ::-1]
        rgb_image = cv2.resize(rgb_image, (384, 384))
        #rgb_image = cv2.resize(rgb_image, (224, 224))
        #rgb_image = rgb_image / 255
        rgb_image = np.transpose(rgb_image, (2, 0, 1))
        #[3,224,224]
        rgb_image = torch.tensor(rgb_image)
        prefix = 'give ' + str(counts) + ' questions starting with ' + str(types) + 'separately according to the image, and give the answer and three distractors for each question.'
        target = qads
        #这里只对prefix进行了text processor处理，没有对target处理
        prefix = self.text_processor(prefix)


        return {
            "image": image,
            "image_albef": image_albef,
            "rgb_image": rgb_image,
            "count": counts,
            "text_input": prefix,
            "target": target,
            "qas": qas,
        }


class New_V7W_VQAD_EvalDataset(New_VQAD_EvalDataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_id = ann['img_id']
        types = ann['types']
        counts = ann['count']
        qads = ann['qads']
        qas = ann['qas']
        #qas = '111'

        image_name = 'v7w_' + str(image_id) + '.jpg'
        image_path = os.path.join(self.vis_root, image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)

        # rgb_image = cv2.imread(image_path)[:, :, ::-1]
        # rgb_image = rgb_image / 255

        prefix = 'give ' + str(counts) + ' questions starting with ' + str(types) + 'separately according to the image, and give the answer and three distractors for each question.'
        ground_truth = qads
        #这里只对prefix进行了text processor处理，没有对target处理
        prefix = self.text_processor(prefix)


        return {
            "image": image,
            #"rgb_image": rgb_image,
            "count": counts,
            "image_id": image_id,
            "text_input": prefix,
            "target": ground_truth,
            "qas": qas,
        }
