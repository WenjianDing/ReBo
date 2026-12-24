"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""
#user for concat model
import os

from PIL import Image

from lavis.datasets.datasets.vqad_datasets import VQAD_Dataset, VQAD_EvalDataset


class VQAV2_VQAD_Dataset(VQAD_Dataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_name = ann['img_name'] + '.jpg'
        qz = image_name.split('_')[1]
        new_image_name = str(qz)+'/'+image_name
        #print('self.vis_root', self.vis_root)
        #print('new_image_name', new_image_name)
        image_path = os.path.join(self.vis_root, new_image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)

        prefix = 'give a question starting with ' + ann['type'] + ' according to the image, and give the answer and three distractors.'
        question = ann['question'].lower()
        answer = ann['answer'].lower()
        multiple_choices = str(ann['multiple_choices'])
        target = 'question: ' + question + ';answer: ' + answer + ';distractors: ' + multiple_choices
        #这里只对prefix进行了text processor处理，没有对target处理
        prefix = self.text_processor(prefix)

        # types = ann['types']
        # counts = ann['count']
        # qads = ann['qads']
        # prefix = 'give ' + str(counts) + ' different questions starting with ' + str(types) + ' separately according to the image, and give the answer and three distractors for each question.'
        # target = qads
        # #这里只对prefix进行了text processor处理，没有对target处理
        # prefix = self.text_processor(prefix)


        return {
            "image": image,
            "text_input": prefix,
            "target": target,
        }


class VQAV2_VQAD_EvalDataset(VQAD_EvalDataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def __getitem__(self, index):
        ann = self.annotation[index]

        image_id = ann['img_id']
        #types = ann['types']
        #counts = ann['count']
        #qads = ann['qads']
        image_name = ann['img_name'] + '.jpg'
        qz = image_name.split('_')[1]
        new_image_name = str(qz)+'/'+image_name
        image_path = os.path.join(self.vis_root, new_image_name)
        #image_path = os.path.join(self.vis_root, image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.vis_processor(image)

        prefix = 'give a question starting with ' + ann['type'] + ' according to the image, and give the answer and three distractors.'
        #question = ann['question']
        #answer = ann['answer']
        question = ann['question'].lower()
        answer = ann['answer'].lower()
        multiple_choices = str(ann['multiple_choices'])
        ground_truth = 'question: ' + question + ';answer: ' + answer + ';distractors: ' + multiple_choices
        # #这里只对prefix进行了text processor处理，没有对target处理
        # prefix = self.text_processor(prefix)
        # prefix = 'give ' + str(counts) + ' different questions starting with ' + str(types) + ' separately according to the image, and give the answer and three distractors for each question.'
        # ground_truth = qads
        # #这里只对prefix进行了text processor处理，没有对target处理
        # prefix = self.text_processor(prefix)


        return {
            "image": image,
            "image_id": image_id,
            "text_input": prefix,
            "target": ground_truth,
        }
