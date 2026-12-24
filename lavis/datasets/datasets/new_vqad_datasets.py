"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import torch

from lavis.datasets.datasets.base_dataset import BaseDataset


class New_VQAD_Dataset(BaseDataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def collater(self, samples):
        # image_list, img_ids_list, qa_ids_list, true_gt_list, count_list, prefix_list, target_list, labels_count_list, candidate_labels_list = [], [], [], [], [], [], [], [], []
        image_list, img_ids_list, qa_ids_list, count_list, prefix_list, target_list = [], [], [], [], [], []

        for sample in samples:
            image_list.append(sample["image"])
            img_ids_list.append(sample["img_id"])
            qa_ids_list.append(sample["qa_ids"])
            count_list.append(sample["count"])
            prefix_list.append(sample["text_input"])
            target_list.append(sample["target"])

        return {
            "image": torch.stack(image_list, dim=0),
            "img_ids": img_ids_list,
            "qa_ids": qa_ids_list,
            "count": count_list,
            "text_input": prefix_list,
            "target": target_list,
        }


class New_VQAD_EvalDataset(BaseDataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths):
        super().__init__(vis_processor, text_processor, vis_root, ann_paths)

    def collater(self, samples):
        image_list, count_list, image_id_list, text_input_list, target_list = [], [], [], [], []

        for sample in samples:
            image_list.append(sample["image"])
            count_list.append(sample["count"])
            image_id_list.append(sample['image_id'])
            text_input_list.append(sample["text_input"])
            target_list.append(sample["target"])


        return {
            "image": torch.stack(image_list, dim=0),
            "count": count_list,
            "image_ids": image_id_list,
            "text_input": text_input_list,
            "target": target_list,
        }
