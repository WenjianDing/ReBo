from lavis.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from lavis.common.registry import registry
from lavis.datasets.datasets.v7w_vqad_datasets import V7W_VQAD_Dataset, V7W_VQAD_EvalDataset
from lavis.datasets.datasets.vqav2_vqad_datasets import VQAV2_VQAD_Dataset, VQAV2_VQAD_EvalDataset
from lavis.datasets.datasets.new_v7w_vqad_datasets import New_V7W_VQAD_Dataset, New_V7W_VQAD_EvalDataset

from lavis.datasets.datasets.v7w_vqad_datasets_det import V7W_VQAD_Dataset_Det, V7W_VQAD_EvalDataset_Det
from lavis.datasets.datasets.video_nextqad import VideoQAD_Dataset, VideoQAD_EvalDataset

from lavis.datasets.datasets.new_v7w_vqad_datasets_rec import New_V7W_VQAD_Dataset_Rec, New_V7W_VQAD_EvalDataset_Rec
from lavis.datasets.datasets.new_vqav2_vqad_datasets import New_VQAV2_VQAD_Dataset, New_VQAV2_VQAD_EvalDataset
from lavis.datasets.datasets.new_vqav2_vqad_datasets_rec import New_VQAV2_VQAD_Dataset_Rec, New_VQAV2_VQAD_EvalDataset_Rec


@registry.register_builder("v7w_vqad")
class V7W_VQAD_Builder(BaseDatasetBuilder):
    train_dataset_cls = V7W_VQAD_Dataset
    eval_dataset_cls = V7W_VQAD_EvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/v7w/defaults_vqad.yaml",
        "eval": "configs/datasets/v7w/eval_vqad.yaml",
    }


@registry.register_builder("vqav2_vqad")
class VQAV2_VQAD_Builder(BaseDatasetBuilder):
    train_dataset_cls = VQAV2_VQAD_Dataset
    eval_dataset_cls = VQAV2_VQAD_EvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/vqav2/defaults_vqad.yaml",
        "eval": "configs/datasets/vqav2/eval_vqad.yaml",
    }


@registry.register_builder("new_v7w_vqad")
class New_V7W_VQAD_Builder(BaseDatasetBuilder):
    train_dataset_cls = New_V7W_VQAD_Dataset
    eval_dataset_cls = New_V7W_VQAD_EvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/v7w/new_defaults_vqad.yaml",
        "eval": "configs/datasets/v7w/new_eval_vqad.yaml",
    }


@registry.register_builder("v7w_vqad_det")
class V7W_VQAD_Builder_Det(BaseDatasetBuilder):
    train_dataset_cls = V7W_VQAD_Dataset_Det
    eval_dataset_cls = V7W_VQAD_EvalDataset_Det

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/v7w/defaults_vqad_det.yaml",
        "eval": "configs/datasets/v7w/eval_vqad_det.yaml",
    }


@registry.register_builder("video_nextqa")
class VideoQA_Nextqa_Builder(BaseDatasetBuilder):
    train_dataset_cls = VideoQAD_Dataset
    eval_dataset_cls = VideoQAD_EvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/videoqa/defaults_video_nextqa.yaml",
        "eval": "configs/datasets/videoqa/eval_video_nextqa.yaml",
    }


@registry.register_builder("new_v7w_vqad_rec")
class New_V7W_VQAD_Rec_Builder(BaseDatasetBuilder):
    train_dataset_cls = New_V7W_VQAD_Dataset_Rec
    eval_dataset_cls = New_V7W_VQAD_EvalDataset_Rec

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/v7w/new_defaults_vqad_rec.yaml",
        "eval": "configs/datasets/v7w/new_eval_vqad_rec.yaml",
    }



@registry.register_builder("new_vqav2_vqad")
class New_VQAV2_VQAD_Builder(BaseDatasetBuilder):
    train_dataset_cls = New_VQAV2_VQAD_Dataset
    eval_dataset_cls = New_VQAV2_VQAD_EvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/vqav2/new_defaults_vqad.yaml",
        "eval": "configs/datasets/vqav2/new_eval_vqad.yaml",
    }


@registry.register_builder("new_vqav2_vqad_rec")
class New_VQAV2_VQAD_Rec_Builder(BaseDatasetBuilder):
    train_dataset_cls = New_VQAV2_VQAD_Dataset_Rec
    eval_dataset_cls = New_VQAV2_VQAD_EvalDataset_Rec

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/vqav2/new_defaults_vqad_rec.yaml",
        "eval": "configs/datasets/vqav2/new_eval_vqad_rec.yaml",
    }