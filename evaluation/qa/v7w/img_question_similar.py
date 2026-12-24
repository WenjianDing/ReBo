import json
import torch
from tqdm import tqdm
from PIL import Image
from lavis.models import load_model_and_preprocess


def cal_sim(model, vis_processors, txt_processors, image_path, caption):
    raw_image = Image.open(image_path).convert("RGB")
    image = vis_processors["eval"](raw_image).unsqueeze(0).to(device)
    text_input = txt_processors["eval"](caption)
    sample = {"image": image, "text_input": [text_input]}

    features_multimodal = model.extract_features(sample)
    #print(features_multimodal.multimodal_embeds.shape)
    # torch.Size([1, 12, 768]), use features_multimodal[:,0,:] for multimodal classification tasks

    features_image = model.extract_features(sample, mode="image")
    features_text = model.extract_features(sample, mode="text")
    #print(features_image.image_embeds.shape)
    # torch.Size([1, 197, 768])
    #print(features_text.text_embeds.shape)
    # torch.Size([1, 12, 768])

    # low-dimensional projected features
    #print(features_image.image_embeds_proj.shape)
    # torch.Size([1, 197, 256])
    #print(features_text.text_embeds_proj.shape)
    # torch.Size([1, 12, 256])
    similarity = features_image.image_embeds_proj[:, 0, :] @ features_text.text_embeds_proj[:, 0, :].t()
    return similarity


def select_img_text(data_path, new_data_path, the):
    new_total_data = []
    with open(data_path, 'r') as f1:
        old_data = json.load(f1)
    data_num = len(old_data)
    count = 0
    for i in tqdm(range(data_num)):
        each = old_data[i]
        image = each['image']
        image_path = "C:/Work/datasets/v7w/images/" + image
        question = each['question']
        #img_id = image.split('_')[1].split('.')[0]
        similarity = cal_sim(model, vis_processors, txt_processors, image_path, question).item()
        if similarity > the:
            count += 1
            new_total_data.append(each)
    print('ratio', count/data_num)
    print('new count', len(new_total_data))
    with open(new_data_path, 'w') as f2:
        json.dump(new_total_data, f2)


if __name__ == '__main__':
    device = "cuda"
    model, vis_processors, txt_processors = load_model_and_preprocess(name="blip_feature_extractor", model_type="base", is_eval=True, device=device)
    the = 0.25
    old_root_path = "C:/Work/LAVIS/evaluation/qa/v7w/generate_more_data/result/300/0.3/"
    new_root_path = "C:/Work/LAVIS/evaluation/qa/v7w/generate_more_data/result_0.25/300/0.3/"
    name1 = "0.6_generated_qa_data.json"
    name2 = "0.65_generated_qa_data.json"
    name3 = "0.7_generated_qa_data.json"
    name4 = "0.75_generated_qa_data.json"
    name5 = "0.8_generated_qa_data.json"
    name6 = "0.85_generated_qa_data.json"
    name7 = "0.9_generated_qa_data.json"
    old_path1 = old_root_path + name1
    new_path1 = new_root_path + name1
    old_path2 = old_root_path + name2
    new_path2 = new_root_path + name2
    old_path3 = old_root_path + name3
    new_path3 = new_root_path + name3
    old_path4 = old_root_path + name4
    new_path4 = new_root_path + name4
    old_path5 = old_root_path + name5
    new_path5 = new_root_path + name5
    old_path6 = old_root_path + name6
    new_path6 = new_root_path + name6
    old_path7 = old_root_path + name7
    new_path7 = new_root_path + name7
    select_img_text(old_path1, new_path1, the)
    select_img_text(old_path2, new_path2, the)
    select_img_text(old_path3, new_path3, the)
    select_img_text(old_path4, new_path4, the)
    select_img_text(old_path5, new_path5, the)
    select_img_text(old_path6, new_path6, the)
    select_img_text(old_path7, new_path7, the)