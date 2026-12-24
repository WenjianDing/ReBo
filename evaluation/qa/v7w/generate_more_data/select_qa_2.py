import json
import os
from tqdm import tqdm
import torch
from scipy.spatial.distance import cosine
from transformers import AutoModel, AutoTokenizer


def select_qa(model, tokenizer, qad_path, gt_path, new_qad_path):
    new_data = []
    imgid2q_gt = {}
    with open(qad_path, 'r') as f1:
        total_data = json.load(f1)
    with open(gt_path, 'r') as f2:
        gt_data = json.load(f2)
    for each_gt in gt_data:
        img_id = each_gt['img_id']
        if img_id not in imgid2q_gt:
            imgid2q_gt[img_id] = []
    for each_gt in gt_data:
        img_id = each_gt['img_id']
        gt_question = each_gt['question']
        imgid2q_gt[img_id].append(gt_question)


    for each_qad in total_data:
        img_id = int(each_qad['image'].split('_')[1].split('.')[0])
        question = each_qad['question']
        gts_q = imgid2q_gt[img_id]
        sim_list = []
        for gt_q in gts_q:
            texts_q = [question, gt_q]
            inputs_q = tokenizer(texts_q, padding=True, truncation=True, return_tensors="pt")
            inputs_q = inputs_q.to(device)
            with torch.no_grad():
                embeddings_q = model(**inputs_q, output_hidden_states=True, return_dict=True).pooler_output
            embeddings_q = embeddings_q.cpu()
            cosine_sim_q = 1 - cosine(embeddings_q[0], embeddings_q[1])
            sim_list.append(cosine_sim_q)
        if all(x < 0.16 for x in sim_list):
            new_data.append(each_qad)
    total_init_data_count = len(total_data)
    print('old data length', total_init_data_count)
    print('new data length ', len(new_data))
    with open(new_qad_path, 'w') as f2:
        json.dump(new_data, f2)



if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained("C:/Work/simcse")
    model = AutoModel.from_pretrained("C:/Work/simcse")
    device = torch.device('cuda')
    model = model.to(device)
    qad_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\fanghui\300\0.2\generated_qa_data.json"
    gt_path = r"C:\Work\LAVIS\evaluation\qa\v7w\vqadg_val.json"
    new_qad_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\fanghui\300\0.2\generated_qa_data_0.16.json"
    select_qa(model, tokenizer, qad_path, gt_path, new_qad_path)
