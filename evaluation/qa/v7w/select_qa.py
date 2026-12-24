import json
import os
from tqdm import tqdm
import torch
from scipy.spatial.distance import cosine
from transformers import AutoModel, AutoTokenizer


def select_qa(model, tokenizer, the, qad_path, new_qad_path):
    new_data = []
    imgid2q_gt = {}
    imgid2a_gt = {}
    imgid2q_pred = {}
    imgid2a_pred = {}
    count2imgid = {}
    init_count = 0
    with open(qad_path, 'r') as f1:
        total_data = json.load(f1)
    for each_qads in total_data:
        img_id = each_qads['image id']
        if img_id not in imgid2q_gt:
            count2imgid[init_count] = img_id
            init_count += 1
            imgid2q_gt[img_id] = []
            imgid2a_gt[img_id] = []
            imgid2q_pred[img_id] = []
            imgid2a_pred[img_id] = []
    total_image_count = len(imgid2a_pred)
    print('total image count ', total_image_count)
    for each_qads in total_data:
        img_id = each_qads['image id']
        predict_qads = each_qads['predicted']
        gt_qads = each_qads['ground truth']
        each_count = len(gt_qads)
        for i in range(each_count):
            gt_qad = gt_qads[i]
            predict_qad = predict_qads[i]
            predict_q = predict_qad.split(';')[0][10:].capitalize()
            predict_a = predict_qad.split(';')[1][8:].capitalize()
            gt_q = gt_qad.split(';')[0][11:]
            gt_a = gt_qad.split(';')[1][8:]
            imgid2q_gt[img_id].append(gt_q)
            imgid2a_gt[img_id].append(gt_a)
            imgid2q_pred[img_id].append(predict_q)
            imgid2a_pred[img_id].append(predict_a)
    total_init_data_count = 0
    total_final_data_count = 0
    for i in tqdm(range(total_image_count)):
        img_id = count2imgid[i]
        gts_q = imgid2q_gt[img_id]
        gts_a = imgid2a_gt[img_id]
        preds_q = imgid2q_pred[img_id]
        preds_a = imgid2a_pred[img_id]
        act_count_list = []
        image_path = 'v7w_' + str(img_id) + '.jpg'
        count_p = len(preds_q)
        count_g = len(gts_q)
        #print('count p', count_p)
        total_init_data_count += count_p
        for m in range(count_p):
            pred_q = preds_q[m]
            sim_list = []
            for n in range(count_g):
                gt_q = gts_q[n]
                texts_q = [pred_q, gt_q]
                #print('texts_q', texts_q)
                inputs_q = tokenizer(texts_q, padding=True, truncation=True, return_tensors="pt")
                inputs_q = inputs_q.to(device)
                with torch.no_grad():
                    embeddings_q = model(**inputs_q, output_hidden_states=True, return_dict=True).pooler_output
                embeddings_q = embeddings_q.cpu()
                cosine_sim_q = 1 - cosine(embeddings_q[0], embeddings_q[1])
                sim_list.append(cosine_sim_q)
            #print('length sim', len(sim_list))
            #print('sim_list', sim_list)
            if all(x < the for x in sim_list):
                act_count_list.append(m)
        #print(act_count_list)
        if act_count_list != []:
            result_q_list = []
            for k in act_count_list:
                question = preds_q[k]
                answer = preds_a[k]
                if question not in result_q_list:
                    qa_data = {}
                    qa_data['question'] = question
                    qa_data['answer'] = answer
                    qa_data['image'] = image_path
                    qa_data['dataset'] = 'vg'
                    result_q_list.append(question)
                    new_data.append(qa_data)
                    #print('qa_data', qa_data)
                    total_final_data_count += 1
    print('origin data length ', total_init_data_count)
    print('new data length ', len(new_data))
    with open(new_qad_path, 'w') as f2:
        json.dump(new_data, f2)


if __name__ == '__main__':
    the = 0.6
    tokenizer = AutoTokenizer.from_pretrained("C:/Work/simcse")
    model = AutoModel.from_pretrained("C:/Work/simcse")
    device = torch.device('cuda')
    model = model.to(device)
    qad_path = r"C:\Work\LAVIS\evaluation\qa\v7w\val_vqadg_result.json"
    new_qad_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generated_qa_data.json"
    select_qa(model, tokenizer, the, qad_path, new_qad_path)
