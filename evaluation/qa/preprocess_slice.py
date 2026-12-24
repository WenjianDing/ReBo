import json
import os
from tqdm import tqdm
import torch
from scipy.spatial.distance import cosine
from transformers import AutoModel, AutoTokenizer


def generate_train_val_index(vqav2_img_path, split_dict_path):
    split_dict = {}
    for filename in os.listdir(vqav2_img_path):
        split = filename.split('_')[1].split('_')[0]
        if split == 'train2014':
            img_id = filename[21:27]
        else:
            img_id = filename[19:25]
        split_dict[img_id] = split
    with open(split_dict_path, 'w') as f2:
        json.dump(split_dict, f2)



def select_qa(model, tokenizer, qad_path, qa_path, split_dict_path, the, device):
    qa_data_list = []
    total_origin_data_count = 0
    total_final_data_count = 0
    with open(qad_path, 'r') as f1:
        old_data = json.load(f1)
    with open(split_dict_path, 'r') as f2:
        split_dict = json.load(f2)
    total_count = len(old_data)
    print('total data', total_count)
    for i in tqdm(range(total_count)):
        each = old_data[i]
        img_id = each['image id']
        zero_count = 6 - len(str(img_id))
        search_id = '0' * zero_count + str(img_id)
        split = split_dict[search_id]
        image_path = split + '/COCO_' + split + '_000000' + search_id + '.jpg'
        predicts = each['predicted']
        gts = each['ground truth']
        count = len(gts)
        total_origin_data_count += count
        predict_q_list = []
        predict_a_list = []
        gt_q_list = []
        gt_a_list = []
        for j in range(count):
            try:
                predict = predicts[j]
                gt = gts[j]
                predict_q = predict.split(';')[0][10:]
                predict_a = predict.split(';')[1][8:]
                gt_q = gt.split(';')[0][10:]
                gt_a = gt.split(';')[1][8:]
                predict_q_list.append(predict_q)
                predict_a_list.append(predict_a)
                gt_q_list.append(gt_q)
                gt_a_list.append(gt_a)
            except:
                continue
        act_count = len(gt_q_list)
        act_count_list = []
        if act_count > 0:
            for m in range(act_count):
                sim_list = []
                for n in range(act_count):
                    pred_q = predict_q_list[m]
                    gt_q = gt_q_list[n]
                    texts_q = [pred_q, gt_q]
                    inputs_q = tokenizer(texts_q, padding=True, truncation=True, return_tensors="pt")
                    inputs_q = inputs_q.to(device)
                    with torch.no_grad():
                        embeddings_q = model(**inputs_q, output_hidden_states=True, return_dict=True).pooler_output
                    embeddings_q = embeddings_q.cpu()
                    cosine_sim_q = 1 - cosine(embeddings_q[0], embeddings_q[1])
                    sim_list.append(cosine_sim_q)
                    #print('cosine_sim_q', cosine_sim_q)
                if all(x < the for x in sim_list):
                    #if cosine_sim_q < 0.4:
                    #print('act_count', act_count)
                    #print('sim_list', sim_list)
                    act_count_list.append(m)
                #print('111')
        #print('act_count', act_count)
        #print('sim_list', sim_list)
        #print('act_count_list', act_count_list)
        if act_count_list != []:
            result_q_list = []
            for k in act_count_list:
                question = predict_q_list[k]
                answer = predict_a_list[k]
                if question not in result_q_list:
                    qa_data = {}
                    qa_data['question'] = question
                    qa_data['answer'] = answer
                    qa_data['image'] = image_path
                    qa_data['dataset'] = 'vg'
                    result_q_list.append(question)
                    qa_data_list.append(qa_data)
                    total_final_data_count += 1
            #print('qa_data_list', qa_data_list)
                    #print(qa_data)
            #print('result_q_list', result_q_list)
            #print('***********')
    print('total_origin_data_count', total_origin_data_count)
    print('total_final_data_count', total_final_data_count)
    with open(qa_path, 'w') as f2:
        json.dump(qa_data_list, f2)


if __name__ == '__main__':
    the = 0.5
    tokenizer = AutoTokenizer.from_pretrained("C:/Work/simcse")
    model = AutoModel.from_pretrained("C:/Work/simcse")
    device = torch.device('cuda')
    model = model.to(device)
    qad_path = r"C:\Work\LAVIS\evaluation\qa\val_vqadg_result.json"
    qa_path = r"C:\Work\LAVIS\evaluation\qa\generated_qa_data.json"
    #vqav2_img_path = r"C:\Work\datasets\vqav2\images\vqav2"
    split_dict_path = r"C:\Work\LAVIS\evaluation\qa\split_dict.json"


    # tokenizer = AutoTokenizer.from_pretrained("/root/autodl-tmp/simcse")
    # model = AutoModel.from_pretrained("/root/autodl-tmp/simcse")
    # qad_path = "/root/autodl-tmp/val_vqadg_result.json"
    # qa_path = "/root/autodl-tmp/generated_qa_data.json"
    # split_dict_path = "/root/autodl-tmp/split_dict.json"
    #generate_train_val_index(vqav2_img_path, split_dict_path)
    select_qa(model, tokenizer, qad_path, qa_path, split_dict_path, the, device)