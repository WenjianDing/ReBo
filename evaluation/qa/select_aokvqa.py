import json
from tqdm import tqdm
import torch
from scipy.spatial.distance import cosine
from transformers import AutoModel, AutoTokenizer


def select(model, tokenizer, the, data_path, result_path, qad_path, device):
    qa_data_list = []
    imgid2q = {}
    imgid2path = {}
    total_final_data_count = 0
    with open(data_path, 'r') as f1:
        total_data = json.load(f1)
    with open(qad_path, 'r') as f2:
        total_qad_data = json.load(f2)
    for each_data in total_data:
        image_id = each_data['image_id']
        question = each_data['question']
        img_path = each_data['image']
        if image_id not in imgid2q:
            imgid2q[image_id] = []
            imgid2q[image_id].append(question)
            imgid2path[image_id] = img_path
        else:
            imgid2q[image_id].append(question)
    for i in tqdm(range(len(total_qad_data))):
        qad = total_qad_data[i]
        img_id = qad['image id']
        if img_id in imgid2q:
            act_count_list = []
            image_path = imgid2path[img_id]
            gts = imgid2q[img_id]
            predicts = qad['predicted']
            count_p = len(predicts)
            count_g = len(gts)
            for m in range(count_p):
                sim_list = []
                for n in range(count_g):
                    pred = predicts[m]
                    pred_q = pred.split(';')[0][10:]
                    gt_q = gts[n]
                    texts_q = [pred_q, gt_q]
                    #print('texts_q', texts_q)
                    inputs_q = tokenizer(texts_q, padding=True, truncation=True, return_tensors="pt")
                    inputs_q = inputs_q.to(device)
                    with torch.no_grad():
                        embeddings_q = model(**inputs_q, output_hidden_states=True, return_dict=True).pooler_output
                    embeddings_q = embeddings_q.cpu()
                    cosine_sim_q = 1 - cosine(embeddings_q[0], embeddings_q[1])
                    sim_list.append(cosine_sim_q)
                if all(x < the for x in sim_list):
                    act_count_list.append(m)
            #print(act_count_list)
            if act_count_list != []:
                result_q_list = []
                for k in act_count_list:
                    pred = predicts[k]
                    question = pred.split(';')[0][10:]
                    answer = pred.split(';')[1][8:]
                    if question not in result_q_list:
                        qa_data = {}
                        qa_data['question'] = question
                        qa_data['answer'] = answer
                        qa_data['image'] = image_path
                        qa_data['dataset'] = 'vg'
                        result_q_list.append(question)
                        qa_data_list.append(qa_data)
                        #print('qa_data', qa_data)
                        total_final_data_count += 1




    print('total origin length ', len(total_qad_data))
    print('now ', total_final_data_count)
    with open(result_path, 'w') as f3:
        json.dump(qa_data_list, f3)

if __name__ == '__main__':
    the = 0.3
    tokenizer = AutoTokenizer.from_pretrained("C:/Work/simcse")
    model = AutoModel.from_pretrained("C:/Work/simcse")
    device = torch.device('cuda')
    model = model.to(device)
    path1 = r"C:\Work\LAVIS\aokvqa\aokvqa_v1p0_train.json"
    qad_path = r"C:\Work\LAVIS\evaluation\qa\val_vqadg_result.json"
    path4 = r"C:\Work\LAVIS\evaluation\qa\generated_qa_data.json"
    select(model, tokenizer, the, path1, path4, qad_path, device)
