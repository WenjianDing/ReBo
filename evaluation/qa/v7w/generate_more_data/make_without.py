import json
import os
from tqdm import tqdm
import torch



def select_qa(qad_path, new_qad_path):
    new_data = []
    total_init_data_count = 0
    total_final_data_count = 0
    with open(qad_path, 'r') as f1:
        total_data = json.load(f1)
    for each_predicts in total_data:
        img_id = each_predicts['img_id']
        predicts = each_predicts['predicted']
        predicts_count = len(predicts)
        total_init_data_count += predicts_count
        image_path = 'v7w_' + str(img_id) + '.jpg'
        for i in range(predicts_count):
            try:
                each_predict = predicts[i]
                predict_q = each_predict.split(';')[0][10:].capitalize()
                predict_a = each_predict.split(';')[1][8:].capitalize()
                qa_data = {}
                qa_data['question'] = predict_q
                qa_data['answer'] = predict_a
                qa_data['image'] = image_path
                qa_data['dataset'] = 'vg'
                new_data.append(qa_data)
                #print('qa_data', qa_data)
                total_final_data_count += 1
            except:
                continue
    print('origin data length ', total_init_data_count)
    print('new data length ', len(new_data))
    with open(new_qad_path, 'w') as f2:
        json.dump(new_data, f2)


if __name__ == '__main__':

    qad_path = "/root/autodl-tmp/val_vqadg_result.json"
    new_qad_path = "/root/autodl-tmp/generated_qa_data.json"
    select_qa(qad_path, new_qad_path)
