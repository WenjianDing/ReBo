import json
import pickle
import random
import numpy as np


def transfer_types(types):
    new_types = ''
    if len(types) > 1:
        for i in range(len(types)-1):
            type = types[i]
            new_types += '"' + type + '", '
        new_types += 'and "' + types[-1] + '" '
    else:
        new_types += types[-1] + ' '
    return new_types



def generate_more_data(old_path, new_path):
    new_total_data = []
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    imgid_list = []
    for each_data in old_data:
        img_id = each_data['img_id']
        if img_id not in imgid_list:
            imgid_list.append(img_id)
    #print('total img count ', len(imgid_list))
    candidate_type_list = ['what', 'where', 'when', 'who', 'why', 'how']
    #random_elements = random.sample(candidate_type_list, 3)
    for each_img_id in imgid_list:
        new_data = {}
        #不放回抽样
        # random_type = random.sample(candidate_type_list, 3)
        #放回抽样
        random_type = random.choices(candidate_type_list, k=3)
        new_types = transfer_types(random_type)
        print(new_types)
        new_data['img_id'] = int(each_img_id)
        new_data['count'] = 3
        new_data['qads'] = ['1', '2', '3']
        new_data['types'] = new_types
        new_total_data.append(new_data)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)




if __name__ == '__main__':
    old_path_val = "C:/work/LAVIS/downloads/datasets/v7w/annotations/vqadg_val.json"
    new_path_val = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\new_vqadg_val_slice.json"
    generate_more_data(old_path_val, new_path_val)