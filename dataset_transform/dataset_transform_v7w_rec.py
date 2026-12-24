import json
import random
import numpy as np


def transform(old_path, new_path, threshold):
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    count_old = len(old_data)
    id_to_count = {}
    id_to_types = {}
    id_to_qads = {}

    new_total_data = []
    for i in range(count_old):
        data = old_data[i]
        img_id = str(data["img_id"])
        types = data["type"]
        question = data["question"]
        answer = data["answer"]
        multiple_choices = data["multiple_choices"]
        target = ' question: ' + question + ';answer: ' + answer + ';distractors: ' + str(multiple_choices) + ' '


        if img_id not in id_to_count:
            id_to_count[img_id] = 1
            id_to_types[img_id] = []
            id_to_qads[img_id] = []
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
        else:
            id_to_count[img_id] += 1
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
    total_count = 0
    for img_id in id_to_qads:
        count = id_to_count[img_id]
        types = id_to_types[img_id]
        qads = id_to_qads[img_id]
        l = list(np.arange(count))
        sliced_list = []
        for i in range(0, len(l), threshold):
            slice = l[i:i + threshold]  # 使用切片操作获取子列表
            sliced_list.append(slice)
        for slice in sliced_list:
            new_data = {}
            new_data['img_id'] = int(img_id)
            new_count = len(slice)
            new_types = [types[i] for i in slice]
            new_qads = [qads[i] for i in slice]
            new_data['count'] = new_count
            new_data['qads'] = new_qads
            new_data['types'] = new_types
            new_total_data.append(new_data)
            total_count += new_count
    #print(new_total_data)
    print('total training data number', len(new_total_data))
    print(total_count)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)






if __name__ == '__main__':
    old_path_train = "D:/work/LAVIS/downloads/datasets/v7w/annotations/vqadg_train.json"
    old_path_test = "D:/work/LAVIS/downloads/datasets/v7w/annotations/vqadg_test.json"
    new_path_train = "D:/work/LAVIS/downloads/datasets/v7w/annotations/new_vqadg_train_rec.json"
    new_path_test = "D:/work/LAVIS/downloads/datasets/v7w/annotations/new_vqadg_test_rec.json"
    threshold = 2
    transform(old_path_train, new_path_train, threshold)
    transform(old_path_test, new_path_test, threshold)