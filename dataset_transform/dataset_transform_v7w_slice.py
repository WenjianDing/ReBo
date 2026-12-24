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


def generate_true_gt_from_qa_id(img_id, qa_ids, boxes, results):
    true_gt = []
    total_labels = results[int(img_id)]['labels']
    list_labels = list(total_labels)
    for qa_id in qa_ids:
        category_id = boxes[qa_id]['category']
        category_index = list_labels.index(category_id)
        true_gt.append(category_index)
    #sorted_true_gt = sorted(true_gt)
    return true_gt


def transform_train(old_path, new_path, threshold, boxes_path, results_path):
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    with open(boxes_path, 'rb') as f2:
        boxes = pickle.load(f2)
    with open(results_path, 'rb') as f3:
        results = pickle.load(f3)


    count_old = len(old_data)
    id_to_count = {}
    id_to_types = {}
    id_to_qads = {}
    id_to_qas = {}
    id_to_qaid = {}

    new_total_data = []
    for i in range(count_old):
        data = old_data[i]
        img_id = str(data["img_id"])
        types = data["type"]
        question = data["question"]
        answer = data["answer"]
        multiple_choices = data["multiple_choices"]
        qa_id = data["qa_id"]
        target = ' question: ' + question + ';answer: ' + answer + ';distractors: ' + str(multiple_choices) + ' '
        qa = ' Q: ' + question + ' A: ' + answer + ' '

        if img_id not in id_to_count:
            id_to_count[img_id] = 1
            id_to_types[img_id] = []
            id_to_qads[img_id] = []
            id_to_qas[img_id] = []
            id_to_qaid[img_id] = []
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qas[img_id].append(qa)
            id_to_qaid[img_id].append(qa_id)
        else:
            id_to_count[img_id] += 1
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qas[img_id].append(qa)
            id_to_qaid[img_id].append(qa_id)
    total_count = 0
    for img_id in id_to_qads:
        count = id_to_count[img_id]
        types = id_to_types[img_id]
        qads = id_to_qads[img_id]
        qas = id_to_qas[img_id]
        qa_ids = id_to_qaid[img_id]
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
            new_types = transfer_types(new_types)
            new_qads = [qads[i] for i in slice]
            new_qas = [qas[i] for i in slice]
            new_qaids = [qa_ids[i] for i in slice]
            new_data['count'] = new_count
            new_data['qads'] = new_qads
            new_data['qas'] = new_qas
            new_data['types'] = new_types
            new_data['qa_ids'] = new_qaids
            true_gt = generate_true_gt_from_qa_id(img_id, new_qaids, boxes, results)
            new_data['true_gt'] = true_gt
            total_labels = results[int(img_id)]['labels']
            count_labels = len(total_labels)
            candidate_labels = [int(i) for i in total_labels]
            new_data['candidate_labels'] = candidate_labels
            new_data['labels_count'] = count_labels
            new_total_data.append(new_data)
            total_count += new_count
    #print(new_total_data)
    print('total training data number', len(new_total_data))
    print(total_count)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)


def transform_test(old_path, new_path, threshold):
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    count_old = len(old_data)
    id_to_count = {}
    id_to_types = {}
    id_to_qads = {}
    id_to_qas = {}
    id_to_qaid = {}

    new_total_data = []
    for i in range(count_old):
        data = old_data[i]
        img_id = str(data["img_id"])
        types = data["type"]
        question = data["question"]
        answer = data["answer"]
        multiple_choices = data["multiple_choices"]
        qa_id = data["qa_id"]
        target = ' question: ' + question + ';answer: ' + answer + ';distractors: ' + str(multiple_choices) + ' '
        qa = ' Q: ' + question + ' A: ' + answer + ' '

        if img_id not in id_to_count:
            id_to_count[img_id] = 1
            id_to_types[img_id] = []
            id_to_qads[img_id] = []
            id_to_qas[img_id] = []
            id_to_qaid[img_id] = []
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qas[img_id].append(qa)
            id_to_qaid[img_id].append(qa_id)
        else:
            id_to_count[img_id] += 1
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qas[img_id].append(qa)
            id_to_qaid[img_id].append(qa_id)
    total_count = 0
    for img_id in id_to_qads:
        count = id_to_count[img_id]
        types = id_to_types[img_id]
        qads = id_to_qads[img_id]
        qas = id_to_qas[img_id]
        qa_ids = id_to_qaid[img_id]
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
            new_types = transfer_types(new_types)
            new_qads = [qads[i] for i in slice]
            new_qas = [qas[i] for i in slice]
            new_qaids = [qa_ids[i] for i in slice]
            new_data['count'] = new_count
            new_data['qads'] = new_qads
            new_data['qas'] = new_qas
            new_data['types'] = new_types
            new_data['qa_ids'] = new_qaids
            #true_gt = generate_true_gt_from_qa_id(img_id, new_qaids, boxes, results)
            #new_data['true_gt'] = true_gt
            #total_labels = results[int(img_id)]['labels']
            #count_labels = len(total_labels)
            #new_data['labels_count'] = count_labels
            new_total_data.append(new_data)
            total_count += new_count
    #print(new_total_data)
    print('total test data number', len(new_total_data))
    print(total_count)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)




if __name__ == '__main__':
    old_path_train = "C:/work/LAVIS/downloads/datasets/v7w/annotations/vqadg_train.json"
    old_path_val = "C:/work/LAVIS/downloads/datasets/v7w/annotations/vqadg_val.json"
    old_path_test = "C:/work/LAVIS/downloads/datasets/v7w/annotations/vqadg_test.json"
    boxes_path = r"C:\work\LAVIS\detection_boxes\qad_to_boxes_v7w.pkl"
    results_path = r"C:\work\LAVIS\detection_boxes\results_top9.pkl"
    new_path_train = "C:/work/LAVIS/downloads/datasets/v7w/annotations/new_vqadg_train_slice.json"
    new_path_val = "C:/work/LAVIS/downloads/datasets/v7w/annotations/new_vqadg_val_slice.json"
    new_path_test = "C:/work/LAVIS/downloads/datasets/v7w/annotations/new_vqadg_test_slice.json"
    threshold = 3
    #transform_train(old_path_train, new_path_train, threshold, boxes_path, results_path)
    transform_test(old_path_test, new_path_test, threshold)
    transform_test(old_path_val, new_path_val, threshold)