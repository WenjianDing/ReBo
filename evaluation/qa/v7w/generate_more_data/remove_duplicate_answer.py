import json
import pickle
import random
import numpy as np



def remove_duplicate_answer(old_path, new_path):
    new_total_data = []
    id2q = {}
    id2a = {}
    id2path = {}
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    for each_data in old_data:
        img_path = each_data['image']
        img_id = img_path.split('_')[1].split('.')[0]
        if img_id not in id2q:
            id2q[img_id] = []
        if img_id not in id2a:
            id2a[img_id] = []
        if img_id not in id2path:
            id2path[img_id] = []

    for each_data in old_data:
        question = each_data['question']
        answer = each_data['answer']
        img_path = each_data['image']
        img_id = img_path.split('_')[1].split('.')[0]
        if answer not in id2a[img_id]:
            id2path[img_id].append(img_path)
            id2q[img_id].append(question)
            id2a[img_id].append(answer)
    #print('id2q', len(id2q))
    #print('id2a', len(id2a))
    #print('id2path', len(id2path))
    #print('id2q', id2q)
    # print('id2a', id2a)
    # print('id2path', id2path)
    for imgid in id2path:
        qs = id2q[imgid]
        answers = id2a[imgid]
        paths = id2path[imgid]
        qa_count = len(paths)
        for j in range(qa_count):
            qu = qs[j]
            ans = answers[j]
            path = paths[j]
            qa_data = {}
            qa_data['question'] = qu
            qa_data['answer'] = ans
            qa_data['image'] = path
            qa_data['dataset'] = 'vg'
            new_total_data.append(qa_data)
    #print('old count', len(old_data))
    print('new count', len(new_total_data))
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)


if __name__ == '__main__':
    old_root_path = "C:/Work/LAVIS/evaluation/qa/v7w/generate_more_data/fanghui/350/0.15/"
    new_root_path = "C:/Work/LAVIS/evaluation/qa/v7w/generate_more_data/result/350/0.15/"
    name1 = "0.6_generated_qa_data.json"
    name2 = "0.65_generated_qa_data.json"
    name3 = "0.7_generated_qa_data.json"
    name4 = "0.75_generated_qa_data.json"
    name5 = "0.8_generated_qa_data.json"
    name6 = "0.85_generated_qa_data.json"
    name7 = "0.9_generated_qa_data.json"
    name8 = "0.76_generated_qa_data.json"
    name9 = "0.77_generated_qa_data.json"
    name10 = "0.78_generated_qa_data.json"
    name11 = "0.79_generated_qa_data.json"
    name12 = "0.81_generated_qa_data.json"
    name13 = "0.82_generated_qa_data.json"
    name14 = "0.83_generated_qa_data.json"
    name15 = "0.84_generated_qa_data.json"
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
    old_path8 = old_root_path + name8
    new_path8 = new_root_path + name8
    old_path9 = old_root_path + name9
    new_path9 = new_root_path + name9
    old_path10 = old_root_path + name10
    new_path10 = new_root_path + name10
    old_path11 = old_root_path + name11
    new_path11 = new_root_path + name11
    old_path12 = old_root_path + name12
    new_path12 = new_root_path + name12
    old_path13 = old_root_path + name13
    new_path13 = new_root_path + name13
    old_path14 = old_root_path + name14
    new_path14 = new_root_path + name14
    old_path15 = old_root_path + name15
    new_path15 = new_root_path + name15
    remove_duplicate_answer(old_path1, new_path1)
    remove_duplicate_answer(old_path2, new_path2)
    remove_duplicate_answer(old_path3, new_path3)
    remove_duplicate_answer(old_path4, new_path4)
    remove_duplicate_answer(old_path5, new_path5)
    remove_duplicate_answer(old_path6, new_path6)
    remove_duplicate_answer(old_path7, new_path7)
    remove_duplicate_answer(old_path8, new_path8)
    remove_duplicate_answer(old_path9, new_path9)
    remove_duplicate_answer(old_path10, new_path10)
    remove_duplicate_answer(old_path11, new_path11)
    remove_duplicate_answer(old_path12, new_path12)
    remove_duplicate_answer(old_path13, new_path13)
    remove_duplicate_answer(old_path14, new_path14)
    remove_duplicate_answer(old_path15, new_path15)
