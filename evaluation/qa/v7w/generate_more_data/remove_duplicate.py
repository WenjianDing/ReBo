import json
import pickle
import random
import numpy as np



def remove_duplicate(root_path, new_path):
    new_total_data = []
    id2pred = {}
    # for i in range(1, 109):
    # for i in range(1, 451):
    # for i in range(1, 501):
    # for i in range(1, 551):
    for i in range(1, 603):
        data_path = root_path + str(i) + '/val_vqadg_result.json'
        with open(data_path, 'r') as f1:
            old_data = json.load(f1)
        for each in old_data:
            img_id = each['image id']
            if img_id not in id2pred:
                id2pred[img_id] = []
        for each in old_data:
            img_id = each['image id']
            predicted = each['predicted']
            for each_pred in predicted:
                if each_pred not in id2pred[img_id]:
                    id2pred[img_id].append(each_pred)


    total_count = 0
    for imgid in id2pred:
        new_data = {}
        new_data['img_id'] = int(imgid)
        predicted_result = id2pred[imgid]
        new_data['predicted'] = predicted_result
        count = len(new_data['predicted'])
        #for each_p in predicted_result:
            #print(each_p)
        #print('***************')
        total_count += count
        #new_data['types'] = new_types
        new_total_data.append(new_data)
    #print(new_total_data)
    print('total_count', total_count)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)




if __name__ == '__main__':
    root_path = "C:/Work/LAVIS/evaluation/qa/v7w/generate_more_data/new_data/"
    new_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\new_data\val_vqadg_result.json"
    remove_duplicate(root_path, new_path)