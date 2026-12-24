import json
import pickle

def get_gt_from_qaid(train_data_path, boxes_path, results_path):
    with open(train_data_path, 'r') as f1:
        train_data = json.load(f1)
    with open(boxes_path, 'rb') as f2:
        boxes = pickle.load(f2)
    with open(results_path, 'rb') as f3:
        results = pickle.load(f3)
    for each_data in train_data:
        true_gt = []
        img_id = each_data['img_id']
        qa_ids = each_data['qa_ids']
        total_labels = results[img_id]['labels']
        count_labels = len(total_labels)
        list_labels = list(total_labels)
        for qa_id in qa_ids:
            category_id = boxes[qa_id]['category']
            category_index = list_labels.index(category_id)
            true_gt.append(category_index)
        sorted_true_gt = sorted(true_gt)





if __name__ == '__main__':
    train_data_path = r"D:\work\LAVIS\downloads\datasets\v7w\annotations\new_vqadg_train_slice.json"
    boxes_path = r"D:\work\LAVIS\detection_boxes\qad_to_boxes_v7w.pkl"
    results_path = r"D:\work\LAVIS\detection_boxes\results_top9.pkl"
    c1_path = r"D:\work\LAVIS\detection_boxes\combination\combination_1.pkl"
    c2_path = r"D:\work\LAVIS\detection_boxes\combination\combination_2.pkl"
    c3_path = r"D:\work\LAVIS\detection_boxes\combination\combination_3.pkl"
    get_gt_from_qaid(train_data_path, boxes_path, results_path, c1_path, c2_path, c3_path)