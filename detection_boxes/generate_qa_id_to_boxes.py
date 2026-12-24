import json
import pickle
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F


#对train data中每条qad，取出a，和这张图片的n条候选box的category
#对比选择相似度最大的，作为该条qad的gt
#每张图片的n个候选框的category不同，不同的qad允许对应同一个category
def generate_boxes(train_data_path, category_path, category_embed_path, answer_embed_path, boxes_path, save_path):
    total_qa_id_to_boxes = {}
    with open(train_data_path, 'r') as f1:
        train_data = json.load(f1)
    with open(category_path, 'r') as f2:
        category_dict = json.load(f2)
    with open(category_embed_path, 'rb') as f3:
        category_embed_dict = pickle.load(f3)
    with open(answer_embed_path, 'rb') as f4:
        answer_embed_dict = pickle.load(f4)
    with open(boxes_path, 'rb') as f5:
        boxes_result = pickle.load(f5)
    train_data_count = len(train_data)
    for i in tqdm(range(train_data_count)):
        #qa_id_to_boxes = {}
        train_data_each = train_data[i]
        img_id = train_data_each['img_id']
        qa_id = train_data_each['qa_id']
        total_qa_id_to_boxes[qa_id] = {}
        answer = train_data_each['answer']
        answer_embed = answer_embed_dict[answer]
        boxes_info = boxes_result[img_id]
        #[4,6,8,12,43,9,1]
        candidate_labels = boxes_info['labels']
        #print('candidate_labels', candidate_labels)
        #print('answer_embed', answer_embed.shape())
        candidate_boxes = boxes_info['boxes']
        similarity_list = []
        for candidate_label in candidate_labels:
            candidate_label_embed = category_embed_dict[str(candidate_label)]
            #sim = F.cosine_similarity(answer_embed, candidate_label_embed, dim=0).item()
            dot_product = np.dot(answer_embed, candidate_label_embed)
            norm_a = np.linalg.norm(answer_embed)
            norm_b = np.linalg.norm(candidate_label_embed)
            cosine_similarity = dot_product / (norm_a * norm_b)
            similarity_list.append(cosine_similarity)
        #print('similarity_list', similarity_list)
        max_index = similarity_list.index(max(similarity_list))
        #print('max_index', max_index)
        max_label = candidate_labels[max_index]
        predict_label = category_dict[str(max_label)]
        #print('candidate_boxes', candidate_boxes)
        predict_boxes = candidate_boxes[max_index, :]
        max_sim = max(similarity_list)
        # if max_sim > 0.5:
        #     print('answer', answer)
        #     print('predict label', predict_label)
        #     print('similarity', max(similarity_list))
        #     print('************')
        total_qa_id_to_boxes[qa_id]['x_min'] = predict_boxes[0]
        total_qa_id_to_boxes[qa_id]['y_min'] = predict_boxes[1]
        total_qa_id_to_boxes[qa_id]['x_max'] = predict_boxes[2]
        total_qa_id_to_boxes[qa_id]['y_max'] = predict_boxes[3]
        total_qa_id_to_boxes[qa_id]['category'] = max_label
    # print(total_qa_id_to_boxes)
    with open(save_path, 'wb') as f6:
        pickle.dump(total_qa_id_to_boxes, f6)


if __name__ == '__main__':
    train_data_path = r"D:\work\LAVIS\downloads\datasets\v7w\annotations\vqadg_train.json"
    category_path = r"D:\work\LAVIS\detection_boxes\category_dict.json"
    category_embed_path = r"D:\work\LAVIS\detection_boxes\category_embed_dict.pkl"
    answer_embed_path = r"D:\work\LAVIS\detection_boxes\answer_embed_dict.pkl"
    boxes_path = r"D:\work\LAVIS\detection_boxes\results_top9.pkl"
    save_path = r"D:\work\LAVIS\detection_boxes\qad_to_boxes_v7w.pkl"
    generate_boxes(train_data_path, category_path, category_embed_path, answer_embed_path, boxes_path, save_path)