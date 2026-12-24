import json
import pickle
from tqdm import tqdm


def generate_qad_to_category(imgs_to_boxes_path, train_data_path, qad_to_category_path):
    qad_to_category = []
    with open(train_data_path, 'r') as f1:
        train_data = json.load(f1)
    with open(imgs_to_boxes_path, 'rb') as f2:
        imgs_to_boxes = pickle.load(f2)
    count = len(train_data)
    for i in tqdm(range(count)):
        each_result = {}
        each_data = train_data[i]
        img_id = each_data["img_id"]
        qa_id = each_data["qa_id"]
        question = each_data["question"]
        answer = each_data["answer"]
        multiple_choices = each_data["multiple_choices"]
        target = ' question: ' + question + ';answer: ' + answer + ';distractors: ' + str(multiple_choices)
        category = imgs_to_boxes[str(img_id)][qa_id][4]
        each_result['input_qad'] = target
        each_result['target'] = str(category)
        qad_to_category.append(each_result)
    with open(qad_to_category_path, 'w') as f3:
        json.dump(qad_to_category, f3)




if __name__ == '__main__':
    imgs_to_boxes_path = r"D:\work\LAVIS\detection_boxes\img_to_boxes.pkl"
    train_data_path = r"D:\work\LAVIS\downloads\datasets\v7w\annotations\vqadg_train.json"
    qad_to_category_path = r"D:\work\LAVIS\detection_boxes\qad_to_category.json"
    generate_qad_to_category(imgs_to_boxes_path, train_data_path, qad_to_category_path)


