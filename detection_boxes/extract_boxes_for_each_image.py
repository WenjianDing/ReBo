import json
import pickle


def generate_image_id_to_qa_ids(train_data_path, save_path):
    with open(train_data_path, 'r') as f1:
        train_data = json.load(f1)
    images2qas = {}
    for data in train_data:
        img_id = data['img_id']
        qa_id = data['qa_id']
        if img_id not in images2qas:
            images2qas[img_id] = []
            images2qas[img_id].append(qa_id)
        else:
            images2qas[img_id].append(qa_id)
    print(images2qas)
    print(len(images2qas))
    with open(save_path, 'w') as f2:
        json.dump(images2qas, f2)


# def generate_qa_id_to_boxes(v7w_telling_answers_path, qa_to_boxes_path):
#     #boxes: x_min, x_max, y_min, y_max
#     with open(v7w_telling_answers_path, 'r') as f1:
#         answers_data = json.load(f1)['boxes']
#     qa_to_boxes = {}
#     for data in answers_data:
#         qa_id = data['qa_id']
#         x_min = data['x']
#         y_min = data['y']
#         width = data['width']
#         height = data['height']
#         x_max = x_min + width
#         y_max = y_min + height
#         qa_to_boxes[qa_id] = (x_min, x_max, y_min, y_max)
#     with open(qa_to_boxes_path, 'w') as f2:
#         json.dump(qa_to_boxes, f2)


def generate_img_to_boxes(img_to_qa_path, qa_to_boxes_path, imgs_to_boxes_path):
    with open(img_to_qa_path, 'r') as f1:
        images2qas = json.load(f1)
    with open(qa_to_boxes_path, 'rb') as f2:
        qa_to_boxes = pickle.load(f2)
    img_to_boxes = {}
    for img_id in images2qas:
        img_to_boxes[img_id] = {}
        qas_id = images2qas[img_id]
        for qa_id in qas_id:
            boxes = qa_to_boxes[qa_id]
            x_min = boxes['x_min']
            y_min = boxes['y_min']
            x_max = boxes['x_max']
            y_max = boxes['y_max']
            category = boxes['category']
            #img_to_boxes[img_id].append([x_min, x_max, y_min, y_max, qa_id, category])
            img_to_boxes[img_id][qa_id] = [x_min, x_max, y_min, y_max, category]
    with open(imgs_to_boxes_path, 'wb') as f3:
        pickle.dump(img_to_boxes, f3)
    #print(img_to_boxes)
    # print(success_number)
    # print(fail_number)
    # print(len(img_to_boxes))
    #print(img_to_boxes['2359302'])

if __name__ == '__main__':
    train_data_path = r"D:\work\LAVIS\downloads\datasets\v7w\annotations\vqadg_train.json"
    img_to_qa_path = r"D:\work\LAVIS\detection_boxes\img_id_to_qa_id.json"
    #generate_image_id_to_qa_ids(train_data_path, img_to_qa_path)
    qa_to_boxes_path = r"D:\work\LAVIS\detection_boxes\qad_to_boxes_v7w.pkl"
    imgs_to_boxes_path = r"D:\work\LAVIS\detection_boxes\img_to_boxes.pkl"
    generate_img_to_boxes(img_to_qa_path, qa_to_boxes_path, imgs_to_boxes_path)
