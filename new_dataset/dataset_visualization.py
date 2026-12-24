import json
import pickle


def generate_image_id_to_qa_ids(train_data_path):
    with open(train_data_path, 'r') as f1:
        train_data = json.load(f1)
    train_data_len = len(train_data)
    print('total training data length', train_data_len)
    images2qas = {}
    for data in train_data:
        img_id = data['img_id']
        qa_id = data['qa_id']
        if img_id not in images2qas:
            images2qas[img_id] = []
            images2qas[img_id].append(qa_id)
        else:
            images2qas[img_id].append(qa_id)
    print("total image count", len(images2qas))
    images2qas_over2 = {}
    total_count = 0
    for img_id in images2qas:
        qas = images2qas[img_id]
        if len(qas) > 2:
            images2qas_over2[img_id] = qas
            total_count += len(qas)
    print('total images for over 3', len(images2qas_over2))
    print('total training data for over 3', total_count)
    count2img = {}
    for img_id in images2qas:
        qa_len = len(images2qas[img_id])
        if qa_len not in count2img:
            count2img[qa_len] = 1
        else:
            count2img[qa_len] += 1
    sorted_count2img = sorted(count2img.items(), key=lambda item: item[1], reverse=True)
    print('count2img', sorted_count2img)
    # return images2qas, images2qas_over3
    return images2qas


def measure_number_of_name(v7w_telling_path, new_images2qas_train_over3):
    with open(v7w_telling_path, 'r') as f1:
        v7w_telling = json.load(f1)["boxes"]
    id_to_name = {}
    for box_info in v7w_telling:
        name = box_info['name']
        qa_id = box_info['qa_id']
        id_to_name[qa_id] = name

    total_name = []
    for image_id in new_images2qas_train_over3:
        qa_list = new_images2qas_train_over3[image_id]
        for qa in qa_list:
            name = id_to_name[qa]
            if name not in total_name:
                total_name.append(name)
    print('total name', len(total_name))



#选择在v7w_telling中，并且每个image_id至少包含2个QAD的数据
def generate_new_dataset(train_data_path, new_train_data_path, v7w_telling_path):
    new_train_data = []
    id_to_name = {}
    with open(train_data_path, 'r') as f1:
        train_data = json.load(f1)
    with open(v7w_telling_path, 'r') as f2:
        v7w_telling = json.load(f2)["boxes"]
    for box_info in v7w_telling:
        name = box_info['name']
        qa_id = box_info['qa_id']
        id_to_name[qa_id] = name
    print(id_to_name)
    for data in train_data:
        qa_id = data['qa_id']
        if qa_id in id_to_name:
            new_train_data.append(data)
    with open(new_train_data_path, 'w') as f3:
        json.dump(new_train_data, f3)





if __name__ == '__main__':
    v7w_telling_path =r"D:\work\LAVIS\new_dataset\v7w_telling_answers.json"
    train_data_path = r"D:\work\LAVIS\new_dataset\vqadg_train.json"
    test_data_path = r"D:\work\LAVIS\new_dataset\vqadg_test.json"
    new_train_data_path = r"D:\work\LAVIS\new_dataset\new_vqadg_train.json"
    new_test_data_path = r"D:\work\LAVIS\new_dataset\new_vqadg_test.json"
    print('old dataset stas')
    images2qas_train = generate_image_id_to_qa_ids(train_data_path)
    images2qas_test = generate_image_id_to_qa_ids(test_data_path)
    #print('generate new dataset')
    generate_new_dataset(train_data_path, new_train_data_path, v7w_telling_path)
    generate_new_dataset(test_data_path, new_test_data_path, v7w_telling_path)
    #print('new dataset stas')
    new_images2qas_train, new_images2qas_train_over3 = generate_image_id_to_qa_ids(new_train_data_path)
    new_images2qas_test, new_images2qas_test_over3 = generate_image_id_to_qa_ids(new_test_data_path)
    #measure_number_of_name(v7w_telling_path, new_images2qas_train_over3)
    #measure_number_of_name(v7w_telling_path, new_images2qas_test_over3)