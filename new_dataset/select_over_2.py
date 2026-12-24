import json



#选择在v7w_telling中，并且image_id至少包含两条QAD的数据
def generate_new_dataset(train_data_path, new_train_data_path, v7w_telling_path):
    train_data_telling = []
    train_data_telling_over2 = []
    id_to_name = {}
    with open(train_data_path, 'r') as f1:
        train_data = json.load(f1)
    with open(v7w_telling_path, 'r') as f2:
        v7w_telling = json.load(f2)["boxes"]
    for box_info in v7w_telling:
        name = box_info['name']
        qa_id = box_info['qa_id']
        id_to_name[qa_id] = name


    train_data_telling_image = set()
    for data in train_data:
        img_id = data['img_id']
        qa_id = data['qa_id']
        if qa_id in id_to_name:
            train_data_telling.append(data)
            train_data_telling_image.add(img_id)
    print('data_telling image', len(train_data_telling_image))
    print('data_telling qad', len(train_data_telling))
    images2qas = {}
    for data in train_data_telling:
        img_id = data['img_id']
        qa_id = data['qa_id']
        if img_id not in images2qas:
            images2qas[img_id] = []
            images2qas[img_id].append(qa_id)
        else:
            images2qas[img_id].append(qa_id)
    images2qas_over2 = {}
    images2qas_over2_count = 0
    for img_id in images2qas:
        qas = images2qas[img_id]
        if len(qas) > 1:
            images2qas_over2[img_id] = qas
            images2qas_over2_count += len(qas)
    #print('total images for over 2', len(images2qas_over2))
    #print('total training data for over 2', images2qas_over2_count)
    over2_list = []
    for img_id in images2qas_over2:
        qas = images2qas_over2[img_id]
        for qa in qas:
            over2_list.append(qa)
    train_data_telling_over2_image = set()
    for data in train_data_telling:
        img_id = data['img_id']
        qa_id = data['qa_id']
        if qa_id in over2_list:
            train_data_telling_over2.append(data)
            train_data_telling_over2_image.add(img_id)
    print('data_telling over2 image', len(train_data_telling_over2_image))
    print('data_telling over2 qad', len(train_data_telling_over2))
    with open(new_train_data_path, 'w') as f3:
        json.dump(train_data_telling_over2, f3)


if __name__ == '__main__':
    v7w_telling_path =r"C:\work\work\LAVIS\new_dataset\v7w_telling_answers.json"
    train_data_path = r"C:\work\work\LAVIS\new_dataset\vqadg_train.json"
    test_data_path = r"C:\work\work\LAVIS\new_dataset\vqadg_test.json"
    val_data_path = r"C:\work\work\LAVIS\new_dataset\vqadg_val.json"

    new_train_data_path = r"C:\work\work\LAVIS\new_dataset\vqadg_train_over2.json"
    new_test_data_path = r"C:\work\work\LAVIS\new_dataset\vqadg_test_over2.json"
    new_val_data_path = r"C:\work\work\LAVIS\new_dataset\vqadg_val_over2.json"

    print('training data :')
    #generate_new_dataset(train_data_path, new_train_data_path, v7w_telling_path)
    print('testing data :')
    #generate_new_dataset(test_data_path, new_test_data_path, v7w_telling_path)
    generate_new_dataset(val_data_path, new_val_data_path, v7w_telling_path)