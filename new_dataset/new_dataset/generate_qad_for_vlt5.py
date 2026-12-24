import json


def transfer_vlt5_types_2(types):
    # types_list = []
    types_1 = types.split(',')[0][1:-1]
    #print(types_1)
    types_2 = types.split(',')[1][6:-2]
    #print(types_2)
    types_list = [types_1, types_2]

    return types_list


def transfer_vlt5_types_3(types):
    # types_list = []
    types_1 = types.split(',')[0][1:-1]
    types_2 = types.split(',')[1][2:-1]
    types_3 = types.split(',')[2][6:-2]
    types_list = [types_1, types_2, types_3]
    return types_list


def transfer_qad(qad):
    qad_q = qad.split(';')[0][11:]
    qad_a = qad.split(';')[1][8:]
    qad_d = qad.split(';')[2][13:]
    qad_list = [qad_q, qad_a, qad_d]
    return qad_list


def transfer_vlt5(total_data):
    new_data = []
    for i in range(len(total_data)):
        datas = total_data[i]
        img_id = datas['img_id']
        qads = datas['qads']
        types = datas['types']
        count = datas['count']
        if count == 2:
            types_list = transfer_vlt5_types_2(types)
        if count == 3:
            types_list = transfer_vlt5_types_3(types)
        qa_ids = datas['qa_ids']
        for j in range(count):
            each_data = {}
            each_data['img_id'] = img_id
            qad = qads[j]
            qad_each = transfer_qad(qad)
            type = types_list[j]
            each_data['type'] = type
            q = qad_each[0]
            a = qad_each[1]
            d = qad_each[2]
            each_data['question'] = q
            each_data['answer'] = a
            each_data['multiple_choices'] = d
            each_data['qa_ids'] = qa_ids[j]
            new_data.append(each_data)
    return new_data

def generate_mini_for_vlt5(base_path):
    for i in range(10):
        train_path = base_path + str(i) + "/vqadg_train_slice_mini.json"
        test_path = base_path + str(i) + "/vqadg_test_slice_mini.json"
        train_vlt5_path = base_path + str(i) + "/vqadg_train.json"
        test_vlt5_path = base_path + str(i) + "/vqadg_test.json"
        with open(train_path, 'r') as f1:
            train_data = json.load(f1)
        with open(test_path, 'r') as f2:
            test_data = json.load(f2)
        train_vlt5 = transfer_vlt5(train_data)
        test_vlt5 = transfer_vlt5(test_data)
        with open(train_vlt5_path, 'w') as f3:
            json.dump(train_vlt5, f3)
        with open(test_vlt5_path, 'w') as f4:
            json.dump(test_vlt5, f4)



if __name__ == '__main__':
    base_path = "C:/Work/LAVIS/new_dataset/new_dataset/"
    generate_mini_for_vlt5(base_path)