import json

def transfer_qwen(total_data):
    new_data = []
    for i in range(len(total_data)):
        each = {}
        id = 'identity_' + str(i)
        datas = total_data[i]
        img_id = datas['img_id']
        qads = datas['qads']
        types = datas['types']
        count = datas['count']
        img_path = '/root/autodl-tmp/data/images/v7w_' + str(img_id) + '.jpg'
        # Picture id: <img>img_path</img>\n
        img_info = 'Picture 1: <img>' + img_path + '</img>\n'
        text_prefix = 'give ' + str(count) + ' different questions starting with ' + str(types) + 'separately according to the image, and give the answer and three distractors for each question.'
        prefix = img_info + text_prefix
        each['id'] = id
        each['conversations'] = []
        user_dic = {}
        assistant_dic = {}
        user_dic['from'] = 'user'
        assistant_dic['from'] = 'assistant'
        user_dic['value'] = prefix
        assistant_dic['value'] = qads
        each['conversations'].append(user_dic)
        each['conversations'].append(assistant_dic)
        new_data.append(each)
        # print(each)
        # print('8888')
    print('total length', len(new_data))
    return new_data



def generate_mini_for_Qwen(base_path):
    for i in range(10):
        train_path = base_path + str(i) + "/vqadg_train_concat_mini.json"
        test_path = base_path + str(i) + "/vqadg_test_concat_mini.json"
        train_qwen_path = base_path + str(i) + "/vqadg_train_qwen.json"
        test_qwen_path = base_path + str(i) + "/vqadg_test_qwen.json"
        with open(train_path, 'r') as f1:
            train_data = json.load(f1)
        with open(test_path, 'r') as f2:
            test_data = json.load(f2)
        train_qwen = transfer_qwen(train_data)
        test_qwen = transfer_qwen(test_data)
        with open(train_qwen_path, 'w') as f3:
            json.dump(train_qwen, f3)
        with open(test_qwen_path, 'w') as f4:
            json.dump(test_qwen, f4)


def generate_total_for_Qwen():
    train_path = r"C:\Work\Work\LAVIS\new_dataset\new_dataset\vqadg_train_concat.json"
    test_path = r"C:\Work\Work\LAVIS\new_dataset\new_dataset\vqadg_test_concat.json"
    val_path = r"C:\Work\Work\LAVIS\new_dataset\new_dataset\vqadg_val_concat.json"

    train_qwen_path = r"C:\Work\Work\LAVIS\new_dataset\new_dataset\vqadg_train_qwen.json"
    test_qwen_path = r"C:\Work\Work\LAVIS\new_dataset\new_dataset\vqadg_test_qwen.json"
    val_qwen_path = r"C:\Work\Work\LAVIS\new_dataset\new_dataset\vqadg_val_qwen.json"

    with open(train_path, 'r') as f1:
        train_data = json.load(f1)
    with open(test_path, 'r') as f2:
        test_data = json.load(f2)
    with open(val_path, 'r') as f3:
        val_data = json.load(f3)
    train_qwen = transfer_qwen(train_data)
    test_qwen = transfer_qwen(test_data)
    val_qwen = transfer_qwen(val_data)
    with open(train_qwen_path, 'w') as f4:
        json.dump(train_qwen, f4)
    with open(test_qwen_path, 'w') as f5:
        json.dump(test_qwen, f5)
    with open(val_qwen_path, 'w') as f6:
        json.dump(val_qwen, f6)

if __name__ == '__main__':
    # base_path = "C:/Work/LAVIS/new_dataset/new_dataset/"
    # generate_mini_for_Qwen(base_path)
    generate_total_for_Qwen()