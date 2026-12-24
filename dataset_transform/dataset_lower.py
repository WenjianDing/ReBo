import json
train_data_path = "C:/Work/LAVIS/downloads/datasets/v7w/annotations/vqadg_train.json"
test_data_path = "C:/Work/LAVIS/downloads/datasets/v7w/annotations/vqadg_test.json"
new_train_data_path = "C:/Work/LAVIS/downloads/datasets/v7w/annotations/vqadg_train_new.json"
new_test_data_path = "C:/Work/LAVIS/downloads/datasets/v7w/annotations/vqadg_test_new.json"


def fun1_lower(train_data_path, new_train_data_path):
    new_total_data = []
    with open(train_data_path, 'r') as f1:
        data = json.load(f1)
        for i in range(len(data)):
            new_data = {}
            each_data = data[i]
            new_data['img_id'] = each_data['img_id']
            new_data['question'] = each_data['question'].lower()
            mc_d1 = each_data['multiple_choices'][0].lower()
            mc_d2 = each_data['multiple_choices'][1].lower()
            mc_d3 = each_data['multiple_choices'][2].lower()
            multiple_choices = []
            multiple_choices.append(mc_d1)
            multiple_choices.append(mc_d2)
            multiple_choices.append(mc_d3)
            new_data['multiple_choices'] = multiple_choices
            new_data['qa_id'] = each_data['qa_id']
            new_data['answer'] = each_data['answer'].lower()
            new_data['type'] = each_data['type']
            new_total_data.append(new_data)
    with open(new_train_data_path, 'w') as f2:
        json.dump(new_total_data, f2)


if __name__ == '__main__':
    train_data_path = "C:/Work/LAVIS/downloads/datasets/v7w/annotations/vqadg_train.json"
    test_data_path = "C:/Work/LAVIS/downloads/datasets/v7w/annotations/vqadg_test.json"
    new_train_data_path = "C:/Work/LAVIS/downloads/datasets/v7w/annotations/vqadg_train_new.json"
    new_test_data_path = "C:/Work/LAVIS/downloads/datasets/v7w/annotations/vqadg_test_new.json"
    fun1_lower(train_data_path, new_train_data_path)
    fun1_lower(test_data_path, new_test_data_path)