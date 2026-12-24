import json

def generate_val(train_path, save_path):
    new_data = []
    with open(train_path, 'r') as f1:
        total_data = json.load(f1)
    count = len(total_data)
    for i in range(count):
        qa_data = {}
        each_data = total_data[i]
        question = each_data['question']
        answer = each_data['answer']
        img_id = each_data['img_id']
        image_path = 'v7w_' + str(img_id) + '.jpg'
        qa_data['question'] = question
        qa_data['answer'] = answer
        qa_data['image'] = image_path
        qa_data['dataset'] = 'vg'
        new_data.append(qa_data)
    print('origin data length ', count)
    print('new data length ', len(new_data))
    with open(save_path, 'w') as f2:
        json.dump(new_data, f2)


if __name__ == '__main__':
    val_path = r"C:\Work\LAVIS\evaluation\qa\v7w\vqadg_val.json"
    new_val_path = r"C:\Work\LAVIS\evaluation\qa\v7w\v7w_vqa_val.json"
    generate_val(val_path, new_val_path)
