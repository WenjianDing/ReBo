import json

def generate_mini(train_path, save_path, the):
    mini_data = []
    with open(train_path, 'r') as f1:
        total_data = json.load(f1)
    count = len(total_data)
    for i in range(count):
        if i % the == 0:
            mini_data.append(total_data[i])

    print('new data length ', len(mini_data))
    with open(save_path, 'w') as f2:
        json.dump(mini_data, f2)


if __name__ == '__main__':
    train_path1 = r"C:\Work\datasets\qa\vqav2\vqa_train.json"
    train_path2 = r"C:\Work\datasets\qa\vqav2\vqa_val.json"
    train_path3 = r"C:\Work\LAVIS\evaluation\qa\vqav2\0.3\0.5_generated_qa_data.json"
    train_path4 = r"C:\Work\LAVIS\evaluation\qa\mini\vqa_train.json"
    train_path5 = r"C:\Work\LAVIS\evaluation\qa\mini\vqa_val.json"
    train_path6 = r"C:\Work\LAVIS\evaluation\qa\mini\generated_qa_data.json"
    the = 10
    generate_mini(train_path1, train_path4, the)
    generate_mini(train_path2, train_path5, the)
    generate_mini(train_path3, train_path6, the)