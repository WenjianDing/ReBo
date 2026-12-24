import json


def split_train_qwen(qwen_path):
    with open(qwen_path, 'r') as f1:
        total_data = json.load(f1)
    part_size = len(total_data) // 3
    first_part = total_data[:part_size]
    second_part = total_data[part_size:2 * part_size]
    third_part = total_data[2 * part_size:]
    save_path1 = "C:/Work/LAVIS/new_dataset/new_dataset/qwen/0/vqadg_train_qwen.json"
    save_path2 = "C:/Work/LAVIS/new_dataset/new_dataset/qwen/1/vqadg_train_qwen.json"
    save_path3 = "C:/Work/LAVIS/new_dataset/new_dataset/qwen/2/vqadg_train_qwen.json"
    with open(save_path1, 'w') as f2:
        print('total length', len(first_part))
        json.dump(first_part, f2)
    with open(save_path2, 'w') as f3:
        print('total length', len(second_part))
        json.dump(second_part, f3)
    with open(save_path3, 'w') as f4:
        print('total length', len(third_part))
        json.dump(third_part, f4)


def split_test_qwen(qwen_path):
    with open(qwen_path, 'r') as f1:
        total_data = json.load(f1)
    part_size = len(total_data) // 3
    first_part = total_data[:part_size]
    second_part = total_data[part_size:2 * part_size]
    third_part = total_data[2 * part_size:]
    save_path1 = "C:/Work/LAVIS/new_dataset/new_dataset/qwen/0/vqadg_test_qwen.json"
    save_path2 = "C:/Work/LAVIS/new_dataset/new_dataset/qwen/1/vqadg_test_qwen.json"
    save_path3 = "C:/Work/LAVIS/new_dataset/new_dataset/qwen/2/vqadg_test_qwen.json"
    with open(save_path1, 'w') as f2:
        print('total length', len(first_part))
        json.dump(first_part, f2)
    with open(save_path2, 'w') as f3:
        print('total length', len(second_part))
        json.dump(second_part, f3)
    with open(save_path3, 'w') as f4:
        print('total length', len(third_part))
        json.dump(third_part, f4)



if __name__ == '__main__':
    qwen_train_path = "C:/Work/LAVIS/new_dataset/new_dataset/vqadg_train_qwen.json"
    qwen_test_path = "C:/Work/LAVIS/new_dataset/new_dataset/vqadg_test_qwen.json"
    #save_root_path = "C:/Work/LAVIS/new_dataset/new_dataset/qwen"
    split = 3
    split_train_qwen(qwen_train_path)
    split_test_qwen(qwen_test_path)