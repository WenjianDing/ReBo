import json


def cancat(train_path, test_path, total_path):
    total_data = []
    with open(train_path, 'r') as f1:
        train_data = json.load(f1)
    with open(test_path, 'r') as f2:
        test_data = json.load(f2)
    for train_each in train_data:
        total_data.append(train_each)
    for test_each in test_data:
        total_data.append(test_each)
    with open(total_path, 'w') as f3:
        json.dump(total_data, f3)

if __name__ == '__main__':
    train_slice_path = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_train_slice.json"
    test_slice_path = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_test_slice.json"
    total_slice_path = r"C:\Work\LAVIS\new_dataset\new_dataset\total_for_vqav2\vqadg_slice.json"
    train_concat_path = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_train_concat.json"
    test_concat_path = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_test_concat.json"
    total_concat_path = r"C:\Work\LAVIS\new_dataset\new_dataset\total_for_vqav2\vqadg_concat.json"
    train_qwen_path = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_train_qwen.json"
    test_qwen_path = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_test_qwen.json"
    total_qwen_path = r"C:\Work\LAVIS\new_dataset\new_dataset\total_for_vqav2\vqadg_qwen.json"
    cancat(train_slice_path, test_slice_path, total_slice_path)
    cancat(train_concat_path, test_concat_path, total_concat_path)
    cancat(train_qwen_path, test_qwen_path, total_qwen_path)