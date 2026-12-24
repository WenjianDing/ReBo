import json


def sample_mini(old_path, new_path, ratio):
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    count = len(old_data)
    print('total training data number', count)
    new_total_data = []
    for i in range(count):
        if i % ratio == 6:
            new_total_data.append(old_data[i])
    print('total training mini-data number', len(new_total_data))
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)
#10,20,50,80
if __name__ == '__main__':
    ratio = 70
    old_path_train1 = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_train_slice.json"
    old_path_test1 = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_test_slice.json"
    new_path_train1 = r"C:\Work\LAVIS\new_dataset\new_dataset\mini\vqadg_train_slice_mini.json"
    new_path_test1 = r"C:\Work\LAVIS\new_dataset\new_dataset\mini\vqadg_test_slice_mini.json"
    old_path_train2 = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_train_concat.json"
    old_path_test2 = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_test_concat.json"
    new_path_train2 = r"C:\Work\LAVIS\new_dataset\new_dataset\mini\vqadg_train_concat_mini.json"
    new_path_test2 = r"C:\Work\LAVIS\new_dataset\new_dataset\mini\vqadg_test_concat_mini.json"
    sample_mini(old_path_train1, new_path_train1, ratio)
    sample_mini(old_path_test1, new_path_test1, ratio)
    sample_mini(old_path_train2, new_path_train2, ratio)
    sample_mini(old_path_test2, new_path_test2, ratio)