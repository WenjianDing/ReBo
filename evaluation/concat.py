import json

def concat(path1, path2, path3):
    with open(path1, 'r') as f1:
        data1 = json.load(f1)
    with open(path2, 'r') as f1:
        data2 = json.load(f1)
    print('data 1 length', len(data1))
    print('data 2 length', len(data2))
    new_data = []
    for i in data1:
        new_data.append(i)
    for j in data2:
        new_data.append(j)
    print('new data length', len(new_data))
    with open(path3, 'w') as f2:
        json.dump(new_data, f2)


if __name__ == '__main__':
    path1 = "C:\Work\LAVIS\evaluation\ours_vlt5_train_new.json"
    path2 = "C:\Work\LAVIS\evaluation\ours_vlt5_test_new.json"
    path3 = "C:\Work\LAVIS\evaluation\ours_vlt5_train_test_new.json"
    concat(path1, path2, path3)