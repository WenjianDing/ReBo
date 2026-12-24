import json
from tqdm import tqdm


def delete_chongfu(old_path, new_path):
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    # new_data = []
    # print('old data count', len(old_data))
    # for i in tqdm(range(len(old_data))):
    #     data = old_data[i]
    #     if data not in new_data:
    #         new_data.append(data)
    # print('new data count', len(new_data))
    # with open(new_path, 'w') as f2:
    #     json.dump(new_data, f2)
    unique_dicts = []
    seen_dicts = set()
    for d in old_data:
        # 将词典转换为不可变的元组以便比较
        dict_tuple = tuple(sorted(d.items()))

        # 如果词典不在集合中，将其添加到unique_dicts并将其添加到集合中
        if dict_tuple not in seen_dicts:
            unique_dicts.append(d)
            seen_dicts.add(dict_tuple)

    print('new data count', len(unique_dicts))
    with open(new_path, 'w') as f2:
        json.dump(unique_dicts, f2)


if __name__ == '__main__':
    old_path = "C:\Work\LAVIS\evaluation\ours_vlt5_test.json"
    new_path = "C:\Work\LAVIS\evaluation\ours_vlt5_test_new.json"
    delete_chongfu(old_path, new_path)