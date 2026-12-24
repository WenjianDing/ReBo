import pickle
from itertools import product
import numpy as np


def remove_dup(combinations_list):
    #print(combinations_list)
    result = []
    for each in combinations_list:
        each_result = sorted(list(each))
        if each_result not in result:
            result.append(each_result)
    return result


def generate_1_combination(combination_file, n):
    result = {}
    result['1'] = [[0]]
    result['2'] = [[0], [1]]
    result['3'] = [[0], [1], [2]]
    result['4'] = [[0], [1], [2], [3]]
    result['5'] = [[0], [1], [2], [3], [4]]
    result['6'] = [[0], [1], [2], [3], [4], [5]]
    result['7'] = [[0], [1], [2], [3], [4], [5], [6]]
    result['8'] = [[0], [1], [2], [3], [4], [5], [6], [7]]
    result['9'] = [[0], [1], [2], [3], [4], [5], [6], [7], [8]]

    with open(combination_file, 'wb') as f2:
        pickle.dump(result, f2)



def generate_2_combination(combination_file, n):
    result = {}
    result['1'] = [[0, 0]]
    result['2'] = [[0, 0], [0, 1], [1, 1]]
    for i in range(3, n+1):
        #print(i)
        n_list = np.arange(i)
        combinations_list = list(product(n_list, repeat=2))
        each_result = remove_dup(combinations_list)
        # print(combinations_list)
        # print(len(combinations_list))
        # print(each_result)
        #print(len(each_result))
        result[str(i)] = each_result
    with open(combination_file, 'wb') as f2:
        pickle.dump(result, f2)


def generate_3_combination(combination_file, n):
    result = {}
    result['1'] = [[0, 0, 0]]
    result['2'] = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]]
    for i in range(3, n+1):
        #print(i)
        n_list = np.arange(i)
        combinations_list = list(product(n_list, repeat=3))
        each_result = remove_dup(combinations_list)
        #print(combinations_list)
        #print(len(combinations_list))
        #print(each_result)
        #print(len(each_result))
        result[str(i)] = each_result
    print(result['3'])
    with open(combination_file, 'wb') as f2:
        pickle.dump(result, f2)

if __name__ == '__main__':
    combination_1_path = r"D:\work\LAVIS\detection_boxes\combination\combination_1.pkl"
    combination_2_path = r"D:\work\LAVIS\detection_boxes\combination\combination_2.pkl"
    combination_3_path = r"D:\work\LAVIS\detection_boxes\combination\combination_3.pkl"
    #n代表图片包含了检测框，k代表几个检测框进行组合
    n = 9
    #generate_1_combination(combination_1_path, n)
    #generate_2_combination(combination_2_path, n)
    generate_3_combination(combination_3_path, n)