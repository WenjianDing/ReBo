from itertools import product

# 原始列表
original_list1 = [0, 1]
original_list2 = [0, 1, 2]

# 生成所有可能的组合
combinations_list1 = list(product(original_list1, repeat=len(original_list1)))
combinations_list1 = [list(i) for i in combinations_list1]
combinations_list2 = list(product(original_list2, repeat=len(original_list2)))
combinations_list2 = [list(i) for i in combinations_list2]

print(combinations_list1)
print(combinations_list2)
# 打印结果
# for combination in combinations_list:
#     print(list(combination))