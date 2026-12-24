import pickle
import json
from tqdm import tqdm


def generate_top_n(boxes_path, save_path, n):
    top_n_result = {}
    with open(boxes_path, 'rb') as f1:
        boxes_result = pickle.load(f1)
    total_count = len(boxes_result)
    less_n_count = 0
    for i in tqdm(range(total_count)):
        #each_image = []
        boxes_image = boxes_result[i]
        img_name = boxes_image['img_path'].split('/')[-1]
        img_id = int(img_name.split('.')[0].split('_')[1])
        top_n_result[img_id] = {}
        img_path = "D:/work/datasets/v7w/images/" + str(img_name)
        scores = boxes_image['pred_instances']['scores'].numpy()
        labels = boxes_image['pred_instances']['labels'].numpy()
        boxes = boxes_image['pred_instances']['bboxes'].numpy()
        # each_image[img_path] = img_path
        top_n_result[img_id]['img_path'] = img_path
        unique_numbers = []
        unique_indices = []
        for index, number in enumerate(labels):
            if number not in unique_numbers:
                unique_numbers.append(number)
                unique_indices.append(index)
                if len(unique_indices) == n:
                    break
        scores = scores[unique_indices]
        labels = labels[unique_indices]
        boxes = boxes[unique_indices, :]
        # each_image['scores'] = scores
        # each_image['labels'] = labels
        # each_image['boxes'] = boxes
        # top_n_result.append(each_image)
        top_n_result[img_id]['scores'] = scores
        top_n_result[img_id]['labels'] = labels
        top_n_result[img_id]['boxes'] = boxes
        #top_n_result.append(each_image)
        if len(unique_indices) < n:
            less_n_count += 1
    #print(top_n_result)
    print('count less than n is ',less_n_count/total_count)
    with open(save_path, 'wb') as f2:
        pickle.dump(top_n_result, f2)


if __name__ == '__main__':
    boxes_path = r"D:\work\LAVIS\detection_boxes\results.pkl"
    #boxes_path = r"D:\work\mmdetection-main\tools\tmp\results.pkl"
    save_path = r"D:\work\LAVIS\detection_boxes\results_top9.pkl"
    n = 9
    generate_top_n(boxes_path, save_path, n)