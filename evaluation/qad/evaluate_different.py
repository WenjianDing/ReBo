import json

def evaluate_different(data_path):
    with open(data_path, 'r') as f1:
        total_data = json.load(f1)
    total_length = len(total_data)
    same_type = 0
    same_qad = 0
    for data in total_data:
        prefix = data['prefix']
        #print(prefix)
        predict = data['predicted']
        num = int(prefix.split('give ')[1].split(' different')[0])
        ll = prefix.split('with ')[1].split(' separately')[0]
        if num == 2:
            type1 = ll.split(',')[0]
            type2 = ll.split('and ')[1]
            qad1 = predict[0]
            qad2 = predict[1]
            qad1_question = qad1.split(';')[0].split('question: ')[1]
            qad2_question = qad2.split(';')[0].split('question: ')[1]
            if type1 == type2:
                same_type += 1
                if qad1_question == qad2_question:
                    same_qad += 1
        elif num == 3:
            type1 = ll.split(',')[0]
            type2 = ll.split(', ')[1].split(', ')[0]
            type3 = ll.split('and ')[1]
            qad1 = predict[0]
            qad2 = predict[1]
            qad3 = predict[2]
            qad1_question = qad1.split(';')[0].split('question: ')[1]
            qad2_question = qad2.split(';')[0].split('question: ')[1]
            qad3_question = qad3.split(';')[0].split('question: ')[1]
            if type1 == type2:
                same_type += 1
                if qad1_question == qad2_question:
                    same_qad += 1
            elif type1 == type3:
                same_type += 1
                if qad1_question == qad3_question:
                    same_qad += 1
            elif type2 == type3:
                same_type += 1
                if qad2_question == qad3_question:
                    same_qad += 1
    print('total data number', total_length)
    print('total same type', same_type)
    print('total same qad', same_qad)
    print('total same type ratio', same_type/total_length)
    print('total same qad ratio', same_qad/same_type)

if __name__ == '__main__':
    data_path = r"C:\Work\LAVIS\evaluation\qad\val_vqadg_result.json"
    evaluate_different(data_path)