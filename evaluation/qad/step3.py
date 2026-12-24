from nlgeval import compute_metrics


metrics_dict = compute_metrics(hypothesis='C:/Work/LAVIS/evaluation/qad/sequential_qad_new.txt',
                               references=['C:/Work/LAVIS/evaluation/qad/reference_qad_new.txt'])
# metrics_dict = compute_metrics(hypothesis='C:/work/work/LAVIS/evaluation/qad/mb4_predict.txt',
#                                references=['C:/work/work/LAVIS/evaluation/qad/mb4_reference.txt'])

print(metrics_dict)
