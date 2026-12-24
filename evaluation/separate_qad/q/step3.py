from nlgeval import compute_metrics


metrics_dict = compute_metrics(hypothesis='C:/Work/Work/LAVIS/evaluation/separate_qad/q/sequential_qad_new.txt',
                               references=['C:/Work/Work/LAVIS/evaluation/separate_qad/q/reference_qad_new.txt'])


print(metrics_dict)
