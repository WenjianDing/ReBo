step1: 用v7w训练，用blip,blip2,instructblip,rebo在vqav2_train（traIn+部分val）数据集上生成data
step2: 预处理数据，对每张image，删除同样的Q,并且删除和vqav2_train中冲突的数据。
step2: 使用blip2分别在vqav2,vqav2+blip,vqav2+blip2,vqav2+instructblip,vqav2+rebo上做vqa的训练
step3: 在vqav2的test数据集上做测试/多选测试