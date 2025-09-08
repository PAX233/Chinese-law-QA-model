import json
import config
import os
from predict import predict

def get_month(data):
    if  data["是否死刑"]:
        return 12*100
    if data["是否无期"]:
        return 12*50
    return data["有期徒刑"]

inputs = []
outputs = []
with open(os.path.join(config.DATA_PATH,"data_valid_standard.jsonl"),'r',encoding='utf-8') as f:
    cnt = 0
    for line in f.readlines():
        cnt+=1
        if(cnt>100):
            break
        line = json.loads(line)
        inputs.append(line["input"])
        outputs.append(line["output"])

all_res = []
all_res = predict(config.MODEL_NAME,config.DATA_PATH,config.FAISS_PATH,inputs)

print(f'数据样例：\n input:\n{inputs[0]}\n res:\n{all_res[0]}\n output:\n{outputs[0]}\n')

std=0.25
right_charge=0
right_person=0
# 新增：初始化罚金和时间的总绝对误差（用float避免整数除法）
total_fine_error = 0.0  
total_time_error = 0.0  
count=0

for i,res in enumerate(all_res):
    # try:
        fact = outputs[i]
        predict = res
        if fact["罪名"][0] in predict["罪名"]:
            right_charge+=1
        if str(fact["犯罪嫌疑人"])==str(predict["犯罪嫌疑人"]):
            right_person+=1 
        
        # 改动1：计算罚金绝对误差并累加（替代原准确率判断）
        fine_error = abs(predict["罚金"] - fact["罚金"])
        total_fine_error += fine_error
        
        # 改动2：计算坐牢时间绝对误差并累加（替代原准确率判断）
        fact_time=get_month(fact)
        predict_time=get_month(predict)
        time_error = abs(predict_time - fact_time)
        total_time_error += time_error

        count+=1
    # except:
    #     continue

# 原有准确率输出保留（罪名、罪犯）
print ("罪名准确率",right_charge/count)
print ("罪犯准确率",right_person/count)
# 新增：输出罚金和时间的平均绝对误差
print ("罚金平均绝对误差",total_fine_error/count)
print ("坐牢时间平均绝对误差",total_time_error/count)