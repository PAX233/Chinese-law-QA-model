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
        if(cnt>5):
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
right_fine=0
right_time=0
count=0

for i,res in enumerate(all_res):
    # try:
        fact = outputs[i]
        predict = res
        if fact["罪名"][0] in predict["罪名"]:
            right_charge+=1
        if str(fact["犯罪嫌疑人"])==str(predict["犯罪嫌疑人"]):
            right_person+=1 
        if predict["罚金"]>=(1-std)*fact["罚金"] and predict["罚金"]<=(1+std)*fact["罚金"]:
            right_fine+=1
        fact_time=get_month(fact)
        predict_time=get_month(predict)
    
        if predict_time>=(1-std)*fact_time and predict_time<=(1+std)*fact_time:
            right_time+=1

        count+=1
    # except:
    #     continue
print ("罪名准确率",right_charge/count)
print ("罪犯准确率",right_person/count)
print ("罚金准确率",right_fine/count)
print ("坐牢时间准确率",right_time/count)