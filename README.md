# 项目介绍
 使用lora微调模型预测罪名，通过rag根据罪名找到相似案件，最终将数据输入大模型预测罪犯，罚金，坐牢时间等

# 数据集来源：[CAIL2018](https://github.com/china-ai-law-challenge/CAIL2018/)
- 数据样例
    ```json
    {
        "fact": "昌宁县人民检察院指控，2014年4月19日下午16时许，被告人段某驾拖车经过鸡飞乡澡塘街子，时逢堵车，段某将车停在“冰凉一夏”冷饮店门口，被害人王某的侄子王2某示意段某靠边未果，后上前敲打车门让段某离开，段某遂驾车离开，但对此心生怨愤。同年4月21日22时许，被告人段某酒后与其妻子王1某一起准备回家，走到鸡飞乡澡塘街富达通讯手机店门口时停下，段某进入手机店内对被害人王某进行吼骂，紧接着从手机店出来拿得一个石头又冲进手机店内朝王某头部打去，致王某右额部粉碎性骨折、右眼眶骨骨折。经鉴定，被害人王某此次损伤程度为轻伤一级。", 
        "meta": {
            "relevant_articles": [234], 
            "accusation": ["故意伤害"], 
            "punish_of_money": 0, 
            "criminals": ["段某"], 
            "term_of_imprisonment": {
                "death_penalty": false, 
                "imprisonment": 12, 
                "life_imprisonment": false
                }
            }
    }
    ```

# 结果
在valid数据集上的100条数据的结果
```
罪名准确率 0.9
罪犯准确率 0.97
罚金平均绝对误差 3058.1
坐牢时间平均绝对误差 8.523333333333335
```

# 快速上手
- 本项目使用cail2018数据集exercise_contest/data_train.json以及exercise_contest/data_valid.json
- 在config中设置数据集路径，选择模型等，默认输出路径为output
- ONLINE_MODEL用于最终的答案整合，需要修改api
- 运行main.py
- 运行eval.py评估

# 其他
- 缺点
    - 为了预测罪名，舍弃了有多罪名的案例，可以用top-p的方式来改进
- 可以使用hf download [模型名称] --local-dir [本地目录] 下载模型
    例如：hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir model/Qwen2.5-1.5B-Instruct