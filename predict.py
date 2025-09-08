import torch
import tqdm
import json
import config
import torch
import os
from langchain.output_parsers import OutputFixingParser
from langchain.embeddings.base import Embeddings
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS
from transformers import BertModel, BertTokenizer

from lora_predict import lora_predict

def parser_docs(docs):
    res = []
    for i,doc in enumerate(docs):
        content = f'案例{i+1}：\n' + doc.page_content + "\n" + doc.metadata['result'] + '\n\n'
        res.append(content)
    return ''.join(res)

def merge_res(all_res):
    # 初始化默认值（避免None影响逻辑判断）
    death = False
    imprisonment = False
    
    # 处理"是否死刑"和"是否无期"（取逻辑或，忽略None值）
    for res in all_res:
        # 仅当值为布尔型时才参与判断（排除None）
        if res.get("是否死刑") is not None:
            death = death or res["是否死刑"]
        if res.get("是否无期") is not None:
            imprisonment = imprisonment or res["是否无期"]
    
    # 处理"有期徒刑"（过滤无效值，计算有效数值的平均值）
    valid_months = []
    for res in all_res:
        # 排除死刑/无期的情况，且有期徒刑不为None且为数值
        if (res.get("是否死刑") is False) and (res.get("是否无期") is False):
            month = res.get("有期徒刑")
            if month is not None and isinstance(month, (int, float)):
                valid_months.append(month)
    # 无有效数据时默认0（可根据业务需求改为None）
    month = sum(valid_months) / len(valid_months) if valid_months else 0
    
    # 处理"罚金"（过滤None，计算有效数值的平均值）
    valid_money = []
    for res in all_res:
        money = res.get("罚金")
        if money is not None and isinstance(money, (int, float)):
            valid_money.append(money)
    # 无有效数据时默认0（可根据业务需求改为None）
    money = sum(valid_money) / len(valid_money) if valid_money else 0
    
    # 构造合并结果（基于第一个结果，覆盖计算后的值）
    # 防止all_res为空（极端情况处理）
    if not all_res:
        return {
            "是否死刑": death,
            "是否无期": imprisonment,
            "有期徒刑": month,
            "罚金": money
        }
    
    merged = all_res[0].copy()  # 复制第一个结果，避免修改原数据
    merged["是否死刑"] = death
    merged["是否无期"] = imprisonment
    merged["有期徒刑"] = month
    merged["罚金"] = money
    
    return merged




def predict(model_name,data_path,faiss_path,texts,num=3,verbose=False):
    # num llm回答迭代次数
    # with open(faiss_path, 'r', encoding='utf-8') as f:
    db = FAISS.load_local(faiss_path,config.embeddings,allow_dangerous_deserialization=True)
    fix_parser = OutputFixingParser.from_llm(parser=config.parser,llm=config.llm)

    outputs = []

    accusations = lora_predict(model_name,data_path,texts)
    for i,text in tqdm.tqdm(enumerate(texts),desc="predict",total=len(texts)):
        accusation = accusations[i]
        docs = db.similarity_search(text, k = 10, filter={'category':accusation})[:3]
        docs_content = parser_docs(docs)

        all_res = []

        for _ in range(0,num):
            response = config.llm.invoke(f'{docs_content}\n 根据以上案例，对下述案件进行判断\n {text} {config.parser.get_format_instructions()}')
            res = fix_parser.parse(response.content)
            res['罪名'] = [accusation]
            all_res.append(res)

        res = merge_res(all_res)
        outputs.append(res)
        
        if verbose:
            print(f'最终结果：{res}\n相关案例： \n{docs_content}')
    return outputs



if __name__ == '__main__':
    texts = ["公诉机关起诉指控，被告人张某某秘密窃取他人财物，价值2210元，××数额较大，其行为已触犯《中华人民共和国刑法》××之规定，应当以××罪追究其刑事责任。建议判处被告人张某某××以下刑罚，并处罚金。"]
    predict(config.MODEL_NAME,config.DATA_PATH,config.FAISS_PATH,texts,verbose=True)
