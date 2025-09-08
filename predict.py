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
    death=False
    imprisonment=False
    for res in all_res:
        death=death or res["是否死刑"]
        imprisonment=imprisonment or res["是否无期"]
    month=[s["有期徒刑"] for s in all_res if not s["是否死刑"] and not s["是否无期"]]
    money=[s["罚金"] for s in all_res]
    if len(month)==0:
        month=0
    else:
        month=sum(month)/len(month)
    money=sum(money)/len(money)
    all_res[0]["有期徒刑"]=month
    all_res[0]["是否死刑"]=death
    all_res[0]["是否无期"]=imprisonment
    all_res[0]["罚金"]=money
    return all_res[0]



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
