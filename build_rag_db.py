import json
import config
import os
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS

def accusation_json2str(data):
    accusation_list=data["罪名"]
    result="判决结果："
    result+="罪名:"+"，".join(accusation_list)+"，"
    result+="罚金:"+str(data["罚金"])+"元，"
    result+="罪犯:"+",".join(data["犯罪嫌疑人"])+"，"
    if data["是否死刑"]:
        result+="刑期：死刑"
    elif data["是否无期"]:
        result+="刑期：无期徒刑"
    else:
        result+="刑期：有期徒刑"+str(data["有期徒刑"])+"个月"
    return result


def build_rag_db(rag_model_name,data_path):
    embeddings = config.embeddings
    with open(os.path.join(data_path,"data_train_standard.jsonl"),'r',encoding='utf-8') as f:
        lines = [json.loads(line.strip()) for line in f.readlines()]

    docs = []

    for line in lines:
        input = line["input"]
        if len(input) > 2048:
            continue

        output = accusation_json2str(line["output"])
        
        accusation_list=line["output"]["罪名"]

        for accusation in accusation_list:
            docs.append(Document(
                page_content=input,
                metadata={"result": output, "category": accusation}
            ))

    print('开始建立faiss库')
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(config.FAISS_PATH)
    print('faiss库建立完成')

if __name__ == '__main__':
    build_rag_db(config.RAG_MODEL_NAME,config.DATA_PATH)