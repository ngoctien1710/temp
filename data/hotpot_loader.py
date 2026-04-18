import json

_data_map = None

<<<<<<< HEAD
def load_hotpotqa_qa(file_path="/home/tientn/TIEN/best/AMO_V1/data/hotpot500.json"):
=======
def load_hotpotqa_qa(file_path="/home/tien/my_project/AMO/data/hotpot500.json"):
>>>>>>> f44072c453c45eee1288f3c987a8a61952d4573b
    global _data_map

    if _data_map is None:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        _data_map = {
            item["_id"]: {
                "question": item["question"],
                "answer": item["answer"],
                "context": item["context"]
            }
            for item in data
        }

    return _data_map