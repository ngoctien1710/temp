from utils.parse import parse_final_answer
from methods.Tools import Tools
import re
from typing import List
import numpy as np

class Main_RAG:
    def __init__(self, model, n_chunk = 5, overlap_chars=100, n = 0.5):
        self.model = model
        self.tools = Tools()
        self.name = "Main_RAG"
        self.n_chunk = n_chunk
        self.overlap_chars = overlap_chars
        self.n = n
    
    def context_decomposition(self, question, n_chunk = 5, overlap_chars=100) -> list[str]:
        # 1. Lấy bể dữ liệu chung
        obs = self.tools.direct_context_retrieval(question)
        total_chars = len(obs)
        
        if total_chars == 0:
            return [""] * n_chunk
        # 2. Tính toán bước nhảy (step) dựa trên ký tự
        # step là khoảng cách giữa điểm bắt đầu của 2 chunk liên tiếp
        step = max(1, (total_chars - overlap_chars) // n_chunk)
        chunk_size = step + overlap_chars

        chunks = []
        actual_start = 0
        for i in range(n_chunk):
            # Điểm bắt đầu dự kiến
            ideal_start = i * step
            # Tìm điểm bắt đầu thực tế (tránh cắt ngang từ)
            if i > 0:
                # Lùi lại hoặc tiến lên để tìm khoảng trắng gần ideal_start nhất
                actual_start = obs.find(' ', ideal_start)
                if actual_start == -1 or actual_start > ideal_start + 50: # fallback nếu không thấy khoảng trắng
                    actual_start = ideal_start
            else:
                actual_start = 0
            # Điểm kết thúc dự kiến
            if i == n_chunk - 1:
                actual_end = len(obs)
            else:
                ideal_end = actual_start + chunk_size
                # Tìm khoảng trắng gần ideal_end nhất để không cắt ngang từ
                actual_end = obs.find(' ', ideal_end)
                if actual_end == -1: 
                    actual_end = len(obs)
            chunk_content = obs[actual_start:actual_end].strip()
            chunks.append(chunk_content)
        return chunks


    def Agent_1(self, question, chunks: List[str]) -> List[str]:
        results = []
        for chunk in chunks:
            prompt = f"""You are given a context and a question.

Context:
{chunk}

Question:
{question}

Task:
Answer the question using ONLY the information in the context.

Be concise and factual."""
            # Assuming self.model.run() is the method to get the model's response
            result = self.model.generate(prompt)['response']
            results.append(result)
        return results

    def calculate_main_rag_score(self, prompt):
        # Gọi hàm vừa viết
        res = self.model.get_next_token_logprobs(prompt)
        logprobs = res["logprobs"]
        tokenizer = res["tokenizer"]

        # Lấy ID của Yes và No (bao gồm cả biến thể viết hoa/thường cho chắc)
        # Note: Qwen2.5 thường dùng ID 9552 cho 'Yes' và 19135 cho 'No' nhưng dùng encode cho chắc
        yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = tokenizer.encode("No", add_special_tokens=False)[0]

        # Tính toán score
        log_p_yes = logprobs[yes_id].item()
        log_p_no = logprobs[no_id].item()
        
        selection_score = log_p_yes - log_p_no
        return selection_score

    def Agent_2(self, results: List[str], chunks: List[str], question: str, n: float = 0.5) -> List[str]:
        scores = []
        for result, chunk in zip(results, chunks):
            # Sửa answer -> result ở đây
            prompt = f"""You are evaluating whether a document is useful for answering a question.

Context:
{chunk}

Question:
{question}

Task:
Does this context contain information relevant to answer the question?

Answer ONLY:
Yes or No"""

            score = self.calculate_main_rag_score(prompt)
            scores.append(score)
        
        scores = np.array(scores)
        mu = np.mean(scores)
        sigma = np.std(scores)
        
        # Công thức Adaptive Threshold
        threshold = mu - n * sigma
        
        # Debug một chút để theo dõi cho sướng
        # print(f"Scores: {scores}, Threshold: {threshold}")

        filtered_chunks = [
            chunk for i, chunk in enumerate(chunks) 
            if scores[i] >= threshold
        ]
        
        if not filtered_chunks and len(chunks) > 0:
            best_idx = np.argmax(scores)
            filtered_chunks = [chunks[best_idx]]
            
        return filtered_chunks

    def Agent_3(self, question, chunks: List[str]) -> str:
        # Nếu không có chunk nào (phòng hờ), trả về thông báo
        if not chunks:
            return "I cannot find enough information to answer this question."
            
        combined_context = "\n\n".join(chunks) # Dùng xuống dòng để model dễ phân biệt các chunk
        prompt = f"""
Answer the question using the provided context.

Format (STRICT):
Final answer: <answer>

Example:
Context:
[Title page: France] France is a country in Europe. Its capital city is Paris.
Question: What is the capital of France?
Final answer: Paris

Now answer:

Context:
{combined_context}

Question:
{question}

Final answer:
"""
        final_answer = self.model.generate(prompt)['response']
        return final_answer
    
    def inference(self, question, qid):

        self.tools.set_qid(qid)
        obs = self.context_decomposition(question, self.n_chunk, self.overlap_chars)
        results = self.Agent_1(question, obs)
        filtered_chunks = self.Agent_2(results, obs, question, self.n)
        final_answer = self.Agent_3(question, filtered_chunks)

        step3 = {
            "final": final_answer,
            "Final": parse_final_answer(final_answer)  # 👈 quan trọng
        }

        return {
            "step1_agent1": {
                "outputs": results
            },
            "step2_agent2": {
                "raw_chunks": obs,
                "filtered_chunks": filtered_chunks
            },
            "step3_agent3": step3
        }