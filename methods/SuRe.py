from typing import List
import logging
from methods.Tools import Tools
from utils.parse import parse_final_answer

logger = logging.getLogger(__name__)

class SuRe:
    def __init__(self, model):
        self.model = model  # Đây là con LlamaLLM của ông giáo
        self.tools = Tools()
        self.name = "SuRe"

    def inference(self, question, qid):
        self.tools.set_qid(qid)
        
        # --- PREPARATION ---
        obs = self.tools.direct_context_retrieval(question)

        # --- STEP 1: Candidate Generation ---
        candidate_choices = self._generate_candidate_choices(question, obs)
        
        # --- STEP 2: Conditional Summarization ---
        if len(candidate_choices) > 1:
            current_candidates = candidate_choices[:5]
            summarized_passages = self._summarize_for_candidate(question, obs, current_candidates)
        else:
            current_candidates = candidate_choices
            summarized_passages = [obs]

        # --- STEP 3: Final Selection ---
        final_answer_raw = self._get_final_answer(question, current_candidates, summarized_passages)
        step3_output = parse_final_answer(final_answer_raw)

        # Trình bày format để file main cũ của ông hốt được ngay
        return {
            "step1_init": {
                "outputs": candidate_choices 
            },
            "step2_process": {
                "raw_obs": [obs], 
                "summary": summarized_passages 
            },
            "step3_final": {
                "final" : final_answer_raw,
                "Final": step3_output  # Cứu cánh cho file main của ông đây
            }
        }

    def _generate_candidate_choices(self, query, passages):
        prompt = f"""Below are passages related to a question. Read them and provide at least two potential correct answer candidates. 
Format each answer as: (a) content, (b) content. Each candidate should be at most one sentence.

Passages:
{passages}

Question:
{query}

Candidates:
"""
        # Dùng hàm generate của ông giáo
        response = self.model.generate(prompt)['response']
        
        # Dùng lại các hàm xử lý string của TC-RAG
        divided = self.divide_candidates(response)
        choices = self.handle_except(divided, response)
        return choices

    def _summarize_for_candidate(self, query, passages, choices):
        summarized_passages = []
        choices_text = self.convert_choices_to_texts(choices)
        
        for idx, choice in enumerate(choices):
            prompt = f"""{passages}
Your task is to act as a professional writer. Based on the information provided above, write a high-quality summary paragraph to support the following predicted answer.

Question: {query}
Candidates: {choices_text}
Predicted Answer: ({chr(ord('a')+idx)}) {choice}
Summary:
"""
            summary = self.model.generate(prompt)['response']
            summarized_passages.append(summary)
        return summarized_passages

    def _get_final_answer(self, query, candidate_choices, summarized_passages):
        # 1. Định nghĩa Example (Mồi)
        few_shot_example = """Example:
Context:
[Title page: France] France is a country in Europe. Its capital city is Paris.
Question: What is the capital of France?
Final answer: Paris
"""
        # 2. Xây dựng Context hiện tại từ các bản tóm tắt
        current_context = ""
        for pred_idx, summarized_passage in enumerate(summarized_passages):
            current_context += f"Summary ({chr(ord('a')+pred_idx)}): [{summarized_passage}]\n"

        # 3. Lắp ráp Prompt hoàn chỉnh
        prompt = f"""{few_shot_example}
---
Now, answer the following question based on the summaries provided. 

Context:
{current_context}
Candidate Choices: {self.convert_choices_to_texts(candidate_choices)}

Question: {query}

Final answer:
"""
        # Lưu ý: Tui không ghi "Final answer:" ở cuối prompt này 
        # để model tự học từ Example và tự ghi ra cả cụm đó.
        final_res = self.model.generate(prompt)['response']
        return final_res

    # --- Các hàm Helper giữ nguyên logic của TC-RAG ---
    @staticmethod
    def normalize_answer(s: str):
        s = s.strip()
        if not s: return ""
        chrs = [' ', ',', '.', '(', ')']
        while s and s[0] in chrs: s = s[1:]
        while s and s[-1] in chrs: s = s[:-1]
        return s

    @staticmethod
    def divide_candidates(raw: str):
        res = []
        for i in range(4):
            try:
                symbol = f'({chr(i + ord("a"))})'
                if symbol not in raw: break
                idx = raw.index(symbol)
                # Logic cắt chuỗi giữa các (a), (b), (c)
                if i < 3:
                    next_sym = f'({chr(i + 1 + ord("a"))})'
                    try:
                        idx_next = raw.index(next_sym)
                        res.append(SuRe.normalize_answer(raw[idx + len(symbol):idx_next]))
                    except:
                        res.append(SuRe.normalize_answer(raw[idx + len(symbol):]))
                        break
                else:
                    res.append(SuRe.normalize_answer(raw[idx + len(symbol):]))
            except:
                break
        return res if res else [SuRe.normalize_answer(raw)]

    @staticmethod
    def handle_except(res_candidates, raw_candidates):
        if not res_candidates:
            return [SuRe.normalize_answer(raw_candidates)]
        if len(res_candidates) == 1:
            return [SuRe.normalize_answer(s) for s in res_candidates[0].split(',')]
        return res_candidates

    @staticmethod
    def convert_choices_to_texts(choices):
        return " ".join([f"({chr(ord('a') + i)}) {item}" for i, item in enumerate(choices)])