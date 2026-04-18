from utils.parse import parse_final_answer

prompts = """Answer the following question.
Let's think step by step.

Example: 
Question: What is the capital of France?
Response: To find the capital of France, we need to identify the country first, which is France. The capital city of France is Paris.
Final answer: Paris

Question: {question}
Final answer:
"""

class CoT:
    def __init__(self, model):
        self.model = model
        self.name = "CoT"

    def inference(self, question):
        prompt = prompts.format(question=question)
        output = self.model.generate(prompt)['response']
        answer = parse_final_answer(output)
        
        return {
            "0": {  # Step ID (có thể đổi thành 1, hoặc step counter)
                "Method": self.name,
                "Full Response": output,
                "Final": answer
            }
        }