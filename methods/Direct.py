from utils.parse import parse_final_answer

prompts = """Answer the following question.

Example:
Question: What is the capital of France?
Final answer: Paris

Question: {question}
Final answer:
"""

class Direct:
    def __init__(self, model):
        self.model = model
        self.name = "Direct"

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
