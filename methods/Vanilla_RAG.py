from utils.parse import parse_final_answer
from methods.Tools import Tools

prompts = """Answer the question using the provided context. 

Example:
Question: What is the capital of France?
context: [Title page: France] France is a country in Europe. Its capital city is Paris.
Final answer: Paris

Question: {question}
Context: {context}
Final answer:
"""

class Vanilla_RAG:
    def __init__(self, model):
        self.model = model
        self.tools = Tools()
        self.name = "Vanilla_RAG"

    def inference(self, question, qid):
        self.tools.set_qid(qid)

        obs = self.tools.direct_context_retrieval(question)
        context = "\n".join(obs) if isinstance(obs, list) else str(obs)

        prompt = prompts.format(question=question, context=context)
        output = self.model.generate(prompt)['response']
        answer = parse_final_answer(output)
        
        return {
            "0": {
                "Method": "Vanilla_RAG",
                "Full Response": output,
                "Final": answer
            }
        }