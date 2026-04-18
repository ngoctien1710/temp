from utils.parse import parse_final_answer, parse_thought_action
from methods.Tools import Tools
import re

instruction = """You are an intelligent agent that solves question answering tasks using an iterative process of Thought, Action, and Observation.

At each step, follow this format strictly:

Thought: Summarize ONLY what is explicitly known from the observations. Identify missing information if any. Keep it short (1–2 sentences).
Action: Choose ONE of the following:
1. search_sentences[query]: Use this to retrieve relevant sentences from the context.
2. get_page[title]: Use this ONLY if you are confident about the exact page title.
3. direct_context_retrieval[query]: Use this to retrieve relevant sentences and page content when you need more comprehensive information.
3. Final answer: <answer>: Use this ONLY if you have enough information to answer.

Important rules:
- Do NOT guess or hallucinate.
- Thought must ONLY contain facts from observations. If information is missing, say "Information missing".
- Do NOT include assumptions or external knowledge.
- If the answer is found in the observation, immediately output Final answer.
- NEVER mix actions. Each step must have exactly ONE Action.
- Keep final answers concise (1–3 words).
- Be efficient: avoid unnecessary steps or repeated queries.
"""

examples = """
Example 1:

Question: What is the capital of France?

Thought: Information missing. I need to retrieve the capital of France.
Action: search_sentences[capital of France]

Observation: [Title page: France] France is a country in Europe. Its capital city is Paris.

Thought: The observation states that the capital of France is Paris.
Action: Final answer: Paris

Example 2:

Question: Who wrote the play Romeo and Juliet?

Thought: Information missing. I need to find the author of Romeo and Juliet.
Action: search_sentences[Romeo and Juliet author]

Observation: [Title page: Romeo and Juliet] Romeo and Juliet is a famous play written by William Shakespeare.

Thought: The observation states that the author is William Shakespeare.
Action: Final answer: William Shakespeare

Example 3:

Question: What is the primary mechanism of action of Drug X?

Thought: Information missing. I need to find the primary mechanism of action of Drug X.
Action: direct_context_retrieval[Drug X primary mechanism of action]

Observation: [Title page: Drug X] Drug X is a selective inhibitor... [sentences summary].
--- Full Content of Page: Drug X ---
Drug X works by binding to receptor Y... In clinical trials, the primary mode of action was confirmed as receptor Y binding...

Thought: The observation explicitly states the primary mechanism is receptor Y binding.
Action: Final answer: receptor Y binding
"""

class ReAct:
    def __init__(self, model, max_steps=6):
        self.model = model
        self.name = "ReAct"
        self.thought_actions = []
        self.max_steps = max_steps
        self.tools = Tools()

    def dispatch_tool_call(self, tools_obj, action_str):
        # 1. Dùng re.search thay vì re.match để bốc được tool name và arg 
        # kể cả khi model viết thừa text linh tinh ở đầu hoặc cuối.
        match = re.search(r"(\w+)\[(.*?)\]", action_str)
        
        if not match:
            return "Error: Wrong format. Expected tool_name[argument]"
        
        # 2. Làm sạch tên tool và tham số (loại bỏ khoảng trắng thừa)
        tool_name = match.group(1).strip().lower()
        tool_arg = match.group(2).strip().strip('"').strip("'") # Khử luôn dấu ngoặc kép nếu model lỡ tay thêm vào
        
        # 3. Kiểm tra và thực thi
        if hasattr(tools_obj, tool_name):
            method = getattr(tools_obj, tool_name)
            try:
                observation = method(tool_arg)
                return observation
            except Exception as e:
                # Trả về lỗi thực tế để model có cơ hội nhìn thấy và sửa (nếu max_steps còn)
                return f"Error executing {tool_name}: {str(e)}"
        else:
            return f"Error: Tool '{tool_name}' is not defined in Tools class."

    def thought_action_to_str(self, thought_actions):
        s = ""
        for step in sorted(thought_actions.keys()):
            item = thought_actions[step]
            s += f"Thought: {item['Thought']}\n"
            s += f"Action: {item['Action']}\n"
            if item["Observation"] is not None:
                s += f"Observation: {item['Observation']}\n"
        return s

    def inference(self, question, qid):
        self.tools.set_qid(qid)
        self.thought_actions = {}

        final_answer = None

        for step in range(self.max_steps):
            history_context = self.thought_action_to_str(self.thought_actions)

            prompt = (
                instruction
                + "\n"
                + examples
                + f"\nQuestion: {question}\n"
                + history_context
                
            )
            output = self.model.generate(prompt)['response']
            thought, action = parse_thought_action(output)

            if not thought or not action:
                self.thought_actions[step] = {
                    "Thought": "Parse error",
                    "Action": str(output),
                    "Observation": None,
                    "Final": None
                }
                break

            is_final = "final answer" in action.lower()

            step_data = {
                "Thought": thought.strip(),
                "Action": action.strip(),
                "Observation": None,
                "Final": None
            }

            if is_final:
                final_answer = parse_final_answer(action)
                step_data["Final"] = final_answer
                self.thought_actions[step] = step_data
                break

            # 🔧 gọi tool
            obs = self.dispatch_tool_call(self.tools, action)
            if isinstance(obs, str) and obs.startswith("Error"):
                obs = "No useful information found."

            step_data["Observation"] = obs
            self.thought_actions[step] = step_data

        if final_answer is None:
            self.thought_actions[len(self.thought_actions)] = {
                "Thought": "Failed to reach final answer",
                "Action": "None",
                "Observation": None,
                "Final": "No answer found"
            }

        return self.thought_actions