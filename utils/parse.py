import re

def parse_final_answer(text: str) -> str:
    pattern = r"Final answer:\s*(.*)"
    
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    
    if match:
        return match.group(1).strip()
    return ""

def parse_thought_action(text: str):
    pattern = r"Thought:\s*(.*?)\nAction:\s*(.*)"
    
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        thought = match.group(1).strip()
        action = match.group(2).strip()
        return thought, action
    
    return None, None