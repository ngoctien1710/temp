import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")
from transformers.utils import logging
logging.set_verbosity_error()
from utils.seed import set_seed

class LlamaLLM:
    _shared_model = None
    _shared_tokenizer = None
    _global_call_count = 0

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        quantization: bool = True,
        device: str = None,
        **hf_kwargs
    ):
        self.model_name = model_name
        self.quantization = quantization
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hf_kwargs = hf_kwargs
        self.seed = 42

        if LlamaLLM._shared_model is not None:
            self.model = LlamaLLM._shared_model
            self.tokenizer = LlamaLLM._shared_tokenizer
            print("Reusing existing LLM from GPU cache")
        else:
            self._load_model_and_tokenizer()
            LlamaLLM._shared_model = self.model
            LlamaLLM._shared_tokenizer = self.tokenizer

    def _load_model_and_tokenizer(self):
        print(f"Loading {self.model_name} to GPU...")
        quant_config = None
        if self.quantization:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="cuda:0" if self.device == "cuda" else None,
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True,
            **self.hf_kwargs
        )
        self.model.eval()

    def generate(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        top_p: float = 0.9,
        do_sample: bool = False,
        seed: int = 42,
        **gen_kwargs
    ) -> dict:
        self.seed = seed
        set_seed(self.seed)
        messages = [{"role": "user", "content": prompt}]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
            padding=True, 
            truncation=True
        ).to(self.model.device)
        
        attention_mask = (inputs != self.tokenizer.pad_token_id).long()
        LlamaLLM._global_call_count += 1
        
        with torch.no_grad():
            output = self.model.generate(
                inputs,
                attention_mask=attention_mask,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                top_p=top_p,
                do_sample=do_sample,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
                return_dict_in_generate=True,
                **gen_kwargs
            )

        # Decode văn bản
        generated_sequences = output.sequences[0]
        new_tokens = generated_sequences[inputs.shape[-1]:]
        response_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
        return {"response": response_text}

    def get_next_token_logprobs(self, prompt: str) -> dict:
        """
        Thực hiện forward pass và trả về log_softmax của tất cả tokens 
        tại vị trí dự đoán tiếp theo.
        """
        messages = [{"role": "user", "content": prompt}]
        
        # 1. Encode đầu vào
        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True
        ).to(self.model.device)

        LlamaLLM._global_call_count += 1
        
        with torch.no_grad():
            # 2. Forward pass qua model
            outputs = self.model(inputs)
            
            # 3. Lấy logits của token cuối cùng (vị trí tiếp theo sẽ generate)
            # shape: [batch_size, seq_len, vocab_size] -> lấy [0, -1, :]
            next_token_logits = outputs.logits[0, -1, :]
            
            # 4. Chuyển Logits thành Log-Probability bằng LogSoftmax
            next_token_logprobs = torch.log_softmax(next_token_logits, dim=-1)
            
        return {
            "logprobs": next_token_logprobs, # Tensor chứa logprob của cả vocab
            "tokenizer": self.tokenizer      # Trả về luôn tokenizer để file ngoài tiện encode ID
        }

    def get_call_count(self):
        return LlamaLLM._global_call_count

    def reset_call_count(self):
        LlamaLLM._global_call_count = 0

if __name__ == "__main__":
    llm = LlamaLLM()
    prompt = "Who is the author of 'The Changing Scottish Landscape'?"
    
    res = llm.generate(prompt)
    print(f"Response: {res['response']}")