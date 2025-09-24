from transformers import (
    PreTrainedTokenizer, PreTrainedModel,
    LlamaTokenizer, LlamaTokenizerFast, LlamaForCausalLM, 
    MistralForCausalLM,
    Qwen2Tokenizer, Qwen3ForCausalLM, 
)
from dep_model import DependencyParser, ispunct
from jsonargparse import ArgumentParser
import torch
from torch import Tensor, tensor
from typing import List, Tuple, Union
from tqdm import tqdm, trange
import re
import os.path as osp

def calculate_nll(text: str, tokenizer: PreTrainedTokenizer, model: PreTrainedModel, device: str = 'cuda:0'):
    tokenized = tokenizer(text, return_tensors='pt').to(device)
    return model(**tokenized, labels=tokenized.input_ids).loss

def calculate_next_token_rank(text: str, tokenizer: PreTrainedTokenizer, model: PreTrainedModel, device: str = 'cuda:0', random_tokens: bool = False):
    tokenized = tokenizer(text, return_tensors='pt').to(device)
    if random_tokens:
        tokenized.input_ids = torch.randint_like(tokenized.input_ids, 0, tokenizer.vocab_size)
    res = model(**tokenized, labels=tokenized.input_ids)
    next_token_logits: Tensor = res.logits[0, :-1] # [S - 1, V]
    next_token_indices: Tensor = tokenized.input_ids[0, 1:] # [S - 1]
    predicted_next_tokens = next_token_logits.argsort(dim=-1, descending=True)
    ranks = (predicted_next_tokens == next_token_indices.unsqueeze(-1)).nonzero()
    assert len(ranks) == len(next_token_indices) 
    ranks = ranks[:, -1]
    return ranks.float().mean().item()

def form_sentence(words: List[str]):
    res = ''
    for word in words:
        if ispunct(word) or res == '':
            res += word
        else:
            res += f" {word}"
    
    return res

def check_pattern_in_path(pattern: Union[str, re.Pattern], path):
    for each in pattern:
        if isinstance(each, str) and path.find(each) >= 0:
            return True
        if isinstance(each, re.Pattern) and each.search(path):
            return True
    
    return False

    
@torch.no_grad()
def main(data_path: str, model_path: str, device: str = 'cuda:0', random_tokens: bool = False, output_file: str = './multilingual_avg_rank.csv'):
    if check_pattern_in_path(['open_llama', 'vicuna'], model_path):
        tokenizer_cls, model_cls = LlamaTokenizer, LlamaForCausalLM
    elif 'Meta-Llama' in model_path:
        tokenizer_cls, model_cls = LlamaTokenizerFast, LlamaForCausalLM
    elif 'Mistral' in model_path:
        tokenizer_cls, model_cls = LlamaTokenizer, MistralForCausalLM
    else:
        raise ValueError(f'Error, cannot infer model/tokenizer classes from {model_path}')
    model = model_cls.from_pretrained(model_path, device_map=device, torch_dtype=torch.float16)
    tok = tokenizer_cls.from_pretrained(model_path)
    sentences: List[Tuple[List[str], List[int], List[str], List[str]]] = DependencyParser.readfile(data_path)
    ranks = []
    for sentence_instance in (pbar := tqdm(sentences)):
        words = sentence_instance[0]
        ranks.append(calculate_next_token_rank(form_sentence(words), tok, model, random_tokens=random_tokens))
        pbar.set_postfix({"Last-100 Avg. Rank": torch.tensor(ranks[-100:]).mean().item()})
    
    print('=' * 80)
    print(f'Dataset: {data_path}, Model: {model_path}')
    avg_rank = torch.tensor(ranks).mean().item()
    avg_rank_prop = avg_rank / len(tok) * 100
    print(f'Avg. Rank: {avg_rank:.2f}, Avg. Rank Prop.: {avg_rank_prop:.4f}')
    with open(output_file, 'a+') as f:
        f.write(f"{osp.split(data_path)[1]},{osp.split(model_path)[1]},{avg_rank},{avg_rank_prop}\n")

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('-d', '--data_path', type=str)
    parser.add_argument('-m', '--model_path', type=str)
    parser.add_argument('-r', '--random_tokens', action='store_true')
    args = parser.parse_args()
    main(**args)
        
# LLM language rank