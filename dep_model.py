from __future__ import absolute_import, division, print_function

import copy
import math
import random as rd

import numpy as np
import torch
from torch import nn, tensor, Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import (
    BertTokenizer, BertModel,
    LlamaTokenizer, LlamaTokenizerFast, LlamaModel, 
    MistralModel,
    Qwen2Tokenizer, Qwen3Model, 
    GPT2Tokenizer, OPTModel
)
import json
import os
import re
import subprocess
import unicodedata
from evaluation_utils import eisner
from dataclasses import dataclass, field, fields
import logging
from typing import List, Dict, Tuple, Union

def check_model_type_in(model_name: str, candidates: Union[str, List[Union[str, re.Pattern]]]):
    if isinstance(candidates, str):
        candidates = [candidates]
    
    for each in candidates:
        if isinstance(each, str) and each in model_name:
            return True
        if isinstance(each, re.Pattern) and re.search(each, model_name):
            return True
    
    return False

def infer_model_type_from_path(model_path: str):
    if check_model_type_in(model_path, ['ELM', re.compile(r'[Ll]lama|vicuna')]):
        tokenizer_cls = LlamaTokenizer
        if 'ELM' in model_path:
            raise NotImplementedError(f"OpenELM is not supported now!")
        elif re.search(re.compile(r'[Ll]lama|vicuna'), model_path):
            model_cls = LlamaModel
        if 'Meta' in model_path:
            tokenizer_cls = LlamaTokenizerFast
    elif 'Mistral' in model_path:
        tokenizer_cls = LlamaTokenizer
        model_cls = MistralModel
    elif 'Qwen3' in model_path:
        tokenizer_cls = Qwen2Tokenizer
        model_cls = Qwen3Model
    elif 'opt' in model_path:
        tokenizer_cls = GPT2Tokenizer
        model_cls = OPTModel
    else:
        raise NotImplementedError(f'error, cannot infer model type from `{model_path}`')
    
    return tokenizer_cls, model_cls

def ispunct(token):
    return all(unicodedata.category(char).startswith('P')
               for char in token)


    

@dataclass
class Hparam:
    max_seq_length: int = field(default=300, metadata={'help':  
            "The maximum total input sequence length after WordPiece tokenization. "
            "Sequences longer than this will be truncated, and sequences shorter "
            "than this will be padded."}
        )
    use_bert: bool = field(default=False, metadata={'help': "Whether to use BERT."})
    use_llm: bool = field(default=False, metadata={'help': "Whether to use LLMs (Gemma, open-llama, OpenELM, OPT, etc)."}) 
    do_lower_case: bool = field(default=False, metadata={'help': "Set this flag if you are using an uncased model."})

    def __getitem__(self, key):
        if key in vars(self):
            return vars(self)[key]
    


class InputExample(object):

    def __init__(self, guid, text_a, text_b=None, head=None, label=None, pos=None):

        self.guid = guid
        self.text_a = text_a
        self.text_b = text_b
        self.head = head
        self.label = label
        self.pos = pos
    
    def __repr__(self) -> str:
        return \
"""
class InputExample {{
    guid = {guid};
    text_a = {text_a};
    text_b = {text_b};
    head = {head};
    label = {label};
    pos = {pos};
}}""".format(**vars(self))


class InputFeatures(object):
    """A single set of features of data."""

    def __init__(self, input_ids, input_mask, segment_ids, head_idx, label_id, valid_ids=None,
                 label_mask=None, eval_mask=None,
                 word_ids=None, pos_ids=None):
        self.input_ids = input_ids
        self.input_mask = input_mask
        self.segment_ids = segment_ids
        self.head_idx = head_idx
        self.label_id = label_id
        self.valid_ids = valid_ids
        self.label_mask = label_mask
        self.eval_mask = eval_mask

        self.word_ids = word_ids
        self.pos_ids = pos_ids

"""
If you want to add support for new model:
1. In `infer_model_type_by_path`, specify corresponding entries model_cls and tokenizer_cls
2. In `initialize_label_map`, specify `labels_to_add`,it usually corresponds to special (start/end) tokens that might occur during tokenization).
3. In `convert_examples_to_features`:
    3.1 Specify blank character for subword correspondance detection
    3.2 Before the last for-iteration extending `features`, specify `start_token` 
        (`start_token` will be added since tokens derived by `tokenizer.tokenize` don't add special tokens)
"""     

class DependencyParser(nn.Module):
    def __init__(
        self, 
        labelmap: Dict[str, int],
        hpara: Hparam, 
        model_path: str, 
        word2id: Dict[str, int] = None, 
        pos2id: Dict[str, int] = None, 
        from_pretrained: bool = True, 
        model_dtype: Union[torch.dtype, str] = torch.bfloat16,
        device_to_place: Union[str, int] = None,
        logger: logging.Logger = None
    ):
        super().__init__()
        self.model_path = model_path
        self.labelmap = labelmap
        self.hpara = hpara
        self.num_labels = len(self.labelmap) + 1 # 
        self.arc_criterion = nn.CrossEntropyLoss(ignore_index=-1)
        self.rel_criterion = nn.CrossEntropyLoss(ignore_index=0)
        self.logger = logger

        self.tokenizer = None
        self.bert = None
        self.llm = None

        if self.hpara.use_bert:
            self.tokenizer = BertTokenizer.from_pretrained(model_path, do_lower_case=self.hpara.do_lower_case)
            assert from_pretrained, f"`from_pretrained` must be `True`"
            self.log(f'initializing pre-trained BERT from `{model_path}`')
            self.bert = BertModel.from_pretrained(model_path, cache_dir='', device_map='auto' if device_to_place is None else device_to_place, torch_dtype=model_dtype)
            # else:
            #     from moduxxxles import CONFIG_NAME, BertConfig
            #     config_file = os.path.join(model_path, CONFIG_NAME)
            #     config = BertConfig.from_json_file(config_file)
            #     self.bert = BertModel(config)
            self.hidden_size = self.bert.config.hidden_size
            self.dropout = nn.Dropout(self.bert.config.hidden_dropout_prob)
        elif self.hpara.use_llm:
            tokenizer_cls, model_cls = infer_model_type_from_path(model_path)
            self.tokenizer = tokenizer_cls.from_pretrained(model_path)
            if self.tokenizer.pad_token is None:
                self.log(f'setting `pad_token` to `eos_token([{self.tokenizer.eos_token_id}]: {self.tokenizer.eos_token})` because it is null')
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.log(f'initializing pre-trained LLM from `{model_path}`')
            self.llm = model_cls.from_pretrained(model_path, device_map='auto' if device_to_place is None else device_to_place, torch_dtype=model_dtype)
            if hasattr(self.llm, 'base_model'): # use base model
                self.llm = self.llm.base_model
            self.llm_type = self.llm.__class__.__name__
            self.hidden_size = self.llm.config.hidden_size if hasattr(self.llm.config, 'hidden_size') else self.llm.config.model_dim

        else:
            raise ValueError(f"Error, either `use_bert` or `use_llm` must be selected")

    
    def log(self, message, level: int = logging.INFO):
        if self.logger is not None:
            self.logger.log(level, message)



    @property
    def model(self):
        return self.state_dict()


    def load_data(self, data_path, longest_samples_first=False):
        partition = data_path[data_path.rfind('/')+1: data_path.rfind('.')]

        lines = self.readfile(data_path)

        examples = self.process_data(lines, partition)

        if longest_samples_first:
            examples.sort(key=lambda example: len(example.text_a.split()), reverse=True)
            examples_longest = examples[:10]
            examples_rest = examples[10:]
            rd.shuffle(examples_rest)
            examples = examples_longest + examples_rest

        return examples

    @staticmethod
    def process_data(lines, flag):
        """
        Convert the `lines` (consisting of `sentence, head, label, pos`) to a list of `InputExample`s
        """
        data = []
        for sentence, head, label, pos in lines:
            data.append((sentence, head, label, pos))
        examples = []
        for i, (sentence, head, label, pos) in enumerate(data):
            guid = "%s-%s" % (flag, i)
            text_a = ' '.join(sentence)
            text_b = None
            label = label
            examples.append(InputExample(guid=guid, text_a=text_a, text_b=text_b, head=head,
                                         label=label, pos=pos))
        return examples

    def get_loss(self, arc_scores, rel_scores, arcs, rels, mask):
        arc_scores, arcs = arc_scores[mask], arcs[mask]
        rel_scores, rels = rel_scores[mask], rels[mask]
        rel_scores = rel_scores[torch.arange(len(arcs)), arcs]
        arc_loss = self.arc_criterion(arc_scores, arcs)
        rel_loss = self.rel_criterion(rel_scores, rels)
        loss = arc_loss + rel_loss

        return loss

    @staticmethod
    def decode(arc_scores, rel_scores, mask):
        arc_preds = eisner(arc_scores, mask)
        rel_preds = rel_scores.argmax(-1)
        rel_preds = rel_preds.gather(-1, arc_preds.unsqueeze(-1)).squeeze(-1)

        return arc_preds, rel_preds

    def convert_examples_to_features(self, examples: List[InputExample]):
        """convert a batch of InputExamples to a batch of InputFeatures"""

        features = []

        length_list = []  # length of tokenized sentences
        tokens_list = []  # tokenized sentences
        head_idx_list = []# head of each word
        labels_list = []
        valid_list = []
        label_mask_list = []
        punctuation_idx_list = []

        pos_list = []

        for (ex_index, example) in enumerate(examples):
            textlist = example.text_a.split(' ')
            labellist = example.label
            head_list = example.head
            tokens = []
            head_idx = []
            labels = []
            valid = []
            label_mask = []

            punctuation_idx = []

            poslist = example.pos

            if len(textlist) > self.hpara.max_seq_length - 2: # truncation by #words (not #subword-tokens)
                textlist = textlist[:self.hpara.max_seq_length - 2]
                labellist = labellist[:self.hpara.max_seq_length - 2]
                head_list = head_list[:self.hpara.max_seq_length - 2]
                poslist = poslist[:self.hpara.max_seq_length - 2]

            if self.hpara.use_llm:
                if re.search(r'Gemma|ELM|Llama|Mistral', self.llm_type):
                    if 'Meta' in self.model_path:
                        blank = 'Ġ'
                    else:
                        blank = chr(0x2581)
                else: # opt, qwen
                    blank = 'Ġ'
                sentence = ''
                for i, word in enumerate(textlist):
                    if ispunct(word):
                        if i >= 1 and (ispunct(textlist[i - 1][-1]) or textlist[i - 1][-1] in ['²', '$']): 
                            sentence += f' {word}'# prevent two consequent puncts be tokenized into one subword, e.g. the u.s., -> ['_the', '_u', '.', 's', '.,']
                        else:
                            sentence += word
                        punctuation_idx.append(i + 1) # i + 1 because `<bos>` will be added before tokens
                    else:
                        sentence += f' {word}'

                tokens = self.tokenizer.tokenize(sentence)
                word_ptr = 0
                char_ptr = 0
                # specifically dealing with french `œ` character
                # if re.search(r'<0x[A-Z0-9]+>', ''.join(tokens)):
                    # replace_map = json.load(open('./fr_replace_map.json'))
                    # for idx, word in enumerate(textlist):
                    #     for original_char, replaced_char in replace_map.items():
                    #         if original_char in word:
                    #             textlist[idx] = word.replace(original_char, replaced_char)

                unicode_bytevalues = []
                # This is for the case that LlamaTokenizer tokenize Unicode characters into angle-seperated byte values
                for idx, token in enumerate(tokens): 
                    token_wo_blank = token.replace(blank, '')
                    if re.match(r'<0x[A-Z0-9]+>', token_wo_blank):
                        unicode_bytevalues.append(re.search(r'<0x([A-Z0-9]+)>', token_wo_blank).group(1))
                        if (idx + 1) < len(tokens) and re.match(r'<0x[A-Z0-9]+>', tokens[idx + 1]): # 
                            valid.append(0)
                            continue
                        else: # if this is the last unicode special token
                            token_wo_blank = bytes([int(each, base=16) for each in unicode_bytevalues]).decode('utf-8')
                            unicode_bytevalues = []


                    if textlist[word_ptr][char_ptr: char_ptr + len(token_wo_blank)] == token_wo_blank:
                        if char_ptr + len(token_wo_blank) == len(textlist[word_ptr]): # end of subword
                            valid.append(1)
                            head_idx.append(head_list[word_ptr])
                            labels.append(labellist[word_ptr])
                            label_mask.append(1)
                            word_ptr += 1
                            char_ptr = 0
                        else: # not the end of subword
                            valid.append(0)
                            char_ptr += len(token_wo_blank)
                    
                    else:
                        # if re.match(r'<0x[A-Z0-9]+>', token_wo_blank):
                        #     if (idx + 2) == len(tokens) or re.match(f'^[{blank},)].*$', tokens[idx + 1]):
                        #         # next token is the end, or next tokens starts with 0x2581 or punctuation
                        #         valid.append(1)
                        #         head_idx.append(head_list[word_ptr])
                        #         labels.append(labellist[word_ptr])
                        #         label_mask.append(1)
                        #         word_ptr += 1
                        #         char_ptr = 0
                        #     else:
                        #         valid.append(0)
                        #         if not re.match(r'<0x[A-Z0-9]+>', tokens[idx + 1]):
                        #             char_ptr += 1
                        
                        # else:
                        raise ValueError(f'{token =}, {tokens =}, {textlist =}')
            # end `if self.hpara.use_llm`
            else:
                for i, word in enumerate(textlist):
                    if ispunct(word):
                        punctuation_idx.append(i+1)
                    # if self.hparam['use_llm']:
                    #     subtokens = self.tokenizer.tokenize(f'<bos> {word}')
                    #     if subtokens[0] == '<bos>' and subtokens[1].replace(chr(0x2581, '')) in word, f'word: {word}'
                    #         raise UserWarning(f'error while word {word}, subtokens: {subtokens}')
                    
                    # else:
                    subtokens = self.tokenizer.tokenize(word)
                    tokens.extend(subtokens)
                    label_1 = labellist[i]
                    for m in range(len(subtokens)):
                        # if (self.hpara.use_bert and m == 0) or (self.hpara.use_llm and m == len(subtokens) - 1):
                        if m == 0:
                            valid.append(1)
                            head_idx.append(head_list[i])
                            labels.append(label_1)
                            label_mask.append(1)
                        else:
                            valid.append(0)
            # end if model is BERT

            length_list.append(len(tokens))
            tokens_list.append(tokens)
            assert head_idx == head_list, f'{head_idx = } != {head_list = }'
            head_idx_list.append(head_idx)
            assert labels == labellist, f'{labels = } != {labellist = }'
            labels_list.append(labels)
            valid_list.append(valid)
            label_mask_list.append(label_mask)
            punctuation_idx_list.append(punctuation_idx)

            pos_list.append(poslist)
        # end for example in examples

        label_len_list = [len(label) for label in labels_list]
        seq_pad_length = max(length_list) + (1 if self.hpara.use_llm else 2) # BERT has [CLS] and [SEP] while llm don't add eos tokens by default
        label_pad_length = max(label_len_list) + 1 # only start tokens correspond to a label

        if self.llm is not None:
            if 'Meta' in self.model_path:
                start_token = "<|begin_of_text|>"
            elif 'OPT' in self.llm_type:
                start_token = "</s>"
            elif 'Gemma' in self.llm_type:
                start_token = "<bos>"
            elif re.search(r'Llama|ELM|Mistral', self.llm_type):
                start_token = "<s>"
            elif re.search(r'Qwen', self.llm_type):
                start_token = "Ġ"
            else:
                raise ValueError(f'LLM type `{self.llm_type}` not supported')

        else:
            start_token = "[CLS]"

        for indx, (example, tokens, head_idxs, labels, valid, label_mask, punctuation_idx, pos) in \
                enumerate(zip(examples, tokens_list, head_idx_list,
                              labels_list, valid_list, label_mask_list, punctuation_idx_list, pos_list)):

            ntokens = []
            segment_ids = []
            label_ids = []
            head_idx = []

            ntokens.append(start_token)
            segment_ids.append(0)

            valid.insert(0, 1)
            label_mask.insert(0, 1)
            head_idx.append(-1)
            label_ids.append(self.labelmap[start_token])
            for i, token in enumerate(tokens):
                ntokens.append(token)
                segment_ids.append(0)
            for i in range(len(labels)):
                if labels[i] in self.labelmap:
                    label_ids.append(self.labelmap[labels[i]])
                else:
                    label_ids.append(self.labelmap['<UNK>'])
                head_idx.append(head_idxs[i])

            if self.bert is not None:
                ntokens.append("[SEP]")
                segment_ids.append(0)
                valid.append(1)

            input_ids = self.tokenizer.convert_tokens_to_ids(ntokens)
            input_mask = [1] * len(input_ids)
            if 'Qwen' in self.llm_type: # Qwen2Tokenizer doesn't have start token, I manually added a 'Ġ' to keep `head_idx` consistent, so it must be masked
                input_mask[0] = 0
            while len(input_ids) < seq_pad_length:
                # pad `input_ids`, `input_mask`, and `segment_ids` with 0, pad `valid` with 1
                input_ids.append(self.tokenizer.pad_token_id)
                input_mask.append(0)
                segment_ids.append(0)
                valid.append(1)
            while len(label_ids) < label_pad_length:
                head_idx.append(-1)
                label_ids.append(0)
                label_mask.append(0)

            eval_mask = copy.deepcopy(label_mask)
            eval_mask[0] = 0
            # ignore all punctuation if not specified
            for idx in punctuation_idx:
                if idx < label_pad_length:
                    eval_mask[idx] = 0

            pos_ids = None

            word_ids = None

            assert len(input_ids) == seq_pad_length
            assert len(input_mask) == seq_pad_length
            assert len(segment_ids) == seq_pad_length
            assert len(valid) == seq_pad_length

            assert len(label_ids) == label_pad_length
            assert len(head_idx) == label_pad_length
            assert len(label_mask) == label_pad_length
            assert len(eval_mask) == label_pad_length


            # if sum(label_mask) != sum(valid):
            #     breakpoint()
            features.append(
                InputFeatures(input_ids=input_ids,
                              input_mask=input_mask,
                              segment_ids=segment_ids,
                              head_idx=head_idx,
                              label_id=label_ids,
                              valid_ids=valid, 
                              # valid_ids means which tokens are start/end of subtokens #
                              # (in order to make subword-tokenized tokens(input_ids) match label_ids)
                              label_mask=label_mask,
                              # label_mask means after padding, which `label_id`s are real `label_id`s (not pad ids)
                              # and it will be used to calculate loss
                              eval_mask=eval_mask,
                              # eval_mask are similar to label_mask except:
                              # 1. the first token ([CLS] for BERT or <bos> for Gemma) is set to 0
                              # 2. all punctuaion token are set to 0
                              word_ids=word_ids,
                              pos_ids=pos_ids,
                              ))
        return features

    def feature2input(self, device, features: List[InputFeatures]):
        """
        convert an Inputfeatures instance to tensors, return in tuples, and move to device
        """
        # try:
        all_input_ids = torch.tensor([f.input_ids for f in features], dtype=torch.long)
        # except TypeError as e:
        #     print(features[0].input_ids)
        #     raise e

        all_input_mask = torch.tensor([f.input_mask for f in features], dtype=torch.long)
        all_segment_ids = torch.tensor([f.segment_ids for f in features], dtype=torch.long)
        all_head_idx = torch.tensor([f.head_idx for f in features], dtype=torch.long)
        all_label_ids = torch.tensor([f.label_id for f in features], dtype=torch.long)
        all_valid_ids = torch.tensor([f.valid_ids for f in features], dtype=torch.long)
        all_lmask_ids = torch.tensor([f.label_mask for f in features], dtype=torch.bool)
        all_eval_mask_ids = torch.tensor([f.eval_mask for f in features], dtype=torch.bool)
        input_ids = all_input_ids.to(device)
        input_mask = all_input_mask.to(device)
        segment_ids = all_segment_ids.to(device)
        head_idx = all_head_idx.to(device)
        label_ids = all_label_ids.to(device)
        valid_ids = all_valid_ids.to(device)
        l_mask = all_lmask_ids.to(device)
        eval_mask = all_eval_mask_ids.to(device)

        ngram_ids, ngram_positions, pos_ids, word_ids = None, None, None, None

        return input_ids, input_mask, l_mask, eval_mask, head_idx, label_ids, \
               word_ids, pos_ids, \
               ngram_ids, ngram_positions, segment_ids, valid_ids

    @staticmethod
    def readfile(filename) -> List[Tuple[List[str], List[int], List[str], List[str]]]:
        """
        read the CoNLL-u form dataset file and return instances in the form of tuples
        Returns:
            Tuples of [sentence, head_indices, labels, POS]
        """
        data = []
        sentence = []
        head = []
        label = []
        pos = []

        with open(filename, 'r', encoding='utf8') as f:
            lines = f.readlines()
            for lineno, line in enumerate(lines):
                line = line.strip()
                if line == '':
                    if len(sentence) > 0:
                        data.append((sentence, head, label, pos))
                        sentence = []
                        head = []
                        label = []
                        pos = []
                    continue
                splits = line.split('\t')
                sentence.append(splits[1])
                pos.append(splits[3])
                if not splits[6].isdigit():
                    print(f'=== line {line} ===')
                    breakpoint()
                head.append(int(splits[6]))
                label.append(splits[7])
            if len(sentence) > 0:
                data.append((sentence, head, label, pos))
        return data

    @staticmethod
    def initialize_label_map(train_data_path: str, pretrained_model_name: str = 'open_llama_7b'):
        def get_labels(train_data_path, labels_to_add: List[str] = ['[CLS]', '[SEP]']):
            labels = ['<UNK>']
            with open(train_data_path, 'r', encoding='utf8') as f:
                lines = f.readlines()
                for line in lines:
                    line = line.strip()
                    if len(line) == 0:
                        continue
                    components = line.split('\t')
                    label = components[7]
                    if label not in labels:
                        labels.append(label)

            labels.extend(labels_to_add)
            return labels

        if 'opt' in pretrained_model_name:
            labels_to_add = ['</s>']
        elif 'gemma' in pretrained_model_name:
            labels_to_add = ['<bos>']
        elif 'bert' in pretrained_model_name:
            labels_to_add = ['[CLS]', '[SEP]']
        elif re.search(r'ELM|llama|vicuna|Mistral', pretrained_model_name):
            labels_to_add = ['<s>']
        elif 'Meta' in pretrained_model_name:
            labels_to_add = ['<|begin_of_text|>']
        elif 'Qwen3' in pretrained_model_name:
            labels_to_add = ['Ġ']
        else:
            raise ValueError(f'cannot inference model type from `{pretrained_model_name}`')
        label_list = get_labels(train_data_path, labels_to_add=labels_to_add)
        logging.info('# of tag types in train: %d: ' % (len(label_list) - 3))
        logging.info(f"dep tags: {', '.join(label_list[:5])}, ... , {', '.join(label_list[-5:])}")
        return {label: i for i, label in enumerate(label_list, 1)}