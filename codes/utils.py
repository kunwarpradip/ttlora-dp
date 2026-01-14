

import os
import sys
import time
import gc
import random

from datetime import datetime
import pandas as pd
import copy
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
from torch.utils.data import DataLoader, Subset, random_split
from functools import partial
from itertools import chain
from tqdm.auto import tqdm

from datasets import load_dataset, load_from_disk
from datasets import Dataset, ClassLabel, DatasetDict

# import adapters
import tensorly as tl
import torch.nn.init as init
from tensorly.decomposition import tensor_train
import os
from datasets import load_dataset, Dataset, ClassLabel, DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
import pandas as pd
import torch
from functools import partial
import torch.nn as nn
import torch.nn.functional as F 
import math, sys
from collections import defaultdict
import tensorly as tl
import sys
import torch.nn.init as init
from tensorly.decomposition import tensor_train
from functools import partial
import torch.linalg
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    SchedulerType,
    default_data_collator,
    get_scheduler,
    set_seed,
    GPT2LMHeadModel,
    GPT2ForSequenceClassification,
    AutoModelForSequenceClassification,
)
import sys

tl.set_backend('pytorch') #used to set the backend for the tensorly library to PyTorch

def preprocess_data(args, raw_datasets, tokenizer, accelerator, logger):

    column_names = raw_datasets['train'].column_names
    text_column_name = "text" if "text" in column_names else column_names[0]


    def tokenize_function(examples):
        return tokenizer(examples[text_column_name])


    tokenized_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        num_proc=16,
        remove_columns=column_names,
        load_from_cache_file=True,
        desc="Running tokenizer on dataset",
        )

    if args.block_size is None:
        block_size = tokenizer.model_max_length
        if block_size > 1024:
            print(
                f"The tokenizer picked seems to have a very large `model_max_length` ({tokenizer.model_max_length}). "
                "Picking 1024 instead. You can change that default value by passing --block_size xxx."
            )
        block_size = 1024
    else:
        if args.block_size > tokenizer.model_max_length:
            print(
                f"The block_size passed ({args.block_size}) is larger than the maximum length for the model"
                f"({tokenizer.model_max_length}). Using block_size={tokenizer.model_max_length}."
            )
        block_size = min(args.block_size, tokenizer.model_max_length)

    # Main data processing function that will concatenate all texts from our dataset and generate chunks of block_size.
    def group_texts(examples):
        # Concatenate all texts.
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        
        # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
        # customize this part to your needs.
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        # Split by chunks of max_len.
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    lm_datasets = tokenized_datasets.map(
            group_texts,
            batched=True,
            num_proc=16,
            load_from_cache_file=True,
            desc=f"Grouping texts in chunks of {block_size}",
        )
    lm_datasets.set_format(type="torch")

    train_dataset = lm_datasets["train"]
    eval_dataset = lm_datasets["validation"]

    print(f"Original train size = {len(train_dataset)}")
    print(f"eval size = {len(eval_dataset)}")

    return train_dataset, eval_dataset

def load_aux_data(args, train_dataset, data_args, logger, must_exist=False):
    '''
    original train dataset
        - 33.3%: for train dataset
        - 33.3%: for aux dataset
        - 33.3%: for non dataset
    '''
    print(f"Preparing datasets (aux size / train size  = {args.pre_aux_ratio})")
    org_train_len = len(train_dataset)
    len_non = int(org_train_len/3)
    len_train = int(org_train_len/3)
    len_aux = int(args.pre_aux_ratio * len_train)
    len_rest = org_train_len - (len_aux + len_non + len_train)

    print(f"org size = {org_train_len}")
    print(f"aux size = {len_aux}")
    print(f"train size = {len_train}")
    print(f"non size = {len_non}")

    idx_file_name = args.split_dir + '_'.join([args.dataset_name, str(len_train), str(len_aux), str(len_non), str(data_args.data_seed)]) + '.json'
    if os.path.exists(idx_file_name):
        print("Loading existing splits...")
        with open(idx_file_name, 'r') as f:
            idx_dict = json.load(f)
    elif must_exist == False:
        print("Generating new splits...")
        idx_shuffle = list(range(len(train_dataset)))
        random.seed(data_args.data_seed)
        random.shuffle(idx_shuffle)
        idx_dict = {'train': idx_shuffle[:len_train],
                    'aux': idx_shuffle[len_train: len_train+len_aux],
                    'non': idx_shuffle[len_train+len_aux: len_aux + len_non + len_train]}
        with open(idx_file_name, 'w') as f:
           json.dump(idx_dict, f)
    else:
        print(idx_file_name)
        raise ValueError
    
    train_ds = Subset(train_dataset, idx_dict['train'])
    aux_ds = Subset(train_dataset, idx_dict['aux'])
    non_ds = Subset(train_dataset, idx_dict['non'])

    return aux_ds, train_ds, non_ds

def load_new_model_for_sequence_classification_from_local_path(args):
    label_map = {
        "socialiqa": 3, "sick": 3, "cb": 3, "mnli": 3,
        "cosmosqa": 4, "hellaswag": 4,
        "csqa": 5
    }
    num_labels = label_map.get(args.dataset_name, 2)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=num_labels,
        ignore_mismatched_sizes=True
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)

    model_name = args.model_name_or_path.lower()

    if "llama" in model_name:
        # LLaMA-specific setup
        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.eos_token_id = tokenizer.eos_token_id
        model.resize_token_embeddings(len(tokenizer))

    elif "roberta" in model_name:
        # RoBERTa-specific setup
        if model.config.pad_token_id is None:
            if tokenizer.pad_token is None:
                tokenizer.pad_token = "<pad>"
            model.config.pad_token_id = tokenizer.pad_token_id
    else:
        # Generic fallback
        if model.config.pad_token_id is None and hasattr(model.config, "eos_token_id"):
            model.config.pad_token_id = model.config.eos_token_id

    return model, tokenizer

def preprocess_datasets_for_sequence_classification(dataset_name, dataset):
    '''for datasets like winogrande to convert the labels from 1,2 to 0,1'''
    def remap_labels(example):
                label = str(example["label"]).strip()  # Just in case there's whitespace
                if label == "":
                    example["label"] = -1  # or any default value you prefer
                elif label == "neutral" or label == "NEUTRAL":
                    example["label"] = 0
                elif label == "entailment" or label == "ENTAILMENT":
                    example["label"] = 1
                elif label == "contradiction" or label == "CONTRADICTION":
                    example["label"] = 2
                elif label == "A":
                    example["label"] = 0
                elif label == "B":
                    example["label"] = 1
                elif label == "C":
                    example["label"] = 2
                elif label == "D":
                    example["label"] = 3
                elif label == "E":
                    example["label"] = 4
                else:
                    example["label"] = int(label) - 1
                return example
    
    def flatten_choices(example):
        example["choices"] = example["choices"]["text"]
        return example

    '''Convert each row into 4 questions with 0 and 1 as labels, among 4 only 1 answer gets 1 others 3 gets 0 as labels'''
    def flatten_hellaswag_to_binary(dataset):
        all_texts = []
        all_endings = []
        all_labels = []
        for example in dataset:
            if str(example["label"]).strip() == "":
                continue  # skip this example
            try:
                correct_index = int(example["label"])
            except ValueError:
                continue  # Skip non-integer labels

            ctx = f"{example['activity_label']}: {example['ctx_a']} {example['ctx_b']} {example['ctx']}"
            # for j, ending in enumerate(example["endings"]):
            #     all_texts.append(ctx)
            #     all_endings.append(ending)
            #     all_labels.append(1 if j == correct_index else 0)
            all_texts.append(ctx)
            all_endings.append(example["endings"])
            all_labels.append(example["label"])
        return {"text": all_texts, "ending": all_endings, "label": all_labels}
    
    def restructure_endings(example):
                for i, choice in enumerate(example["endings"]):
                    example[f"endings{i}"] = choice
                del example["endings"]
                return example

    def flatten_hellaswag(dataset):
        all_texts = []
        all_endings = []
        all_labels = []
        for j, example in enumerate(dataset):
            ctx = f"{example['activity_label']}: {example['ctx_a']} {example['ctx_b']} {example['ctx']}"
            endings = f"{example['endings0']} {example['endings1']} {example['endings2']} {example['endings3']}"
            all_texts.append(ctx)
            all_endings.append(endings)
            all_labels.append(int(example["label"]))
        return {"text": all_texts, "ending":all_endings, "label": all_labels}
    
    def flatten_cosmosqa(dataset):
        all_context_questions = []
        all_answers = []
        all_labels = []
        for j, example in enumerate(dataset):
            context_question = f"{example['context']} {example['question']}"
            answers = f"option0: {example['answer0']}, option1: {example['answer1']}, option2: {example['answer2']}, option3: {example['answer3']}"
            all_context_questions.append(context_question)
            all_answers.append(answers)
            all_labels.append(int(example["label"]))
        return {"context_question": all_context_questions, "answers": all_answers, "label": all_labels}
    
    def flatten_socialiqa(dataset):
        all_context_questions = []
        all_answers = []
        all_labels = []
        for j, example in enumerate(dataset):
            context_question = f"{example['context']} {example['question']}"
            answers = f"option0: {example['answerA']}, option1: {example['answerB']}, option2: {example['answerC']}"
            all_context_questions.append(context_question)
            all_answers.append(answers)
            all_labels.append(int(example["label"]))
        return {"context_question": all_context_questions, "answers": all_answers, "label": all_labels}

    def restructure_choices(example):
            for i, choice in enumerate(example["choices"]):
                example[f"choice{i}"] = choice
            del example["choices"]
            return example

    def flatten_scitail(dataset):
        all_sentence1 = []
        all_sentence2 = []
        all_labels = []
        for j, example in enumerate(dataset):
            sentence1 = f"{example['sentence1_binary_parse']} {example['sentence1_parse']}  {example['sentence1']}"
            sentence2 = f"{example['sentence2_parse']} {example['sentence2']}"
            all_sentence1.append(sentence1)
            all_sentence2.append(sentence2)
            all_labels.append(int(example["label"]))
        return {"sentence1": all_sentence1, "sentence2":all_sentence2, "label": all_labels}
    
    def flatten_csqa(dataset):
        all_question = []
        all_choices = []
        all_question_concept = []
        all_labels = []
        for j, example in enumerate(dataset):
            question = f"{example['question']}"
            choices = f"{example['choice0']}, {example['choice1']}, {example['choice2']}, {example['choice3']}, {example['choice4']}"
            question_concept = f"{example['question_concept']}"
            all_question.append(question)
            all_choices.append(choices)
            all_question_concept.append(question_concept)
            all_labels.append(int(example["label"]))
        return {"question": all_question, "question_concept":all_question_concept, "choices": all_choices, "label": all_labels}
    
    '''change answer column into label column and labels as 0,1 instead of 1,2 for consistency'''
    if "winogrande" in dataset_name:
        dataset = dataset.rename_column("answer", "label")
        dataset = dataset.map(remap_labels)
    if "hellaswag" in dataset_name:
        columns_to_remove = ["ind", "source_id", "split", "split_type"]
        dataset = dataset.remove_columns(columns_to_remove)
        dataset = dataset.map(restructure_endings)
        flattened_train = flatten_hellaswag(dataset["train"])
        flattened_validation = flatten_hellaswag(dataset["validation"])
        '''for binary conversion'''
        # flattened_train = flatten_hellaswag_to_binary(dataset["train"])
        # flattened_validation = flatten_hellaswag_to_binary(dataset["validation"])
        flattened_dataset_train = Dataset.from_pandas(pd.DataFrame(flattened_train))
        flattened_dataset_validation = Dataset.from_pandas(pd.DataFrame(flattened_validation))
        # flattened_dataset_test = Dataset.from_pandas(pd.DataFrame(flattened_test))
        dataset = DatasetDict({
                        "train": flattened_dataset_train,
                        "validation": flattened_dataset_validation,
                        # "test": flattened_dataset_test
                    })
    if "socialiqa" in dataset_name:
        dataset = dataset.map(remap_labels)
        flattened_train = flatten_socialiqa(dataset["train"])
        flattened_validation = flatten_socialiqa(dataset["validation"])
        flattened_dataset_train = Dataset.from_pandas(pd.DataFrame(flattened_train))
        flattened_dataset_validation = Dataset.from_pandas(pd.DataFrame(flattened_validation))
        dataset = DatasetDict({
                        "train": flattened_dataset_train,
                        "validation": flattened_dataset_validation,
                        # "test": flattened_dataset_test
                    })
    if "cosmosqa" in dataset_name:
        flattened_train = flatten_cosmosqa(dataset["train"])
        flattened_validation = flatten_cosmosqa(dataset["validation"])
        flattened_dataset_train = Dataset.from_pandas(pd.DataFrame(flattened_train))
        flattened_dataset_validation = Dataset.from_pandas(pd.DataFrame(flattened_validation))
        dataset = DatasetDict({
                        "train": flattened_dataset_train,
                        "validation": flattened_dataset_validation,
                        # "test": flattened_dataset_test
                    })
    if "scitail" in dataset_name:
        columns_to_remove = ["annotator_labels"]
        dataset = dataset.remove_columns(columns_to_remove)
        dataset = dataset.rename_column("gold_label", "label")
        dataset = dataset.map(remap_labels)
        flattened_train = flatten_scitail(dataset["train"])
        flattened_validation = flatten_scitail(dataset["validation"])
        flattened_dataset_train = Dataset.from_pandas(pd.DataFrame(flattened_train))
        flattened_dataset_validation = Dataset.from_pandas(pd.DataFrame(flattened_validation))
        dataset = DatasetDict({
                        "train": flattened_dataset_train,
                        "validation": flattened_dataset_validation,
                        # "test": flattened_dataset_test
                    })
    if "csqa" in dataset_name:
        dataset = dataset.rename_column("answerKey", "label")
        dataset = dataset.map(remap_labels)
        dataset = dataset.map(flatten_choices)
        dataset = dataset.map(restructure_choices)
        flattened_train = flatten_csqa(dataset["train"])
        flattened_validation = flatten_csqa(dataset["validation"])
        flattened_dataset_train = Dataset.from_pandas(pd.DataFrame(flattened_train))
        flattened_dataset_validation = Dataset.from_pandas(pd.DataFrame(flattened_validation))
        dataset = DatasetDict({
                        "train": flattened_dataset_train,
                        "validation": flattened_dataset_validation,
                        # "test": flattened_dataset_test
                    })
    if dataset_name == "cb":
        columns_to_remove = ['idx', 'template_name', 'template', 'rendered_input', 'rendered_output']
        dataset = dataset.remove_columns(columns_to_remove)

    if dataset_name == "sick":
        columns_to_remove = ['pair_ID', 'relatedness_score', 'entailment_AB', 'entailment_BA', 'sentence_A_original', 'sentence_B_original', 'sentence_A_dataset', 'sentence_B_dataset', 'SemEval_set']
        dataset = dataset.remove_columns(columns_to_remove)
        dataset = dataset.rename_column("entailment_label", "label")
        dataset = dataset.map(remap_labels)

    if dataset_name == "boolq":
        dataset = dataset.rename_column("answer", "label")
        df_train = dataset["train"].to_pandas()
        df_validation = dataset["validation"].to_pandas()
        df_train["label"] = df_train["label"].astype(int)
        df_validation["label"] = df_validation["label"].astype(int)
        train_dataset = Dataset.from_pandas(df_train)
        validation_dataset = Dataset.from_pandas(df_validation)
        dataset = DatasetDict({"train": train_dataset, "validation":validation_dataset})
    return dataset

def load_dataset_(data_name):
    path = "datasets"
    data_path = os.path.join(path, data_name)
    dataset = load_dataset(data_path)
    return dataset

def get_tokenizer_for_sequence_classification(data_name, dataset, tokenizer, block_size):
    '''Tokenizes the provided dataset and data name using the tokenizer from the specified path'''
    max_context_length = block_size
    def tokenize_text(batch):
        # Truncation true = truncate the tokenized text to max_length
        # Padding true = pad the tokenized text to max_length
        if data_name == "sst2":
            return tokenizer(batch["sentence"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "mrpc":
            return tokenizer(batch["sentence1"], batch['sentence2'], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "cola":
            return tokenizer(batch["sentence"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "qnli":
            return tokenizer(batch["question"], batch['sentence'], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "rte":
            return tokenizer(batch["sentence1"], batch['sentence2'], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "qqp":
            return tokenizer(batch["question1"], batch['question2'], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "imdb":
            return tokenizer(batch["text"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "winogrande_l":
            return tokenizer(batch["sentence"], batch["option1"],batch["option2"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "hellaswag":
            return tokenizer(batch["text"], batch["ending"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "socialiqa" or data_name == "cosmosqa" :
            return tokenizer(batch["context_question"], batch["answers"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if  data_name == "scitail":
            return tokenizer(batch["sentence1"], batch["sentence2"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "csqa":
            return tokenizer(batch["question"], batch["question_concept"], batch["choices"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "cb" or data_name == "mnli":
            return tokenizer(batch["premise"], batch["hypothesis"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if  data_name == "sick":
            return tokenizer(batch["sentence_A"], batch["sentence_B"], add_special_tokens=True, truncation=True, padding="max_length", max_length=max_context_length)
        if data_name == "boolq":
            return tokenizer(batch["question"], batch["passage"],  truncation=True, padding="max_length", max_length=max_context_length)
        
    tokenized = dataset.map(tokenize_text, batched=True, batch_size=None) 
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    return tokenized    

def wrap_model_with_ttcores_contraction(model, config):
    
    ttlora_shape_q = get_ttlora_shape(config["qshape"])
    ttlora_shape_v = get_ttlora_shape(config["vshape"])
    ttlora_rank_q = get_ttlora_rank(int(config["rank"]), ttlora_shape_q)
    ttlora_rank_v = get_ttlora_rank(int(config["rank"]), ttlora_shape_v)
    ttlora_alpha = config["alpha"]
    adapt_on = config["adapt_on"]
    m_factors_q = config["m_factors_q"]
    n_factors_q = config["n_factors_q"]
    m_factors_v = config["m_factors_v"]
    n_factors_v = config["n_factors_v"]

    for param in model.parameters():
        param.requires_grad = False
    
    assign_ttlora_q = partial(TTLoRALinearWrapper_Contraction, alpha=ttlora_alpha)
    assign_ttlora_v = partial(TTLoRALinearWrapper_Contraction, alpha=ttlora_alpha)
    layer_count=0
    if "llama" in config["model_name"]:
        for layer in model.model.layers:
            if adapt_on=="all" or layer_count in adapt_on:
                #2048x2048
                layer.self_attn.q_proj = assign_ttlora_q(layer.self_attn.q_proj,
                                            tt_shape=ttlora_shape_q, 
                                            tt_rank=ttlora_rank_q,
                                            m_factors=m_factors_q,
                                            n_factors=n_factors_q,
                                            device=config["device"],
                                            init_choice=config["core_init_choice"])
                #2048x2048
                layer.self_attn.o_proj = assign_ttlora_q(layer.self_attn.o_proj,
                                            tt_shape=ttlora_shape_q, 
                                            tt_rank=ttlora_rank_q,
                                            m_factors=m_factors_q,
                                            n_factors=n_factors_q,
                                            device=config["device"],
                                            init_choice=config["core_init_choice"])
                #2048x512
                layer.self_attn.v_proj = assign_ttlora_v(layer.self_attn.v_proj,
                                            tt_shape=ttlora_shape_v, 
                                            tt_rank=ttlora_rank_v,
                                            m_factors=m_factors_v,
                                            n_factors=n_factors_v,
                                            device=config["device"],
                                            init_choice=config["core_init_choice"])
                #2048x512
                layer.self_attn.k_proj = assign_ttlora_v(layer.self_attn.k_proj,
                                            tt_shape=ttlora_shape_v, 
                                            tt_rank=ttlora_rank_v,
                                            m_factors=m_factors_v,
                                            n_factors=n_factors_v,
                                            device=config["device"],
                                            init_choice=config["core_init_choice"])
                layer_count+=1
    elif "gpt" in config["model_name"]:
        for block in model.transformer.h:
            # c_attn in GPT-2 is the layer that projects to Q, K, and V
            if adapt_on=="all" or layer_count in adapt_on:
                #equivalent o 768x2304
                block.attn.c_attn = assign_ttlora_q(block.attn.c_attn,
                                                tt_shape=ttlora_shape_q, 
                                                tt_rank=ttlora_rank_q,
                                                m_factors=m_factors_q,
                                                n_factors=n_factors_q,
                                                device=config["device"],
                                                init_choice=config["core_init_choice"])
                #768x768
                block.attn.c_proj = assign_ttlora_q(block.attn.c_proj,
                                                tt_shape=ttlora_shape_v, 
                                                tt_rank=ttlora_rank_v,
                                                m_factors=m_factors_v,
                                                n_factors=n_factors_v,
                                                device=config["device"],
                                                init_choice=config["core_init_choice"])

            layer_count+=1

    elif "roberta" in config["model_name"]:
        for layer in model.roberta.encoder.layer:
            if adapt_on=="all" or layer_count in adapt_on:
                #768x768
                layer.attention.self.query = assign_ttlora_q(layer.attention.self.query,
                                                        tt_shape=ttlora_shape_q, 
                                                        tt_rank=ttlora_rank_q,
                                                        m_factors=m_factors_q,
                                                        n_factors=n_factors_q,
                                                        device=config["device"], 
                                                        init_choice=config["core_init_choice"]) 
                #768x768
                layer.attention.self.value = assign_ttlora_q(layer.attention.self.value,
                                                        tt_shape=ttlora_shape_v, 
                                                        tt_rank=ttlora_rank_v,
                                                        m_factors=m_factors_v,
                                                        n_factors=n_factors_v,
                                                        device=config["device"],
                                                        init_choice=config["core_init_choice"])
                #768x768
                layer.attention.self.key = assign_ttlora_q(layer.attention.self.key,
                                                        tt_shape=ttlora_shape_v, 
                                                        tt_rank=ttlora_rank_v,
                                                        m_factors=m_factors_v,
                                                        n_factors=n_factors_v,
                                                        device=config["device"],
                                                        init_choice=config["core_init_choice"])
                layer_count+=1
    return model

class TTLoRALinearWrapper_Contraction(nn.Module): 
        '''Define cores and the forward pass and makes it ready for training the cores'''
        def __init__(self, module: nn.Module, tt_shape, tt_rank, alpha:int, m_factors, n_factors, device, init_choice):
            super().__init__()
            self.base_module = module
            self.tt_shape = tt_shape
            self.tt_rank = tt_rank
            self.alpha=alpha
            self.m_factors = m_factors
            self.n_factors = n_factors
            self.device = device
            self.init_choice = init_choice
            self.in_features_shape, self.out_features_shape = self.base_module.weight.shape
            # print(self.device)
            if self.init_choice == "direct_init":
                self.tt_cores = self.generate_cores(self.tt_shape, self.tt_rank).to(self.device)  # Change method as needed
                self.tt_cores.requires_grad= True 
                # Make the bias non-trainable
                if self.base_module.bias is not None:
                        self.base_module.bias.requires_grad = False
            
            elif self.init_choice == "init_and_decompose":
                '''Create a torch tensor dummy Weight_delta of shape (in_feature_shape, out_feature_shape) 
                and initialize all 0s'''
                self.Weight_delta=torch.zeros((self.in_features_shape, self.out_features_shape)).to('cuda')
                '''Then allocate random values using gaussian distribution to dummy Weight_delta'''
                self.reset_parameters()
                '''Decompose the dummy Weight_delta to high dimensional tensor based on the TT shapes'''
                self.Weight_TT_dimension = self.reshape_tensor(torch.tensor(self.Weight_delta)).to('cuda')
                '''We have dummy weight decomposed into multiple tensors based on tt_shape
                Now, we create tensor cores as Parameters which are trainable
                Paramerter wraps the tensors into traninable parameters
                ParameterList holds the list of parameters
                TT Cores are initialized using standard normal distribution based on the ttcores shapes'''
                self.tt_cores = nn.ParameterList([nn.Parameter(self.initialize_cores(*shape).to('cuda')) for shape in self.get_ttcores_shapes()])
                '''Using tensor train, decompose into multiple tensors based on the ranks and shapes provided'''
                self.tt_cores_dummy = tensor_train(self.Weight_TT_dimension, self.tt_rank)
                '''Transfer the values of tensor trained ttlora_cores_dummy to ttlora_cores trainable parameters'''
                for i in range(len(self.tt_cores)):
                    self.tt_cores[i].data = torch.tensor(self.tt_cores_dummy[i], dtype=torch.float32).to('cuda')
            
                self.tt_cores.requires_grad= True 
                # Make the bias non-trainable
                if self.base_module.bias is not None:
                        self.base_module.bias.requires_grad = False
            else:
                raise ValueError("Invalid initialization choice")

        def generate_cores(self, shape, rank):
            tt_cores = nn.ParameterList()  # Store TT cores as trainable parameters

            for i in range(len(shape)):
                core_shape = (rank[i], shape[i], rank[i + 1])  # TT core shape
                core = torch.empty(core_shape)  # Create empty tensor
            
                tt_cores.append(nn.Parameter(core))  # Store as a trainable parameter
            
            for i in range(len(tt_cores)):
                    nn.init.kaiming_uniform_(tt_cores[i], a=math.sqrt(8))
                    tt_cores[i].data /= (tt_cores[i].data.norm() + 1e-6)  # Normalize cores

            return tt_cores 
        
        def get_ttcores_shapes(self):
            shapes = []
            ranks = self.tt_rank
            for i in range(len(self.tt_shape)):
                shape = (ranks[i], self.tt_shape[i], ranks[i + 1])
                shapes.append(shape)
            return shapes

        def reshape_tensor(self, tensor):
            return tensor.reshape(*self.tt_shape) ## * unpacks the tt_shape list into individual arguments

        def reset_parameters(self):
            '''Initialize the given tensor with random values from a gaussian distribution'''
            torch.manual_seed(42)
            nn.init.kaiming_uniform_(self.Weight_delta, a=math.sqrt(8))
        
        def reset_parameters(self):
            '''Initialize the given tensor with random values from a gaussian distribution'''
            torch.manual_seed(42)
            nn.init.kaiming_uniform_(self.Weight_delta, a=math.sqrt(8))

        def initialize_cores(self, *shape):
            '''Initialize the given tensor with random values from a standard normal distribution (mean = 0 and std = 1)
            and scaled by a calculated standard deviation'''
            std = 1.0 / math.sqrt(shape[1]) #Standard deviation
            return torch.randn(*shape) * std
            
        def forward(self, x: torch.Tensor) -> torch.Tensor: # x is input used in forward pass at every call of model
            if self.alpha > 0:
                out = tensorized_multiplication(x.to(self.device), 
                                                self.tt_cores, 
                                                m_factors=self.m_factors, 
                                                n_factors=self.n_factors, 
                                                device=self.device) 

                return self.base_module(x.to(self.device)) + out*self.alpha

def tensorized_multiplication(X, tt_cores, m_factors, n_factors, device):
    B = X.size(0)
    S_len = X.size(1)
    
    # Ensure inputs are on the correct device (avoid implicit transfers)
    X = X.to(device, non_blocking=True)
    tt_cores = [core.to(device, non_blocking=True) for core in tt_cores]
    
    # Validate core count
    num_m = len(m_factors)
    num_n = len(n_factors)
    total_cores = num_m + num_n
    
    if len(tt_cores) != total_cores:
        raise ValueError(f'Expected {total_cores} TT-cores, got {len(tt_cores)}')
    
    # 1 & 2) Reshape and add rank dimension efficiently
    # Ensure tensor is contiguous for better memory access patterns
    if not X.is_contiguous():
        X = X.contiguous()
    
    # Combine reshape and unsqueeze in one efficient operation
    shape_x = [B] + [S_len] + m_factors[::-1]
    tt_state = X.view(shape_x).unsqueeze(1)
    
    # 3) Process INPUT factors efficiently
    for i in range(num_m):
        core = tt_cores[i]
        # print(f"core{i} shape:", core.shape)
        # print(f"Input for Core {i} ",tt_state.shape )
        tt_state = torch.einsum('br...m,rmp->bp...', tt_state, core)
        
        
    # 4) Process OUTPUT factors efficiently
    for i in range(num_n):
        core = tt_cores[num_m + i]
        # print(f"core{num_m+i} shape:", core.shape)
        # print(f"Input for Core {num_m+i} ",tt_state.shape )
        tt_state = torch.einsum('br...,rnp->bp...n', tt_state, core)
    
    # 5) Efficiently reshape to final form
    # print("final output shape outside of cores", tt_state.shape)
    Z = tt_state.view(B, S_len, -1)
    # print("Final shape of the Wrapper", Z.shape)
    # sys.exit(1)    
    return Z

def get_ttlora_shape(ttlora_shape_from_config):
    ttlora_shape = ttlora_shape_from_config
    return ttlora_shape

def get_ttlora_rank(r, ttlora_shape):
    ttlora_rank = [1]
    for i in range(len(ttlora_shape)-1):
        ttlora_rank.append(r)
    ttlora_rank.append(1)
    return ttlora_rank

class OldLoRALinearWrapper(nn.Module):
    def __init__(self, base_layer, r, alpha, device):
        super().__init__()
        self.base_layer = base_layer
        out_dim, in_dim = base_layer.weight.shape


        self.lora_A = nn.Linear(in_dim, r, bias=False).to(device)
        self.lora_B = nn.Linear(r, out_dim, bias=False).to(device)

        self.alpha = alpha
        self.scaling = alpha / r

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.base_layer(x) + self.scaling * self.lora_B(self.lora_A(x))


class LoRALinearWrapper(nn.Module):
    """
    Universal LoRA wrapper for Linear or Conv1D layers.
    Uses nn.Linear layers for A and B projections.
    """
    def __init__(self, original_layer, r, alpha, device):
        super().__init__()
        self.original = original_layer
        self.r = r
        self.scaling = alpha / r

        # Handle GPT2 Conv1D and nn.Linear
        if isinstance(original_layer, nn.Linear):
            #for llama and roberta
            in_dim = original_layer.in_features
            out_dim = original_layer.out_features
            
        elif hasattr(original_layer, "weight") and hasattr(original_layer, "bias"):
            # GPT2 Conv1D: weight shape [out_dim, in_dim]
            in_dim = original_layer.weight.shape[0]
            out_dim = original_layer.weight.shape[1]
        else:
            raise TypeError(f"Unsupported layer type: {type(original_layer)}")

        # print(in_dim, out_dim)
        # ---- LoRA layers implemented as Linear ----
        self.lora_A = nn.Linear(in_dim, r, bias=False)
        self.lora_B = nn.Linear(r, out_dim, bias=False)
        # print(self.lora_A, self.lora_B)

        self.reset_parameters()
        # print(self.original)
        # print(in_dim, out_dim)
        # print(self.lora_A, self.lora_B)
        # sys.exit(1)

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        
    def forward(self, x):
        # Forward through original layer
        result = self.original(x)

        # Add LoRA low-rank adaptation
        lora_update = self.lora_B(self.lora_A(x)) * self.scaling
        return result + lora_update

def wrap_model_with_lora(model, config):
    lora_rank = int(config["rank"])
    lora_alpha = config["alpha"]
    adapt_on = config["adapt_on"]

    for param in model.parameters():
        param.requires_grad = False
    
    assign_lora = partial(LoRALinearWrapper,
                          r=lora_rank,
                          alpha=lora_alpha,
                          device=config["device"])
    layer_count=0

    if "llama" in config["model_name"]:
        for layer in model.model.layers:
            if adapt_on=="all" or layer_count in adapt_on:
                #q and o [2048x2048]
                layer.self_attn.q_proj = assign_lora(layer.self_attn.q_proj)
                layer.self_attn.o_proj = assign_lora(layer.self_attn.o_proj)
                #v and k [2048x512]
                layer.self_attn.v_proj = assign_lora(layer.self_attn.v_proj)
                layer.self_attn.k_proj = assign_lora(layer.self_attn.k_proj)

                layer_count+=1

    elif "roberta" in config["model_name"]:
        for layer in model.roberta.encoder.layer:
            if adapt_on=="all" or layer_count in adapt_on:
                layer.attention.self.query = assign_lora(layer.attention.self.query) 
                layer.attention.self.value = assign_lora(layer.attention.self.value)
                layer.attention.self.key = assign_lora(layer.attention.self.key)

                layer_count+=1

    elif "gpt" in config["model_name"]:
        for block in model.transformer.h:
            if adapt_on=="all" or layer_count in adapt_on:
                #c_attn [768x2304]
                block.attn.c_attn = assign_lora(block.attn.c_attn)
                #c_proj [768x768]
                block.attn.c_proj = assign_lora(block.attn.c_proj)
                # rank = 32
                # ttlora_alpha = 16
                # ttlora_shape_q = get_ttlora_shape(config["qshape"])
                # ttlora_rank_q = get_ttlora_rank(rank, ttlora_shape_q)
                # m_factors_q = config["m_factors_q"]
                # n_factors_q = config["n_factors_q"]
                
                # assign_ttlora = partial(TTLoRALinearWrapper_Contraction, alpha=ttlora_alpha)
                # block.attn.c_attn = assign_ttlora(block.attn.c_attn,
                #                             tt_shape=ttlora_shape_q, 
                #                             tt_rank=ttlora_rank_q,
                #                             m_factors=m_factors_q,
                #                             n_factors=n_factors_q,
                #                             device="cuda",
                #                             init_choice=config["core_init_choice"])
                layer_count+=1     
    return model

def count_param(model):
    num_total_params = sum(p.numel() for p in model.parameters())
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if num_total_params == 0:
        percentage_trainable = 0.0
    else:
        percentage_trainable = (num_trainable_params / num_total_params) * 100
    print(f"\n{percentage_trainable:.4f} % trainable params ({num_trainable_params/1e6}M / {num_total_params/1e6}M)")
    return num_trainable_params, num_total_params


def load_model_only(model_name_or_path, tokenizer, logger):
    config = AutoConfig.from_pretrained(model_name_or_path)
    if "gpt" in model_name_or_path:
        model = GPT2LMHeadModel.from_pretrained(
            model_name_or_path,
            from_tf=bool(".ckpt" in model_name_or_path),
            config=config,
        )
    else:
        logger.info("Training new model from scratch")
        model = AutoModelForCausalLM.from_config(config)
    print("len of tokenizer after model initialization",len(tokenizer))
    # model.resize_token_embeddings(len(tokenizer))
    # print("len of tokenizer after resize token embeddings",len(tokenizer))
    return model


def test_step_manual(model, batch, data,args):
    """
    Performs a single test step and returns the number of correct predictions and total samples.
    """
    with torch.no_grad():
        # Pop 'label' for now, we will use it after getting the logits.
        labels = batch.pop('label')
        input_ids = batch.pop('input_ids')
        attention_mask = batch.pop('attention_mask')
        outputs = model(input_ids=input_ids, attention_mask=attention_mask,labels=labels)
        logits = outputs.logits
        # print('logits', logits)
        # print('labels', labels)
        if "gpt" in args.model_name_or_path:
            last_token_logits = logits[:, -1, :] #extract only last token
            predicted_labels = torch.argmax(last_token_logits, 1)
        elif "llama" or 'roberta' in args.model_name_or_path:
            predicted_labels = torch.argmax(logits, dim=1)

    # Manually count correct predictions using the 'labels' variable
    correct_predictions = (predicted_labels == labels).sum().item()
    total_samples = labels.size(0)
    
    return correct_predictions, total_samples

def eval_ppl(
        model,
        args,
        eval_dataloader,
        dataset,
        accelerator=None,):
    model.eval()
    print()
    if accelerator is not None:
        model, eval_dataloader = accelerator.prepare(model, eval_dataloader)

    if 'enron' or 'ptb' in dataset:
        losses = []
        for step, batch in enumerate(eval_dataloader):
            batch = {k: v.to(model.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            with torch.no_grad():
                outputs = model(**batch)
            loss = outputs.loss
            losses.append(loss.repeat(args.attack_per_device_train_batch_size))
        
        losses = torch.cat(losses)
        try:
            perplexity = math.exp(torch.mean(losses))
        except OverflowError:
            perplexity = float("inf")
        return perplexity 
        
    else:
        total_correct = 0
        total_samples = 0
        for step, batch in enumerate(eval_dataloader):
            batch = {k: v.to(model.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            correct, samples = test_step_manual(model, batch, dataset, args)
            total_correct += correct
            total_samples += samples
            
        if total_samples > 0:
            final_accuracy = total_correct / total_samples
        else:
            final_accuracy = 0.0

        return final_accuracy
