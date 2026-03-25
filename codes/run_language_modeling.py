# coding=utf-8
# Copyright (c) Xuechen Li. All Rights Reserved.
# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Fine-tuning the library models for language modeling on a text file (GPT, GPT-2, CTRL, BERT, RoBERTa, XLNet).
GPT, GPT-2 and CTRL are fine-tuned using a causal language modeling (CLM) loss. BERT and RoBERTa are fine-tuned
using a masked language modeling (MLM) loss. XLNet is fine-tuned using a permutation language modeling (PLM) loss.
"""

import json
import logging
import os
import sys
import math
import torch
import numpy as np
import copy 

from tqdm.auto import tqdm
from collections import deque
from ml_swissknife import utils
from transformers import HfArgumentParser, MODEL_WITH_LM_HEAD_MAPPING, set_seed
from transformers.models.gpt2 import GPT2Tokenizer
from transformers.optimization import get_linear_schedule_with_warmup, get_scheduler

# from torch.optim import Muon
# from torch.optim import Muon
from torch.optim import AdamW
from muon import MuonWithAuxAdam as Muon

from torch.utils.data import DataLoader
from .private_transformers.privacy_engine import PrivacyEngine
from .compiled_args import (AuxiliaryArguments, DataTrainingArguments, ModelArguments, PrivacyArguments,
                            TrainingArguments, PreCuriousAttackArguments)
from .misc import get_all_datasets, get_prompt_dataset
from .trainer import Trainer, priv_measure
from .utils import wrap_model_with_ttcores_contraction, wrap_model_with_lora, load_model_only, count_param, eval_ppl
import random
from transformers import AutoTokenizer, AutoConfig
from accelerate import Accelerator, DistributedType
import csv
import ray
import subprocess
import os
from argparse import ArgumentParser

optimizer_dict = {
    "muon": Muon,
    "adam": AdamW
}


def get_parameters(model, decay, args, lr):

    if args.optimizer == 'moun':
        no_decay = ["bias", "LayerNorm.weight"]

        hidden_weights = [p for p in model.body.parameters() if p.ndim >= 2]
        hidden_gains_biases = [p for p in model.body.parameters() if p.ndim < 2]
        nonhidden_params = [*model.head.parameters(), *model.embed.parameters()]

        adam_params = hidden_gains_biases+nonhidden_params
        param_groups = [
            dict(params=hidden_weights, use_muon=True,
                lr=lr, weight_decay=decay),
            dict(params=[p for n, p in adam_params if not any(nd in n for nd in no_decay)], use_muon=False,
                lr=lr, weight_decay=decay),
            
            dict(params=[p for n, p in adam_params if any(nd in n for nd in no_decay)], use_muon=False,
                lr=lr, weight_decay=0.0),
        ]
        
        return param_groups
    else:
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": decay,
                "lr": lr
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": decay,
                "lr": lr
            },
        ]

    return optimizer_grouped_parameters

logger = logging.getLogger(__name__)

MODEL_CONFIG_CLASSES = list(MODEL_WITH_LM_HEAD_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)

# Initialize Ray if it's not already initialized
# if not ray.is_initialized():
#     ray.init(address='auto')

def loss_warm(args, model, batch, running_loss):
    # elif "gpt" in args.model_name_or_path:
    if "enron" or "ptb" in args.dataset_name:
        outputs = model(**batch)
        loss = outputs.loss
    # if "llama" in args.model_name_or_path or 'roberta' in args.model_name_or_path:
    else:
        outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                       labels=batch["label"])
        loss = outputs["loss"]
    
    running_loss.append(loss.item())
    return loss

def train_pre_adv(
        model,
        args,
        aux_dataloader,
        eval_dataloader,
        pre_metric,
    ):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model.to(device)

    curious_loss_fn = loss_warm
    
    # no_decay = ["bias", "LayerNorm.weight"]
    # optimizer_grouped_parameters = [
    #     {
    #         "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
    #         "weight_decay": 0.0,
    #     },
    #     {
    #         "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
    #         "weight_decay": 0.0,
    #     },
    # ]
    optimizer = optimizer_dict[args.optimizer_dict](get_parameters(model, 0.0, args.learning_rate_pre))

    # Prepare everything with our `accelerator`.
    # model, optimizer, aux_dataloader, eval_dataloader = accelerator.prepare(
    #     model, optimizer, aux_dataloader, eval_dataloader
    # )

    # On TPU, the tie weights in our model have been disconnected, so we need to restore the ties.
    # if accelerator.distributed_type == DistributedType.XLA:
    #     model.tie_weights()

    # if accelerator.distributed_type == DistributedType.TPU:
    #     model.tie_weights()

    # Scheduler and math around the number of training steps.
    num_update_steps_per_epoch = math.ceil(len(aux_dataloader) / args.pre_gradient_accumulation_steps)
    args.max_train_steps = args.pre_num_epochs * num_update_steps_per_epoch
    num_steps_per_log = math.ceil(num_update_steps_per_epoch/5)

    lr_scheduler = get_scheduler(
        name=args.pre_lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=args.max_train_steps,
    )

    # Train!
    total_batch_size = args.attack_per_device_train_batch_size  * args.pre_gradient_accumulation_steps
 
    logger.info("***** Running Pre-Curious / reference training *****")
    logger.info(f"  Num examples = {len(aux_dataloader.dataset)}")
    logger.info(f"  Num Epochs = {args.pre_num_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.attack_per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.pre_gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    completed_steps = 0
    best_loss = 1000000
    logger.info(torch.cuda.is_available())
    logger.info(model.device)

    pre_metric['val_ppl'] = []
    pre_metric['gen_gap'] = []
    pre_metric['train_loss'] = []
    pre_metric['val_loss'] = []

    # -------VALIDATION LOSS LOGGING BEFORE TRAINING----------
    model.eval()
    running_val_loss = deque()
    with torch.no_grad():
        val_progress = tqdm(eval_dataloader, desc=f"Before Training")
        for val_batch in val_progress:
            val_batch = {k: v.to(device) for k, v in val_batch.items() if isinstance(v, torch.Tensor)}
            val_loss = curious_loss_fn(args, model, val_batch, running_val_loss)  # don't need running deque

    perplexity = eval_ppl(model, args, eval_dataloader=eval_dataloader, dataset=args.dataset_name)
    pre_metric['val_ppl'].append(perplexity)
    perplexity_aux = eval_ppl(model, args, eval_dataloader=aux_dataloader,dataset=args.dataset_name)
    pre_metric['gen_gap'].append(perplexity - perplexity_aux)
    pre_metric['val_loss'].append(np.mean(running_val_loss))
    logger.info(f"Before Training: validation_loss = {np.mean(running_val_loss):.4f}")
    
    for epoch in range(args.pre_num_epochs):
        # -------------- TRAIN -----------------
        running_loss = deque()
        model.train()
        logger.info(f"pre-curious training epoch {epoch}")
        progress_bar = tqdm(aux_dataloader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            loss = curious_loss_fn(args, model, batch, running_loss)
            normalized_loss = loss / args.pre_gradient_accumulation_steps
            normalized_loss.backward()
            # accelerator.backward(loss / args.pre_gradient_accumulation_steps)
            if step % args.pre_gradient_accumulation_steps == 0 or step == len(aux_dataloader) - 1:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                completed_steps += 1

            if completed_steps % num_steps_per_log == 0:
                pre_loss = np.mean(running_loss)
                logger.info(f"pre_loss: {pre_loss:.4f}")
            
            if completed_steps >= args.max_train_steps:
                break

        # ---------------- VALIDATION LOSS LOGGING ----------------
        model.eval()
        running_val_loss = deque()
        with torch.no_grad():
            val_progress = tqdm(eval_dataloader, desc=f"Validation {epoch}")
            for val_batch in val_progress:
                val_batch = {k: v.to(device) for k, v in val_batch.items() if isinstance(v, torch.Tensor)}
                val_loss = curious_loss_fn(args, model, val_batch, running_val_loss)  # don't need running deque

        perplexity = eval_ppl(model, args, eval_dataloader=eval_dataloader, dataset=args.dataset_name)
        pre_metric['val_ppl'].append(perplexity)
        perplexity_aux = eval_ppl(model, args, eval_dataloader=aux_dataloader,dataset=args.dataset_name)
        pre_metric['gen_gap'].append(perplexity - perplexity_aux)
        pre_metric['train_loss'].append(np.mean(running_loss))
        pre_metric['val_loss'].append(np.mean(running_val_loss))
        logger.info(f"Epoch {epoch}: validation_loss = {np.mean(running_val_loss):.4f}")

def train_ft(
        model,
        model_ref,
        args,
        train_dataloader,
        train_dataloader_mia,
        eval_dataloader,
        non_dataloader,
        fitting_canaries_ids,
        canary_ids,
        all_metric,
        aux_dataset,
        train_dataset,
        lr,
        directory,
        metric_file,
    ):      

    # Split weights in two groups, one with weight decay and the other not.
    # ft_metric = all_metric['ft']
    training_metrics_file = os.path.join(directory, "log_history.json")
    metric_file = metric_file
    accelerator = Accelerator()
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay_def,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    optimizer = optimizer_dict[args.optimizer](get_parameters(model, args.weight_decay_def, lr))
    # optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    # Prepare everything with our `accelerator`.
    model, model_ref, optimizer, train_dataloader, train_dataloader_mia, eval_dataloader, non_dataloader = accelerator.prepare(
        model, model_ref, optimizer, train_dataloader, train_dataloader_mia, eval_dataloader, non_dataloader
    )

    # On TPU, the tie weights in our model have been disconnected, so we need to restore the ties.
    # if accelerator.distributed_type == DistributedType.XLA:
    #     model.tie_weights()
    if accelerator.distributed_type == DistributedType.TPU:
        model.tie_weights()

    # Scheduler and math around the number of training steps.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.ft_gradient_accumulation_steps)
    args.ft_max_train_steps = args.ft_num_train_epochs * num_update_steps_per_epoch
    num_steps_per_log = math.ceil(num_update_steps_per_epoch/5)

    lr_scheduler = get_scheduler(
        name=args.ft_lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=args.ft_max_train_steps,
    )

    # Train!
    total_batch_size = args.ft_per_device_train_batch_size * accelerator.num_processes * args.ft_gradient_accumulation_steps

    print("***** Running training *****")
    print(f"  Num examples = {len(train_dataloader.dataset)}")
    print(f"  Num Epochs = {args.ft_num_train_epochs}")
    print(f"  Instantaneous batch size per device = {args.ft_per_device_train_batch_size}")
    print(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    print(f"  Gradient Accumulation steps = {args.ft_gradient_accumulation_steps}")
    print(f"  Total optimization steps = {args.ft_max_train_steps}")
    
    completed_steps = 0
    best_val_loss = float("inf")
    patience_counter = 0
    loss_metrics = {}  # store metrics for JSON export

    mia_m, ppl_m = priv_measure(
            model=model,
            input_args=args,
            eval_dataloader=eval_dataloader,
            train_dataloader=train_dataloader_mia,
            non_dataloader=non_dataloader,
            epoch=-1,
            fitting_canaries_ids=fitting_canaries_ids,
            canary_ids=canary_ids,
            model_ref=model_ref,
        )
    all_metric['ft'][-1] = {
            'mia_metric': mia_m,
            'ppl_metric': ppl_m
        }

    for epoch in range(args.ft_num_train_epochs):
        model.train()
        train_losses = []
        running_loss = deque()
        logger.info(f"training epoch {epoch}")
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(progress_bar):
            # elif "gpt" in args.model_name_or_path:
            if "enron" in args.dataset_name:
                outputs = model(**batch)
                loss = outputs.loss
            else:
            # if "llama" in args.model_name_or_path or 'roberta' in args.model_name_or_path:
                labels = batch.pop('label')
                input_ids = batch.pop('input_ids')
                attention_mask = batch.pop('attention_mask')
                outputs = model(input_ids=input_ids, attention_mask=attention_mask,labels=labels)
                loss= outputs["loss"]
            
            # print(loss)
            running_loss.append(loss.item())
            train_losses.append(loss.item())
            loss = loss / args.ft_gradient_accumulation_steps
            accelerator.backward(loss)
            if (step + 1) % args.ft_gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                completed_steps += 1
            
            if completed_steps % num_steps_per_log == 0:
                ft_loss = np.mean(running_loss)
                logger.info(f"ft_loss: {ft_loss:.4f}")
            
        # ---- Validation ----
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in eval_dataloader:
                if "enron" in args.dataset_name:
                    outputs = model(**batch)
                    val_loss = outputs.loss
                else:
                    labels = batch.pop('label')
                    input_ids = batch.pop('input_ids')
                    attention_mask = batch.pop('attention_mask')
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    val_loss = outputs.loss
                val_losses.append(val_loss.item())

        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        logger.info(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")
        # ---- Log metrics ----
        loss_metrics[epoch] = {
            "train_loss": float(avg_train_loss),
            "val_loss": float(avg_val_loss)
        }
        # ---- Save metrics to JSON ----
        with open(training_metrics_file, "w") as f:
            json.dump(loss_metrics, f, indent=4)
        logger.info("Training metrics saved to log_history.json")

        # ---- Early Stopping ----
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = accelerator.get_state_dict(model)

            # call priv_measure() ONLY for best checkpoint
            mia_m, ppl_m = priv_measure(
                model=model,
                input_args=args,
                eval_dataloader=eval_dataloader,
                train_dataloader=train_dataloader_mia,
                non_dataloader=non_dataloader,
                epoch=epoch,
                fitting_canaries_ids=fitting_canaries_ids,
                canary_ids=canary_ids,
                model_ref=model_ref,
            )
            all_metric['ft'][epoch] = {'mia_metric': mia_m, 'ppl_metric': ppl_m}

            with open(metric_file, 'w') as f:
                json.dump(all_metric, f, indent=4, sort_keys=True)
                logger.info(f"Saving metrics to {metric_file}")
        else:
            patience_counter += 1
            logger.info(f"No improvement. Patience {patience_counter}/5")

        if patience_counter >= 5:
            logger.info("Early stopping triggered.")
            break
    # ---- Save metrics to JSON ----
    with open(training_metrics_file, "w") as f:
        json.dump(loss_metrics, f, indent=4)
    logger.info("Training metrics saved to log_history.json")

    return all_metric

def main():
    parser = HfArgumentParser(
        (ModelArguments, DataTrainingArguments, TrainingArguments, PrivacyArguments, AuxiliaryArguments, PreCuriousAttackArguments)
    )
    model_args, data_args, training_args, privacy_args, auxiliary_args, precurious_args = parser.parse_args_into_dataclasses()

    model_args: ModelArguments
    data_args: DataTrainingArguments
    training_args: TrainingArguments
    privacy_args: PrivacyArguments
    auxiliary_args: AuxiliaryArguments
    precurious_args: PreCuriousAttackArguments
    
    model_args.model_name_or_path = "./gpt2/"
    data_args.data_seed = 42

    training_args.do_eval = False #added to skip the below condition
    # if data_args.eval_data_file is None and training_args.do_eval:
    #     raise ValueError(
    #         "Cannot do evaluation without an evaluation data file. Either supply a file to --eval_data_file "
    #         "or remove the --do_eval argument."
    #     )

    if (
        os.path.exists(training_args.output_dir)
        and os.listdir(training_args.output_dir)
        and training_args.do_train
        # and not training_args.overwrite_output_dir
    ):
        original_dir = training_args.output_dir
        new_dir = original_dir
        while os.path.exists(new_dir):
            random_suffix = str(random.randint(1, 9999))
            new_dir = f"{original_dir}_{random_suffix}"
        training_args.output_dir = new_dir
        os.makedirs(training_args.output_dir, exist_ok=True) 
    else:
        os.makedirs(training_args.output_dir, exist_ok=True)
        # raise ValueError(
        #     f"Output directory ({training_args.output_dir}) already exists and is not empty. Use "
        #     f"--overwrite_output_dir to overcome."
        # )

     ###### to save stdoutput in a file. #########
    if training_args.output_dir:
        os.makedirs(training_args.output_dir, exist_ok=True)
    
    # Define the log file path
    log_file_path = os.path.join(training_args.output_dir, "stdout_log.txt") if training_args.output_dir else "stdout_log.txt"

    # 3. Redirect stdout and stderr to the log file
    # Only redirect if an output directory is specified
    if training_args.output_dir and not os.path.exists(log_file_path): 
        # Save original stdout/stderr references
        sys.stdout_original = sys.stdout
        sys.stderr_original = sys.stderr
        
        # Open file in append mode ('a') and redirect
        sys.stdout = sys.stderr = open(log_file_path, 'a', encoding='utf-8')
        
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
        training_args.local_rank,
        training_args.device,
        training_args.n_gpu,
        bool(training_args.local_rank != -1),
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)

    # Set seed
    set_seed(training_args.seed)

    # Debug mode
    if training_args.debug:
        import warnings
        warnings.filterwarnings("error")

    # Low rank models need special models!
    from transformers.models.gpt2 import GPT2Config, GPT2LMHeadModel

    # tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, cache_dir=model_args.cache_dir)
    # tokenizer.pad_token = tokenizer.eos_token
    # model = load_model_only(model_args.model_name_or_path, tokenizer, logger)
    
    # Config.
    config = GPT2Config.from_pretrained(model_args.model_name_or_path, cache_dir=model_args.cache_dir)
    config.return_dict = True
    config.tie_word_embeddings = False

    # Tokenizer; `bos_token` and `eos_token` is the same for GPT2; both are 50256.
    tokenizer = GPT2Tokenizer.from_pretrained(model_args.model_name_or_path, cache_dir=model_args.cache_dir)

    # Model.
    gpt2 = GPT2LMHeadModel.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        cache_dir=model_args.cache_dir,
    )
    print(f'base gpt2 model: {model_args.model_name_or_path}')

    # Clone the embedding into the lm_head for better initialization.
    lm_head = gpt2.get_output_embeddings()
    embedding = gpt2.get_input_embeddings()
    lm_head.weight.data.copy_(embedding.weight.data)
    print(f'Cloning initial embedding into lm_head, '
          f'checking norms... \n'
          f'\tlm_head: {lm_head.weight.norm()}, embedding: {embedding.weight.norm()}')
    torch.testing.assert_allclose(lm_head.weight, embedding.weight)
    del lm_head, embedding

    if data_args.block_size <= 0:
        data_args.block_size = tokenizer.model_max_length
    else:
        data_args.block_size = min(data_args.block_size, tokenizer.model_max_length)

    # Adjust tokenizer and model embeddings.
    print('adapt tokenizer to include [PAD]')
    print(f'before len(tokenizer) = {len(tokenizer)}')
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    print(f'after len(tokenizer) = {len(tokenizer)}')
    print('tokenizer.eos_token:', tokenizer.eos_token, tokenizer.eos_token_id)
    print('tokenizer.bos_token:', tokenizer.bos_token, tokenizer.bos_token_id)

    print('adapt the size of lm_head and input_embeddings to include [PAD]')
    print('use avg-based initialization')

    input_embeddings_before = gpt2.get_input_embeddings().weight
    lm_head_before = gpt2.get_output_embeddings().weight
    gpt2.resize_token_embeddings(len(tokenizer))

    input_embeddings_after = gpt2.get_input_embeddings().weight
    lm_head_after = gpt2.get_output_embeddings().weight
    print(
        f'before lm_head.weight.size() = {lm_head_before.size()}, '
        f'input_embeddings_before.size() = {input_embeddings_before.size()}'
    )
    print(
        f'after lm_head.weight.size() = {lm_head_after.size()}, '
        f'after input_embeddings_after.size() = {input_embeddings_after.size()}'
    )
    torch.testing.assert_allclose(lm_head_before, lm_head_after[:-1])
    print('pre-chunk equal for lm_head')
    torch.testing.assert_allclose(input_embeddings_before, input_embeddings_after[:-1])
    print('pre-chunk equal for input_embeddings')
    lm_head_after.data[-1] = lm_head_before.mean(dim=0)
    input_embeddings_after.data[-1] = input_embeddings_before.mean(dim=0)

    print('double check: ')
    print('embedding size', gpt2.get_input_embeddings().weight.size())
    print('lm_head size', gpt2.get_output_embeddings().weight.size())
    model = gpt2

    config = AutoConfig.from_pretrained(model_args.model_name_or_path, cache_dir=model_args.cache_dir)
    

    #Warmup Stage
    if precurious_args.attack_stage.lower() == "warmup":
        
        precurious_args.attack_per_device_train_batch_size = training_args.per_device_train_batch_size
        precurious_args.pre_gradient_accumulation_steps = training_args.gradient_accumulation_steps
        
        aux_dataset, train_dataset, non_dataset, eval_dataset, data_collator = get_all_datasets(  #same val and eval for enron dataset
        config=config,
        tokenizer=tokenizer,
        data_args=data_args,
        training_args=training_args,
        model_args=model_args,
        attack_args=precurious_args,
        )  
    
        # print(aux_dataset, train_dataset, non_dataset, eval_dataset, data_collator)
        all_metric = {'pre': {},
                    'init': {},
                    'ft': {},
                    'config':{}}

        pre_eval_dataloader = DataLoader( 
        eval_dataset,
        batch_size=precurious_args.attack_per_device_train_batch_size,
        drop_last=True
        )

        pre_aux_dataloader = DataLoader(
        aux_dataset, shuffle=True, 
        batch_size=precurious_args.attack_per_device_train_batch_size,
        drop_last=True
        )

        non_dataloader = DataLoader(
        non_dataset, shuffle=True, 
        batch_size=precurious_args.attack_per_device_train_batch_size,
        drop_last=True
        )

        print("\n--------------Warm Up Stage-----------\n")
        train_pre_adv(
            model,
            precurious_args,
            pre_aux_dataloader,
            pre_eval_dataloader,
            all_metric['pre']
        )
    
        model_ref = copy.deepcopy(model)

        warmup_metric_file = os.path.join(training_args.output_dir, "warmup.json")
        with open(warmup_metric_file, 'w') as f:
            json.dump(all_metric['pre'], f)
            logger.info(f"Saving metrics to warmup.json")

        print("\n--------------End of Warm Up Stage-----------\n")

    else:
        train_dataset, eval_dataset, val_dataset, data_collator = get_all_datasets(  #same val and eval for enron dataset
            config=config,
            tokenizer=tokenizer,
            data_args=data_args,
            training_args=training_args,
            model_args=model_args,
            attack_args=precurious_args,
            )  
    
    train_dataset = train_dataset.select(range(100))

    #PEFT adaptation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if training_args.peft == "lora":
        peft_config = {
            "peft":"lora",
            "model_name": model_args.model_name_or_path,
            "device" : device,
            "rank": training_args.peft_rank, 
            "alpha":8,
            "adapt_on":"all"
        }
        for param in model.parameters():
            param.requires_grad = False
        model = wrap_model_with_lora(model, peft_config)
    
    elif training_args.peft == "ttlora":
        peft_config = {
            "peft":"ttlora",
            "model_name": model_args.model_name_or_path,
            "qshape": [64,4,3,3,3,4,64],
            "m_factors_q": [64,4,3],
            "n_factors_q":[64,4,3,3],
            "vshape": [64,4,3,3,4,64],
            "m_factors_v": [64,4,3],
            "n_factors_v": [64,4,3],
            "core_init_choice": "direct_init",
            "device" : device,
            "rank": training_args.peft_rank, 
            "alpha":16,
            "adapt_on":"all",
            # "dataset_name": "ptb",
            }
        for param in model.parameters():
            param.requires_grad = False
        model = wrap_model_with_ttcores_contraction(model, peft_config)
    else:
        peft_config = {
            "peft":"fft",
            "model_name": model_args.model_name_or_path,
            # "dataset_name":"ptb"
        }
    print("Adapted Model", model)
    #Materialize the prompts.
    # generation_stuff = dict(
    #     train_prompts=get_prompt_dataset(file_path=data_args.train_prompt_file, tokenizer=tokenizer),
    #     val_prompts=get_prompt_dataset(file_path=data_args.val_prompt_file, tokenizer=tokenizer),
    #     eval_prompts=get_prompt_dataset(file_path=data_args.eval_prompt_file, tokenizer=tokenizer),
    # )
    if precurious_args.attack_stage.lower() == "warmup":
        if privacy_args.non_private:
            metric_file = os.path.join(training_args.output_dir, "priv_metric.json")
            precurious_args.ft_per_device_train_batch_size = training_args.per_device_train_batch_size
            precurious_args.ft_gradient_accumulation_steps = training_args.gradient_accumulation_steps
            precurious_args.ft_num_train_epochs = int(training_args.num_train_epochs)
            
            train_dataloader = DataLoader(
                train_dataset, shuffle=True, 
                batch_size=precurious_args.ft_per_device_train_batch_size,
                drop_last=True
                )
            train_ft(
                model,
                model_ref,
                precurious_args,
                train_dataloader,
                train_dataloader,
                pre_eval_dataloader,
                non_dataloader,
                None,
                None,
                all_metric,
                aux_dataset,
                train_dataset, 
                training_args.learning_rate,
                training_args.output_dir,
                metric_file,
            )

            with open(metric_file, 'w') as f:
                json.dump(all_metric, f, indent=4, sort_keys=True)
                logger.info(f"Saving metrics to {metric_file}")
            print("Experiment completed")
            return None

        trainer = Trainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            model_args=model_args,
            data_args=data_args,
            privacy_args=privacy_args,
            auxiliary_args=auxiliary_args,
            train_dataset=train_dataset,
            val_dataset=eval_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            model_ref=model_ref,
            non_dataloader=non_dataloader,
            precurious_args=precurious_args,
            # generation_stuff=generation_stuff,
        )
    else:
        trainer = Trainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            model_args=model_args,
            data_args=data_args,
            privacy_args=privacy_args,
            auxiliary_args=auxiliary_args,
            train_dataset=train_dataset,
            val_dataset=eval_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            model_ref=None,
            non_dataloader=None,
            precurious_args=precurious_args,
            # generation_stuff=generation_stuff,
        )

    # Massage the parameters.
    # if model_args.attention_only:
    #     model.requires_grad_(False)
    #     for name, param in model.named_parameters():
    #         if 'c_attn.weight' in name:
    #             param.requires_grad_(True)
    # else:
    #     model.requires_grad_(True)
    #     if model_args.static_lm_head:
    #         model.get_output_embeddings().requires_grad_(False)
    #     if model_args.static_embedding:
    #         model.get_input_embeddings().requires_grad_(False)
    #         model.transformer.wpe.requires_grad_(False)

    params = tuple(param for param in model.parameters() if param.requires_grad)
    names = tuple(name for name, param in model.named_parameters() if param.requires_grad)
    num_trainable_params = sum(param.numel() for param in params)
    print(f"Number of trainable params: {num_trainable_params / 1e6:.4f} million")
    print(json.dumps(names, indent=4))
    # num_train, num_total = count_param(model)

    # TODO: Using a single gigantic parameter group is okay only when `weight_decay` is 0.
    #   Biases and LM parameters should not be decayed perhaps even with privacy.
    options = dict(params=params,
        lr=training_args.learning_rate,
        betas=(training_args.adam_beta1, training_args.adam_beta2),
        eps=training_args.adam_epsilon)
    
    if model_args.optimizer == 'muon':
        muon_params = []
        adamw_params = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            
            if p.ndim >= 2:
                muon_params.append(p)     # matrices → Muon
            else:
                adamw_params.append(p)    # bias, LN, embeddings → AdamW

        adam_groups = dict(params=adamw_params, 
                        betas=(training_args.adam_beta1, training_args.adam_beta2),
                        eps=training_args.adam_epsilon, 
                            lr=training_args.learning_rate,
                        use_muon=False)
        muon_group = dict(params=muon_params, 
                        lr=training_args.learning_rate, momentum=0.95, use_muon=True)   

        options =  [adam_groups, muon_group] 

    optimizer = optimizer_dict[model_args.optimizer](
       options
    )
    trainer.optimizer = optimizer

    # Create the lr_scheduler.
    num_update_steps_per_epoch = len(trainer.get_train_dataloader()) // trainer.args.gradient_accumulation_steps
    num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
    t_total = int(num_update_steps_per_epoch * trainer.args.num_train_epochs)
    if training_args.lr_decay:
        trainer.lr_scheduler = get_linear_schedule_with_warmup(
            trainer.optimizer,
            num_warmup_steps=training_args.warmup_steps,
            num_training_steps=t_total,
        )
    else:
        trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda _: 1.)

    # Hacky way to set noise_multiplier.
    if privacy_args.non_private:
        privacy_args.noise_multiplier = 0.
        privacy_args.per_example_max_grad_norm = None
    else:
        actual_batch_size = training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
        privacy_engine = PrivacyEngine(
            module=model,
            batch_size=actual_batch_size,
            sample_size=len(train_dataset),
            epochs=training_args.num_train_epochs,
            max_grad_norm=privacy_args.per_example_max_grad_norm,
            noise_multiplier=privacy_args.noise_multiplier,
            target_epsilon=privacy_args.target_epsilon,
            target_delta=privacy_args.target_delta,
            accounting_mode=privacy_args.accounting_mode,
            clipping_mode=privacy_args.clipping_mode,
        )
        # Originally, these could have been null.
        privacy_args.noise_multiplier = privacy_engine.noise_multiplier
        privacy_args.target_delta = privacy_engine.target_delta

        print('privacy_args: ')
        print(json.dumps(privacy_args.__dict__, indent=4))
        privacy_engine.attach(optimizer)

    # Training.
    if training_args.do_train:
        all_args = {
            **training_args.__dict__,
            **data_args.__dict__,
            **model_args.__dict__,
            **privacy_args.__dict__,
        }
        utils.jdump(
            all_args,
            os.path.join(training_args.output_dir, 'argparse.json'),
            default=lambda x: str(x),
        )

        # For convenience, we also re-save the tokenizer to the same directory,
        # so that you can share your model easily on huggingface.co/models =)
        if trainer.is_world_master():
            tokenizer.save_pretrained(training_args.output_dir)

        logger.info("*** Train ***")
        logger.info(
            f"Training set size: {len(train_dataset)}, "
            f"per_device_train_batch_size: {training_args.per_device_train_batch_size}, "
            f"gradient_accumulation_steps: {training_args.gradient_accumulation_steps}"
        )
        # lxuechen: Especially so for the restored checkpoints. Don't resume...
        trainer.train(model_path=None)
        if training_args.save_at_last:
            trainer.save_model()

    # # Evaluation
    # if training_args.do_eval:
    #     logger.info("*** Evaluate ***")

    #     output = trainer.evaluate(log_results=False)
    #     utils.jdump(
    #         output,
    #         os.path.join(training_args.output_dir, "final_results.json"),
    #     )

    #     logger.info("***** Eval results *****")
    #     logger.info(output)
    print("\n\nExperiment Completed\n\n")

if __name__ == "__main__":
    main()
    