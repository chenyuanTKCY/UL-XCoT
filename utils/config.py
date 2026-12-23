########################################################################
#
# @author : Chenyuan Zhang
# @when : Winter Semester 2025/2026
# @where : Harbin Institute of Technology
# @title : Config settings
# @component: utils
# @file : config.py
#
########################################################################

import os
import torch
from typing import Tuple, List
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from .settings import settings, require

polymath_output_path = os.getenv("ULXCOT_POLYMATH_OUTPUT_PATH", "./outputs/polymath/")
language_model_dir = os.getenv("ULXCOT_MODEL_PATH") or settings["model_path"]
language_sample_dir = "./dataset/polymath/input"
polymath_LANG_DICT = settings["polymath_languages"]
mmlu_LANG_DICT = settings["mmlu_languages"]
polymath_LANG_LIST = list(polymath_LANG_DICT)
mmlu_LANG_LIST = list(mmlu_LANG_DICT)
polymath_LANG_NOTE_DICT = settings["polymath_notes"]


def model_initialization()-> Tuple :
    '''
        This function is used to initialize the language model and tokenizer
    '''

    _model = AutoModelForCausalLM.from_pretrained(
    language_model_dir,
    output_hidden_states=True,
    dtype=torch.bfloat16,
    device_map=f"cuda:{require('device')}"
    )
    _tokenizer = AutoTokenizer.from_pretrained(language_model_dir)
    return (_model, _tokenizer)


def model_initialization_parallel(model_path_use, sampling_size:int, mode:str = 'same', indicated_device:int = settings["device"])-> Tuple:
    '''
        This function is used to initialize the language model and tokenizer in parallel
    '''
    models = []
    tokenizers = []
    if mode == 'same':
        device_ids = available_gpus_same(sampling_size, indicated_device= indicated_device)
    else:
        device_ids = available_gpus(sampling_size)
    model_path = model_path_use
    for device_id in device_ids:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=device_id,
            trust_remote_code=True
        )
        models.append(model)
        tokenizers.append(tokenizer)
    return (models, tokenizers)


def available_gpus(min_required_gpus: int, memory_threshold: int = settings["gpu_memory_threshold_bytes"]) -> List:
    '''
        This function is used to get the available gpus
    args:
        min_required_gpus: The min number of GPUs required
    return:
        A list of available GPU device IDs
    '''
    if memory_threshold is None:
        memory_threshold = require("gpu_memory_threshold_bytes")
    available_devices = []
    for i in range(torch.cuda.device_count()):

        if len(available_devices) >= min_required_gpus:
            break

        try:

            memory_used = torch.cuda.memory_allocated(i)
            memory_reserved = torch.cuda.memory_reserved(i)

            if memory_used < memory_threshold and memory_reserved < memory_threshold:
                available_devices.append(f"cuda:{i}")

        except Exception as e:
            print(f"Warning: Could not check GPU {i}: {e}")
            continue
    return available_devices


def available_gpus_same(min_required_gpus: int, indicated_device:int = settings["device"]) -> List:
    '''
        This function is used to get the available gpus
    args:
        min_required_gpus: The min number of GPUs required
    return:
        A list of available GPU device IDs
    '''
    available_devices = []
    for i in range(min_required_gpus):
        available_devices.append(f"cuda:{indicated_device}")

    return available_devices
