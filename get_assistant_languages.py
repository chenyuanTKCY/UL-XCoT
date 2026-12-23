########################################################################
#
# @author : Chenyuan Zhang
# @when : Winter Semester 2025/2026
# @where : Harbin Institute of Technology
# @title : Get Assistant Languages
# @component: root
# @file : get_assistant_langugages.py
#
########################################################################

from utils.settings import add_svd_argument, require, resolve_svd_stages, settings
import torch
import argparse
import json
import numpy as np
import torch.multiprocessing as mp
from utils.config import language_model_dir, language_sample_dir,  \
                        model_initialization, model_initialization_parallel, \
                        polymath_output_path, polymath_LANG_LIST
from utils.language_router import LanguageRouter, RoutingResults
from utils.file_processor import read_allfiles_in_dir_byline, read_allfiles_in_dir,\
                                read_file_line_by_line, read_polymath, read_MMLU
from utils.inference_utils import ModelInference
from typing import Tuple, List
from copy import deepcopy, copy
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer


def sample_language_with_model(model_path_use, language_matrix_set: List = None, language_router: LanguageRouter = None, sampling_size:int = settings["sampling_size"],
                               logic_result_path:str = "./dataset/polymath/routing_results_polymath.json", device:int = settings["device"], get_similar_languages_mode : str = "batch", dataset: str = "polymath",
                               svd_stages=None) -> None:
    '''
        This function is used to search the language for sampling in inference.
    '''
    ## SETUP: Get the similar languages of logic wth the same context

    svd_stages = resolve_svd_stages(svd_stages)
    if svd_stages == 2:
        require("svd_tolerance")
    # Read the language set
    if dataset == "polymath":
        language_matrix_set = read_polymath(mode="sample")
    elif dataset == "MMLU":
        language_matrix_set = read_MMLU(mode="sample")

    # Initialize the language model and tokenizer
    _model, _tokenizer = model_initialization_parallel(model_path_use = model_path_use ,sampling_size=1, mode='same', indicated_device=device)

    # Initialize the language router
    model_ = _model[0]
    tokenizer_ = _tokenizer[0]
    language_router = LanguageRouter(model = model_, tokenizer = tokenizer_)

    # sampled_quardruple has 4 elements: similar_languages, ma, ms, gamma
    sampled_quardruple = language_router.route(language_matrix_set=language_matrix_set, sampling_size= sampling_size, get_similar_languages_mode=get_similar_languages_mode, dataset=dataset, svd_stages=svd_stages)
    def _to_jsonable(o):
        # Torch / numpy scalar -> Python int/float
        if hasattr(o, "item"):
            return o.item()

        # numpy array or torch tensor -> Python list
        if hasattr(o, "tolist"):
            return o.tolist()

        return str(o)
    # write to json
    with open(logic_result_path, 'w', encoding='utf-8') as f:
        json.dump({
            "similar_languages": sampled_quardruple.similar_languages,
            "svd_stages": svd_stages,
            "ma": sampled_quardruple.ma,
            "ms": sampled_quardruple.ms,
            "gamma": sampled_quardruple.gamma
        }, f, ensure_ascii=False, indent=4, default=_to_jsonable)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(prog = "get_assistant_languages",
                                        description = "Get the assistant languages with linguistic difference, " \
                                        "linguistic coefficency and share explanation.")
    argparser.add_argument("--sampling_size", type=int, default=settings["sampling_size"], help="The number of  languages for inference.")
    argparser.add_argument("--logic_result_path", type=str, default="./dataset/polymath/routing_results_polymath.json", help="The path of the logic routing result file.")
    argparser.add_argument("--model_path", type=str, default=language_model_dir, help="The path of the language model.")
    argparser.add_argument("--device", type=int, default=settings["device"], help="The device for model inference.")
    argparser.add_argument("--get_similar_languages_mode", type=str, default="batch", help="The mode for getting similar languages, options are 'batch' or 'single'.")
    argparser.add_argument("--dataset", type=str, default="polymath", help="The dataset for getting similar languages, options are 'polymath' or 'MMLU'.")
    add_svd_argument(argparser)
    args = argparser.parse_args()
    require("polymath_languages" if args.dataset == "polymath" else "mmlu_languages", "id_length_limit",
            "batch_size", "max_input_length", "layer_start", "layer_stop",
            "routing_layer", "routing_lamda", "rank")
    if not args.model_path or args.device is None or not args.sampling_size:
        argparser.error("model_path, device and sampling_size are required")
    sample_language_with_model(
        sampling_size= args.sampling_size,
        device = args.device,
        model_path_use = args.model_path,
        logic_result_path= args.logic_result_path,
        get_similar_languages_mode= args.get_similar_languages_mode,
        svd_stages=args.svd_stages,
        dataset = args.dataset
    )
