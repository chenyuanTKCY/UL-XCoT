########################################################################
#
# @author : Chenyuan Zhang
# @when : Winter Semester 2025/2026
# @where : Harbin Institute of Technology
# @title : Process Query
# @component: root
# @file : process_query.py
#
########################################################################


from utils.settings import add_svd_argument, require, resolve_svd_stages, settings
import torch
import argparse
import os
import random
import math
import json
import torch.multiprocessing as mp
from utils.config import language_model_dir, language_sample_dir,  polymath_LANG_DICT, mmlu_LANG_DICT, \
                        model_initialization, model_initialization_parallel, mmlu_LANG_LIST, \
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


def infer_language_with_model(
    inference_model: ModelInference = None,
    language_query_set: List = None,
    sampled_quardruple: Dict = None,
    test_mode: str = "ours",
    diff: str = settings["query_diff"],
    group_id: int = 0,
    sampling_size: int = settings["sampling_size"],
    lamda: float = settings["lamda"],
    seed: int = settings["seed"],
    prune_ratio: float = settings["prune_ratio"],
    window_size_scaling: float = settings["window_size_scaling"],
    max_token_nums: int = settings["max_token_nums"],
    dataset:str = "polymath"
):
    """
    Extend each query with sampled multilingual variants and perform inference.
    Handles both direct inference and sampled language expansion.
    """

    sampled_languages = sampled_quardruple.get("similar_languages")
    ms = sampled_quardruple.get("ms")
    gamma = sampled_quardruple.get("gamma")

    if sampled_languages is not None:
        extended_queries = []
        if test_mode == "orign" or test_mode == "raw":
            sampled_languages = [[i] for i in range(len(polymath_LANG_LIST))]
        elif test_mode == "CLSP" or test_mode == "CLSP_cost":
            if dataset == "polymath":
                 sampled_languages = [[i for i in range(len(polymath_LANG_LIST)) if i != j]
                     for j in range(len(polymath_LANG_LIST))]
            elif dataset == "MMLU":
                sampled_languages = [[i for i in range(len(mmlu_LANG_LIST)) if i != j]
                        for j in range(len(mmlu_LANG_LIST))]
        elif test_mode == "self_consistency" or test_mode == "self_consistency_acc" or test_mode == "self_consistency_cost" or test_mode == "SC_mo":
            num_languages = len(polymath_LANG_LIST)
            sampled_languages = [[i] * sampling_size for i in range(num_languages)]
        elif test_mode == "ablation_top_k":
            sampled_languages = [[i for i in range(len(polymath_LANG_LIST)) if i != j]
                     for j in range(len(polymath_LANG_LIST))]
        elif test_mode == "autocap_auxiliary":
            sampled_languages = [[i for i in range(len(polymath_LANG_LIST))]
                     for j in range(len(polymath_LANG_LIST))]
        elif test_mode == "autocap" or test_mode == "autocap_cost":
            with open(os.environ["ULXCOT_AUXILIARY_SET"],
                      'r',
                      encoding='utf-8') as f:
                sampled_languages = json.load(f)

        if type(sampled_languages) is list:
            for query_id, query in enumerate(language_query_set):
                # Deep copy to avoid overwriting base structure
                new_query = deepcopy(query)

                # For each language in the sampled group, extend with related languages' text
                for lang_idx, lang_samples in enumerate(sampled_languages):
                    new_query[lang_idx]=[query[lang][0] for lang in lang_samples[:sampling_size]]
                extended_queries.append(new_query)
        else:
            sampled_languages = sampled_languages[diff]
            for query_id, query in enumerate(language_query_set):
                new_query = deepcopy(query)
                for lang_idx, lang_samples in enumerate(sampled_languages[query_id]):
                    if test_mode in ("ours", "autocap", "CLSP_acc", "autocap_cost"):
                        new_query[lang_idx] = [query[lang][0] for lang in lang_samples[:sampling_size]]
                    elif test_mode == "ablation_random":
                        keep_size = math.ceil(sampling_size * (1-prune_ratio))
                        # use  random sampling to select languages with seed
                        random.seed(seed)
                        sampled_langs = random.sample(lang_samples, keep_size)
                        new_query[lang_idx] = [query[lang][0] for lang in sampled_langs]


                extended_queries.append(new_query)

        # Run model inference with extended queries
        inference_model.inference(
        language_query_set=extended_queries,
        ms_components=ms,
        gamma_components=gamma,
        mode=test_mode,
        diff = diff,
        group_id = group_id,
        max_token_nums=max_token_nums,
        lamda=lamda,
        seed=seed,
        prune_ratio=prune_ratio,
        window_size_scaling=window_size_scaling,
        sampling_size=sampling_size,
        dataset = dataset
        )


def run_inference(model_path, sampled_quardruple,
                  test_mode,  query_diff, data_infer,output_path,
                  sampling_size, temperature=settings["temperature"], top_p=settings["top_p"], lamda=settings["lamda"], seed=settings["seed"],prune_ratio=settings["prune_ratio"], window_size_scaling=settings["window_size_scaling"], max_token_nums=settings["max_token_nums"], dataset="polymath"):
    language_dict = polymath_LANG_DICT if dataset == "polymath" else mmlu_LANG_DICT
    inference_model = ModelInference(model=model_path,
                                     enable_prefix_caching=True,
                                     temperature=temperature,
                                     top_p=top_p,
                                     language_dict=language_dict,
                                     output=output_path,
                                     max_model_len=settings["max_model_len"],
                                     )
    infer_language_with_model(
        inference_model=inference_model,
        language_query_set=data_infer,
        sampled_quardruple=sampled_quardruple,
        test_mode=test_mode,
        diff=query_diff,
        group_id=0,
        sampling_size=sampling_size,
        lamda=lamda,
        seed=seed,
        prune_ratio=prune_ratio,
        window_size_scaling=window_size_scaling,
        max_token_nums=max_token_nums,
        dataset=dataset
    )


def sequential_inference( model_path, sampled_quardruple, sampling_size=settings["sampling_size"],
                         test_mode="ours", query_diff=settings["query_diff"],
                         output_path = polymath_output_path, temperature=settings["temperature"], top_p=settings["top_p"], lamda=settings["lamda"], seed=settings["seed"], prune_ratio=settings["prune_ratio"], window_size_scaling=settings["window_size_scaling"], max_token_nums=settings["max_token_nums"], dataset="polymath"):
    if dataset == "polymath":

        language_query_set = read_polymath(mode="infer", diff=query_diff)
    elif dataset == "MMLU":
        language_query_set = read_MMLU(mode="infer")
    run_inference(model_path=model_path,
                  sampled_quardruple = sampled_quardruple,
                  test_mode=test_mode,
                  query_diff=query_diff,
                  data_infer=language_query_set,
                  output_path=output_path,
                  sampling_size=sampling_size,
                  temperature=temperature,
                  top_p=top_p,
                  lamda=lamda,
                  seed=seed,
                  prune_ratio=prune_ratio,
                  window_size_scaling=window_size_scaling,
                  max_token_nums=max_token_nums,
                  dataset=dataset)


if __name__ == "__main__":

    argparser = argparse.ArgumentParser(prog = "process_query",description="Process Query for Dataset")
    argparser.add_argument("--logic_result_path", type=str, default="./dataset/polymath/routing_results_polymath.json", help="The path of the logic routing result file.")
    argparser.add_argument("--test_mode", type=str, default="ours", help="The test mode for inference, options are 'ours' or 'orign' or 'CLSP'.")
    argparser.add_argument("--sampling_size", type=int, default=settings["sampling_size"], help="The number of sampled languages for inference.")
    argparser.add_argument("--model_path", type=str, default=language_model_dir, help="The path of the language model.")
    argparser.add_argument("--output_path", type=str, default=polymath_output_path, help="The output path for inference results.")
    argparser.add_argument("--query_diff", type=str, default=settings["query_diff"], help="The difficulty level of the query set.")
    argparser.add_argument("--temperature", type=float, default=settings["temperature"], help="The temperature for sampling during inference.")
    argparser.add_argument("--top_p", type=float, default=settings["top_p"], help="The top_p value for nucleus sampling during inference.")
    argparser.add_argument("--lamda", type=float, default=settings["lamda"], help="The lamda parameter for inference.")
    argparser.add_argument("--seed", type=int, default=settings["seed"], help="The random seed for inference.")
    argparser.add_argument("--prune_ratio", type=float, default=settings["prune_ratio"], help="The prune ratio for inference.")
    argparser.add_argument("--window_size_scaling", type=float, default=settings["window_size_scaling"], help="The window size scaling factor for inference.")
    argparser.add_argument("--max_token_nums", type=int, default=settings["max_token_nums"], help="The maximum number of tokens for inference.")
    argparser.add_argument("--dataset", type=str, default="polymath", help="The dataset for inference, options are 'polymath' or 'MMLU'.")
    add_svd_argument(argparser)
    args = argparser.parse_args()

    require("polymath_languages" if args.dataset == "polymath" else "mmlu_languages", "id_length_limit")
    fields = ["model_path", "query_diff", "temperature", "top_p", "max_token_nums", "sampling_size"]
    if args.test_mode in {"ours", "ablation_top_k", "stbon", "SC_mo"}:
        fields.extend(["lamda", "seed", "prune_ratio", "window_size_scaling"])
        require("layer_start", "min_tokens", "eps_abs", "eps_rel", "min_spread_ratio",
                "denominator_floor", "mean_tolerance", "norm_epsilon")
    if args.test_mode == "raw":
        require("polymath_notes", "reasoning_effort")
    else:
        require("step_num")
    missing = [key for key in fields if getattr(args, key) is None]
    if missing:
        argparser.error("Missing arguments: " + ", ".join(missing))
    if not os.getenv("CUDA_VISIBLE_DEVICES") and settings["device"] is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(settings["device"])

    if args.logic_result_path:
        ## INFER: ST-BoN for an efficient inference adding the sampled auxilary languages
        with open(args.logic_result_path, 'r', encoding='utf-8') as f:
            sampled_quardruple = json.load(f)
        # Routing files written before stage selection used two-stage refinement.
        saved_stages = sampled_quardruple.get("svd_stages", 2)
        if args.svd_stages is not None or settings["svd_stages"] is not None:
            if saved_stages != resolve_svd_stages(args.svd_stages):
                argparser.error("SVD stage mismatch. Regenerate the routing file with the selected svd_stages.")
        sequential_inference(model_path= args.model_path,
                            sampled_quardruple =sampled_quardruple,
                            sampling_size=args.sampling_size,
                            test_mode=args.test_mode,
                            query_diff=args.query_diff,
                            output_path = args.output_path,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            lamda=args.lamda,
                            seed=args.seed,
                            prune_ratio=args.prune_ratio,
                            window_size_scaling=args.window_size_scaling,
                            max_token_nums=args.max_token_nums,
                            dataset=args.dataset)
    else:
        print("[Warning] Please provide the logic routing result file path! ")
