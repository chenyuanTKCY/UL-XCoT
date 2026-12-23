# UL-XCoT

[Less Languages, Less Tokens: An Efficient Unified Logic Cross-lingual Chain-of-Thought Reasoning Framework](https://arxiv.org/pdf/2604.20090)

Chenyuan Zhang, Qiguang Chen, Xie Chen, Zhuotao Tian, Bowen Xing, Meishan Zhang, Libo Qin, Baotian Hu, Min Zhang

UL-XCoT selects auxiliary languages for each question by comparing hidden states in a shared representation space. During decoding, it stops selected reasoning paths early. The remaining answers are combined by voting.

[![Language selection and early stopping in UL-XCoT](paper/framework.png)](paper/framework.pdf)

## Installation

Run these commands on a CUDA machine with Conda and Bash.

```bash
git clone --recurse-submodules https://github.com/chenyuanTKCY/UL-XCoT.git
cd UL-XCoT
conda env create -f environment.yml
conda activate LangRouter
pip install -e ./hidden_vllm
```

For an existing checkout, run `git submodule update --init --recursive` before installing `hidden_vllm`. This vLLM fork exposes hidden states during decoding. The inference scripts prepend the repository's `hidden_vllm` directory to `PYTHONPATH` by default. To use a separate checkout of the fork, set `VLLM_SRC` to the absolute path of the directory containing the `vllm` package.

## PolyMath

Run settings are read from [config.json](config.json). Set `ULXCOT_MODEL_PATH` to use a local checkpoint.

```bash
bash scripts/get_assislan.sh
bash scripts/infer.sh
bash scripts/get_cost.sh
```

The first command builds the language routing table. The next two run inference on the selected split and summarize token counts and latency under `outputs/polymath/ours/`.

To score answers, set `OPENAI_API_KEY` and run `bash scripts/get_acc.sh`. The evaluator sends answers that require an LLM judge to the configured API.

See [scripts](scripts/README.md) for baselines and [datasets](dataset/README.md) for the input files.

## Citation

```bibtex
@inproceedings{zhang2026ulxcot,
  title={Less Languages, Less Tokens: An Efficient Unified Logic Cross-lingual Chain-of-Thought Reasoning Framework},
  author={Zhang, Chenyuan and Chen, Qiguang and Chen, Xie and Tian, Zhuotao and Xing, Bowen and Zhang, Meishan and Qin, Libo and Hu, Baotian and Zhang, Min},
  booktitle={Proc. of ACL 2026},
  year={2026}
}
```

## Contact

[Chenyuan Zhang](mailto:cyzhang@stu.hit.edu.cn) and [Libo Qin](mailto:qinlibo@hit.edu.cn)
