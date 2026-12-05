"""Interactive multi-turn chat with a resident model runner."""

import argparse

import torch
from transformers import AutoTokenizer

from .batch_engine import BatchEngine
from .model_runner import ModelRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--cache-capacity', type=int, default=1024)
    parser.add_argument('--max-new-tokens', type=int, default=128)
    args = parser.parse_args()
    if not 0 < args.max_new_tokens < args.cache_capacity:
        parser.error('choose positive output and cache limits with space for the prompt')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    runner = ModelRunner.from_pretrained(args.model, args.device, torch.float32, args.cache_capacity)
    history = []
    print('模型已就绪。输入 /reset 开始新对话，/exit 退出。')
    while True:
        try:
            prompt = input('你> ').strip()
        except EOFError:
            break
        if prompt == '/exit':
            break
        if prompt == '/reset':
            history.clear()
            print('对话已清空。')
            continue
        if not prompt:
            continue
        messages = history + [{'role': 'user', 'content': prompt}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                            add_generation_prompt=True, enable_thinking=False)
        engine = BatchEngine(runner, args.cache_capacity, max_num_seqs=1,
                             max_num_batched_tokens=16, chunked_prefill=True)
        try:
            request = engine.submit(ids, args.max_new_tokens, tokenizer.eos_token_id)
        except ValueError as error:
            print(f'{error}。请缩短输入，或输入 /reset 清空历史。')
            continue
        for _ in engine.run():
            pass
        answer = tokenizer.decode(request.output_ids, skip_special_tokens=True)
        print(f'助手> {answer}')
        history = messages + [{'role': 'assistant', 'content': answer}]


if __name__ == '__main__':
    main()
