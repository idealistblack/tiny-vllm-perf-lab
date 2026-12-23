import argparse
import json
import re
import subprocess
from pathlib import Path

from transformers import AutoTokenizer


def chat(model_dir, tokenizer, eos, binary):
    if not binary.is_file():
        raise FileNotFoundError(f"未找到推理程序: {binary}，请通过 --binary 指定")
    history = []
    output = model_dir / "prompts.json"
    print("输入 /reset 清空历史，/exit 退出。请勿同时运行使用同一模型目录的其他推理进程。")
    print("每轮会重新加载权重，生成结束后显示回答；此模式不用于性能测量。")
    try:
        while True:
            text = input("\n你: ").strip()
            if not text:
                continue
            if text == "/exit":
                break
            if text == "/reset":
                history.clear()
                print("对话历史已清空。")
                continue
            messages = history + [{"role": "user", "content": text}]
            encoded = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
            )
            tokens = [int(x) for x in encoded["input_ids"]]
            if len(tokens) > 512:
                print(f"当前对话共 {len(tokens)} token，超过输入上限 512；请缩短问题或用 /reset 开始新对话。")
                continue

            original = output.read_bytes() if output.exists() else None
            try:
                output.write_text(json.dumps({"prompts": [tokens], "eos_token_ids": eos}))
                print("生成中……", flush=True)
                result = subprocess.run(
                    [str(binary), str(model_dir)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            finally:
                if original is None:
                    output.unlink(missing_ok=True)
                else:
                    output.write_bytes(original)

            ids = [int(value) for value in re.findall(r"token index:\s*(\d+)", result.stdout)]
            if result.returncode != 0 or not ids:
                print("推理失败，未更新对话历史。\n" + result.stdout)
                continue
            answer = tokenizer.decode(ids, skip_special_tokens=True)
            print("模型:", answer)
            if ids[-1] not in eos:
                print("提示：回答未以 EOS 结束，可能达到序列长度上限。")
            history = messages + [{"role": "assistant", "content": answer}]
    except (EOFError, KeyboardInterrupt):
        print("\n已退出对话。")


parser = argparse.ArgumentParser()
parser.add_argument("--model", default="SmolLM2-1.7B-Instruct")
parser.add_argument("--chat", action="store_true", help="使用 C++/CUDA 引擎进行终端对话")
parser.add_argument(
    "--binary",
    default=str(Path(__file__).resolve().parents[1] / "build-sm89" / "tiny-vllm"),
    help="C++ 推理程序路径，聊天模式使用",
)
args = parser.parse_args()
model_dir = Path(args.model).resolve()
tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

# 优先使用生成配置中的停止条件，与参考推理保持一致。
generation_path = model_dir / "generation_config.json"
config = json.loads(generation_path.read_text()) if generation_path.exists() else {}
eos = config.get("eos_token_id")
if eos is None:
    eos = tokenizer.eos_token_id
if isinstance(eos, int):
    eos = [eos]
if not eos:
    raise ValueError("未找到有效的 EOS token")

if args.chat:
    chat(model_dir, tokenizer, eos, Path(args.binary).resolve())
else:
    prompts = ["What is 2+2?", "Name a color.", "Say hello.", "Capital of France?"]
    _enc = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    tokens = [[int(x) for x in e["input_ids"]] for e in _enc]
    if any(not ids or len(ids) > 512 for ids in tokens):
        raise ValueError("示例输入必须非空且不超过 512 token")

    output = model_dir / "prompts.json"
    output.write_text(json.dumps({"prompts": tokens, "eos_token_ids": eos}, indent=2))
    print(f"已生成 {output}")
    for prompt, ids in zip(prompts, tokens):
        print(f"{prompt}: {len(ids)} token")
    print("停止 token:", eos)
