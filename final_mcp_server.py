import argparse
import json
import socket
import sys
import torch
from dataclasses import dataclass
from typing import Optional

# 필요에 맞게 경로 수정
from bitnet_finetune.src.model.tokenizer import BitnetTokenizer
from transformers import AutoModelForCausalLM

@dataclass
class AppCfg:
    model_dir: str
    host: str
    port: int
    cpu: bool
    dtype: str
    offline: bool
    trust_remote_code: bool
    max_new_tokens: int
    temperature: float
    top_p: float

def parse_args():
    p = argparse.ArgumentParser(description="BitNet TCP 서버 (서버 터미널에서 프롬프트 입력)")
    p.add_argument("--model-dir", required=True, help="BitNet 모델 디렉터리")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=6699)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dtype", choices=["auto", "float16", "float32"], default="float32")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)  # 결정적 출력 권장
    p.add_argument("--top-p", type=float, default=0.95)
    return p.parse_args()

def resolve_device(force_cpu: bool) -> str:
    if force_cpu:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"

def resolve_dtype(device: str, dtype_flag: str):
    if dtype_flag == "float16":
        return torch.float16
    if dtype_flag == "float32":
        return torch.float32
    return torch.float16 if device == "cuda" else torch.float32

def load_model_and_tokenizer(cfg: AppCfg):
    if cfg.offline:
        import os
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    device = resolve_device(cfg.cpu)
    torch_dtype = resolve_dtype(device, cfg.dtype)

    print(f"[server] loading model from {cfg.model_dir}  device={device} dtype={torch_dtype}")
    tok = BitnetTokenizer.from_pretrained(
        cfg.model_dir, use_fast=False, local_files_only=True, trust_remote_code=cfg.trust_remote_code
    )
    if tok.pad_token_id is None:
        if tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.add_special_tokens({"pad_token": "<|pad|>"})

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_dir,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None,
        local_files_only=True,
        trust_remote_code=cfg.trust_remote_code,
    )
    if model.get_input_embeddings().weight.size(0) != len(tok):
        model.resize_token_embeddings(len(tok))
    if device != "cuda":
        model.to(device)
    model.eval()
    return tok, model

def generate_text(tok, model, user_prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
    messages = [
        {"role": "user", "content": user_prompt}
    ]
    chat_prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(chat_prompt, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id

    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-6),
            top_p=top_p,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
    in_len = enc["input_ids"].shape[1]
    gen = out[0][in_len:]
    text = tok.decode(gen, skip_special_tokens=True).strip()
    return text

def send_ndjson(conn: socket.socket, obj: dict):
    data = json.dumps(obj, ensure_ascii=False) + "\n"
    conn.sendall(data.encode("utf-8"))

def serve(cfg: AppCfg):
    tok, model = load_model_and_tokenizer(cfg)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((cfg.host, cfg.port))
        s.listen(1)
        print(f"[server] listening on {cfg.host}:{cfg.port} (클라이언트 접속 대기)")

        conn, addr = s.accept()
        with conn:
            print(f"[server] client connected from {addr}")

            send_ndjson(conn, {"type": "hello", "msg": "connected"})
            print("서버 터미널에 프롬프트를 입력하세요. 종료하려면 Ctrl+C")

            while True:
                try:
                    user_prompt = input("> ").strip()
                    if not user_prompt:
                        continue

                    reply = generate_text(
                        tok, model, user_prompt,
                        max_new_tokens=cfg.max_new_tokens,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p
                    )
                    send_ndjson(conn, {"type": "result", "text": reply})

                except KeyboardInterrupt:
                    print("\n[server] 종료")
                    send_ndjson(conn, {"type": "bye"})
                    break
                except Exception as e:
                    send_ndjson(conn, {"type": "error", "error": str(e)})
                    print(f"[server] error: {e}", file=sys.stderr)

def main():
    args = parse_args()
    cfg = AppCfg(
        model_dir=args.model_dir,
        host=args.host,
        port=args.port,
        cpu=args.cpu,
        dtype=args.dtype,
        offline=args.offline,
        trust_remote_code=args.trust_remote_code,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    serve(cfg)

if __name__ == "__main__":
    main()
