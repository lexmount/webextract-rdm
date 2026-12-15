"""One-Command Public Uploader for WebExtract-Jev Model & Interactive Space to Hugging Face (`Lexmount`).

Usage (run on GPU host holding the merged model directory, with HF_TOKEN exported):
  HF_TOKEN="hf_xxx_with_Lexmount_write" python3 hf_release/push_to_huggingface.py \
    --model-dir ./data/models/WebExtract-Jev-Qwen4-35B-A3B-soup-sft \
    --model-repo Lexmount/WebExtract-Jev-Qwen4-35B-A3B \
    --space-repo Lexmount/WebExtract-Jev-Demo
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--model-repo", default="Lexmount/WebExtract-Jev-Qwen4-35B-A3B")
    ap.add_argument("--space-repo", default="Lexmount/WebExtract-Jev-Demo")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--skip-space", action="store_true")
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Export HF_TOKEN with write permission on the target Hugging Face namespace.")

    api = HfApi(token=token)
    who = api.whoami()
    role = (who.get("auth", {}).get("accessToken", {}) or {}).get("role", "unknown")
    print(f"[HF] Authenticated as user={who.get('name')} (token_role={role})", flush=True)

    if not args.skip_model:
        assert args.model_dir.is_dir(), f"Model dir not found: {args.model_dir}"
        card_src = args.repo_root / "hf_release" / "MODEL_CARD_README.md"
        lic_src = args.repo_root / "LICENSE"
        print(f"[HF] Creating/verifying PUBLIC model repo: {args.model_repo}", flush=True)
        api.create_repo(repo_id=args.model_repo, repo_type="model", private=False, exist_ok=True)
        # Copy clean README.md & LICENSE into model_dir (overwriting any internal draft README)
        shutil.copyfile(card_src, args.model_dir / "README.md")
        if lic_src.exists():
            shutil.copyfile(lic_src, args.model_dir / "LICENSE")
        print(f"[HF] Uploading merged model weights & calibrated head from {args.model_dir} ...", flush=True)
        api.upload_large_folder(
            repo_id=args.model_repo,
            repo_type="model",
            folder_path=str(args.model_dir),
            ignore_patterns=["*.aria2", "*.tmp", "__pycache__/*", ".DS_Store"],
        )
        print(f"[HF] Model live at: https://huggingface.co/{args.model_repo}", flush=True)

    if not args.skip_space:
        print(f"[HF] Creating/verifying PUBLIC Gradio Space: {args.space_repo}", flush=True)
        api.create_repo(repo_id=args.space_repo, repo_type="space", space_sdk="gradio", private=False, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="we_space_") as tmp:
            sp_dir = Path(tmp)
            shutil.copyfile(args.repo_root / "demo" / "README.md", sp_dir / "README.md")
            shutil.copyfile(args.repo_root / "demo" / "app.py", sp_dir / "app.py")
            shutil.copyfile(args.repo_root / "demo" / "requirements.txt", sp_dir / "requirements.txt")
            if (args.repo_root / "LICENSE").exists():
                shutil.copyfile(args.repo_root / "LICENSE", sp_dir / "LICENSE")
            we_dst = sp_dir / "webextract"
            we_dst.mkdir(parents=True, exist_ok=True)
            for fn in ("__init__.py", "parser.py", "client.py", "rdm_extractor.py", "micro_span_s1.py", "set_decoder.py"):
                src_f = args.repo_root / "webextract" / fn
                if src_f.exists():
                    shutil.copyfile(src_f, we_dst / fn)
                elif fn == "__init__.py":
                    (we_dst / fn).write_text("", encoding="utf-8")
            api.upload_folder(
                repo_id=args.space_repo,
                repo_type="space",
                folder_path=str(sp_dir),
                commit_message="Deploy WebExtract-Jev public interactive demo (Apache-2.0)",
            )
        print(f"[HF] Space Demo live at: https://huggingface.co/spaces/{args.space_repo}", flush=True)


if __name__ == "__main__":
    main()
