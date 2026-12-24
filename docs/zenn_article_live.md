---
title: "LLM-jp-Moshi-v1.1とDatabricksのサーバーレスGPUで、ブラウザからリアルタイムに会話してみた"
emoji: "🎙️"
type: "tech"
topics: ["databricks", "moshi", "llmjp", "speech", "ssh"]
published: false
---

:::message
個人の検証結果であり、所属組織の公式見解やサポートを示すものではありません。
:::

## はじめに

2026 年 12 月 22 日に、国立情報学研究所（NII）の大規模言語モデル研究開発センターが主宰する研究者のコミュニティ LLM-jp が、日本語の音声対話モデル [LLM-jp-Moshi-v1.1](https://huggingface.co/llm-jp/llm-jp-moshi-v1.1-base) を公開しました。相手の話を聞きながら自分も話せる **full-duplex** のモデルで、相づちを打ったり、話の途中で割り込んだりしながら雑談ができます。

こういうモデルの面白さは、実際に話してみないとわかりません。そこで、Databricks の AI Runtime（サーバーレス GPU）で A10 を 1 枚借りてモデルを動かし、手元のノート PC のブラウザからマイクで話しかけてみました。CLI のコマンド 1 つで GPU のマシンに SSH で入れるので、GPU を自分で用意しなくても、新しく出たモデルをその日のうちに試せます。

実際に話している様子です。

@[youtube](aTzeIqVhmmc)

![LLM-jp-Moshi の Web 画面。右側に Moshi が話した内容のテキストが表示されている](https://static.zenn.studio/user-upload/b61e39e545d7-20261224.png)

この記事でわかること:

- ブラウザから GPU 上のモデルと話すための構成
- コピーして貼り付けるだけで動く、ステップバイステップの手順
- 日本から米国東部の GPU につないだときの遅延の実測値

手順で使うスクリプトと計測結果は、GitHub の [hiouchiy/llm-jp-moshi-v1-1-on-databricks](https://github.com/hiouchiy/llm-jp-moshi-v1-1-on-databricks) の [`live/`](https://github.com/hiouchiy/llm-jp-moshi-v1-1-on-databricks/tree/main/live) にまとめています。記事に載せたファイルは、リポジトリのものと同じ内容です。

## 構成

```mermaid
flowchart LR
  subgraph PC["手元のノート PC（日本）"]
    B["ブラウザ<br/>マイク・ヘッドホン"]
    S["ssh<br/>localhost:8998"]
  end
  subgraph DBX["Databricks（us-east-1）"]
    W["ワークスペース<br/>SSH トンネル"]
    subgraph GPU["AI Runtime サーバーレス GPU（A10 24GB）"]
      M["moshi.server :3000<br/>Web 画面 + WebSocket"]
      L["LLM-jp-Moshi-v1.1（7B）<br/>+ Mimi（音声 codec）"]
    end
  end
  B <-- "WebSocket（音声とテキスト）" --> S
  S <-- "databricks ssh connect" --> W
  W <--> M
  M <--> L
```

- GPU 側では、Kyutai の [`moshi`](https://github.com/kyutai-labs/moshi) パッケージに入っている `moshi.server` を動かします。Web 画面と、音声をやりとりする WebSocket（`/api/chat`）を 1 つのプロセスで提供します。
- ブラウザはマイクの音声を Opus に圧縮して送り、Moshi の音声とテキストを受け取ります。Moshi は 80 ms を 1 フレームとして、相手の音声を聞きながら自分の音声を 1 フレームずつ作ります。
- ブラウザと GPU の間は、`databricks ssh connect`（[SSH トンネル](https://docs.databricks.com/aws/en/dev-tools/ssh-tunnel)）のポート転送でつなぎます。GPU のポートをインターネットに公開する必要はなく、使えるのは SSH で接続した自分の PC からだけです。
- ブラウザから見ると `http://localhost:8998` なので、マイクの許可もそのまま求められます（ブラウザは localhost を安全な接続として扱います）。

## 必要なもの

- AI Runtime（サーバーレス GPU）を使える Databricks のワークスペース
- [サーバーレス コンピュートへのポート転送](https://docs.databricks.com/aws/en/admin/workspace-settings/port-forwarding-serverless)が有効になっていること（ワークスペースの管理者の設定で、既定で有効です）
- Databricks CLI（今回は v1.30.0 を使いました。SSH トンネルは Beta の機能です）
- マイクとヘッドホン（スピーカーだと、Moshi が自分の声を聞いて反応してしまいます）

## 手順

### 1. CLI でログインする

```bash:手元のPC
databricks auth login --profile <プロファイル名>
```

### 2. ~/.ssh/config にポート転送の設定を書く

`databricks ssh connect` は、`--name` に指定した名前を ssh の接続先の名前として使います。そこで、同じ名前の `Host` に `LocalForward` を書いておきます。こうすると、接続したときに、GPU 側のポート 3000 が手元のポート 8998 に転送されます。

```text:~/.ssh/config（末尾に追記）
Host moshi
    LocalForward 8998 localhost:3000
```

### 3. GPU のマシンに入る

```bash:手元のPC
databricks ssh connect --name moshi --accelerator GPU_1xA10 \
  --environment-version 6 --server-timeout 2h --profile <プロファイル名>
```

- 最初は GPU の割り当てに数分かかります。`Connected!` と表示されたら、そこから先は A10 のマシンのシェルです。
- `--environment-version 6` は、サーバーレス環境のバージョン 6（Python 3.12）です。
- `--server-timeout` でセッションの最長時間を決めておくと、止め忘れても自動で終わります。

### 4. モデルとパッケージを準備する

GPU のシェルに、次の 3 つのブロックを順に貼り付けます。作業用のディレクトリ `~/moshi_live` に、`setup.sh`・`fixkeys.py`・`start_server.sh` の 3 つのファイルができます。中身はリポジトリの [`live/setup.sh`](https://github.com/hiouchiy/llm-jp-moshi-v1-1-on-databricks/blob/main/live/setup.sh)、[`live/fixkeys.py`](https://github.com/hiouchiy/llm-jp-moshi-v1-1-on-databricks/blob/main/live/fixkeys.py)、[`live/start_server.sh`](https://github.com/hiouchiy/llm-jp-moshi-v1-1-on-databricks/blob/main/live/start_server.sh) と同じです。

`setup.sh` は、パッケージのインストールとモデルのダウンロードをします。

```bash:GPUのシェル（1/3）
mkdir -p ~/moshi_live && cd ~/moshi_live
cat > setup.sh <<'EOF'
#!/bin/bash
# Runs on the AI Runtime (serverless GPU) node over SSH. Installs moshi 0.2.2 and the server's deps without touching the
# CUDA stack, downloads the pinned LLM-jp-Moshi-v1.1-base files and fixes the checkpoint's key names.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"   # where fixkeys.py lives
W="$HOME/moshi_live"
mkdir -p "$W/model"; cd "$W"
df -h "$W" | tail -1
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_XET_HIGH_PERFORMANCE=1
# `databricks ssh connect` gives the standard serverless environment (no torch), not the AI environment, so install the
# torch build the AI Runtime verification used (databricks_ai_v6: torch 2.11.0+cu130).
python -c "import torch" 2>/dev/null || { t=$(date +%s); pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130 2>&1 | tail -2; echo "torch install $(( $(date +%s) - t )) s"; }
python - > keep.txt <<'PY'
from importlib.metadata import version, PackageNotFoundError
for p in ("torch", "torchaudio", "torchvision", "numpy", "huggingface-hub"):
    try:
        print(f"{p}=={version(p)}")
    except PackageNotFoundError:
        pass
PY
echo "keep: $(tr '\n' ' ' < keep.txt)"
python -c "import moshi" 2>/dev/null || pip install -q --no-deps "moshi==0.2.2" 2>&1 | tail -2
spec() {  # the version spec moshi 0.2.2 declares for package $1
  python - "$1" <<'PY'
import sys
from importlib.metadata import requires
r = [x.split(";")[0].replace(" ", "") for x in requires("moshi") if x.lower().startswith(sys.argv[1])]
print(r[0] if r else sys.argv[1])
PY
}
MISSING=""
for m in numpy sentencepiece einops safetensors huggingface_hub bitsandbytes; do python -c "import $m" 2>/dev/null || MISSING="$MISSING ${m/_/-}"; done
# moshi 0.2.2 declares sphn>=0.1.4, but its server uses the sphn 0.1 API (read_pcm / read_bytes), so stay below 0.2.
python -c "import sphn" 2>/dev/null || MISSING="$MISSING sphn<0.2"
python -c "import aiohttp" 2>/dev/null || MISSING="$MISSING $(spec aiohttp)"
if [ -n "$MISSING" ]; then echo "installing:$MISSING"; pip install -q -c keep.txt $MISSING 2>&1 | tail -3; fi
python - <<'PY'
from importlib.metadata import version
print({p: version(p) for p in ("moshi", "sphn", "aiohttp", "torch", "bitsandbytes", "numpy", "sentencepiece", "safetensors", "huggingface-hub")})
PY
python - <<'PY'
import os, shutil, time
from huggingface_hub import hf_hub_download
REPO, REV = "llm-jp/llm-jp-moshi-v1.1-base", "6a1dccb7f91bb882a97b0aa36ded9dbeaa2008be"
t = time.time()
for f in ["config.json", "model.safetensors", "tokenizer_spm_32k_3.model", "tokenizer-e351c8d8-checkpoint125.safetensors", "LICENSE"]:
    p = hf_hub_download(REPO, f, revision=REV, local_dir="model")
    if os.path.islink(p):
        real = os.path.realpath(p); os.unlink(p); shutil.copyfile(real, p)
    print(f, os.path.getsize(p))
print(f"download {time.time() - t:.1f} s")
PY
python "$HERE/fixkeys.py" model/model.safetensors
echo SETUP_DONE
EOF
```

`setup.sh` がしていること:

- torch 2.11.0（CUDA 13.0 版）を入れる
- `moshi` 0.2.2（Model Card の指定）を依存関係の指定なし（`--no-deps`）で入れ、足りないパッケージだけを足す。`moshi` 0.2.2 が宣言している `torch<2.7` は使わず、torch 2.11 のまま動かします。また、`moshi` 0.2.2 のサーバーは sphn 0.1 系の API を使うので、sphn は 0.2 未満にします
- モデルのファイル（約 15.8GB）を、記事の検証に使った revision に固定してダウンロードする
- 重みのテンソル名を `moshi` が読める名前に直す（次の `fixkeys.py`）

`fixkeys.py` は、重みのテンソル名を直すスクリプトです。公開されている `model.safetensors` は、166 個のテンソルが `gating.linear_in_weight` のような名前になっていて、`moshi` 0.2.x が期待する `gating.linear_in.weight` と合いません。そのままでは `moshi.server` が名前の不一致で読み込みに失敗します。新旧の名前は同じ文字数なので、ファイル先頭のヘッダー（JSON）だけを書き換えます。テンソルのデータには触れないので、15GB のファイルでも一瞬で終わります。

```bash:GPUのシェル（2/3）
cat > fixkeys.py <<'EOF'
"""Rename the 166 tensors of LLM-jp-Moshi-v1.1 that moshi 0.2.x's strict loader rejects
(`gating.linear_in_weight` -> `gating.linear_in.weight`, `self_attn.out_proj_weight` -> `self_attn.out_proj.weight`).
The new names have the same length, so only the safetensors header is rewritten in place (tensor data untouched).
Same logic as common/moshi_common.py in the verification repo. Stdlib only."""
import json
import re
import struct
import sys


def remap(k):
    k = re.sub(r"\.gating\.(\d+\.)?linear_(in|out)_weight$", lambda m: f".gating.{m.group(1) or ''}linear_{m.group(2)}.weight", k)
    return re.sub(r"\.self_attn\.out_proj_weight$", ".self_attn.out_proj.weight", k)


def fix(path):
    with open(path, "r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        renamed = sum(1 for k in header if k != "__metadata__" and remap(k) != k)
        if renamed:
            new = {(k if k == "__metadata__" else remap(k)): v for k, v in header.items()}
            b = json.dumps(new, separators=(",", ":")).encode()
            if len(b) > n:
                raise RuntimeError("renamed header does not fit")
            f.seek(8)
            f.write(b + b" " * (n - len(b)))
    return renamed, len(header) - ("__metadata__" in header)


if __name__ == "__main__":
    r, total = fix(sys.argv[1])
    print(f"renamed {r} of {total} tensor names")
EOF
```

`start_server.sh` は、`moshi.server` をポート 3000 で起動します。

```bash:GPUのシェル（3/3）
cat > start_server.sh <<'EOF'
#!/bin/bash
# Start Kyutai's moshi.server (WebSocket + web UI) with the LLM-jp-Moshi-v1.1-base files that setup.sh prepared.
# It listens on port 3000 of the GPU node; forward it to your laptop with `LocalForward 8998 localhost:3000`.
set -euo pipefail
cd "$HOME/moshi_live"
export HF_HUB_ENABLE_HF_TRANSFER=0
exec python -u -m moshi.server --port 3000 \
  --hf-repo llm-jp/llm-jp-moshi-v1.1-base \
  --moshi-weight model/model.safetensors \
  --mimi-weight model/tokenizer-e351c8d8-checkpoint125.safetensors \
  --tokenizer model/tokenizer_spm_32k_3.model
EOF
```

ファイルができたら、準備を実行します。今回は約 2 分で `SETUP_DONE` と表示されました（torch のインストールが約 50 秒、モデルのダウンロードが 40〜50 秒）。

```bash:GPUのシェル
bash setup.sh
```

### 5. サーバーを起動する

```bash:GPUのシェル
bash start_server.sh
```

モデルの読み込みと warm-up（CUDA graphs の準備）が終わり、`Access the Web UI directly at http://localhost:3000` と表示されたら準備完了です。起動から 1 分ほどでした。表示されるのは GPU 側のポート 3000 ですが、手元の PC では 8998 番に転送されています。

### 6. ブラウザで話しかける

1. ヘッドホンをつけます。
2. 手元の PC のブラウザで `http://localhost:8998` を開きます。
3. **Connect** を押してマイクの使用を許可し、日本語で話しかけます。

Moshi は、接続するとすぐに「こんにちは、なんか気になっている家電はありますか?」のように自分から話題を振ってきます。短く答えると会話が続きやすいです。画面の右側には、Moshi が話している内容がテキストで表示されます。サーバーは 1 度に 1 つの会話しか処理せず、2 つ目の接続は 1 つ目が終わるまで待たされるので、ブラウザのタブは 1 つにしてください。

### 7. 片付ける

- サーバーは `Ctrl+C` で止め、`exit` で GPU のシェルから抜けます。
- GPU のセッションは、最後の接続が切れてから 10 分後（`--shutdown-delay` の既定値）に止まります。すぐに止めたいときは、接続時に表示される run ID を指定して `databricks jobs cancel-run <run ID>` を実行します。
- 手順 2 で `~/.ssh/config` に足した `Host moshi` の設定は、使い終わったら消してかまいません。

## 実際に話してみた

冒頭の動画とスクリーンショットのとおり、家電の話題で 3 分ほど会話が続きました。Moshi は「うん」「はい」と相づちを打ちながらこちらの話を聞き、話に合わせて質問を返してきます。たとえば Databricks の話をしたときは、次のように返ってきました（画面に表示されたテキストのまま）。

> なんか気になっているメーカーのことはありますか?はいうんデータブレークスですか?すみませんそこまでは詳しく知らないですねはいでも種類とかはあまり詳しくなくて

知らないことは知らないと言いながら、話を続けようとしてくれます。最後は「またおすすめの家電があったら、ぜひ教えてください。今日はありがとうございました」と締めくくりました。率直な感想を言うと、ChatGPT や Gemini の音声会話モードと比べると、まだまだという印象です。開発元が試作段階と明記しているとおり、話がかみ合わない場面もありました。それでも、こちらが話している最中に相づちを打ちながら聞いてくれる感覚は新鮮で、full-duplex のモデルならではの面白さがあります。

## 遅延の実測

手元の PC は日本、GPU は米国東部（us-east-1）です。ブラウザと同じ形式（80 ms ごとの Opus）で音声を WebSocket に流すスクリプトを書き、macOS の `say` コマンドで作った日本語の音声（約 7 秒）を送って測りました。GPU 側の処理時間は `moshi.server` のログの値です。測定のスクリプトは [`live/selfcheck/`](https://github.com/hiouchiy/llm-jp-moshi-v1-1-on-databricks/tree/main/live/selfcheck)、結果の全体は [`results/live_selfcheck.json`](https://github.com/hiouchiy/llm-jp-moshi-v1-1-on-databricks/blob/main/results/live_selfcheck.json) にあります。

| 項目 | 値 |
|---|---|
| 手元の PC からワークスペースまでの往復（TCP の接続時間） | 約 185 ms |
| SSH トンネル越しの WebSocket の往復（ping を 0.5 秒おきに 60 回） | p50 188 ms、p95 297 ms |
| 音声を送ってから、同じ時刻の Moshi の音声が手元に届くまで | p50 約 0.5 秒（481〜512 ms） |
| GPU での 1 フレーム（80 ms 分）の処理時間 | 平均 56.5 ms、最大 60.9 ms |
| Web 画面に表示された Latency | 0.634 秒 |

- SSH トンネル越しの往復は、PC とワークスペースの間の往復とほぼ同じでした。トンネル自体が足す遅延は小さく、ほとんどは日本と米国東部の距離によるものです。
- 音声が届くまでの約 0.5 秒は、会話の最初と最後で変わらず、遅れがたまっていくことはありませんでした。ただし、4 回測ったうち 1 回は、途中で通信が一時的に混み、数秒の遅れが出ました。
- GPU の処理は、合計約 13 分の会話のすべてのフレームで 80 ms 以内に終わりました。A10 1 枚で、実時間の会話に十分間に合います。

## ライセンス

- LLM-jp-Moshi-v1.1-base は [Apache License 2.0](https://huggingface.co/llm-jp/llm-jp-moshi-v1.1-base/blob/main/LICENSE) で公開されています。Model Card には、なりすましや詐欺などの悪意ある目的での使用を意図したものではないと書かれています。
- ベースの Moshi と、同梱されている音声 codec の Mimi は Kyutai が [CC-BY 4.0](https://huggingface.co/kyutai/moshiko-pytorch-bf16) で公開しているものです。
- `moshi` パッケージ（推論のコード）は MIT ライセンスです。

## まとめ

日本語の full-duplex 音声対話モデル LLM-jp-Moshi-v1.1 を、Databricks の AI Runtime の A10 1 枚で動かし、手元のブラウザからリアルタイムに会話できました。やったことは、CLI で GPU のマシンに SSH で入り、ポート転送の設定を 1 つ足しただけです。GPU は使う間だけ確保され、セッションを止めれば解放されます。

会話の完成度は、商用の音声会話サービスにはまだ及びません。それでも、こうした full-duplex の音声対話の技術がオープンなモデルとして開発・公開されていること、そしてそれが LLM-jp という国内の取り組みから生まれていることには、大きな意義があると感じています。今後の LLM-jp の活動にも、引き続き注目していきたいと思います。

新しいモデルは毎日のように公開されています。AI Runtime なら、気になったモデルをその日のうちに GPU で動かして、実際に触ってみることができます。音声のように「試してみないとわからない」モデルこそ、ぜひこの方法で試してみてください。

今後の TODO:

- URL を共有して、ほかの人にもブラウザから話してもらえる形にしてみたい
- 冒頭に話題を指定できる `topic-prompted` 版も動かしてみたい
- L40S や H100 で、1 枚の GPU で同時に何人と話せるかを測りたい

ここで紹介したスクリプトと計測結果は、すべて [GitHub のリポジトリ](https://github.com/hiouchiy/llm-jp-moshi-v1-1-on-databricks)にあります。ご自分のワークスペースでも、同じ手順で試してみてください。

## 参考

モデルと開発元:

- [LLM-jp-Moshi-v1.1-base（Model Card）](https://huggingface.co/llm-jp/llm-jp-moshi-v1.1-base)
- [LLM-jp-Moshi-v1.1-topic-prompted（Model Card）](https://huggingface.co/llm-jp/llm-jp-moshi-v1.1-topic-prompted)
- [同時双方向日本語音声対話モデル「LLM-jp-Moshi-v1.1」を公開（国立情報学研究所 大規模言語モデル研究開発センター）](https://llmc.nii.ac.jp/topics/20261222/)
- [LLM-jp-Moshi-v1.1 のプロジェクトページ](https://llm-jp.github.io/llm-jp-moshi/v1.1)
- [LLM-jp（国立情報学研究所 大規模言語モデル研究開発センター）](https://llmc.nii.ac.jp/llm-jp/)

Moshi（Kyutai）:

- [kyutai-labs/moshi（GitHub）](https://github.com/kyutai-labs/moshi): `moshi` パッケージ、`moshi.server`、Web 画面
- [kyutai/moshiko-pytorch-bf16（Hugging Face）](https://huggingface.co/kyutai/moshiko-pytorch-bf16): ベースの Moshi と音声 codec の Mimi

Databricks のドキュメント:

- [AI Runtime](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/)
- [AI Runtime quickstart](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/quickstart)
- [Connect to Databricks using an SSH tunnel](https://docs.databricks.com/aws/en/dev-tools/ssh-tunnel)
- [ssh command group（Databricks CLI）](https://docs.databricks.com/aws/en/dev-tools/cli/reference/ssh-commands)
- [Manage port forwarding to serverless compute](https://docs.databricks.com/aws/en/admin/workspace-settings/port-forwarding-serverless)
- [Authentication for the Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/authentication)
- [jobs command group（Databricks CLI）](https://docs.databricks.com/aws/en/dev-tools/cli/reference/jobs-commands)

その他:

- [保護されたコンテキスト（MDN）](https://developer.mozilla.org/ja/docs/Web/Security/Secure_Contexts): ブラウザが `http://localhost` を信頼できるオリジンとして扱うこと
