# ライブ会話: ブラウザから LLM-jp-Moshi-v1.1 と話す（AI Runtime + SSH トンネル）

AI Runtime（サーバーレス GPU）の A10 で Kyutai の `moshi.server` を動かし、`databricks ssh connect` のポート転送で手元の PC のブラウザからマイクで会話する構成です。2026-12-24（JST）に、日本の PC から us-east-1 の `GPU_1xA10` に接続して確認しました。

```
ブラウザ（マイク・ヘッドホン） ⇄ localhost:8998 ⇄ ssh（LocalForward） ⇄ databricks ssh connect ⇄ GPU ノードの moshi.server :3000
```

## ファイル

| ファイル | 実行する場所 | 内容 |
|---|---|---|
| `setup.sh` | GPU ノード | torch 2.11.0+cu130、`moshi` 0.2.2（`--no-deps`）と必要なパッケージ（`sphn<0.2` など）を入れ、モデル（revision `6a1dccb7`）を `~/moshi_live/model` にダウンロードし、`fixkeys.py` でテンソル名を直す |
| `fixkeys.py` | GPU ノード | 166 個のテンソル名を `moshi` 0.2.x の名前に直す（safetensors のヘッダーだけを書き換える） |
| `start_server.sh` | GPU ノード | `moshi.server` をポート 3000 で起動（Web 画面と WebSocket `/api/chat`） |
| `selfcheck/opus_tool.py` | GPU ノード | テスト音声（24 kHz mono wav）を、ブラウザと同じ 80 ms ごとの Ogg Opus に変換する |
| `selfcheck/ws_probe.py` | 手元の PC（標準ライブラリのみ） | ポート転送越しに WebSocket の往復時間を測り、変換した音声を実時間で送って Moshi の音声とテキストを受け取る |

## 手順

1. 手元の `~/.ssh/config` に追記する（`databricks ssh connect --name moshi` は `moshi` を ssh の接続先の名前として使う）

   ```
   Host moshi
       LocalForward 8998 localhost:3000
   ```

2. GPU のマシンに入る

   ```bash
   databricks ssh connect --name moshi --accelerator GPU_1xA10 --environment-version 6 --server-timeout 2h --profile <profile>
   ```

3. GPU のシェルで、このディレクトリの `setup.sh`・`fixkeys.py`・`start_server.sh` を同じディレクトリに置き、`bash setup.sh`（約 2 分）→ `bash start_server.sh`（起動まで約 1 分）
4. ヘッドホンをつけ、手元のブラウザで `http://localhost:8998` を開いて **Connect** を押す
5. 終わったら `Ctrl+C` → `exit`。GPU のセッションは最後の接続が切れてから 10 分後に止まる。すぐ止めるなら `databricks jobs cancel-run <接続時に表示される run ID>`

## 自己チェック（任意）

```bash
# GPU ノード: テスト音声 + 8 秒の無音を 80 ms ごとの Ogg Opus にする
python selfcheck/opus_tool.py user.wav user.chunks 8
# 手元の PC: user.chunks を取ってきてから、ポート転送越しに送る
python3 -I selfcheck/ws_probe.py --port 8998 --chunks user.chunks --out-json probe.json
```

## 結果

詳細は [`../results/live_selfcheck.json`](../results/live_selfcheck.json)。

| 項目 | 値 |
|---|---|
| PC からワークスペースまでの往復（TCP の接続時間） | 約 185 ms |
| SSH トンネル越しの WebSocket の往復（60 回） | p50 188 ms、p95 297 ms |
| 音声を送ってから、同じ時刻の Moshi の音声が届くまで | p50 481〜512 ms（4 回中 2 回。1 回は通信が一時的に混み数秒、1 回は指標の追加前） |
| GPU での 1 フレームの処理時間（会話 5 回、計 765 秒） | 平均 56.5 ms、最大 60.9 ms、80 ms 超え 0 |
| Web 画面の表示（会話 1 回、2 分 56 秒） | Latency 0.634 秒、Missed audio 14.6 秒 |
