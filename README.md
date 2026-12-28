# Domain-Adapted Whisper LoRA ASR Pipeline (`ba_asr`)

ゲーム攻略コミュニティのボイスチャットを議事録化することを目的とし、**実音声を公開したり大規模に収集したりせずに**、既存の ASR モデル（`openai/whisper-large-v3`）をドメイン固有の語彙（固有名詞・略称・戦術用語）へ適応させた実験・エンジニアリングのリポジトリです。

このリポジトリでは、課題の定義から合成データの設計、リーク対策と学習の安定化、統計的仮説検証、さらにローカル環境（VRAM 8GB）での量子化と省メモリな実運用まで、一連の工程を構築し、検証しています。

---

## 1. プロジェクト概要と定量成果

### 背景・課題
- 一般的な音声認識モデル（Whisper large-v3 等）は日常的な日本語に強い一方で、ゲーム特有の固有名詞・略称・戦術表現を一般の漢字や別の語へ誤変換しやすいです（実録音での評価では、Base モデルの用語再現率が **29.91%**、CER が **26.30%** でした）。
- ボイスチャットの実録音を大量に収集・公開することはプライバシー面で困難です。さらに、推論は **ローカルノート PC（RTX 5070 Laptop / VRAM 8GB）** でリアルタイム性を保つ必要があります。

### 主な定量評価の結果（実録音 63 件・2,817 文字・`hotwords` なし）
ローカル環境の 8GB GPU 上で、すべてのモデルを同じ測定回・同じ条件（`faster-whisper` / `cuda` / `int8_float16` / `beam_size=3` / `repetition_penalty=1.05`）で再測定した結果です（2026-12-15 測定）。`hotwords` は、出やすくしたい語を推論時に渡す機能で、この表では使っていません。

| モデル | 全体 CER (Micro) | `normal` CER (6件) | `fast` CER (49件) | `quiet` CER (50件) | ドメイン用語再現率 (過剰出力) | 一般日本語 CER (FLEURS 650件) | 反復暴走 | RTF |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **Base** (`whisper-large-v3`) | 26.30% | 19.48% | 27.74% | 27.33% | 29.91% (67/224, +3) | 4.77% | 0 | 0.0825 |
| **旧パイプライン** (`ckpt-200`, 全層LoRA・合成100%) | 15.97% | 6.93% | 17.46% | 17.66% | 57.14% (128/224, +11) | 未測定 | 0※ | 0.0843 |
| **新パイプライン** (`dec_lora_real25`, Decoder限定LoRA `r=8`) | 16.15% | **3.03%** | 18.00% | 16.75% | 52.23% (117/224, +7) | 4.91% | 0 | 0.0833 |
| **stage1** (Decoder限定LoRA `r=16`・6 種の線形層) | **14.13%** | **3.03%** | **15.56%** | **15.31%** | 71.43% (160/224, +12) | 4.70% | 0 | 0.0872 |
| **stage2** (stage1 ＋ Encoder 上位 9 層 LoRA) | 14.87% | 3.46% | 16.33% | 15.84% | **73.66% (165/224, +9)** | **4.50%** | 0 | 0.0833 |

- **CER**: 文字誤り率です。置き換え、抜け、挿入の文字数の合計を、正解の文字数で割った値で、低いほど正確です。Micro は、全発話の文字をまとめて計算したことを表します。`pt` はパーセントポイントです。
- **モデル名**: 「新パイプライン」は、stage1 より前に作ったモデルです。
- **発話の区分**: `fast` は早口、`quiet` は小声や語尾が小さくなる発話、`normal` はどちらにも当てはまらない発話です。`fast` と `quiet` の両方に当てはまる発話があるため、件数の合計は 63 を超えます。
- **過剰出力**: 用語再現率の括弧内の `+` は、発話ごとに正解の出現回数を超えて出力した用語の延べ数です。
- **反復暴走**: 空白を除き、同じ文字が 9 回以上、または 2〜12 文字のまとまりが 4 回以上続いた発話を数えています。同じ文字 8 回も、同じ 2 文字の 4 回反復として検出されます。
- **RTF**: 処理時間を音声の長さで割った値で、小さいほど速いことを表します。

※旧パイプラインでは、`lr=1e-4` で 1 epoch 学習したモデルが、合成音声の検証データ 100 件のうち 14 件で反復暴走を起こしました。そのため、`lr=5e-5` で学習したモデルの途中のチェックポイント（`ckpt-200`）を手動で採用しています。

- **Base と stage1 の比較**: Base と比べて stage1 では、全体 CER が **-12.18 pt**（95%CI `[-14.76, -9.65]`、符号検定 `p < 0.0001`）、ドメイン用語再現率が **+41.52 pt** でした。
- **新パイプラインと stage1 の比較**: 新パイプラインと比べて stage1 では、全体 CER が **-2.02 pt**（95%CI `[-3.92, -0.11]`、符号検定 `p = 0.16`）、ドメイン用語再現率が **+19.20 pt** でした。全体 CER の改善は、検定の方法によって判断が分かれる大きさです。
- **stage1 と stage2 の比較**: stage1 に対する stage2 の全体 CER の差は +0.75 pt（95%CI `[-0.56, +2.14]`）で、優劣は決められません。Colab（A100）での測定では順位が逆でした（stage1 `14.87%`、stage2 `14.52%`）。

**評価表の読み方（注意）**
- **評価に使った 63 件は開発用のデータです**: 誤りの分析に使った録音なので、未知の録音での精度はこれより低い可能性があります。
- **同じモデルでも、測定する回によって値が変わります**: 「新パイプライン」の全体 CER は、2026-12-11 の測定では `15.41%`、12-15 の測定では `16.15%` でした。この 2 回の間で、63 件中 37 件の出力が変わり、正解ラベルも 1 件修正しています。出力が変わった原因は分かっていません。以前のレポートの数値とは直接比べず、同じ測定回の値どうしで比べてください。
- **一般日本語の CER は、新パイプライン・stage1・stage2 に有利な可能性があります**: この 3 モデルの学習には FLEURS の train を使っています。評価に使ったのは test で、発話は別ですが、同じコーパスです。
- **新パイプラインと比べて stage1・stage2 は挿入誤りが増えています**: 余分に出力された文字数は、新パイプラインの 94 文字に対し、stage1 は 120 文字、stage2 は 143 文字でした。
- **stage1 の改善の要因は切り分けていません**: LoRA の容量、音声拡張、実音声（どちらも FLEURS）の選び方と比率の変更、合成音声 2,000 件の追加、開始トークン二重付与の修正を同時に行っています。

学習条件、誤りの内訳、Colab での結果は [stage1・stage2 の評価レポート](reports/stage1_stage2_report.md) にまとめています。

**参考：`hotwords`（60 語）を併用した以前の実験**
2026-12-11 の測定では、新パイプラインに `hotwords` を併用すると、全体 CER は `15.41%` から `11.61%` に、ドメイン用語再現率は `50.45%` から `76.79%` になりました。ただし、この 60 語は評価に使う 63 件の誤認識を見て選んだもので、本来の使い方（録音前に決めた語彙を渡す）とは異なります。そのため、主な定量評価の結果には含めていません。詳細は [検証レポート](reports/step2_zero_retrain_report.md) を参照してください。

**合成音声での評価（新パイプライン）**
- **テキスト重複のない未知文テスト（合成 200 件）**: Base モデルと比べて新パイプラインでは、CER が `18.50%` から **4.97%** に、用語再現率が `46.63%` から **83.13%** になりました（改善 +119 語、悪化 0 語）。※テキストの重複は排除していますが、文テンプレートの構造と TTS 話者の分布は学習セットと共通です。そのため、未知の話し方や文型に対する汎化性能と比べると、楽観的な値です。

---

## 2. 仮説検証と改善のストーリー

1. **データ生成の数理最適化（線形計画法）**
   - 513 語のドメイン用語に偏りが出ないようにするため、`scipy.optimize.linprog` の min-max 線形計画で各テンプレートの生成回数を最適化しました（全用語の出現回数を最小 24〜最大 36 回に均等化しています）。
   - 単一パス最長一致正規表現を用いて ASR ラベル（`text`）と TTS 読み入力（`text_for_tts`）を分離し、TTS の読み間違いを防ぎながら、モデルが正しい表記を学習できるようにしました。
2. **データ品質とリークの発見・解消**
   - 旧パイプラインを監査したところ、絵文字を除去した後の重複（5.3%）と、`train`/`valid` 間のテキストリーク（8.5%）が見つかりました。
   - そこで、重複除去（564 件を除去）と、正規化キーを用いた **Group Split（8:1:1）** およびアサーション検証を導入し、リークを 0 件にしました。あわせて、48kHz WAV（4.46 GB）を 16kHz モノラル FLAC（815.6 MB）へ変換し、容量を約 1/5.5 に減らして、転送と読み込みの時間を短くしました。
3. **過学習・反復暴走の抑制と VRAM 8GB 向けの配備設計**
   - 合成音声だけで学習すると起きやすい、合成音声の音響への過適合と反復暴走を抑えるため、Colab GPU 上で以下の手法を組み合わせて学習しました。具体的には、**Encoder の完全凍結と Decoder 限定の LoRA**、`audiomentations` と `SpecAugment` によるオンザフライ音声拡張、および一般日本語の実音声のミックスを行っています。
   - 学習後は `merge_and_unload()` を実行したうえで `CTranslate2`（`int8_float16`、1.5 GB）へ変換し、ローカルの 8GB GPU 上で 1 モデルずつ順に読み込みと解放を行う `faster-whisper` の評価基盤を構築しました。
4. **タグ別評価と音響実測によるボトルネックの特定**
   - 実録音 63 件に対して人手でラベルと属性タグ（`normal` / `fast` / `quiet`）を付け、発話単位の対応ありブートストラップ（10,000 回）と符号検定で分析しました。
   - その結果、普通発話は既に実用域にあり（新パイプラインで CER 4.76%、2026-12-11 測定）、実録音の 90.5% を占める `fast` と `quiet`（特に語尾での最大 12.9 dB の減衰や、早口による子音の潰れ）がボトルネックになっていると定量的に特定しました。
   - 即効性のある施策として `hotwords` の語数最適化（18 語と 60 語の比較）を検証しました（語彙は評価データの分析から選んだため、評価データに合わせ込んだ in-sample の結果です）。あわせて、**語尾減衰の `TailFadeAugment`、後段雑音、早口寄りの `TimeStretch`、および Decoder の 6 種の線形層（`r=16`）** を取り入れる形でパイプラインを拡張しました（この方針で学習したモデルが stage1 です）。
5. **コードレビューによる修正**
   - 学習データをバッチにまとめる処理（コレータ）が、labels 先頭の開始トークンを `tokenizer.bos_token_id`（Whisper では `<|endoftext|>`）と比較していたため、開始トークンが除去されず、Decoder 入力で `[SOT, SOT, ja, ...]` のように開始トークン（SOT）が二重になる不具合がありました。これを `decoder_start_token_id` と比較するように修正しました（「新パイプライン」は修正前、stage1 と stage2 は修正後に学習したモデルです）。
   - `GainTransition(-18, -8)` は開始と終了のゲインを同じ範囲から別々に選ぶため、後半の方が大きくなる場合もあります。前半を保ちながら語尾を下げる `TailFadeAugment` に置き換えました。

---

## 3. アーキテクチャ

```mermaid
flowchart LR
    subgraph Local1["1. データ生成・前処理 (Local)"]
        A["用語辞書 + テンプレート\n(LP均等化 / 読み分離)"] --> B["Irodori-TTS 合成\n(vd_v2 30声質 + v3_base)"]
        B --> C["prepare_colab_bundle.py\n重複除去 + Group Split\n16kHz FLAC .tar (815MB)"]
    end

    subgraph Colab["2. 学習・量子化変換 (Google Colab GPU)"]
        C --> D["train_colab_lora.py\nEncoder凍結 + Decoder LoRA\nfast_quiet拡張 + 実音声ミックス"]
        D --> E["merge_and_convert_ct2.py\nmerge_and_unload()\nCT2 int8_float16 (1.5GB)"]
    end

    subgraph Local2["3. 推論・統計評価 (Local RTX 5070 8GB)"]
        E --> F["eval_real_ct2.py\nfaster-whisper 逐次推論\nRTF計測 + hotwords併用"]
        F --> G["eval_labeled_compare.py\nタグ別CER / 最長一致用語評価\nBootstrap 10k & 符号検定"]
    end
```

---

## 4. ディレクトリ構成

```text
ba_asr/
├── README.md                          # 本ファイル（概要・定量成果・使い方）
├── LICENSE                            # MIT License
├── .github/workflows/ci.yml           # py_compile + pytest の軽量 CI（torch 不要）
├── .gitignore                         # 音声・モデル重み・キャッシュ・秘密情報を厳格に除外
├── requirements.txt                   # 学習・量子化変換・推論評価の依存パッケージ
├── colab_runner.ipynb                 # Google Colab で学習から変換までを実行するノートブック
├── run_example.sh                     # 公開サンプル語彙による最小実行デモ
├── configs/
│   └── norm_replacements.json         # 日本語CER・用語評価用の表記ゆれ正規化ルール
├── examples/                          # 公開用サンプル語彙・テンプレート（架空用語）
│   ├── prompts/
│   └── terms/example_terms.json
├── scripts/
│   ├── generate_sentences_lp_v3.py    # 線形計画ベース均等ドメイン文生成
│   ├── template_loader.py             # YAMLテンプレート展開・バリデーション
│   ├── normalize_reading_v2.py        # ドメイン語のみ単一パス読み正規化
│   ├── synthesize_v3.py               # Irodori-TTS 合成ラッパー
│   ├── prepare_colab_bundle.py        # 重複除去・Group Split・16kHz FLACバンドル作成
│   ├── prepare_fast_whisper_synth.py  # 早口(⏩)・囁き(👂)追加合成＋品質フィルタ
│   ├── train_colab_lora.py            # Encoder凍結＋Decoder限定LoRA＋fast_quiet拡張学習
│   ├── train_utils.py                 # torch非依存のコレータ（SOT二重付与修正）・語尾減衰拡張 TailFadeAugment
│   ├── merge_and_convert_ct2.py       # LoRAマージ＆CTranslate2(int8_float16)量子化変換
│   ├── eval_real_ct2.py               # faster-whisper逐次推論・RTF計測・hotwords評価
│   └── eval_labeled_compare.py        # タグ別CER・最長一致用語評価・Bootstrap＆符号検定
├── tests/
│   ├── test_core.py                   # 正規化・CER・用語評価・符号検定・コレータ・語尾減衰
│   └── test_*.py                      # 生成・合成・分割・学習・変換・評価・Colab とシェルの回帰テスト
├── reports/                           # 集計統計のみの公開版（書き起こし本文は非公開）
│   ├── stage1_stage2_report.md        # stage1・stage2 を含む 5 モデル比較（最新）
│   ├── three_way_comparison_report.md # Base vs 旧モデル vs 新モデル 3者比較
│   ├── real63_labeled_prev_vs_curr.md # 実録音63件 正解ラベル付き統計検定レポート
│   └── step2_zero_retrain_report.md   # 再学習ゼロ施策（hotwords 18語 vs 60語）検証レポート
└── docs/
    ├── pipeline_architecture.md       # 旧→新パイプライン比較・音響実測・設計トレードオフ分析
    └── future_roadmap.md              # 動的hotwords生成・LLM音韻ベース誤り訂正の設計構想
```

---

## 5. クイックスタート

### セットアップ
Python 3.11 または 3.12 を使用し、以下のコマンドはリポジトリのルートで実行します。
```bash
# 軽量テストのみ（GPU・torch 不要。追加依存が必要なテストはスキップ）
python3 -m pip install numpy pytest PyYAML scipy soundfile
python3 -m pytest -q

# パイプライン全体を使う場合は、先に環境に合う PyTorch を用意してください。
# Colab の PyTorch はプリインストール済みです。
python3 -m pip install -r requirements.txt
```

### ① 公開サンプルデータでの生成・バンドル化デモ
```bash
MIN_COUNT=1 LIMIT=20 SYNTH_LIMIT=5 bash run_example.sh
```
Python の依存は上記の requirements.txt を使います。合成まで行う場合は [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)、`uv`、対応する GPU が必要です。`IRODORI_TTS_DIR` の既定はリポジトリ直下の `Irodori-TTS` です。別の場所に導入した場合は `export IRODORI_TTS_DIR=/path/to/Irodori-TTS` を設定してください。ディレクトリがなければ文生成と読み変換で正常終了し、tar は作られません。

5 件の合成は動作確認用です。5 件がすべて別のグループなら、分割は train 4、valid 0、test 1 になります（句読点や空白だけが違う文は同じグループです）。学習には十分な件数を用意し、バンドル作成時の各 split の件数を確認してください。デモの保存先は `work/example/example_bundle.tar` です。合成は途中再開を有効にしているため、入力・設定・件数を変える場合は新しい `WORK_DIR` を指定してください。

### ② Google Colab での学習〜CTranslate2 変換
※以下は stage1 に近い設定ですが、同じではありません。stage1 では、学習データの 15% を実音声の FLEURS とし、合成音声も 2,000 件追加しています。stage1 の学習と stage2（Encoder 上位層の LoRA）に使ったコードは、このリポジトリにはまだ含めていません。なお、評価表の「新パイプライン」は `--lora-r 8 --lora-alpha 16 --target-modules q_proj v_proj --aug-profile v1_default --real-speech-dataset google/fleurs --real-speech-config ja_jp --real-speech-ratio 0.25` に近い設定です。学習後に開始トークンの不具合を直しているため、現在のコードでは完全には再現できません。また、同じ文の音声を 1 件だけ使うため FLEURS は 1,332 件しか採れず、実際の比率は約 16% でした。

Colab（L4 / A100 / T4）では、Drive の `MyDrive/ba_asr/code/` に `scripts/` と `requirements.txt`、`MyDrive/ba_asr/` に学習用の `colab_bundle.tar` を置き、`colab_runner.ipynb` を実行します。データや条件を変える際は `RUN_NAME` も変更してください。

CLI では tar を `/content/dataset` に展開し、直下に `audio/` と `manifests/` がある状態から始めます。実音声の自動取得は外部のデータセットスクリプトの実行を許可する場合があります。取得を行わない場合は `--real-speech-ratio 0` にするか、手元の `--real-speech-jsonl` と `--real-speech-audio-root` を指定できます。実際の取得元と件数は出力先の `run_config.json` で確認できます。
```bash
# Decoder の 6 種の線形層 (r=16) + fast_quiet 拡張 + 実音声 12% ミックス
python3 scripts/train_colab_lora.py \
  --train-jsonl /content/dataset/manifests/train.jsonl \
  --valid-jsonl /content/dataset/manifests/valid.jsonl \
  --audio-root /content/dataset \
  --output-dir outputs/whisper_large_v3_dec6_r16_fq_real12 \
  --model-name openai/whisper-large-v3 \
  --model-dtype auto \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.1 \
  --target-modules q_proj k_proj v_proj out_proj fc1 fc2 \
  --aug-profile fast_quiet \
  --real-speech-ratio 0.12

# LoRA マージ & CTranslate2 変換。変換先には新しいディレクトリ名を指定する。
# --smoke-test-manifest 等がない場合の動作確認には 1.5 秒の無音を使う。
python3 scripts/merge_and_convert_ct2.py \
  --base-model openai/whisper-large-v3 \
  --adapter-dir outputs/whisper_large_v3_dec6_r16_fq_real12 \
  --output-dir models/whisper_lora_ct2_int8_float16 \
  --quantization int8_float16
```

### ③ ローカル 8GB GPU での推論評価・統計検定
音声・正解ラベル・学習済みモデルは配布していません。自分で用意した評価用音声を `data/eval_recordings/` に置き、変換済みモデルを下記の場所に配置します。公開例の辞書を使った値は冒頭の表とは比較できません。

```bash
# Base vs CT2 LoRA の逐次推論（VRAM節約のため1モデルずつロード→解放）
python3 scripts/eval_real_ct2.py \
  --base-model large-v3 \
  --lora-model models/whisper_lora_ct2_int8_float16 \
  --recordings-dir data/eval_recordings \
  --terms-json examples/terms/example_terms.json \
  --compute-type int8_float16 --run-name demo

# data/eval_labels.csv に filename,ref,tag の列を用意する。
# 正解が未設定なら outputs/eval_reports/demo_labels_template.csv を別名でコピーし、
# ref を埋めて tag 列を追加する。複数タグは CSV 内で "fast,quiet" のように囲む。
# 正解のない行は比較から外れる。認識結果は直前の推論の JSON から読み込む。
python3 scripts/eval_labeled_compare.py \
  --labels data/eval_labels.csv \
  --summary-a outputs/eval_reports/demo_summary.json --field-a base --name-a Base \
  --summary-b outputs/eval_reports/demo_summary.json --field-b lora --name-b LoRA \
  --terms-json examples/terms/example_terms.json \
  --replacements configs/norm_replacements.json
```

推論直後の簡易集計では空白と一部の句読点を除き、用語は発話ごとに同一語をまとめ、認識文に含まれるかで判定します。後段の比較では NFKC・小文字化・記号除去・置換表を適用し、用語は最長一致で延べ回数を数えます。このため、同じ出力でも両者の CER や用語再現率が異なることがあります。`--hotwords` と `--initial-prompt` は両モデルに適用されます。条件を変えるときは `--run-name` も変えてください。

---

## 6. 詳細ドキュメント・評価レポート

- **設計・検証ドキュメント**
  - [docs/pipeline_architecture.md](docs/pipeline_architecture.md)：旧パイプラインと新パイプラインの設計比較、実録音 63 本の音響実測、およびトレードオフ分析をまとめています。
  - [docs/future_roadmap.md](docs/future_roadmap.md)：動的な `hotwords` の設計、決定論的置換とローカル LLM による音韻ベース誤り訂正の構想、および接続ポイントをまとめています。
- **定量評価レポート**
  - [reports/stage1_stage2_report.md](reports/stage1_stage2_report.md)：stage1・stage2 を含む 5 モデルの比較、学習条件、および一般日本語の忘却検査の結果です（最新）。
  - [reports/three_way_comparison_report.md](reports/three_way_comparison_report.md)：Base、旧モデル、新モデルの 3 モデル比較レポートです。
  - [reports/real63_labeled_prev_vs_curr.md](reports/real63_labeled_prev_vs_curr.md)：実録音 63 件のラベル付きデータを用いた統計検定（タグ別 CER・最長一致用語再現率）の結果です。
  - [reports/step2_zero_retrain_report.md](reports/step2_zero_retrain_report.md)：再学習を行わない施策（`hotwords` 18 語と 60 語の比較）の統計検定結果です。

---

## 7. データ公開方針・ライセンス

本リポジトリには以下を**一切含めません**。`.gitignore` には標準の保存先や出力名を登録しています。独自のファイル名や保存先は自動で除外できないため、公開前に内容を確認してください。評価の JSON、CSV、Markdown は発話別の本文を含み得ます。推論条件にはプロンプトや用語リストも残るため、集計値だけを別に取り出して公開してください。
- 実録音音声・ボイスチャットログ・合成済み音声ファイル（`.wav`, `.flac` 等）
- 実録音の書き起こし本文・発話単位の出力（`reports/` は集計統計のみ）
- 学習済み LoRA 重み・Whisper モデル重み・CTranslate2 バイナリ
- 外部コーパス（ReazonSpeech / FLEURS 等）のダウンロードキャッシュ
- コミュニティ固有の非公開語彙・API キー・認証情報

Irodori-TTS による合成音声の生成では、参照音声を一切使用しておらず、特定の人物の声質もまねていません。本リポジトリのコードは [MIT License](LICENSE) で公開しています。外部モデル・ライブラリ（OpenAI Whisper, Irodori-TTS, Hugging Face Transformers, PEFT, CTranslate2, faster-whisper）のライセンスは各公式リポジトリに従います。
