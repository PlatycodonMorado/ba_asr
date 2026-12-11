# Domain-Adapted Whisper LoRA ASR Pipeline (`ba_asr`)

ゲーム攻略コミュニティのボイスチャット議事録化を目的とし、**実音声を公開・大規模収集せずに**既存 ASR モデル（`openai/whisper-large-v3`）をドメイン固有語彙（固有名詞・略称・戦術用語）へ適応させた実験・エンジニアリングリポジトリです。

**課題定義 → 合成データ設計 → リーク対策・学習安定化 → 統計的仮説検証 → 量子化・省メモリ実運用（ローカル VRAM 8GB）** までを一気通貫で構築・検証しています。

---

## 1. プロジェクト概要と定量成果

### 背景・課題
- 一般的な音声認識モデル（Whisper large-v3 等）は日常日本語に強い一方、ゲーム特有の固有名詞・略称・戦術表現を一般の漢字や別語へ誤変換しやすい（実録音評価での Base モデル用語再現率 **28.12%**、CER **26.46%**）。
- ボイスチャットの実録音を大量収集・公開することはプライバシー面で困難であり、さらに推論環境は **ローカルノート PC（RTX 5070 Laptop / VRAM 8GB）** でリアルタイム性を保つ必要がある。

### 主要な定量成果（実録音 63 件・2,816 文字・対応ありブートストラップ 10,000 回＆符号検定）
ローカル 8GB GPU 上で全モデルを同一条件（`faster-whisper` / `cuda` / `int8_float16` / `beam_size=3` / `repetition_penalty=1.05`）で逐次評価した結果です。

| モデル / 条件 | 全体 CER (Micro) | `normal` CER (6件) | `fast` CER (49件) | `quiet` CER (50件) | ドメイン用語再現率 (過剰出力) | 反復暴走 | RTF (速度) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **Base** (`whisper-large-v3`) | 26.46% | 22.94% | 27.44% | 27.52% | 28.12% (63/224, +3) | 0 | 0.0995 |
| **旧パイプライン** (`ckpt-200`, 全層LoRA・合成100%) | 16.12% | 6.06% | 17.64% | 18.10% | 54.02% (121/224, +11) | 0※ | 0.0897 |
| **新パイプライン** (`dec_lora_real25`, Decoder限定LoRA) | 15.41% | 4.76% | 17.24% | 16.28% | 50.45% (113/224, +8) | **0** | **0.0885** |
| **新パイプライン + `hotwords` (60語・再学習ゼロ)** | **11.61%** | **1.73%** | **13.22%** | **12.46%** | **76.79% (172/224, +11)** | **0** | **0.0888** |

※旧パイプラインは 1 epoch 完走時に反復暴走が多発（`lr=1e-4` で 14/100 件）したため途中チェックポイント（`ckpt-200`）を手動採用。新パイプラインは 2 epoch 完走しても反復暴走 0 件。

**評価表の読み方（注意）**
- **`hotwords` の結果は in-sample バイアスを含みます**: 最下段（CER `11.61%`・用語再現率 `76.79%`）で使った 60 語は、この実録音 63 件の誤認識分析を踏まえて選定したリストです。評価データに対する事後最適化を含むため、未知の録音での効果はこれより小さい可能性があります。次のステップとして、録音前に固定した語彙リストを未知の録音で交差検証します。
- **新旧パイプラインの精度差は有意ではありません**: 旧 → 新の CER 差は `-0.71 pt`（95% CI `[-2.95, +1.52]`、`p=0.89`）で、用語再現率は `54.02% → 50.45%` と点推定では低下しています。新パイプラインの主な成果は、**グループ分割によるリーク排除**と、**長文・早口発話でも反復暴走（ハルシネーション）が 0 件という推論の安定性**です。
- **評価済みモデルと最新スクリプト設定は別物です**: 表の「新パイプライン」は `Decoder の q_proj / v_proj・r=8・実音声 25%` で学習したモデルの実測値です。クイックスタートと最新スクリプトの既定（`Decoder 全 6 層・r=16・実音声 12%・開始トークン二重付与バグ修正・語尾減衰拡張`）は、これを発展させた次期学習用レシピで、まだ学習・評価していません。

- **Base → 新パイプライン単体**: 全体 CER **-11.04 pt**（95%CI `[-13.38, -8.58]`, 符号検定 `p < 0.0001`）、普通発話（`normal`）では **CER 4.76%・用語再現率 86.96%・過剰出力 0 件**。
- **新パイプライン → `hotwords` (60語) 併用（再学習ゼロ）**: 全体 CER **-3.80 pt**（95%CI `[-5.82, -1.79]`, `p = 0.0011`）、用語再現率 **+26.34 pt**（`50.45% → 76.79%`）、RTF 悪化ゼロ（約 **11 倍速**）かつ過剰出力の増加を +3 語に抑制（※上記のとおり in-sample バイアスを含む）。
- **テキスト重複のない未知文テスト（合成 200 件）**: Base CER `18.50%` → **4.97%**、用語再現率 `46.63%` → **83.13%**（改善 +119 語 / 退行 0 語）。※テキストの重複は排除していますが、文テンプレートの構造と TTS 話者の分布は学習セットと共通です。そのため、未知の話し方・文型への汎化性能より楽観的な値です。

---

## 2. 仮説検証と改善のストーリー

1. **データ生成の数理最適化（線形計画法）**
   - 513 語のドメイン用語に偏りが出ないよう、`scipy.optimize.linprog` の min-max 線形計画で各テンプレートの生成回数を最適化（全用語の出現回数を最小 24〜最大 36 回に均等化）。
   - ASR ラベル（`text`）と TTS 読み入力（`text_for_tts`）を単一パス最長一致正規表現で分離し、TTS の読み間違いを防ぎつつ正しい表記を学習。
2. **データ品質とリークの発見・根治**
   - 旧パイプライン監査で、絵文字除去後の重複（5.3%）および `train`/`valid` 間のテキストリーク（8.5%）を発見。
   - 重複除去（564 件除去）＋正規化キーによる **Group Split（8:1:1）** とアサーション検証を導入し、リークを 0 件化。あわせて 48kHz WAV（4.46 GB）を 16kHz モノラル FLAC（815.6 MB）へ圧縮し転送・I/O を約 5.5 倍高速化。
3. **過学習・反復暴走の抑制と VRAM 8GB 配備設計**
   - 合成 100% 学習による音響過適合と反復暴走を抑えるため、**Encoder 完全凍結＋Decoder 限定 LoRA**・オンザフライ音声拡張（`audiomentations`＋`SpecAugment`）・一般日本語実音声ミックスを Colab GPU 上で実行。
   - `merge_and_unload()` → `CTranslate2`（`int8_float16`、1.5 GB）へ変換し、ローカル 8GB GPU 上で 1 モデルずつ逐次ロード＆解放する `faster-whisper` 評価基盤を構築。
4. **タグ別評価と音響実測による真のボトルネック特定**
   - 実録音 63 件を人手ラベリング＋属性タグ付け（`normal` / `fast` / `quiet`）＋発話単位の対応ありブートストラップ（10,000 回）と符号検定で分析。
   - 「普通発話は既に実用域（CER 4.76%）であり、実録音の 90.5% を占める `fast`/`quiet`（特に語尾で最大 12.9 dB 減衰＋早口の子音潰れ）がボトルネック」と定量的に特定。
   - 即効施策として `hotwords` 語数最適化（18 語 vs 60 語）を検証し（語彙は評価データの分析から選定したため in-sample）、次期学習向けに **語尾減衰 `TailFadeAugment`＋後段雑音＋早口寄り `TimeStretch`・Decoder 全 6 層 `r=16`・実音声 12%** へパイプラインを拡張。
5. **コードレビューによる修正**
   - 学習コレータが labels 先頭の開始トークンを `tokenizer.bos_token_id`（Whisper では `<|endoftext|>`）と比較していたため除去されず、Decoder 入力が `[SOT, SOT, ja, ...]` になっていた不具合を `decoder_start_token_id` との比較に修正（評価済みモデルはこの修正前の学習）。
   - `GainTransition(-18, -8)` は音声全体を小さくするだけで語尾減衰の再現になっていなかったため、前半を保ち語尾だけを下げる `TailFadeAugment` に置き換え。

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
├── colab_runner.ipynb                 # Google Colab 一気通貫実行ノートブック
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
│   └── test_core.py                   # 正規化・CER・用語評価・符号検定・コレータ・語尾減衰のユニットテスト
├── reports/                           # 集計統計のみの公開版（書き起こし本文は非公開）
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
```bash
pip install -r requirements.txt
# PyTorch はお使いの CUDA 環境に合わせてインストールしてください（Colab ではプリインストール済み）

# ユニットテスト（GPU・torch 不要）
pip install numpy pytest
pytest -q
```

### ① 公開サンプルデータでの生成・バンドル化デモ
```bash
MIN_COUNT=1 LIMIT=20 SYNTH_LIMIT=5 ./run_example.sh
```
※音声合成を行う場合のみ、外部依存として [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) を別途導入し `export IRODORI_TTS_DIR=/path/to/Irodori-TTS` を設定してください。

### ② Google Colab での学習〜CTranslate2 変換
※以下は次期学習用レシピ（未学習・未評価）です。評価表の「新パイプライン」は `--lora-r 8 --target-modules q_proj v_proj --real-speech-ratio 0.25` 相当の設定で学習したモデルです。
`colab_runner.ipynb` を Colab（L4 / A100 / T4）で実行するか、CLI で以下を実行します：
```bash
# Decoder 全6層 (r=16) + fast_quiet 拡張 + 実音声 12% ミックス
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

# LoRA マージ & CTranslate2 (int8_float16) 変換 + faster-whisper 検証
python3 scripts/merge_and_convert_ct2.py \
  --base-model openai/whisper-large-v3 \
  --adapter-dir outputs/whisper_large_v3_dec6_r16_fq_real12 \
  --output-dir models/whisper_lora_ct2_int8_float16 \
  --quantization int8_float16
```

### ③ ローカル 8GB GPU での推論評価・統計検定
```bash
# Base vs CT2 LoRA の逐次推論（VRAM節約のため1モデルずつロード→解放）
python3 scripts/eval_real_ct2.py \
  --base-model large-v3 \
  --lora-model models/whisper_lora_ct2_int8_float16 \
  --recordings-dir data/eval_recordings \
  --terms-json examples/terms/example_terms.json \
  --compute-type int8_float16

# 正解ラベル付きデータでのタグ別CER・最長一致用語評価・10,000回ブートストラップ検定
python3 scripts/eval_labeled_compare.py \
  --labels data/eval_labels.csv \
  --terms-json examples/terms/example_terms.json \
  --replacements configs/norm_replacements.json
```

---

## 6. 詳細ドキュメント・評価レポート

- **設計・検証ドキュメント**
  - [docs/pipeline_architecture.md](docs/pipeline_architecture.md)：旧→新パイプラインの設計比較、実録音 63 本の音響実測、トレードオフ分析
  - [docs/future_roadmap.md](docs/future_roadmap.md)：動的 `hotwords` 設計・決定論的置換＋ローカル LLM 音韻ベース誤り訂正の構想と接続ポイント
- **定量評価レポート**
  - [reports/three_way_comparison_report.md](reports/three_way_comparison_report.md)：Base vs 旧モデル vs 新モデルの 3 者比較
  - [reports/real63_labeled_prev_vs_curr.md](reports/real63_labeled_prev_vs_curr.md)：実録音 63 件のラベル付き統計検定（タグ別 CER・最長一致用語再現率）
  - [reports/step2_zero_retrain_report.md](reports/step2_zero_retrain_report.md)：再学習ゼロ施策（`hotwords` 18 語 vs 60 語）の統計検定結果

---

## 7. データ公開方針・ライセンス

本リポジトリには以下を**一切含めません**（`.gitignore` にて除外済み）：
- 実録音音声・ボイスチャットログ・合成済み音声ファイル（`.wav`, `.flac` 等）
- 実録音の書き起こし本文・発話単位の出力（`reports/` は集計統計のみ）
- 学習済み LoRA 重み・Whisper モデル重み・CTranslate2 バイナリ
- 外部コーパス（ReazonSpeech / FLEURS 等）のダウンロードキャッシュ
- コミュニティ固有の非公開語彙・API キー・認証情報

合成音声生成における Irodori-TTS の利用では参照音声（特定人物の声質模倣）を一切使用していません。本リポジトリのコードは [MIT License](LICENSE) で公開しています。外部モデル・ライブラリ（OpenAI Whisper, Irodori-TTS, Hugging Face Transformers, PEFT, CTranslate2, faster-whisper）のライセンスは各公式リポジトリに従います。
