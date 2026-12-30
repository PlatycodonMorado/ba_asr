# ゲーム用語に強い日本語音声認識（`ba_asr`）

ゲーム中の通話を書き起こして議事録を作ると、キャラクター名や略称、戦術用語が音の似た日常語に置き換わることがあります。この誤りを減らすため、ゲーム用語を含む文の読み上げ音声を合成し、一般的な日本語の公開音声データと組み合わせて音声認識モデルを追加学習しました。ゲームの録音は学習に使っていません。

使用したモデルは Cohere Transcribe 2（2B）です。元の重みを固定し、追加した小さな行列だけを学習する手法（LoRA）を使いました。音声を認識するときには、ゲーム用語を含む候補に加点します（contextual biasing）。

**実験結果の詳細**は[図入りの実験記録](https://platycodonmorado.github.io/ba_asr/)と[論文形式の本文](docs/domain_adaptation_report.md)をご覧ください。

**コードを試す方**は、まず Cohere Transcribe 2 の[実行環境と入力ファイル](#実行環境と入力ファイル)をご確認ください。学習済みの重みがあれば、[認識と採点](#認識と採点)から始められます。旧版の Whisper large-v3 の使い方は第5節にまとめました。

---

## 1. モデルの選定と評価結果

筆者が録音した464本の音声で認識精度を比較しました。正解文は合計17,521文字で、用語は延べ761回登場します。モデルや設定の選定にも同じ464本を使いました。

| モデルと設定 | 文字誤り率（CER） | 用語の再現率 | 用語の適合率 | 誤検出 | 一般音声の CER（FLEURS 650本） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whisper large-v3（追加学習なし） | 32.25% | 38.4% | 96.1% | 12回 | 4.44% ※ |
| Whisper 12/28版（合成音声で学習） ＋ 加点の強さ 2 | 20.26% | 73.6% | 91.7% | 51回 | 8.17% |
| Cohere Transcribe 2 2B（追加学習なし） | 22.96% | 46.5% | 97.5% | 9回 | 2.27% |
| **Cohere 条件10 ＋ 加点の強さ 5** | **11.31%** | **85.0%** | **93.0%** | **49回** | **2.26%** |
| **Cohere 条件19 ＋ 加点の強さ 5** | **11.52%** | **85.8%** | **92.4%** | **54回** | **2.44%** |

どのモデルでも、認識の各段階で残す候補の数（ビーム幅）を3に設定しました。一般音声の CER は、※印の値だけを CTranslate2 で測定し、ほかは Transformers で測定しました。

- **文字誤り率（CER）**は、文字の置換、脱落、挿入の合計を正解文の文字数で割った値です。低いほど正確です。
- **用語の再現率**は、正解文に延べ761回登場する用語のうち、認識結果の対応する位置で読みが一致した割合です。
- **用語の適合率**は、認識結果に現れた用語のうち、正しく認識できたものの割合です。計算式は「正しく認識した回数 ÷（正しく認識した回数＋誤検出の回数）」です。
- **誤検出**は、認識結果に現れた用語が、正解文のどの用語にも対応しなかった回数です。

用語の採点対象は、学習に使った513語です。認識時に加点する650語のうち、学習に使わなかった名字137語は再現率の計算から除きました。

追加実験では、条件10の合成音声10,082本のうち4,848本に雑音や残響を加えて学習しました。加点の強さを5、ビーム幅を3にすると、CER は10.79%、再現率は86.5%、適合率は92.5%、誤検出は53回でした。[論文形式の本文](docs/domain_adaptation_report.md)の第11.1節には、測定環境をそろえて加点なしで比較した結果と、一般音声での評価結果も掲載しています。

### 条件10と条件19

どちらの条件でも、ゲーム用語を含む合成音声10,082本と、日本語の文を人が読み上げた音声（FLEURS 日本語版）1,589本を使いました。評価には600ステップ目のチェックポイントを使いました。

| | 条件10 | 条件19 |
| --- | --- | --- |
| 学習方法 | 合成音声と FLEURS を混ぜて、エンコーダーとデコーダーを同時に更新 | 2種類の音声を交互に使い、合成音声では両方を、FLEURS ではエンコーダーだけを更新 |
| 加点の強さが5のときの特徴 | 文字の誤りと用語の誤検出が少なく、一般音声でも CER が低い | 用語の見落としが少ない |

24通りの学習条件ごとに、加点なしでの CER の最小値を求め、その値が小さい順に2条件を選びました。LoRA の設定は `r=32`、`alpha=16`、学習率は `1e-4`、バッチサイズは16です。埋め込み層（Embedding）と出力層の重みは固定しました。

### 用語への加点の強さを5にした理由

ビームサーチの途中で650語の用語リストを参照し、用語につながる候補に加点します。この方法（contextual biasing）には、追加学習も音声の再認識も必要ありません。

| 強さ | 条件10 CER | 再現率 | 適合率 | 誤検出 | 条件19 CER | 再現率 | 適合率 | 誤検出 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0（なし） | 11.81% | 74.0% | 95.9% | 24回 | 12.03% | 73.7% | 95.6% | 26回 |
| 2 | 11.34% | 80.2% | 95.0% | 32回 | 11.33% | 81.6% | 95.7% | 28回 |
| **5** | **11.31%** | **85.0%** | **93.0%** | **49回** | **11.52%** | **85.8%** | **92.4%** | **54回** |
| 8 | 24.69% | 85.8% | 46.9% | 739回 | 28.95% | 85.8% | 43.3% | 855回 |

加点の強さを5にすると、どちらの条件でも目標の再現率85%に達しました。8まで上げると、誤検出が急増しました。

### ビーム幅と処理時間

条件10で加点の強さを5に固定し、ビーム幅を1から10まで変えて比較しました。処理時間は、Colab の L4 で音声464本をすべて認識するのにかかった時間です。

| ビーム幅 | CER | 再現率 | 適合率 | 誤検出 | 処理時間 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.19% | 76.7% | 94.2% | 36回 | 81秒 |
| **3** | **11.33%** | **85.3%** | **93.0%** | **49回** | **91秒** |
| 7 | 10.87% | 86.6% | 92.8% | 51回 | 98秒 |
| 10 | 10.72% | 87.6% | 92.5% | 54回 | 104秒 |

ビーム幅を3から7に広げると、CER は0.46ポイント下がり、処理時間は7秒延びました。幅5と6では、同じ語句を繰り返す出力が1本ありました。実際の運用ではビーム幅を3とし、条件19でも3を使いました。

条件10で加点の強さを5、ビーム幅を3にしたときの CER は、加点の強さを変えた実験では11.31%、ビーム幅を変えた実験では11.33%でした。

---

## 2. プログラムの一覧と入出力

現行版の [`scripts/`](scripts/) には、学習文の作成から Cohere Transcribe 2 の追加学習、音声認識、採点までを行う6本のプログラムがあります。

| 順番 | プログラム | 入力 | 出力 |
| --- | --- | --- | --- |
| 1 | [sentences.py](scripts/sentences.py) | 用語辞書、文の型 | 学習文と話し方を記録した `sentences.jsonl` |
| 2 | [synthesize.py](scripts/synthesize.py) | 学習文、声質の設定、合成モデル、参照用の合成音声 | 音声ファイルと目録 `audio.jsonl` |
| 3 | [quality.py](scripts/quality.py) | 音声の目録、音素認識モデル | 検査結果と学習に使う音声の目録 `selected.jsonl` |
| 4 | [train.py](scripts/train.py) | ベースモデル、合成音声と FLEURS の目録 | 学習した LoRA の重み `step-*.pt` |
| 5 | [recognize.py](scripts/recognize.py) | ベースモデル、LoRA の重み、用語辞書、評価用音声の目録 | 発話ごとの認識結果 `predictions.jsonl` |
| 6 | [score.py](scripts/score.py) | 用語辞書、正解文、認識結果 | 文字誤り率と用語の認識成績（標準出力） |

[`legacy/whisper_v1/`](legacy/whisper_v1/) には、旧版の Whisper large-v3 の学習・変換・評価に使ったコード、用語のサンプル、ノートブック、テストがあります。[設計と実験の経緯](docs/pipeline_architecture.md)も公開しています。

---

## 3. ディレクトリ構成

```text
ba_asr/
├── README.md                             # このファイル。概要、評価結果、使い方を掲載
├── LICENSE                            # MIT License
├── .github/workflows/ci.yml              # torch を使わずに py_compile と pytest を実行する軽量な CI
├── .gitignore                            # 音声、モデルの重み、キャッシュ、秘密情報をバージョン管理から除外
├── scripts/                           # 現行版（Cohere Transcribe 2）
│   ├── sentences.py                   # 学習文を作り、話し方を割り当てる
│   ├── synthesize.py                  # Irodori-TTS で音声を合成する
│   ├── quality.py                        # 音素の挿入や脱落、高音の有無を調べ、必要に応じて再合成する
│   ├── train.py                          # 条件10または条件19で LoRA の重みを学習する
│   ├── recognize.py                   # 用語に加点しながら音声を認識する
│   └── score.py                          # 文字誤り率、用語の再現率と適合率、誤検出の回数を集計する
├── legacy/whisper_v1/                 # 旧版（Whisper large-v3）
│   ├── requirements.txt                  # 学習、量子化、変換、推論、評価に必要なパッケージ
│   ├── colab_runner.ipynb                 # Google Colab で学習から変換までを実行するノートブック
│   ├── run_example.sh                    # 公開用のサンプル用語を使った最小構成の実行例
│   ├── configs/
│   │   └── norm_replacements.json        # 日本語の CER と用語の評価で表記の揺れをそろえるルール
│   ├── examples/                         # 架空の用語を使ったサンプル辞書とテンプレート
│   │   ├── prompts/
│   │   └── terms/example_terms.json
│   ├── scripts/
│   │   ├── generate_sentences_lp_v3.py   # 線形計画法で各用語の出現回数をそろえながら文を作る
│   │   ├── template_loader.py            # YAML テンプレートを展開し、内容を検証する
│   │   ├── normalize_reading_v2.py       # 文を一度走査し、ゲーム用語だけを読みに変換する
│   │   ├── synthesize_v3.py              # Irodori-TTS を呼び出して音声を合成する
│   │   ├── prepare_colab_bundle.py       # 重複を除き、グループ単位で分割して 16 kHz の FLAC 形式でまとめる
│   │   ├── prepare_fast_whisper_synth.py # 早口とささやき声の音声を追加で合成し、長さを調べる
│   │   ├── train_colab_lora.py           # エンコーダーを固定し、fast_quiet でデータを拡張してデコーダーだけを LoRA で学習する
│   │   ├── train_utils.py                # torch 不要のコレータ（SOT の重複を修正済み）と語尾の音量を下げる TailFadeAugment
│   │   ├── merge_and_convert_ct2.py      # LoRA の重みを統合し、量子化して CTranslate2 形式（int8_float16）に変換する
│   │   ├── eval_real_ct2.py              # faster-whisper で順に推論し、RTF を測定して hotwords の効果を評価する
│   │   └── eval_labeled_compare.py       # タグ別の CER と最長一致による用語の認識精度を調べ、ブートストラップ法と符号検定を適用する
│   └── tests/
│       ├── test_core.py                  # 正規化、CER、用語評価、符号検定、コレータ、語尾の減衰をテストする
│       └── test_*.py                     # 文の生成から評価までの各処理と Colab、シェルスクリプトの回帰テスト
├── reports/                              # 集計結果のみを公開し、書き起こし本文は非公開
│   ├── stage1_stage2_report.md           # stage1 と stage2 を含む5モデルの比較
│   ├── three_way_comparison_report.md    # ベースモデル、旧モデル、新モデルの比較
│   ├── real63_labeled_prev_vs_curr.md    # 正解ラベルを付けた録音63本の統計検定結果
│   └── step2_zero_retrain_report.md      # 再学習せずに hotwords に18語を指定した場合と60語を指定した場合を比較
└── docs/
    ├── index.html                        # すべての実験を記録したページ（GitHub Pages 用）
    ├── domain_adaptation_report.md       # 実験記録のもとになった論文形式の本文
    ├── figures/                          # 実験記録に掲載した図
    ├── pipeline_architecture.md       # 学習手順の変更点と録音の音量・話し方の比較
    └── future_roadmap.md                 # 通話ごとに用語を選び、読みを手がかりに誤変換を直す案
```

---

## 4. Cohere Transcribe 2 の実行手順

ここでは条件10を例に説明します。入力ファイルとモデルを手元に用意し、以下の例に合わせて配置してください。別の場所に置く場合は、コマンド内のパスを変更してください。コマンドはすべてリポジトリのルートで実行します。

### 実行環境と入力ファイル

音声の合成、検査、学習、認識には CUDA 対応の GPU が必要です。このうち合成、学習、認識には bfloat16 にも対応した GPU を使います。Cohere Transcribe 2（2B）のモデルとプロセッサーは `models/cohere/` に保存してください。

- **学習・認識**には Python 3.11.14、PyTorch と torchaudio 2.11.0（CUDA 13.0）、Transformers 5.27.1、PEFT 0.19.1、Accelerate 1.16.0 を使います。ほかのパッケージのバージョンは [train.py](scripts/train.py) の冒頭に記載しています。
- **文の生成・音声の合成と検査**には NumPy、SciPy（`scipy.optimize.milp`）、SoundFile を使います。合成環境では `irodori_tts.inference_runtime` を読み込めるようにし、音声コーデック `Aratako/Semantic-DACVAE-Japanese-32dim` を用意します。
- **検査・採点**には pyopenjtalk と Open JTalk の辞書を使います。採点に使ったのは pyopenjtalk 0.4.1 と `open_jtalk_dic_utf_8-1.11` です。

入力データは `data/` に、モデルは `models/` に置きます。設定ファイルは UTF-8 の JSON 形式で、目録は1行に1件ずつ JSON を記述する JSONL 形式で作成します。各スクリプトを `--help` 付きで実行すると、入力項目を確認できます。

学習と認識には、サンプリング周波数が 16 kHz で、長さが1本あたり30秒以内のモノラル音声を使います。目録の `audio` には目録のあるディレクトリからの相対パスを、`id` には目録内で重複しない文字列を指定してください。

| 用意するファイル | 内容 |
| --- | --- |
| `data/lexicon.json` | `terms` に用語を列挙します。各語に、表記 `surface`、資料に記載された読み `reading`、合成と採点に使う読み `kana`、分類を示す1文字 `group` を指定します。認識用の配列 `common_readings` には、一般語と重なる読みをまとめます。この配列を作るときは評価用の正解文を使いません。 |
| `data/templates.json` | 文の型 `templates`、分類の順序 `group_order`、交換法を適用する分類 `large_groups`、展開後の既存候補の数 `old_count` を指定します。文の型ごとに `root`、`purpose`、`form`、`groups` を指定し、用語を入れる枠を1つまたは2つ設けます。既存の原型は2,011種類以上用意します。 |
| `data/voices.json` | 30種類の声質、感情ごとの指示文と記号、話速の倍率、ささやき声の指定をまとめます。 |
| `data/fleurs.jsonl` | FLEURS 日本語版の学習用音声1,589本について、1本につき1行ずつ `id`、`audio`、`text` を記入します。 |

認識時には、辞書に登録したすべての語を加点の対象にします。加点にだけ使う語には `"score": false` を付けてください。残りの語を文の生成と採点に使います。文の生成には、重複のない513語が必要です。

### 学習用の文と音声を作る

各用語を32種類の文型に割り当て、合計10,082文を作ります。各用語を合計32回読み上げます。内訳は通常の速さで23回、早口で5回、さらに速い口調で1回、ささやき声で3回です。

音声の合成には Irodori-TTS の v2 VoiceDesign と v3 base の重みを使います。ささやき声の参照音声には、合成音声の一部を切り出して使います。

`work/` 以下の出力先には、まだ使っていない名前を指定してください。文の生成と音声の合成では、Python の最適化オプション `-O` を付けずに実行します。

```bash
mkdir -p work
python3 scripts/sentences.py data/lexicon.json data/templates.json work/sentences.jsonl
python3 scripts/synthesize.py work/sentences.jsonl data/voices.json \
  models/vd.safetensors models/v3.safetensors work/synthetic \
  --reference data/whisper_reference.wav
```

次に、合成音声に音素の挿入や脱落がないか、高音が含まれていないかを調べます。検査の前に、`prj-beatrice/japanese-hubert-base-phoneme-ctc` のモデルと `vocab.json` を `models/phoneme-ctc/` に置いてください。

```bash
python3 scripts/quality.py work/synthetic/audio.jsonl models/phoneme-ctc work/checked
```

検査結果は `work/checked/inspection.jsonl` に、学習用音声の目録は `work/checked/selected.jsonl` に保存されます。問題が残った行は元の音声を参照するため、学習前に `selected.jsonl` の `flags` を確認してください。

音声を再合成するには、検査コマンドの出力先を新しいディレクトリに変更し、`--remake --vd models/vd.safetensors --v3 models/v3.safetensors` を追加します。候補の中に参照音声や秒数を指定した行があると、再合成を始める前に処理が止まります。

再合成した音声が検査に合格した場合だけ、目録の参照先が元の音声から再合成した音声に変わります。元の音声と再合成した音声は両方とも残し、新しい `selected.jsonl` を学習に使ってください。

### 追加学習

合成音声10,082本と FLEURS 日本語版の音声1,589本でモデルを追加学習します。

```bash
python3 scripts/train.py models/cohere work/checked/selected.jsonl \
  data/fleurs.jsonl work/condition10 --condition 10
```

条件10では、2種類の音声を混ぜてエンコーダーとデコーダーの両方を更新します。条件19では、合成音声で両方を更新する処理と、FLEURS でエンコーダーだけを更新する処理を交互に行います。条件19を試す場合は、出力先を `work/condition19` に、引数を `--condition 19` に変更してください。

重みは50ステップごとに保存し、最終ステップでも保存します。第1節の比較には各条件の `step-600.pt` を使いました。

### 認識と採点

認識には、ベースモデル、学習済みの重み、用語辞書、評価用音声の目録を使います。目録 `data/eval.jsonl` には、音声ごとに `id` と `audio` を1行にまとめて記入してください。

次の例では、ビーム幅は3、用語への加点の強さは5です。条件19で認識する場合は、重みのパスを `work/condition19/step-600.pt` に変更してください。出力先には新しいファイル名を指定します。

```bash
mkdir -p work
python3 scripts/recognize.py models/cohere work/condition10/step-600.pt \
  data/lexicon.json data/eval.jsonl work/predictions.jsonl
```

認識結果には、入力した音声と同じ順序で `id`、`text`、`limit_without_eos` が記録されます。`limit_without_eos` が `true` なら、終端記号が出る前に生成長の上限に達したことを示します。

採点用の `data/reference.jsonl` には、音声ごとに目録と同じ `id` と正解文 `text` を1行にまとめて記入します。正解文と認識結果の `id` がすべて対応するようにしてください。採点には、正解文全体で対象の用語が少なくとも1回登場するデータを使います。

```bash
python3 scripts/score.py data/lexicon.json data/reference.jsonl work/predictions.jsonl
```

採点結果は JSON 形式で標準出力に表示されます。集計項目は、文字誤り率、読みの再現率と適合率、表記が一致した回数、誤検出と検出漏れの回数です。

---

## 5. Whisper large-v3 の実行手順（旧版）

### セットアップ

Python 3.11 または 3.12 を使います。以下のコマンドはリポジトリのルートで実行してください。

```bash
# 軽量テストだけを実行する場合は GPU も torch も不要です。追加のパッケージが必要なテストはスキップされます。
python3 -m pip install numpy pytest PyYAML scipy soundfile
python3 -m pytest -q

# 全工程を実行する場合は、先に環境に合った PyTorch をインストールしてください。
# Colab には PyTorch がインストールされています。
python3 -m pip install -r legacy/whisper_v1/requirements.txt
```

### ① サンプルの用語から文と音声を作り、学習用にまとめる

```bash
MIN_COUNT=1 LIMIT=20 SYNTH_LIMIT=5 bash legacy/whisper_v1/run_example.sh
```

必要な Python パッケージは `legacy/whisper_v1/requirements.txt` に記載しています。音声も合成する場合は、[Irodori-TTS](https://github.com/Aratako/Irodori-TTS)、`uv`、対応する GPU が必要です。

`IRODORI_TTS_DIR` の既定値は `legacy/whisper_v1/Irodori-TTS` です。別の場所にインストールした場合は、`export IRODORI_TTS_DIR=/path/to/Irodori-TTS` で場所を指定してください。指定先のディレクトリがない場合は、文を生成して読みを変換したところで正常終了します。この場合、tar ファイルは作成されません。

この例で合成する5件は動作確認用です。句読点や空白だけが異なる文は同じグループにまとめます。5件がすべて別のグループに属する場合、内訳は学習用（train）が4件、検証用（valid）が0件、テスト用（test）が1件です。実際に学習するときは十分な件数を用意し、データをまとめる際に train、valid、test の件数をそれぞれ確認してください。

この例の既定の保存先は `legacy/whisper_v1/work/example/example_bundle.tar` です。音声合成は前回の続きから再開する設定なので、入力、設定、件数を変えるときは新しい `WORK_DIR` を指定してください。

### ② Google Colab で学習し、CTranslate2 形式に変換する

以下のコマンドでは、学習データに占める実音声の割合を12%に設定します。過去の実験では、次の設定を使いました。

- **stage1** では、学習データの15%に実音声（FLEURS）を使い、合成音声も2,000件追加しました。
- [5モデルの比較](reports/stage1_stage2_report.md)の「新パイプライン」は `--lora-r 8 --lora-alpha 16 --target-modules q_proj v_proj --aug-profile v1_default --real-speech-dataset google/fleurs --real-speech-config ja_jp --real-speech-ratio 0.25` に近い設定でした。
  実音声の割合は25%に設定しましたが、同じ文を読み上げた音声は1件だけ採用したため、使えたのは FLEURS の1,332件で、実際の割合は約16%でした。この実験の後、学習時に開始トークンが二重に付く不具合を修正しました。

Colab（L4、A100、T4）でノートブックを使う場合は、次の手順で実行します。

1. リポジトリの `legacy/whisper_v1/` にある `scripts/` と `requirements.txt` を Google Drive の `MyDrive/ba_asr/code/` にコピーします。
2. 学習用の `colab_bundle.tar` を `MyDrive/ba_asr/` に置きます。
3. データや学習条件を変える場合は `RUN_NAME` も変更し、[`legacy/whisper_v1/colab_runner.ipynb`](legacy/whisper_v1/colab_runner.ipynb) を実行します。

コマンドで実行する場合は、tar ファイルを `/content/dataset` に展開し、その直下に `audio/` と `manifests/` があることを確認してください。

実音声を自動で取得する際に、外部データセットに付属するスクリプトが実行されることがあります。自動取得を行わない場合は、`--real-speech-ratio 0` で実音声の割合をゼロにするか、`--real-speech-jsonl` と `--real-speech-audio-root` で手元のデータを指定してください。実際の取得元と件数は、出力先の `run_config.json` で確認できます。

```bash
# デコーダーの6種類の線形層を対象に、r=16、データ拡張は fast_quiet、実音声の割合は12%で学習します。
python3 legacy/whisper_v1/scripts/train_colab_lora.py \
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

# LoRA の重みを統合し、CTranslate2 形式に変換します。変換先には新しいディレクトリ名を指定してください。
# --smoke-test-manifest などを指定しない場合は、1.5秒の無音で動作を確認します。
python3 legacy/whisper_v1/scripts/merge_and_convert_ct2.py \
  --base-model openai/whisper-large-v3 \
  --adapter-dir outputs/whisper_large_v3_dec6_r16_fq_real12 \
  --output-dir models/whisper_lora_ct2_int8_float16 \
  --quantization int8_float16
```

### ③ 手元の GPU（メモリ 8 GB）で推論し、評価と統計検定を行う

音声、正解ラベル、学習済みモデルは配布していません。手元の評価用音声を `data/eval_recordings/` に置き、変換済みのモデルを以下のコマンドで指定した場所に配置してください。サンプルの用語辞書は動作確認用です。

```bash
# ベースモデルと LoRA 適用後のモデル（CTranslate2 形式）を比較します。
# GPU メモリを節約するため、推論ではモデルを1つずつ読み込み、使い終えるたびに解放します。
python3 legacy/whisper_v1/scripts/eval_real_ct2.py \
  --base-model large-v3 \
  --lora-model models/whisper_lora_ct2_int8_float16 \
  --recordings-dir data/eval_recordings \
  --terms-json legacy/whisper_v1/examples/terms/example_terms.json \
  --compute-type int8_float16 --run-name demo

# data/eval_labels.csv に filename、ref、tag の3列を用意してください。
# 正解ラベルがない場合は outputs/eval_reports/demo_labels_template.csv を別名でコピーし、
# ref に正解文を記入して tag 列を追加します。タグが複数ある場合は "fast,quiet" のように引用符で囲みます。
# 正解文のない行は比較から除きます。認識結果は直前の推論で出力した JSON から読み込みます。
python3 legacy/whisper_v1/scripts/eval_labeled_compare.py \
  --labels data/eval_labels.csv \
  --summary-a outputs/eval_reports/demo_summary.json --field-a base --name-a Base \
  --summary-b outputs/eval_reports/demo_summary.json --field-b lora --name-b LoRA \
  --terms-json legacy/whisper_v1/examples/terms/example_terms.json \
  --replacements legacy/whisper_v1/configs/norm_replacements.json
```

#### 集計方法の違い

- **推論直後の簡易集計**では、空白と一部の句読点を取り除きます。同じ発話に同じ用語が何度登場しても1語にまとめ、その語が認識結果に含まれているかを調べます。
- **正解文を使った比較**では、文字の正規化（NFKC）、小文字への変換、記号の除去、置換表による表記の統一を行います。用語は長いものを優先して照合し（最長一致）、同じ用語が複数回登場した場合も、その都度数えます。

集計方法が違うため、同じ認識結果でも CER や用語の再現率が異なることがあります。

`--hotwords` と `--initial-prompt` は両方のモデルに適用されます。条件を変えるときは `--run-name` も変更してください。

---

## 6. 実験記録と関連資料

### 実験の全記録

研究の背景と目的、2026年12月30日までに行ったすべての実験を論文形式でまとめました。[図入りのページ](https://platycodonmorado.github.io/ba_asr/)と、そのもとになった[本文](docs/domain_adaptation_report.md)を公開しています。

### 設計と今後の計画

- [学習手順と録音の分析](docs/pipeline_architecture.md)では、学習手順を変更した理由を説明し、録音63本の音量や話し方を比較しています。
- [今後の計画](docs/future_roadmap.md)では、通話ごとに用語を選び、読みと文脈を手がかりに誤変換を直す方法を提案しています。

### 評価レポート

- [stage1 と stage2 を含む5モデルの比較](reports/stage1_stage2_report.md)には、各モデルの学習条件と、一般的な日本語の認識精度が低下したかどうかを調べた結果も掲載しています。
- [3モデルの比較](reports/three_way_comparison_report.md)では、ベースモデル（Base）、旧モデル、新モデルの認識精度を比較しています。
- [録音63本を使った統計検定](reports/real63_labeled_prev_vs_curr.md)では、正解ラベルを付けた録音を使い、タグ別の CER と最長一致で求めた用語の再現率を検定しています。
- [用語数を変えたときの効果](reports/step2_zero_retrain_report.md)では、再学習をせずに `hotwords` に18語を指定した場合と60語を指定した場合を比較し、統計検定の結果を報告しています。

---

## 7. データの公開方針とライセンス

以下のデータは公開していません。

- 通話などの録音、ボイスチャットのログ、合成した音声ファイル（`.wav`、`.flac` など）
- 録音の書き起こし本文と発話ごとの出力（`reports/` では集計結果のみを公開）
- 学習済みの LoRA の重み、Whisper と Cohere Transcribe 2 のモデルの重み、CTranslate2 のバイナリ
- ReazonSpeech や FLEURS などの外部コーパスをダウンロードした際のキャッシュ
- コミュニティ内で使われる非公開の用語、API キー、認証情報

標準の保存先や出力ファイル名は `.gitignore` に登録しています。独自のファイル名や保存先は自動で除外されないため、公開前に内容を確認してください。評価結果を保存した JSON、CSV、Markdown ファイルには、発話ごとの書き起こしが含まれることがあります。推論条件を記録したファイルにはプロンプトや用語リストも残るため、公開する際は集計値だけを取り出してください。

Irodori-TTS で音声を合成する際に、実在する人物の声を参照したり、特定の人物の声質をまねたりはしていません。ささやき声のうち386本は、合成音声1本を参照して作りました。

このリポジトリのコードは [MIT License](LICENSE) で公開しています。外部モデルやライブラリ（OpenAI Whisper、Cohere Transcribe 2、Irodori-TTS、Hugging Face Transformers、PEFT、CTranslate2、faster-whisper）には、それぞれの公式リポジトリに記載されたライセンスが適用されます。
