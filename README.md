# English-French neural machine translation

This project trains a sequence-to-sequence model to translate English into
French using the IWSLT 2017 English-French dataset.

## Requirements

Use Python with TensorFlow/Keras (including `tf.keras.optimizers.AdamW`),
NumPy, Hugging Face `datasets` and `tokenizers`, and HDF5 support for Keras
weight files. For example:

```bash
python -m pip install tensorflow numpy datasets tokenizers h5py
```

Training loads `iwslt2017` / `iwslt2017-en-fr` through `datasets`; dataset
access and compatibility depend on the installed `datasets` version and
Hugging Face availability. The repository does not pin dependency versions.

## Model and tokenization

The encoder and decoder each have two stacked LSTM layers. The final hidden
and cell states of each encoder layer initialize the corresponding decoder
layer. Optional cross-attention uses learned query, key, and value projections
and masks padded source tokens.

A single byte-level BPE tokenizer is trained on both languages from the
training split only. Training, validation, and inference use the same token
IDs. The vocabulary size is set by `BPE_VOCAB_SIZE`.

## Configuration

Edit [configs.py](configs.py) before training:

| Setting | Current value | Purpose |
| --- | --- | --- |
| `BATCH_SIZE` | `64` | Training batch size |
| `VAL_BATCH_SIZE` | `16` | Validation batch size |
| `LEARNING_RATE` | `5e-4` | AdamW learning rate |
| `WEIGHT_DECAY` | `0.004` | AdamW weight decay, applied to all trainable parameters |
| `EMBEDDING_DIM` | `200` | Encoder and decoder embedding dimension |
| `BPE_VOCAB_SIZE` | `20000` | Target shared vocabulary size |
| `USE_CROSS_ATTENTION` | `True` | Enable decoder cross-attention |
| `SAVE_CHECKPOINT_EVERY` | `1` | Save every N epochs |
| `LOG_EVERY_STEP` | `100` | Log every N training steps |
| `CHECKPOINT_DIR` | `checkpoints` | Checkpoint output directory |

Use the same embedding dimension and cross-attention setting for inference as
for training. Attention-enabled and attention-disabled decoder weights are not
interchangeable.

## Train

```bash
python train_model.py --epochs 5
```

`--epochs` defaults to 10. Training starts a new model; the script does not
resume optimizer or model state from a checkpoint. Use a different
`CHECKPOINT_DIR` for a new run to avoid overwriting existing checkpoints.

Loss is sparse cross-entropy averaged over non-padding target tokens.
Step-level `training_loss` and `val_batch_loss` are single-batch values; the
epoch-level validation loss is token-weighted over the entire validation set.
These losses are not comparable to losses from older runs that included
padding. Use translation metrics such as BLEU or chrF and inspect generated
translations as well as loss.

Each saved `epoch_N` directory contains:

```text
encoder.weights.h5
decoder.weights.h5
tokenizer.json
```

Keep all three files together. Old TensorFlow checkpoint-format weights are
not loaded by the current inference script. Word-level checkpoints and older
attention checkpoints without tracked projection weights are incompatible and
require retraining.

## Translate

Select an epoch that has been saved:

```bash
python test_model.py --epoch 5 --beams 5 --sentenses "Hello, world!" "How are you?"
```

- `--epoch` selects the checkpoint (default: `10`).
- `--sentenses` accepts one or more quoted input sentences. The spelling is
  intentional: it matches the current command-line option.
- `--beams` is the positive number of hypotheses (default: `5`). Use `1` for
  greedy decoding.

Decoding stops at the end token or after configurable max generated tokens. Beam search
ranks by total log probability without length normalization, which can favor
short translations. Larger beam widths do not necessarily improve quality.

## Translation Examples

| English input | Model output |
| --- | --- |
| Where is the library? | Où est la bibliothèque ? |
| I have two kids, a boy and a girl. | J'ai deux enfants, un garçon et une fille. |
| My wife and I travelled to Egypt to see the pyramids. | Ma femme et moi avons voyagé à l'Égypte pour voir les pyramides. |
| The weather is beautiful today. | La météo est belle aujourd'hui. |
| Scientists are developing new methods to reduce the environmental impact of industrial activities. | Les scientifiques se développent de nouvelles méthodes pour réduire l'impact de l'environnement industriel. |
| used to play football when I was younger, but I rarely have time for it nowadays. | Depuis le football de football quand j'étais jeune, mais je n'ai plus de temps pour ça. |
