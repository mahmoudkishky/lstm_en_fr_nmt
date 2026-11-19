import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import Sequence
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tensorflow.keras.preprocessing.sequence import pad_sequences

import configs


def train_tokenizer(training_data):
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=configs.BPE_VOCAB_SIZE,
        special_tokens=["[PAD]", "[UNK]", "[START]", "[END]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    sentences = (
        item["translation"][language]
        for item in training_data
        for language in ("en", "fr")
    )
    tokenizer.train_from_iterator(sentences, trainer=trainer)
    return tokenizer


class DataGenerator(Sequence):

    def __init__(self, batch_size, isTraining, dataset=None, tokenizer=None):
        if dataset is None:
            dataset = load_dataset("iwslt2017", "iwslt2017-en-fr")
        if tokenizer is None:
            tokenizer = train_tokenizer(dataset["train"])

        self.tokenizer = tokenizer
        self.en_tokenizer = tokenizer
        self.fr_tokenizer = tokenizer
        self.batch_size = batch_size

        print("Shared vocabulary size:", self.tokenizer.get_vocab_size())

        if isTraining:
            self.data = dataset["train"]
        else:
            self.data = dataset["validation"]

    def __len__(self):
        return int(np.ceil(len(self.data) / self.batch_size))

    def __getitem__(self, index):

        start = index * self.batch_size
        end = (index + 1) * self.batch_size
        en_batch = [self.en_tokenizer.encode(item['en']).ids for item in self.data[start:end]['translation']]
        fr_batch = [self.fr_tokenizer.encode(item['fr']).ids for item in self.data[start:end]['translation']]

        PAD_ID_EN = self.en_tokenizer.token_to_id("[PAD]")
        PAD_ID_FR = self.fr_tokenizer.token_to_id("[PAD]")
        START_ID = self.fr_tokenizer.token_to_id("[START]")
        END_ID = self.fr_tokenizer.token_to_id("[END]")

        decoder_input = [[START_ID] + seq for seq in fr_batch]
        decoder_target = [seq + [END_ID] for seq in fr_batch]

        max_en_len = max(len(seq) for seq in en_batch)
        max_decoder_len = max(len(seq) for seq in decoder_input)

        padded_en_batch = pad_sequences(en_batch, maxlen=max_en_len, padding='post', value=PAD_ID_EN)
        padded_decoder_input = pad_sequences(decoder_input, maxlen=max_decoder_len, padding='post', value=PAD_ID_FR)
        padded_decoder_target = pad_sequences(decoder_target, maxlen=max_decoder_len, padding='post', value=PAD_ID_FR)

        return {
            "encoder_input": tf.convert_to_tensor(padded_en_batch, dtype=tf.int32),
            "decoder_input": tf.convert_to_tensor(padded_decoder_input, dtype=tf.int32),
            "decoder_target": tf.convert_to_tensor(padded_decoder_target, dtype=tf.int32)
        }
        
    def on_epoch_end(self):
        self.data = self.data.shuffle()

    def get_en_vocab_size(self):
        return self.en_tokenizer.get_vocab_size()

    def get_fr_vocab_size(self):
        return self.fr_tokenizer.get_vocab_size()