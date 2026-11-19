import configs
from model import seq2seq_decoder, seq2seq_encoder
from trainer import Trainer
from data_generator import DataGenerator
from datasets import load_dataset
import argparse

def main():
    
    dataset = load_dataset("iwslt2017", "iwslt2017-en-fr")
    training_generator = DataGenerator(configs.BATCH_SIZE, True, dataset=dataset)
    val_generator = DataGenerator(
        configs.VAL_BATCH_SIZE, False, dataset=dataset,
        tokenizer=training_generator.tokenizer,
    )

    encoder = seq2seq_encoder(training_generator.get_en_vocab_size(), configs.EMBEDDING_DIM)
    decoder = seq2seq_decoder(
        training_generator.get_fr_vocab_size(), configs.EMBEDDING_DIM,
        use_cross_attention=configs.USE_CROSS_ATTENTION,
    )

    trainer = Trainer(encoder, decoder, training_generator, val_generator, args.epochs, configs.LEARNING_RATE)
    trainer.train()

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", dest='epochs', type=int, default = 10, help="number of training epochs")
    args = parser.parse_args()
    main()