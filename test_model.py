import tensorflow as tf
import os
from model import seq2seq_encoder, seq2seq_decoder
import configs
import argparse
from tokenizers import Tokenizer

os.environ['CUDA_VISIBLE_DEVICES'] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def beam_search_decode(encoder, decoder, encoder_input, start_token_id, end_token_id, beam_width=3, max_steps=50):
    """
    Performs beam search decoding for seq2seq models.
    """
    if beam_width < 1:
        raise ValueError("beam_width must be at least 1")
    # Run encoder once
    encoder_states, decoder_state = encoder(encoder_input, training=False)
    attention_mask = tf.cast(tf.not_equal(encoder_input, 0), dtype=tf.float32)

    # (sequence, score, layer states)
    sequences = [([start_token_id], 0.0, decoder_state)]

    for _ in range(max_steps):
        all_candidates = []
        for seq, score, state in sequences:
            current_token = seq[-1]

            if current_token == end_token_id:
                all_candidates.append((seq, score, state))
                continue

            decoder_input = tf.constant([[current_token]], dtype=tf.int32)
            logits, new_state = decoder(
                decoder_input,
                state=state,
                encoder_states=encoder_states,
                mask=attention_mask,
                training=False
            )

            probs = tf.nn.log_softmax(logits[0, -1, :]).numpy()
            top_ids = probs.argsort()[-beam_width:][::-1]

            for idx in top_ids:
                candidate_seq = seq + [idx]
                candidate_score = score + probs[idx]
                all_candidates.append((candidate_seq, candidate_score, new_state))

        sequences = sorted(all_candidates, key=lambda x: x[1], reverse=True)[:beam_width]

        if all(seq[-1] == end_token_id for seq, _, _ in sequences):
            break

    best_seq = sequences[0][0][1:]  # skip start token
    return best_seq


def test_translation_with_real_tokens():
    """Test actual translation with real sentences using HuggingFace-style tokenizers"""

    checkpoint_dir = os.path.join(configs.CHECKPOINT_DIR, f"epoch_{args.epoch}")
    tokenizer = Tokenizer.from_file(os.path.join(checkpoint_dir, "tokenizer.json"))

    start_token_id = tokenizer.token_to_id("[START]")
    end_token_id = tokenizer.token_to_id("[END]")

    encoder = seq2seq_encoder(tokenizer.get_vocab_size(), configs.EMBEDDING_DIM)
    decoder = seq2seq_decoder(
        tokenizer.get_vocab_size(), configs.EMBEDDING_DIM,
        use_cross_attention=configs.USE_CROSS_ATTENTION,
    )

    dummy_input = tf.constant([[start_token_id]], dtype=tf.int32)
    encoder_states, decoder_state = encoder(dummy_input, training=False)
    decoder(dummy_input, state=decoder_state, encoder_states=encoder_states, training=False)
    encoder.load_weights(os.path.join(checkpoint_dir, "encoder.weights.h5"))
    decoder.load_weights(os.path.join(checkpoint_dir, "decoder.weights.h5"))

    for sentence in args.sentenses:
        encoding = tokenizer.encode(sentence)
        token_ids = encoding.ids
        encoder_input = tf.constant([token_ids], dtype=tf.int32)

        output_tokens = beam_search_decode(
            encoder, decoder, encoder_input,
            start_token_id, end_token_id,
            beam_width=args.beams, max_steps=100
        )

        print(f"Sentence: {sentence}")
        print(f"Translation: {tokenizer.decode([int(token_id) for token_id in output_tokens])}")
        print('+++++++++++++++++++++++++++++++++++++++++++++++++')


def positive_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", dest='epoch', type=int, default=10, help="which checkpoint to test")
    parser.add_argument("--sentenses", dest='sentenses', nargs="+", type=str)
    parser.add_argument("--beams", type=positive_int, default=5,
                        help="number of beam-search hypotheses (default: 5)")
    args = parser.parse_args()

    test_translation_with_real_tokens()
