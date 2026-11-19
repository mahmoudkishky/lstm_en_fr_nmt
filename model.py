import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.nn import softmax

class QKV_Attention(Model):
    def __init__(self, dim):
        super().__init__()

        self.wq = self.add_weight(name="wq", shape=(dim, dim), initializer="glorot_uniform")
        self.wk = self.add_weight(name="wk", shape=(dim, dim), initializer="glorot_uniform")
        self.wv = self.add_weight(name="wv", shape=(dim, dim), initializer="glorot_uniform")

    def call(self, h_encoder, h_decoder, mask=None):

        q = tf.matmul(h_decoder, self.wq)
        k = tf.matmul(h_encoder, self.wk)
        v = tf.matmul(h_encoder, self.wv)

        scale = tf.math.sqrt(tf.cast(tf.shape(k)[-1], tf.float32))
        att_score = tf.cast(tf.matmul(q, k, transpose_b=True), tf.float32) / scale

        if mask is not None:
            mask = tf.expand_dims(tf.cast(mask, tf.bool), axis=1)
            att_score = tf.where(mask, att_score, tf.constant(-1e9, dtype=att_score.dtype))

        weights = softmax(att_score, axis=-1)
        if mask is not None:
            weights *= tf.cast(mask, weights.dtype)
            weights = tf.math.divide_no_nan(weights, tf.reduce_sum(weights, axis=-1, keepdims=True))
        avg_state = tf.matmul(tf.cast(weights, v.dtype), v)

        return avg_state
    
class seq2seq_encoder(Model):
    
    def __init__(self, vocab_size, embedding_dim, encoder_units = 256):
        super().__init__()

        self.embedding = Embedding(vocab_size, embedding_dim, mask_zero = True) # ignore padding
        self.lstm1 = LSTM(encoder_units, return_sequences=True, return_state=True)
        self.lstm2 = LSTM(encoder_units, return_sequences=True, return_state=True)

    def call(self, input, state = None):
        x = self.embedding(input)
        output, h1, c1 = self.lstm1(x, initial_state=state[0] if state is not None else None)
        output, h2, c2 = self.lstm2(output, initial_state=state[1] if state is not None else None)
        return output, [[h1, c1], [h2, c2]]
    
class seq2seq_decoder(Model):
    
    def __init__(self, vocab_size, embedding_dim, decoder_units = 256, use_cross_attention=True):
        super().__init__()
        self.use_cross_attention = use_cross_attention
        self.embedding = Embedding(vocab_size, embedding_dim, mask_zero = True) 
        self.lstm1 = LSTM(decoder_units, return_sequences=True, return_state=True)
        self.lstm2 = LSTM(decoder_units, return_sequences=True, return_state=True)
        if self.use_cross_attention:
            self.attention = QKV_Attention(decoder_units)
        self.fc = Dense(vocab_size)

    def call(self, input, state = None, encoder_states = None, mask = None):
        x = self.embedding(input)
        output, h1, c1 = self.lstm1(x, initial_state=state[0] if state is not None else None)
        decoder_output, h2, c2 = self.lstm2(output, initial_state=state[1] if state is not None else None)
        if self.use_cross_attention:
            att = self.attention(encoder_states, decoder_output, mask=mask)
            decoder_output = tf.concat([decoder_output, att], axis=-1)
        logits = self.fc(decoder_output)
        return logits, [[h1, c1], [h2, c2]]
    
