import tensorflow as tf
from tensorflow.keras.optimizers import AdamW
import os

import configs

class Trainer():
    def __init__(self, encoder, decoder, training_generator, val_generator, epochs, learning_rate):
        self.encoder = encoder
        self.decoder = decoder
        self.training_generator = training_generator
        self.val_generator = val_generator
        self.epochs = epochs
        self.optimizer = AdamW(learning_rate=learning_rate, weight_decay=configs.WEIGHT_DECAY)
    
    def loss_totals(self, targets, logits):
        losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=targets, logits=logits)
        mask = tf.cast(tf.not_equal(targets, 0), losses.dtype)
        token_count = tf.reduce_sum(mask)
        return tf.reduce_sum(losses * mask), token_count

    def validation_loss(self):
        total_loss = tf.constant(0.0, dtype=tf.float64)
        total_tokens = tf.constant(0.0, dtype=tf.float64)
        for index in range(len(self.val_generator)):
            batch = self.val_generator[index]
            encoder_states, decoder_state = self.encoder(batch['encoder_input'], training=False)
            attention_mask = tf.cast(tf.not_equal(batch['encoder_input'], 0), dtype=tf.float32)
            logits, _ = self.decoder(batch['decoder_input'], state=decoder_state,
                                     encoder_states=encoder_states, mask=attention_mask, training=False)
            loss_sum, token_count = self.loss_totals(batch['decoder_target'], logits)
            total_loss += tf.cast(loss_sum, tf.float64)
            total_tokens += tf.cast(token_count, tf.float64)
        return total_loss / total_tokens

    def train(self):

        for epoch in range(self.epochs):

            print(f"\nEpoch {epoch + 1}/{self.epochs}")

            train_iterator = iter(self.training_generator)
            val_iterator = iter(self.val_generator)

            for step in range(len(self.training_generator)):
                
                training_batch = next(train_iterator)

                with tf.GradientTape() as gt:
                                    
                    encoder_states, decoder_state = self.encoder(training_batch['encoder_input'])

                    attention_mask = tf.cast(tf.not_equal(training_batch['encoder_input'], 0), dtype=tf.float32)

                    dec_logits, _ = self.decoder(training_batch['decoder_input'], state=decoder_state,
                                                 encoder_states = encoder_states, mask = attention_mask)

                    model_vars = self.encoder.trainable_variables + self.decoder.trainable_variables

                    loss_sum, token_count = self.loss_totals(training_batch['decoder_target'], dec_logits)
                    batch_loss = loss_sum / token_count

                    gradients = gt.gradient(batch_loss, model_vars)
                    valid_grads = [(g, v) for g, v in zip(gradients, model_vars) if g is not None]
                    self.optimizer.apply_gradients(valid_grads)


                if step % configs.LOG_EVERY_STEP == 0:

                    try:
                        val_batch = next(val_iterator)
                    except StopIteration:
                        val_iterator = iter(self.val_generator)
                        val_batch = next(val_iterator)
                    
                    encoder_states_val, decoder_state_val = self.encoder(val_batch['encoder_input'], training=False)
                    val_attention_mask = tf.cast(tf.not_equal(val_batch['encoder_input'], 0), dtype=tf.float32)
                    val_logits, _ = self.decoder(val_batch['decoder_input'], state=decoder_state_val, encoder_states = encoder_states_val, mask=val_attention_mask, training=False)
                    
                    val_loss_sum, val_token_count = self.loss_totals(val_batch['decoder_target'], val_logits)
                    val_batch_loss = val_loss_sum / val_token_count
                
                    print(f"step {step}: training_loss = {batch_loss:.4f}, val_batch_loss = {val_batch_loss:.4f}")

            print(f"epoch {epoch + 1}: val_loss across val set = {self.validation_loss():.4f}")
            self.training_generator.on_epoch_end()
            self.val_generator.on_epoch_end()

            if ((epoch + 1) % configs.SAVE_CHECKPOINT_EVERY) == 0:
                checkpoint_dir = os.path.join(configs.CHECKPOINT_DIR, f"epoch_{epoch + 1}")
                os.makedirs(checkpoint_dir, exist_ok=True)
                self.encoder.save_weights(os.path.join(checkpoint_dir, "encoder.weights.h5"))
                self.decoder.save_weights(os.path.join(checkpoint_dir, "decoder.weights.h5"))
                self.training_generator.tokenizer.save(os.path.join(checkpoint_dir, "tokenizer.json"))
                print(f"Saved parameters at epoch {epoch + 1}")