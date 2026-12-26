import random
import runpy
from voxtream import trainer

class TurkishTrainer(trainer.Trainer):
    def training_step(self, batch, batch_idx):
        # The aligned loader masks every prompt and speaker embedding at cfg_prob=1.
        # Keep the original 10% language dropout, independently of those masks.
        batch['language_ids'].fill_(self.model.language_id('tr' if random.random() >= 0.1 else None))
        batch['spk_embeddings'] = None
        batch['depth_audio_tokens'] = batch['audio_tokens']
        return super().training_step(batch, batch_idx)

trainer.Trainer = TurkishTrainer
runpy.run_path("voxtream/train.py", run_name="__main__")
