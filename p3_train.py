import pytorch_lightning as pl
from torch.utils.data import DataLoader
from tutorial_dataset import MyDataset
from cldm.logger import ImageLogger
from cldm.model import create_model, load_state_dict
from pytorch_lightning.callbacks import ModelCheckpoint


if __name__ == '__main__':
    # Configs
    resume_path = 'epoch4.ckpt'
    batch_size = 3
    logger_freq = 500
    learning_rate = 1e-5
    sd_locked = True
    only_mid_control = False


    # First use cpu to load models. Pytorch Lightning will automatically move it to GPUs.
    model = create_model('./models/cldm_v15.yaml').cpu()
    model.load_state_dict(load_state_dict(resume_path, location='cpu'))
    model.learning_rate = learning_rate
    model.sd_locked = sd_locked
    model.only_mid_control = only_mid_control

    checkpoint_callback = ModelCheckpoint(
        dirpath="./ckpt",                # where to save checkpoints
        filename="e5_step{step:06d}",    # name format (step number padded)
        save_top_k=-1,                   # keep all checkpoints
        every_n_train_steps=300,         # save every 300 steps
        save_on_train_epoch_end=False    # only step-based saving
    )

    # Misc
    dataset = MyDataset()
    dataloader = DataLoader(dataset, num_workers=0, batch_size=batch_size, shuffle=True)
    logger = ImageLogger(batch_frequency=logger_freq)
    trainer = pl.Trainer(accelerator="gpu", devices=1, precision=32, callbacks=[logger, checkpoint_callback], max_steps=4000, accumulate_grad_batches=4)


    # Train!
    trainer.fit(model, dataloader)
    trainer.save_checkpoint("epoch5.ckpt")