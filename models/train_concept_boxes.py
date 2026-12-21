import os
import random
import numpy as np
import torch



def main(params):
    model_output_path = params["output_path"]
    if not os.path.exists(model_output_path):
            os.makedirs(model_output_path)

    params["train_batch_size"] = (
        params["train_batch_size"] // params["gradient_accumulation_steps"]
    )
    train_batch_size = params["train_batch_size"]
    eval_batch_size = params["eval_batch_size"]
    grad_acc_steps = params["gradient_accumulation_steps"]

    seed = params["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

