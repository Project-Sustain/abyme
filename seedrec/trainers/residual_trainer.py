import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from omegaconf import OmegaConf

class ResidualTrainer():

    def __init__(
            self,
            cfg,
            model,
            optimizer,
            train_data,
            eval_data,
            inputs,
            classes=None,
            pairs=None,
            **kwargs
    ) -> None:
        self.cfg = cfg
        
        self.model = model
        self.optimizer = optimizer
        self.device = cfg.device

        self.train_data = train_data
        self.eval_data = eval_data
        self.inputs = inputs
        self.B, self.k, self.tau = cfg.hyperparams.B, cfg.hyperparams.k, cfg.hyperparams.tau
        
        self.lam = cfg.loss.class_weight if cfg.loss.class_weight is not None else 0
        if classes is not None:
            self.classes = classes
            self.n_classes = cfg.model.n_classes

        self.query_ids = pd.read_csv('cache/query_ids.csv', index_col=0, dtype={"id": str})
        entity_ids = pd.read_csv('cache/entity_ids.csv', index_col=0)
        self.row_of = pd.Series(entity_ids.index, index=entity_ids["entity"])

        self.best_recall = 0

    def train(self):
        device = self.device
        optimizer = self.optimizer
        B, k, tau = self.B, self.k, self.tau

        if self.lam > 0:
            classes = self.classes.to(device)
        model = self.model.to(device)

        query_rows, gold_lists = self.read_queries(split="train", split_path=self.train_data)
        G = torch.nn.utils.rnn.pad_sequence(gold_lists, batch_first=True, padding_value=-1)

        Q = torch.from_numpy(np.load("cache/query_embeddings.npy", mmap_mode="r")[query_rows]).float()
        self.inputs = {view: x.to(device) if torch.is_tensor(x) else x for view, x in self.inputs.items()}

        val_query_rows, val_gold_lists = self.read_queries(split="validation", split_path=self.eval_data)

        val_G = torch.nn.utils.rnn.pad_sequence(val_gold_lists, batch_first=True, padding_value=-1)
        val_Q = torch.from_numpy(np.load("cache/query_embeddings.npy", mmap_mode="r")[val_query_rows]).float()

        n = len(Q)
        N = len(self.row_of)

        if self.cfg.loss.logq: 
            c = torch.bincount(G[G >= 0], minlength=N).double()
            log_q = torch.log1p(-(1 - c / n) ** B * (1 - 1 / N) ** k).float().to(device)   # (N,)

        with torch.no_grad():
            self.validate(model, val_G, val_Q, epoch=-1)    # step 0: should match T0

        for epoch in range(self.cfg.epochs): 
            print(f"EPOCH: {epoch}/{self.cfg.epochs}")
            perm = torch.randperm(n, device=Q.device)

            iter=0
            for s in tqdm(range(0, n-B+1, B)):
                b = perm[s:s + B]
                gb = G[b].to(device)
                neg = torch.randint(0, N, (k,), device=device)
                cand = torch.unique(torch.cat([gb[gb >= 0], neg]))
                
                q = model.encode_queries(Q[b].to(device)).squeeze(1)   # one intent; K > 1 fails in the loss
                e = model.encode_nodes(self.inputs, rows=cand)

                # Without log_q term, model learns log_p(e|q) - logQ(e), where Q(e) = chance that e lands in candidate set
                # Measures how much more likely v is for the question than in general
                # Correction subtracts this term from each candidate's logit, which cancels out the sampling bias
                logits = q @ e.T / tau
                if self.cfg.loss.logq: 
                    logits = logits - log_q[cand]

                # Cross entropy with a soft target that is uniform over the golds
                pos_mask = (cand[None, :, None] == gb[:, None, :]).any(-1)
                target = pos_mask.float() / pos_mask.sum(1, keepdim=True)
                loss_task = F.cross_entropy(logits.float(), target)
                loss = loss_task

                # Class-wise cross entropy
                if self.lam > 0:
                    # T = torch.zeros(len(cand), self.n_classes+1, device=device).scatter_(1, classes[cand], 1.0)[:, :-1]
                    # has = T.sum(1) > 0
                    # loss_class = F.cross_entropy(model.class_logits(e[has]), T[has] / T[has].sum(1, keepdim=True))
                    # loss = loss + self.lam * loss_class
                    loss_class = model.class_box_loss(e, classes[cand])
                    loss_hier = model.class_box.get_pairwise_conditional_prob()
                    loss = loss + self.lam * loss_class

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                iter = iter + 1
                if iter % 50 == 0:
                    task_str = f"{loss_task.item():.4f}"
                    class_str = f"{loss_class.item():.4f}" if self.lam > 0 else "NA"
                    print(iter, f"Task Loss: {task_str}", f"Class Loss: {class_str}", f"grad-norm: {gnorm.item():.3f}")
            with torch.no_grad():
                self.validate(model, val_G, val_Q, epoch)

    def validate(self, model, G, Q, epoch):
        model.eval()
        with torch.random.fork_rng():
            torch.manual_seed(self.cfg.seed)
            Z = model.encode_nodes(self.inputs)

        cum_recall = 0.0
        for s in tqdm(range(0, len(Q), self.B)):
            q = model.encode_queries(Q[s:s+self.B].to(device=self.device)).squeeze(1)

            top_k = (q @ Z.T).topk(20, dim=1).indices
            g = G[s:s+self.B].to(self.device)
            found = (top_k[:, :, None] == g[:, None, :]).any(1)
            cum_recall += (found.sum(1) / (g >= 0).sum(1)).sum().item()

        cum_recall = cum_recall / len(Q)
        print(f"Validation Recall@20: {cum_recall}")
        # If recall@20 > best so far, set as new best and checkpoint?
        if cum_recall > self.best_recall:
            print("New best recall!")
            self.best_recall = cum_recall

            torch.save({"model": model.state_dict(), "opt": self.optimizer.state_dict(), "epoch": epoch,
            "cfg": OmegaConf.to_container(self.cfg)}, self.cfg.model_path)

        model.train()
        return


    def read_queries(self, split, split_path):
        qa = pd.read_json(split_path, lines=True, dtype={"id": str})
        qa = qa[qa["subset"]]

        query_ids = self.query_ids[self.query_ids["split"] == split]
        query_rows = pd.Series(query_ids.index, index=query_ids["id"]).loc[qa["id"]].to_numpy()

        known = self.row_of.index
        dropped = sum(g["entity"] not in known for golds in qa["golds"] for g in golds)
        print(f"{split}: skipped {dropped} gold slots with no entity vector")
        gold_lists = [torch.tensor(sorted({self.row_of[g["entity"]] for g in golds if g["entity"] in known})) for golds in qa["golds"]]
        return query_rows, gold_lists
