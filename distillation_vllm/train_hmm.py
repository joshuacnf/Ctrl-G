import os
import argparse
import random

import torch
import torch.nn as nn
import torch.distributed as dist

from tqdm import tqdm
from ctrlg import HMM
from ctrlg.checkpoints import CheckpointRetention, guarded_training
from datetime import timedelta

def apply_dropout(input_ids, dropout, vocab_size, eos_token_id):
    n, d = input_ids.shape
    input_ids[torch.rand(n, device=input_ids.device) < dropout, -1] = eos_token_id
    input_ids[torch.logical_and(torch.rand(n, d, device=input_ids.device) < dropout, input_ids != eos_token_id)] = -1
    return input_ids


@guarded_training
def train_hmm(rank, world_size,
    model_path, checkpoint, save_per_step,
    data_path, dataset, total_chunks, batch_size, sample_length,
    em_schedule, log_file, dropout, pseudocount, device=None, *,
    allow_checkpoint_rollback=False, run_arguments=None):

    device = device or f'cuda:{rank}'

    hmm_model = HMM.from_pretrained(f'{model_path}/checkpoint-{checkpoint}', map_location='cpu').to(device)
    hidden_states, vocab_size, eos_token_id = hmm_model.hidden_states, hmm_model.vocab_size, hmm_model.eos_token_id
    eps_cuda = torch.tensor([1e-7], device=device)
    retention = (CheckpointRetention(model_path, checkpoint, log_file,
                                     allow_checkpoint_rollback=allow_checkpoint_rollback)
                 if rank == 0 else None)
    if rank == 0 and run_arguments is not None:
        with open(log_file, 'a+', encoding='utf-8') as fout:
            fout.write(str(run_arguments) + '\n')

    dev_data = torch.load(f'{data_path}/{dataset}.dev')[:, :sample_length]
    dev_size = dev_data.shape[0]
    num_per_process = dev_data.shape[0] // world_size + 1
    dev_data = dev_data[rank * num_per_process: min(dev_data.shape[0], (rank+1) * num_per_process)]

    for _, step_size in em_schedule:
        assert step_size <= total_chunks

    def log_scores(checkpoint, train_ll, dev_ll):
        msg = f'{checkpoint}\t{train_ll}\t{dev_ll}'
        print(msg)
        with open(log_file, 'a+', encoding='utf-8') as fout:
            fout.write(msg + '\n')

    step_offset = checkpoint
    dev_ll = hmm_model.loglikelihood(dev_data, batch_size)
    dist.all_reduce(dev_ll, op=dist.ReduceOp.SUM)
    scores = (-1.0, dev_ll.item() / dev_size)
    if rank == 0:
        if retention.best is not None and retention.best[0] != checkpoint:
            log_scores(*retention.best)
        log_scores(checkpoint, *scores)
        retention.save(hmm_model, checkpoint, *scores, force=True)
    for step_count, step_size in em_schedule:
        for step_idx in range(0, step_count):
            # get train_step for current step
            train_step = torch.cat([torch.load(f'{data_path}/{dataset}.train.{idx % total_chunks}')
                for idx in range(step_offset, step_offset+step_size)], dim=0)

            # get train_data for current process
            num_per_process = train_step.shape[0] // world_size + 1
            train_data = train_step[rank * num_per_process: min(train_step.shape[0], (rank+1) * num_per_process)]
            train_data_eval = train_data[:dev_data.shape[0]].clone()
            train_data = apply_dropout(train_data, dropout, vocab_size, eos_token_id)

            # compute flows for one em step
            alpha_flow = torch.zeros(hidden_states, hidden_states, device=device)
            beta_flow = torch.zeros(vocab_size + 1, hidden_states, device=device) # one extra token_id to account for MISSING token
            gamma_flow = torch.zeros(hidden_states, device=device)

            with torch.no_grad():
                for batch_idx in tqdm(range(0, train_data.shape[0], batch_size)):
                    batch_size_ = min(batch_size, train_data.shape[0] - batch_idx)
                    train_data_batch = train_data[batch_idx: batch_idx + batch_size_].to(device)

                    probs = hmm_model.forward(train_data_batch)
                    hmm_model.backward(train_data_batch, probs,
                        alpha_flow, beta_flow, gamma_flow)

                alpha_flow.mul_(hmm_model.alpha_exp)

                # distribute flow on the MISSING token
                missing_flow = beta_flow[vocab_size, :] / (vocab_size-1)
                beta_flow.add_(missing_flow[None, :])
                beta_flow[eos_token_id, :] -= missing_flow
                beta_flow[eos_token_id, :] = torch.maximum(beta_flow[eos_token_id, :], eps_cuda)

                beta_flow = torch.permute(beta_flow[:-1, :], (1, 0)).contiguous() # hidden_states * vocab_size

            torch.distributed.all_reduce(alpha_flow, op=dist.ReduceOp.SUM)
            torch.distributed.all_reduce(beta_flow, op=dist.ReduceOp.SUM)
            torch.distributed.all_reduce(gamma_flow, op=dist.ReduceOp.SUM)

            with torch.no_grad():
                # flow to params; in-place to reduce memory consumption
                alpha_flow += pseudocount / alpha_flow.shape[-1]
                beta_flow += pseudocount / beta_flow.shape[-1]
                gamma_flow += pseudocount / gamma_flow.shape[-1]
                alpha_flow.div_(torch.sum(alpha_flow, dim=-1, keepdim=True))
                beta_flow.div_(torch.sum(beta_flow, dim=-1, keepdim=True)).log_()
                gamma_flow.div_(torch.sum(gamma_flow, dim=0, keepdim=True)).log_()
                hmm_model.update_params(alpha_flow, beta_flow, gamma_flow)

                # evaluate ll
                train_ll = hmm_model.loglikelihood(train_data_eval, batch_size)
                dev_ll = hmm_model.loglikelihood(dev_data, batch_size)

            torch.distributed.all_reduce(train_ll, op=dist.ReduceOp.SUM)
            torch.distributed.all_reduce(dev_ll, op=dist.ReduceOp.SUM)

            if rank == 0:
                train_ll = train_ll.item() / dev_size
                dev_ll = dev_ll.item() / dev_size
                ckpt = step_offset + step_size
                scores = (train_ll, dev_ll)
                log_scores(ckpt, *scores)
                retention.save(hmm_model, ckpt, *scores,
                               force=ckpt % save_per_step == 0 and ckpt != 0)

            step_offset += step_size

            torch.cuda.empty_cache()

    if rank == 0:
        retention.save(hmm_model, step_offset, *scores, force=True)


if __name__ == '__main__':
    arg_parser = argparse.ArgumentParser()

    arg_parser.add_argument('--model_path', default='', type=str)
    arg_parser.add_argument('--checkpoint', default=50, type=int)
    arg_parser.add_argument('--allow_checkpoint_rollback', action='store_true',
                            help='Allow resume behind newer checkpoints; retention may prune them.')
    arg_parser.add_argument('--save_per_step', default=150, type=int,
                            help='Periodic save interval; retain only latest and best dev-NLL checkpoints.')

    arg_parser.add_argument('--data_path', default='', type=str)
    arg_parser.add_argument('--dataset', default='', type=str)
    arg_parser.add_argument('--total_chunks', default=200, type=int)
    arg_parser.add_argument('--batch_size', default=32, type=int)
    arg_parser.add_argument('--sample_length', default=None, type=int)
    arg_parser.add_argument('--em_schedule', type=str)
    arg_parser.add_argument('--dropout', default=0.001, type=float)
    arg_parser.add_argument('--pseudocount', default=0.001, type=float)

    arg_parser.add_argument('--log_file', default='', type=str)

    args = arg_parser.parse_args()

    dist.init_process_group('nccl', timeout = timedelta(hours=1))
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    em_schedule = [tuple([int(y) for y in x.split(',')]) for x in args.em_schedule.split(';') if x != '']

    train_hmm(rank, world_size,
        args.model_path, args.checkpoint, args.save_per_step,
        args.data_path, args.dataset, args.total_chunks, args.batch_size, args.sample_length,
        em_schedule, args.log_file, args.dropout, args.pseudocount,
        allow_checkpoint_rollback=args.allow_checkpoint_rollback, run_arguments=vars(args))
