"""Bound HMM training storage to the latest checkpoint and the best dev NLL."""

import fcntl
import math
from functools import wraps
from pathlib import Path
import re
import shutil


CHECKPOINT_DIRECTORY = re.compile(r'checkpoint-(\d+)$')
PROTECTED_CHECKPOINTS = '# checkpoint_retention_protected='


def validate_checkpoint_output(model_path, checkpoint, *, allow_checkpoint_rollback=False):
    """Validate before loading, appending logs, saving, or pruning a run."""
    if checkpoint < 0:
        raise ValueError('checkpoint must be nonnegative')
    root = Path(model_path)
    numbered = set()
    for path in root.iterdir() if root.exists() else ():
        match = CHECKPOINT_DIRECTORY.fullmatch(path.name)
        if match:
            if path.is_symlink():
                raise ValueError(f'Numbered checkpoint must not be a symlink: {path}')
            numbered.add(int(match[1]))
    if checkpoint == 0 and numbered - {0}:
        raise ValueError('Cannot start at step 0 with other numbered checkpoints in model_path')
    if checkpoint > 0 and any(step > checkpoint for step in numbered) and not allow_checkpoint_rollback:
        raise ValueError('Newer checkpoints exist; use --allow_checkpoint_rollback to explicitly allow rollback')
    return numbered


def guarded_training(function):
    """Serialize rank-zero writers and validate before any trainer side effects.

    All ranks validate so a rejected output does not leave peers in collectives.
    The advisory lock is released by the OS even if a training process crashes.
    """
    @wraps(function)
    def guarded(rank, world_size, model_path, checkpoint, *args, **kwargs):
        allow_rollback = kwargs.get('allow_checkpoint_rollback', False)
        root = Path(model_path)
        validate_checkpoint_output(root, checkpoint, allow_checkpoint_rollback=allow_rollback)
        root.mkdir(parents=True, exist_ok=True)
        lock = open(root / '.training.lock', 'a') if rank == 0 else None
        try:
            if lock is not None:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError(f'Another trainer is using {root}') from error
            validate_checkpoint_output(root, checkpoint, allow_checkpoint_rollback=allow_rollback)
            return function(rank, world_size, model_path, checkpoint, *args, **kwargs)
        finally:
            if lock is not None:
                lock.close()
    return guarded


class CheckpointRetention:
    """Save new dev optima immediately; rotate periodic and final checkpoints.

    Only rank zero should use this class. Scores are log likelihoods, so a
    larger development score means a smaller NLL. Exact ties prefer later steps.
    """

    def __init__(self, model_path, checkpoint, log_file=None, *, validation=True,
                 allow_checkpoint_rollback=False):
        self.root = Path(model_path).resolve()
        existing = validate_checkpoint_output(self.root, checkpoint,
                                              allow_checkpoint_rollback=allow_checkpoint_rollback)
        self.latest = checkpoint
        self.validation = validation
        self.best = None  # (step, train log likelihood, dev log likelihood)
        self.protected = set()
        if validation and checkpoint > 0 and log_file is not None and Path(log_file).is_file():
            self._restore_best(log_file, checkpoint)
        # If prior scores are unavailable, none of the inherited checkpoints is
        # known to be safe to delete. New checkpoints still rotate normally.
        if validation and checkpoint > 0 and self.best is None:
            self.protected.update(existing)
        self.protected.intersection_update(existing)
        if self.protected and log_file is not None:
            # Preserve uncertainty across resumes even after this run logs new
            # scores. Argument headers do not reset these durable protections.
            with open(log_file, 'a', encoding='utf-8') as output:
                output.write('\n' + PROTECTED_CHECKPOINTS +
                             ','.join(map(str, sorted(self.protected))) + '\n')

    def _restore_best(self, log_file, checkpoint):
        # Read the last nonempty run, accepting callers that have already
        # appended the next argument header as well as callers that have not.
        metrics, previous = {}, {}
        with open(log_file, encoding='utf-8') as source:
            for line in source:
                if line.startswith(PROTECTED_CHECKPOINTS):
                    self.protected.update(int(step) for step in
                                          line[len(PROTECTED_CHECKPOINTS):].strip().split(',') if step)
                    continue
                if line.startswith('{') and "'em_schedule'" in line and "'model_path'" in line:
                    if metrics:
                        previous = metrics
                    metrics = {}
                    continue
                columns = line.strip().split('\t')
                if len(columns) != 3:
                    continue
                try:
                    step, train_ll, dev_ll = int(columns[0]), float(columns[1]), float(columns[2])
                except ValueError:
                    continue
                if math.isfinite(dev_ll):
                    metrics[step] = (step, train_ll, dev_ll)
        candidates = [scores for step, scores in (metrics or previous).items()
                      if step <= checkpoint]
        if candidates:
            best = max(candidates, key=lambda scores: (scores[2], scores[0]))
            if (self.root / f'checkpoint-{best[0]}').is_dir():
                self.best = best

    def save(self, model, checkpoint, train_ll=None, dev_ll=None, *, force=False):
        is_best = (self.validation and dev_ll is not None and math.isfinite(dev_ll)
                   and (self.best is None or (dev_ll, checkpoint) >= (self.best[2], self.best[0])))
        if not force and not is_best:
            return
        path = self.root / f'checkpoint-{checkpoint}'
        if path.is_symlink():
            raise ValueError(f'Numbered checkpoint must not be a symlink: {path}')
        # The initial model and a final step already saved as a new optimum do
        # not need to be written again. Never prune until saving has succeeded.
        if checkpoint != self.latest or not path.is_dir():
            if checkpoint in self.protected and path.exists():
                raise ValueError('Cannot overwrite an inherited checkpoint when the prior best is unknown; '
                                 'use a separate output directory')
            model.save_pretrained(str(path))
        self.latest = checkpoint
        if is_best:
            self.best = (checkpoint, train_ll, dev_ll)
        keep = {self.latest} | self.protected
        if self.best is not None:
            keep.add(self.best[0])
        for candidate in self.root.iterdir():
            match = CHECKPOINT_DIRECTORY.fullmatch(candidate.name)
            if (match and int(match[1]) not in keep and candidate.is_dir()
                    and not candidate.is_symlink() and candidate.resolve().parent == self.root):
                shutil.rmtree(candidate)
