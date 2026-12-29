"""Checkpoint rotation must preserve the best NLL and a usable latest model."""

from pathlib import Path

import pytest

from ctrlg.checkpoints import CheckpointRetention


class Model:
    def __init__(self):
        self.saved = []

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True)
        (path / 'weights').write_text(path.name)
        self.saved.append(path.name)


def checkpoints(root):
    return {path.name for path in root.glob('checkpoint-*') if path.is_dir()}


def test_rotates_latest_and_best_after_successful_saves(tmp_path):
    model = Model()
    retention = CheckpointRetention(tmp_path, 0)
    retention.save(model, 0, -10, -5, force=True)
    retention.save(model, 1, -10, -3)  # best saved outside the periodic interval
    assert checkpoints(tmp_path) == {'checkpoint-1'}
    retention.save(model, 2, -1, -4, force=True)  # train score must not select best
    assert checkpoints(tmp_path) == {'checkpoint-1', 'checkpoint-2'}
    retention.save(model, 3, -1, -6)
    assert checkpoints(tmp_path) == {'checkpoint-1', 'checkpoint-2'}
    retention.save(model, 4, -10, -3)  # exact tie prefers the later step
    assert checkpoints(tmp_path) == {'checkpoint-4'}
    retention.save(model, 5, -10, -7, force=True)  # final off-interval step
    retention.save(model, 5, -10, -7, force=True)  # avoid duplicate final writes
    assert checkpoints(tmp_path) == {'checkpoint-4', 'checkpoint-5'}
    assert model.saved == ['checkpoint-0', 'checkpoint-1', 'checkpoint-2',
                           'checkpoint-4', 'checkpoint-5']
    assert (tmp_path / 'checkpoint-4/weights').read_text() == 'checkpoint-4'


@pytest.mark.parametrize('dev_ll', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_score_cannot_replace_best(tmp_path, dev_ll):
    model = Model()
    retention = CheckpointRetention(tmp_path, 0)
    retention.save(model, 0, -1, -2, force=True)
    retention.save(model, 1, -1, dev_ll, force=True)
    assert retention.best == (0, -1, -2)
    assert checkpoints(tmp_path) == {'checkpoint-0', 'checkpoint-1'}


def test_failed_save_preserves_previous_checkpoints(tmp_path):
    model = Model()
    retention = CheckpointRetention(tmp_path, 0)
    retention.save(model, 0, -1, -2, force=True)
    retention.save(model, 1, -1, -3, force=True)

    class FailingModel:
        def save_pretrained(self, path):
            raise OSError('disk full')

    with pytest.raises(OSError, match='disk full'):
        retention.save(FailingModel(), 2, -1, -1)
    assert checkpoints(tmp_path) == {'checkpoint-0', 'checkpoint-1'}
    assert retention.best == (0, -1, -2)
    assert retention.latest == 1


def test_without_validation_keeps_only_latest_and_preserves_other_artifacts(tmp_path):
    model = Model()
    (tmp_path / 'checkpoint-backup').mkdir()
    (tmp_path / 'training_data_metadata.json').write_text('{}')
    retention = CheckpointRetention(tmp_path, 0)
    (tmp_path / 'checkpoint-99').write_text('a file, not a model directory')
    retention.save(model, 0, force=True)
    retention.save(model, 8, force=True)
    assert checkpoints(tmp_path) == {'checkpoint-8', 'checkpoint-backup'}
    assert (tmp_path / 'checkpoint-99').is_file()
    assert (tmp_path / 'training_data_metadata.json').read_text() == '{}'


def test_resume_recovers_best_saved_score_from_preceding_run(tmp_path):
    for step in (0, 1, 2, 3, 4):
        (tmp_path / f'checkpoint-{step}').mkdir()
    log = tmp_path / 'train.log'
    run = "{'model_path': 'model', 'em_schedule': '4,1'}\n"
    log.write_text(run + '0\t-1\t100\n' + run
                   + '1\t-9\t-2\n2\t-1\t-4\n3\t-1\t-1\n4\t-1\t-5\n'
                   + run)
    # Ignore older runs and checkpoints beyond an explicitly rolled-back step.
    retention = CheckpointRetention(tmp_path, 2, log, allow_checkpoint_rollback=True)
    assert retention.best == (1, -9, -2)
    retention.save(Model(), 2, -1, -4, force=True)
    assert checkpoints(tmp_path) == {'checkpoint-1', 'checkpoint-2'}
    with pytest.raises(ValueError, match="step 0"):
        CheckpointRetention(tmp_path, 0, log)


def test_step_zero_rejects_preexisting_numbered_checkpoints(tmp_path):
    (tmp_path / 'checkpoint-0').mkdir()
    (tmp_path / 'checkpoint-8').mkdir()
    with pytest.raises(ValueError, match='step 0'):
        CheckpointRetention(tmp_path, 0)
    assert checkpoints(tmp_path) == {'checkpoint-0', 'checkpoint-8'}


def test_rollback_requires_explicit_opt_in(tmp_path):
    for step in (2, 4):
        (tmp_path / f'checkpoint-{step}').mkdir()
    with pytest.raises(ValueError, match='allow_checkpoint_rollback'):
        CheckpointRetention(tmp_path, 2)
    retention = CheckpointRetention(tmp_path, 2, allow_checkpoint_rollback=True)
    retention.save(Model(), 2, -1, -2, force=True)
    # No prior scores can be recovered: even explicit rollback must not silently
    # discard an unknown prior best.
    assert checkpoints(tmp_path) == {'checkpoint-2', 'checkpoint-4'}


def test_resume_without_recoverable_best_preserves_existing_checkpoints(tmp_path):
    for step in (2, 4):
        (tmp_path / f'checkpoint-{step}').mkdir()
    log = tmp_path / 'train.log'
    log.write_text('unrecognized legacy run\n')
    retention = CheckpointRetention(tmp_path, 4, log)
    retention.save(Model(), 5, -1, -2, force=True)
    retention.save(Model(), 6, -1, -3, force=True)
    assert checkpoints(tmp_path) == {'checkpoint-2', 'checkpoint-4', 'checkpoint-5', 'checkpoint-6'}


def test_numbered_files_also_prevent_step_zero_reuse(tmp_path):
    (tmp_path / 'checkpoint-8').write_text('do not overwrite')
    with pytest.raises(ValueError, match='step 0'):
        CheckpointRetention(tmp_path, 0)
    assert (tmp_path / 'checkpoint-8').read_text() == 'do not overwrite'


def test_missing_best_checkpoint_does_not_enable_pruning(tmp_path):
    for step in (2, 4):
        (tmp_path / f'checkpoint-{step}').mkdir()
    log = tmp_path / 'train.log'
    log.write_text('1\t-1\t-1\n2\t-1\t-2\n4\t-1\t-4\n')
    retention = CheckpointRetention(tmp_path, 4, log)
    assert retention.best is None
    retention.save(Model(), 5, -1, -3, force=True)
    assert checkpoints(tmp_path) == {'checkpoint-2', 'checkpoint-4', 'checkpoint-5'}


def test_unknown_best_cannot_be_overwritten_during_opted_in_rollback(tmp_path):
    for step in (2, 4):
        (tmp_path / f'checkpoint-{step}').mkdir()
    retention = CheckpointRetention(tmp_path, 2, allow_checkpoint_rollback=True)
    with pytest.raises(ValueError, match='prior best is unknown'):
        retention.save(Model(), 4, -1, -1, force=True)
    assert checkpoints(tmp_path) == {'checkpoint-2', 'checkpoint-4'}


def test_training_lock_rejects_concurrent_writer_and_is_released(tmp_path):
    from ctrlg.checkpoints import guarded_training

    @guarded_training
    def nested(rank, world_size, model_path, checkpoint):
        return 'finished'

    @guarded_training
    def outer(rank, world_size, model_path, checkpoint):
        with pytest.raises(RuntimeError, match='Another trainer'):
            nested(rank, world_size, model_path, checkpoint)
        raise RuntimeError('training failed')

    with pytest.raises(RuntimeError, match='training failed'):
        outer(0, 1, tmp_path, 0)
    assert nested(0, 1, tmp_path, 0) == 'finished'


@pytest.mark.parametrize('resume,allow,matching,expected', [
    (0, False, True, 'fresh training requires'),
    (2, False, True, 'allow_checkpoint_rollback'),
    (2, True, True, 'TORCHRUN_REACHED'),
    (4, False, True, 'TORCHRUN_REACHED'),
    (4, False, False, 'metadata is missing or differs'),
])
def test_slurm_guards_before_metadata_lvd_and_training(tmp_path, resume, allow, matching, expected):
    """Run the actual launcher with fake Python/model work, never a real job."""
    import os
    import shlex
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[2]
    output = tmp_path / 'output'
    data = tmp_path / 'data'
    data.mkdir()
    output.mkdir()
    (data / 'alfworld_actions.metadata.json').write_text('new metadata')
    original_metadata = 'new metadata' if matching else 'old metadata'
    (output / 'training_data_metadata.json').write_text(original_metadata)
    (output / 'train.log').write_text('original log')
    for step in (0, 2, 4):
        (output / f'checkpoint-{step}').mkdir()
        (output / f'checkpoint-{step}' / 'weights').write_text(f'original {step}')
    # Only the real guard is executed in Python. Tokenizer/LVD calls are errors;
    # torchrun is a terminal sentinel that prevents evaluation or model work.
    driver = tmp_path / 'python_driver.py'
    driver.write_text(
        'import runpy, sys\n'
        'command = sys.argv[2] if len(sys.argv) > 2 else ""\n'
        'if "validate_checkpoint_output" in command:\n'
        f'    guard = runpy.run_path({str(repo / "ctrlg/checkpoints.py")!r})["validate_checkpoint_output"]\n'
        '    guard(sys.argv[3], int(sys.argv[4]), allow_checkpoint_rollback=sys.argv[5] == "1")\n'
        'elif "PROMPT_FORMAT" not in command:\n'
        '    raise RuntimeError("unexpected model/initialization work")\n'
    )
    activation = tmp_path / '.venv-alfworld/bin/activate'
    activation.parent.mkdir(parents=True)
    activation.write_text(
        f'python() {{ {shlex.quote(sys.executable)} {shlex.quote(str(driver))} "$@"; }}\n'
        'torchrun() { echo "TORCHRUN_REACHED $*"; return 29; }\n'
    )
    result = subprocess.run(['bash', str(repo / 'ctrlg-alfworld/slurm/train_hmm.sh')],
        cwd=tmp_path, env={**os.environ, 'SLURM_SUBMIT_DIR': str(tmp_path),
                          'OUTPUT': str(output), 'DATA_DIR': str(data),
                          'RESUME_CHECKPOINT': str(resume),
                          'ALLOW_CHECKPOINT_ROLLBACK': str(int(allow))},
        capture_output=True, text=True)
    assert expected in result.stdout + result.stderr
    if expected == 'TORCHRUN_REACHED':
        assert result.returncode == 29
        assert ('--allow_checkpoint_rollback' in result.stdout) == allow
    else:
        assert result.returncode != 0
        assert 'TORCHRUN_REACHED' not in result.stdout
    assert (output / 'training_data_metadata.json').read_text() == original_metadata
    assert (output / 'train.log').read_text() == 'original log'
    for step in (0, 2, 4):
        assert (output / f'checkpoint-{step}' / 'weights').read_text() == f'original {step}'


def test_validation_disabled_resumes_keep_only_latest(tmp_path):
    model = Model()
    (tmp_path / 'checkpoint-2').mkdir()
    for initial, final in ((2, 4), (4, 6), (6, 8)):
        retention = CheckpointRetention(tmp_path, initial, validation=False)
        retention.save(model, final, force=True)
        assert checkpoints(tmp_path) == {f'checkpoint-{final}'}


def test_unknown_best_protection_survives_scored_resumes(tmp_path):
    model = Model()
    for step in (2, 4):
        (tmp_path / f'checkpoint-{step}').mkdir()
    log = tmp_path / 'train.log'  # Previous run's log is absent.
    first = CheckpointRetention(tmp_path, 4, log)
    first.save(model, 6, -1, -3, force=True)
    with log.open('a') as output:
        output.write('4\t-1\t-2\n6\t-1\t-3\n')
    for initial, final in ((6, 8), (8, 10)):
        resumed = CheckpointRetention(tmp_path, initial, log)
        assert resumed.protected == {2, 4}
        resumed.save(model, final, -1, -4, force=True)
        with log.open('a') as output:
            output.write(f'{final}\t-1\t-4\n')
        assert checkpoints(tmp_path) == {'checkpoint-2', 'checkpoint-4', f'checkpoint-{final}'}


def test_rollback_cannot_write_through_numbered_checkpoint_symlink(tmp_path):
    root = tmp_path / 'model'
    root.mkdir()
    (root / 'checkpoint-2').mkdir()
    external = tmp_path / 'external'
    external.mkdir()
    (external / 'weights').write_text('original')
    (root / 'checkpoint-4').symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        retention = CheckpointRetention(root, 2, allow_checkpoint_rollback=True)
        retention.save(Model(), 4, -1, -1, force=True)
    assert (external / 'weights').read_text() == 'original'
