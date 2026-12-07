"""Spawned preview/evaluation workers must never re-run an unguarded training script.

Lightweight: hypergan.main_guard and run preparation never import torch.
"""
import sys
import textwrap
import types

import pytest

from hypergan import cli
from hypergan.execution import prepare_train
from hypergan.main_guard import _main_guard_lines, require_main_guard, unguarded_main_call
from hypergan.run_controller import FatalExecutionError
from tests.config_fixtures import write_default


def _run_as_main(monkeypatch, tmp_path, source, *, spec=None):
    """Execute source as the ``__main__`` script of this process and return what it recorded."""
    script = tmp_path / 'train_script.py'
    script.write_text(textwrap.dedent(source), encoding='utf-8')
    main = types.ModuleType('__main__')
    main.__file__ = str(script)
    main.__spec__ = spec
    main.__dict__['check'] = unguarded_main_call
    monkeypatch.setitem(sys.modules, '__main__', main)
    exec(compile(script.read_text(encoding='utf-8'), str(script), 'exec'), main.__dict__)
    return script, main.__dict__.get('found')


def test_module_level_training_call_is_detected(monkeypatch, tmp_path):
    script, found = _run_as_main(monkeypatch, tmp_path, '''
        import os
        found = check()
    ''')
    assert found == (str(script), 3)


def test_call_through_a_function_from_module_level_is_detected(monkeypatch, tmp_path):
    script, found = _run_as_main(monkeypatch, tmp_path, '''
        def main():
            return check()
        found = main()
    ''')
    assert found == (str(script), 4)


def test_guarded_call_is_allowed(monkeypatch, tmp_path):
    _, found = _run_as_main(monkeypatch, tmp_path, '''
        def main():
            return check()
        found = 'unset'
        if __name__ == "__main__":
            found = main()
    ''')
    assert found is None


def test_guard_combined_with_and_is_allowed(monkeypatch, tmp_path):
    _, found = _run_as_main(monkeypatch, tmp_path, '''
        enabled = True
        found = 'unset'
        if __name__ == "__main__" and enabled:
            found = check()
    ''')
    assert found is None


def test_guard_combined_with_or_is_not_a_guard(monkeypatch, tmp_path):
    script, found = _run_as_main(monkeypatch, tmp_path, '''
        enabled = True
        if __name__ == "__main__" or enabled:
            found = check()
    ''')
    assert found == (str(script), 4)


def test_package_main_is_not_re_run_by_spawn(monkeypatch, tmp_path):
    spec = types.SimpleNamespace(name='hypergan.__main__')
    _, found = _run_as_main(monkeypatch, tmp_path, 'found = check()\n', spec=spec)
    assert found is None


def test_hypergan_cli_spec_is_exempt_from_main_guard(monkeypatch, tmp_path):
    assert _main_guard_lines(cli.__file__)  # invariant behind the exemption
    spec = types.SimpleNamespace(name='hypergan.cli')
    _, found = _run_as_main(monkeypatch, tmp_path, 'found = check()\n', spec=spec)
    assert found is None

    # Other module specs are still checked when unguarded.
    for other_name in ('user_pkg.train', 'hypergan.other'):
        script, detected = _run_as_main(
            monkeypatch, tmp_path, 'found = check()\n',
            spec=types.SimpleNamespace(name=other_name),
        )
        assert detected == (str(script), 1)


def test_live_file_edit_shifting_lines_after_verification_does_not_raise(monkeypatch, tmp_path):
    script = tmp_path / 'train_script.py'
    original = textwrap.dedent('''\
        def main():
            step_zero()
            mutate_disk()
            step_eval()

        if __name__ == "__main__":
            main()
    ''')
    script.write_text(original, encoding='utf-8')
    initial_ranges = _main_guard_lines(script)
    assert initial_ranges == [(7, 7)]
    events = []

    def step_zero():
        require_main_guard('Previews')
        events.append('step_zero')

    def mutate_disk():
        script.write_text('# inserted line\n' * 7 + original, encoding='utf-8')
        assert _main_guard_lines(script) == [(14, 14)]

    def step_eval():
        require_main_guard('Interval evaluations')
        events.append('step_eval')

    main = types.ModuleType('__main__')
    main.__file__, main.__spec__ = str(script), None
    main.__dict__.update(step_zero=step_zero, mutate_disk=mutate_disk, step_eval=step_eval)
    monkeypatch.setitem(sys.modules, '__main__', main)
    exec(compile(original, str(script), 'exec'), main.__dict__)
    assert events == ['step_zero', 'step_eval']


def test_live_file_edit_does_not_allow_unguarded_call_in_same_module(monkeypatch, tmp_path):
    script = tmp_path / 'mixed_script.py'
    original = textwrap.dedent('''\
        if __name__ == "__main__":
            guarded_step()
            mutate_disk()
        unguarded_step()
    ''')
    script.write_text(original, encoding='utf-8')
    errors = []

    def guarded_step():
        require_main_guard('Previews')

    def mutate_disk():
        script.write_text('# inserted line\n' * 7 + original, encoding='utf-8')

    def unguarded_step():
        try:
            require_main_guard('Interval evaluations')
        except FatalExecutionError as error:
            errors.append(str(error))

    main = types.ModuleType('__main__')
    main.__file__, main.__spec__ = str(script), None
    main.__dict__.update(
        guarded_step=guarded_step, mutate_disk=mutate_disk, unguarded_step=unguarded_step,
    )
    monkeypatch.setitem(sys.modules, '__main__', main)
    exec(compile(original, str(script), 'exec'), main.__dict__)
    assert len(errors) == 1
    assert f'{script}:4' in errors[0] and 'without a main guard' in errors[0]


def test_truly_unguarded_script_still_raises_fatal_error(monkeypatch, tmp_path):
    script = tmp_path / 'unguarded_script.py'
    original = textwrap.dedent('''\
        def run_training():
            require_guard('Previews')
            mutate_disk()
            require_guard('Interval evaluations')

        run_training()
    ''')
    script.write_text(original, encoding='utf-8')
    errors = []

    def require_guard(purpose):
        try:
            require_main_guard(purpose)
        except FatalExecutionError as error:
            errors.append(str(error))

    def mutate_disk():
        script.write_text('# inserted line\n' * 7 + original, encoding='utf-8')

    main = types.ModuleType('__main__')
    main.__file__, main.__spec__ = str(script), None
    main.__dict__.update(require_guard=require_guard, mutate_disk=mutate_disk)
    monkeypatch.setitem(sys.modules, '__main__', main)
    exec(compile(original, str(script), 'exec'), main.__dict__)
    assert len(errors) == 2
    assert all(f'{script}:6' in message and 'without a main guard' in message for message in errors)


def test_require_main_guard_raises_a_fatal_error_naming_the_line(monkeypatch, tmp_path):
    def check():
        try:
            require_main_guard('Previews')
        except FatalExecutionError as error:
            return str(error)
    script = tmp_path / 'train_script.py'
    script.write_text('found = check()\n', encoding='utf-8')
    main = types.ModuleType('__main__')
    main.__file__, main.__spec__ = str(script), None
    main.__dict__['check'] = check
    monkeypatch.setitem(sys.modules, '__main__', main)
    exec(compile(script.read_text(), str(script), 'exec'), main.__dict__)
    message = main.__dict__['found']
    assert f'{script}:1' in message and 'if __name__ == "__main__":' in message


def _run_prepared_as_main(monkeypatch, tmp_path, prepared):
    """Call ``prepared.run()`` from an unguarded script's top level; return the error text."""
    def start():
        try:
            prepared.run()
        except FatalExecutionError as error:
            return str(error)
    script = tmp_path / 'train_script.py'
    script.write_text('found = start()\n', encoding='utf-8')
    main = types.ModuleType('__main__')
    main.__file__, main.__spec__ = str(script), None
    main.__dict__['start'] = start
    monkeypatch.setitem(sys.modules, '__main__', main)
    exec(compile(script.read_text(), str(script), 'exec'), main.__dict__)
    return script, main.__dict__['found']


@pytest.mark.parametrize('workers', ['previews', 'custom metrics'])
def test_unguarded_run_with_spawned_workers_fails_before_step_zero(monkeypatch, tmp_path, workers):
    # A large preview interval must not let an unguarded script train until the first preview.
    path, run = write_default(tmp_path / 'project', device='cpu', defaults='hypergan'), tmp_path / 'run'
    if workers == 'previews':
        prepared = prepare_train(path, run, preview_every=5000, stop_after_steps=1)
    else:
        monkeypatch.setattr('hypergan.execution.enabled_custom', lambda config: {'metric': {}})
        prepared = prepare_train(path, run, stop_after_steps=1)
    script, message = _run_prepared_as_main(monkeypatch, tmp_path, prepared)
    assert message is not None and f'{script}:1' in message and 'without a main guard' in message
    assert not run.exists()  # refused before the run directory or any worker existed
