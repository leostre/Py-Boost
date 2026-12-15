"""Exercise the worker dispatch without bootstrapping a runtime or launching a task."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import external_runner as runner


@pytest.mark.parametrize('from_source', [False, True])
def test_worker_resolves_relative_tests_from_its_source(tmp_path, monkeypatch, from_source):
    source = tmp_path / 'research' / 'external_controls'
    source.mkdir(parents=True)
    env = tmp_path / 'isolated'
    env.mkdir()
    lock = env / 'environment.json'
    lock.write_text(json.dumps(dict(freeze='pinned')))
    old = tmp_path / 'old.json'
    old.write_text(json.dumps(dict(executable='python')))
    config = dict(phase='tfm_bank_serving', frozen_hasboost_environment=str(old),
                  frozen_hasboost_sha256=runner.digest(old), environment_root=str(env),
                  output_dir='out', tabpfn_weights_authorized=True,
                  external_environment_sha256=runner.digest(lock))
    (source / 'external_config.json').write_text(json.dumps(config))
    monkeypatch.setattr(runner, '__file__', str(source / 'external_runner.py'))
    monkeypatch.setattr(runner, 'Path', lambda x: env if x == '/root/hasboost_external_20261021' else Path(x))
    monkeypatch.chdir(source if from_source else tmp_path)
    calls = []

    def record(args, **kw):
        calls.append((args, kw.get('cwd', Path.cwd())))
        return SimpleNamespace(stdout='pinned')

    monkeypatch.setattr(runner, 'run', record)
    runner.main()
    assert calls[-1][0][1] == source / 'tfm_bank_worker.py'
    assert calls[-1][1] == source
