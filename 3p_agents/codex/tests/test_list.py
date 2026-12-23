import json

from noca_agent.store import Store
import run_with_harness


def test_list_active_only(tmp_path, capsys):
    store = Store(tmp_path, create=True)
    store.create_task('active', 'Do work', 'parallel')
    store.create_task('done', 'Finished', 'sequential')
    with store._connection(write=True) as db:
        db.execute("UPDATE tasks SET status='succeeded' WHERE id='done'")
    args = ['--state-dir', str(tmp_path), 'list']
    assert run_with_harness.main(args) == 0
    tasks = json.loads(capsys.readouterr().out)['data']['tasks']
    assert [task['task_id'] for task in tasks] == ['done', 'active']
    assert run_with_harness.main(args + ['--active-only']) == 0
    assert json.loads(capsys.readouterr().out)['data']['tasks'] == tasks[1:]


def test_list_with_older_store(tmp_path, capsys, monkeypatch):
    class OlderStore(Store):
        def list_tasks(self):
            return super().list_tasks()

    monkeypatch.setattr(run_with_harness, 'Store', OlderStore)
    store = OlderStore(tmp_path, create=True)
    store.create_task('task', 'Do work', 'parallel')
    args = ['--state-dir', str(tmp_path), 'list']
    assert run_with_harness.main(args) == 0
    assert json.loads(capsys.readouterr().out)['data']['tasks'] == store.list_tasks()
    assert run_with_harness.main(args + ['--active-only']) == 2
    error = json.loads(capsys.readouterr().out)['error']
    assert error['code'] == 'invalid_arguments'
    assert error['message'] == 'unrecognized arguments: --active-only'
