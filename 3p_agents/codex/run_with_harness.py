"""Native task CLI contract backed by noca_agent.store.Store."""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
from pathlib import Path
from uuid import uuid4

from noca_agent.cli import Parser, CommandError, identifier, nonblank, nonnegative, event_limit, emit
from noca_agent.store import Store, StoreError


def build_parser():
    parser = Parser(prog='codex-agent', allow_abbrev=False)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--state-dir', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    listing = commands.add_parser('list', allow_abbrev=False)
    # The Codex image inherits Store from a separately pinned native image.
    if 'active_only' in inspect.signature(Store.list_tasks).parameters:
        listing.add_argument('--active-only', action='store_true', help='Return only the newest active task')
    commands.add_parser('tools')
    for name in ('run', 'resume', 'status', 'result', 'events', 'pause', 'stop', 'respond', 'replan'):
        p = commands.add_parser(name, allow_abbrev=False)
        p.add_argument('--task-id', required=True, type=identifier)
        if name == 'run':
            p.add_argument('--query', required=True, type=nonblank)
            p.add_argument('--approve-tools', action='store_true')
            p.add_argument('--mode', required=True, choices=('sequential', 'parallel'))
        elif name == 'events':
            p.add_argument('--after', type=nonnegative, default=0)
            p.add_argument('--limit', type=event_limit, default=100)
        elif name == 'replan':
            p.add_argument('--message', required=True, type=nonblank)
        elif name == 'respond':
            p.add_argument('--request-id', required=True, type=identifier)
            answer = p.add_mutually_exclusive_group(required=True)
            answer.add_argument('--answer', type=nonblank)
            answer.add_argument('--decision', choices=('approve', 'deny'))
    return parser


def tool_catalog():
    from app.commands._common import request
    from app.config import config
    tools = []
    for service, base in (('computer', config.services.computer_use_url),
                          ('browser', config.services.browser_url),
                          ('terminal', config.services.terminal_use_url)):
        schema = request('GET', base + '/openapi.json')
        for path, operations in schema['paths'].items():
            for method, operation in operations.items():
                if method in {'get','post','put','patch','delete','head','options'}:
                    tools.append({'name': operation.get('operationId', method+path),
                        'service': service, 'method': method.upper(), 'path': path,
                        'available': True, 'description': operation.get('summary', '')})
    return {'version': 1, 'tools': tools}


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
    except CommandError as error:
        emit(None, None, code='invalid_arguments', message=str(error))
        return 2
    if args.config:
        os.environ['NOCA_CONFIG_FILE'] = str(args.config)
    from app.config import config
    root = (args.state_dir or config.resolved_runs_dir).resolve()
    task_id = getattr(args, 'task_id', None)
    try:
        store = Store(root)
        if args.command in ('run', 'resume'):
            from app.runtime import Runtime
            data = asyncio.run(Runtime(task_id, root, getattr(args, 'query', None),
                                       getattr(args, 'mode', 'sequential'), approve_tools=getattr(args, 'approve_tools', False)).run())
        elif args.command == 'list':
            tasks = store.list_tasks(active_only=True) if getattr(args, 'active_only', False) else store.list_tasks()
            data = {'tasks': tasks}
        elif args.command == 'tools':
            data = tool_catalog()
        elif args.command == 'events':
            data = {'events': store.events(task_id, after=args.after, limit=args.limit)}
        elif args.command == 'replan':
            data = store.queue_control(task_id, 'replan-'+uuid4().hex, 'replan', {'message': args.message})
        elif args.command == 'respond':
            data = store.respond(task_id, args.request_id,
                {'answer': args.answer} if args.answer is not None else {'decision': args.decision})
        elif args.command in ('pause', 'stop'):
            from app.runtime import control_task
            data = control_task(root, task_id, args.command)
        else:
            data = store.read_task(task_id)
            if args.command == 'status':
                data['steps'] = [{'step_id': s['step_id'], 'status': s['status']} for s in data['steps']]
            else:
                for step in data['steps']:
                    step.pop('history', None)
        emit(args.command, task_id, data=data)
        return 0
    except StoreError as error:
        emit(args.command, task_id, code=error.code, message=error.code, retryable=error.retryable)
        return 4
    except (ValueError, OSError, RuntimeError) as error:
        emit(args.command, task_id, code='runtime_error', message=type(error).__name__)
        return 5
    except KeyboardInterrupt:
        emit(args.command, task_id, code='interrupted', message='Execution interrupted; inspect persisted state.')
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
