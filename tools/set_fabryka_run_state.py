#!/usr/bin/env python3
"""Set the state of an existing Fabryka Track run through the events API."""

import argparse
import json
import os
import uuid
import urllib.request
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--state', required=True, choices=['running', 'finished', 'failed'])
    parser.add_argument(
        '--api-url',
        default=os.environ.get('FABRYKA_API_URL', 'https://track.fabryka.ai'),
    )
    args = parser.parse_args()

    api_key = os.environ.get('FABRYKA_API_KEY')
    if not api_key:
        raise SystemExit('FABRYKA_API_KEY is required')

    event = {
        'id': str(uuid.uuid4()),
        'type': 'run.finish',
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'payload': {'run_id': args.run_id, 'state': args.state},
    }
    request = urllib.request.Request(
        f"{args.api_url.rstrip('/')}/api/events",
        data=json.dumps({'events': [event]}).encode(),
        headers={
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
        },
        method='POST',
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        print(f'Fabryka returned HTTP {response.status}')


if __name__ == '__main__':
    main()
