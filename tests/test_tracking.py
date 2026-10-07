import json
import math
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tracking import create_tracker
from tracking.fabryka import FabrykaTracker


class TrackingFactoryTests(unittest.TestCase):
    def test_noop_preserves_a_saved_backend_state(self):
        saved_state = {
            'version': 1,
            'backend': 'fabryka',
            'data': {'run_id': 'existing-run'},
        }
        tracker = create_tracker(
            'none',
            out_dir='unused',
            project='project',
            name='run',
            config={},
            saved_state=saved_state,
        )
        tracker.log_metrics({'loss': 1.0}, step=1)
        self.assertEqual(tracker.state_dict(), saved_state)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unknown tracking backend'):
            create_tracker(
                'unknown',
                out_dir='unused',
                project='project',
                name='run',
                config={},
            )


class FabrykaTrackingTests(unittest.TestCase):
    def test_offline_events_are_spooled_without_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            spool = Path(directory)
            tracker = FabrykaTracker(
                api_url='https://track.example',
                api_key='',
                spool_dir=spool,
            )
            run_id = 'd7c64012-1883-447b-b648-59bdece393bd'
            tracker.start(
                project='pollock',
                name='test-run',
                config={'batch_size': 2},
                experiment='test',
                resume_state={'run_id': run_id},
                initial_step=4,
            )
            tracker.log_metrics({'train/loss': 2.5, 'invalid': math.nan}, step=5)
            tracker.log_message('checkpoint saved')
            self.assertEqual(tracker.state_dict()['data']['run_id'], run_id)
            tracker.finish()

            events = [
                json.loads(path.read_text(encoding='utf-8'))
                for path in sorted(spool.glob('*.jsonl'))
            ]
            self.assertEqual(
                [event['type'] for event in events],
                ['run.finish', 'run.init', 'run.metrics', 'run.log', 'run.finish'],
            )
            self.assertEqual(events[0]['payload'], {'run_id': run_id, 'state': 'running'})
            self.assertEqual(events[1]['payload']['run_id'], run_id)
            self.assertEqual(events[2]['payload']['step'], 5)
            self.assertEqual(events[2]['payload']['metrics'], {'train/loss': 2.5})
            self.assertNotIn('Authorization', json.dumps(events))

    def test_events_upload_with_the_documented_batch_contract(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers['Content-Length'])
                received.append(
                    {
                        'path': self.path,
                        'authorization': self.headers['Authorization'],
                        'body': json.loads(self.rfile.read(length)),
                    }
                )
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"accepted": []}')

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                tracker = FabrykaTracker(
                    api_url=f'http://127.0.0.1:{server.server_port}',
                    api_key='not-a-real-key',
                    spool_dir=directory,
                )
                tracker.start('project', 'upload-test', config={})
                tracker.log_metrics({'train/loss': 1.25}, step=1)
                tracker.finish(timeout=2)
                self.assertEqual(list(Path(directory).glob('*.jsonl')), [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertEqual(
            [request['body']['events'][0]['type'] for request in received],
            ['run.init', 'run.metrics', 'run.finish'],
        )
        self.assertTrue(all(request['path'] == '/api/events' for request in received))
        self.assertTrue(
            all(
                request['authorization'] == 'Bearer not-a-real-key'
                for request in received
            )
        )


if __name__ == '__main__':
    unittest.main()
