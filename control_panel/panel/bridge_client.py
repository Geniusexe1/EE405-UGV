"""Async HTTP client for the robot bridge (adds the token, never raises aiohttp errors to callers)."""
import asyncio
import json

import aiohttp


class BridgeError(Exception):
    def __init__(self, status, text=''):
        super().__init__(f'bridge answered {status}: {text[:200]}')
        self.status = status


class BridgeAuthError(BridgeError):
    pass


class BridgeUnreachable(Exception):
    pass


FAST_PATHS = ('/stop', '/teleop')       # safety paths: own session, short timeout, never queued behind others
# POST /skill blocks until the skill is done (the bridge waits up to 240 s); /map/save runs map_saver_cli (up to 45 s)
LONG_TIMEOUTS = {'/skill': 300.0, '/map/save': 60.0}


class BridgeClient:
    def __init__(self, host='', token='', port=8770, timeout=60.0, skill_timeout=LONG_TIMEOUTS['/skill']):
        self.host, self.token, self.port = host, token, port
        self.timeout = timeout                              # every normal request
        self.long_timeouts = dict(LONG_TIMEOUTS, **{'/skill': skill_timeout})
        self._main = self._fast = None

    def set_target(self, host=None, token=None):
        if host is not None:
            self.host = host
        if token is not None:
            self.token = token

    def _session(self, fast):
        # two sessions = two connection pools: a stuck slow request can never hold up /stop
        attr = '_fast' if fast else '_main'
        s = getattr(self, attr)
        if s is None or s.closed:
            s = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0 if not fast else 10))
            setattr(self, attr, s)
        return s

    async def close(self):
        for s in (self._main, self._fast):
            if s is not None and not s.closed:
                await s.close()

    async def raw(self, method, path, query=None, body=None, timeout=None):
        """-> (status, content_type, bytes). Raises BridgeUnreachable on network trouble."""
        fast = path in FAST_PATHS
        timeout = timeout or (2.0 if fast else self.long_timeouts.get(path, self.timeout))
        headers = {'X-Panel-Token': self.token}
        if body:
            headers['Content-Type'] = 'application/json'
        try:
            async with self._session(fast).request(
                    method, f'http://{self.host}:{self.port}{path}', params=query or None, data=body or None,
                    headers=headers, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                return r.status, r.headers.get('Content-Type', 'application/octet-stream'), await r.read()
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise BridgeUnreachable(str(e) or type(e).__name__)

    async def get_json(self, path, query=None, timeout=3.0):
        status, _, data = await self.raw('GET', path, query, timeout=timeout)
        return self._json(status, data)

    async def post_json(self, path, body=None, timeout=None):
        status, _, data = await self.raw('POST', path, None, json.dumps(body or {}).encode(), timeout=timeout)
        return self._json(status, data)

    @staticmethod
    def _json(status, data):
        if status == 401:
            raise BridgeAuthError(status, 'wrong or missing token')
        if status >= 400:
            raise BridgeError(status, data.decode('utf-8', 'replace'))
        try:
            return json.loads(data)
        except ValueError:
            raise BridgeError(status, 'reply is not JSON')
