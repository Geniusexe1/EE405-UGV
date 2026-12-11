#!/usr/bin/env python3
"""World model (owner: Member B).

Merges detections into one JSON world model and republishes it (latched) on every change.

Interfaces (frozen, see NODE_MAP.md):
  sub  /world_model/detections  std_msgs/String  JSON list:
         [{"label": "cube_red"|"cube_green"|"cube_blue"|"hole"|"button"|"pic_<name>",
           "zone": "zone_1", "x": .., "y": .., "z": .. (map frame, m; may be null), "conf": 0..1,
           "source": "vlm"|"yolo"|...}]
  pub  /world_model/items       std_msgs/String  JSON {"items": [...same fields + "id", "n"...],
                                                       "zones": {"zone_1": {"picture": "horse"}}}
  srv  /world_model/reset       std_srvs/Trigger   forget everything
Additions (proposed, not yet in NODE_MAP):
  srv  /world_model/remove      interfaces/srv/SetString  data =
         "zone_2"            -> drop all items of zone_2 (call at the start of a re-scan of that zone;
                                the zone's picture name is kept until a new picture is seen there)
         "cube_red"          -> drop all items with that label (e.g. after pick(red))
         "zone_2:cube_red"   -> drop that label in that zone only
         "id:7"              -> drop item 7
       message = number of removed items.

Merge rules (deterministic, see merge()):
  * same label and |xyz - item| < merge_dist(label) -> same object: position = confidence-weighted average
    (weight of the stored item capped at max_weight so a moved object converges in a few observations),
    conf = max, n += 1, zone/source/stamp = latest.  merge_dist: cubes 0.05 m, hole/button 0.15 m,
    pictures 0.30 m (VLM boxes + depth are noisier than YOLO PnP).
  * pictures: one per zone; any pic_* in the same zone within the picture radius (or without xyz) is the
    same picture, its name is the one with the highest summed confidence (votes) -> label pic_<name>.
  * detection without xyz: merges with an item of the same label in the same zone, else added as-is.
  * otherwise a new item with a new id.
"""
import json
import math
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from demo_mission.common import LATCHED, dumps


def _dist(a, b):
    if a.get('x') is None or b.get('x') is None:
        return None
    return math.sqrt((a['x'] - b['x']) ** 2 + (a['y'] - b['y']) ** 2 + ((a.get('z') or 0) - (b.get('z') or 0)) ** 2)


class WorldState:
    """Pure-python world model (no ROS), used by the node and the unit test."""

    def __init__(self, merge_dist=None, max_weight=3.0, unique_cubes=True):
        self.unique_cubes = unique_cubes   # one cube per colour (the demo): label = identity
        self.merge_dist = {'cube': 0.05, 'hole': 0.15, 'button': 0.15, 'pic': 0.30}
        self.merge_dist.update(merge_dist or {})
        self.max_weight = max_weight
        self.reset()

    def reset(self):
        self.items = {}       # id -> item dict
        self.weights = {}     # id -> accumulated weight
        self.votes = {}       # id -> {picture name: summed conf}
        self.zone_pics = {}   # zone -> name (kept across "remove zone", cleared by reset)
        self.next_id = 1

    @staticmethod
    def kind(label):
        return 'pic' if label.startswith('pic_') else ('cube' if label.startswith('cube_') else label)

    def _match(self, d):
        k = self.kind(d['label'])
        if k == 'cube' and self.unique_cubes:
            # The demo has exactly one cube per colour: the colour IS the identity. Matching by 3D
            # distance made duplicates when a stacked cube was seen with the wrong height, and a
            # moved cube (pick + place) must replace its old entry wherever it was.
            same = [i for i, it in sorted(self.items.items()) if it['label'] == d['label']]
            return same[0] if same else None
        best, best_dist = None, None
        for i, it in sorted(self.items.items()):
            same = (self.kind(it['label']) == 'pic') if k == 'pic' else (it['label'] == d['label'])
            if not same:
                continue
            dist = _dist(it, d)
            if k == 'pic' and it.get('zone') == d.get('zone') and d.get('zone'):
                # one picture per zone: same zone -> same picture unless clearly far apart
                if dist is None or dist < self.merge_dist['pic']:
                    dist = dist if dist is not None else 0.0
                else:
                    continue
            elif dist is None:
                if it.get('zone') != d.get('zone'):
                    continue
                dist = 0.0
            elif dist >= self.merge_dist.get(k, 0.05):
                continue
            if best is None or dist < best_dist:
                best, best_dist = i, dist
        return best

    def merge(self, d):
        """Merge one detection; returns the item id."""
        d = dict(d)
        if not isinstance(d.get('label'), str) or not d['label']:
            raise ValueError('detection without label')
        for c in ('x', 'y', 'z'):
            if d.get(c) is not None:
                d[c] = float(d[c])
        if d.get('x') is None or d.get('y') is None:
            d['x'] = d['y'] = d['z'] = None
        d['conf'] = float(d.get('conf', 0.5))
        d.setdefault('zone', '')
        d.setdefault('source', '')
        w_new = max(d['conf'], 0.05)
        i = self._match(d)
        if i is None:
            i = self.next_id
            self.next_id += 1
            it = {k: d.get(k) for k in ('label', 'zone', 'x', 'y', 'z', 'conf', 'source')}
            it.update(id=i, n=1, stamp=round(time.time(), 2))
            if d.get('hits'):
                it['hits'] = int(d['hits'])
            if 'on_box' in d:
                it['on_box'] = bool(d['on_box'])
            self.items[i], self.weights[i] = it, w_new
            if self.kind(d['label']) == 'pic':
                self.votes[i] = {d['label'][4:]: d['conf']}
        else:
            it, w = self.items[i], self.weights[i]
            placed = d['source'] == 'place'
            # one cube per colour, seen by scans in TWO zones: one of them is a false detection (hardware
            # 12-08: a phantom green in zone 3 replaced the real one in zone 2). Keep the better-supported
            # one (YOLO hits x confidence), not simply the latest.
            if (self.unique_cubes and self.kind(d['label']) == 'cube' and d.get('hits') and it.get('hits')
                    and not placed and not it.get('placed') and d['zone'] and it.get('zone')
                    and d['zone'] != it['zone']):
                if d['hits'] * d['conf'] < it['hits'] * it['conf']:
                    return i
            # two quick-exploration pictures claim the same colour in different zones: the surer one stays
            if (self.unique_cubes and self.kind(d['label']) == 'cube' and d['source'] == 'glance'
                    and it.get('source') == 'glance' and d['zone'] and it.get('zone') and d['zone'] != it['zone']
                    and d['conf'] < it['conf']):
                return i
            if d['source'] == 'glance' and it['x'] is not None and it.get('zone') and d['zone'] != it['zone']:
                return i      # a look from afar never moves an item that was measured up close
            if d['x'] is not None:
                if it['x'] is None and d.get('hits'):      # first real measurement of an item known from a glance
                    it['hits'] = int(d['hits'])
                jumped = (self.unique_cubes and self.kind(d['label']) == 'cube' and it['x'] is not None
                          and math.hypot(d['x'] - it['x'], d['y'] - it['y']) >= self.merge_dist['cube'])
                if d.get('level_checked') and it.get('placed') and d['z'] is not None and it['z'] is not None \
                        and abs(d['z'] - it['z']) > 0.015:
                    # scan_zone checked the stack level and disagrees with our placed height: the cube was
                    # moved (by hand / knocked off). Take the scan's position (real robot 2026-12-05).
                    jumped = True
                if it['x'] is None or placed or jumped:
                    # our own place_on knows exactly where it put the cube: take it as is.
                    # jumped: the one cube of this colour is seen far from its stored spot -> it moved
                    # (by hand, knocked over, or the old fix was bad): replace, don't average (real robot
                    # 2026-12-04: averaging put the grasp 5 cm off)
                    it['x'], it['y'], it['z'] = d['x'], d['y'], d['z']
                    if jumped:
                        if d.get('hits'):
                            it['hits'], it['conf'] = int(d['hits']), d['conf']
                        it['placed'] = False
                        it.pop('in_hole', None)
                        w = 0.0
                else:
                    # a cube we placed keeps its z (stack height): YOLO may only nudge x/y
                    coords = ('x', 'y') if it.get('placed') else ('x', 'y', 'z')
                    for c in coords:
                        if d[c] is not None and it[c] is not None:
                            it[c] = (w * it[c] + w_new * d[c]) / (w + w_new)
                        elif d[c] is not None:
                            it[c] = d[c]
            if placed:
                it['placed'] = True
                w = self.max_weight
            self.weights[i] = min(w + w_new, self.max_weight)
            if 'on_box' in d:              # stands on the hole box (scan in a box-layout zone / placed there)
                it['on_box'] = bool(d['on_box'])
            it['conf'] = max(it['conf'], d['conf'])
            it['n'] += 1
            it['stamp'] = round(time.time(), 2)
            if d['zone']:
                it['zone'] = d['zone']
            it['source'] = d['source'] or it['source']
            if self.kind(d['label']) == 'pic':
                v = self.votes.setdefault(i, {})
                v[d['label'][4:]] = v.get(d['label'][4:], 0.0) + d['conf']
                it['label'] = 'pic_' + max(sorted(v), key=v.get)   # sorted -> deterministic ties
        it = self.items[i]
        if d['source'] == 'place':
            it['placed'] = True
        if self.kind(it['label']) == 'pic' and it.get('zone'):
            self.zone_pics[it['zone']] = it['label'][4:]
        # explicit "in the hole" flag (planner treats such cubes as gone)
        if it['label'].startswith('cube_'):
            if 'in_hole' in d:
                it['in_hole'] = bool(d['in_hole'])
            elif d['source'] == 'place' and it['x'] is not None:
                it['in_hole'] = any(h['label'] == 'hole' and h['x'] is not None and
                                    math.hypot(h['x'] - it['x'], h['y'] - it['y']) < 0.06
                                    for h in self.items.values())
        return i

    def remove(self, spec):
        spec = spec.strip()
        if spec.startswith('id:'):
            ids = [int(spec[3:])] if int(spec[3:]) in self.items else []
        elif ':' in spec:
            zone, label = spec.split(':', 1)
            ids = [i for i, it in self.items.items() if it['zone'] == zone and it['label'] == label]
        elif spec.startswith('zone_') or spec == 'home':
            ids = [i for i, it in self.items.items() if it['zone'] == spec]
        else:
            ids = [i for i, it in self.items.items() if it['label'] == spec]
        for i in ids:
            self.items.pop(i)
            self.weights.pop(i, None)
            self.votes.pop(i, None)
        return len(ids)

    def snapshot(self):
        items = []
        for i in sorted(self.items):
            it = dict(self.items[i])
            for c in ('x', 'y', 'z'):
                if it[c] is not None:
                    it[c] = round(it[c], 4)
            it['conf'] = round(it['conf'], 3)
            items.append(it)
        zones = {z: {'picture': p} for z, p in sorted(self.zone_pics.items())}
        return {'items': items, 'zones': zones}


class WorldModel(Node):
    def __init__(self):
        super().__init__('world_model_node')
        self.declare_parameter('merge_dist_cube', 0.05)
        self.declare_parameter('merge_dist_hole_button', 0.15)
        self.declare_parameter('merge_dist_picture', 0.30)
        self.declare_parameter('unique_cubes', True)   # one cube per colour: label = identity
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        hb = g('merge_dist_hole_button')
        self.state = WorldState({'cube': g('merge_dist_cube'), 'hole': hb, 'button': hb,
                                 'pic': g('merge_dist_picture')}, unique_cubes=g('unique_cubes'))
        self.pub = self.create_publisher(String, '/world_model/items', LATCHED)
        self.create_subscription(String, '/world_model/detections', self.det_cb, 10)
        self.create_service(Trigger, '/world_model/reset', self.reset_cb)
        try:
            from interfaces.srv import SetString
            self.create_service(SetString, '/world_model/remove', self.remove_cb)
        except ImportError:
            self.get_logger().warn('interfaces.srv.SetString missing -> no /world_model/remove')
        self.publish()
        self.get_logger().info('world_model_node ready')

    def det_cb(self, msg):
        try:
            dets = json.loads(msg.data)
        except ValueError as e:
            self.get_logger().error(f'bad detections JSON: {e}')
            return
        if isinstance(dets, dict):
            dets = [dets]
        n = 0
        for d in dets if isinstance(dets, list) else []:
            try:
                self.state.merge(d)
                n += 1
            except (ValueError, TypeError, KeyError) as e:
                self.get_logger().warn(f'skipping detection {d}: {e}')
        if n:
            self.publish()

    def reset_cb(self, req, res):
        self.state.reset()
        self.publish()
        res.success, res.message = True, 'world model cleared'
        return res

    def remove_cb(self, req, res):
        try:
            k = self.state.remove(req.data)
        except ValueError as e:
            res.success, res.message = False, str(e)
            return res
        self.publish()
        res.success, res.message = True, str(k)
        self.get_logger().info(f'remove {req.data!r}: {k} item(s)')
        return res

    def publish(self):
        self.pub.publish(String(data=dumps(self.state.snapshot())))


def main():
    rclpy.init()
    rclpy.spin(WorldModel())


if __name__ == '__main__':
    main()
