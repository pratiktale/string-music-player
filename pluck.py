"""Pluck — two-hand air strings. Run with Python 3.10–3.12 after installing requirements.txt."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import math
from pathlib import Path
from queue import SimpleQueue
import time
from urllib.request import urlopen

import cv2
import mediapipe as mp
import miniaudio
import numpy as np

MODEL = Path(__file__).resolve().with_name("hand.task")
URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DIGEST = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
FINGERS = (8, 12, 16, 20, 4)
LINKS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
         (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0))
COLORS = [(255, 178, 223), (105, 214, 255), (230, 149, 255), (232, 240, 112),
          (176, 246, 158), (123, 155, 255)]
WHITE = (255, 255, 255)
RATE = 44100


def load_model():
    if MODEL.exists():
        data = MODEL.read_bytes()
    else:
        print("Downloading Google's hand tracking model once (8 MB)...")
        with urlopen(URL, timeout=45) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise RuntimeError("Unexpected hand.task contents. Restore hand.task from the Pluck ZIP.")
    if not MODEL.exists():
        MODEL.write_bytes(data)
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=data),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.45, min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.45)
    return vision.HandLandmarker.create_from_options(options)


def dist(a, b):
    return math.hypot(*(a-b))


class String:
    def __init__(self, a, b, width, index):
        self.ends = [a, b]
        self.width = width
        self.color = COLORS[index % len(COLORS)]
        self.hit = -100.0
        self.contacts = set()
        self.tune()

    def tune(self):
        # The fundamental of a stretched string varies inversely with its length.
        length = max(0.06, dist(*self.ends) / self.width)
        self.midi = min(88, max(43, round(69 + 12 * math.log2(.34 / length))))
        self.frequency = 440 * 2 ** ((self.midi-69) / 12)
        self.note = "C C# D D# E F F# G G# A A# B".split()[self.midi % 12] + str(self.midi // 12-1)


class Piano:
    """Mix independent decaying voices, following a moved endpoint during a note."""
    def __init__(self):
        self.events = SimpleQueue()
        self.voices = []
        self.volume = .68
        self.device = None

    def play(self, string, now):
        if now - string.hit > .115:
            string.hit = now
            if self.device is not None:
                self.events.put(string)

    def render(self, size):
        while not self.events.empty():
            s = self.events.get()
            self.voices.append((s, 0., 0., s.frequency))
        out = np.zeros(size)
        step = np.arange(size) / RATE
        active = []
        for s, age, phase, freq in self.voices[-14:]:
            t = age + step
            target = s.frequency
            # Linear frequency ramp preserves the phase at buffer boundaries.
            delta = (target-freq) * RATE / size
            p = phase + 2 * math.pi * (freq * step + .5 * delta * step**2)
            env = np.minimum(t * 240, 1) * np.exp(-2.9*t)
            out += env * (np.sin(p) + .3*np.sin(2.002*p)*np.exp(-4*t)
                          + .17*np.sin(3.009*p)*np.exp(-6*t) + .1*np.sin(4.02*p)*np.exp(-10*t))
            age += size / RATE
            if age < 2.6:
                active.append((s, age, phase+math.pi*(freq+target)*size/RATE, target))
        self.voices = active
        return np.tanh(out * self.volume * .54).astype(np.float32).tobytes()

    def samples(self):
        size = yield b""
        while True:
            size = yield self.render(size)

    def start(self):
        device = miniaudio.PlaybackDevice(output_format=miniaudio.SampleFormat.FLOAT32,
                                          nchannels=1, sample_rate=RATE, buffersize_msec=24)
        self.generator = self.samples()
        next(self.generator)
        device.start(self.generator)
        self.device = device

    def close(self):
        if self.device:
            self.device.close()


class Hand:
    def __init__(self):
        self.last = -100.
        self.missing = False
        self.points = None
        self.closed = False
        self.prev = None
        self.grip = None
        self.blocked = False

    def update(self, points, now):
        self.last = now
        self.missing = False
        self.points = points
        scale = max(dist(points[5], points[17]), .85 * dist(points[0], points[9]), 1)
        self.closed = dist(points[4], points[8]) < scale * (.54 if self.closed else .34)
        mid = (points[4]+points[8])*.5
        self.mid = mid if self.grip is None else .72*mid + .28*self.mid
        if not self.closed:
            self.blocked = False
            self.grip = None


class Instrument:
    def __init__(self, width, height, piano):
        self.w, self.h, self.piano = width, height, piano
        self.hands = [Hand(), Hand()]
        self.strings = []
        self.draft = None
        self.clear_started = None
        self.backup = []

    def remove(self, all_strings=False):
        if all_strings and self.strings:
            self.backup, self.strings = self.strings, []
        elif not all_strings:
            if self.strings:
                self.strings.pop()
            elif self.backup:
                self.strings, self.backup = self.backup, []
        self.draft = None
        self.clear_started = None
        for hand in self.hands:
            hand.grip = hand.prev = None
            hand.blocked = hand.closed

    def match(self, detected, now):
        # MediaPipe can reorder the two detections between frames.
        def cost(slot, pts):
            hand = self.hands[slot]
            if hand.points is None or (hand.missing and now - hand.last > .30):
                return self.w
            return dist(pts[0], hand.points[0])
        order = min(itertools.permutations(range(2), len(detected)),
                    key=lambda ids: sum(cost(i, p) for i, p in zip(ids, detected)))
        for i, hand in enumerate(self.hands):
            if hand.missing and now - hand.last > .30:
                if hand.closed:
                    self.draft = None
                self.hands[i] = Hand()
            if i not in order:
                self.hands[i].prev = None
                self.hands[i].missing = True
        for slot, pts in zip(order, detected):
            self.hands[slot].update(pts, now)
        return [self.hands[i] for i in order]

    def sweep(self, hand, now):
        for s in self.strings:
            a, b = s.ends
            length = dist(a, b)
            if length < 1:
                continue
            tangent = (b-a)/length
            normal = np.array([-tangent[1], tangent[0]])
            margin = max(5, self.w*.008)
            for i in FINGERS:
                key = (hand, i)
                p = hand.points[i] - a
                q = hand.prev[i] - a if hand.prev is not None else p
                dp, dq = p @ normal, q @ normal
                crossing = dp*dq < 0
                hit = q+(p-q)*(dq/(dq-dp)) if crossing else p
                if -margin < hit @ tangent < length+margin and (crossing or abs(dp)<margin):
                    if key not in s.contacts and hand.prev is not None:
                        self.piano.play(s, now)
                    s.contacts.add(key)
                if abs(dp)>margin*2 or not -2*margin < p @ tangent < length+2*margin:
                    s.contacts.discard(key)
        hand.prev = hand.points

    def process(self, detected, now):
        visible = self.match(detected, now)
        for s in self.strings:
            s.contacts = {key for key in s.contacts if key[0] in visible and not key[0].closed}
        pinches = [h for h in visible if h.closed and not h.blocked]
        for h in visible:
            if h.closed:
                h.prev = None

        # Holding an open palm still at the far left clears the board.
        palm = any(h.points[9,0] < .23*self.w and
                   all(h.points[i,1] < h.points[i-2,1] < h.points[i-3,1] for i in FINGERS[:4])
                   and not h.closed for h in visible)
        if palm and self.strings and not pinches and not self.draft:
            if self.clear_started is None:
                self.clear_started = now
            if now-self.clear_started >= 1.5:
                self.remove(True)
        else:
            self.clear_started = None

        if self.draft:
            if any(not h.closed for h in visible):
                if dist(*self.draft.ends) > .06*self.w:
                    self.strings.append(self.draft)
                    self.backup = []
                    self.piano.play(self.draft, now)
                self.draft = None
                for h in self.hands:
                    h.blocked = h.closed
                    h.prev = None
                return visible
            if len(pinches) == 2:
                self.draft.ends = [h.mid for h in self.hands]
                self.draft.tune()
            return visible

        if len(pinches)==2 and not any(h.grip for h in pinches):
            self.draft = String(*(h.mid for h in self.hands), self.w, len(self.strings))
            for h in visible:
                h.prev = None
            return visible

        for h in pinches:
            if not h.grip:
                candidates = [(dist(h.mid, pt), s, j) for s in self.strings
                              for j, pt in enumerate(s.ends)]
                if candidates:
                    d, s, j = min(candidates, key=lambda entry: entry[0])
                    if d < self.w*.052:
                        h.grip = (s, j)
            if h.grip:
                s, j = h.grip
                if dist(h.mid, s.ends[1-j]) > .055*self.w:
                    s.ends[j] = h.mid
                    s.tune()

        for h in visible:
            if not h.closed:
                self.sweep(h, now)
        return visible


def label(img, text, x, y, size=.53, color=WHITE):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, (x,y), font, size, (19, 13, 24), 4, cv2.LINE_AA)
    cv2.putText(img, text, (x,y), font, size, color, 1, cv2.LINE_AA)


def draw(img, board, hands, now, fps, skeleton=True):
    w, h = board.w, board.h
    if skeleton:
        for hand in hands:
            points = np.int32(hand.points)
            for row in LINKS:
                cv2.polylines(img, [points[list(row)]], False, (67,68,241), 2, cv2.LINE_AA)
            for j, p in enumerate(points):
                cv2.circle(img, tuple(p), 5 if j in FINGERS else 3, (78,255,157), -1, cv2.LINE_AA)
            if hand.closed:
                cv2.circle(img, tuple(np.int32(hand.mid)), 13, WHITE, 2, cv2.LINE_AA)
    glow = np.zeros_like(img)
    lines = []
    for s in board.strings + ([board.draft] if board.draft else []):
        a, b = s.ends
        length = max(1, dist(a,b))
        normal = np.array([a[1]-b[1], b[0]-a[0]]) / length
        elapsed = now-s.hit
        strength = math.exp(-elapsed*5.5)
        t = np.linspace(0, 1, 62)[:,None]
        wave = strength * min(22, length*.105) * (np.sin(np.pi*t)*math.cos(48*elapsed)
                + .22*np.sin(3*np.pi*t)*math.sin(105*elapsed))
        line = np.int32(a + (b-a)*t + wave*normal)
        cv2.polylines(glow, [line], False, s.color, int(7+strength*10), cv2.LINE_AA)
        lines.append((line, s, strength, normal))
    if lines:
        blur = cv2.GaussianBlur(cv2.resize(glow, (w//3,h//3)), (9,9), 2)
        cv2.addWeighted(img, 1., cv2.resize(blur, (w,h)), .9, 0, dst=img)
    for line, s, strength, normal in lines:
        cv2.polylines(img, [line], False, s.color, 4+int(strength*4), cv2.LINE_AA)
        cv2.polylines(img, [line], False, WHITE, 2, cv2.LINE_AA)
        for p in s.ends:
            cv2.line(img, tuple(np.int32(p-8*normal)), tuple(np.int32(p+8*normal)), WHITE, 2, cv2.LINE_AA)
            cv2.circle(img, tuple(np.int32(p)), 4, WHITE, -1, cv2.LINE_AA)
        if s is board.draft or strength>.15 or any(hand.grip and hand.grip[0] is s for hand in hands):
            mid = np.int32(sum(s.ends)/2)
            label(img, s.note, mid[0]-12, mid[1]-18)
    if board.clear_started is not None:
        hint = f"Move your palm to cancel clear  {1.5-now+board.clear_started:.1f}s"
    elif board.draft:
        hint = "Stretch the string, then release either pinch"
    elif any(hand.grip for hand in hands):
        hint = "Move to tune  /  Pluck with the other hand"
    elif board.strings:
        hint = "Swipe to play  /  Pinch an end to tune  /  Pinch both hands to add"
    elif len(hands)<2:
        hint = "Show both hands to the camera"
    else:
        hint = "Pinch thumb and index on both hands, then pull apart"
    cv2.rectangle(img, (0,0), (w,40), (31,22,23), -1)
    label(img, "PLUCK", 14, 26, .62, (255,182,221))
    label(img, hint, 100, 26, min(.52, (w-115)/(len(hint)*10)))
    cv2.rectangle(img,(0,h-35),(w,h),(31,22,23),-1)
    status = f"{len(hands)} hands    {len(board.strings)} strings    {fps:.0f} fps"
    if board.piano.device is None:
        status += "   AUDIO OFF"
    label(img, status, 12, h-12, .45, (182,247,171))
    label(img, "U Undo   C Clear   H Hands   +/- Volume   Q Quit", max(310,w-403), h-12, .45)


def run(camera_index):
    piano = Piano()
    cam = cv2.VideoCapture(camera_index)
    try:
        if not cam.isOpened():
            raise RuntimeError("Camera unavailable. Allow camera access, close other camera apps, or try --camera 1.")
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            piano.start()
        except Exception as exc:
            print("No audio output. Check your speakers and restart Pluck.", exc)
        with load_model() as tracker:
            last_ms = -1
            board = None
            show_hands = True
            last = time.monotonic()
            fps = 0.
            cv2.namedWindow("Pluck", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Pluck", 1100, 620)
            while True:
                ok, frame = cam.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames.")
                frame = cv2.flip(frame, 1)
                if frame.shape[1] < 800 or frame.shape[1] > 1280:
                    frame = cv2.resize(frame, (960, round(960*frame.shape[0]/frame.shape[1])))
                h, w = frame.shape[:2]
                if board is None:
                    board = Instrument(w,h,piano)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                now = time.monotonic()
                last_ms = max(last_ms+1, int(now*1000))
                res = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)
                detected = [np.array([(p.x*w, p.y*h) for p in hand]) for hand in res.hand_landmarks]
                hands = board.process(detected, now)
                fps = .9*fps + .1/max(.001, now-last)
                last = now
                draw(frame, board, hands, now, fps, show_hands)
                cv2.imshow("Pluck", frame)
                key = cv2.waitKey(1) & 255
                if key in (27, ord('q')) or cv2.getWindowProperty("Pluck",cv2.WND_PROP_VISIBLE)<1:
                    break
                if key == ord('c'):
                    board.remove(True)
                if key == ord('u'):
                    board.remove()
                if key == ord('h'):
                    show_hands = not show_hands
                if key in (ord('+'), ord('='), ord('-')):
                    piano.volume = min(1., max(0., piano.volume+(-.1 if key==45 else .1)))
    finally:
        cam.release()
        piano.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pluck your own air strings")
    parser.add_argument("--camera", type=int, default=0, help="Webcam number (default 0)")
    try:
        run(parser.parse_args().camera)
    except (RuntimeError, OSError, cv2.error) as error:
        raise SystemExit(f"Pluck: {error}")
