"""Gesture and synthesizer checks without a camera, display or audio device."""
import unittest
import numpy as np
from pluck import Piano, Instrument, draw, RATE


def hand(x,y,pinching=True):
    pts = np.tile([float(x),float(y)], (21,1))
    pts[0] += [0,140]
    pts[5] += [-50,80]
    pts[17] += [50,80]
    pts[9] += [0,75]
    pts[4] += [6 if pinching else 85,0]
    return pts


class TestPluck(unittest.TestCase):
    def setUp(self):
        self.piano = Piano()
        self.board = Instrument(960,540,self.piano)

    def draw_string(self):
        b = self.board
        self.assertFalse(b.strings)
        b.process([hand(420,220),hand(510,210)],.1)
        b.process([hand(700,200),hand(250,260)],.2)
        self.assertIsNotNone(b.draft)
        b.process([hand(250,260,False),hand(700,200,False)],.3)
        self.assertEqual(len(b.strings),1)
        return b.strings[0]

    def test_sweep_and_tune(self):
        s=self.draw_string()
        b=self.board
        b.process([hand(430,145,False)],.4)
        b.process([hand(430,330,False)],.55)
        self.assertEqual(s.hit,.55)
        b.process([hand(430,330,False)],.7)
        self.assertEqual(s.hit,.55)
        freq=s.frequency
        b.process([hand(700,200)],.8)
        hands=b.process([hand(530,230)],.9)
        self.assertGreater(s.frequency,freq)
        self.assertEqual(len(b.strings),1)
        image=np.zeros((540,960,3),np.uint8)
        draw(image,b,hands,.9,30)
        self.assertTrue(image[180:300].any())
        b.remove(True)
        self.assertFalse(b.strings)
        b.remove()
        self.assertEqual(len(b.strings),1)

    def test_loss_does_not_create_string(self):
        b=self.board
        b.process([hand(420,220),hand(510,210)],.1)
        b.process([], .2)
        b.process([], .5)
        b.process([hand(250,310,False),hand(600,200,False)],.55)
        self.assertFalse(b.strings)
        self.assertIsNone(b.draft)

    def test_two_hands_slow_frames_and_multiple_strings(self):
        s = self.draw_string()
        b = self.board
        # A slow frame is different from an actual lost detection.
        b.process([hand(700,200),hand(410,120,False)],.7)
        start = s.frequency
        b.process([hand(410,340,False),hand(530,220)],1.2)
        self.assertGreater(s.frequency,start)
        self.assertEqual(s.hit,1.2)
        b.process([hand(530,220,False),hand(410,340,False)],1.4)
        b.process([hand(300,150),hand(510,430)],1.6)
        b.process([hand(300,150,False),hand(510,430,False)],1.8)
        self.assertEqual(len(b.strings),2)
        b.remove()
        self.assertEqual(b.strings,[s])

    def test_hold_to_clear_and_undo(self):
        s = self.draw_string()
        b = self.board
        palm = hand(130,200,False)
        for k in (8,12,16,20):
            palm[k-2,1] = 225
            palm[k-3,1] = 260
        b.process([palm],.5)
        b.process([palm],1.2)
        self.assertEqual(b.strings,[s])
        b.process([palm],2.1)
        self.assertEqual(b.strings,[])
        b.remove()
        self.assertEqual(b.strings,[s])

    def test_audio(self):
        s=self.draw_string()
        self.piano.events.put(s)
        gen=self.piano.samples()
        next(gen)
        audio=np.frombuffer(gen.send(RATE),dtype=np.float32)
        self.assertEqual(len(audio),RATE)
        self.assertGreater(np.max(np.abs(audio)),.1)
        self.assertLess(np.std(audio[-400:]),np.std(audio[:400]))
        self.assertAlmostEqual(np.argmax(abs(np.fft.rfft(audio))),s.frequency,delta=1)


if __name__ == "__main__":
    unittest.main()
