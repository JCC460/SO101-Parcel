import unittest
from collections import deque
import numpy as np
from act_handoff_vision import parcel_measurement, update_stillness

class HandoffTest(unittest.TestCase):
    def test_margin(self):
        zone = np.float32([[0,0],[100,0],[100,100],[0,100]])
        for x, expected in [(5,True),(4,False),(-1,False)]:
            self.assertEqual(parcel_measurement(zone,dict(corners_px=[[x,10],[50,10],[50,40],[x,40]]))[0], expected)

    def test_stillness(self):
        history = deque(maxlen=5)
        box = np.array([10,10,50,50])
        for i in range(5):
            self.assertEqual(update_stillness(history,box,i/10), i==4)
        self.assertFalse(update_stillness(history,box+8,0.5))
        self.assertFalse(update_stillness(history,box,2))
        self.assertEqual(len(history),1)

if __name__=='__main__':
    unittest.main()
