import unittest
from scripts.uav_fhss_mavlink_engine import run_uav_fhss_forensics

class TestUavFhssEngine(unittest.TestCase):
    def test_fhss_dehop_and_mavlink_v2_decode(self):
        rep = run_uav_fhss_forensics()
        self.assertEqual(rep["bit_errors"], 0)
        self.assertEqual(rep["mavlink_v2_crc_valid_packets"], 20)
        self.assertEqual(rep["hops_detected"], 20)

if __name__ == "__main__":
    unittest.main()
