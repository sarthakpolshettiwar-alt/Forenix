import unittest
import os
import time
import json
import tempfile
from datetime import datetime
from app import cleanup_stale_upload_cache, app
from usbstor_parser import UsbDevice, parse_usbstor_output
from tools.session_repository import UsbSession
from tools.session_correlator import UsbSessionCorrelator
from tools.analytics_service import UsbAnalyticsService
from tools.summary_service import InvestigationSummaryService

SAMPLE_MULTI_DEVICE_SAME_PARENT = """Disk&Ven_SanDisk&Prod_Cruzer_Blade&Rev_1.00 [2026-08-15 07:37:09]
  S/N: 4C530000011127110584&0 [2026-08-28 14:36:51Z]
  Device Parameters LastWrite: [2026-08-15 07:37:10Z]
  Properties LastWrite       : [2026-08-15 07:37:10Z]
    FriendlyName          : SanDisk Cruzer Blade USB Device
    First InstallDate     : 2026-08-15 07:37:09Z
    InstallDate            : 2026-08-15 07:37:09Z
    Last Arrival          : 2026-08-28 14:36:51Z
    Last Removal          : 2026-08-28 15:06:23Z
  S/N: 4C531001470204115282&0 [2026-04-15 13:46:43Z]
  Device Parameters LastWrite: [2026-04-15 13:46:43Z]
  Properties LastWrite       : [2026-04-15 13:46:43Z]
    FriendlyName          : SanDisk Cruzer Blade USB Device
    First InstallDate     : 2026-04-15 13:46:43Z
    InstallDate            : 2026-04-15 13:46:43Z
    Last Arrival          : 2026-04-15 13:47:33Z"""

class TestUsbCachingAndUploadLifecycle(unittest.TestCase):

    def test_cache_cleanup_utility(self):
        """Test that cleanup_stale_upload_cache removes expired files and preserves fresh files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            old_file = os.path.join(temp_dir, "old_results.json")
            fresh_file = os.path.join(temp_dir, "fresh_results.json")
            
            with open(old_file, 'w') as f:
                f.write("{}")
            with open(fresh_file, 'w') as f:
                f.write("{}")
                
            # Set old_file modification time to 2 days ago
            two_days_ago = time.time() - (2 * 86400)
            os.utime(old_file, (two_days_ago, two_days_ago))
            
            cleanup_stale_upload_cache(temp_dir, max_age_seconds=86400)
            
            self.assertFalse(os.path.exists(old_file), "Expired file should have been deleted")
            self.assertTrue(os.path.exists(fresh_file), "Fresh file should be retained")

    def test_multi_device_results_json_serialization_lifecycle(self):
        """Test that full pipeline results with multiple devices correctly serialize and deserialize for JSON/CSV/PDF exports."""
        devices = parse_usbstor_output(SAMPLE_MULTI_DEVICE_SAME_PARENT)
        self.assertEqual(len(devices), 2)
        
        correlator = UsbSessionCorrelator()
        sessions = correlator.correlate(devices, [])
        self.assertEqual(len(sessions), 2)
        
        analytics = UsbAnalyticsService.calculate_analytics(sessions, devices)
        summary = InvestigationSummaryService.generate_summary(analytics, sessions, devices)
        
        serialized_devices = [
            {
                'vendor': d.vendor, 'product': d.product, 'revision': d.revision,
                'serial_number': d.serial_number, 'friendly_name': d.friendly_name,
                'last_write_time': d.last_write_time.isoformat() if d.last_write_time else None
            }
            for d in devices
        ]
        
        serialized_sessions = [s.to_dict() for s in sessions]
        
        payload = {
            'devices': serialized_devices,
            'risks': [],
            'events': [],
            'matches': [],
            'sessions': serialized_sessions,
            'analytics': analytics,
            'summary': summary
        }
        
        json_data = json.dumps(payload)
        restored = json.loads(json_data)
        
        self.assertEqual(len(restored['devices']), 2)
        dev_serials = [d['serial_number'] for d in restored['devices']]
        self.assertIn("4C530000011127110584", dev_serials)
        self.assertIn("4C531001470204115282", dev_serials)
        
        self.assertEqual(len(restored['sessions']), 2)
        sess_serials = [s['serial_number'] for s in restored['sessions']]
        self.assertIn("4C530000011127110584", sess_serials)
        self.assertIn("4C531001470204115282", sess_serials)
        self.assertEqual(restored['summary']['total_devices'], 2)

if __name__ == '__main__':
    unittest.main()
