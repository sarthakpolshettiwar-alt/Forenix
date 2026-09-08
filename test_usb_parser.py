import unittest
from datetime import datetime
from usbstor_parser import parse_usbstor_output, UsbDevice
from database import setup_database, insert_usb_devices, get_all_devices
import json

SAMPLE_OUTPUT = """usbstor v.20200508
(System) Gets USBStor key info

USBStor
HKLM\\System\\CurrentControlSet\\Enum\\USBSTOR

  Disk&Ven_SanDisk&Prod_Cruzer_Blade&Rev_1.00
    S/N: 4C531001400615101031&0
    FriendlyName    : SanDisk Cruzer Blade USB Device
    ParentIdPrefix  : 7&2748a623&0
    Last Write Time : Mon May  4 12:30:15 2020 Z

  Disk&Ven_Kingston&Prod_DataTraveler_3.0&Rev_PMAP
    S/N: E0D55EA573D3F121C946002A&0
    FriendlyName    : Kingston DataTraveler 3.0 USB Device
    ParentIdPrefix  : 8&1c2ab410&0
    Last Write Time : Tue Oct 20 08:15:30 2020 Z
"""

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

class TestUsbParser(unittest.TestCase):
    def test_legacy_format_parsing(self):
        devices = parse_usbstor_output(SAMPLE_OUTPUT)
        self.assertEqual(len(devices), 2)
        self.assertEqual(devices[0].serial_number, "4C531001400615101031")
        self.assertEqual(devices[0].vendor, "SanDisk")
        self.assertEqual(devices[0].product, "Cruzer_Blade")
        self.assertEqual(devices[0].friendly_name, "SanDisk Cruzer Blade USB Device")
        self.assertEqual(devices[0].parent_id_prefix, "7&2748a623&0")
        self.assertEqual(devices[0].last_write_time, datetime(2020, 5, 4, 12, 30, 15))

        self.assertEqual(devices[1].serial_number, "E0D55EA573D3F121C946002A")
        self.assertEqual(devices[1].vendor, "Kingston")
        self.assertEqual(devices[1].product, "DataTraveler_3.0")
        self.assertEqual(devices[1].friendly_name, "Kingston DataTraveler 3.0 USB Device")
        self.assertEqual(devices[1].parent_id_prefix, "8&1c2ab410&0")
        self.assertEqual(devices[1].last_write_time, datetime(2020, 10, 20, 8, 15, 30))

    def test_multiple_devices_under_same_parent_header_regression(self):
        """
        Regression test: Ensure multiple distinct S/N sub-blocks under a single
        parent hardware ID line (shared vendor/product/revision) are each parsed
        into distinct UsbDevice instances and not dropped or overwritten.
        """
        devices = parse_usbstor_output(SAMPLE_MULTI_DEVICE_SAME_PARENT)
        self.assertEqual(len(devices), 2, "Expected exactly 2 distinct UsbDevice objects to be parsed")

        # Device 1 assertions
        dev1 = devices[0]
        self.assertEqual(dev1.serial_number, "4C530000011127110584")
        self.assertEqual(dev1.vendor, "SanDisk")
        self.assertEqual(dev1.product, "Cruzer_Blade")
        self.assertEqual(dev1.revision, "1.00")
        self.assertEqual(dev1.friendly_name, "SanDisk Cruzer Blade USB Device")
        self.assertEqual(dev1.last_write_time, datetime(2026, 8, 28, 14, 36, 51))
        self.assertEqual(dev1.first_install_date, datetime(2026, 8, 15, 7, 37, 9))
        self.assertEqual(dev1.last_arrival_date, datetime(2026, 8, 28, 14, 36, 51))
        self.assertEqual(dev1.last_removal_date, datetime(2026, 8, 28, 15, 6, 23))

        # Device 2 assertions
        dev2 = devices[1]
        self.assertEqual(dev2.serial_number, "4C531001470204115282")
        self.assertEqual(dev2.vendor, "SanDisk")
        self.assertEqual(dev2.product, "Cruzer_Blade")
        self.assertEqual(dev2.revision, "1.00")
        self.assertEqual(dev2.friendly_name, "SanDisk Cruzer Blade USB Device")
        self.assertEqual(dev2.last_write_time, datetime(2026, 4, 15, 13, 46, 43))
        self.assertEqual(dev2.first_install_date, datetime(2026, 4, 15, 13, 46, 43))
        self.assertEqual(dev2.last_arrival_date, datetime(2026, 4, 15, 13, 47, 33))
        self.assertIsNone(dev2.last_removal_date, "Last removal should be None when absent in source")

    def test_database_insert_both_devices(self):
        """Verify database insertion saves both devices as separate rows keyed by serial_number."""
        test_db = "test_regression_usb.db"
        setup_database(test_db)
        devices = parse_usbstor_output(SAMPLE_MULTI_DEVICE_SAME_PARENT)
        insert_usb_devices(devices, source_hive="test_hive_regression", db_path=test_db)
        stored = get_all_devices(db_path=test_db)
        serials = [row['serial_number'] for row in stored if row['source_hive'] == "test_hive_regression"]
        self.assertEqual(len(serials), 2)
        self.assertIn("4C530000011127110584", serials)
        self.assertIn("4C531001470204115282", serials)
        import os
        if os.path.exists(test_db):
            os.remove(test_db)

def test_pipeline():
    print("1. Initializing database...")
    setup_database()
    
    print("2. Parsing sample output...")
    devices = parse_usbstor_output(SAMPLE_OUTPUT)
    print(f"Parsed {len(devices)} devices.")
    for d in devices:
        print(f" - {d.vendor} {d.product} (S/N: {d.serial_number})")
        
    print("\n3. Inserting into database (with deduplication)...")
    insert_usb_devices(devices, source_hive="sample_SYSTEM")
    
    print("\n4. Retrieving all stored records...")
    records = get_all_devices()
    
    for row in records:
        row['last_write_time'] = str(row['last_write_time'])
        print(json.dumps(row, indent=2))
        
    print("\n5. Testing multi-device parsing under same parent header...")
    multi_devices = parse_usbstor_output(SAMPLE_MULTI_DEVICE_SAME_PARENT)
    print(f"Parsed {len(multi_devices)} multi-devices.")
    for d in multi_devices:
        print(f" - {d.vendor} {d.product} (S/N: {d.serial_number}) | Arrival: {d.last_arrival_date} | Removal: {d.last_removal_date}")
        
    print("\nPipeline test completed successfully!")

if __name__ == "__main__":
    unittest.main()
