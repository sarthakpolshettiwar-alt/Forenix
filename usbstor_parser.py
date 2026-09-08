import re
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

@dataclass
class UsbDevice:
    vendor: str
    product: str
    revision: str
    serial_number: str
    friendly_name: Optional[str] = None
    parent_id_prefix: Optional[str] = None
    last_write_time: Optional[datetime] = None
    first_install_date: Optional[datetime] = None
    install_date: Optional[datetime] = None
    last_arrival_date: Optional[datetime] = None
    last_removal_date: Optional[datetime] = None

def _parse_timestamp(val: Optional[str]) -> Optional[datetime]:
    if not val:
        return None
    val = val.strip()
    if val.startswith('[') and val.endswith(']'):
        val = val[1:-1].strip()
    
    for fmt in (
        "%Y-%m-%d %H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S"
    ):
        try:
            return datetime.strptime(val, fmt)
        except ValueError:
            pass
            
    normalized = re.sub(r'\s+', ' ', val)
    for fmt in (
        "%a %b %d %H:%M:%S %Y Z",
        "%a %b %d %H:%M:%S %Y"
    ):
        try:
            return datetime.strptime(normalized, fmt)
        except ValueError:
            pass
            
    return None

def parse_usbstor_output(raw_output: str) -> List[UsbDevice]:
    devices = []
    
    # Matches parent hardware key lines like:
    # Disk&Ven_SanDisk&Prod_Cruzer_Blade&Rev_1.00 [2026-08-15 07:37:09]
    # Disk&Ven_SanDisk&Prod_Cruzer_Blade&Rev_1.00
    # Disk&Ven_Kingston&Prod_DataTraveler_3.0&Rev_PMAP
    parent_header_pattern = re.compile(
        r'^\s*Disk&Ven_([^\&]+)&Prod_([^\&]+)&Rev_([^\[\s\r\n]+)', 
        re.IGNORECASE
    )
    
    # Matches device subkey S/N lines like:
    # S/N: 4C530000011127110584&0 [2026-08-28 14:36:51Z]
    # S/N: 4C531001400615101031&0
    sn_pattern = re.compile(r'^\s*S/N\s*:\s*(.+)$', re.IGNORECASE)
    
    current_parent = None
    current_device = None
    
    for line in raw_output.splitlines():
        line_clean = line.strip()
        if not line_clean:
            continue
            
        header_match = parent_header_pattern.match(line)
        if header_match:
            # If we were parsing a device, save it before moving to new parent
            if current_device and current_device.get('serial_number'):
                devices.append(_create_device(current_device))
                current_device = None
                
            current_parent = {
                'vendor': header_match.group(1).strip(),
                'product': header_match.group(2).strip(),
                'revision': header_match.group(3).strip()
            }
            continue
            
        sn_match = sn_pattern.match(line)
        if sn_match:
            # Device boundary detected at each S/N line
            if current_device and current_device.get('serial_number'):
                devices.append(_create_device(current_device))
                
            sn_raw = sn_match.group(1).strip()
            lw_time = None
            
            # Check for timestamp in brackets (e.g. [2026-08-28 14:36:51Z])
            ts_match = re.search(r'\[(.*?)\]', sn_raw)
            if ts_match:
                ts_str = ts_match.group(1)
                lw_time = _parse_timestamp(ts_str)
                sn_raw = sn_raw.replace(f'[{ts_str}]', '').strip()
                
            # Strip trailing &0, &1, etc. instance suffixes
            sn_raw = re.sub(r'&\d+$', '', sn_raw)
            
            current_device = {
                'vendor': current_parent['vendor'] if current_parent else 'Unknown',
                'product': current_parent['product'] if current_parent else 'Unknown',
                'revision': current_parent['revision'] if current_parent else 'Unknown',
                'serial_number': sn_raw,
                'friendly_name': None,
                'parent_id_prefix': None,
                'last_write_time': lw_time,
                'first_install_date': None,
                'install_date': None,
                'last_arrival_date': None,
                'last_removal_date': None
            }
            continue
            
        if not current_device:
            continue
            
        # Parse fields within an S/N device sub-block
        if re.match(r'^FriendlyName\s*:', line_clean, re.IGNORECASE):
            current_device['friendly_name'] = re.split(r':', line_clean, maxsplit=1)[1].strip()
        elif re.match(r'^ParentIdPrefix\s*:', line_clean, re.IGNORECASE):
            current_device['parent_id_prefix'] = re.split(r':', line_clean, maxsplit=1)[1].strip()
        elif re.match(r'^First\s*InstallDate\s*:', line_clean, re.IGNORECASE):
            val = re.split(r':', line_clean, maxsplit=1)[1].strip()
            current_device['first_install_date'] = _parse_timestamp(val)
        elif re.match(r'^InstallDate\s*:', line_clean, re.IGNORECASE):
            val = re.split(r':', line_clean, maxsplit=1)[1].strip()
            current_device['install_date'] = _parse_timestamp(val)
        elif re.match(r'^Last\s*Arrival\s*:', line_clean, re.IGNORECASE):
            val = re.split(r':', line_clean, maxsplit=1)[1].strip()
            current_device['last_arrival_date'] = _parse_timestamp(val)
        elif re.match(r'^Last\s*Removal\s*:', line_clean, re.IGNORECASE):
            val = re.split(r':', line_clean, maxsplit=1)[1].strip()
            current_device['last_removal_date'] = _parse_timestamp(val)
        elif re.match(r'^Last\s*Write\s*Time\s*:', line_clean, re.IGNORECASE):
            val = re.split(r':', line_clean, maxsplit=1)[1].strip()
            dt = _parse_timestamp(val)
            if dt:
                current_device['last_write_time'] = dt

    # Save the final device record
    if current_device and current_device.get('serial_number'):
        devices.append(_create_device(current_device))
        
    return devices

def _create_device(data: dict) -> UsbDevice:
    lw_time = data.get('last_write_time')
    if lw_time is None:
        lw_time = data.get('last_arrival_date') or data.get('first_install_date')
        
    return UsbDevice(
        vendor=data['vendor'],
        product=data['product'],
        revision=data['revision'],
        serial_number=data['serial_number'],
        friendly_name=data['friendly_name'],
        parent_id_prefix=data['parent_id_prefix'],
        last_write_time=lw_time,
        first_install_date=data.get('first_install_date'),
        install_date=data.get('install_date'),
        last_arrival_date=data.get('last_arrival_date'),
        last_removal_date=data.get('last_removal_date')
    )
