# Records the fall monitor's console for a live trial: every line the board
# prints, prefixed with the computer's wall-clock time (HH:MM:SS.mmm), so
# what the wearer was doing can be lined up with it afterwards. Alerts,
# and the calibration and model-check lines, are also copied to
# <out-file>.alerts. Runs until stopped (Ctrl-C).
#
#   python3 logger.py <serial-port> <out-file>
#
# <serial-port> is the STLINK's virtual COM port, as `make monitor` finds it:
# /dev/serial/by-id/usb-STMicroelectronics_STLINK...
import datetime
import os
import sys
import termios

if len(sys.argv) != 3:
    sys.exit('Usage: python3 logger.py <serial-port> <out-file>')
port, out = sys.argv[1], sys.argv[2]
fd = os.open(port, os.O_RDONLY | os.O_NOCTTY)
# Raw 115200 8N1, as `make monitor` sets it.
attrs = termios.tcgetattr(fd)
attrs[0] = attrs[1] = attrs[3] = 0
attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
attrs[4] = attrs[5] = termios.B115200
termios.tcsetattr(fd, termios.TCSANOW, attrs)
pending = b''
with open(out, 'a', buffering=1) as log, open(out + '.alerts', 'a', buffering=1) as alerts:
    try:
        while True:
            pending += os.read(fd, 4096)
            *lines, pending = pending.split(b'\n')
            for line in lines:
                text = line.decode('ascii', 'replace').rstrip('\r')
                stamp = datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]
                log.write(f'{stamp} {text}\n')
                if 'ALERT' in text or text.startswith(('# up is', '# model', '# calibrat', '# measured', '# stopped')):
                    alerts.write(f'{stamp} {text}\n')
    except KeyboardInterrupt:
        pass
