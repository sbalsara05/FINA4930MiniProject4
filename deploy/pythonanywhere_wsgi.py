# Paste this into the WSGI configuration file PythonAnywhere creates for your web app
# (Web tab -> "WSGI configuration file" link), replacing everything in it.
# Change YOUR_USERNAME to your PythonAnywhere username.
import sys

project = '/home/YOUR_USERNAME/FINA4930MiniProject4/deploy'
if project not in sys.path:
    sys.path.insert(0, project)

from app import app as application  # noqa: E402
