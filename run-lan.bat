@echo off
rem Windows: double-click to start QuGEN and share it with everyone on the same Wi-Fi.
rem The window shows the address to give out, e.g. http://192.168.1.23:5000
rem If Windows Firewall asks about Python, allow it on Private networks.
call "%~dp0run.bat" --lan %*
