@echo off
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting Administrator privileges...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process cmd.exe -ArgumentList '/c \"\"%~f0\"\"' -Verb RunAs"
    exit /b
)

title Configuring CCTV Camera Network Adapter
color 0A
echo ======================================================================
echo          GateVision - Permanent Camera Network Setup
echo ======================================================================
echo.
echo Removing stale/duplicate IPs on Ethernet...
netsh interface ip delete address "Ethernet" 192.168.1.50 >nul 2>&1

echo Configuring Ethernet with static IP 192.168.1.99...
netsh interface ip set address name="Ethernet" static 192.168.1.99 255.255.255.0

echo Waiting 3 seconds for network resolution...
timeout /t 3 /nobreak >nul

echo.
echo Ethernet Status:
powershell -Command "Get-NetIPAddress -InterfaceAlias 'Ethernet' -AddressFamily IPv4 | Select-Object IPAddress, AddressState"

echo.
echo ----------------------------------------------------------------------
echo Pinging CCTV Cameras (192.168.1.203 to 209)...
echo ----------------------------------------------------------------------

for %%I in (203 204 205 207 208 209) do (
    <nul set /p "=Testing Camera 192.168.1.%%I... "
    ping -n 1 -w 1000 192.168.1.%%I >nul 2>&1
    if errorlevel 1 (
        echo [OFFLINE]
    ) else (
        echo [ONLINE - OK]
    )
)

echo.
echo ======================================================================
echo If any camera is ONLINE, you can now run start.bat!
echo ======================================================================
pause
