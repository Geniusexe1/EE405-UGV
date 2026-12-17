#!/bin/bash
# Boot: join the campus Wi-Fi by itself (EE405 Team 5, 2026-12-17).
# The vendor service (wifi.service -> ~/wifi_manager/wifi.py) put the robot into HOTSPOT mode at every start and
# the user had to switch it off and connect by hand. Now: try the saved NetworkManager profile for one minute;
# only if that fails, start the vendor hotspot (so the robot can always be reached somehow).
# The login is NOT in this file: it lives in the NetworkManager profile (root only),
#   sudo nmcli con show Welcome_KAIST          # change it with: sudo nmcli con modify Welcome_KAIST 802-1x.password ...
# Installed as /etc/systemd/system/team5-wifi.service. Back to the vendor behaviour:
#   sudo systemctl disable team5-wifi.service && sudo systemctl enable wifi.service
CON="${1:-Welcome_KAIST}"
for i in $(seq 1 12); do
    if nmcli -t -f NAME con show --active | grep -qx "$CON"; then
        echo "team5-wifi: connected to $CON"
        exit 0
    fi
    nmcli con up "$CON" ifname wlan0 >/dev/null 2>&1
    sleep 5
done
echo "team5-wifi: $CON not reachable after 60 s -> vendor hotspot"
exec /home/ubuntu/wifi_manager/wifi.py
