#!/bin/bash
# Keep the SSH forwards to the macOS meeting VM (tart) up, reconnecting when they drop
# (LaunchAgent <label_prefix>.anima-meeting-vm-tunnel):
#   host 127.0.0.1:18511 -> VM 127.0.0.1:18510 (AnimaMeetingControl, the helper that presses Zoom's buttons)
#   VM 127.0.0.1:18500 -> host 127.0.0.1:18500 (the AnimaWorks server, used by the bridge page in the VM)
#     If ~/.local/state/anima-meeting/vm-server-port exists, its port is used instead: while an Anima from another
#     machine is in a meeting, anima-meeting forwards that machine's server to a local port with ssh -L, writes the
#     port here and restarts this ssh.
# The VM cannot log in to the host (no host key is placed in the VM); only the host logs in to the VM.
#   ANIMA_MEETING_VM (default anima-meeting-vm) and ANIMA_MEETING_VM_USER (default admin): the tart VM and its user
C=$HOME/.config/anima-meeting
VM_NAME="${ANIMA_MEETING_VM:-anima-meeting-vm}"
VM_USER="${ANIMA_MEETING_VM_USER:-admin}"
while true; do
  ip=$("$HOME/.local/bin/tart" ip "$VM_NAME" --resolver agent --wait 60 2>/dev/null)
  port=$(cat "$HOME/.local/state/anima-meeting/vm-server-port" 2>/dev/null | tr -dc 0-9)
  [ -n "$port" ] || port=18500
  if [ -n "$ip" ]; then
    /usr/bin/ssh -N -i "$C/vm_ed25519" -o IdentitiesOnly=yes -o BatchMode=yes \
      -o UserKnownHostsFile="$C/vm_known_hosts" -o StrictHostKeyChecking=accept-new \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o ConnectTimeout=15 \
      -L 127.0.0.1:18511:127.0.0.1:18510 -R 127.0.0.1:18500:127.0.0.1:"$port" "$VM_USER@$ip"
    echo "$(date '+%F %T') ssh exited rc=$? (VM 18500 -> host $port)" >&2
  else
    echo "$(date '+%F %T') cannot find the VM's IP address" >&2
  fi
  sleep 10
done
