#!/usr/bin/env bash
# Create the Windows meeting body as a libvirt VM (run on the Linux host, as a user allowed to use qemu:///system).
#
#   create-vm.sh <windows.iso> <ssh public key>...
#
#   windows.iso     Windows 11 x64 (en-US) installation media, e.g. the Windows 11 Enterprise LTSC evaluation ISO
#                   (90 days, for trying this out; use licensed media for real use)
#   public keys     allowed to ssh in as "anima" (the controller's key, and this host's key for the forward)
#
# Only devices Windows has drivers for: SATA disk, e1000e network, standard VGA. The firmware takes the VGA's
# preferred size (1920x1080), and Windows' basic display driver keeps it, so no virtio drivers are needed.
#
# Environment: NAME (anima-meeting-windows), VCPUS (6), MEMORY_MB (8192), DISK_GB (64), POOL (default),
#              TIMEZONE (Windows time zone id, default "UTC"), PASSWORD_FILE (~/.config/anima-meeting/windows_vm_password)
#
# The answer ISO carries the generated password of "anima" (kept in PASSWORD_FILE, mode 600, never printed): delete it
# from the pool once the install has finished (the script prints how). Windows installs unattended (about 20-40 minutes, the VM
# restarts a few times); then ssh in and run setup.ps1 (see ../README in deploy/meeting).
set -euo pipefail

[ $# -ge 2 ] || { sed -n '2,22p' "$0"; exit 2; }
ISO=$(realpath "$1"); shift
NAME=${NAME:-anima-meeting-windows}
VCPUS=${VCPUS:-6}
MEMORY_MB=${MEMORY_MB:-8192}
DISK_GB=${DISK_GB:-64}
POOL=${POOL:-default}
TIMEZONE=${TIMEZONE:-UTC}
PASSWORD_FILE=${PASSWORD_FILE:-$HOME/.config/anima-meeting/windows_vm_password}
HERE=$(cd "$(dirname "$0")" && pwd)
V="virsh -c qemu:///system"

if $V dominfo "$NAME" >/dev/null 2>&1; then
    echo "The VM $NAME already exists" >&2
    exit 1
fi

# Password for "anima" (letters and digits only, so it needs no escaping in XML)
mkdir -p "$(dirname "$PASSWORD_FILE")"
if [ ! -s "$PASSWORD_FILE" ]; then
    (umask 077; LC_ALL=C tr -dc 'A-Za-z0-9' </dev/urandom | head -c 24 >"$PASSWORD_FILE")
fi
chmod 600 "$PASSWORD_FILE"

# Answer ISO: autounattend.xml + firstboot.ps1 + authorized_keys
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir "$WORK/media"
PW=$(cat "$PASSWORD_FILE")
sed -e "s|@PASSWORD@|$PW|g" -e "s|@TIMEZONE@|$TIMEZONE|g" "$HERE/autounattend.xml" >"$WORK/media/autounattend.xml"
unset PW
cp "$HERE/firstboot.ps1" "$WORK/media/firstboot.ps1"
for key in "$@"; do cat "$key"; done >"$WORK/media/authorized_keys"
genisoimage -quiet -J -r -V ANSWER -o "$WORK/answer.iso" "$WORK/media"
rm -rf "$WORK/media"

# Volumes in the pool (libvirt's own user must be able to read them)
upload() {  # upload <file> <volume name> [format]
    $V vol-delete --pool "$POOL" "$2" >/dev/null 2>&1 || true
    $V vol-create-as "$POOL" "$2" "$(stat -c %s "$1")" --format raw >/dev/null
    $V vol-upload --pool "$POOL" "$2" "$1"
}
upload "$ISO" "$NAME-install.iso"
upload "$WORK/answer.iso" "$NAME-answer.iso"
$V vol-create-as "$POOL" "$NAME.qcow2" "${DISK_GB}G" --format qcow2 >/dev/null
path() { $V vol-path --pool "$POOL" "$1"; }

# UEFI with Secure Boot and a TPM 2.0 (Windows 11 requirements)
virt-install --connect qemu:///system \
    --name "$NAME" \
    --osinfo win11 \
    --vcpus "$VCPUS" --cpu host-passthrough \
    --memory "$MEMORY_MB" \
    --boot hd,cdrom,uefi,firmware.feature0.name=secure-boot,firmware.feature0.enabled=yes,firmware.feature1.name=enrolled-keys,firmware.feature1.enabled=yes \
    --tpm backend.type=emulator,backend.version=2.0,model=tpm-crb \
    --disk "path=$(path "$NAME.qcow2"),bus=sata" \
    --disk "path=$(path "$NAME-install.iso"),device=cdrom,bus=sata" \
    --disk "path=$(path "$NAME-answer.iso"),device=cdrom,bus=sata" \
    --network network=default,model=e1000e \
    --video model.type=vga \
    --xml ./devices/video/model/resolution/@x=1920 --xml ./devices/video/model/resolution/@y=1080 \
    --graphics vnc,listen=127.0.0.1 \
    --noautoconsole --wait 0

# The installation media asks "Press any key to boot from CD or DVD" for a few seconds
for _ in $(seq 1 20); do
    $V send-key "$NAME" KEY_ENTER >/dev/null 2>&1 || true
    sleep 1
done

echo "Installing Windows in $NAME (unattended; watch with: virsh -c qemu:///system screenshot $NAME /tmp/$NAME.png)."
echo "When it is done (ssh answers as anima): virsh -c qemu:///system domifaddr $NAME --source lease"
echo "Then remove the answer ISO: $V change-media $NAME <its target> --eject; $V vol-delete --pool $POOL $NAME-answer.iso"
