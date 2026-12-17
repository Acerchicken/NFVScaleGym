#!/bin/sh
set -u

MODE="${FW_MODE:-l4}"
INIT_DELAY="${FW_INIT_DELAY_S:-2.0}"
READY_FILE="${FW_READY_FILE:-/tmp/fw_ready}"
rm -f "$READY_FILE"

apply_iptables() {
    IPT="$1"
    "$IPT" -F INPUT 2>/dev/null || return 1
    "$IPT" -P INPUT DROP 2>/dev/null || return 1
    "$IPT" -A INPUT -i lo -j ACCEPT
    "$IPT" -A INPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT 2>/dev/null || \
        "$IPT" -A INPUT -m state --state ESTABLISHED,RELATED -j ACCEPT 2>/dev/null || true
    "$IPT" -A INPUT -p tcp -m multiport --dports 21,22,23,25,445,3389 -j DROP 2>/dev/null || true
    "$IPT" -A INPUT -p udp --dport 9999 -j DROP 2>/dev/null || true
    "$IPT" -A INPUT -p udp --dport 9000 -j ACCEPT
    "$IPT" -A INPUT -p udp --sport 9000 -j ACCEPT
    "$IPT" -A INPUT -p udp --sport 53 -j ACCEPT
    "$IPT" -A INPUT -p tcp --dport 8080 -j ACCEPT
    "$IPT" -A INPUT -p tcp --dport 9100 -j ACCEPT
    return 0
}

# 1. Load real Linux kernel firewall rules (nftables preferred, fallback to iptables)
#    Never run `nft flush ruleset` because it would wipe Docker's embedded DNS (127.0.0.11:53) NAT rules!
FW_KERNEL_ENGINE="userspace"
nft delete table inet nfv_fw 2>/dev/null || true
if nft -f /etc/firewall/rules.nft 2>/dev/null; then
    FW_KERNEL_ENGINE="nftables"
    echo "[fw] Loaded real nftables kernel ruleset (/etc/firewall/rules.nft)"
elif apply_iptables iptables; then
    FW_KERNEL_ENGINE="iptables"
    echo "[fw] Loaded real iptables kernel ruleset"
elif apply_iptables iptables-legacy; then
    FW_KERNEL_ENGINE="iptables-legacy"
    echo "[fw] Loaded real iptables-legacy kernel ruleset"
else
    echo "[fw] WARN: kernel netfilter unavailable; using userspace ACL firewall"
fi
export FW_KERNEL_ENGINE

# 2. Start firewall / metrics daemon immediately (healthz returns 503 until READY_FILE exists)
/usr/local/bin/fw_l4 &
FW_PID=$!

# 3. In L7 mode, also launch real NGINX WAF
if [ "$MODE" = "l7" ]; then
    nginx -c /etc/firewall/nginx_waf.conf
    echo "[fw] Started real NGINX WAF (mode=l7)"
fi

# 4. Realistic rule compilation / firewall startup delay (compressed startup)
if [ "$INIT_DELAY" != "0" ] && [ "$INIT_DELAY" != "0.0" ]; then
    sleep "$INIT_DELAY"
fi

touch "$READY_FILE"
echo "[fw] READY (mode=$MODE, engine=$FW_KERNEL_ENGINE)"

wait "$FW_PID"
